import { afterEach, describe, expect, it } from "vitest";
import React from "react";
import TestRenderer, { act } from "react-test-renderer";
import { ExceptionCode } from "../../src/core/ExceptionCode.js";
import { EpServer } from "../../src/protocol/EpServer.js";
import { SessionTokenSignIn, type SignInSnapshot } from "../../src/protocol/SessionTokenSignIn.js";
import { useSignIn } from "../../src/react/useSignIn.js";
import { Warehouse } from "../../src/resource/Warehouse.js";
import {
  LocalStorageSessionTokenStorage,
  MemorySessionTokenStorage,
  PasswordAuthenticationHandler,
  PasswordAuthenticationProvider,
  PasswordHash,
  SessionToken,
  deriveSessionTokenVerifier,
  encodeSessionTokenId,
  type SessionTokenStorage,
  type WebStorageLike,
} from "../../src/security/providers/index.js";
import { stringToBytes, merge } from "../../src/data/DC.js";
import { MemoryStore } from "../../src/stores/MemoryStore.js";

/** A node with an account `alice` and token logins, but no Token request (a TypeScript node). */
class Accounts extends PasswordAuthenticationProvider {
  readonly salt = Uint8Array.of(1, 2, 3);
  override getHostedAccountCredential(identity: string): PasswordHash {
    return identity === "alice"
      ? new PasswordHash(PasswordAuthenticationHandler.computeSha3(merge(stringToBytes("pw"), this.salt)), this.salt)
      : new PasswordHash();
  }
}
class Tokens extends PasswordAuthenticationProvider {
  override readonly defaultName: string = "token-sha3-v1";
  readonly verifiers = new Map<string, Uint8Array>();
  accept(token: SessionToken): void {
    this.verifiers.set(token.id, deriveSessionTokenVerifier(token.copySecret()));
  }
  override getHostedAccountCredential(identity: string): PasswordHash {
    return new PasswordHash(this.verifiers.get(identity)?.slice() ?? new Uint8Array(32), new Uint8Array());
  }
}

const newToken = (expiresIn = 3_600_000) =>
  new SessionToken(
    encodeSessionTokenId(crypto.getRandomValues(new Uint8Array(16))),
    crypto.getRandomValues(new Uint8Array(32)),
    new Date(Date.now() + expiresIn),
  );

const cleanup: Array<() => unknown> = [];
afterEach(async () => {
  for (const fn of cleanup.splice(0).reverse()) await fn();
});

async function node() {
  const warehouse = new Warehouse();
  const tokens = new Tokens();
  warehouse.registerAuthenticationProvider(new Accounts());
  warehouse.registerAuthenticationProvider(tokens);
  await warehouse.put("sys", new MemoryStore());
  await warehouse.open();
  const server = await EpServer.listen({ allowedAuthenticationProviders: ["password-sha3-v1", "token-sha3-v1"], port: 0, warehouse, allowUnauthorized: false });
  cleanup.push(() => server.close());
  return { tokens, url: `ws://127.0.0.1:${server.port}` };
}

function signInWith(url: string, storage: SessionTokenStorage = new MemorySessionTokenStorage()) {
  const signIn = new SessionTokenSignIn({ url, storage, connectionOptions: { reconnectBackoff: { initialDelay: 20, jitter: 0 } } });
  cleanup.push(() => signIn.connection?.close());
  return signIn;
}

class Web implements WebStorageLike {
  readonly items = new Map<string, string>();
  getItem(key: string) { return this.items.get(key) ?? null; }
  setItem(key: string, value: string) { this.items.set(key, value); }
  removeItem(key: string) { this.items.delete(key); }
}

describe("SessionTokenSignIn", () => {
  it("restores a stored token on load", async () => {
    const { tokens, url } = await node();
    const token = newToken();
    tokens.accept(token);
    const signIn = signInWith(url, new MemorySessionTokenStorage(token));
    const states: string[] = [];
    signIn.subscribe(() => states.push(signIn.getSnapshot().state));
    const first = signIn.restore();
    expect(signIn.restore()).toBe(first); // an effect run twice restores once
    expect(await first).toBe(true);
    expect(states).toEqual(["restoring", "signedIn"]);
    expect(signIn.connection?.localAuthenticationIdentity).toBe(token.id);
  });

  it("is signed out, with the token deleted, when the node refuses it", async () => {
    const { url } = await node();
    const storage = new MemorySessionTokenStorage(newToken());
    const signIn = signInWith(url, storage);
    expect(await signIn.restore()).toBe(false);
    expect(signIn.getSnapshot()).toMatchObject({ state: "signedOut", connection: null });
    expect(signIn.getSnapshot().error?.code).toBe(ExceptionCode.AccessDenied);
    expect(storage.load()).toBeNull();
  });

  it("does not open a connection without a token, or with an expired one", async () => {
    const { url } = await node();
    expect(await signInWith(url).restore()).toBe(false);
    const storage = new MemorySessionTokenStorage(newToken(-1000));
    expect(await signInWith(url, storage).restore()).toBe(false);
    expect(storage.load()).toBeNull();
  });

  it("refuses a sign-in a node without SessionToken cannot complete, and closes its connection", async () => {
    const { url } = await node();
    const storage = new MemorySessionTokenStorage();
    const signIn = signInWith(url, storage);
    await expect(signIn.signIn("alice", "pw")).rejects.toMatchObject({ code: ExceptionCode.NotSupported });
    expect(signIn.getSnapshot()).toMatchObject({ state: "signedOut", connection: null });
    expect(storage.load()).toBeNull();
  });

  it("refuses a wrong password without retrying", async () => {
    const { url } = await node();
    const signIn = signInWith(url);
    await expect(signIn.signIn("alice", "wrong")).rejects.toMatchObject({ code: ExceptionCode.AccessDenied });
    expect(signIn.getSnapshot().state).toBe("signedOut");
  });

  it("signs out: deletes the token and closes, even when the node cannot revoke it", async () => {
    const { tokens, url } = await node();
    const token = newToken();
    tokens.accept(token);
    const storage = new LocalStorageSessionTokenStorage("esiur.test", new Web());
    storage.save(token);
    const signIn = signInWith(url, storage);
    await signIn.restore();
    const connection = signIn.connection!;
    await signIn.signOut();
    expect(storage.load()).toBeNull();
    expect(connection.state).toBe("closed");
    expect(signIn.getSnapshot().state).toBe("signedOut");
  });

  it("is rendered by useSignIn", async () => {
    const { tokens, url } = await node();
    const token = newToken();
    tokens.accept(token);
    const signIn = signInWith(url, new MemorySessionTokenStorage(token));
    const seen: SignInSnapshot[] = [];
    function Probe() {
      const snapshot = useSignIn(signIn);
      seen.push(snapshot);
      return null;
    }
    let renderer!: TestRenderer.ReactTestRenderer;
    act(() => {
      renderer = TestRenderer.create(React.createElement(Probe));
    });
    await act(async () => {
      await signIn.restore();
    });
    expect(seen.map((snapshot) => snapshot.state)).toEqual(["signedOut", "restoring", "signedIn"]);
    expect(seen.at(-1)!.connection).toBe(signIn.connection);
    act(() => renderer.unmount());
  });
});

describe("LocalStorageSessionTokenStorage", () => {
  it("keeps the token as JSON under its key, and reads nothing else as a token", () => {
    const web = new Web();
    const storage = new LocalStorageSessionTokenStorage("k", web);
    const token = newToken();
    storage.save(token);
    expect(storage.load()!.sameAs(token)).toBe(true);
    expect(JSON.parse(web.items.get("k")!)).toMatchObject({ id: token.id });
    web.items.set("k", "{not json");
    expect(storage.load()).toBeNull();
    web.items.set("k", JSON.stringify({ id: "x", secret: "AA==", expiry: "now" }));
    expect(storage.load()).toBeNull();
    storage.remove();
    expect(web.items.has("k")).toBe(false);
  });
});
