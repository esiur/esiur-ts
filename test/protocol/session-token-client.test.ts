import { afterEach, describe, expect, it } from "vitest";
import { AsyncException } from "../../src/core/AsyncException.js";
import { ExceptionCode } from "../../src/core/ExceptionCode.js";
import { EpPacket } from "../../src/net/packets/EpPacket.js";
import { EpPacketRequest } from "../../src/net/packets/EpPacketRequest.js";
import { EpConnection } from "../../src/protocol/EpConnection.js";
import { EpServer } from "../../src/protocol/EpServer.js";
import { Warehouse } from "../../src/resource/Warehouse.js";
import {
  MemorySessionTokenStorage,
  PasswordAuthenticationProvider,
  PasswordHash,
  SessionToken,
  SessionTokenCredentialProvider,
  deriveSessionTokenVerifier,
  encodeSessionTokenId,
} from "../../src/security/providers/index.js";
import { MemoryStore } from "../../src/stores/MemoryStore.js";

const hex = (bytes: Uint8Array) => Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
const bytes = (text: string) => Uint8Array.from(text.match(/../g)!.map((pair) => parseInt(pair, 16)));

// docs/session-token.md in esiur-dotnet, "Conformance vectors".
const SESSION_KEY = Uint8Array.from({ length: 64 }, (_, i) => i);
const ID = "-_-_ABEiM0RVZneImaq7zA";
const SECRET = "973db98266eaf86831a7940d5ab4d88698a922bd54fc288e1929e70fc1ab77e6";
const ISSUE = "6d070000004a18080010807049114368726f6d65206f6e2057696e646f7773";
const ISSUE_REPLY = "a0070000004a2149162d5f2d5f414245694d3052565a6e65496d6171377a41230060a7d51c5adf08";
const REVOKE_REPLY = "a0070000004a020801";

type Internals = {
  peerFeatures: ReadonlySet<number>;
  sessionKey: Uint8Array | null;
  openedWithToken: boolean;
  connectionState: string;
  nextCallbackId(): number;
  dispatchReply(packet: EpPacket): void;
};

/** A connection that sends into `sent` and answers with the packets it is given. */
function stubbed(features: number[] = [5]) {
  const connection = new EpConnection();
  const internals = connection as unknown as Internals;
  const sent: Uint8Array[] = [];
  Object.defineProperty(connection, "isConnected", { get: () => true });
  connection.send = (message: Uint8Array) => void sent.push(message);
  internals.peerFeatures = new Set(features);
  internals.sessionKey = SESSION_KEY.slice();
  internals.nextCallbackId = () => 7;
  const receive = (packetHex: string) => {
    const data = bytes(packetHex);
    const packet = new EpPacket();
    expect(packet.parse(data, 0, data.length)).toBe(data.length);
    internals.dispatchReply(packet);
  };
  return { connection, internals, sent, receive };
}

const settle = <T>(reply: PromiseLike<T>) =>
  Promise.resolve(reply).then((value) => ({ value }), (error: unknown) => ({ error: error as AsyncException }));

describe("the Token request of a client (the .NET packet vectors)", () => {
  it("sends Issue as .NET does and derives the secret from the reply", async () => {
    const { connection, sent, receive } = stubbed();
    const reply = connection.requestToken({ lifetimeSeconds: 28800, label: "Chrome on Windows" });
    expect(sent.map(hex)).toEqual([ISSUE]);
    receive(ISSUE_REPLY);
    const token = await reply;
    expect(token.id).toBe(ID);
    expect(hex(token.copySecret())).toBe(SECRET);
    expect(token.expiry.toISOString()).toBe("2026-12-14T20:00:00.000Z");
  });

  it("sends Revoke with an id, and reads the reply's count of any integer width", async () => {
    const { connection, sent, receive } = stubbed();
    const reply = connection.revokeToken(ID);
    expect(sent.map(hex)).toEqual([`6d070000004a1a080249162d5f2d5f414245694d3052565a6e65496d6171377a41`]);
    receive(REVOKE_REPLY);
    expect(await reply).toBe(1);
  });

  it("sends nothing to a node that does not list SessionToken", async () => {
    const { connection, sent } = stubbed([1, 2, 3, 4]);
    const replies: PromiseLike<unknown>[] = [connection.requestToken(), connection.renewToken(), connection.revokeToken()];
    for (const reply of replies) {
      const { error } = (await settle(reply)) as { error: AsyncException };
      expect(error.code).toBe(ExceptionCode.NotSupported);
      expect(error.message).toBe("The node does not list the SessionToken feature.");
    }
    expect(sent).toHaveLength(0);
  });

  it("refuses a lifetime that is not positive and a label over 128 characters at once", () => {
    const { connection, sent } = stubbed();
    expect(() => connection.requestToken({ lifetimeSeconds: 0 })).toThrow(RangeError);
    expect(() => connection.requestToken({ lifetimeSeconds: -1 })).toThrow(RangeError);
    expect(() => connection.requestToken({ label: "x".repeat(129) })).toThrow(RangeError);
    connection.requestToken({ label: "x".repeat(128) });
    expect(sent).toHaveLength(1);
  });

  it("gives the renewed token to the provider and its storage", async () => {
    const { connection, sent, receive } = stubbed();
    const storage = new MemorySessionTokenStorage();
    const old = new SessionToken("AAAAAAAAAAAAAAAAAAAAAA", new Uint8Array(32), new Date(Date.now() + 1000));
    const provider = new SessionTokenCredentialProvider(old, { storage });
    connection.useSessionToken(provider);
    const reply = connection.renewToken();
    // [UInt8 1, Null]: Renew names no id, so the node renews the token this session was opened with.
    expect(hex(sent[0]!)).toBe("6d070000004a03080100");
    receive(ISSUE_REPLY);
    const renewed = await reply;
    expect(provider.token).toBe(renewed);
    expect(storage.load()).toBe(renewed);
  });

  it("clears the provider and the storage when it revokes its own token", async () => {
    const { connection, internals, receive } = stubbed();
    const token = new SessionToken(ID, bytes(SECRET), new Date(Date.now() + 1000));
    const storage = new MemorySessionTokenStorage(token);
    const provider = new SessionTokenCredentialProvider(token, { storage });
    connection.useSessionToken(provider);
    internals.openedWithToken = true;
    const reply = connection.revokeToken();
    receive(REVOKE_REPLY);
    expect(await reply).toBe(1);
    expect(provider.token).toBeNull();
    expect(storage.load()).toBeNull();
  });

  it("refuses a reply without a session key to derive from", async () => {
    const { connection, internals, receive } = stubbed();
    internals.sessionKey = null;
    const reply = connection.requestToken();
    receive(ISSUE_REPLY);
    const { error } = (await settle(reply)) as { error: AsyncException };
    expect(error.code).toBe(ExceptionCode.AccessDenied);
  });
});

// ---- a node that accepts token-sha3-v1 logins, for the client's reconnect and storage logic ----

/** The responder side of token-sha3-v1 over a fixed set of tokens (no Token request). */
class TestTokenNode extends PasswordAuthenticationProvider {
  override readonly defaultName: string = "token-sha3-v1";
  readonly verifiers = new Map<string, Uint8Array>();
  accept(token: SessionToken): void {
    const secret = token.copySecret();
    this.verifiers.set(token.id, deriveSessionTokenVerifier(secret));
  }
  override getHostedAccountCredential(identity: string): PasswordHash {
    const verifier = this.verifiers.get(identity);
    // An unknown id gets a verifier nobody knows, with the same empty salt.
    return new PasswordHash(verifier?.slice() ?? crypto.getRandomValues(new Uint8Array(32)), new Uint8Array());
  }
}

const newToken = () =>
  new SessionToken(
    encodeSessionTokenId(crypto.getRandomValues(new Uint8Array(16))),
    crypto.getRandomValues(new Uint8Array(32)),
    new Date(Date.now() + 3_600_000),
  );

const cleanup: Array<() => unknown> = [];
afterEach(async () => {
  for (const fn of cleanup.splice(0).reverse()) await fn();
});

async function tokenNode() {
  const warehouse = new Warehouse();
  const node = new TestTokenNode();
  warehouse.registerAuthenticationProvider(node);
  await warehouse.put("sys", new MemoryStore());
  await warehouse.open();
  const server = await EpServer.listen({ port: 0, warehouse, allowUnauthorized: false });
  cleanup.push(() => server.close());
  return { node, server, url: `ws://127.0.0.1:${server.port}` };
}

function open(url: string, provider: SessionTokenCredentialProvider) {
  const client = EpConnection.open(url, { autoReconnect: true, reconnectBackoff: { initialDelay: 20, jitter: 0 }, authenticationProvider: provider });
  cleanup.push(() => client.close());
  return client;
}

describe("a client signing in with a session token", () => {
  it("signs in and names the token's id", async () => {
    const { node, url } = await tokenNode();
    const token = newToken();
    node.accept(token);
    const client = open(url, new SessionTokenCredentialProvider(token));
    await client.untilReady();
    expect(client.sessionOpenedWithToken).toBe(true);
    expect(client.localAuthenticationIdentity).toBe(token.id);
  });

  it("reconnects with the token the provider holds now", async () => {
    const { node, server, url } = await tokenNode();
    const first = newToken();
    node.accept(first);
    const provider = new SessionTokenCredentialProvider(first);
    const client = open(url, provider);
    await client.untilReady();
    const renewed = newToken();
    node.verifiers.clear();
    node.accept(renewed);
    provider.token = renewed;
    for (const connection of server.connections) connection.close();
    await new Promise<void>((resolve) => client.onReconnected.add(() => resolve()));
    expect(client.localAuthenticationIdentity).toBe(renewed.id);
  });

  it("reads the storage again after a refused token and signs in with what another tab stored", async () => {
    const { node, url } = await tokenNode();
    const stale = newToken();
    const fresh = newToken();
    node.accept(fresh);
    const storage = new MemorySessionTokenStorage(fresh);
    const provider = new SessionTokenCredentialProvider(stale, { storage });
    const states: string[] = [];
    const client = open(url, provider);
    client.onStateChange.add((change) => states.push(change.state));
    await client.untilReady();
    expect(provider.token).toBe(fresh);
    expect(client.localAuthenticationIdentity).toBe(fresh.id);
    expect(states).not.toContain("authFailed");
  });

  it("deletes a refused token and ends in authFailed when the storage has nothing newer", async () => {
    const { url } = await tokenNode();
    const refused = newToken();
    const storage = new MemorySessionTokenStorage(refused);
    const provider = new SessionTokenCredentialProvider(refused, { storage });
    const client = open(url, provider);
    await expect(client.untilReady()).rejects.toMatchObject({ code: ExceptionCode.AccessDenied });
    expect(client.state).toBe("authFailed");
    expect(storage.load()).toBeNull();
    expect(provider.token).toBeNull();
    await new Promise((resolve) => setTimeout(resolve, 100));
    expect(client.state).toBe("authFailed");
  });

  it("fails at once, without retrying, with no token at all", async () => {
    const { url } = await tokenNode();
    const client = open(url, new SessionTokenCredentialProvider(null));
    await expect(client.untilReady()).rejects.toMatchObject({
      code: ExceptionCode.AccessDenied,
      message: "Authentication initialization failed.",
    });
    expect(client.state).toBe("authFailed");
  });

  it("is answered NotSupported by a TypeScript node, which does not list SessionToken", async () => {
    const { node, url } = await tokenNode();
    const token = newToken();
    node.accept(token);
    const client = open(url, new SessionTokenCredentialProvider(token));
    await client.untilReady();
    expect(client.supports(5)).toBe(false);
    const { error } = (await settle(client.sendRequest(EpPacketRequest.Token, 0, null, null))) as { error: AsyncException };
    expect(error.code).toBe(ExceptionCode.NotSupported);
    expect(error.message).toBe("Session tokens are not supported.");
    const bare = (await settle(client.sendRequest(EpPacketRequest.Token))) as { error: AsyncException };
    expect(bare.error.code).toBe(ExceptionCode.NotSupported);
  });
});
