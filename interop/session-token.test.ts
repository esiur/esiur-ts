import { afterEach, describe, expect, it } from "vitest";
import type { AsyncException } from "../src/core/AsyncException.js";
import { ExceptionCode } from "../src/core/ExceptionCode.js";
import { stringToBytes } from "../src/data/DC.js";
import { EpPacketRequest } from "../src/net/packets/EpPacketRequest.js";
import { EpConnection } from "../src/protocol/EpConnection.js";
import { SessionTokenSignIn } from "../src/protocol/SessionTokenSignIn.js";
import { Warehouse } from "../src/resource/Warehouse.js";
import { AuthenticationMode } from "../src/security/AuthenticationMode.js";
import {
  IdentityPassword,
  MemorySessionTokenStorage,
  PasswordAuthenticationProvider,
  SessionToken,
  SessionTokenCredentialProvider,
  encodeSessionTokenId,
} from "../src/security/providers/index.js";

/**
 * Session tokens against the C# node (docs/session-token.md; the node's tokens are kept by an
 * InMemorySessionTokenStore in interop/Program.cs). Accounts `accepted` and `other` sign in with
 * the password "interop password"; `sys/session` tells who the node thinks the caller is.
 */
describe("session tokens: TS client → C# Esiur server", () => {
  const port = process.env.ESIUR_INTEROP_PORT;
  const plainPort = process.env.ESIUR_INTEROP_PLAIN_PORT;
  const endpoint = port == null ? "ws://127.0.0.1" : `ws://127.0.0.1:${port}`;
  const PASSWORD = "interop password";

  class Account extends PasswordAuthenticationProvider {
    constructor(private readonly identity: string, private readonly password = PASSWORD) {
      super();
    }
    override getSelfIdentityAndCredential(): IdentityPassword {
      return new IdentityPassword(this.identity, stringToBytes(this.password));
    }
    override getSelfCredential(): Uint8Array {
      return stringToBytes(this.password);
    }
  }

  const cleanup: Array<() => unknown> = [];
  afterEach(async () => {
    for (const fn of cleanup.splice(0).reverse()) await fn();
  });

  const backoff = { initialDelay: 20, jitter: 0 };

  function track(connection: EpConnection): EpConnection {
    cleanup.push(() => connection.close());
    return connection;
  }

  async function withPassword(identity = "accepted", password = PASSWORD, url = endpoint): Promise<EpConnection> {
    const connection = track(
      EpConnection.open(url, new Warehouse(), {
        authenticationMode: AuthenticationMode.InitializerIdentity,
        authenticationProvider: new Account(identity, password),
        identity,
      }),
    );
    await connection.untilReady();
    return connection;
  }

  function withToken(provider: SessionTokenCredentialProvider): EpConnection {
    return track(
      EpConnection.open(endpoint, new Warehouse(), {
        autoReconnect: true,
        reconnectBackoff: backoff,
        authenticationProvider: provider,
      }),
    );
  }

  async function whoAmI(connection: EpConnection): Promise<string> {
    const probe = (await connection.get("sys/session")) as unknown as { WhoAmI(): PromiseLike<string> };
    return String(await probe.WhoAmI());
  }

  const failure = (reply: PromiseLike<unknown>) =>
    Promise.resolve(reply).then(
      () => {
        throw new Error("expected a failure");
      },
      (error: unknown) => error as AsyncException,
    );

  /** Drop the transport, as a network failure would, and wait for the reconnect. */
  async function dropAndReconnect(connection: EpConnection): Promise<void> {
    const reconnected = new Promise<void>((resolve) => connection.onReconnected.add(() => resolve()));
    (connection as unknown as { closeTransport(): void }).closeTransport();
    await reconnected;
  }

  it("issues a token on a password session and signs in with it as the account", async () => {
    const password = await withPassword();
    expect(password.supports(5)).toBe(true);
    const before = Date.now();
    const token = await password.requestToken({ lifetimeSeconds: 3600, label: "interop" });
    expect(token.id).toMatch(/^[A-Za-z0-9_-]{21}[AQgw]$/);
    expect(token.expiry.getTime()).toBeGreaterThanOrEqual(before + 3_599_000);
    expect(token.expiry.getTime()).toBeLessThanOrEqual(Date.now() + 3_601_000);
    expect(await whoAmI(password)).toBe("accepted|");

    const connection = withToken(new SessionTokenCredentialProvider(token));
    await connection.untilReady();
    expect(connection.sessionOpenedWithToken).toBe(true);
    expect(await whoAmI(connection)).toBe(`accepted|${token.id}`);

    // And again after the connection is lost: the token, not a password.
    await dropAndReconnect(connection);
    expect(await whoAmI(connection)).toBe(`accepted|${token.id}`);
  });

  it("renews: the new token signs in, the old one no longer does, and reconnects use the new one", async () => {
    const issued = await (await withPassword()).requestToken({ lifetimeSeconds: 3600 });
    const storage = new MemorySessionTokenStorage(issued);
    const provider = new SessionTokenCredentialProvider(issued, { storage });
    const connection = withToken(provider);
    await connection.untilReady();

    const renewed = await connection.renewToken();
    expect(renewed.id).not.toBe(issued.id);
    expect(provider.token).toBe(renewed);
    expect(storage.load()).toBe(renewed);
    // The node kept the old token's lifetime.
    expect(Math.abs(renewed.expiry.getTime() - Date.now() - 3_600_000)).toBeLessThan(5_000);
    // The session that renewed is now a session of the new token.
    expect(await whoAmI(connection)).toBe(`accepted|${renewed.id}`);

    await dropAndReconnect(connection);
    expect(await whoAmI(connection)).toBe(`accepted|${renewed.id}`);

    const stale = withToken(new SessionTokenCredentialProvider(issued));
    expect((await failure(stale.untilReady())).code).toBe(ExceptionCode.AccessDenied);
    expect(stale.state).toBe("authFailed");
  });

  it("revokes: the node closes the token's sessions and the token signs in no more", async () => {
    const token = await (await withPassword()).requestToken();
    const storage = new MemorySessionTokenStorage(token);
    const provider = new SessionTokenCredentialProvider(token, { storage });
    const connection = withToken(provider);
    const other = withToken(new SessionTokenCredentialProvider(token));
    await Promise.all([connection.untilReady(), other.untilReady()]);

    const otherEnded = new Promise<string>((resolve) =>
      other.onStateChange.add((change) => {
        if (change.state === "authFailed" || change.state === "closed") resolve(change.state);
      }),
    );
    expect(await connection.revokeToken()).toBe(1);
    expect(connection.state).toBe("closed");
    expect(provider.token).toBeNull();
    expect(storage.load()).toBeNull();
    // The other session of the token is closed by the node; it reconnects with the revoked token
    // and is refused.
    expect(await otherEnded).toBe("authFailed");

    const again = withToken(new SessionTokenCredentialProvider(token));
    expect((await failure(again.untilReady())).code).toBe(ExceptionCode.AccessDenied);
  });

  it("refuses an expired token", async () => {
    const token = await (await withPassword()).requestToken({ lifetimeSeconds: 1 });
    await new Promise((resolve) => setTimeout(resolve, 1_500));
    const connection = withToken(new SessionTokenCredentialProvider(token));
    expect((await failure(connection.untilReady())).code).toBe(ExceptionCode.AccessDenied);
    expect(connection.state).toBe("authFailed");
  });

  it("fails an unknown id as it fails a wrong password", async () => {
    const unknown = new SessionToken(
      encodeSessionTokenId(crypto.getRandomValues(new Uint8Array(16))),
      crypto.getRandomValues(new Uint8Array(32)),
      new Date(Date.now() + 3_600_000),
    );
    const byToken = await failure(withToken(new SessionTokenCredentialProvider(unknown)).untilReady());
    const byPassword = await failure(withPassword("accepted", "wrong password"));
    expect({ code: byToken.code, message: byToken.message }).toEqual({
      code: byPassword.code,
      message: byPassword.message,
    });
    expect(byToken.code).toBe(ExceptionCode.AccessDenied);
  });

  it("does not let one account renew or revoke another's token, and gives none to an anonymous session", async () => {
    const theirs = await (await withPassword("accepted")).requestToken();
    const other = await withPassword("other");
    expect((await failure(other.revokeToken(theirs.id))).code).toBe(ExceptionCode.UserOrTokenNotFound);
    // A password session has no token of its own to renew.
    expect((await failure(other.renewToken())).code).toBe(ExceptionCode.UserOrTokenNotFound);
    // The token still works for its own account.
    const connection = withToken(new SessionTokenCredentialProvider(theirs));
    await connection.untilReady();
    expect(await whoAmI(connection)).toBe(`accepted|${theirs.id}`);

    const anonymous = track(await EpConnection.connect(endpoint, new Warehouse()));
    expect((await failure(anonymous.requestToken())).code).toBe(ExceptionCode.AccessDenied);
  });

  it("is answered ParseError for Token without arguments by a node with tokens", async () => {
    const connection = await withPassword();
    expect((await failure(connection.sendRequest(EpPacketRequest.Token))).code).toBe(ExceptionCode.ParseError);
  });

  it("never sends Token to a node without a token store", async () => {
    expect(plainPort, "ESIUR_INTEROP_PLAIN_PORT").toBeDefined();
    const plain = await withPassword("accepted", PASSWORD, `ws://127.0.0.1:${plainPort}`);
    expect(plain.supports(5)).toBe(false);
    const sent: Uint8Array[] = [];
    const send = plain.send.bind(plain);
    plain.send = (message: Uint8Array) => {
      sent.push(message);
      send(message);
    };
    const error = await failure(plain.requestToken());
    expect(error).toMatchObject({
      code: ExceptionCode.NotSupported,
      message: "The node does not list the SessionToken feature.",
    });
    expect(sent).toHaveLength(0);
    // Sent anyway, it is answered at once.
    plain.send = send;
    const answered = await failure(plain.sendRequest(EpPacketRequest.Token, 0, null, null));
    expect(answered.code).toBe(ExceptionCode.NotSupported);
  });

  it("signs in once with the password, reconnects with the token, and signs out", async () => {
    const storage = new MemorySessionTokenStorage();
    const signIn = new SessionTokenSignIn({
      url: endpoint,
      storage,
      label: "interop sign-in",
      connectionOptions: { reconnectBackoff: backoff },
    });
    cleanup.push(() => signIn.connection?.close());
    const connection = await signIn.signIn("accepted", PASSWORD);
    expect(signIn.getSnapshot().state).toBe("signedIn");
    const token = storage.load()!;
    expect(token).not.toBeNull();
    expect(await whoAmI(connection)).toBe("accepted|");

    await dropAndReconnect(connection);
    expect(await whoAmI(connection)).toBe(`accepted|${token.id}`);

    // Another tab, or the next page load, restores from the storage.
    const reload = new SessionTokenSignIn({ url: endpoint, storage, connectionOptions: { reconnectBackoff: backoff } });
    cleanup.push(() => reload.connection?.close());
    expect(await reload.restore()).toBe(true);
    expect(await whoAmI(reload.connection!)).toBe(`accepted|${token.id}`);

    await signIn.signOut();
    expect(storage.load()).toBeNull();
    expect(connection.state).toBe("closed");
    // Revoking closed the other session of the token; it is signed out too.
    await waitFor(() => reload.getSnapshot().state === "signedOut");
    expect(await new SessionTokenSignIn({ url: endpoint, storage }).restore()).toBe(false);
  });

  it("picks up a token another tab renewed when its own is refused", async () => {
    const issued = await (await withPassword()).requestToken();
    const storage = new MemorySessionTokenStorage(issued); // shared by the two tabs
    const tabA = withToken(new SessionTokenCredentialProvider(issued, { storage }));
    const tabBProvider = new SessionTokenCredentialProvider(issued, { storage });
    const tabB = withToken(tabBProvider);
    await Promise.all([tabA.untilReady(), tabB.untilReady()]);

    const renewed = await tabA.renewToken();
    expect(storage.load()).toBe(renewed);
    const states: string[] = [];
    tabB.onStateChange.add((change) => states.push(change.state));
    // Tab B still holds the old token; its reconnect is refused, it reads the storage again and
    // signs in with the renewed one.
    await dropAndReconnect(tabB);
    expect(tabBProvider.token?.id).toBe(renewed.id);
    expect(await whoAmI(tabB)).toBe(`accepted|${renewed.id}`);
    expect(states).not.toContain("authFailed");
  });
});

async function waitFor(predicate: () => boolean, timeoutMs = 5_000): Promise<void> {
  const startedAt = Date.now();
  while (!predicate()) {
    if (Date.now() - startedAt >= timeoutMs) throw new Error("waitFor timed out");
    await new Promise((resolve) => setTimeout(resolve, 10));
  }
}
