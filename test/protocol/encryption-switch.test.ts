import { afterEach, describe, expect, it, vi } from "vitest";
import { merge, stringToBytes } from "../../src/data/DC.js";
import { t } from "../../src/data/descriptors.js";
import { WSocket } from "../../src/net/sockets/WSocket.js";
import { EpConnection } from "../../src/protocol/EpConnection.js";
import { EpServer } from "../../src/protocol/EpServer.js";
import { Export } from "../../src/resource/decorators.js";
import { Resource } from "../../src/resource/Resource.js";
import { Warehouse } from "../../src/resource/Warehouse.js";
import { AuthenticationMode } from "../../src/security/AuthenticationMode.js";
import { EncryptionMode } from "../../src/security/EncryptionMode.js";
import { AesEncryptionProvider } from "../../src/security/cryptography/AesEncryptionProvider.js";
import type { EncryptionContext } from "../../src/security/cryptography/EncryptionContext.js";
import type { IEncryptionProvider } from "../../src/security/cryptography/IEncryptionProvider.js";
import type { ISymetricCipher } from "../../src/security/cryptography/ISymetricCipher.js";
import {
  IdentityPassword,
  PasswordAuthenticationHandler,
  PasswordAuthenticationProvider,
  PasswordHash,
} from "../../src/security/providers/index.js";
import { MemoryStore } from "../../src/stores/MemoryStore.js";

interface TestAccount {
  identity: string;
  rawPassword: Uint8Array;
  salt: Uint8Array;
  hash: Uint8Array;
}

class SecureGreeter extends Resource {
  @Export(t.string, [t.string])
  greet(name: string): string {
    return `Hello ${name}`;
  }
}

const fixedSalt = Uint8Array.of(8, 6, 7, 5, 3, 0, 9);

function makeAccount(identity: string, password: string): TestAccount {
  const rawPassword = stringToBytes(password);
  const hash = PasswordAuthenticationHandler.computeSha3(merge(rawPassword, fixedSalt));
  return { identity, rawPassword, salt: fixedSalt, hash };
}

class StubProvider extends PasswordAuthenticationProvider {
  private readonly accounts = new Map<string, TestAccount>();

  constructor(
    private readonly self: string,
    accounts: TestAccount[],
  ) {
    super();
    for (const account of accounts) this.accounts.set(account.identity, account);
  }

  override getSelfIdentityAndCredential(): IdentityPassword {
    const account = this.accounts.get(this.self);
    return account
      ? new IdentityPassword(account.identity, account.rawPassword)
      : new IdentityPassword();
  }

  override getSelfCredential(identity: string): Uint8Array | null {
    return this.accounts.get(identity)?.rawPassword ?? null;
  }

  override getHostedAccountCredential(identity: string): PasswordHash {
    const account = this.accounts.get(identity);
    return account ? new PasswordHash(account.hash, account.salt) : new PasswordHash();
  }
}

/** AES-GCM, but the cipher only becomes available after `delayMs`. */
class SlowAesProvider implements IEncryptionProvider {
  private readonly inner = new AesEncryptionProvider();
  readonly defaultName = this.inner.defaultName;
  readonly maximumRecordOverhead = this.inner.maximumRecordOverhead;

  constructor(private readonly delayMs: number) {}

  async createCipher(context: EncryptionContext): Promise<ISymetricCipher> {
    await new Promise((resolve) => setTimeout(resolve, this.delayMs));
    return this.inner.createCipher(context);
  }
}

const cleanup: Array<() => unknown> = [];
afterEach(async () => {
  vi.restoreAllMocks();
  for (const fn of cleanup.splice(0).reverse()) await fn();
});

const client = makeAccount("client", "client password");
const host = makeAccount("server", "server password");

async function connectPair(
  mode: AuthenticationMode,
  serverProvider: IEncryptionProvider,
  clientProvider: IEncryptionProvider = new AesEncryptionProvider(),
) {
  const warehouse = new Warehouse();
  await warehouse.put("sys", new MemoryStore());
  const greeter = await warehouse.put("sys/greeter", new SecureGreeter());
  warehouse.registerAuthenticationProvider(new StubProvider("server", [client, host]));
  warehouse.registerEncryptionProvider(serverProvider);
  await warehouse.open();
  const server = await EpServer.listen({ allowedAuthenticationProviders: ["password-sha3-v1"], port: 0, warehouse, allowUnauthorized: false });
  cleanup.push(() => server.close());

  const clientWarehouse = new Warehouse();
  clientWarehouse.registerEncryptionProvider(clientProvider);
  const connection = await EpConnection.connect(`ws://127.0.0.1:${server.port}`, clientWarehouse, {
    authenticationMode: mode,
    encryptionMode: EncryptionMode.EncryptWithSessionKey,
    identity: "client",
    responderIdentity: "server",
    authenticationProvider: new StubProvider("client", [client, host]),
    authenticationTimeoutMs: 5_000,
  });
  cleanup.push(() => connection.close());

  const proxy = (await connection.attach(
    greeter.instance!.id,
    warehouse.getTypeDef(SecureGreeter),
  )) as { greet(name: string): PromiseLike<string> };
  return { connection, proxy };
}

const modes: Array<[string, AuthenticationMode]> = [
  ["initializer identity", AuthenticationMode.InitializerIdentity],
  ["responder identity", AuthenticationMode.ResponderIdentity],
  ["dual identity", AuthenticationMode.DualIdentity],
];

/**
 * The session cipher is created asynchronously once the handshake finishes.
 * Records the peer sends before it is ready must wait for it and be
 * decrypted — not parsed as plaintext auth packets (an encrypted record's
 * leading 0x00 length byte reads as an anonymous Initialize).
 */
describe("switching to encrypted transport after the handshake", () => {
  it.each(modes)(
    "holds records that arrive before the server's cipher is ready (%s)",
    async (_name, mode) => {
      const { connection, proxy } = await connectPair(mode, new SlowAesProvider(150));
      expect(connection.isAuthenticated).toBe(true);
      expect(await proxy.greet("early")).toBe("Hello early");
      expect(await proxy.greet("again")).toBe("Hello again");
    },
  );

  it.each(modes)(
    "holds records that arrive before the client's cipher is ready (%s)",
    async (_name, mode) => {
      const { proxy } = await connectPair(
        mode,
        new AesEncryptionProvider(),
        new SlowAesProvider(150),
      );
      expect(await proxy.greet("early")).toBe("Hello early");
    },
  );

  // In these modes the client sends the handshake's last plaintext message
  // (Established) and can follow it with an encrypted record right away. In
  // initializer-identity mode the server sends it, with nothing to follow.
  it.each(modes.filter(([, mode]) => mode !== AuthenticationMode.InitializerIdentity))(
    "decrypts a record that shares a buffer with the last plaintext auth message (%s)",
    async (_name, mode) => {
      // Coalesce what each side sends into one WebSocket message from the
      // moment its handshake completes until its first encrypted record, so
      // the peer receives "final auth packet + encrypted record" in a single
      // buffer and must switch to decryption mid-buffer.
      const originalSend = WSocket.prototype.send;
      const held = new Map<WSocket, { parts: Uint8Array[]; timer: ReturnType<typeof setTimeout> }>();
      let coalesced = 0;
      const flush = (socket: WSocket) => {
        const entry = held.get(socket);
        if (!entry) return;
        held.delete(socket);
        clearTimeout(entry.timer);
        originalSend.call(socket, merge(...entry.parts));
      };
      vi.spyOn(WSocket.prototype, "send").mockImplementation(function (
        this: WSocket,
        message: Uint8Array,
      ) {
        const conn = this.receiver as unknown as {
          authSessionEstablished: boolean;
          authenticated: boolean;
          encryptionActive: boolean;
        };
        const entry = held.get(this);
        if (entry) {
          entry.parts.push(message);
          if (conn.encryptionActive) {
            coalesced++;
            flush(this);
          }
          return;
        }
        if (conn.authSessionEstablished && !conn.authenticated && !conn.encryptionActive) {
          // Fall back to sending alone if nothing encrypted follows soon
          // (this side's message wasn't the last one of the handshake).
          held.set(this, { parts: [message], timer: setTimeout(() => flush(this), 300) });
          return;
        }
        originalSend.call(this, message);
      });

      const { proxy } = await connectPair(mode, new AesEncryptionProvider());
      expect(await proxy.greet("coalesced")).toBe("Hello coalesced");
      expect(coalesced).toBeGreaterThan(0);
    },
  );
});

/**
 * The order of the C# node (EpConnection.cs): the initiator's final handshake is the last
 * plaintext packet, and the responder's `Established` is itself protected, which confirms that
 * both sides derived the same key. Both libraries switch there or neither can read the other.
 */
describe("the confirmation of an encrypted session", () => {
  it("is sent protected by the responder, after the initiator's last plaintext packet", async () => {
    const originalSend = WSocket.prototype.send;
    const sent: Array<{ from: string; message: Uint8Array }> = [];
    vi.spyOn(WSocket.prototype, "send").mockImplementation(function (this: WSocket, message: Uint8Array) {
      const { direction } = this.receiver as unknown as { direction: string };
      sent.push({ from: direction, message: message.slice() });
      originalSend.call(this, message);
    });
    await connectPair(AuthenticationMode.InitializerIdentity, new AesEncryptionProvider());

    // A record is its 4-byte length and that many bytes; no plaintext auth packet reads as one.
    const isRecord = (m: Uint8Array): boolean =>
      m.length > 4 && new DataView(m.buffer, m.byteOffset).getUint32(0) === m.length - 4;
    const handshake = sent.slice(0, 4).map(({ from, message }) => `${from}:${isRecord(message) ? "record" : "plain"}`);
    expect(handshake).toEqual(["initiator:plain", "responder:plain", "initiator:plain", "responder:record"]);
  });

  it("is negotiated afresh when an encrypted connection reconnects", async () => {
    const { connection, proxy } = await connectPair(
      AuthenticationMode.InitializerIdentity,
      new AesEncryptionProvider(),
    );
    expect(await proxy.greet("before")).toBe("Hello before");
    connection.autoReconnect = true;
    const internals = connection as unknown as { symetricCipher: unknown; closeTransport(): void };
    const first = internals.symetricCipher;
    const reconnected = new Promise<void>((resolve) => connection.onReconnected.add(() => resolve()));
    internals.closeTransport();
    await reconnected;
    expect(internals.symetricCipher).not.toBe(first);
    expect(await proxy.greet("after")).toBe("Hello after");
  });
});
