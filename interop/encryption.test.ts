import { execFile } from "node:child_process";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";
import { afterEach, describe, expect, it } from "vitest";
import type { AsyncException } from "../src/core/AsyncException.js";
import { ExceptionCode } from "../src/core/ExceptionCode.js";
import { merge, stringToBytes } from "../src/data/DC.js";
import { t } from "../src/data/descriptors.js";
import { EpConnection } from "../src/protocol/EpConnection.js";
import { EpServer } from "../src/protocol/EpServer.js";
import { Export } from "../src/resource/decorators.js";
import { Resource } from "../src/resource/Resource.js";
import { Warehouse } from "../src/resource/Warehouse.js";
import { AuthenticationMode } from "../src/security/AuthenticationMode.js";
import { EncryptionMode } from "../src/security/EncryptionMode.js";
import { AesEncryptionProvider } from "../src/security/cryptography/AesEncryptionProvider.js";
import {
  IdentityPassword,
  PasswordAuthenticationHandler,
  PasswordAuthenticationProvider,
  PasswordHash,
} from "../src/security/providers/index.js";
import { MemoryStore } from "../src/stores/MemoryStore.js";

const PASSWORD = stringToBytes("interop password");
const SALT = Uint8Array.of(4, 5, 6);

class Account extends PasswordAuthenticationProvider {
  constructor(private readonly identity = "accepted") {
    super();
  }
  override getSelfIdentityAndCredential(): IdentityPassword {
    return new IdentityPassword(this.identity, PASSWORD);
  }
  override getSelfCredential(): Uint8Array {
    return PASSWORD;
  }
  override getHostedAccountCredential(identity: string): PasswordHash {
    return identity === "accepted"
      ? new PasswordHash(PasswordAuthenticationHandler.computeSha3(merge(PASSWORD, SALT)), SALT)
      : new PasswordHash();
  }
}

class Secure extends Resource {
  @Export(t.string, [t.string])
  echo(text: string): string {
    return text;
  }
}

/**
 * AES-GCM password sessions between the two libraries. The responder's Established is the first
 * protected packet and the initiator's final handshake its last plaintext one; a side that
 * switches anywhere else cannot be read by the other.
 */
describe.each([
  ["EncryptWithSessionKey", EncryptionMode.EncryptWithSessionKey],
  ["EncryptWithSessionKeyAndAddress", EncryptionMode.EncryptWithSessionKeyAndAddress],
])("encrypted sessions ↔ C# Esiur, %s", (modeName, mode) => {
  const port = process.env.ESIUR_INTEROP_PORT;
  const endpoint = port == null ? "ws://127.0.0.1" : `ws://127.0.0.1:${port}`;
  const cleanup: Array<() => unknown> = [];
  afterEach(async () => {
    for (const fn of cleanup.splice(0).reverse()) await fn();
  });

  function open(identity: string, url = endpoint): EpConnection {
    const warehouse = new Warehouse();
    warehouse.registerEncryptionProvider(new AesEncryptionProvider());
    const connection = EpConnection.open(url, warehouse, {
      authenticationMode: AuthenticationMode.InitializerIdentity,
      authenticationProvider: new Account(identity),
      identity,
      encryptionMode: mode,
      autoReconnect: true,
      reconnectBackoff: { initialDelay: 20, jitter: 0 },
    });
    cleanup.push(() => connection.close());
    return connection;
  }

  const active = (connection: EpConnection): boolean =>
    (connection as unknown as { encryptionActive: boolean }).encryptionActive;

  async function whoAmI(connection: EpConnection): Promise<string> {
    const probe = (await connection.get("sys/session")) as unknown as { WhoAmI(): PromiseLike<string> };
    return String(await probe.WhoAmI());
  }

  it("signs in to a C# node, calls it, and does so again after a lost connection", async () => {
    const connection = open("accepted");
    await connection.untilReady();
    expect(active(connection)).toBe(true);
    expect(await whoAmI(connection)).toMatch(/^accepted\|/);

    const reconnected = new Promise<void>((resolve) => connection.onReconnected.add(() => resolve()));
    (connection as unknown as { closeTransport(): void }).closeTransport();
    await reconnected;
    expect(active(connection)).toBe(true);
    expect(await whoAmI(connection)).toMatch(/^accepted\|/);
  });

  // A TCP socket tells which address it connected to, so a host name does for both modes.
  it("signs in to a C# node by host name over TCP", async () => {
    const connection = open("accepted", port == null ? "tcp://localhost" : `tcp://localhost:${port}`);
    await connection.untilReady();
    expect(active(connection)).toBe(true);
    expect(await whoAmI(connection)).toMatch(/^accepted\|/);
  });

  it("fails at once when the C# node refuses the login", async () => {
    const started = Date.now();
    const error = await Promise.resolve(open("refused").untilReady()).then(
      () => null,
      (reason: unknown) => reason as AsyncException,
    );
    expect(error?.code).toBe(ExceptionCode.AccessDenied);
    expect(Date.now() - started).toBeLessThan(5_000);
  });

  it("serves a C# client", async () => {
    const warehouse = new Warehouse();
    await warehouse.put("sys", new MemoryStore());
    await warehouse.put("sys/secure", new Secure());
    warehouse.registerAuthenticationProvider(new Account());
    warehouse.registerEncryptionProvider(new AesEncryptionProvider());
    await warehouse.open();
    const server = await EpServer.listen({ allowedAuthenticationProviders: ["password-sha3-v1"], port: 0, warehouse, allowUnauthorized: false });
    cleanup.push(() => server.close());

    const assembly = fileURLToPath(new URL("./bin/Release/net10.0/InteropServer.dll", import.meta.url));
    const { stdout } = await promisify(execFile)("dotnet", [assembly], {
      env: {
        ...process.env,
        ESIUR_INTEROP_CLIENT_ENDPOINT: `ws://127.0.0.1:${server.port}`,
        ESIUR_INTEROP_CLIENT_MODE: "encrypted",
        ESIUR_INTEROP_ENCRYPTION_MODE: modeName,
      },
      timeout: 25_000,
    });
    expect(stdout).toContain("ESIUR-DOTNET-ENCRYPTED-OK");
  }, 30_000);
});
