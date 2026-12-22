import { execFile } from "node:child_process";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";
import { ml_kem768 } from "@noble/post-quantum/ml-kem.js";
import { afterEach, describe, expect, it } from "vitest";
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
  InMemoryPpapRegistrationStore,
  PpapAuthenticationProvider,
  PpapKdfProfile,
  PpapLocalIdentity,
  PpapRegistrationRecord,
} from "../src/security/providers/ppap/index.js";
import { MemoryStore } from "../src/stores/MemoryStore.js";

// As interop/PpapClient.cs has them.
const DOMAIN = "interop";
const IDENTITY = "ppap-user";
const PASSWORD = "interop ppap password";
const STATIC_IDENTITY = "ppap-device";
const profile = new PpapKdfProfile(PpapKdfProfile.Argon2Version13, 8 * 1024, 1, 1);

class Secure extends Resource {
  @Export(t.string, [t.string])
  echo(text: string): string {
    return text;
  }
}

/**
 * `ppap-mlkem768-v1` between the two libraries: the handshake, the session key the AES-GCM
 * records are protected with, and the protected phase that replaces the registration. A byte
 * out of place on either side fails a Finished, a record or a rotation proof.
 */
describe("PPAP ↔ C# Esiur", () => {
  const port = process.env.ESIUR_INTEROP_PORT;
  const endpoint = port == null ? "ws://127.0.0.1" : `ws://127.0.0.1:${port}`;
  const cleanup: Array<() => unknown> = [];
  afterEach(async () => {
    for (const fn of cleanup.splice(0).reverse()) await fn();
  });

  async function signIn(localIdentity: PpapLocalIdentity): Promise<EpConnection> {
    const warehouse = new Warehouse();
    warehouse.registerEncryptionProvider(new AesEncryptionProvider());
    const connection = await EpConnection.connect(endpoint, warehouse, {
      authenticationMode: AuthenticationMode.InitializerIdentity,
      authenticationProvider: new PpapAuthenticationProvider({ localIdentity }),
      encryptionMode: EncryptionMode.EncryptWithSessionKey,
      domain: DOMAIN,
    });
    cleanup.push(() => connection.close());
    return connection;
  }

  async function whoAmI(connection: EpConnection): Promise<string> {
    const probe = (await connection.get("sys/session")) as unknown as { WhoAmI(): PromiseLike<string> };
    return String(await probe.WhoAmI());
  }

  it("signs in to a C# node with a password, and again against the registration that left", async () => {
    for (let session = 0; session < 3; session++) {
      const connection = await signIn(PpapLocalIdentity.fromPassword(IDENTITY, PASSWORD, profile));
      expect((connection as unknown as { encryptionActive: boolean }).encryptionActive).toBe(true);
      expect(await whoAmI(connection)).toMatch(new RegExp(`^${IDENTITY}\\|`));
      connection.close();
    }
  });

  it("is refused by a C# node with a wrong password, and signs in after it", async () => {
    await expect(signIn(PpapLocalIdentity.fromPassword(IDENTITY, "not the password", profile))).rejects.toThrow();
    await expect(signIn(PpapLocalIdentity.fromPassword("nobody", PASSWORD, profile))).rejects.toThrow();
    const connection = await signIn(PpapLocalIdentity.fromPassword(IDENTITY, PASSWORD, profile));
    expect(await whoAmI(connection)).toMatch(new RegExp(`^${IDENTITY}\\|`));
  });

  it("signs in to a C# node with a static key", async () => {
    // The key interop/PpapClient.cs registers, from the same seed. A key for tests only.
    const { secretKey } = ml_kem768.keygen(Uint8Array.from({ length: 64 }, (_, i) => i));
    const connection = await signIn(PpapLocalIdentity.fromStaticKey(STATIC_IDENTITY, secretKey));
    expect(await whoAmI(connection)).toMatch(new RegExp(`^${STATIC_IDENTITY}\\|`));
  });

  it("serves a C# client, twice", async () => {
    const registrations = new InMemoryPpapRegistrationStore();
    registrations.addOrUpdate(DOMAIN, PpapRegistrationRecord.fromPassword(DOMAIN, IDENTITY, PASSWORD, 1, null, profile));
    const warehouse = new Warehouse();
    await warehouse.put("sys", new MemoryStore());
    await warehouse.put("sys/secure", new Secure());
    warehouse.registerAuthenticationProvider(new PpapAuthenticationProvider({ registrations }));
    warehouse.registerEncryptionProvider(new AesEncryptionProvider());
    await warehouse.open();
    const server = await EpServer.listen({ port: 0, warehouse });
    cleanup.push(() => server.close());

    const assembly = fileURLToPath(new URL("./bin/Release/net10.0/InteropServer.dll", import.meta.url));
    const { stdout } = await promisify(execFile)("dotnet", [assembly], {
      env: {
        ...process.env,
        ESIUR_INTEROP_CLIENT_ENDPOINT: `ws://127.0.0.1:${server.port}`,
        ESIUR_INTEROP_CLIENT_MODE: "ppap",
      },
      timeout: 25_000,
    });
    expect(stdout).toContain("ESIUR-DOTNET-PPAP-OK");
    expect(registrations.get(DOMAIN, IDENTITY)!.version).toBe(3);
  }, 30_000);
});
