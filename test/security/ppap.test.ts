import { afterEach, describe, expect, it } from "vitest";
import { t } from "../../src/data/descriptors.js";
import { EpConnection } from "../../src/protocol/EpConnection.js";
import { EpServer } from "../../src/protocol/EpServer.js";
import { Export } from "../../src/resource/decorators.js";
import { Resource } from "../../src/resource/Resource.js";
import { Warehouse } from "../../src/resource/Warehouse.js";
import { AuthenticationMode } from "../../src/security/AuthenticationMode.js";
import { EncryptionMode } from "../../src/security/EncryptionMode.js";
import { AesEncryptionProvider } from "../../src/security/cryptography/index.js";
import {
  InMemoryPpapRegistrationStore,
  PpapAuthenticationProvider,
  PpapKdfProfile,
  PpapLocalIdentity,
  PpapRegistrationRecord,
} from "../../src/security/providers/ppap/index.js";
import { MemoryStore } from "../../src/stores/MemoryStore.js";

class Greeter extends Resource {
  @Export(t.string, [t.string])
  greet(name: string): string {
    return `Hello ${name}`;
  }
}

// The least the profile allows, so that a test derives a key in a few milliseconds.
const profile = new PpapKdfProfile(PpapKdfProfile.Argon2Version13, 8 * 1024, 1, 1);
const domain = "test";
const cleanup: (() => unknown)[] = [];

afterEach(async () => {
  for (const close of cleanup.splice(0).reverse()) await close();
});

async function serve(
  registrations: InMemoryPpapRegistrationStore,
  localIdentity: PpapLocalIdentity | null = null,
): Promise<{ endpoint: string; greeterId: number; warehouse: Warehouse; server: EpServer }> {
  const warehouse = new Warehouse();
  await warehouse.put("sys", new MemoryStore());
  const greeter = await warehouse.put("sys/greeter", new Greeter());
  warehouse.registerAuthenticationProvider(new PpapAuthenticationProvider({ registrations, localIdentity }));
  warehouse.registerEncryptionProvider(new AesEncryptionProvider());
  await warehouse.open();
  const server = await EpServer.listen({ port: 0, warehouse });
  cleanup.push(() => server.close());
  return { endpoint: `ws://127.0.0.1:${server.port}`, greeterId: greeter.instance!.id, warehouse, server };
}

async function connect(
  endpoint: string,
  provider: PpapAuthenticationProvider,
  options: Record<string, unknown> = {},
): Promise<EpConnection> {
  const warehouse = new Warehouse();
  warehouse.registerEncryptionProvider(new AesEncryptionProvider());
  const client = await EpConnection.connect(endpoint, warehouse, {
    authenticationMode: AuthenticationMode.InitializerIdentity,
    encryptionMode: EncryptionMode.EncryptWithSessionKey,
    domain,
    authenticationProvider: provider,
    ...options,
  });
  cleanup.push(() => client.close());
  return client;
}

const passwordProvider = (password: string, identity = "alice"): PpapAuthenticationProvider =>
  new PpapAuthenticationProvider({ localIdentity: PpapLocalIdentity.fromPassword(identity, password, profile) });

describe("PPAP between two TypeScript nodes", () => {
  it("signs a password identity in, serves it, and replaces its registration", async () => {
    const registrations = new InMemoryPpapRegistrationStore();
    const first = PpapRegistrationRecord.fromPassword(domain, "alice", "correct horse", 1, null, profile);
    registrations.addOrUpdate(domain, first);
    const { endpoint, greeterId, warehouse, server } = await serve(registrations);

    const client = await connect(endpoint, passwordProvider("correct horse"));
    expect(client.isAuthenticated).toBe(true);
    expect([...server.connections][0]!.session.remoteIdentity).toBe("alice");
    const proxy = (await client.attach(greeterId, warehouse.getTypeDef(Greeter))) as {
      greet(name: string): PromiseLike<string>;
    };
    expect(await proxy.greet("Ahmed")).toBe("Hello Ahmed");

    // Every session replaces the key the password stands for.
    const second = registrations.get(domain, "alice")!;
    expect(second.version).toBe(2);
    expect(second.nonce).not.toEqual(first.nonce);
    expect(second.encapsulationKey).not.toEqual(first.encapsulationKey);

    // And the same password signs in against the new one.
    client.close();
    const again = await connect(endpoint, passwordProvider("correct horse"));
    expect(again.isAuthenticated).toBe(true);
    expect(registrations.get(domain, "alice")!.version).toBe(3);
  });

  it("refuses a wrong password and leaves the registration as it was", async () => {
    const registrations = new InMemoryPpapRegistrationStore();
    registrations.addOrUpdate(domain, PpapRegistrationRecord.fromPassword(domain, "alice", "correct horse", 1, null, profile));
    const { endpoint } = await serve(registrations);

    await expect(connect(endpoint, passwordProvider("wrong horse"))).rejects.toThrow();
    expect(registrations.get(domain, "alice")!.version).toBe(1);
  });

  it("refuses an identity that is not registered", async () => {
    const registrations = new InMemoryPpapRegistrationStore();
    registrations.addOrUpdate(domain, PpapRegistrationRecord.fromPassword(domain, "alice", "correct horse", 1, null, profile));
    const { endpoint } = await serve(registrations);
    await expect(connect(endpoint, passwordProvider("correct horse", "mallory"))).rejects.toThrow();
  });

  it("refuses a session that is not encrypted", async () => {
    const registrations = new InMemoryPpapRegistrationStore();
    registrations.addOrUpdate(domain, PpapRegistrationRecord.fromPassword(domain, "alice", "correct horse", 1, null, profile));
    const { endpoint } = await serve(registrations);
    await expect(
      connect(endpoint, passwordProvider("correct horse"), { encryptionMode: EncryptionMode.None }),
    ).rejects.toThrow();
    expect(registrations.get(domain, "alice")!.version).toBe(1);
  });

  it("signs a static key in without changing its registration", async () => {
    const identity = PpapLocalIdentity.createStatic("device-7");
    const registrations = new InMemoryPpapRegistrationStore();
    registrations.addOrUpdate(domain, PpapRegistrationRecord.fromLocalIdentity(domain, identity));
    const { endpoint } = await serve(registrations);

    const client = await connect(endpoint, new PpapAuthenticationProvider({ localIdentity: identity }));
    expect(client.isAuthenticated).toBe(true);
    expect(registrations.get(domain, "device-7")!.version).toBe(1);
  });

  it("authenticates both sides, each against the other's registration", async () => {
    const serverRegistrations = new InMemoryPpapRegistrationStore();
    serverRegistrations.addOrUpdate(domain, PpapRegistrationRecord.fromPassword(domain, "alice", "correct horse", 1, null, profile));
    const serverIdentity = PpapLocalIdentity.fromPassword("node-a", "the node's own", profile);
    const { endpoint } = await serve(serverRegistrations, serverIdentity);

    const clientRegistrations = new InMemoryPpapRegistrationStore();
    clientRegistrations.addOrUpdate(domain, PpapRegistrationRecord.fromLocalIdentity(domain, serverIdentity));
    const client = await connect(
      endpoint,
      new PpapAuthenticationProvider({
        localIdentity: PpapLocalIdentity.fromPassword("alice", "correct horse", profile),
        registrations: clientRegistrations,
      }),
      { authenticationMode: AuthenticationMode.DualIdentity },
    );
    expect(client.isAuthenticated).toBe(true);
    expect(client.session.remoteIdentity).toBe("node-a");
    // Both registrations were replaced, each on the side that verifies it.
    expect(serverRegistrations.get(domain, "alice")!.version).toBe(2);
    expect(clientRegistrations.get(domain, "node-a")!.version).toBe(2);
  });
});
