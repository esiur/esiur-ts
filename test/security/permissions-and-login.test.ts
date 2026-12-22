import { afterEach, describe, expect, it } from "vitest";
import { merge, stringToBytes } from "../../src/data/DC.js";
import { t } from "../../src/data/descriptors.js";
import { EpConnection } from "../../src/protocol/EpConnection.js";
import { EpServer } from "../../src/protocol/EpServer.js";
import {
  AutoDelivered,
  Export,
  PermissionsManager,
  event,
  type EventSource,
} from "../../src/resource/decorators.js";
import type { IResource } from "../../src/resource/IResource.js";
import { Resource } from "../../src/resource/Resource.js";
import type { MemberTemplate } from "../../src/resource/template.js";
import { Warehouse } from "../../src/resource/Warehouse.js";
import { AuthenticationMode } from "../../src/security/AuthenticationMode.js";
import { ActionType } from "../../src/security/permissions/ActionType.js";
import type { IPermissionsManager } from "../../src/security/permissions/IPermissionsManager.js";
import { Ruling } from "../../src/security/permissions/Ruling.js";
import {
  IdentityPassword,
  PasswordAuthenticationHandler,
  PasswordAuthenticationProvider,
  PasswordHash,
} from "../../src/security/providers/index.js";
import { MemoryStore } from "../../src/stores/MemoryStore.js";

class Vault extends Resource {
  @Export(t.string) accessor label = "label";
  @Export(t.string) accessor secret = "secret";
  @Export(t.string) @AutoDelivered() opened: EventSource<string> = event<string>();
  @Export(t.string) @AutoDelivered() audited: EventSource<string> = event<string>();
}

/** Denies reading `secret`, receiving `audited`, and attaching anything named `hidden`. */
class Rules implements IPermissionsManager {
  readonly managerCategory = "permissions" as const;
  readonly settings = undefined;
  applicable(resource: IResource | null, _session: unknown, action: ActionType, member: MemberTemplate | null): Ruling {
    if (action === ActionType.GetProperty && member?.name === "secret") return Ruling.Denied;
    if (action === ActionType.ReceiveEvent && member?.name === "audited") return Ruling.Denied;
    if (action === ActionType.Attach && resource?.instance?.name === "hidden") return Ruling.Denied;
    return Ruling.DontCare;
  }
  initialize(): boolean {
    return true;
  }
}

class AdminOnly implements IPermissionsManager {
  readonly managerCategory = "permissions" as const;
  readonly settings = undefined;
  applicable(): Ruling {
    return Ruling.Denied;
  }
  initialize(): boolean {
    return true;
  }
}

@PermissionsManager(AdminOnly)
class Admin extends Resource {
  @Export(t.i32)
  static shutdown(): number {
    return 1;
  }
}

class Open extends Resource {
  @Export(t.i32)
  static ping(): number {
    return 1;
  }
}

const cleanup: (() => unknown)[] = [];
afterEach(async () => {
  for (const end of cleanup.splice(0).reverse()) await end();
});

async function start() {
  const warehouse = new Warehouse();
  warehouse.registerManager(new Rules(), true);
  warehouse.registerManager(new AdminOnly());
  await warehouse.put("sys", new MemoryStore());
  const vault = await warehouse.put("sys/vault", new Vault());
  await warehouse.put("sys/hidden", new Vault());
  await warehouse.open();
  const server = await EpServer.listen({ port: 0, warehouse });
  cleanup.push(() => server.close());
  const connection = await EpConnection.connect(`ws://127.0.0.1:${server.port}`);
  cleanup.push(() => connection.close());
  return { warehouse, vault, connection };
}

const settle = (): Promise<void> => new Promise((resolve) => setTimeout(resolve, 100));

describe("a peer that may attach a resource", () => {
  it("is not sent a property it may not read, at attach or afterwards", async () => {
    const { vault, connection } = await start();
    const remote = (await connection.get("sys/vault")) as unknown as { label: string; secret: unknown };

    expect(remote.label).toBe("label");
    expect(remote.secret ?? null).toBeNull();

    vault.secret = "changed";
    vault.label = "renamed";
    await settle();
    expect(remote.label).toBe("renamed");
    expect(remote.secret ?? null).toBeNull();
  });

  it("is not sent an event it may not receive", async () => {
    const { vault, connection } = await start();
    const remote = (await connection.get("sys/vault")) as unknown as {
      on(name: string, listener: (value: unknown) => void): void;
    };
    const received: string[] = [];
    remote.on("opened", (value) => received.push(`opened:${String(value)}`));
    remote.on("audited", (value) => received.push(`audited:${String(value)}`));

    vault.audited.emit("a");
    vault.opened.emit("b");
    await settle();
    expect(received).toEqual(["opened:b"]);
  });

  it("is told a resource it may not attach is not there", async () => {
    const { connection } = await start();
    await expect(connection.get("sys/hidden")).rejects.toBeTruthy();
  });
});

describe("a static call", () => {
  it("is refused by the managers of the class that declares the function", async () => {
    const { warehouse, connection } = await start();
    const admin = warehouse.getLocalTypeDefByType(Admin);
    const open = warehouse.getLocalTypeDefByType(Open);

    expect(await connection.staticCall(open.id, warehouse.getTypeDef(Open).getFunctionByName("ping")!.index)).toBe(1);
    await expect(
      connection.staticCall(admin.id, warehouse.getTypeDef(Admin).getFunctionByName("shutdown")!.index),
    ).rejects.toBeTruthy();
  });
});

const PASSWORD = stringToBytes("pw");
const SALT = Uint8Array.of(1, 2, 3);

class Accounts extends PasswordAuthenticationProvider {
  constructor(private readonly accept: () => boolean | Promise<boolean>) {
    super();
  }
  override getSelfIdentityAndCredential(): IdentityPassword {
    return new IdentityPassword("alice", PASSWORD);
  }
  override getSelfCredential(): Uint8Array {
    return PASSWORD;
  }
  override getHostedAccountCredential(): PasswordHash {
    return new PasswordHash(PasswordAuthenticationHandler.computeSha3(merge(PASSWORD, SALT)), SALT);
  }
  override login(): never {
    return this.accept() as never;
  }
}

async function signIn(accept: () => boolean | Promise<boolean>): Promise<EpConnection> {
  const warehouse = new Warehouse();
  await warehouse.put("sys", new MemoryStore());
  warehouse.registerAuthenticationProvider(new Accounts(accept));
  await warehouse.open();
  const server = await EpServer.listen({ port: 0, warehouse, allowUnauthorized: false });
  cleanup.push(() => server.close());
  const connection = await EpConnection.connect(`ws://127.0.0.1:${server.port}`, {
    authenticationMode: AuthenticationMode.InitializerIdentity,
    identity: "alice",
    authenticationProvider: new Accounts(() => true),
  });
  cleanup.push(() => connection.close());
  return connection;
}

describe("a session whose credentials are right", () => {
  it("is established when the provider's login accepts it", async () => {
    expect((await signIn(() => true)).isAuthenticated).toBe(true);
    expect((await signIn(() => Promise.resolve(true))).isAuthenticated).toBe(true);
  });

  it("is refused when the provider's login refuses it", async () => {
    await expect(signIn(() => false)).rejects.toBeTruthy();
    await expect(signIn(() => Promise.resolve(false))).rejects.toBeTruthy();
    await expect(
      signIn(() => {
        throw new Error("disabled");
      }),
    ).rejects.toBeTruthy();
  });
});
