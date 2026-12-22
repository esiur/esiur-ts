import { afterEach, describe, expect, it } from "vitest";
import { EpConnection } from "../../src/protocol/EpConnection.js";
import { EpServer } from "../../src/protocol/EpServer.js";
import type { EpResource, PropertyWriteFailure, RemotePropertyChange } from "../../src/protocol/EpResource.js";
import { Resource } from "../../src/resource/Resource.js";
import { Export } from "../../src/resource/decorators.js";
import { Warehouse } from "../../src/resource/Warehouse.js";
import { MemoryStore } from "../../src/stores/MemoryStore.js";
import { t } from "../../src/data/descriptors.js";
import { ActionType } from "../../src/security/permissions/ActionType.js";
import { Ruling } from "../../src/security/permissions/Ruling.js";
import type { IPermissionsManager } from "../../src/security/permissions/IPermissionsManager.js";
import { DeclaredTypeError } from "../../src/resource/declaredEncoding.js";

class Settings extends Resource {
  @Export(t.i32) accessor level = 1;
  @Export(t.i32) accessor locked = 1;
  // Names an EpResource member shadows on the proxy.
  @Export(t.string) accessor link = "the link property";
  @Export(t.string, [t.string]) on(name: string): string {
    return `on ${name}`;
  }
}

/** Properties may be set, except `locked`. */
class WriteManager implements IPermissionsManager {
  readonly managerCategory = "permissions" as const;
  readonly settings = undefined;
  applicable(_resource: unknown, _session: unknown, action: ActionType, member: { name?: string } | null): Ruling {
    if (action !== ActionType.SetProperty) return Ruling.DontCare;
    return member?.name === "locked" ? Ruling.Denied : Ruling.Allowed;
  }
  initialize(): boolean {
    return true;
  }
}

const cleanups: Array<() => unknown> = [];
afterEach(async () => {
  while (cleanups.length) await cleanups.pop()!();
});

type SettingsProxy = EpResource & { level: number; locked: number };

async function start() {
  const warehouse = new Warehouse();
  warehouse.registerManager(new WriteManager(), true);
  await warehouse.put("sys", new MemoryStore());
  const settings = await warehouse.put("sys/settings", new Settings());
  await warehouse.open();
  const server = await EpServer.listen({ allowUnauthorized: true, port: 0, warehouse });
  const client = await EpConnection.connect(`ws://127.0.0.1:${server.port}`);
  cleanups.push(async () => {
    client.close();
    const closing = server.close();
    for (const connection of [...server.connections]) connection.close();
    await closing;
  });
  const proxy = (await client.get("sys/settings")) as SettingsProxy;
  const changes: RemotePropertyChange[] = [];
  const failures: PropertyWriteFailure[] = [];
  proxy.propertyModified.add((change) => changes.push(change));
  proxy.propertyWriteFailed.add((failure) => failures.push(failure));
  return { settings, client, proxy, changes, failures };
}

async function waitFor(predicate: () => boolean, timeoutMs = 2000): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (predicate()) return;
    await new Promise((resolve) => setTimeout(resolve, 5));
  }
  expect(predicate()).toBe(true);
}

describe("awaitable property writes", () => {
  it("resolves setProperty once the node accepted the write", async () => {
    const { settings, proxy, changes } = await start();
    const written = proxy.setProperty("level", 5);
    expect(proxy.level).toBe(5); // optimistic
    expect(changes[0]).toMatchObject({ name: "level", value: 5, local: "write" });
    await written;
    expect(settings.level).toBe(5);
    expect(proxy.level).toBe(5);
  });

  it("rejects setProperty with the node's error and rolls the value back", async () => {
    const { settings, proxy, changes, failures } = await start();
    const written = proxy.setProperty("locked", 3);
    expect(proxy.locked).toBe(3);
    await expect(written).rejects.toMatchObject({ message: expect.stringContaining("WriteManager") });
    expect(proxy.locked).toBe(1);
    expect(settings.locked).toBe(1);
    expect(changes.map((c) => [c.value, c.local])).toEqual([
      [3, "write"],
      [1, "rollback"],
    ]);
    expect(failures).toHaveLength(1);
    expect(failures[0]).toMatchObject({ name: "locked", value: 3, previous: 1, rolledBack: true });
  });

  it("rolls back a write made by assignment and reports it with propertyWriteFailed", async () => {
    // A setter that throws is covered against the .NET node in interop/arguments.test.ts.
    const { proxy, failures } = await start();
    proxy.locked = 4; // the node denies it
    expect(proxy.locked).toBe(4);
    await waitFor(() => failures.length === 1);
    expect(proxy.locked).toBe(1);
    expect(failures[0]).toMatchObject({ name: "locked", value: 4, previous: 1, rolledBack: true });
    expect(failures[0].error.message).toContain("WriteManager");
  });

  it("keeps a newer value that arrived before the failure", async () => {
    const { proxy, failures } = await start();
    const written = proxy.setProperty("locked", 3);
    // The node's value arrives (here: an attach snapshot) before the refusal.
    proxy.setPropertySnapshot(proxy.typeDef.getPropertyByName("locked")!.index, 9, undefined, 7);
    await expect(written).rejects.toBeDefined();
    expect(proxy.locked).toBe(7);
    expect(failures[0]).toMatchObject({ rolledBack: false });
  });

  it("changes nothing locally until the node accepted the write, with optimistic: false", async () => {
    const { proxy, changes } = await start();
    const written = proxy.setProperty("level", 8, { optimistic: false });
    expect(proxy.level).toBe(1);
    await written;
    expect(proxy.level).toBe(8);
    await expect(proxy.setProperty("locked", 2, { optimistic: false })).rejects.toBeDefined();
    expect(proxy.locked).toBe(1);
    expect(changes.filter((c) => c.local)).toEqual([]);
  });

  it("refuses a value of the wrong type before sending", async () => {
    const { proxy } = await start();
    expect(() => proxy.setProperty("level", 1.5)).toThrow(DeclaredTypeError);
    expect(() => {
      proxy.level = 2 ** 40;
    }).toThrow(/out of the range/);
    expect(proxy.level).toBe(1);
  });
});

describe("members an EpResource member shadows", () => {
  it("are read with getProperty and called with call", async () => {
    const { proxy } = await start();
    // `link` and `on` are EpResource members: the proxy gives those.
    expect(typeof (proxy as unknown as { on: unknown }).on).toBe("function");
    expect(proxy.link).not.toBe("the link property");
    expect(proxy.getProperty("link")).toBe("the link property");
    expect(await proxy.call("on", "mail")).toBe("on mail");
    await proxy.setProperty("link", "changed");
    expect(proxy.getProperty("link")).toBe("changed");
    expect(() => proxy.getProperty("nothing")).toThrow(/has no property `nothing`/);
    expect(() => proxy.call("nothing")).toThrow(/has no function `nothing`/);
  });
});
