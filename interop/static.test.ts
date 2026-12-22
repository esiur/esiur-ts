import { execFile } from "node:child_process";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";
import { afterEach, describe, expect, it } from "vitest";
import { AsyncStreamReply } from "../src/core/AsyncStreamReply.js";
import { t } from "../src/data/descriptors.js";
import { StreamMode } from "../src/data/types/StreamMode.js";
import { EpConnection } from "../src/protocol/EpConnection.js";
import type { EpResource } from "../src/protocol/EpResource.js";
import { EpServer } from "../src/protocol/EpServer.js";
import { Export } from "../src/resource/decorators.js";
import { Resource } from "../src/resource/Resource.js";
import { Warehouse } from "../src/resource/Warehouse.js";
import type { IPermissionsManager } from "../src/security/permissions/IPermissionsManager.js";
import { Ruling } from "../src/security/permissions/Ruling.js";
import { MemoryStore } from "../src/stores/MemoryStore.js";

/** Static functions of the real C# node (interop/StaticProbe.cs). */
class AllowAll implements IPermissionsManager {
  readonly managerCategory = "permissions" as const;
  readonly settings = undefined;
  applicable(): Ruling {
    return Ruling.Allowed;
  }
  initialize(): boolean {
    return true;
  }
}

/** Has at the relay the type id that StaticProbe has at the C# node, and functions at its indexes. */
class Other extends Resource {
  @Export(t.i32, [t.i32]) static a(): number {
    return -1;
  }
  @Export(t.i32, [t.i32]) static b(): number {
    return -1;
  }
  @Export(t.i32, [t.i32]) static c(): number {
    return -1;
  }
}

const execFileAsync = promisify(execFile);

type Proxy = EpResource & Record<string, (...args: unknown[]) => unknown>;

async function all(stream: unknown): Promise<number[]> {
  expect(stream).toBeInstanceOf(AsyncStreamReply);
  const items: number[] = [];
  for await (const item of stream as AsyncStreamReply<number>) items.push(Number(item));
  return items;
}

describe("static functions of a C# node", () => {
  const configuredPort = process.env.ESIUR_INTEROP_PORT;
  const endpoint = configuredPort == null ? "ws://127.0.0.1" : `ws://127.0.0.1:${configuredPort}`;
  const cleanup: (() => unknown)[] = [];
  afterEach(async () => {
    for (const end of cleanup.splice(0).reverse()) await end();
  });

  async function connect(address: string): Promise<EpConnection> {
    const client = await EpConnection.connect(address, new Warehouse());
    cleanup.push(() => client.close());
    return client;
  }

  async function byName(probe: Proxy): Promise<void> {
    expect(await probe.Twice(4)).toBe(8);
    expect(await probe.call("Twice", 5)).toBe(10);
    expect(await probe.callWith("Twice", [6], { deadline: 5000 })).toBe(12);
    expect(await probe.Plain(4)).toBe(5);
    expect(await all(probe.Count(3))).toEqual([1, 2, 3]);
    expect(await all(probe.call("Count", 4))).toEqual([1, 2, 3, 4]);
    expect(await all(probe.callWith("Count", [2], { deadline: 5000 }))).toEqual([1, 2]);
  }

  it("are called by name", async () => {
    const client = await connect(endpoint);
    await byName((await client.get("sys/static")) as Proxy);
  });

  it("are called by type id, and through the resource by index", async () => {
    const client = await connect(endpoint);
    const probe = (await client.get("sys/static")) as Proxy;
    const index = (name: string): number => probe.typeDef.getFunctionByName(name)!.index;
    expect(await client.staticCall(probe.typeDefId!, index("Twice"), 4)).toBe(8);
    expect(await all(client.staticStreamCall(StreamMode.Pull, probe.typeDefId!, index("Count"), 3))).toEqual([1, 2, 3]);

    expect(await probe.invoke(index("Twice"), [4])).toBe(8);
    expect(await all(probe.invokeStream(index("Count"), [3], StreamMode.Pull))).toEqual([1, 2, 3]);
  });

  /** A TypeScript node that relays sys/static as sys/relay. */
  async function relay(): Promise<{ address: string; warehouse: Warehouse; typeId: bigint }> {
    const warehouse = new Warehouse();
    warehouse.registerManager(new AllowAll(), true);
    await warehouse.put("sys", new MemoryStore());
    await warehouse.open();
    const upstream = await EpConnection.connect(endpoint);
    cleanup.push(() => upstream.close());
    upstream.warehouse = warehouse;
    const held = (await upstream.get("sys/static")) as EpResource;
    await warehouse.put("sys/relay", upstream.getAttachedResource(held.instanceId)!);
    const server = await EpServer.listen({ allowUnauthorized: true, port: 0, warehouse });
    cleanup.push(() => server.close());

    return { address: `ws://127.0.0.1:${server.port}`, warehouse, typeId: held.typeDefId! };
  }

  it("are called by name through a TypeScript relay", async () => {
    const client = await connect((await relay()).address);
    await byName((await client.get("sys/relay")) as Proxy);
  });

  it("are called by a C# client through a TypeScript relay that uses the type id for another class", async () => {
    const { address, warehouse, typeId } = await relay();
    for (let id = warehouse.getLocalTypeDefByType(class Filler extends Resource {}).id + 1n; id < typeId; id++)
      warehouse.getLocalTypeDefByType(class Filler extends Resource {});
    expect(warehouse.getLocalTypeDefByType(Other).id).toBe(typeId);
    await warehouse.put("sys/other", new Other());

    const assembly = fileURLToPath(new URL("./bin/Release/net10.0/InteropServer.dll", import.meta.url));
    const { stdout } = await execFileAsync("dotnet", [assembly], {
      env: { ...process.env, ESIUR_INTEROP_CLIENT_ENDPOINT: address, ESIUR_INTEROP_CLIENT_MODE: "static" },
      timeout: 15_000,
    });
    expect(stdout).toContain("ESIUR-DOTNET-STATIC-OK");
  }, 20_000);
});
