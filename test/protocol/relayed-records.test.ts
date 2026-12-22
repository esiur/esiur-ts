import { afterEach, describe, expect, it } from "vitest";
import { TruTypeDef } from "../../src/data/Tru.js";
import { t, typedList } from "../../src/data/descriptors.js";
import { StreamMode } from "../../src/data/types/StreamMode.js";
import { EpConnection } from "../../src/protocol/EpConnection.js";
import type { EpResource } from "../../src/protocol/EpResource.js";
import { EpServer } from "../../src/protocol/EpServer.js";
import { Export, event } from "../../src/resource/decorators.js";
import { defineEnum, enumValue } from "../../src/resource/enums.js";
import { Record } from "../../src/resource/records.js";
import { Resource } from "../../src/resource/Resource.js";
import { Warehouse } from "../../src/resource/Warehouse.js";
import { ActionType } from "../../src/security/permissions/ActionType.js";
import type { IPermissionsManager } from "../../src/security/permissions/IPermissionsManager.js";
import { Ruling } from "../../src/security/permissions/Ruling.js";
import { MemoryStore } from "../../src/stores/MemoryStore.js";

// Records of another node through a relay, which does not know their classes: the relay serves
// their definitions under ids of its own, and writes the records it received as those types.

class AllowAll implements IPermissionsManager {
  readonly managerCategory = "permissions" as const;
  readonly settings = undefined;
  hideTypes = false;
  applicable(_resource: unknown, _session: unknown, action: ActionType): Ruling {
    return this.hideTypes && action === ActionType.ViewTypeDef ? Ruling.Denied : Ruling.Allowed;
  }
  initialize(): boolean {
    return true;
  }
}

const cleanup: (() => unknown)[] = [];
afterEach(async () => {
  for (const end of cleanup.splice(0).reverse()) await end();
});

async function host(): Promise<Warehouse & { permissions: AllowAll }> {
  const warehouse = new Warehouse() as Warehouse & { permissions: AllowAll };
  warehouse.permissions = new AllowAll();
  warehouse.registerManager(warehouse.permissions, true);
  await warehouse.put("sys", new MemoryStore());
  await warehouse.open();
  return warehouse;
}

async function serve(warehouse: Warehouse, port = 0): Promise<EpServer> {
  const server = await EpServer.listen({ allowUnauthorized: true, port, warehouse });
  cleanup.push(() => server.close());
  return server;
}

async function connect(server: EpServer, warehouse = new Warehouse()): Promise<EpConnection> {
  const client = await EpConnection.connect(`ws://127.0.0.1:${server.port}`, warehouse);
  cleanup.push(() => client.close());
  return client;
}

/** Records of the relay, which take the type ids that the records of the origin have there. */
class Filler1 extends Record {
  @Export(t.string) accessor wrong1 = "";
}
class Filler2 extends Record {
  @Export(t.string) accessor wrong2 = "";
}
class Filler3 extends Record {
  @Export(t.string) accessor wrong3 = "";
}

type Proxy = EpResource & { [key: string]: any };

async function relayed() {
  const origin = await host();
  const Color = defineEnum("Color", { Red: 10, Green: 20 });
  const color = new TruTypeDef(false, origin.getLocalTypeDefByEnum(Color));

  class Point extends Record {
    @Export(t.i32) accessor x = 0;
    @Export(t.string) accessor label = "";
    @Export(color) accessor color = enumValue(Color, 20);
  }
  const pointType = new TruTypeDef(false, origin.getLocalTypeDefByType(Point));

  class Line extends Record {
    @Export(pointType) accessor from = point(1);
    @Export(t.list(pointType)) accessor points: unknown = [];
  }
  const lineType = new TruTypeDef(false, origin.getLocalTypeDefByType(Line));

  function point(x: number): Point {
    return Object.assign(new Point(), { x, label: `p${x}` });
  }

  const received: unknown[] = [];
  class Model extends Resource {
    @Export(pointType) accessor at: unknown = point(5);
    @Export(lineType) accessor line: unknown = Object.assign(new Line(), {
      points: typedList(pointType, [point(2), point(3)]),
    });
    @Export(t.list(pointType)) accessor all: unknown = typedList(pointType, [point(7), point(8)]);
    @Export(t.dynamic) accessor any: unknown = point(9);
    @Export(pointType) moved = event<unknown>();

    @Export(pointType, [pointType])
    shift(value: Point): Point {
      received.push(value);
      return point(value.x + 1);
    }
    @Export(t.dynamic, [t.dynamic])
    echo(value: unknown): unknown {
      received.push(value);
      return value;
    }
    @Export(pointType, [t.i32], { streamMode: StreamMode.Pull })
    async *path(count: number): AsyncGenerator<Point> {
      for (let i = 0; i < count; i++) yield point(i);
    }
  }
  const model = new Model();
  await origin.put("sys/model", model);

  const relay = await host();
  for (const filler of [Filler1, Filler2, Filler3]) relay.getLocalTypeDefByType(filler);
  const upstream = await connect(await serve(origin), relay);
  const held = (await upstream.get("sys/model")) as EpResource;
  await relay.put("sys/relay", upstream.getAttachedResource(held.instanceId)!);
  const server = await serve(relay);
  const client = await connect(server);
  return { Point, point, model, received, relay, server, client, upstream };
}

const p = (x: number) => ({ x, label: `p${x}`, color: 20 });

describe("records of another node through a relay", () => {
  it("are read in properties, alone, nested, in a list and where any value is declared", async () => {
    const { client } = await relayed();
    const proxy = (await client.get("sys/relay")) as Proxy;
    expect(proxy.at).toEqual(p(5));
    expect(proxy.line).toEqual({ from: p(1), points: [p(2), p(3)] });
    expect(proxy.all).toEqual([p(7), p(8)]);
    expect(proxy.any).toEqual(p(9));
  });

  it("keep their type names in the definition of the resource", async () => {
    const { client } = await relayed();
    const proxy = (await client.get("sys/relay")) as Proxy;
    expect(proxy.typeDef.getPropertyByName("at")!.valueType!.toString()).toBe("Point");
    expect(proxy.typeDef.getPropertyByName("line")!.valueType!.toString()).toBe("Line");
  });

  it("are passed as arguments and returned", async () => {
    const { client, received, Point } = await relayed();
    const proxy = (await client.get("sys/relay")) as Proxy;
    expect(await proxy.shift({ x: 4, label: "a", color: 10 })).toEqual(p(5));
    expect(received[0]).toBeInstanceOf(Point);
    expect((received[0] as { x: number; label: string }).x).toBe(4);

    // One received is sent back as its own type where any value is declared.
    expect(await proxy.echo(proxy.at)).toEqual(p(5));
    expect(received[1]).toBeInstanceOf(Point);
  });

  it("are written to a property, and arrive in its updates", async () => {
    const { client, model, point, Point } = await relayed();
    const proxy = (await client.get("sys/relay")) as Proxy;
    model.at = point(6);
    await expect.poll(() => proxy.at).toEqual(p(6));
    await proxy.setProperty("at", { x: 11, label: "p11", color: 20 });
    await expect.poll(() => (model.at as { x: number }).x).toBe(11);
    expect(model.at).toBeInstanceOf(Point);
  });

  it("are the argument of an event", async () => {
    const { client, model, point } = await relayed();
    const proxy = (await client.get("sys/relay")) as Proxy;
    const seen: unknown[] = [];
    proxy.on("moved", (value: unknown) => seen.push(value));
    // Until the subscription has passed the relay, nothing arrives.
    await expect
      .poll(() => {
        model.moved.emit(point(3));
        return seen[0];
      })
      .toEqual(p(3));
  });

  it("are the items of a stream", async () => {
    const { client } = await relayed();
    const proxy = (await client.get("sys/relay")) as Proxy;
    const items: unknown[] = [];
    for await (const item of proxy.path(3)) items.push(item);
    expect(items).toEqual([p(0), p(1), p(2)]);
  });

  it("pass two relays", async () => {
    const { client } = await relayed();
    const second = await host();
    second.getLocalTypeDefByType(Filler1);
    client.warehouse = second;
    const held = (await client.get("sys/relay")) as EpResource;
    await second.put("sys/again", client.getAttachedResource(held.instanceId)!);
    const last = await connect(await serve(second));
    const proxy = (await last.get("sys/again")) as Proxy;
    expect(proxy.line).toEqual({ from: p(1), points: [p(2), p(3)] });
    expect(await proxy.shift({ x: 1, label: "", color: 10 })).toEqual(p(2));
  });

  it("are not described to a peer that may not view types", async () => {
    const { client, relay } = await relayed();
    const proxy = (await client.get("sys/relay")) as Proxy;
    const { typeDef } = proxy.typeDef.getPropertyByName("at")!.valueType as TruTypeDef;
    relay.permissions.hideTypes = true;
    const other = await connect(await serve(relay));
    await expect(other.fetchTypeDefById(typeDef.id)).rejects.toThrow();
  });

  it("keep their definitions when a client validates the ones it holds", async () => {
    const { server, client } = await relayed();
    const proxy = (await client.get("sys/relay")) as Proxy;
    const { typeDef } = proxy.typeDef.getPropertyByName("at")!.valueType as TruTypeDef;
    const again = await connect(server, client.warehouse!);
    // The same object: the relay answered that the definition is unchanged.
    expect(await again.fetchTypeDefById(typeDef.id)).toBe(typeDef);
  });
});
