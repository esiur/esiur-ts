import { afterEach, describe, expect, it } from "vitest";
import type { AsyncReply } from "../../src/core/AsyncReply.js";
import { AsyncStreamReply } from "../../src/core/AsyncStreamReply.js";
import { ErrorType } from "../../src/core/ErrorType.js";
import { ExceptionCode } from "../../src/core/ExceptionCode.js";
import { t } from "../../src/data/descriptors.js";
import { StreamMode } from "../../src/data/types/StreamMode.js";
import { EpPacketRequest } from "../../src/net/packets/EpPacketRequest.js";
import { EpConnection } from "../../src/protocol/EpConnection.js";
import type { EpResource } from "../../src/protocol/EpResource.js";
import { EpServer } from "../../src/protocol/EpServer.js";
import { Export } from "../../src/resource/decorators.js";
import { Resource } from "../../src/resource/Resource.js";
import { Warehouse } from "../../src/resource/Warehouse.js";
import type { IPermissionsManager } from "../../src/security/permissions/IPermissionsManager.js";
import { ActionType } from "../../src/security/permissions/ActionType.js";
import { Ruling } from "../../src/security/permissions/Ruling.js";
import { MemoryStore } from "../../src/stores/MemoryStore.js";

// Static functions: by name on a remote proxy (`proxy.name(...)`, `call`, `callWith`), by type id,
// and through a relay, which has no type id of its own for the class.

let ended = 0;

class Statics extends Resource {
  @Export(t.i32, [t.i32])
  static twice(value: number): number {
    return value * 2;
  }

  @Export(t.i32, [t.i32], { streamMode: StreamMode.Pull })
  static async *numbers(count: number): AsyncGenerator<number> {
    for (let i = 0; i < count; i++) yield i;
  }

  @Export(t.i32, [t.i32], { streamMode: StreamMode.Push })
  static *burst(count: number): Generator<number> {
    for (let i = 0; i < count; i++) yield i;
  }

  /** A pull stream with no end. */
  @Export(t.i32, [], { streamMode: StreamMode.Pull })
  static async *ticks(): AsyncGenerator<number> {
    try {
      for (let i = 0; ; i++) {
        await new Promise((resolve) => setTimeout(resolve, 5));
        yield i;
      }
    } finally {
      ended++;
    }
  }

  @Export(t.i32, [t.i32])
  plain(value: number): number {
    return value + 1;
  }
}

/** Has at the relay the type id that `Statics` has at the origin, and functions at its indexes. */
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
  @Export(t.i32, [t.i32]) static d(): number {
    return -1;
  }
  @Export(t.i32, [t.i32]) static e(): number {
    return -1;
  }
}

class AllowAll implements IPermissionsManager {
  readonly managerCategory = "permissions" as const;
  readonly settings = undefined;
  refused: unknown;
  applicable(resource: unknown, _session: unknown, action: ActionType): Ruling {
    return action === ActionType.Execute && resource != null && resource === this.refused ? Ruling.Denied : Ruling.Allowed;
  }
  initialize(): boolean {
    return true;
  }
}

type Proxy = EpResource & Record<string, (...args: unknown[]) => unknown>;

const cleanup: (() => unknown)[] = [];
afterEach(async () => {
  for (const end of cleanup.splice(0).reverse()) await end();
});

async function host(): Promise<Warehouse> {
  const warehouse = new Warehouse();
  warehouse.registerManager(new AllowAll(), true);
  await warehouse.put("sys", new MemoryStore());
  await warehouse.open();
  return warehouse;
}

async function connect(warehouse: Warehouse): Promise<EpConnection> {
  const server = await EpServer.listen({ allowUnauthorized: true, port: 0, warehouse });
  cleanup.push(() => server.close());
  const client = await EpConnection.connect(`ws://127.0.0.1:${server.port}`, new Warehouse());
  cleanup.push(() => client.close());
  return client;
}

/** The calls a connection sends, by request. */
function record(connection: EpConnection): EpPacketRequest[] {
  const sent: EpPacketRequest[] = [];
  const inner = connection as unknown as { sendCall(action: EpPacketRequest, ...rest: unknown[]): unknown };
  const original = inner.sendCall.bind(connection);
  inner.sendCall = (action, ...rest) => {
    sent.push(action);
    return original(action, ...rest);
  };
  return sent;
}

async function direct() {
  const warehouse = await host();
  await warehouse.put("sys/model", new Statics());
  const client = await connect(warehouse);
  const proxy = (await client.get("sys/model")) as Proxy;
  const index = (name: string): number => warehouse.getTypeDef(Statics).getFunctionByName(name)!.index;
  return { client, proxy, sent: record(client), index, typeId: warehouse.getLocalTypeDefByType(Statics).id };
}

async function relayed(withoutTypeId = false) {
  const origin = await host();
  await origin.put("sys/model", new Statics());
  const typeId = origin.getLocalTypeDefByType(Statics).id;

  const relay = await host();
  for (let id = 1n; id < typeId; id++) relay.getLocalTypeDefByType(class Filler extends Resource {});
  expect(relay.getLocalTypeDefByType(Other).id).toBe(typeId);
  const upstream = await connect(origin);
  upstream.warehouse = relay;
  const held = (await upstream.get("sys/model")) as EpResource;
  await relay.put("sys/relay", upstream.getAttachedResource(held.instanceId)!);

  const client = await connect(relay);
  if (withoutTypeId) {
    const original = client.sendRequest.bind(client);
    client.sendRequest = ((action: EpPacketRequest, ...args: unknown[]) => {
      const reply = original(action, ...args);
      return action === EpPacketRequest.AttachResource
        ? reply.then((answer) => [0n, ...(answer as unknown[]).slice(1)])
        : reply;
    }) as typeof client.sendRequest;
  }
  const proxy = (await client.get("sys/relay")) as Proxy;
  return { client, proxy, relay, origin, upstream, sent: record(client), forwarded: record(upstream) };
}

async function all<T>(stream: AsyncIterable<T>): Promise<T[]> {
  const items: T[] = [];
  for await (const item of stream) items.push(item);
  return items;
}

const forms: Array<[string, (proxy: Proxy, name: string, args: unknown[]) => unknown]> = [
  ["proxy.name(...)", (proxy, name, args) => proxy[name](...args)],
  ["call", (proxy, name, args) => proxy.call(name, ...args)],
  ["callWith", (proxy, name, args) => proxy.callWith(name, args)],
];

describe.each(forms)("a static function called by name with %s", (_, call) => {
  it("is called", async () => {
    const { proxy, sent } = await direct();
    const reply = call(proxy, "twice", [4]);
    expect(reply).not.toBeInstanceOf(AsyncStreamReply);
    expect(await reply).toBe(8);
    expect(sent).toEqual([EpPacketRequest.StaticCall]);
  });

  it.each([
    ["pull", "numbers", StreamMode.Pull],
    ["push", "burst", StreamMode.Push],
  ])("is a %s stream", async (_mode, name, mode) => {
    const { proxy, sent } = await direct();
    const stream = call(proxy, name, [4]) as AsyncStreamReply<number>;
    expect(stream).toBeInstanceOf(AsyncStreamReply);
    expect(stream.streamMode).toBe(mode);
    expect(await all(stream)).toEqual([0, 1, 2, 3]);
    expect(sent).toEqual([EpPacketRequest.StaticCall]);
  });

  it("ends at the node when the iteration is left", async () => {
    const { proxy } = await direct();
    const before = ended;
    for await (const item of call(proxy, "ticks", []) as AsyncStreamReply<number>) if (item === 2) break;
    await expect.poll(() => ended).toBe(before + 1);
  });

  it("goes through a relay that uses the type id for another class", async () => {
    const { proxy, sent } = await relayed();
    expect(await call(proxy, "twice", [4])).toBe(8);
    expect(await all(call(proxy, "numbers", [3]) as AsyncStreamReply<number>)).toEqual([0, 1, 2]);
    expect(await all(call(proxy, "burst", [3]) as AsyncStreamReply<number>)).toEqual([0, 1, 2]);
    expect(sent).toEqual(Array(3).fill(EpPacketRequest.StaticCall));
  });
});

describe("a static function called by name", () => {
  it("leaves a function of the instance an InvokeFunction", async () => {
    const { proxy, sent } = await direct();
    expect(await proxy.plain(4)).toBe(5);
    expect(sent).toEqual([EpPacketRequest.InvokeFunction]);
  });

  it("checks its arguments against the declared types before anything is sent", async () => {
    const { proxy, sent } = await direct();
    expect(() => proxy.twice(2.5)).toThrow("of `twice` is declared Int32 and cannot hold 2.5");
    expect(sent).toEqual([]);
  });

  it("takes the options of `callWith`", async () => {
    const { proxy } = await direct();
    const before = ended;
    await expect(all(proxy.callWith("ticks", [], { deadline: 300 }) as AsyncStreamReply)).rejects.toMatchObject({
      type: ErrorType.Management,
      code: ExceptionCode.DeadlineExceeded,
    });
    const cancel = new AbortController();
    cancel.abort();
    await expect(proxy.callWith("twice", [1], { signal: cancel.signal })).rejects.toMatchObject({
      code: ExceptionCode.Cancelled,
    });
    await expect.poll(() => ended).toBe(before + 1);
  });
});

describe("a relay that reports type id 0, as one of 4.0.0-preview.1 does", () => {
  it("gets a static function called by name through the resource", async () => {
    const { proxy, sent } = await relayed(true);
    expect(await proxy.twice(4)).toBe(8);
    expect(await proxy.call("twice", 5)).toBe(10);
    expect(await all(proxy.callWith("numbers", [3]) as AsyncStreamReply<number>)).toEqual([0, 1, 2]);
    expect(sent).toEqual(Array(3).fill(EpPacketRequest.InvokeFunction));
  });
});

describe("a static function by index through a resource", () => {
  it("is served as a C# node serves it", async () => {
    const { client, proxy, index, sent } = await direct();
    expect(await proxy.invoke(index("twice"), [4])).toBe(8);
    expect(await all(client.invokeStream(StreamMode.Pull, proxy.instanceId, index("numbers"), 3))).toEqual([0, 1, 2]);
    expect(sent).toEqual([EpPacketRequest.InvokeFunction, EpPacketRequest.InvokeFunction]);
  });
});

describe("staticStreamCall", () => {
  it.each([
    ["pull", "numbers", StreamMode.Pull],
    ["push", "burst", StreamMode.Push],
  ])("is a %s stream by type id", async (_mode, name, mode) => {
    const { client, index, typeId, sent } = await direct();
    const stream = client.staticStreamCall<number>(mode, typeId, index(name), 4);
    expect(stream).toBeInstanceOf(AsyncStreamReply);
    expect(await all(stream)).toEqual([0, 1, 2, 3]);
    // The arguments by index, as `staticCallWith` takes them.
    const indexed = client.staticStreamCallWith<number>(mode, typeId, index(name), new Map([[0, 2]]), {});
    expect(await all(indexed)).toEqual([0, 1]);
    expect(sent).toEqual([EpPacketRequest.StaticCall, EpPacketRequest.StaticCall]);
  });

  it("encodes the arguments by the declared types when the connection holds the TypeDef", async () => {
    const { client, index, typeId } = await direct();
    expect(() => client.staticStreamCall(StreamMode.Pull, typeId, index("numbers"), 2.5)).toThrow(
      "of `numbers` is declared Int32 and cannot hold 2.5",
    );
  });

  it("takes a deadline, and is terminated at the node", async () => {
    const { client, index, typeId } = await direct();
    const before = ended;
    const late = client.staticStreamCallWith(StreamMode.Pull, typeId, index("ticks"), [], { deadline: 300 });
    await expect(all(late)).rejects.toMatchObject({ code: ExceptionCode.DeadlineExceeded });
    const stream = client.staticStreamCall(StreamMode.Pull, typeId, index("ticks"));
    expect(await (stream as AsyncIterable<unknown>)[Symbol.asyncIterator]().next()).toEqual({ done: false, value: 0 });
    await (stream.terminate() as AsyncReply);
    await expect.poll(() => ended).toBe(before + 2);
  });
});

describe("a StaticCall by the type id a relay gives", () => {
  it("runs the function at the origin, not the one of a class of the relay", async () => {
    const { client, proxy, relay, forwarded } = await relayed();
    const index = (name: string): number => proxy.typeDef.getFunctionByName(name)!.index;
    // What a C# client sends: the id in the definition it was given.
    expect(await client.staticCall(proxy.typeDefId!, index("twice"), 4)).toBe(8);
    expect(await all(client.staticStreamCall(StreamMode.Pull, proxy.typeDefId!, index("numbers"), 3))).toEqual([0, 1, 2]);
    expect(forwarded).toHaveLength(2);
    expect(relay.getLocalTypeDefByType(Other).id).not.toBe(proxy.typeDefId);
  });

  it("keeps the relayed type apart from the class of the relay with the origin's id", async () => {
    const { client, relay, proxy } = await relayed();
    await relay.put("sys/other", new Other());
    const other = (await client.get("sys/other")) as Proxy;
    expect(other.typeDef.className).toBe("Other");
    expect(await other.a(1)).toBe(-1);
    expect(proxy.typeDef.className).toBe("Statics");
    expect(await proxy.twice(4)).toBe(8);
  });

  it("is refused for a function of the instance", async () => {
    const { client, proxy, forwarded } = await relayed();
    const index = proxy.typeDef.getFunctionByName("plain")!.index;
    await expect(client.staticCall(proxy.typeDefId!, index, 1)).rejects.toMatchObject({
      code: ExceptionCode.MethodNotFound,
    });
    expect(forwarded).toEqual([]);
  });

  it("is judged by the managers of the relayed resource the caller is attached to", async () => {
    const { client, proxy, relay, upstream, origin, forwarded } = await relayed();
    const index = proxy.typeDef.getFunctionByName("twice")!.index;
    await origin.put("sys/second", new Statics());
    const second = (await upstream.get("sys/second")) as EpResource;
    await relay.put("sys/second", upstream.getAttachedResource(second.instanceId)!);

    const permissions = relay.tryGetManager<AllowAll>(AllowAll)!;
    permissions.refused = await relay.query("sys/relay");
    await expect(client.staticCall(proxy.typeDefId!, index, 4)).rejects.toMatchObject({
      code: ExceptionCode.InvokeDenied,
    });
    expect(forwarded).toEqual([]);
    permissions.refused = await relay.query("sys/second");
    expect(await client.staticCall(proxy.typeDefId!, index, 4)).toBe(8);
  });
});
