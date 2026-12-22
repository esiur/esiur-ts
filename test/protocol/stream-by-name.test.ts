import { afterEach, describe, expect, expectTypeOf, it } from "vitest";
import type { AsyncException } from "../../src/core/AsyncException.js";
import { AsyncReply } from "../../src/core/AsyncReply.js";
import { AsyncStreamReply } from "../../src/core/AsyncStreamReply.js";
import { ErrorType } from "../../src/core/ErrorType.js";
import { ExceptionCode } from "../../src/core/ExceptionCode.js";
import { t } from "../../src/data/descriptors.js";
import { StreamMode } from "../../src/data/types/StreamMode.js";
import { EpConnection } from "../../src/protocol/EpConnection.js";
import { EpResource } from "../../src/protocol/EpResource.js";
import { EpServer } from "../../src/protocol/EpServer.js";
import { Export } from "../../src/resource/decorators.js";
import { Resource } from "../../src/resource/Resource.js";
import { Warehouse } from "../../src/resource/Warehouse.js";
import type { IPermissionsManager } from "../../src/security/permissions/IPermissionsManager.js";
import { Ruling } from "../../src/security/permissions/Ruling.js";
import { MemoryStore } from "../../src/stores/MemoryStore.js";

// Stream functions called by name on a remote proxy: `proxy.Name(...)`, `call` and `callWith`.
// Through a relay: relayed-stream.test.ts.

class Streams extends Resource {
  ended = 0;

  @Export(t.i32, [t.i32], { streamMode: StreamMode.Pull })
  async *numbers(count: number): AsyncGenerator<number> {
    for (let i = 0; i < count; i++) yield i;
  }

  @Export(t.i32, [t.i32], { streamMode: StreamMode.Push })
  *burst(count: number): Generator<number> {
    for (let i = 0; i < count; i++) yield i;
  }

  /** A pull stream with no end. */
  @Export(t.i32, [], { streamMode: StreamMode.Pull })
  async *ticks(): AsyncGenerator<number> {
    try {
      for (let i = 0; ; i++) {
        await new Promise((resolve) => setTimeout(resolve, 5));
        yield i;
      }
    } finally {
      this.ended++;
    }
  }

  @Export(t.i32, [t.i32])
  twice(value: number): number {
    return value * 2;
  }
}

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

const cleanup: (() => unknown)[] = [];
afterEach(async () => {
  for (const end of cleanup.splice(0).reverse()) await end();
});

async function start() {
  const warehouse = new Warehouse();
  warehouse.registerManager(new AllowAll(), true);
  await warehouse.put("sys", new MemoryStore());
  const model = await warehouse.put("sys/model", new Streams());
  await warehouse.open();
  const server = await EpServer.listen({ allowUnauthorized: true, port: 0, warehouse });
  cleanup.push(() => server.close());
  const client = await EpConnection.connect(`ws://127.0.0.1:${server.port}`, new Warehouse());
  cleanup.push(() => client.close());
  const proxy = (await client.get("sys/model")) as EpResource & Record<string, any>;
  return { model, proxy };
}

async function all<T>(stream: AsyncIterable<T>): Promise<T[]> {
  const items: T[] = [];
  for await (const item of stream) items.push(item);
  return items;
}

const forms: Array<[string, (proxy: EpResource & Record<string, unknown>, name: string, args: unknown[]) => unknown]> = [
  ["proxy.Name(...)", (proxy, name, args) => (proxy[name] as (...args: unknown[]) => unknown)(...args)],
  ["call", (proxy, name, args) => proxy.call(name, ...args)],
  ["callWith", (proxy, name, args) => proxy.callWith(name, args)],
];

describe.each(forms)("a stream function called by name with %s", (_, call) => {
  it.each([
    ["pull", "numbers", StreamMode.Pull],
    ["push", "burst", StreamMode.Push],
  ])("is a %s stream", async (_mode, name, mode) => {
    const { proxy } = await start();
    const stream = call(proxy, name, [4]) as AsyncStreamReply<number>;
    expect(stream).toBeInstanceOf(AsyncStreamReply);
    expect(stream.streamMode).toBe(mode);
    expect(await all(stream)).toEqual([0, 1, 2, 3]);
  });

  it("ends at the node when the iteration is left", async () => {
    const { model, proxy } = await start();
    for await (const item of call(proxy, "ticks", []) as AsyncStreamReply<number>) if (item === 2) break;
    await expect.poll(() => model.ended).toBe(1);
  });

  it("leaves a function that does not stream a plain call", async () => {
    const { proxy } = await start();
    const reply = call(proxy, "twice", [4]);
    expect(reply).toBeInstanceOf(AsyncReply);
    expect(reply).not.toBeInstanceOf(AsyncStreamReply);
    expect(await reply).toBe(8);
  });
});

describe("a stream function called by name", () => {
  it("ends at the deadline of `callWith`", async () => {
    const { model, proxy } = await start();
    const items: number[] = [];
    const error = await (async () => {
      const stream = proxy.callWith<number>("ticks", [], { deadline: 300 }) as AsyncStreamReply<number>;
      for await (const item of stream) items.push(item);
    })().then(
      () => undefined,
      (e: AsyncException) => e,
    );
    expect(error).toMatchObject({ type: ErrorType.Management, code: ExceptionCode.DeadlineExceeded });
    expect(items.length).toBeGreaterThan(0);
    await expect.poll(() => model.ended).toBe(1);
  });

  it("is cancelled by the signal of `callWith`", async () => {
    const { model, proxy } = await start();
    const cancel = new AbortController();
    const reading = all(proxy.callWith("ticks", [], { signal: cancel.signal }) as AsyncStreamReply);
    setTimeout(() => cancel.abort(), 50);
    await expect(reading).rejects.toMatchObject({ type: ErrorType.Management, code: ExceptionCode.Cancelled });
    await expect.poll(() => model.ended).toBe(1);
  });

  it("can still be awaited: a push stream resolves with nothing at its end", async () => {
    const { proxy } = await start();
    const chunks: unknown[] = [];
    expect(await proxy.call("burst", 3).chunk((item) => chunks.push(item))).toBeUndefined();
    expect(chunks).toEqual([0, 1, 2]);
  });

  it("is an AsyncReply to the type checker, so `call<T>` keeps its type", () => {
    expectTypeOf<AsyncStreamReply<number>>().toExtend<AsyncReply<number>>();
    expectTypeOf<ReturnType<typeof EpResource.prototype.call<number>>>().toEqualTypeOf<AsyncReply<number>>();
  });

  it("stays a plain call by index with `invoke`", async () => {
    const { proxy } = await start();
    const index = proxy.typeDef.getFunctionByName("burst")!.index;
    expect(proxy.invoke(index, [1])).not.toBeInstanceOf(AsyncStreamReply);
  });
});
