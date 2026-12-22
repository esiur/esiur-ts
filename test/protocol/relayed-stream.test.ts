import { afterEach, describe, expect, it, vi } from "vitest";
import { AsyncException } from "../../src/core/AsyncException.js";
import type { AsyncStreamReply } from "../../src/core/AsyncStreamReply.js";
import { ErrorType } from "../../src/core/ErrorType.js";
import { ExceptionCode } from "../../src/core/ExceptionCode.js";
import { t } from "../../src/data/descriptors.js";
import { StreamMode } from "../../src/data/types/StreamMode.js";
import { EpPacketRequest } from "../../src/net/packets/EpPacketRequest.js";
import { EpConnection, type EpCallOptions } from "../../src/protocol/EpConnection.js";
import type { EpResource } from "../../src/protocol/EpResource.js";
import { EpServer } from "../../src/protocol/EpServer.js";
import { Export } from "../../src/resource/decorators.js";
import { Resource } from "../../src/resource/Resource.js";
import { Warehouse } from "../../src/resource/Warehouse.js";
import type { IPermissionsManager } from "../../src/security/permissions/IPermissionsManager.js";
import { Ruling } from "../../src/security/permissions/Ruling.js";
import { MemoryStore } from "../../src/stores/MemoryStore.js";

// Streams through a relay: A hosts the resource, B holds it through a connection of its own, and
// C, connected to B, calls its stream functions.

const pause = (ms: number): Promise<void> => new Promise((resolve) => setTimeout(resolve, ms));

class Streams extends Resource {
  made = 0;
  cleanedUp = false;
  gate: Promise<void> | undefined;

  /** A pull stream that ends by itself. */
  @Export(t.i32, [t.i32], { streamMode: StreamMode.Pull })
  async *numbers(count: number): AsyncGenerator<number> {
    try {
      for (let i = 0; i < count; i++) {
        this.made++;
        yield i;
      }
    } finally {
      this.cleanedUp = true;
    }
  }

  /** A pull stream that fails after two items. */
  @Export(t.i32, [], { streamMode: StreamMode.Pull })
  async *breaks(): AsyncGenerator<number> {
    yield 1;
    yield 2;
    throw new Error("The source broke.");
  }

  /** A push stream that ends by itself. */
  @Export(t.i32, [t.i32], { streamMode: StreamMode.Push })
  *burst(count: number): Generator<number> {
    for (let i = 0; i < count; i++) yield i;
  }

  /** A push stream that fails right after its items. */
  @Export(t.i32, [t.i32], { streamMode: StreamMode.Push })
  *burstAndBreak(count: number): Generator<number> {
    for (let i = 0; i < count; i++) yield i;
    throw new Error("The burst broke.");
  }

  /** A pull stream of one small item, and then large ones with no end. */
  @Export(t.string, [], { streamMode: StreamMode.Pull })
  async *grows(): AsyncGenerator<string> {
    try {
      yield "small";
      for (;;) yield "x".repeat(200 * 1024);
    } finally {
      this.cleanedUp = true;
    }
  }

  /** A push stream with no end. */
  @Export(t.i32, [], { streamMode: StreamMode.Push, pausable: true })
  async *ticks(): AsyncGenerator<number> {
    try {
      for (;;) {
        await pause(10);
        yield ++this.made;
      }
    } finally {
      this.cleanedUp = true;
    }
  }
}

class Managers implements IPermissionsManager {
  readonly managerCategory = "permissions" as const;
  readonly settings = undefined;
  applicable = vi.fn((): Ruling => Ruling.Allowed);
  initialize(): boolean {
    return true;
  }
}

const cleanup: (() => unknown)[] = [];
afterEach(async () => {
  for (const end of cleanup.splice(0).reverse()) await end();
});

async function until(condition: () => boolean, what: string): Promise<void> {
  const started = Date.now();
  while (!condition()) {
    if (Date.now() - started > 5000) throw new Error(`Timed out waiting for ${what}.`);
    await pause(5);
  }
}

function within<T>(work: PromiseLike<T>): Promise<T> {
  let timer: ReturnType<typeof setTimeout>;
  return Promise.race([
    Promise.resolve(work),
    new Promise<never>((_, reject) => {
      timer = setTimeout(() => reject(new Error("Timed out.")), 5000);
    }),
  ]).finally(() => clearTimeout(timer));
}

async function failure(work: PromiseLike<unknown>): Promise<AsyncException> {
  const error = await within(work).then(
    () => undefined,
    (e: unknown) => e,
  );
  expect(error).toBeInstanceOf(AsyncException);
  return error as AsyncException;
}

async function host(port = 0): Promise<{ warehouse: Warehouse; listen: () => Promise<EpServer> }> {
  const warehouse = new Warehouse();
  warehouse.registerManager(new Managers(), true);
  await warehouse.put("sys", new MemoryStore());
  await warehouse.open();
  return {
    warehouse,
    listen: async () => {
      const server = await EpServer.listen({ allowUnauthorized: true, port, warehouse });
      cleanup.push(() => server.close());
      return server;
    },
  };
}

async function start(configure?: (client: Warehouse) => void) {
  const origin = await host();
  const model = await origin.warehouse.put("sys/model", new Streams());
  const originServer = await origin.listen();

  const relay = await host();
  const upstream = await EpConnection.connect(`ws://127.0.0.1:${originServer.port}`);
  cleanup.push(() => upstream.close());
  upstream.warehouse = relay.warehouse;
  const held = (await upstream.get("sys/model")) as unknown as { instanceId: number };
  const raw = upstream.getAttachedResource(held.instanceId)!;
  await relay.warehouse.put("sys/relay", raw);
  const relayServer = await relay.listen();

  const clientWarehouse = new Warehouse();
  configure?.(clientWarehouse);
  const client = await EpConnection.connect(`ws://127.0.0.1:${relayServer.port}`, clientWarehouse);
  cleanup.push(() => client.close());

  const sent: number[] = [];
  const original = upstream.sendRequest.bind(upstream);
  upstream.sendRequest = ((action: EpPacketRequest, ...args: unknown[]) => {
    sent.push(action);
    return original(action, ...args);
  }) as typeof upstream.sendRequest;

  const proxy = (await client.get("sys/relay")) as EpResource & Record<string, (...args: unknown[]) => unknown>;
  const [relayEnd] = [...relayServer.connections];
  return {
    model,
    upstream,
    client,
    /** The relayed resource as the client holds it, for a call by name. */
    proxy,
    originServer,
    /** How often the relay asked the origin for this. */
    sent: (request: EpPacketRequest) => sent.filter((action) => action === request).length,
    stream: <T = number>(name: string, args: unknown[] = [], options: EpCallOptions = {}): AsyncStreamReply<T> => {
      const fn = origin.warehouse.getTypeDef(Streams).getFunctionByName(name)!;
      return client.invokeStreamWith<T>(fn.streamMode, raw.instance!.id, fn.index, args, options);
    },
    active: () => (relayEnd as unknown as Tables).invocations.size,
    pending: () => (upstream as unknown as Tables).calls.size,
  };
}

/** The tables of a connection that a stream must leave empty. */
type Tables = { invocations: Map<number, unknown>; calls: Map<number, unknown> };

async function nothingIsLeft(relay: { active(): number; pending(): number }): Promise<void> {
  await until(() => relay.active() === 0, "the relay's execution to end");
  await until(() => relay.pending() === 0, "the call it sent on to end");
}

async function all<T>(stream: AsyncStreamReply<T>, into: T[] = []): Promise<T[]> {
  for await (const item of stream) into.push(item);
  return into;
}

describe("a stream through a relay", () => {
  it("is pulled from the origin one item at a time", async () => {
    const relay = await start();
    const items = relay.stream("numbers", [4])[Symbol.asyncIterator]();

    expect(await within(items.next())).toEqual({ done: false, value: 0 });
    await pause(50);
    expect(relay.model.made).toBe(1);
    for (let i = 1; i < 4; i++) expect(await within(items.next())).toEqual({ done: false, value: i });
    expect((await within(items.next())).done).toBe(true);
    expect(relay.model.cleanedUp).toBe(true);
    await nothingIsLeft(relay);
  });

  it("arrives whole and in order when the origin pushes it", async () => {
    const relay = await start();
    expect(await within(all(relay.stream("burst", [500])))).toEqual(Array.from({ length: 500 }, (_, i) => i));
    await nothingIsLeft(relay);
  });

  it.each([
    ["breaks", [], [1, 2], "The source broke."],
    ["burstAndBreak", [50], Array.from({ length: 50 }, (_, i) => i), "The burst broke."],
  ])("passes the error of `%s` on as it is, after the items before it", async (name, args, before, message) => {
    const relay = await start();
    // As they arrive: an iteration stops at the error, whatever it has not taken yet.
    const items: unknown[] = [];
    const stream = relay.stream(name, args);
    stream.chunk((item) => items.push(item));
    const error = await failure(all(stream));
    expect(error.type).toBe(ErrorType.Exception);
    expect(error.code).toBe(ExceptionCode.RuntimeException);
    expect(error.message).toContain(message);
    expect(error.message.split("Error:")).toHaveLength(2);
    expect(items).toEqual(before);
    await nothingIsLeft(relay);
  });

  it("is called by name", async () => {
    const relay = await start();
    const { proxy } = relay;
    expect(await within(all(proxy.numbers(4) as AsyncStreamReply))).toEqual([0, 1, 2, 3]);
    expect(await within(all(proxy.call("burst", 4) as AsyncStreamReply))).toEqual([0, 1, 2, 3]);
    expect(await within(all(proxy.callWith("numbers", [4]) as AsyncStreamReply))).toEqual([0, 1, 2, 3]);
    await nothingIsLeft(relay);

    relay.model.cleanedUp = false;
    const error = await failure(all(proxy.callWith("ticks", [], { deadline: 500 }) as AsyncStreamReply));
    expect(error.code).toBe(ExceptionCode.DeadlineExceeded);
    await until(() => relay.model.cleanedUp, "the source to stop");
    await nothingIsLeft(relay);
  });

  it("is terminated at the origin", async () => {
    const relay = await start();
    const stream = relay.stream("ticks");
    await within(stream[Symbol.asyncIterator]().next());

    await within(stream.terminate());
    await until(() => relay.model.cleanedUp, "the source to stop");
    expect(relay.sent(EpPacketRequest.TerminateExecution)).toBe(1);
    await nothingIsLeft(relay);
  });

  it("is halted and resumed at the origin, whose refusal does not end it", async () => {
    const relay = await start();
    const stream = relay.stream("ticks");
    const items = stream[Symbol.asyncIterator]();
    await within(items.next());

    await within(stream.halt());
    await pause(50);
    const made = relay.model.made;
    await pause(100);
    expect(relay.model.made).toBe(made);

    await within(stream.resume());
    await until(() => relay.model.made > made, "an item after the resume");

    expect((await failure(stream.resume())).code).toBe(ExceptionCode.NotAllowed);
    expect(relay.sent(EpPacketRequest.HaltExecution)).toBe(1);
    expect(relay.sent(EpPacketRequest.ResumeExecution)).toBe(2);
    expect(relay.active()).toBe(1);
    const now = relay.model.made;
    await until(() => relay.model.made > now, "the stream to go on");
  });

  it("ends at the deadline, at the origin too", async () => {
    const relay = await start();
    const error = await failure(all(relay.stream("ticks", [], { deadline: 500 })));
    expect(error.code).toBe(ExceptionCode.DeadlineExceeded);
    await until(() => relay.model.cleanedUp, "the source to stop");
    await nothingIsLeft(relay);
  });

  it("is cancelled at the origin by the signal of the call", async () => {
    const relay = await start();
    const cancel = new AbortController();
    const stream = relay.stream("ticks", [], { signal: cancel.signal });
    await within(stream[Symbol.asyncIterator]().next());
    cancel.abort();
    await until(() => relay.model.cleanedUp, "the source to stop");
    await nothingIsLeft(relay);
  });

  it("ends at the origin when the client refuses an item", async () => {
    const relay = await start((warehouse) => {
      warehouse.configuration.parser.maximumAllocationSize = 64 * 1024;
      warehouse.configuration.parser.maximumPacketSize = 128 * 1024;
    });
    const items: string[] = [];
    expect((await failure(all(relay.stream<string>("grows"), items))).code).toBe(ExceptionCode.ParserLimitExceeded);
    expect(items).toEqual(["small"]);
    await until(() => relay.model.cleanedUp, "the source to stop");
    await nothingIsLeft(relay);
  });

  it("ends at the origin when the client goes", async () => {
    const relay = await start();
    await within(relay.stream("ticks")[Symbol.asyncIterator]().next());
    relay.client.close();
    await until(() => relay.model.cleanedUp, "the source to stop");
    await until(() => relay.pending() === 0, "the call the relay sent on to end");
  });

  it("fails when the origin goes", async () => {
    const relay = await start();
    const stream = relay.stream("ticks");
    const work = failure(all(stream));
    await until(() => relay.model.made > 1, "the stream to run");
    for (const connection of relay.originServer.connections) connection.close();
    await work;
    await until(() => relay.active() === 0, "the relay's execution to end");
  });
});
