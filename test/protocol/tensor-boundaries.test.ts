import { afterEach, describe, expect, it } from "vitest";
import { WebSocketServer, type WebSocket as WsWebSocket } from "ws";
import { EpConnection } from "../../src/protocol/EpConnection.js";
import type { EpResource } from "../../src/protocol/EpResource.js";
import { WSocket } from "../../src/net/sockets/WSocket.js";
import { Warehouse } from "../../src/resource/Warehouse.js";
import { MemoryStore } from "../../src/stores/MemoryStore.js";
import { Resource } from "../../src/resource/Resource.js";
import { Export, AutoDelivered, event, type EventSource } from "../../src/resource/decorators.js";
import { t, TypedList } from "../../src/data/descriptors.js";
import { Tensor } from "../../src/data/Tensor.js";
import { TensorDeclarationError } from "../../src/data/TensorCast.js";
import { StreamMode } from "../../src/data/types/StreamMode.js";
import { ErrorType } from "../../src/core/ErrorType.js";
import { ExceptionCode } from "../../src/core/ExceptionCode.js";
import type { IPermissionsManager } from "../../src/security/permissions/IPermissionsManager.js";
import { Ruling } from "../../src/security/permissions/Ruling.js";

/**
 * The checks of docs/tensor-type.md ("Casting", "Shape validation") at the member boundaries of a
 * resource, between two esiur-ts peers. The members are named as the decorators name them: an
 * argument that was given no name is `arg0`, `arg1`, ...
 */

class AllowAllPermissionsManager implements IPermissionsManager {
  readonly managerCategory = "permissions" as const;
  readonly settings = undefined;
  applicable(): Ruling {
    return Ruling.Allowed;
  }
  initialize(): boolean {
    return true;
  }
}

const f32 = (shape: number[], values?: number[]): Tensor =>
  new Tensor(
    t.f32,
    shape,
    values ? new Float32Array(values) : new Float32Array(shape.reduce((a, b) => a * b, 1)),
  );

class Probe extends Resource {
  /** What the node's own code was handed, most recent last. */
  received: unknown[] = [];
  /** What `vector` and `items` return, set by a test. */
  result: unknown = null;

  @Export(t.tensor(t.f32, [null, 4])) accessor embeddings: unknown = f32([1, 4], [1, 2, 3, 4]);

  @Export(t.tensor(t.f32, [null])) accessor weights: unknown = [0.5, 0.25];

  @Export(t.list(t.f32)) accessor levels: unknown = f32([3], [1, 2, 3]);

  @Export(t.tensor(t.f32, [null, 4])) @AutoDelivered() sample: EventSource<unknown> = event<unknown>();

  @Export(t.tensor(t.f32, [null, 4]), [t.tensor(t.f32, [null, 4]), t.f32])
  scale(input: Tensor, factor: number): Tensor {
    this.received.push(input);
    return new Tensor(
      t.f32,
      input.shape,
      (input.data as Float32Array).map((v) => v * factor),
    );
  }

  @Export(t.tensor(t.f32, [3]), [])
  vector(): unknown {
    return this.result;
  }

  @Export(t.tensor(t.f32, [null]), [t.tensor(t.f32, [null])])
  flat(values: unknown): unknown {
    this.received.push(values);
    return [1, 2, 3];
  }

  @Export(t.list(t.f32), [t.list(t.f32)])
  list(values: unknown): unknown {
    this.received.push(values);
    return f32([2], [7, 8]);
  }

  @Export(t.tensor(t.f32, [2]), [], { streamMode: StreamMode.Pull })
  async *items(): AsyncGenerator<unknown> {
    for (const item of this.result as unknown[]) yield item;
  }
}

interface ProbeProxy {
  embeddings: unknown;
  weights: unknown;
  levels: unknown;
  scale(input: unknown, factor: number): PromiseLike<unknown>;
  vector(): PromiseLike<unknown>;
  flat(values: unknown): PromiseLike<unknown>;
  list(values: unknown): PromiseLike<unknown>;
  on(name: string, cb: (value: unknown) => void): void;
}

interface Pair {
  probe: Probe;
  id: number;
  client: EpConnection;
  proxy: ProbeProxy;
  resource: EpResource;
  fn(name: string): number;
  prop(name: string): number;
}

const open: (() => Promise<void>)[] = [];

afterEach(async () => {
  for (const close of open.splice(0)) await close();
});

async function pair(): Promise<Pair> {
  const wh = new Warehouse();
  wh.registerManager(new AllowAllPermissionsManager(), true);
  await wh.put("sys", new MemoryStore());
  const probe = await wh.put("sys/probe", new Probe());
  await wh.open();
  const typeDef = wh.getTypeDef(Probe);

  const wss = new WebSocketServer({ port: 0 });
  await new Promise<void>((r) => wss.on("listening", () => r()));
  const port = (wss.address() as { port: number }).port;
  wss.on("connection", (raw: WsWebSocket) => {
    const sc = new EpConnection();
    sc.warehouse = wh;
    sc.assign(new WSocket(raw as unknown as WebSocket));
  });

  const client = new EpConnection();
  const sock = new WSocket();
  client.assign(sock);
  await sock.connect(`ws://127.0.0.1:${port}`);
  open.push(async () => {
    client.close();
    await new Promise<void>((r) => wss.close(() => r()));
  });

  const id = probe.instance!.id;
  const resource = (await client.attach(id, typeDef)) as EpResource;
  return {
    probe,
    id,
    client,
    proxy: resource as unknown as ProbeProxy,
    resource,
    fn: (name) => typeDef.getFunctionByName(name)!.index,
    prop: (name) => typeDef.getPropertyByName(name)!.index,
  };
}

function waitFor(predicate: () => boolean, timeoutMs = 2000): Promise<void> {
  return new Promise((resolve, reject) => {
    const start = Date.now();
    const tick = (): void => {
      if (predicate()) return resolve();
      if (Date.now() - start > timeoutMs) return reject(new Error("waitFor timed out"));
      setTimeout(tick, 10);
    };
    tick();
  });
}

const SCALE = "Argument `arg0` of `scale` is declared Tensor<Float32>[*,4] and cannot hold Tensor<Float32>[2,3].";
const EMBEDDINGS = "Property `embeddings` is declared Tensor<Float32>[*,4] and cannot hold Tensor<Float32>[2,3].";

describe("a client calling a function", () => {
  it("sends a tensor the declared argument accepts", async () => {
    const { proxy, probe } = await pair();
    const result = (await proxy.scale(f32([1, 4], [1, 2, 3, 4]), 2)) as Tensor;
    expect(result).toBeInstanceOf(Tensor);
    expect(result.shape).toEqual([1, 4]);
    expect(Array.from(result.data as Float32Array)).toEqual([2, 4, 6, 8]);
    expect(probe.received).toHaveLength(1);
  });

  it("refuses, before anything is sent, a tensor the declared argument does not accept", async () => {
    const { proxy, probe } = await pair();
    let thrown: unknown;
    try {
      void proxy.scale(f32([2, 3]), 2);
    } catch (e) {
      thrown = e;
    }
    expect(thrown).toBeInstanceOf(TensorDeclarationError);
    expect((thrown as Error).message).toBe(SCALE);
    expect(() => proxy.scale(new Tensor(t.f64, [1, 4], new Float64Array(4)), 2)).toThrow(
      "Argument `arg0` of `scale` is declared Tensor<Float32>[*,4] and cannot hold Tensor<Float64>[1,4].",
    );
    // The connection is still usable and the node was never called.
    await proxy.scale(f32([1, 4]), 1);
    expect(probe.received).toHaveLength(1);
  });

  it("sends a list of numbers as the rank-1 tensor the argument declares", async () => {
    const { proxy, probe } = await pair();
    await proxy.flat([1, 2, 3]);
    await proxy.flat(new Float32Array([4, 5]));
    await proxy.flat(new TypedList(t.f32, [6]));
    expect(probe.received).toHaveLength(3);
    for (const value of probe.received) expect(value).toBeInstanceOf(Tensor);
    expect((probe.received[0] as Tensor).shape).toEqual([3]);
    expect(Array.from((probe.received[0] as Tensor).data as Float32Array)).toEqual([1, 2, 3]);
    expect(Array.from((probe.received[1] as Tensor).data as Float32Array)).toEqual([4, 5]);
    expect(Array.from((probe.received[2] as Tensor).data as Float32Array)).toEqual([6]);
    expect(() => proxy.flat(["a"])).toThrow(/^Argument `arg0` of `flat` is declared Tensor<Float32>\[\*\] and cannot hold this array: /);
  });

  it("sends a rank-1 tensor as the list the argument declares, and receives the list a tensor was returned as", async () => {
    const { proxy, probe, client, id, fn } = await pair();
    const result = await proxy.list(f32([3], [1, 2, 3]));
    expect(probe.received).toHaveLength(1);
    expect(probe.received[0]).not.toBeInstanceOf(Tensor);
    expect(Array.from(probe.received[0] as ArrayLike<number>)).toEqual([1, 2, 3]);
    expect(result).not.toBeInstanceOf(Tensor);
    expect(Array.from(result as ArrayLike<number>)).toEqual([7, 8]);
    // Only rank 1 is a list. A tensor of another rank is never flattened: the client refuses
    // it before sending, and the node refuses one that reaches it anyway.
    expect(() => proxy.list(f32([1, 3]))).toThrow(
      /^Argument `arg0` of `list` is declared TypedList<Float32> and cannot hold Tensor<Float32>\[1,3\]: only a tensor of rank 1 converts to a list\.$/,
    );
    await expect(client.invoke(id, fn("list"), f32([1, 3])) as PromiseLike<unknown>).rejects.toMatchObject({
      type: ErrorType.Exception,
      code: ExceptionCode.RuntimeException,
    });
    expect(probe.received).toHaveLength(1);
  });
});

describe("a node receiving a function argument", () => {
  it("answers a tensor the declared argument does not accept with an execution error", async () => {
    const { client, id, fn, probe } = await pair();
    // The connection itself checks nothing, so this reaches the node.
    await expect(client.invoke(id, fn("scale"), f32([2, 3]), 2) as PromiseLike<unknown>).rejects.toMatchObject({
      type: ErrorType.Exception,
      code: ExceptionCode.RuntimeException,
      message: SCALE,
    });
    expect(probe.received).toHaveLength(0);
    // ... and the connection survives the refusal.
    const result = (await client.invoke(id, fn("scale"), f32([1, 4], [1, 1, 1, 1]), 3)) as Tensor;
    expect(Array.from(result.data as Float32Array)).toEqual([3, 3, 3, 3]);
  });

  it("hands its function the tensor a list of numbers was declared to be", async () => {
    const { client, id, fn, probe } = await pair();
    await client.invoke(id, fn("flat"), new TypedList(t.f32, [1, 2]));
    expect(probe.received[0]).toBeInstanceOf(Tensor);
    expect((probe.received[0] as Tensor).shape).toEqual([2]);
    await expect(client.invoke(id, fn("flat"), f32([2, 2])) as PromiseLike<unknown>).rejects.toMatchObject({
      message: "Argument `arg0` of `flat` is declared Tensor<Float32>[*] and cannot hold Tensor<Float32>[2,2].",
    });
  });
});

describe("a node returning a function result", () => {
  it("returns a tensor the declared return type accepts, and a list of numbers as that tensor", async () => {
    const { proxy, probe } = await pair();
    probe.result = f32([3], [1, 2, 3]);
    expect(((await proxy.vector()) as Tensor).shape).toEqual([3]);
    probe.result = [4, 5, 6];
    const cast = (await proxy.vector()) as Tensor;
    expect(cast).toBeInstanceOf(Tensor);
    expect(Array.from(cast.data as Float32Array)).toEqual([4, 5, 6]);
    const flat = (await proxy.flat(f32([1]))) as Tensor;
    expect(flat).toBeInstanceOf(Tensor);
    expect(flat.shape).toEqual([3]);
  });

  it("answers with an execution error when the result breaks the declaration", async () => {
    const { proxy, probe } = await pair();
    probe.result = f32([4]);
    await expect(proxy.vector()).rejects.toMatchObject({
      type: ErrorType.Exception,
      code: ExceptionCode.RuntimeException,
      message: "Return value of `vector` is declared Tensor<Float32>[3] and cannot hold Tensor<Float32>[4].",
    });
    probe.result = [1, 2];
    await expect(proxy.vector()).rejects.toMatchObject({
      message: "Return value of `vector` is declared Tensor<Float32>[3] and cannot hold Tensor<Float32>[2].",
    });
  });

  it("ends a stream with that error at the first item that breaks the declaration", async () => {
    const { client, id, fn, probe } = await pair();
    probe.result = [f32([2], [1, 2]), [3, 4], f32([3]), f32([2])];
    const received: Tensor[] = [];
    let thrown: unknown;
    try {
      for await (const item of client.invokeStream<Tensor>(StreamMode.Pull, id, fn("items"))) received.push(item);
    } catch (e) {
      thrown = e;
    }
    expect(received.map((item) => Array.from(item.data as Float32Array))).toEqual([
      [1, 2],
      [3, 4],
    ]);
    expect(thrown).toMatchObject({
      message: "Return value of `items` is declared Tensor<Float32>[2] and cannot hold Tensor<Float32>[3].",
    });
  });
});

describe("a client setting a property", () => {
  it("refuses, before anything is sent, a tensor the declared property does not accept", async () => {
    const { proxy, probe } = await pair();
    expect(() => {
      proxy.embeddings = f32([2, 3]);
    }).toThrow(EMBEDDINGS);
    expect((probe.embeddings as Tensor).shape).toEqual([1, 4]);
    expect((proxy.embeddings as Tensor).shape).toEqual([1, 4]);
  });

  it("sends a list of numbers as the tensor, and a rank-1 tensor as the list, the property declares", async () => {
    const { probe, resource } = await pair();
    await resource.setResourceProperty(resource.typeDef.getPropertyByName("weights")!.index, [9, 8, 7]);
    expect(probe.weights).toBeInstanceOf(Tensor);
    expect(Array.from((probe.weights as Tensor).data as Float32Array)).toEqual([9, 8, 7]);
    await resource.setResourceProperty(resource.typeDef.getPropertyByName("levels")!.index, f32([2], [5, 6]));
    expect(probe.levels).not.toBeInstanceOf(Tensor);
    expect(Array.from(probe.levels as ArrayLike<number>)).toEqual([5, 6]);
  });
});

describe("a node receiving a property set", () => {
  it("answers a tensor the declared property does not accept with an execution error", async () => {
    const { client, id, prop, probe } = await pair();
    await expect(client.set(id, prop("embeddings"), f32([2, 3])) as PromiseLike<unknown>).rejects.toMatchObject({
      type: ErrorType.Exception,
      code: ExceptionCode.RuntimeException,
      message: EMBEDDINGS,
    });
    expect((probe.embeddings as Tensor).shape).toEqual([1, 4]);
    await client.set(id, prop("embeddings"), f32([2, 4]));
    expect((probe.embeddings as Tensor).shape).toEqual([2, 4]);
  });
});

describe("a node emitting a property modification", () => {
  it("refuses a tensor the declared property does not accept, and keeps the value it had", async () => {
    const { probe, proxy } = await pair();
    const changes: unknown[] = [];
    proxy.on(":embeddings", (value) => changes.push(value));
    let thrown: unknown;
    try {
      probe.embeddings = f32([2, 3]);
    } catch (e) {
      thrown = e;
    }
    expect(thrown).toBeInstanceOf(TensorDeclarationError);
    expect((thrown as Error).message).toBe(EMBEDDINGS);
    expect((probe.embeddings as Tensor).shape).toEqual([1, 4]);

    probe.embeddings = f32([3, 4]);
    await waitFor(() => changes.length === 1);
    expect((changes[0] as Tensor).shape).toEqual([3, 4]);
  });

  it("sends a list of numbers as the tensor the property declares, at attach and on modification", async () => {
    const { probe, proxy } = await pair();
    // The initial values were never assigned through a setter; they are cast on the way out.
    expect(proxy.weights).toBeInstanceOf(Tensor);
    expect(Array.from((proxy.weights as Tensor).data as Float32Array)).toEqual([0.5, 0.25]);
    expect(proxy.levels).not.toBeInstanceOf(Tensor);
    expect(Array.from(proxy.levels as ArrayLike<number>)).toEqual([1, 2, 3]);

    const changes: unknown[] = [];
    proxy.on(":weights", (value) => changes.push(value));
    probe.weights = [1, 2, 3];
    await waitFor(() => changes.length === 1);
    expect(changes[0]).toBeInstanceOf(Tensor);
    expect(Array.from((changes[0] as Tensor).data as Float32Array)).toEqual([1, 2, 3]);
    // The node keeps what its own code assigned.
    expect(probe.weights).toEqual([1, 2, 3]);
  });
});

describe("a node emitting an event", () => {
  it("refuses a tensor the declared event does not accept", async () => {
    const { probe, proxy } = await pair();
    const occurrences: unknown[] = [];
    proxy.on("sample", (value) => occurrences.push(value));
    expect(() => probe.sample.emit(f32([2, 3]))).toThrow(
      "Event `sample` is declared Tensor<Float32>[*,4] and cannot hold Tensor<Float32>[2,3].",
    );
    probe.sample.emit(f32([2, 4]));
    await waitFor(() => occurrences.length === 1);
    expect((occurrences[0] as Tensor).shape).toEqual([2, 4]);
  });
});
