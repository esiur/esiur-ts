import { afterEach, describe, expect, it, vi } from "vitest";
import type { AsyncException } from "../../src/core/AsyncException.js";
import type { AsyncReply } from "../../src/core/AsyncReply.js";
import { ErrorType } from "../../src/core/ErrorType.js";
import { ExceptionCode } from "../../src/core/ExceptionCode.js";
import { StreamMode } from "../../src/data/types/StreamMode.js";
import { t, typedMap, typedTuple, TypedTuple } from "../../src/data/descriptors.js";
import { LeaseRef } from "../../src/data/LeaseRef.js";
import type { RemoteTypeDefResolver } from "../../src/data/Tru.js";
import { readCallRequest } from "../../src/data/Leases.js";
import { Tensor } from "../../src/data/Tensor.js";
import { TensorHead } from "../../src/data/TensorHead.js";
import { u8, u16, u32 } from "../../src/data/widths.js";
import { EpPacket } from "../../src/net/packets/EpPacket.js";
import { EpPacketMethod } from "../../src/net/packets/EpPacketMethod.js";
import { EpPacketNotification } from "../../src/net/packets/EpPacketNotification.js";
import { EpPacketReply } from "../../src/net/packets/EpPacketReply.js";
import { EpPacketRequest } from "../../src/net/packets/EpPacketRequest.js";
import { EpConnection, type EpConnectionOptions } from "../../src/protocol/EpConnection.js";
import type { LeaseHost } from "../../src/protocol/EpConnectionLeases.js";
import { LeaseCopies, TensorLease } from "../../src/protocol/index.js";
import type { EpResource } from "../../src/protocol/EpResource.js";
import { EpServer } from "../../src/protocol/EpServer.js";
import { Export, event, Historical, type EventSource } from "../../src/resource/decorators.js";
import { Record } from "../../src/resource/records.js";
import { Resource } from "../../src/resource/Resource.js";
import { Warehouse } from "../../src/resource/Warehouse.js";
import type { IPermissionsManager } from "../../src/security/permissions/IPermissionsManager.js";
import { Ruling } from "../../src/security/permissions/Ruling.js";
import { MemoryStore } from "../../src/stores/MemoryStore.js";

/**
 * Tensors above the limits as arguments and return values (docs/tensor-arguments.md), layer 3:
 * the call flow between esiur-ts peers over a WebSocket. The client opened the connection and
 * leases its arguments under even ids; the node accepted it and leases its results under odd
 * ids. Small limits keep most tests fast; the first ones use the default limits.
 */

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

class Layer extends Record {
  @Export(t.tensor(t.f32)) accessor weights: unknown = null;
  @Export(t.string) accessor label: unknown = null;
}

/** A float tensor of `shape` whose element i is i. */
function counting(shape: number[]): Tensor {
  let length = 1;
  for (const size of shape) length *= size;
  return new Tensor(t.f32, shape, Float32Array.from({ length }, (_, i) => i));
}

/** The sum of 0 .. n-1. */
const triangle = (n: number): number => (n * (n - 1)) / 2;

function sum(tensor: Tensor): number {
  let total = 0;
  for (const value of tensor.data as Float32Array) total += value;
  return total;
}

const floats = (tensor: Tensor): number[] => Array.from(tensor.data as Float32Array);

class Model extends Resource {
  calls = 0;
  /** The items `rows` began to make. */
  pulled = 0;
  /** Calls wait for it while set. */
  gate: Promise<void> | null = null;
  received: unknown[] = [];
  regionReads: Tensor[] = [];
  @Export(t.tensor(t.f32)) ticks: EventSource<Tensor> = event<Tensor>();
  @Export(t.tensor(t.f32)) @Historical() history: EventSource<Tensor> = event<Tensor>();

  @Export(t.f64, [t.tensor(t.f32)])
  async sum(x: Tensor): Promise<number> {
    this.calls++;
    this.received.push(x);
    if (this.gate) await this.gate;
    return sum(x);
  }

  @Export(t.tensor(t.f32), [t.i32, t.i32])
  async make(rows: number, columns: number): Promise<Tensor> {
    this.calls++;
    if (this.gate) await this.gate;
    return counting([rows, columns]);
  }

  @Export(t.tensor(t.f32), [t.tensor(t.f32)])
  echo(x: Tensor): Tensor {
    this.calls++;
    return x;
  }

  @Export(t.f64, [t.tensor(t.f32), t.tensor(t.f32), t.tensor(t.f32)])
  three(a: Tensor, b: Tensor, c: Tensor): number {
    this.calls++;
    this.received.push(a, b, c);
    return sum(a) + 1000 * sum(b) + 1_000_000 * sum(c);
  }

  @Export(t.f64, [t.tensor(t.f32)], { arguments: [{ lease: true }] })
  async corner(x: TensorLease): Promise<number> {
    this.calls++;
    this.received.push(x);
    const region = await x.getRegion([1, 1], [1, 2]);
    this.regionReads.push(region);
    return floats(region)[0] + floats(region)[1];
  }

  /** What `letGo` does with its handle between its two reads. */
  between: ((x: TensorLease) => Promise<void>) | null = null;

  @Export(t.f64, [t.tensor(t.f32)], { arguments: [{ lease: true }] })
  async letGo(x: TensorLease): Promise<number> {
    this.calls++;
    const first = floats(await x.getRegion([1, 1], [1, 1]))[0];
    await this.between?.(x);
    try {
      await x.getRegion([1, 1], [1, 2]);
    } catch (error) {
      this.received.push(error);
    }
    return first;
  }

  @Export(t.tensor(t.f32), [t.tensor(t.f32)], { arguments: [{ lease: true }] })
  passBack(x: TensorLease): TensorLease {
    this.calls++;
    return x;
  }

  @Export(t.f64, [t.tensor(t.f32, [null, 4])])
  shaped(x: Tensor): number {
    this.calls++;
    return sum(x);
  }

  @Export(t.f64, [t.tensor(t.f32)], { arguments: [{ maximumBytes: 1024 }] })
  bounded(x: Tensor): number {
    this.calls++;
    return sum(x);
  }

  @Export(t.f64, [t.record])
  layer(layer: Layer): number {
    this.calls++;
    return sum(layer.weights as Tensor) + String(layer.label).length;
  }

  @Export(t.record, [t.i32])
  makeLayer(rows: number): Layer {
    this.calls++;
    const layer = new Layer();
    layer.weights = counting([rows, 16]);
    layer.label = "made";
    return layer;
  }

  @Export(t.tuple(t.tensor(t.f32), t.string), [t.i32])
  pair(rows: number): TypedTuple {
    this.calls++;
    return typedTuple([t.tensor(t.f32), t.string], [counting([rows, 16]), "pair"]);
  }

  @Export(t.tensor(t.f32), [t.i32], { streamMode: StreamMode.Push })
  async *rows(count: number): AsyncGenerator<Tensor> {
    this.calls++;
    this.pulled++;
    yield counting([1, 4]);
    this.pulled++;
    yield counting([count, 1024]);
    this.pulled++;
    yield counting([1, 4]);
  }

  @Export(t.tensor(t.f32), [t.tensor(t.f32)], { streamMode: StreamMode.Push })
  async *repeat(x: Tensor): AsyncGenerator<Tensor> {
    this.calls++;
    this.received.push(x);
    yield counting([1, 4]);
    yield counting([1, 4]);
  }

  @Export(t.f64, [t.tensor(t.f32)])
  fail(_x: Tensor): number {
    throw new Error("The model refuses.");
  }

  /** The weights the model serves and keeps training. */
  @Export(t.tensor(t.f32)) accessor weights: Tensor = counting([2, 2]);

  /** The property's own tensor, not a copy of it. */
  @Export(t.tensor(t.f32))
  current(): Tensor {
    this.calls++;
    return this.weights;
  }

  /** A plain list where a tensor is declared: the library makes the tensor. */
  @Export(t.tensor(t.f32), [t.i32])
  listed(count: number): number[] {
    this.calls++;
    return Array.from({ length: count }, (_, i) => i);
  }
}

type ModelProxy = EpResource & {
  sum(x: unknown): AsyncReply<number>;
  make(rows: number, columns: number): AsyncReply<Tensor>;
  echo(x: unknown): AsyncReply<Tensor>;
  three(a: unknown, b: unknown, c: unknown): AsyncReply<number>;
  corner(x: unknown): AsyncReply<number>;
  letGo(x: unknown): AsyncReply<number>;
  passBack(x: unknown): AsyncReply<Tensor>;
  shaped(x: unknown): AsyncReply<number>;
  bounded(x: unknown): AsyncReply<number>;
  layer(x: unknown): AsyncReply<number>;
  makeLayer(rows: number): AsyncReply<Layer>;
  pair(rows: number): AsyncReply<unknown[]>;
  fail(x: unknown): AsyncReply<number>;
  current(): AsyncReply<Tensor>;
  listed(count: number): AsyncReply<Tensor>;
};

const open: (() => Promise<void>)[] = [];

afterEach(async () => {
  for (const close of open.splice(0)) await close();
  EpConnection.StaleFlushPollMs = 50;
});

interface Node {
  warehouse: Warehouse;
  model: Model;
  /** The client's model, with `modelOnClient`. */
  clientModel: Model | null;
  id: number;
  listener: EpServer;
  client: EpConnection;
  remote: ModelProxy;
  /** The node's end of the client's connection. */
  server: EpConnection;
  index(name: string): number;
}

async function startNode(
  settings: {
    serverInline?: number;
    clientInline?: number;
    options?: EpConnectionOptions;
    clientAllocation?: number;
    /** A model on the client too, which the node can call. */
    modelOnClient?: boolean;
  } = {},
): Promise<Node> {
  const warehouse = new Warehouse();
  warehouse.registerManager(new AllowAll(), true);
  warehouse.getLocalTypeDefByType(Layer);
  await warehouse.put("sys", new MemoryStore());
  const model = await warehouse.put("sys/model", new Model());
  await warehouse.open();
  const typeDef = warehouse.getTypeDef(Model);

  const listener = await EpServer.listen({
    port: 0,
    warehouse,
    allowUnauthorized: true,
    inlineTensorLimit: settings.serverInline,
  });
  const clientWarehouse = new Warehouse();
  clientWarehouse.getLocalTypeDefByType(Layer);
  if (settings.clientAllocation) clientWarehouse.configuration.parser.maximumAllocationSize = settings.clientAllocation;
  let clientModel: Model | null = null;
  if (settings.modelOnClient) {
    clientWarehouse.registerManager(new AllowAll(), true);
    await clientWarehouse.put("sys", new MemoryStore());
    clientModel = await clientWarehouse.put("sys/model", new Model());
    await clientWarehouse.open();
  }
  const client = await EpConnection.connect(`ws://127.0.0.1:${listener.port}`, clientWarehouse, {
    inlineTensorLimit: settings.clientInline,
    serveRequests: settings.modelOnClient,
    ...settings.options,
  });
  open.unshift(async () => {
    client.close();
    await listener.close();
  });
  await waitFor(() => listener.connections.size === 1 && [...listener.connections][0].isAuthenticated, "the node's end");
  const id = model.instance!.id;
  const remote = (await client.attach(id, typeDef)) as ModelProxy;
  return {
    warehouse,
    model,
    clientModel,
    id,
    listener,
    client,
    remote,
    server: [...listener.connections][0],
    index: (name) => typeDef.getFunctionByName(name)!.index,
  };
}

function waitFor(predicate: () => boolean, what = "the condition", timeoutMs = 10_000): Promise<void> {
  return new Promise((resolve, reject) => {
    const started = Date.now();
    const tick = (): void => {
      if (predicate()) return resolve();
      if (Date.now() - started > timeoutMs) return reject(new Error(`Timed out waiting for ${what}.`));
      setTimeout(tick, 5);
    };
    tick();
  });
}

const sleep = (ms: number): Promise<void> => new Promise((resolve) => setTimeout(resolve, ms));

function failure<T>(reply: PromiseLike<T>): Promise<AsyncException> {
  return new Promise((resolve, reject) => {
    reply.then(
      (value) => reject(new Error(`Expected a failure, got ${String(value)}.`)),
      (error: AsyncException) => resolve(error),
    );
  });
}

function hostOf(connection: EpConnection): LeaseHost {
  return (connection.leases as unknown as { host: LeaseHost }).host;
}

/** Counts the lease reads a side sends. */
function countReads(connection: EpConnection): { reads: number } {
  const host = hostOf(connection);
  const sendRequest = host.sendRequest.bind(host);
  const counter = { reads: 0 };
  (host as { sendRequest: LeaseHost["sendRequest"] }).sendRequest = (action, value) => {
    if (action === EpPacketRequest.GetLeaseRegion) counter.reads++;
    return sendRequest(action, value);
  };
  return counter;
}

/** The notifications a side sends, by code. */
function watchNotifications(connection: EpConnection): EpPacketNotification[] {
  const seen: EpPacketNotification[] = [];
  const send = connection.send.bind(connection);
  connection.send = (message: Uint8Array): void => {
    const packet = new EpPacket();
    if (packet.parse(message, 0, message.length) > 0 && packet.method === EpPacketMethod.Notification)
      seen.push(packet.notification);
    send(message);
  };
  return seen;
}

/** The calls a side sends, whole. */
function watchCalls(connection: EpConnection): EpPacket[] {
  const seen: EpPacket[] = [];
  const send = connection.send.bind(connection);
  connection.send = (message: Uint8Array): void => {
    const packet = new EpPacket();
    if (
      packet.parse(message, 0, message.length) > 0 &&
      packet.method === EpPacketMethod.Request &&
      packet.request === EpPacketRequest.InvokeFunction
    )
      seen.push(packet);
    send(message);
  };
  return seen;
}

/** The replies a side sends, whole. */
function watchReplies(connection: EpConnection): EpPacket[] {
  const seen: EpPacket[] = [];
  const send = connection.send.bind(connection);
  connection.send = (message: Uint8Array): void => {
    const packet = new EpPacket();
    if (packet.parse(message, 0, message.length) > 0 && packet.method === EpPacketMethod.Reply) seen.push(packet);
    send(message);
  };
  return seen;
}

/** Another client connection to the node, with a warehouse of its own. */
async function startNodeClient(node: Node): Promise<EpConnection> {
  const connection = await EpConnection.connect(`ws://127.0.0.1:${node.listener.port}`, new Warehouse());
  open.unshift(async () => connection.close());
  return connection;
}

/** Replaces what a side's socket reports as unsent. */
function fakeUnsent(connection: EpConnection): { unsent: number } {
  const state = { unsent: 0 };
  const socket = (connection as unknown as { socket: object }).socket;
  Object.defineProperty(socket, "bufferedAmount", { get: () => state.unsent, configurable: true });
  return state;
}

/** Holds the model's calls until the returned function is called. */
function gate(model: Model): () => void {
  let release!: () => void;
  model.gate = new Promise<void>((resolve) => (release = resolve));
  return () => {
    model.gate = null;
    release();
  };
}

describe("calls at the default limits", () => {
  it("send an 8 MiB argument as a lease and read it at the node, in the list and the map form", async () => {
    const node = await startNode();
    const register = vi.spyOn(node.client.leases, "registerOwnedLeases");
    const argument = counting([2048, 1024]); // 8 MiB, above the node's 4 MiB allocation limit

    expect(await node.remote.sum(argument)).toBe(triangle(2048 * 1024));
    expect(register).toHaveBeenCalledTimes(1);
    expect(register.mock.calls[0][0]).toEqual([argument]);

    const byIndex = await node.client.invokeWithArguments(node.id, node.index("sum"), new Map([[0, argument]]));
    expect(byIndex).toBe(triangle(2048 * 1024));
    // The map form with the head at index 1, between two inline tensors.
    const small = counting([4]);
    const three = await node.client.invokeWithArguments(
      node.id,
      node.index("three"),
      new Map([
        [0, small],
        [1, argument],
        [2, small],
      ]),
    );
    expect(three).toBe(6 + 1000 * triangle(2048 * 1024) + 6_000_000);
    expect(register).toHaveBeenCalledTimes(3);
    expect(register.mock.calls[2][0]).toEqual([argument]);

    // The argument leases ended with their calls; the node's handles and admission with them.
    expect(node.client.leases.ownedCount).toBe(0);
    expect(node.server.leases.heldCount).toBe(0);
    expect(node.server.leases.admittedArgumentLoad).toBe(0);
    expect(floats(node.model.received[0] as Tensor).slice(0, 4)).toEqual([0, 1, 2, 3]);
  }, 60_000);

  it("send a 16 MiB result as a lease, load it at the caller and release it", async () => {
    const node = await startNode();
    const result = await node.remote.make(4096, 1024);
    expect(result).toBeInstanceOf(Tensor);
    expect(result.shape).toEqual([4096, 1024]);
    expect(sum(result)).toBe(triangle(4096 * 1024));
    // Each lease is released as its load completes.
    await waitFor(() => node.server.leases.ownedCount === 0, "the node to see the release");
    expect(node.server.leases.ownedResultBytes).toBe(0);
    expect(node.client.leases.heldCount).toBe(0);
  }, 60_000);

  it("send an 8 MiB argument and take it back as a leased result", async () => {
    const node = await startNode();
    const argument = counting([2048, 1024]);
    const echoed = await node.remote.echo(argument);
    expect(echoed).not.toBe(argument);
    expect(sum(echoed)).toBe(triangle(2048 * 1024));
    await waitFor(() => node.server.leases.ownedCount === 0, "the result's release");
    expect(node.client.leases.ownedCount).toBe(0);
  }, 60_000);
});

describe("calls at the default limits, from the side that accepted the connection", () => {
  it("send an 8 MiB argument and a 16 MiB result under odd ids", async () => {
    const node = await startNode({ modelOnClient: true });
    const typeDef = node.warehouse.getTypeDef(Model);
    const onClient = (await node.server.attach(node.clientModel!.instance!.id, typeDef)) as ModelProxy;
    const register = vi.spyOn(node.server.leases, "registerOwnedLeases");

    expect(await onClient.sum(counting([2048, 1024]))).toBe(triangle(2048 * 1024));
    expect(register).toHaveBeenCalledTimes(1);
    expect(node.client.leases.heldCount).toBe(0);
    expect(node.server.leases.ownedCount).toBe(0);

    const handle = (await onClient.invokeLeased(typeDef.getFunctionByName("make")!.index, [4096, 1024])) as TensorLease;
    expect(handle.leaseId % 2).toBe(0);
    expect(sum(await handle.load())).toBe(triangle(4096 * 1024));
    handle.release();
    expect(sum(await onClient.make(4096, 1024))).toBe(triangle(4096 * 1024));
    await waitFor(() => node.client.leases.ownedCount === 0, "the client's result leases to end");
  }, 60_000);
});

describe("positions 5 to 8", () => {
  it("lease two heads with an inline tensor between them, in byte order", async () => {
    const node = await startNode({ clientInline: 1024 });
    const calls = watchCalls(node.client);
    const a = counting([32, 64]);
    const b = counting([4]);
    const c = counting([16, 64]);

    expect(await node.remote.three(a, b, c)).toBe(sum(a) + 1000 * sum(b) + 1_000_000 * sum(c));

    const tdu = calls[0].tdu!;
    const read = await readCallRequest(tdu.data, tdu.tduOffset, 2, { senderParity: 0 });
    expect(read.leases.map((ref) => [ref.leaseId, ref.position.argument])).toEqual([
      [2, 0],
      [4, 2],
    ]);
    expect((read.arguments as unknown[])[1]).toBeInstanceOf(Tensor);
    expect(floats(node.model.received[1] as Tensor)).toEqual([0, 1, 2, 3]);
  });

  it("lease a record field of an argument and of a result, and a tuple element of a result", async () => {
    const node = await startNode({ clientInline: 1024, serverInline: 1024 });
    const clientRegister = vi.spyOn(node.client.leases, "registerOwnedLeases");
    const serverRegister = vi.spyOn(node.server.leases, "registerOwnedLeases");
    const calls = watchCalls(node.client);
    const layer = new Layer();
    layer.weights = counting([64, 16]);
    layer.label = "abc";
    expect(await node.remote.layer(layer)).toBe(triangle(64 * 16) + 3);
    // The record the code gave is not changed.
    expect(layer.weights).toBeInstanceOf(Tensor);
    // The field was leased: a head at field 0 of argument 0, under the caller's first id.
    expect(clientRegister).toHaveBeenCalledTimes(1);
    expect(clientRegister.mock.calls[0][0]).toEqual([layer.weights]);
    const tdu = calls[0].tdu!;
    // Read as the node reads it: the record's type is the one the node told the caller of.
    const resolver = (node.server as unknown as { valueResolver: RemoteTypeDefResolver }).valueResolver;
    const read = await readCallRequest(tdu.data, tdu.tduOffset, 2, { senderParity: 0, warehouse: node.warehouse, resolver });
    expect(read.leases.map((ref) => [ref.leaseId, ref.position.argument, ref.position.member])).toEqual([[2, 0, 0]]);

    // A record of the node's type is read as an object with its fields.
    const made = await node.remote.makeLayer(64);
    expect(sum(made.weights as Tensor)).toBe(triangle(64 * 16));
    expect(made.label).toBe("made");

    const pair = await node.remote.pair(64);
    expect(sum(pair[0] as Tensor)).toBe(triangle(64 * 16));
    expect(pair[1]).toBe("pair");
    // Both results were leased, the record's field and the tuple's element, one tensor each.
    expect(serverRegister).toHaveBeenCalledTimes(2);
    for (const [sources] of serverRegister.mock.calls) {
      expect(sources).toHaveLength(1);
      expect(sources[0]).toBeInstanceOf(Tensor);
      expect((sources[0] as Tensor).shape).toEqual([64, 16]);
    }
    await waitFor(() => node.server.leases.ownedCount === 0, "the results' release");
  });

  it("answer an inline argument above the node's allocation limit with Management ParserLimitExceeded", async () => {
    const node = await startNode();
    // The client composed against the limit the node advertised at the handshake.
    node.warehouse.configuration.parser.maximumAllocationSize = 16 * 1024;
    const error = await failure(
      node.client.sendRequest(EpPacketRequest.InvokeFunction, u32(node.id), u16(node.index("sum")), [counting([64, 128])], null),
    );
    expect(error).toMatchObject({ type: ErrorType.Management, code: ExceptionCode.ParserLimitExceeded });
    expect(node.model.calls).toBe(0);
  });
});

describe("handles", () => {
  it("give a TensorLease parameter the handle, which reads one region", async () => {
    const node = await startNode({ clientInline: 1024 });
    const reads = countReads(node.server);
    const argument = counting([64, 64]);

    expect(await node.remote.corner(argument)).toBe(65 + 66);
    expect(reads.reads).toBe(1);
    expect(node.model.received[0]).toBeInstanceOf(TensorLease);
    expect(floats(node.model.regionReads[0])).toEqual([65, 66]);
    // The handle ended with the call's reply.
    const handle = node.model.received[0] as TensorLease;
    expect(handle.isReleased || handle.isEnded).toBe(true);
    expect(await failure(handle.getRegion([0, 0], [1, 1]))).toMatchObject({ code: ExceptionCode.TransferFailed });
  });

  it("give a caller handles with the handle API, read in parts and then released", async () => {
    const node = await startNode({ serverInline: 1024 });
    const handle = (await node.remote.invokeLeased(node.index("make"), [64, 64])) as TensorLease;
    expect(handle).toBeInstanceOf(TensorLease);
    expect(handle.leaseId).toBe(1);
    expect(handle.head.toString()).toBe("Tensor<Float32>[64,64]");
    expect(node.server.leases.ownedCount).toBe(1);

    expect(floats(await handle.getRegion([0, 0], [1, 4]))).toEqual([0, 1, 2, 3]);
    expect(floats(await handle.getRegion([63, 60], [1, 4]))).toEqual([4092, 4093, 4094, 4095]);
    handle.release();
    await waitFor(() => node.server.leases.ownedCount === 0, "the release");
  });

  it("return a handle to its owner with no lease read on the wire", async () => {
    const node = await startNode({ serverInline: 1024 });
    const reads = countReads(node.client);
    const handle = (await node.remote.invokeLeased(node.index("make"), [64, 64])) as TensorLease;
    const made = node.server.leases.ownedCount;

    expect(await node.remote.sum(handle)).toBe(triangle(64 * 64));
    expect(await node.remote.sum(handle)).toBe(triangle(64 * 64));
    expect(reads.reads).toBe(0);
    // The node used its own tensor, and the lease is still the caller's to release.
    expect(node.server.leases.ownedCount).toBe(made);
    expect(handle.isEnded).toBe(false);
    handle.release();
    await waitFor(() => node.server.leases.ownedCount === 0, "the release");
  });

  it("of an argument lease the node ends with LeaseEnded read nothing more, and the call goes on", async () => {
    const node = await startNode({ clientInline: 1024 });
    const argument = counting([64, 64]);
    // The node, the holder, ends the caller's argument lease while its function runs.
    node.model.between = async (x) => {
      expect(node.client.leases.ownsLease(x.leaseId)).toBe(true);
      node.server.leases.sendLeaseEnded([x.leaseId], null);
      await waitFor(() => !node.client.leases.ownsLease(x.leaseId), "the caller to end the lease");
    };

    // The call is not failed by it: it ends at its reply, with what the function returned.
    expect(await node.remote.letGo(argument)).toBe(65);
    expect(node.model.calls).toBe(1);
    // The read after it was answered LeaseNotFound, which fails a holder's read with TransferFailed.
    expect(node.model.received).toHaveLength(1);
    expect(node.model.received[0]).toMatchObject({
      code: ExceptionCode.TransferFailed,
      message: expect.stringContaining("Lease 2 is not held on this connection."),
    });
    expect(node.client.leases.ownedCount).toBe(0);
    expect(node.client.isConnected).toBe(true);
  });

  it("resolve a returned argument lease to the caller's own tensor", async () => {
    const node = await startNode({ clientInline: 1024 });
    const reads = countReads(node.server);
    const argument = counting([64, 64]);
    const back = await node.remote.passBack(argument);
    expect(back).toBe(argument);
    expect(reads.reads).toBe(0);
    expect(node.client.leases.ownedCount).toBe(0);
  });
});

describe("leaseCopies", () => {
  /** The tensors a side serves its leases from. */
  const served = (connection: EpConnection): Array<Tensor | null> =>
    [...(connection.leases as unknown as { owned: Map<number, { tensor: Tensor | null }> }).owned.values()].map(
      (lease) => lease.tensor,
    );

  it("gives the caller the old bytes of a property's own tensor that is written while it loads", async () => {
    const node = await startNode({ serverInline: 1024 });
    expect(node.server.leaseCopies).toBe(LeaseCopies.Results);
    const weights = (node.model.weights = counting([64, 64]));
    const handle = (await node.remote.invokeLeased(node.index("current"), [])) as TensorLease;
    expect(served(node.server)).toHaveLength(1);
    expect(served(node.server)[0]).not.toBe(weights);

    // The caller has read the first rows; the model trains on, in place, and then replaces the property.
    expect(floats(await handle.getRegion([0, 0], [1, 4]))).toEqual([0, 1, 2, 3]);
    (weights.data as Float32Array).fill(-1);
    node.model.weights = counting([2, 2]);
    expect(floats(await handle.getRegion([63, 60], [1, 4]))).toEqual([4092, 4093, 4094, 4095]);
    const loaded = await handle.load<Tensor>();
    expect(sum(loaded)).toBe(triangle(64 * 64));
    handle.release();
    await waitFor(() => node.server.leases.ownedCount === 0, "the release");

    // The same through a plain call: the write lands as soon as the lease is registered, before
    // the reply is sent and so before any read of the caller's load.
    const next = (node.model.weights = counting([64, 64]));
    const leases = node.server.leases;
    const register = leases.registerOwnedLeases.bind(leases);
    let written = 0;
    vi.spyOn(leases, "registerOwnedLeases").mockImplementation((...args) => {
      const ids = register(...args);
      (next.data as Float32Array).fill(-1);
      written++;
      return ids;
    });
    expect(sum(await node.remote.current())).toBe(triangle(64 * 64));
    expect(written).toBe(1);
    expect(floats(next).slice(0, 2)).toEqual([-1, -1]);
  });

  it("serves a result by reference with none", async () => {
    const node = await startNode({ serverInline: 1024 });
    node.server.leaseCopies = LeaseCopies.None;
    const weights = (node.model.weights = counting([64, 64]));
    const handle = (await node.remote.invokeLeased(node.index("current"), [])) as TensorLease;
    expect(served(node.server)).toEqual([weights]);
    expect(served(node.server)[0]).toBe(weights);
    (weights.data as Float32Array).fill(-1);
    // The operator's statement was false here, and the caller reads what was written.
    expect(floats(await handle.getRegion([0, 0], [1, 4]))).toEqual([-1, -1, -1, -1]);
    handle.release();
    await waitFor(() => node.server.leases.ownedCount === 0, "the release");
  });

  it("does not copy an argument lease by default, and copies it with all", async () => {
    const node = await startNode({ clientInline: 1024 });
    expect(node.client.leaseCopies).toBe(LeaseCopies.Results);
    const argument = counting([64, 64]);
    const release = gate(node.model);

    const first = node.remote.sum(argument);
    await waitFor(() => node.model.calls === 1, "the function to run");
    expect(served(node.client)).toHaveLength(1);
    expect(served(node.client)[0]).toBe(argument);
    release();
    expect(await first).toBe(triangle(64 * 64));

    node.client.leaseCopies = LeaseCopies.All;
    const hold = gate(node.model);
    const second = node.remote.sum(argument);
    await waitFor(() => node.model.calls === 2, "the function to run again");
    expect(served(node.client)).toHaveLength(1);
    expect(served(node.client)[0]).not.toBe(argument);
    hold();
    expect(await second).toBe(triangle(64 * 64));
    expect(node.client.leases.ownedCount).toBe(0);
  });

  it("does not copy again a tensor the library made from a returned list", async () => {
    const node = await startNode({ serverInline: 1024 });
    const register = vi.spyOn(node.server.leases, "registerOwnedLeases");
    const handle = (await node.remote.invokeLeased(node.index("listed"), [4096])) as TensorLease;
    const [sources, , options] = register.mock.calls[0];
    expect(options?.converted?.has(sources[0] as Tensor)).toBe(true);
    expect(served(node.server)[0]).toBe(sources[0]);
    expect(floats(await handle.getRegion([4092], [4]))).toEqual([4092, 4093, 4094, 4095]);
    handle.release();
    await waitFor(() => node.server.leases.ownedCount === 0, "the release");
  });

  it("takes the three values, and the boolean of the first previews", async () => {
    const all = await startNode({ options: { leaseCopies: true } });
    expect(all.client.leaseCopies).toBe("all");
    const none = await startNode({ options: { leaseCopies: false } });
    expect(none.client.leaseCopies).toBe("none");
    const results = await startNode({ options: { leaseCopies: "results" } });
    expect(results.client.leaseCopies).toBe("results");
    await expect(startNode({ options: { leaseCopies: "some" as never } })).rejects.toThrow(
      'leaseCopies is "none", "results" or "all", not some.',
    );
  });
});

describe("refusals before any read", () => {
  it("refuse a head the declared shape does not accept, or above the declared maximum", async () => {
    const node = await startNode({ clientInline: 1024 });
    const reads = countReads(node.server);

    // Sent without the proxy's own check of the declaration.
    const shaped = node.client.invoke(node.id, node.index("shaped"), counting([64, 64]));
    expect(await failure(shaped)).toMatchObject({
      type: ErrorType.Exception,
      code: ExceptionCode.RuntimeException,
      message: "Argument `arg0` of `shaped` is declared Tensor<Float32>[*,4] and cannot hold Tensor<Float32>[64,64].",
    });
    expect(await failure(node.client.invoke(node.id, node.index("bounded"), counting([32, 32])))).toMatchObject({
      type: ErrorType.Management,
      code: ExceptionCode.ParserLimitExceeded,
    });
    // An inline tensor is not bounded by it.
    expect(await node.remote.bounded(counting([16]))).toBe(triangle(16));
    expect(reads.reads).toBe(0);
    expect(node.model.calls).toBe(1);
    expect(node.client.leases.ownedCount).toBe(0);
  });

  it("refuse arguments above maximumArgumentLoad, and a result above maximumResultLoad", async () => {
    const node = await startNode({ clientInline: 1024, serverInline: 1024 });
    const serverReads = countReads(node.server);
    const clientReads = countReads(node.client);
    node.server.maximumArgumentLoad = 8 * 1024;

    expect(await failure(node.remote.sum(counting([64, 64])))).toMatchObject({
      type: ErrorType.Management,
      code: ExceptionCode.ParserLimitExceeded,
      message: "The leased arguments of the call are 16384 bytes, above maximumArgumentLoad (8192).",
    });
    expect(serverReads.reads).toBe(0);

    node.client.maximumResultLoad = 8 * 1024;
    expect(await failure(node.remote.make(64, 64))).toMatchObject({
      type: ErrorType.Management,
      code: ExceptionCode.ParserLimitExceeded,
    });
    expect(clientReads.reads).toBe(0);
    // The result leases were released.
    await waitFor(() => node.server.leases.ownedCount === 0, "the release");
    expect(node.model.calls).toBe(1);
  });

  it("refuse a result head the declared return type does not accept", async () => {
    const node = await startNode({ serverInline: 1024 });
    // The caller declares the result a rank-1 tensor.
    const reply = node.client.invokeWith(node.id, node.index("make"), [64, 64], {
      returnType: t.tensor(t.f32, [null]),
      functionName: "make",
    });
    expect(await failure(reply)).toMatchObject({
      type: ErrorType.Exception,
      code: ExceptionCode.RuntimeException,
      message: "Return value of `make` is declared Tensor<Float32>[*] and cannot hold Tensor<Float32>[64,64].",
    });
    await waitFor(() => node.server.leases.ownedCount === 0, "the release");
  });
});

describe("argument admission", () => {
  it("makes a call wait while the others' loads fill maximumArgumentLoad, first come first served", async () => {
    const node = await startNode({ clientInline: 1024 });
    node.server.maximumArgumentLoad = 24 * 1024;
    const release = gate(node.model);

    const first = node.remote.sum(counting([64, 64])); // 16 KiB, admitted, held by the gate
    await waitFor(() => node.model.calls === 1, "the first call to run");
    const second = node.remote.sum(counting([32, 64])); // 8 KiB fits beside it
    await waitFor(() => node.model.calls === 2, "the second call to run");
    const third = node.remote.sum(counting([48, 64])); // 12 KiB waits
    await sleep(100);
    expect(node.model.calls).toBe(2);

    release();
    expect(await first).toBe(triangle(64 * 64));
    expect(await second).toBe(triangle(32 * 64));
    expect(await third).toBe(triangle(48 * 64));
    expect(node.server.leases.admittedArgumentLoad).toBe(0);
  });

  it("answers a call that waits longer than leaseStallTimeout with Timeout", async () => {
    const node = await startNode({ clientInline: 1024 });
    node.server.maximumArgumentLoad = 24 * 1024;
    node.server.leaseStallTimeout = 100;
    const release = gate(node.model);

    const first = node.remote.sum(counting([64, 64]));
    await waitFor(() => node.model.calls === 1, "the first call to run");
    expect(await failure(node.remote.sum(counting([48, 64])))).toMatchObject({
      type: ErrorType.Management,
      code: ExceptionCode.Timeout,
    });
    expect(node.model.calls).toBe(1);
    release();
    expect(await first).toBe(triangle(64 * 64));
    expect(node.client.leases.ownedCount).toBe(0);
  });

  it("bounds the loads of every connection of the process together, first come first served", async () => {
    const node = await startNode({ clientInline: 1024 });
    const other = await startNodeClient(node);
    other.inlineTensorLimit = 1024;
    const remote = (await other.attach(node.id, node.warehouse.getTypeDef(Model))) as ModelProxy;
    const ends = [...node.listener.connections];
    expect(ends).toHaveLength(2);
    // Each connection would take 64 KiB; the process takes 24 KiB in all.
    for (const end of ends) end.maximumArgumentLoad = 64 * 1024;
    node.warehouse.configuration.maximumArgumentLoad = 24 * 1024;
    const release = gate(node.model);

    const first = node.remote.sum(counting([64, 64])); // 16 KiB, admitted, held by the gate
    await waitFor(() => node.model.calls === 1, "the first call to run");
    const second = remote.sum(counting([48, 64])); // 12 KiB on the other connection: waits for the process
    const third = node.remote.sum(counting([16, 64])); // 4 KiB would fit, and waits behind the second
    await sleep(100);
    expect(node.model.calls).toBe(1);
    expect(node.server.leases.processArgumentLoad).toBe(16 * 1024);

    release();
    expect(await first).toBe(triangle(64 * 64));
    expect(await second).toBe(triangle(48 * 64));
    expect(await third).toBe(triangle(16 * 64));
    expect(node.server.leases.processArgumentLoad).toBe(0);
    for (const end of ends) expect(end.leases.admittedArgumentLoad).toBe(0);
  });

  it("answers a call above the process bound alone with ParserLimitExceeded before any read", async () => {
    const node = await startNode({ clientInline: 1024 });
    node.warehouse.configuration.maximumArgumentLoad = 8 * 1024;
    const reads = countReads(node.server);

    const error = await failure(node.remote.sum(counting([64, 64])));
    expect(error).toMatchObject({
      type: ErrorType.Management,
      code: ExceptionCode.ParserLimitExceeded,
      message: "The leased arguments of the call are 16384 bytes, above maximumArgumentLoad of this process (8192).",
    });
    expect(reads.reads).toBe(0);
    expect(node.model.calls).toBe(0);

    // 0 is no bound.
    node.warehouse.configuration.maximumArgumentLoad = 0;
    expect(await node.remote.sum(counting([64, 64]))).toBe(triangle(64 * 64));
  });

  it("answers a call that waits for the process longer than leaseStallTimeout with Timeout", async () => {
    const node = await startNode({ clientInline: 1024 });
    const other = await startNodeClient(node);
    other.inlineTensorLimit = 1024;
    const remote = (await other.attach(node.id, node.warehouse.getTypeDef(Model))) as ModelProxy;
    node.warehouse.configuration.maximumArgumentLoad = 24 * 1024;
    for (const end of node.listener.connections) end.leaseStallTimeout = 100;
    const release = gate(node.model);

    const first = node.remote.sum(counting([64, 64]));
    await waitFor(() => node.model.calls === 1, "the first call to run");
    expect(await failure(remote.sum(counting([48, 64])))).toMatchObject({
      type: ErrorType.Management,
      code: ExceptionCode.Timeout,
      message: "The call waited 100 ms for 12288 bytes of argument load.",
    });
    expect(node.model.calls).toBe(1);
    // The call that timed out left both counts.
    expect(node.server.leases.processArgumentLoad).toBe(16 * 1024);
    for (const end of node.listener.connections)
      expect(end.leases.admittedArgumentLoad).toBe(end === node.server ? 16 * 1024 : 0);
    release();
    expect(await first).toBe(triangle(64 * 64));
    expect(node.server.leases.processArgumentLoad).toBe(0);
  });

  it("gives back what the process counted for a connection when it closes", async () => {
    const node = await startNode({ clientInline: 1024 });
    const other = await startNodeClient(node);
    other.inlineTensorLimit = 1024;
    const remote = (await other.attach(node.id, node.warehouse.getTypeDef(Model))) as ModelProxy;
    node.warehouse.configuration.maximumArgumentLoad = 24 * 1024;
    const release = gate(node.model);

    const first = remote.sum(counting([64, 64])); // on the connection that will close
    first.catch(() => {});
    await waitFor(() => node.model.calls === 1, "the first call to run");
    const second = node.remote.sum(counting([48, 64])); // waits for the process
    await sleep(50);
    expect(node.model.calls).toBe(1);

    other.close();
    await waitFor(() => node.model.calls === 2, "the waiting call to be admitted at the close");
    expect(node.server.leases.processArgumentLoad).toBe(12 * 1024);
    release();
    expect(await second).toBe(triangle(48 * 64));
    expect(node.server.leases.processArgumentLoad).toBe(0);
  });
});

describe("result leases at the node", () => {
  it("refuse a result past maximumLeasedBytes or maximumLeases with Execution ParserLimitExceeded", async () => {
    const node = await startNode({ serverInline: 1024 });
    node.server.maximumLeasedBytes = 20 * 1024;
    const kept = (await node.remote.invokeLeased(node.index("make"), [64, 64])) as TensorLease; // 16 KiB
    expect(await failure(node.remote.invokeLeased(node.index("make"), [32, 64]))).toMatchObject({
      type: ErrorType.Exception,
      code: ExceptionCode.ParserLimitExceeded,
    });
    expect(node.model.calls).toBe(2);
    kept.release();
    await waitFor(() => node.server.leases.ownedCount === 0, "the release");

    node.server.maximumLeasedBytes = 0;
    node.server.maximumLeases = 1;
    const one = (await node.remote.invokeLeased(node.index("make"), [64, 64])) as TensorLease;
    expect(await failure(node.remote.invokeLeased(node.index("make"), [64, 64]))).toMatchObject({
      type: ErrorType.Exception,
      code: ExceptionCode.ParserLimitExceeded,
    });
    one.release();
    await waitFor(() => node.server.leases.ownedCount === 0, "the release");
    expect(await node.remote.invokeLeased(node.index("make"), [64, 64])).toBeInstanceOf(TensorLease);
  });

  it("end a result lease nobody reads at leaseIdleTimeout, and keep one passed back more often alive", async () => {
    const node = await startNode({ serverInline: 1024 });
    node.server.leaseIdleTimeout = 150;
    const reads = countReads(node.client);
    const notifications = watchNotifications(node.server);

    const forgotten = (await node.remote.invokeLeased(node.index("make"), [64, 64])) as TensorLease;
    const passed = (await node.remote.invokeLeased(node.index("make"), [64, 64])) as TensorLease;
    for (let i = 0; i < 8; i++) {
      await sleep(60);
      expect(await node.remote.sum(passed)).toBe(triangle(64 * 64));
    }
    expect(forgotten.isEnded).toBe(true);
    expect(forgotten.endCode).toBe(ExceptionCode.Timeout);
    expect(notifications).toEqual([EpPacketNotification.LeaseEnded]);
    expect(passed.isEnded).toBe(false);
    expect(reads.reads).toBe(0);
    passed.release();
    await waitFor(() => node.server.leases.ownedCount === 0, "the release");
  });
});

describe("stalls, give-ups and closes", () => {
  it("answer Timeout when the caller stops answering reads, and later calls proceed", async () => {
    const node = await startNode({ clientInline: 1024 });
    EpConnection.StaleFlushPollMs = 10;
    node.server.leaseStallTimeout = 150;
    node.client.stateDeliveryBound = 1024;
    const unsent = fakeUnsent(node.client);
    unsent.unsent = 10_000; // the caller's guard holds every read reply

    expect(await failure(node.remote.sum(counting([64, 64])))).toMatchObject({
      type: ErrorType.Management,
      code: ExceptionCode.Timeout,
    });
    expect(node.model.calls).toBe(0);
    unsent.unsent = 0;
    expect(await node.remote.sum(counting([64, 64]))).toBe(triangle(64 * 64));
    expect(node.server.leases.outstandingReads).toBe(0);
  });

  it("complete a call over a slow holder socket without dropping a read reply", async () => {
    const node = await startNode({ clientInline: 1024 });
    EpConnection.StaleFlushPollMs = 10;
    node.client.stateDeliveryBound = 4096; // half: 2 KiB
    node.server.tensorChunkSize = 1024;
    const unsent = fakeUnsent(node.client);
    unsent.unsent = 1500;
    const reply = node.remote.sum(counting([64, 64]));
    await waitFor(() => node.client.leases.waitingReads > 0, "a read to wait behind the guard");
    unsent.unsent = 0;
    expect(await reply).toBe(triangle(64 * 64));
  });

  it("complete two loads in opposite directions over slow sockets on both sides", async () => {
    const node = await startNode({ clientInline: 1024, serverInline: 1024 });
    EpConnection.StaleFlushPollMs = 10;
    node.client.stateDeliveryBound = 4096;
    node.server.stateDeliveryBound = 4096;
    node.client.tensorChunkSize = 1024;
    node.server.tensorChunkSize = 1024;
    const clientSocket = fakeUnsent(node.client);
    const serverSocket = fakeUnsent(node.server);
    // Both sockets report a backlog from the start: every read reply waits behind its guard.
    clientSocket.unsent = 1500;
    serverSocket.unsent = 1500;
    const drains = {
      client: vi.spyOn(node.client.leases as unknown as { scheduleDrain(): void }, "scheduleDrain"),
      server: vi.spyOn(node.server.leases as unknown as { scheduleDrain(): void }, "scheduleDrain"),
    };
    const loads = Promise.all([
      node.remote.sum(counting([64, 64])), // the node loads from the client
      node.remote.make(64, 64), // the client loads from the node
    ]);
    // Each side holds a read of the other's while it reads from the other: a waiting read does
    // not stop either side's reader.
    await waitFor(
      () => node.client.leases.waitingReads > 0 && node.server.leases.waitingReads > 0,
      "both sides to hold a read at once",
    );
    expect(drains.client).toHaveBeenCalled();
    expect(drains.server).toHaveBeenCalled();
    // Then each socket reports a backlog half of the time, out of step with the other.
    let tick = 0;
    const flapping = setInterval(() => {
      tick++;
      clientSocket.unsent = tick % 2 === 0 ? 1500 : 0;
      serverSocket.unsent = tick % 2 === 1 ? 1500 : 0;
    }, 15);
    try {
      const [argumentSum, result] = await loads;
      expect(argumentSum).toBe(triangle(64 * 64));
      expect(sum(result)).toBe(triangle(64 * 64));
    } finally {
      clearInterval(flapping);
    }
    await waitFor(() => node.server.leases.ownedCount === 0, "the result's release");
    expect(node.client.leases.ownedCount).toBe(0);
  });

  it("do not run the function when the caller gives up while the node loads", async () => {
    const node = await startNode({ clientInline: 1024 });
    EpConnection.StaleFlushPollMs = 10;
    node.client.stateDeliveryBound = 1024;
    const unsent = fakeUnsent(node.client);
    unsent.unsent = 10_000;
    const ended = watchNotifications(node.client);

    const reply = node.remote.sum(counting([64, 64]));
    await waitFor(() => node.client.leases.waitingReads > 0, "the node to read");
    reply.timeout(10);
    expect(await failure(reply)).toMatchObject({ code: ExceptionCode.Timeout });
    expect(ended).toContain(EpPacketNotification.LeaseEnded);
    unsent.unsent = 0;
    await waitFor(() => node.server.leases.heldCount === 0, "the node to drop its handles");
    await sleep(50);
    expect(node.model.calls).toBe(0);
    expect(node.client.leases.ownedCount).toBe(0);
    expect(node.server.leases.admittedArgumentLoad).toBe(0);
  });

  it("release the leases of a Leased reply to a call the caller gave up", async () => {
    const node = await startNode({ serverInline: 1024 });
    const register = vi.spyOn(node.server.leases, "registerOwnedLeases");
    const release = gate(node.model);
    const reply = node.remote.make(64, 64);
    await waitFor(() => node.model.calls === 1, "the call to run");
    reply.timeout(10);
    expect(await failure(reply)).toMatchObject({ code: ExceptionCode.Timeout });

    release();
    await waitFor(() => register.mock.calls.length === 1, "the node to lease its result");
    await waitFor(() => node.server.leases.ownedCount === 0, "the caller to release it");
    expect(node.client.leases.heldCount).toBe(0);
  });

  it("fail the call and empty both tables when the connection closes mid-load, in either direction", async () => {
    // The node loading an argument.
    {
      const node = await startNode({ clientInline: 1024 });
      EpConnection.StaleFlushPollMs = 10;
      node.client.stateDeliveryBound = 1024;
      fakeUnsent(node.client).unsent = 10_000;
      const reply = node.remote.sum(counting([64, 64]));
      await waitFor(() => node.client.leases.waitingReads > 0, "the node to read");
      node.client.close();
      expect(await failure(reply)).toMatchObject({ code: ExceptionCode.HostNotReachable });
      await waitFor(() => node.server.leases.heldCount === 0 && !node.server.isConnected, "the node's close");
      expect(node.client.leases.ownedCount).toBe(0);
      expect(node.server.leases.admittedArgumentLoad).toBe(0);
      expect(node.model.calls).toBe(0);
    }
    // The caller loading a result.
    {
      const node = await startNode({ serverInline: 1024 });
      EpConnection.StaleFlushPollMs = 10;
      node.server.stateDeliveryBound = 1024;
      fakeUnsent(node.server).unsent = 10_000;
      const reply = node.remote.make(64, 64);
      await waitFor(() => node.server.leases.waitingReads > 0, "the caller to read");
      node.server.close();
      expect(await failure(reply)).toMatchObject({ code: ExceptionCode.TransferFailed });
      await waitFor(() => !node.client.isConnected, "the caller's close");
      expect(node.client.leases.heldCount).toBe(0);
      await waitFor(() => node.server.leases.ownedCount === 0, "the node's table to empty");
    }
  });

  it("fail a stale handle locally after a reconnect, and send nothing for its release", async () => {
    const node = await startNode({ serverInline: 1024 });
    const handle = (await node.remote.invokeLeased(node.index("make"), [64, 64])) as TensorLease;
    node.server.close();
    await waitFor(() => !node.client.isConnected, "the close");
    await node.client.reconnect();
    await waitFor(() => node.listener.connections.size === 1 && [...node.listener.connections][0].isAuthenticated, "the new session");
    const notifications = watchNotifications(node.client);

    expect(handle.isDead).toBe(true);
    expect(await failure(node.client.invoke(node.id, node.index("sum"), handle))).toMatchObject({
      type: ErrorType.Management,
      code: ExceptionCode.TransferFailed,
      message: "Lease 1 belongs to a session that has closed.",
    });
    handle.release();
    await sleep(50);
    expect(notifications).not.toContain(EpPacketNotification.LeaseEnded);
  });

  it("lease nothing for a result that resolves after the caller has gone", async () => {
    const node = await startNode({ serverInline: 1024 });
    node.server.leaseIdleTimeout = 0; // a lease left behind would never end
    node.warehouse.configuration.maximumLeasedBytes = 1024 * 1024;
    const register = vi.spyOn(node.server.leases, "registerOwnedLeases");
    const release = gate(node.model);
    const reply = node.remote.make(64, 64);
    await waitFor(() => node.model.calls === 1, "the call to run");
    node.client.close();
    expect(await failure(reply)).toMatchObject({ code: ExceptionCode.HostNotReachable });
    await waitFor(() => !node.server.isConnected, "the node to see the close");

    release();
    await sleep(50);
    expect(register).not.toHaveBeenCalled();
    expect(node.server.leases.ownedCount).toBe(0);
    expect(node.server.leases.ownedResultBytes).toBe(0);
    // Nothing is registered on a table whose connection closed.
    expect(() => node.server.leases.registerOwnedLeases([counting([64, 64])], { idle: true })).toThrow(
      expect.objectContaining({ code: ExceptionCode.TransferFailed }),
    );

    // The process bound has all of its bytes for the next connection.
    node.warehouse.configuration.maximumLeasedBytes = 16 * 1024;
    const next = await startNodeClient(node);
    const handle = (await next.invokeLeased(node.id, node.index("make"), 64, 64)) as TensorLease;
    expect(handle).toBeInstanceOf(TensorLease);
    handle.release();
  });

  it("fail every load in flight at a close with 'Connection closed.', starting none of the queued reads", async () => {
    const node = await startNode({ serverInline: 64 });
    EpConnection.StaleFlushPollMs = 10;
    node.client.leaseReadWindow = 1;
    node.client.tensorChunkSize = 16;
    node.server.stateDeliveryBound = 1024;
    const a = (await node.remote.invokeLeased(node.index("make"), [8, 8])) as TensorLease;
    const b = (await node.remote.invokeLeased(node.index("make"), [8, 8])) as TensorLease;
    fakeUnsent(node.server).unsent = 10_000; // the node's guard holds every read
    const reads = countReads(node.client);
    const zeros = vi.spyOn(Tensor, "zeros");

    const loadA = failure(a.load());
    const loadB = failure(b.load());
    await waitFor(() => node.server.leases.waitingReads > 0, "the first read to wait");
    expect(reads.reads).toBe(1);
    node.client.close();

    for (const error of [await loadA, await loadB])
      expect(error).toMatchObject({ code: ExceptionCode.TransferFailed, message: "Connection closed." });
    // B's box was never allocated, and its reads never left.
    expect(zeros).toHaveBeenCalledTimes(1);
    expect(reads.reads).toBe(1);
    expect(node.client.leases.outstandingReads).toBe(0);
  });

  it("drop a call whose session ended while its managers held it, and resolve none of its ids", async () => {
    const node = await startNode({ modelOnClient: true, clientInline: 1024 });
    const typeDef = node.warehouse.getTypeDef(Model);
    const onClient = (await node.server.attach(node.clientModel!.instance!.id, typeDef)) as ModelProxy;
    // A result lease of the client's, id 2, held by the node.
    const handle = (await onClient.invokeLeased(typeDef.getFunctionByName("make")!.index, [64, 64])) as TensorLease;
    expect(handle.leaseId).toBe(2);
    const calls = node.clientModel!.calls;

    // The client's managers hold the next call until the session has changed.
    let letThrough!: () => void;
    const managers = new Promise<void>((resolve) => (letThrough = resolve));
    const internals = node.client as unknown as { tryApplyManagers(...args: unknown[]): Promise<boolean> };
    vi.spyOn(internals, "tryApplyManagers").mockImplementationOnce(async () => {
      await managers;
      return true;
    });
    const sent = watchReplies(node.client);
    const reply = onClient.sum(handle); // a return to owner, id 2
    await sleep(50);

    node.server.close();
    expect(await failure(reply)).toMatchObject({ code: ExceptionCode.HostNotReachable });
    await waitFor(() => !node.client.isConnected, "the close");
    await node.client.reconnect();
    await waitFor(() => node.client.isConnected, "the new session");
    // In the new session the client's first lease is id 2 again, for another tensor.
    expect(node.client.leases.registerOwnedLease(counting([2, 2]), { idle: true })).toBe(2);

    letThrough();
    await sleep(100);
    // The call ran on nothing and was answered in no session.
    expect(node.clientModel!.calls).toBe(calls);
    expect(node.clientModel!.received).toHaveLength(0);
    expect(sent).toHaveLength(0);
    expect(node.client.leases.heldCount).toBe(0);
  });

  it("keep a handle of this session sent with one of another connection until the call ends", async () => {
    const node = await startNode({ serverInline: 1024 });
    const other = await startNodeClient(node);
    const foreign = (await other.invokeLeased(node.id, node.index("make"), 32, 64)) as TensorLease;
    const own = (await node.remote.invokeLeased(node.index("make"), [16, 64])) as TensorLease;
    const owned = node.server.leases.ownedCount;

    // The foreign handle is loaded before the call is composed; the release waits for the call.
    const reply = node.client.invoke(node.id, node.index("three"), foreign, own, counting([4]));
    own.release();
    expect(own.isReleased).toBe(false);
    expect(await reply).toBe(triangle(32 * 64) + 1000 * triangle(16 * 64) + 1_000_000 * 6);
    expect(own.isReleased).toBe(true);
    await waitFor(() => node.server.leases.ownedCount === owned - 1, "the release after the call");
    foreign.release();
  });

  it("end a push stream's argument leases and admission when a send fails", async () => {
    const node = await startNode({ clientInline: 1024 });
    const send = node.server.send.bind(node.server);
    node.server.send = (message: Uint8Array): void => {
      const packet = new EpPacket();
      if (
        packet.parse(message, 0, message.length) > 0 &&
        packet.method === EpPacketMethod.Reply &&
        packet.reply === EpPacketReply.Chunk
      )
        throw new Error("The encrypted record is too large.");
      send(message);
    };
    const reply = node.client.invokeStream<Tensor>(StreamMode.Push, node.id, node.index("repeat"), counting([64, 64]));
    expect(await failure(reply)).toMatchObject({ type: ErrorType.Exception, code: ExceptionCode.RuntimeException });
    await waitFor(() => node.server.leases.heldCount === 0, "the argument handle to end");
    expect(node.server.leases.admittedArgumentLoad).toBe(0);
    expect(node.model.calls).toBe(1);
    expect((node.server as unknown as { invocations: Map<number, unknown> }).invocations.size).toBe(0);
  });
});

describe("argument payloads", () => {
  it("take width-wrapped keys, and a TypedMap<UInt8, Dynamic>, as the indexed form", async () => {
    const node = await startNode();
    const small = counting([4]);
    const expected = 6 + 1000 * 6 + 1_000_000 * 6;
    expect(
      await node.client.invokeWithArguments(
        node.id,
        node.index("three"),
        new Map([
          [u8(0), small],
          [u8(1), small],
          [u8(2), small],
        ]),
      ),
    ).toBe(expected);
    expect(
      await node.client.invokeWithArguments(
        node.id,
        node.index("three"),
        typedMap(t.u8, t.dynamic, new Map<unknown, unknown>([[0, small], [1, small], [2, small]])),
      ),
    ).toBe(expected);
  });

  it("fail a call with an argument index that is not 0 to 255 locally, as an argument error", async () => {
    const node = await startNode();
    const error = await failure(node.client.invokeWithArguments(node.id, node.index("sum"), new Map([[256, counting([4])]])));
    expect(error).toMatchObject({
      type: ErrorType.Exception,
      code: ExceptionCode.RuntimeException,
      message: "An argument index is 0 to 255; 256 is not one.",
    });
    expect(node.model.calls).toBe(0);
  });
});

describe("events and stream items", () => {
  it("skip a connection whose limits refuse an event's argument; the others receive it", async () => {
    const node = await startNode();
    const small = new Warehouse();
    small.configuration.parser.maximumAllocationSize = 1024;
    const other = await EpConnection.connect(`ws://127.0.0.1:${node.listener.port}`, small);
    open.unshift(async () => other.close());
    const typeDef = node.warehouse.getTypeDef(Model);
    const refusedRemote = (await other.attach(node.id, typeDef)) as ModelProxy;

    const received: unknown[] = [];
    const refusedReceived: unknown[] = [];
    await node.remote.onAsync("ticks", (value) => received.push(value));
    await refusedRemote.onAsync("ticks", (value) => refusedReceived.push(value));
    const refusedEnd = [...node.listener.connections].find((connection) => connection !== node.server)!;
    refusedEnd.enableRuntimeMetrics();
    const refusals: unknown[] = [];
    refusedEnd.onEventRefused = (refused) => refusals.push(refused);

    expect(() => node.model.ticks.emit(counting([32, 32]))).not.toThrow();
    await waitFor(() => received.length === 1, "the event");
    await sleep(50);
    expect(refusedReceived).toHaveLength(0);
    expect(refusals).toHaveLength(1);
    expect(refusedEnd.getRuntimeMetrics().refusedEvents).toBe(1);
    // Refused is not sent: the two counts do not overlap.
    expect(refusedEnd.getRuntimeMetrics().sentEvents).toBe(0);
    expect(other.isConnected).toBe(true);

    // A small one reaches both.
    node.model.ticks.emit(counting([4]));
    await waitFor(() => received.length === 2 && refusedReceived.length === 1, "the small event");
    expect(refusedEnd.getRuntimeMetrics().sentEvents).toBe(1);
    expect(refusedEnd.getRuntimeMetrics().refusedEvents).toBe(1);
  });

  it("skip a replayed historical event the subscriber's limits refuse, and replay the rest", async () => {
    const node = await startNode({ clientAllocation: 16 * 1024 });
    node.server.enableRuntimeMetrics();
    const refusals: Array<{ eventIndex: number }> = [];
    node.server.onEventRefused = (refused) => refusals.push(refused);
    const before = node.remote.cursor;

    node.model.history.emit(counting([4]));
    node.model.history.emit(counting([64, 128])); // 32 KiB, above the subscriber's 16 KiB
    node.model.history.emit(counting([8]));

    const received: Tensor[] = [];
    await node.remote.onFromAsync("history", before, (value) => received.push(value as Tensor));
    // The Subscribe was answered Completed, after the two that fit.
    expect(received.map((tensor) => tensor.shape)).toEqual([[4], [8]]);
    expect(refusals).toHaveLength(1);
    expect(refusals[0].eventIndex).toBe(node.remote.typeDef.getEventByName("history")!.index);
    expect(node.server.getRuntimeMetrics().refusedEvents).toBe(1);
    expect(node.server.getRuntimeMetrics().sentEvents).toBe(2);
    expect(node.client.isConnected).toBe(true);

    // The subscription is in place: a live event arrives.
    node.model.history.emit(counting([2]));
    await waitFor(() => received.length === 3, "the live event");
    expect(received[2].shape).toEqual([2]);
  });

  it("end a stream with ParserLimitExceeded at an item that does not fit, and stop pulling", async () => {
    const node = await startNode({ clientAllocation: 16 * 1024 });
    const items: unknown[] = [];
    const reply = node.client.invokeStream<Tensor>(StreamMode.Push, node.id, node.index("rows"), 64);
    reply.chunk((item) => items.push(item));
    expect(await failure(reply)).toMatchObject({ type: ErrorType.Exception, code: ExceptionCode.ParserLimitExceeded });
    await sleep(50);
    expect(items).toHaveLength(1);
    expect(node.model.pulled).toBe(2);
    expect((node.server as unknown as { invocations: Map<number, unknown> }).invocations.size).toBe(0);
  });
});

describe("a relay", () => {
  async function startRelay(settings: { downstreamInline?: number; upstreamInline?: number } = {}) {
    const origin = await startNode({ serverInline: settings.upstreamInline });
    const relayWarehouse = new Warehouse();
    relayWarehouse.registerManager(new AllowAll(), true);
    relayWarehouse.getLocalTypeDefByType(Layer);
    await relayWarehouse.put("sys", new MemoryStore());
    await relayWarehouse.open();
    const upstream = origin.client;
    upstream.warehouse = relayWarehouse;
    const relayed = upstream.getAttachedResource(origin.id)!;
    await relayWarehouse.put("sys/relay", relayed);
    // A function of the relay's own, served on the same downstream connection.
    const local = await relayWarehouse.put("sys/local", new Model());
    const relayListener = await EpServer.listen({
      port: 0,
      warehouse: relayWarehouse,
      allowUnauthorized: true,
      inlineTensorLimit: settings.upstreamInline,
    });
    const downstream = await EpConnection.connect(`ws://127.0.0.1:${relayListener.port}`, undefined, {
      inlineTensorLimit: settings.downstreamInline,
    });
    open.unshift(async () => {
      downstream.close();
      await relayListener.close();
    });
    await waitFor(() => relayListener.connections.size === 1 && [...relayListener.connections][0].isAuthenticated, "the relay's end");
    const viaRelay = (await downstream.get("sys/relay")) as unknown as ModelProxy;
    return { origin, upstream, downstream, viaRelay, local, relayEnd: [...relayListener.connections][0] };
  }

  it("forwards a leased argument and a leased result without loading them", async () => {
    const relay = await startRelay({ downstreamInline: 1024, upstreamInline: 1024 });
    const relayReads = countReads(relay.upstream);
    const relayReadsDown = countReads(relay.relayEnd);
    const loadsArguments = vi.spyOn(relay.relayEnd.leases, "loadArguments");
    const loadsResult = vi.spyOn(relay.upstream.leases, "loadResult");
    const registersUp = vi.spyOn(relay.upstream.leases, "registerOwnedLeases");
    const registersDown = vi.spyOn(relay.relayEnd.leases, "registerOwnedLeases");

    expect(await relay.viaRelay.sum(counting([64, 64]))).toBe(triangle(64 * 64));
    const result = await relay.viaRelay.make(64, 64);
    expect(sum(result)).toBe(triangle(64 * 64));
    // The relay forwarded each read: the elements passed through it, read for the next hop.
    expect(relayReadsDown.reads).toBeGreaterThan(0);
    expect(relayReads.reads).toBeGreaterThan(0);
    // It loaded neither: no argument load downstream, no result load upstream, and every lease
    // it gave on either hop reads a handle, not a tensor of its own.
    expect(loadsArguments).not.toHaveBeenCalled();
    expect(loadsResult).not.toHaveBeenCalled();
    expect(registersUp).toHaveBeenCalledTimes(1);
    expect(registersDown).toHaveBeenCalledTimes(1);
    for (const [sources] of [...registersUp.mock.calls, ...registersDown.mock.calls]) {
      expect(sources).toHaveLength(1);
      expect(sources[0]).toBeInstanceOf(TensorLease);
    }
    expect(relay.relayEnd.leases.ownedResultBytes).toBe(0);

    await waitFor(
      () => relay.origin.server.leases.ownedCount === 0 && relay.relayEnd.leases.ownedCount === 0,
      "every lease to end",
    );
    expect(relay.upstream.leases.ownedCount).toBe(0);
    expect(relay.upstream.leases.heldCount).toBe(0);
    expect(relay.relayEnd.leases.heldCount).toBe(0);
  });

  it("passes a handle back to the origin as the origin's own id", async () => {
    const relay = await startRelay({ upstreamInline: 1024 });
    const handle = (await relay.viaRelay.invokeLeased(relay.origin.index("make"), [64, 64])) as TensorLease;
    expect(handle).toBeInstanceOf(TensorLease);
    const originReads = countReads(relay.upstream);
    expect(await relay.viaRelay.sum(handle)).toBe(triangle(64 * 64));
    expect(originReads.reads).toBe(0);
    handle.release();
    await waitFor(() => relay.origin.server.leases.ownedCount === 0, "the release to reach the origin");
  });

  it("checks and admits a forwarding lease returned to it before loading it for a function of its own", async () => {
    const relay = await startRelay({ upstreamInline: 1024 });
    const local = (await relay.downstream.get("sys/local")) as unknown as ModelProxy;
    // A forwarding lease of the relay's, which reads the origin's result.
    const handle = (await relay.viaRelay.invokeLeased(relay.origin.index("make"), [64, 64])) as TensorLease;
    const upstreamReads = countReads(relay.upstream);

    // 16 KiB to load through the upstream connection: above the bound, nothing is read.
    relay.relayEnd.maximumArgumentLoad = 8 * 1024;
    expect(await failure(local.sum(handle))).toMatchObject({
      type: ErrorType.Management,
      code: ExceptionCode.ParserLimitExceeded,
      message: "The leased arguments of the call are 16384 bytes, above maximumArgumentLoad (8192).",
    });
    expect(upstreamReads.reads).toBe(0);
    expect(relay.local.calls).toBe(0);

    relay.relayEnd.maximumArgumentLoad = 64 * 1024;
    expect(await local.sum(handle)).toBe(triangle(64 * 64));
    expect(upstreamReads.reads).toBeGreaterThan(0);
    expect(relay.relayEnd.leases.admittedArgumentLoad).toBe(0);
    // Read for the call, and not kept in the handle the lease forwards.
    const forward = relay.relayEnd.leases.resolveReturned(handle.leaseId);
    expect(forward).toBeInstanceOf(TensorLease);
    expect((forward as TensorLease).isLoaded).toBe(false);
    handle.release();
    await waitFor(() => relay.origin.server.leases.ownedCount === 0, "the release to reach the origin");
  });

  it("passes an upstream error to the downstream caller", async () => {
    const relay = await startRelay({ downstreamInline: 1024 });
    expect(await failure(relay.viaRelay.fail(counting([4])))).toMatchObject({
      type: ErrorType.Exception,
      code: ExceptionCode.RuntimeException,
    });
    // The origin's refusal reaches the downstream caller with its own type and code.
    relay.origin.server.maximumArgumentLoad = 1024;
    const refused = await failure(relay.viaRelay.sum(counting([64, 64])));
    expect(refused).toMatchObject({ type: ErrorType.Management, code: ExceptionCode.ParserLimitExceeded });
  }, 30_000);

  it("refuses a forwarding lease past the downstream connection's maximumLeases before sending upstream", async () => {
    const relay = await startRelay({ downstreamInline: 1024 });
    relay.relayEnd.maximumLeases = 1;
    const calls = relay.origin.model.calls;
    expect(
      await failure(relay.viaRelay.three(counting([32, 64]), counting([4]), counting([32, 64]))),
    ).toMatchObject({ type: ErrorType.Management, code: ExceptionCode.ParserLimitExceeded });
    expect(relay.origin.model.calls).toBe(calls);
    expect(relay.upstream.leases.ownedCount).toBe(0);
  });
});

describe("a call whose value names a lease wrongly", () => {
  it("answers a return to owner of an id the node does not hold with TransferFailed", async () => {
    const node = await startNode();
    // A handle of this session for an odd id: the node's own parity, an id it never leased.
    const handle = node.client.leases.createHandle(new LeaseRef(3, TensorHead.of(counting([2, 3]))), "result");
    expect(await failure(node.remote.sum(handle))).toMatchObject({
      type: ErrorType.Management,
      code: ExceptionCode.TransferFailed,
    });
    expect(node.model.calls).toBe(0);
  });
});
