import { readFileSync } from "node:fs";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { AsyncException } from "../../src/core/AsyncException.js";
import type { AsyncReply } from "../../src/core/AsyncReply.js";
import { ErrorType } from "../../src/core/ErrorType.js";
import { ExceptionCode } from "../../src/core/ExceptionCode.js";
import { parse } from "../../src/data/Codec.js";
import { t, typedTuple } from "../../src/data/descriptors.js";
import { Tensor, float8E4M3ToNumber } from "../../src/data/Tensor.js";
import { TruIdentifier } from "../../src/data/TruIdentifier.js";
import { StreamMode } from "../../src/data/types/StreamMode.js";
import { wellKnownRecordsDecoded } from "../../src/data/wellKnown.js";
import { EpPacketReply } from "../../src/net/packets/EpPacketReply.js";
import { EpPacketRequest } from "../../src/net/packets/EpPacketRequest.js";
import { EpConnection, type EpConnectionOptions } from "../../src/protocol/EpConnection.js";
import type { LeaseHost } from "../../src/protocol/EpConnectionLeases.js";
import type { EpResource } from "../../src/protocol/EpResource.js";
import { EpServer } from "../../src/protocol/EpServer.js";
import { TensorLease } from "../../src/protocol/index.js";
import { AutoDelivered, Export, event, type EventSource } from "../../src/resource/decorators.js";
import { QuantizedTensor, QuantizedTensorError } from "../../src/resource/QuantizedTensor.js";
import { Record } from "../../src/resource/records.js";
import { Resource } from "../../src/resource/Resource.js";
import { Warehouse } from "../../src/resource/Warehouse.js";
import type { IPermissionsManager } from "../../src/security/permissions/IPermissionsManager.js";
import { Ruling } from "../../src/security/permissions/Ruling.js";
import { MemoryStore } from "../../src/stores/MemoryStore.js";

/**
 * Quantized tensors between two esiur-ts peers (docs/tensor-quantized.md): FP8 tensors and the
 * well-known `Esiur.QuantizedTensor` as properties, arguments, results and events, the record
 * with its `Values` leased in both lease positions, its validation at the member boundary on
 * send and on receipt, and a client with no warehouse.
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

const f32 = (shape: number[], values: number[]): Tensor =>
  new Tensor(TruIdentifier.Float32, shape, new Float32Array(values));
const bits = (element: TruIdentifier, shape: number[], bytes: number[]): Tensor =>
  new Tensor(element, shape, element === TruIdentifier.Int8 ? new Int8Array(bytes) : new Uint8Array(bytes));
const bytesOf = (tensor: unknown): number[] => Array.from((tensor as Tensor).data as Uint8Array);
const floatsOf = (tensor: unknown): number[] => Array.from((tensor as Tensor).data as Float32Array);

/** 1, NaN, -0, the largest finite value and the smallest subnormal. */
const E4M3_VALUES = [0x38, 0x7f, 0x80, 0x7e, 0x01];
const E5M2_VALUES = [0x3c, 0x7e, 0x80, 0x7b, 0x01];
/** The same with the sign changed: what `negate` gives back. */
const negated = (values: number[]): number[] => values.map((byte) => byte ^ 0x80);

const fp8Record = (element: TruIdentifier, values: number[]): QuantizedTensor =>
  new QuantizedTensor({ Scale: f32([], [0.5]), Values: bits(element, [values.length], values) });

/** Per-channel Int8 values of shape [rows, columns] on axis 0, scale 1/(row+1). */
function perChannel(rows: number, columns: number): QuantizedTensor {
  const values = Int8Array.from({ length: rows * columns }, (_, i) => (i % 251) - 125);
  return new QuantizedTensor({
    Blocks: [1, 0],
    Scale: f32([rows], Array.from({ length: rows }, (_, row) => 1 / (row + 1))),
    Values: new Tensor(TruIdentifier.Int8, [rows, columns], values),
  });
}

/** A record that breaks rule 2: a width without a packing. */
const BROKEN = "QuantizedTensor `Width` must be 0 without a packing, not 3.";
function broken(values: Tensor = bits(TruIdentifier.Int8, [3], [1, 2, 3])): QuantizedTensor {
  return new QuantizedTensor({ Scale: f32([], [1]), Values: values, Width: 3 });
}

/**
 * A record changed in place after it passed, as a record kept by reference can be: its own
 * side no longer checks it, and it is sent as it is (docs/tensor-quantized.md, "Validation").
 */
function unchecked<T extends QuantizedTensor>(record: T): T {
  (record as { validate: () => void }).validate = () => {};
  return record;
}

/** A record of an application with a `QuantizedTensor` in a field. */
class Holder extends Record {
  @Export(t.dynamic) accessor inner: unknown = null;
  @Export(t.string) accessor label: unknown = null;
}

function holder(inner: unknown): Holder {
  const record = new Holder();
  record.inner = inner;
  record.label = "held";
  return record;
}

/**
 * A value with `record` inside it, in each container the check of a received value walks
 * (docs/tensor-quantized.md, "Validation"), and two levels down.
 */
const CONTAINERS: Array<[string, (record: QuantizedTensor) => unknown]> = [
  ["a list", (record) => [1, record]],
  ["a map value", (record) => new Map<unknown, unknown>([["first", 1], ["second", record]])],
  ["a tuple", (record) => typedTuple([t.string, t.quantizedTensor], ["a", record])],
  ["a field of another record", (record) => holder(record)],
  ["a record in a map in a list", (record) => [new Map<unknown, unknown>([["k", holder(record)]])]],
];

class Quantizer extends Resource {
  received: unknown[] = [];
  /** What `make`, `nested`, `wrapped`, `items` and `anyItems` give, set by a test. */
  result: unknown = null;

  @Export(t.dynamic) accessor anything: unknown = null;
  @Export(t.dynamic) @AutoDelivered() notes: EventSource<unknown> = event<unknown>();

  @Export(t.i32, [t.dynamic])
  take(value: unknown): number {
    this.received.push(value);
    return 1;
  }

  @Export(t.dynamic, [])
  wrapped(): unknown {
    return this.result;
  }

  @Export(t.dynamic, [], { streamMode: StreamMode.Pull })
  async *anyItems(): AsyncGenerator<unknown> {
    yield "first";
    yield this.result;
    yield "never";
  }

  @Export(t.tensor(t.f8e4m3)) accessor activations: unknown = bits(TruIdentifier.Float8E4M3, [2, 2], [0x38, 0xc0, 0x30, 0x7e]);
  @Export(t.tensor(t.f8e5m2)) accessor gradients: unknown = bits(TruIdentifier.Float8E5M2, [3], [0x3c, 0x7c, 0x7e]);
  @Export(t.nullable(t.quantizedTensor)) accessor weights: unknown = fp8Record(TruIdentifier.Float8E4M3, E4M3_VALUES);

  @Export(t.nullable(t.quantizedTensor)) @AutoDelivered() updates: EventSource<unknown> = event<unknown>();

  /** Every FP8 value with its sign changed, which is exact, and the scale doubled. */
  @Export(t.quantizedTensor, [t.quantizedTensor])
  negate(record: QuantizedTensor): QuantizedTensor {
    this.received.push(record);
    const values = record.Values as Tensor;
    const fp8 = values.element === TruIdentifier.Float8E4M3 || values.element === TruIdentifier.Float8E5M2;
    const scale = record.Scale as Tensor;
    return new QuantizedTensor({
      Blocks: record.Blocks,
      Packing: record.Packing,
      Scale: new Tensor(TruIdentifier.Float32, scale.shape, (scale.data as Float32Array).map((v) => v * 2)),
      Values: fp8 ? new Tensor(values.element, values.shape, (values.data as Uint8Array).map((b) => b ^ 0x80)) : values,
      Width: record.Width,
      ZeroPoint: record.ZeroPoint,
    });
  }

  @Export(t.quantizedTensor, [])
  make(): unknown {
    return this.result;
  }

  @Export(t.dynamic, [])
  nested(): unknown {
    return [this.result];
  }

  @Export(t.quantizedTensor, [], { streamMode: StreamMode.Pull })
  async *items(): AsyncGenerator<unknown> {
    yield this.result;
  }
}

type QuantizerProxy = EpResource & {
  activations: unknown;
  gradients: unknown;
  weights: unknown;
  anything: unknown;
  take(value: unknown): AsyncReply<number>;
  wrapped(): AsyncReply<unknown>;
  negate(record: unknown): AsyncReply<QuantizedTensor>;
  make(): AsyncReply<QuantizedTensor>;
  nested(): AsyncReply<unknown[]>;
  on(name: string, listener: (value: unknown) => void): void;
};

const open: (() => Promise<void>)[] = [];

afterEach(async () => {
  for (const close of open.splice(0)) await close();
});

interface Node {
  warehouse: Warehouse;
  quantizer: Quantizer;
  id: number;
  listener: EpServer;
  client: EpConnection;
  /** The node's end of the client's connection. */
  server: EpConnection;
  remote: QuantizerProxy;
  fn(name: string): number;
  prop(name: string): number;
}

async function startNode(
  settings: {
    serverInline?: number;
    clientInline?: number;
    /** The client has no warehouse of its own. */
    bare?: boolean;
    clientAllocation?: number;
    options?: EpConnectionOptions;
    /** Set on the node's resource before it is put: never checked. */
    weights?: QuantizedTensor;
    /** The value of the dynamic property, set before the resource is put. */
    anything?: unknown;
    /** Attach the resource; true by default. */
    attach?: boolean;
  } = {},
): Promise<Node> {
  const warehouse = new Warehouse();
  warehouse.registerManager(new AllowAll(), true);
  warehouse.getLocalTypeDefByType(Holder);
  await warehouse.put("sys", new MemoryStore());
  const resource = new Quantizer();
  if (settings.weights) resource.weights = settings.weights;
  if (settings.anything !== undefined) resource.anything = settings.anything;
  const quantizer = await warehouse.put("sys/quantizer", resource);
  await warehouse.open();
  const typeDef = warehouse.getTypeDef(Quantizer);

  const listener = await EpServer.listen({
    port: 0,
    warehouse,
    allowUnauthorized: true,
    inlineTensorLimit: settings.serverInline,
  });
  const options = { inlineTensorLimit: settings.clientInline, ...settings.options };
  let client: EpConnection;
  if (settings.bare) {
    client = await EpConnection.connect(`ws://127.0.0.1:${listener.port}`, undefined, options);
  } else {
    const clientWarehouse = new Warehouse();
    clientWarehouse.getLocalTypeDefByType(Holder);
    if (settings.clientAllocation) clientWarehouse.configuration.parser.maximumAllocationSize = settings.clientAllocation;
    client = await EpConnection.connect(`ws://127.0.0.1:${listener.port}`, clientWarehouse, options);
  }
  open.unshift(async () => {
    client.close();
    await listener.close();
  });
  await waitFor(() => listener.connections.size === 1 && [...listener.connections][0].isAuthenticated, "the node's end");
  const id = quantizer.instance!.id;
  const remote = (settings.attach === false ? null : await client.attach(id, typeDef)) as QuantizerProxy;
  return {
    warehouse,
    quantizer,
    id,
    listener,
    client,
    server: [...listener.connections][0],
    remote,
    fn: (name) => typeDef.getFunctionByName(name)!.index,
    prop: (name) => typeDef.getPropertyByName(name)!.index,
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

/** Counts the lease reads a side sends. */
function countReads(connection: EpConnection): { reads: number } {
  const host = (connection.leases as unknown as { host: LeaseHost }).host;
  const sendRequest = host.sendRequest.bind(host);
  const counter = { reads: 0 };
  (host as { sendRequest: LeaseHost["sendRequest"] }).sendRequest = (action, value) => {
    if (action === EpPacketRequest.GetLeaseRegion) counter.reads++;
    return sendRequest(action, value);
  };
  return counter;
}

/** The requests a client sends, by code. */
function watchRequests(connection: EpConnection): EpPacketRequest[] {
  const seen: EpPacketRequest[] = [];
  const send = connection.sendRequest.bind(connection);
  connection.sendRequest = ((action: EpPacketRequest, ...args: unknown[]) => {
    seen.push(action);
    return send(action, ...args);
  }) as EpConnection["sendRequest"];
  return seen;
}

const refusal = (message: string) => ({
  type: ErrorType.Exception,
  code: ExceptionCode.RuntimeException,
  message,
});

describe("FP8 tensors and QuantizedTensor as properties", () => {
  it("reads an FP8 tensor property and a QuantizedTensor property on the other side", async () => {
    const node = await startNode();
    const activations = node.remote.activations as Tensor;
    expect(activations.element).toBe(TruIdentifier.Float8E4M3);
    expect(activations.shape).toEqual([2, 2]);
    expect(bytesOf(activations)).toEqual([0x38, 0xc0, 0x30, 0x7e]);
    const gradients = node.remote.gradients as Tensor;
    expect(gradients.element).toBe(TruIdentifier.Float8E5M2);
    expect(bytesOf(gradients)).toEqual([0x3c, 0x7c, 0x7e]);

    const weights = node.remote.weights as QuantizedTensor;
    expect(weights).toBeInstanceOf(QuantizedTensor);
    expect(weights.Blocks).toBeNull();
    expect((weights.Values as Tensor).element).toBe(TruIdentifier.Float8E4M3);
    expect(bytesOf(weights.Values)).toEqual(E4M3_VALUES);
    expect(floatsOf(weights.Scale)).toEqual([0.5]);

    // A modification of each travels whole.
    const changes: unknown[] = [];
    node.remote.on(":weights", (value) => changes.push(value));
    node.quantizer.weights = perChannel(2, 3);
    node.quantizer.activations = bits(TruIdentifier.Float8E4M3, [1], [0xff]);
    await waitFor(() => changes.length === 1 && bytesOf(node.remote.activations).length === 1, "the modifications");
    expect(Array.from(((node.remote.weights as QuantizedTensor).Values as Tensor).data as Int8Array)).toEqual([-125, -124, -123, -122, -121, -120]);
    expect(bytesOf(node.remote.activations)).toEqual([0xff]);
  });

  it("refuses a region of a QuantizedTensor property, which is never a head", async () => {
    const node = await startNode();
    expect(() => node.quantizer.instance!.modifiedRegion("weights", [0], [1])).toThrow(
      "Property `weights` holds no tensor to take a region of.",
    );
  });

  it("leaves a QuantizedTensor property the peer's limits refuse unfit, as any non-tensor value", async () => {
    const node = await startNode({ clientAllocation: 64 * 1024 });
    const index = node.prop("weights");
    const before = node.remote.weights;
    // Its tensors are not head candidates: 256 KiB of values, above the client's allocation limit.
    node.quantizer.weights = perChannel(512, 512);
    await waitFor(() => node.server.isPropertyStale(node.id, index), "the property to be unfit");
    expect(node.remote.weights).toBe(before);
  });
});

describe("a function that takes and returns a QuantizedTensor", () => {
  it.each([
    ["Float8E4M3", TruIdentifier.Float8E4M3, E4M3_VALUES],
    ["Float8E5M2", TruIdentifier.Float8E5M2, E5M2_VALUES],
  ])("negates %s values and doubles the scale, NaN, -0, the largest and the smallest included", async (_, element, values) => {
    const node = await startNode();
    const result = await node.remote.negate(fp8Record(element, values));
    expect(result).toBeInstanceOf(QuantizedTensor);
    expect((result.Values as Tensor).element).toBe(element);
    expect(bytesOf(result.Values)).toEqual(negated(values));
    expect(floatsOf(result.Scale)).toEqual([1]);
    expect(result.Blocks).toBeNull();
    expect(result.ZeroPoint).toBeNull();
    // The node received the bits as they were sent.
    expect(bytesOf((node.quantizer.received[0] as QuantizedTensor).Values)).toEqual(values);
    if (element === TruIdentifier.Float8E4M3) {
      const real = Array.from(result.dequantize().data as Float32Array);
      expect(real[0]).toBe(-1);
      expect(Number.isNaN(real[1])).toBe(true);
      expect(Object.is(real[2], 0)).toBe(true);
      expect(real[3]).toBe(-448);
      expect(real[4]).toBe(-float8E4M3ToNumber(0x01));
    }
  });

  it("leases per-channel Int8 values above inlineTensorLimit, as an argument and as a result", async () => {
    const node = await startNode({ serverInline: 1024, clientInline: 1024 });
    const serverReads = countReads(node.server);
    const clientReads = countReads(node.client);
    const record = perChannel(64, 64); // 4 KiB of values
    const result = await node.remote.negate(record);
    // Position 6, read by the node; position 8, read by the caller.
    expect(serverReads.reads).toBeGreaterThan(0);
    expect(clientReads.reads).toBeGreaterThan(0);
    expect(result.Blocks).toEqual([1, 0]);
    expect((result.Values as Tensor).element).toBe(TruIdentifier.Int8);
    expect(Array.from((result.Values as Tensor).data as Int8Array)).toEqual(Array.from((record.Values as Tensor).data as Int8Array));
    expect(floatsOf(result.Scale)).toEqual(floatsOf(record.Scale).map((v) => Math.fround(v * 2)));
    await waitFor(() => node.server.leases.ownedCount === 0 && node.client.leases.ownedCount === 0, "the releases");
  });

  it("hands over the record with a TensorLease in a leased field under the handle API, which fromLeased loads", async () => {
    const node = await startNode({ serverInline: 1024 });
    const clientReads = countReads(node.client);
    const record = perChannel(64, 64);
    const leased = (await node.client.invokeWith(node.id, node.fn("negate"), [record], { leased: true })) as QuantizedTensor;
    expect(leased).toBeInstanceOf(QuantizedTensor);
    expect(leased.Values).toBeInstanceOf(TensorLease);
    expect(leased.Scale).toBeInstanceOf(Tensor);
    expect(clientReads.reads).toBe(0);

    const whole = await QuantizedTensor.fromLeased(leased);
    expect(whole.Values).toBeInstanceOf(Tensor);
    expect(Array.from((whole.Values as Tensor).data as Int8Array)).toEqual(Array.from((record.Values as Tensor).data as Int8Array));
    expect(clientReads.reads).toBeGreaterThan(0);
    (leased.Values as TensorLease).release();
    await waitFor(() => node.server.leases.ownedCount === 0, "the release");
  });

  it("composes and leases the record from a client with no warehouse", async () => {
    const node = await startNode({ bare: true, serverInline: 1024, clientInline: 1024, attach: false });
    expect(node.client.warehouse).toBeFalsy();
    const requests = watchRequests(node.client);
    const serverReads = countReads(node.server);
    const record = perChannel(64, 64);
    const result = (await node.client.invoke(node.id, node.fn("negate"), record)) as QuantizedTensor;
    expect(serverReads.reads).toBeGreaterThan(0);
    expect(result).toBeInstanceOf(QuantizedTensor);
    expect(Array.from((result.Values as Tensor).data as Int8Array)).toEqual(Array.from((record.Values as Tensor).data as Int8Array));

    const leased = (await node.client.invokeWith(node.id, node.fn("negate"), [record], { leased: true })) as QuantizedTensor;
    expect(leased.Values).toBeInstanceOf(TensorLease);
    const whole = await QuantizedTensor.fromLeased(leased);
    expect((whole.Values as Tensor).shape).toEqual([64, 64]);
    (leased.Values as TensorLease).release();
    expect(requests).not.toContain(EpPacketRequest.TypeDefById);
  });
});

describe("validation on send", () => {
  it("refuses an argument before anything is sent", async () => {
    const node = await startNode();
    expect(() => node.remote.negate(broken())).toThrow(QuantizedTensorError);
    expect(() => node.remote.negate(broken())).toThrow(BROKEN);
    // A call through the connection fails locally.
    expect(await failure(node.client.invoke(node.id, node.fn("negate"), broken()))).toMatchObject(refusal(BROKEN));
    await sleep(20);
    expect(node.quantizer.received).toHaveLength(0);
  });

  it("refuses a property value before it is stored, journaled or sent, and a proxy's write before SetProperty", async () => {
    const node = await startNode();
    const before = node.quantizer.weights;
    expect(() => (node.quantizer.weights = broken())).toThrow(BROKEN);
    expect(node.quantizer.weights).toBe(before);

    const requests = watchRequests(node.client);
    expect(() => (node.remote.weights = broken())).toThrow(BROKEN);
    expect(requests).not.toContain(EpPacketRequest.SetProperty);
    expect(node.quantizer.weights).toBe(before);
  });

  it("refuses an event before it is sent", async () => {
    const node = await startNode();
    const occurrences: unknown[] = [];
    node.remote.on("updates", (value) => occurrences.push(value));
    expect(() => node.quantizer.updates.emit(broken())).toThrow(BROKEN);
    node.quantizer.updates.emit(perChannel(2, 3));
    await waitFor(() => occurrences.length === 1, "the event");
    expect(occurrences[0]).toBeInstanceOf(QuantizedTensor);
  });

  it("answers a return value that breaks the rules with Execution RuntimeException", async () => {
    const node = await startNode();
    node.quantizer.result = broken();
    expect(await failure(node.remote.make())).toMatchObject(refusal(BROKEN));
  });

  it("checks only a top-level record: one inside another value and a stream item are sent", async () => {
    const node = await startNode();
    const replies: number[] = [];
    const sendReply = node.server.sendReply.bind(node.server);
    node.server.sendReply = ((...args: Parameters<EpConnection["sendReply"]>) => {
      replies.push(args[0]);
      return sendReply(...args);
    }) as EpConnection["sendReply"];

    // The node sends each of them; it is the receiver that refuses ("validation on receipt").
    node.quantizer.result = broken();
    await failure(node.remote.nested());
    expect(replies).toEqual([EpPacketReply.Completed]);
    // An argument: nothing throws on the caller, and the node answers.
    expect(await failure(node.remote.take([broken()]))).toMatchObject(refusal(BROKEN));
    // A property value and an event with the record inside are stored and sent.
    node.quantizer.anything = [broken()];
    node.quantizer.notes.emit([broken()]);
    expect((node.quantizer.anything as unknown[])[0]).toBeInstanceOf(QuantizedTensor);

    replies.length = 0;
    const items = node.client.invokeStream(StreamMode.Pull, node.id, node.fn("items"));
    await failure((async () => {
      for await (const _ of items) void _;
    })());
    expect(replies).toContain(EpPacketReply.Chunk);
  });
});

describe("validation on receipt", () => {
  // Every rule's message of the shared fixture, not only one, reaches the other side unchanged.
  it("refuses each record of the fixture's quantizedRejects with its own message at every request boundary", async () => {
    interface Outcome {
      errorType: "Exception";
      code: number;
    }
    const fixture = JSON.parse(
      readFileSync(new URL("../conformance/fixtures/tensor-v1.json", import.meta.url), "utf8"),
    ) as {
      quantizedRejects: Array<{
        name: string;
        kind: string;
        hex: string;
        message: string;
        outcomes?: { send: string; argument: Outcome; writtenProperty: Outcome; returnValue: Outcome; reply: Outcome & { local: boolean } };
      }>;
    };
    const records = fixture.quantizedRejects.filter((entry) => entry.kind === "record");
    expect(records.length).toBeGreaterThan(10);
    const expected = (outcome: Outcome, message: string) => {
      expect(outcome.errorType).toBe("Exception");
      return { type: ErrorType.Exception, code: outcome.code, message };
    };

    const node = await startNode();
    const weights = node.quantizer.weights;
    for (const entry of records) {
      const outcomes = entry.outcomes!;
      // The parser never validates: each decode is a fresh record, as the wire gives it.
      const read = () => parse(Uint8Array.from(Buffer.from(entry.hex, "hex"))) as QuantizedTensor;
      const label = { entry: entry.name };

      // On send: refused before anything is sent.
      expect(outcomes.send).toBe("refused");
      expect(() => node.remote.negate(read()), entry.name).toThrow(entry.message);
      // An argument the node receives.
      expect({ ...label, error: await failure(node.remote.negate(unchecked(read()))) }).toMatchObject({
        ...label,
        error: expected(outcomes.argument, entry.message),
      });
      // A value written by SetProperty.
      expect({ ...label, error: await failure(node.client.set(node.id, node.prop("weights"), read())) }).toMatchObject({
        ...label,
        error: expected(outcomes.writtenProperty, entry.message),
      });
      // A return value the node checks before it answers.
      node.quantizer.result = read();
      expect({ ...label, error: await failure(node.remote.make()) }).toMatchObject({
        ...label,
        error: expected(outcomes.returnValue, entry.message),
      });
      // A reply the caller checks on receipt, failing locally.
      expect(outcomes.reply.local).toBe(true);
      node.quantizer.result = unchecked(read());
      expect({ ...label, error: await failure(node.remote.make()) }).toMatchObject({
        ...label,
        error: expected(outcomes.reply, entry.message),
      });
    }
    expect(node.quantizer.received).toHaveLength(0);
    expect(node.quantizer.weights).toBe(weights);
  });

  // Rule 0: integer fields sent as other types. A record sent unchecked is written as it was
  // decoded, never narrowed to the declared types, so the node sees the value that was sent.
  it("refuses each record of the fixture's quantizedFields that breaks rule 0, and takes the ones in range", async () => {
    const fixture = JSON.parse(
      readFileSync(new URL("../conformance/fixtures/tensor-v1.json", import.meta.url), "utf8"),
    ) as { quantizedFields: Array<{ name: string; hex: string; message: string | null }> };
    const refused = fixture.quantizedFields.filter((entry) => entry.message !== null);
    expect(refused.length).toBeGreaterThanOrEqual(7);

    const node = await startNode();
    const weights = node.quantizer.weights;
    for (const entry of fixture.quantizedFields) {
      const read = () => parse(Uint8Array.from(Buffer.from(entry.hex, "hex"))) as QuantizedTensor;
      const label = { entry: entry.name };
      if (entry.message === null) {
        // In range: an argument and a return value go through and dequantize the same.
        const expected = Array.from(read().dequantize().toBytes());
        node.quantizer.received.length = 0;
        await node.remote.negate(read());
        expect(Array.from((node.quantizer.received[0] as QuantizedTensor).dequantize().toBytes()), entry.name).toEqual(expected);
        node.quantizer.received.length = 0;
        node.quantizer.result = read();
        expect(Array.from((await node.remote.make()).dequantize().toBytes()), entry.name).toEqual(expected);
        continue;
      }
      expect(() => node.remote.negate(read()), entry.name).toThrow(entry.message);
      expect({ ...label, error: await failure(node.remote.negate(unchecked(read()))) }).toMatchObject({ ...label, error: refusal(entry.message) });
      expect({ ...label, error: await failure(node.client.set(node.id, node.prop("weights"), read())) }).toMatchObject({
        ...label,
        error: refusal(entry.message),
      });
      node.quantizer.result = read();
      expect({ ...label, error: await failure(node.remote.make()) }).toMatchObject({ ...label, error: refusal(entry.message) });
      node.quantizer.result = unchecked(read());
      expect({ ...label, error: await failure(node.remote.make()) }).toMatchObject({ ...label, error: refusal(entry.message) });
    }
    expect(node.quantizer.weights).toBe(weights);
  });

  it("answers an argument that breaks the rules with Execution RuntimeException", async () => {
    const node = await startNode();
    expect(await failure(node.remote.negate(unchecked(broken())))).toMatchObject(refusal(BROKEN));
    expect(node.quantizer.received).toHaveLength(0);
    // The connection serves the next call.
    expect((await node.remote.negate(perChannel(2, 3))).Blocks).toEqual([1, 0]);
  });

  it("refuses a leased argument from its heads, before any of it is loaded", async () => {
    const node = await startNode({ clientInline: 1024 });
    const serverReads = countReads(node.server);
    const record = unchecked(broken(new Tensor(TruIdentifier.Int8, [4096], new Int8Array(4096))));
    expect(await failure(node.remote.negate(record))).toMatchObject(refusal(BROKEN));
    expect(serverReads.reads).toBe(0);
    expect(node.quantizer.received).toHaveLength(0);
    await waitFor(() => node.client.leases.ownedCount === 0, "the call's leases to end");
  });

  it("answers a written property value that breaks the rules with Execution RuntimeException", async () => {
    const node = await startNode();
    const before = node.quantizer.weights;
    // The connection itself checks nothing, so this reaches the node.
    expect(await failure(node.client.set(node.id, node.prop("weights"), broken()))).toMatchObject(refusal(BROKEN));
    expect(node.quantizer.weights).toBe(before);
  });

  it("fails a reply that breaks the rules locally", async () => {
    const node = await startNode();
    node.quantizer.result = unchecked(broken());
    expect(await failure(node.remote.make())).toMatchObject(refusal(BROKEN));
  });

  it("fails a Leased reply from its heads and releases its leases, loading nothing; so does the handle API", async () => {
    const node = await startNode({ serverInline: 1024 });
    const clientReads = countReads(node.client);
    node.quantizer.result = unchecked(broken(new Tensor(TruIdentifier.Int8, [4096], new Int8Array(4096))));

    expect(await failure(node.remote.make())).toMatchObject(refusal(BROKEN));
    await waitFor(() => node.server.leases.ownedCount === 0, "the release");

    expect(await failure(node.client.invokeWith(node.id, node.fn("make"), [], { leased: true }))).toMatchObject(refusal(BROKEN));
    await waitFor(() => node.server.leases.ownedCount === 0, "the release");
    expect(clientReads.reads).toBe(0);
  });

  it("checks a reply's record from its heads before any read, then maximumResultLoad", async () => {
    const node = await startNode({ serverInline: 1024 });
    const big = new Tensor(TruIdentifier.Int8, [4096], new Int8Array(4096));
    const options = { returnType: t.quantizedTensor, functionName: "make" };

    // `Scale` is declared `Dynamic`, so no declaration refuses its head: the record's own rule 3
    // does, from the head alone and before any read.
    const reads = watchRequests(node.client);
    node.quantizer.result = unchecked(new QuantizedTensor({ Scale: big, Values: bits(TruIdentifier.Int8, [3], [1, 2, 3]) }));
    expect(await failure(node.client.invokeWith(node.id, node.fn("make"), [], options))).toMatchObject(
      refusal("QuantizedTensor `Scale` must be a tensor of Float16, BFloat16, Float32 or Float64, not Tensor<Int8>[4096]."),
    );
    expect(reads).not.toContain(EpPacketRequest.GetLeaseRegion);
    await waitFor(() => node.server.leases.ownedCount === 0, "the release");

    // A record that breaks a rule, with a head above maximumResultLoad.
    node.client.maximumResultLoad = 1024;
    node.quantizer.result = unchecked(broken(big));
    expect(await failure(node.client.invokeWith(node.id, node.fn("make"), [], options))).toMatchObject(refusal(BROKEN));
    await waitFor(() => node.server.leases.ownedCount === 0, "the release");

    // A record that passes, above maximumResultLoad.
    node.quantizer.result = new QuantizedTensor({ Scale: f32([], [1]), Values: big });
    expect(await failure(node.client.invokeWith(node.id, node.fn("make"), [], options))).toMatchObject({
      type: ErrorType.Management,
      code: ExceptionCode.ParserLimitExceeded,
    });
  });

  it("fails the attach of a resource whose property breaks the rules", async () => {
    const node = await startNode({ weights: broken(), attach: false });
    const requests = watchRequests(node.client);
    const typeDef = node.warehouse.getTypeDef(Quantizer);
    expect(await failure(node.client.attach(node.id, typeDef))).toMatchObject(refusal(BROKEN));
    await sleep(50);
    // Nothing is asked again.
    expect(requests.filter((request) => request === EpPacketRequest.AttachResource)).toHaveLength(1);
  });

  it("drops a PropertyModified that breaks the rules; the property keeps its value and nothing reattaches", async () => {
    const node = await startNode();
    const requests = watchRequests(node.client);
    const before = node.remote.weights;
    const changes: unknown[] = [];
    node.remote.on(":weights", (value) => changes.push(value));

    node.quantizer.weights = unchecked(broken());
    node.quantizer.activations = bits(TruIdentifier.Float8E4M3, [1], [0x01]);
    await waitFor(() => bytesOf(node.remote.activations).length === 1, "the next modification");
    await sleep(20);
    expect(changes).toHaveLength(0);
    expect(node.remote.weights).toBe(before);
    expect(requests).not.toContain(EpPacketRequest.ReattachResource);
    expect(requests).not.toContain(EpPacketRequest.AttachResource);

    // The next record that passes is applied.
    node.quantizer.weights = perChannel(2, 3);
    await waitFor(() => changes.length === 1, "the next record");
    expect((node.remote.weights as QuantizedTensor).Blocks).toEqual([1, 0]);
  });

  it("drops an event that breaks the rules", async () => {
    const node = await startNode();
    const occurrences: unknown[] = [];
    node.remote.on("updates", (value) => occurrences.push(value));
    node.quantizer.updates.emit(unchecked(broken()));
    node.quantizer.updates.emit(perChannel(2, 3));
    await waitFor(() => occurrences.length === 1, "the event");
    await sleep(20);
    expect(occurrences).toHaveLength(1);
    expect((occurrences[0] as QuantizedTensor).Blocks).toEqual([1, 0]);
  });

  it("fails the reattach of a resource whose property breaks the rules, and restores the others", async () => {
    const warehouse = new Warehouse();
    warehouse.registerManager(new AllowAll(), true);
    await warehouse.put("sys", new MemoryStore());
    const failing = await warehouse.put("sys/failing", new Quantizer());
    const passing = await warehouse.put("sys/passing", new Quantizer());
    await warehouse.open();
    const typeDef = warehouse.getTypeDef(Quantizer);
    const listener = await EpServer.listen({ port: 0, warehouse, allowUnauthorized: true });
    const client = await EpConnection.connect(`ws://127.0.0.1:${listener.port}`, new Warehouse(), {
      autoReconnect: true,
      reconnectInterval: 20,
    });
    open.unshift(async () => {
      client.close();
      await listener.close();
    });
    const failingProxy = (await client.attach(failing.instance!.id, typeDef)) as QuantizerProxy;
    const passingProxy = (await client.attach(passing.instance!.id, typeDef)) as QuantizerProxy;
    const before = failingProxy.weights;
    const gradientsBefore = failingProxy.gradients;
    const revisionBefore = failingProxy.cursor.revision;

    for (const connection of [...listener.connections]) connection.close();
    await waitFor(() => !client.isConnected, "the disconnect");
    await waitFor(() => listener.connections.size === 0, "the node to let go");
    // The delta holds a property that passes as well as the record that fails.
    failing.gradients = bits(TruIdentifier.Float8E5M2, [3], [0x38, 0x38, 0x38]);
    failing.weights = unchecked(broken());
    passing.weights = perChannel(2, 3);

    await waitFor(() => client.isConnected && client.lastReconnectMetrics !== undefined, "the reconnect");
    expect(client.lastReconnectMetrics).toMatchObject({ restoredResources: 1, failedResources: 1 });
    expect((passingProxy.weights as QuantizedTensor).Blocks).toEqual([1, 0]);
    expect(failingProxy.weights).toBe(before);
    // Nothing of the refused delta is applied, and the proxy keeps the cursor it had, so the
    // node's revision does not hide the rest of the delta from a later reattach.
    expect(failingProxy.gradients).toBe(gradientsBefore);
    expect(failingProxy.cursor.revision).toBe(revisionBefore);
    expect(failingProxy.reattachCursor.isEmpty).toBe(true);
    // It is no longer attached on this connection: what the node still sends for it is not
    // applied on top of the state it lacks.
    expect(client.getAttachedResource(failing.instance!.id)).toBeUndefined();
    expect(client.getAttachedResource(passing.instance!.id)).toBeDefined();
    failing.gradients = bits(TruIdentifier.Float8E5M2, [3], [0x40, 0x40, 0x40]);

    // Nothing reattaches it on its own.
    const requests = watchRequests(client);
    await sleep(100);
    expect(failingProxy.gradients).toBe(gradientsBefore);
    expect(requests).not.toContain(EpPacketRequest.ReattachResource);
    expect(requests).not.toContain(EpPacketRequest.AttachResource);
  });
});

describe("validation on receipt of a record inside another value", () => {
  const good = (): QuantizedTensor => perChannel(2, 3);

  for (const [where, wrap] of CONTAINERS) {
    it(`refuses a record in ${where} at every request boundary`, async () => {
      const node = await startNode();

      // An argument: the function is not called.
      expect(await failure(node.remote.take(wrap(broken())))).toMatchObject(refusal(BROKEN));
      expect(node.quantizer.received).toHaveLength(0);
      // A value written by SetProperty: nothing is stored.
      expect(await failure(node.client.set(node.id, node.prop("anything"), wrap(broken())))).toMatchObject(
        refusal(BROKEN),
      );
      expect(node.quantizer.anything).toBeNull();
      // A reply: it fails its request locally. The node sent it, since it checks the top level only.
      node.quantizer.result = wrap(broken());
      expect(await failure(node.remote.wrapped())).toMatchObject(refusal(BROKEN));

      // The same value with a record that passes goes through each of them.
      expect(await node.remote.take(wrap(good()))).toBe(1);
      expect(node.quantizer.received).toHaveLength(1);
      // (A record of the client's definition is decoded as a plain object at the node, which
      // cannot publish it to its subscribers: it is left out of this step.)
      if (!where.includes("record")) {
        await node.client.set(node.id, node.prop("anything"), wrap(good()));
        expect(node.quantizer.anything).not.toBeNull();
      }
      node.quantizer.result = wrap(good());
      expect(await node.remote.wrapped()).toBeTruthy();
    });

    it(`drops a PropertyModified and an event with a record in ${where}, and fails the attach`, async () => {
      const node = await startNode();
      const requests = watchRequests(node.client);
      const changes: unknown[] = [];
      const occurrences: unknown[] = [];
      node.remote.on(":anything", (value) => changes.push(value));
      node.remote.on("notes", (value) => occurrences.push(value));

      node.quantizer.anything = wrap(broken());
      node.quantizer.notes.emit(wrap(broken()));
      node.quantizer.notes.emit("after");
      await waitFor(() => occurrences.length === 1, "the next event");
      await sleep(20);
      expect(occurrences).toEqual(["after"]);
      expect(changes).toHaveLength(0);
      expect(node.remote.anything).toBeNull();
      expect(requests).not.toContain(EpPacketRequest.ReattachResource);

      // The next value that passes is applied.
      node.quantizer.anything = wrap(good());
      await waitFor(() => changes.length === 1, "the next value");

      // A new client cannot attach while the property holds the record. It has no class for
      // the application's record, which it decodes as a plain object, and walks all the same.
      node.quantizer.anything = wrap(broken());
      const second = await EpConnection.connect(`ws://127.0.0.1:${node.listener.port}`, new Warehouse());
      open.unshift(async () => second.close());
      const typeDef = node.warehouse.getTypeDef(Quantizer);
      expect(await failure(second.attach(node.id, typeDef))).toMatchObject(refusal(BROKEN));
    });

    it(`ends a stream with the error of an item that has a record in ${where}`, async () => {
      const node = await startNode();
      node.quantizer.result = wrap(broken());
      const items: unknown[] = [];
      const error = await failure(
        (async () => {
          for await (const item of node.client.invokeStream(StreamMode.Pull, node.id, node.fn("anyItems")))
            items.push(item);
        })(),
      );
      expect(error).toMatchObject(refusal(BROKEN));
      expect(items).toEqual(["first"]);

      node.quantizer.result = wrap(good());
      items.length = 0;
      for await (const item of node.client.invokeStream(StreamMode.Pull, node.id, node.fn("anyItems"))) items.push(item);
      expect(items).toHaveLength(3);
    });
  }

  it("ends a stream with the error of an item that is itself a record", async () => {
    const node = await startNode();
    node.quantizer.result = unchecked(broken());
    const items: unknown[] = [];
    const error = await failure(
      (async () => {
        for await (const item of node.client.invokeStream(StreamMode.Pull, node.id, node.fn("items"))) items.push(item);
      })(),
    );
    expect(error).toMatchObject(refusal(BROKEN));
    expect(items).toHaveLength(0);
  });

  it("gives the message of the first record in the order of the bytes", async () => {
    const node = await startNode();
    const other = new QuantizedTensor({ Scale: null, Values: bits(TruIdentifier.Int8, [3], [1, 2, 3]) });
    expect(await failure(node.remote.take([perChannel(2, 3), [other], broken()]))).toMatchObject(
      refusal("QuantizedTensor `Scale` must not be null."),
    );
    expect(await failure(node.remote.take([broken(), [other]]))).toMatchObject(refusal(BROKEN));
  });

  it("walks a value only when the parser decoded a well-known record in its message", async () => {
    const node = await startNode();
    const validate = vi.spyOn(QuantizedTensor.prototype, "validate");
    try {
      const before = wellKnownRecordsDecoded();
      expect(await node.remote.take([1, [2, 3], new Map([["k", "v"]])])).toBe(1);
      expect(wellKnownRecordsDecoded()).toBe(before);
      expect(validate).not.toHaveBeenCalled();
      // One record in the message: the node's check of it, once, though it is two lists down.
      expect(await node.remote.take([1, [perChannel(2, 3)]])).toBe(1);
      expect(wellKnownRecordsDecoded()).toBe(before + 1);
      expect(validate).toHaveBeenCalledTimes(1);
    } finally {
      validate.mockRestore();
    }
  });

  it("leaves a record inside a value unchecked at a relay, and checks it at the node and the caller", async () => {
    const { origin, viaRelay } = await startRelay();
    const validate = vi.spyOn(QuantizedTensor.prototype, "validate");
    try {
      expect(await failure(viaRelay.take([broken()]))).toMatchObject(refusal(BROKEN));
      expect(origin.quantizer.received).toHaveLength(0);
      expect(validate).toHaveBeenCalledTimes(1);

      validate.mockClear();
      origin.quantizer.result = [broken()];
      expect(await failure(viaRelay.wrapped())).toMatchObject(refusal(BROKEN));
      expect(validate).toHaveBeenCalledTimes(1);
    } finally {
      validate.mockRestore();
    }
  });
});

async function startRelay() {
  const origin = await startNode();
  const relayWarehouse = new Warehouse();
  relayWarehouse.registerManager(new AllowAll(), true);
  await relayWarehouse.put("sys", new MemoryStore());
  await relayWarehouse.open();
  const upstream = origin.client;
  upstream.warehouse = relayWarehouse;
  await relayWarehouse.put("sys/relay", upstream.getAttachedResource(origin.id)!);
  const relayListener = await EpServer.listen({ port: 0, warehouse: relayWarehouse, allowUnauthorized: true });
  const downstream = await EpConnection.connect(`ws://127.0.0.1:${relayListener.port}`);
  open.unshift(async () => {
    downstream.close();
    await relayListener.close();
  });
  await waitFor(() => relayListener.connections.size === 1 && [...relayListener.connections][0].isAuthenticated, "the relay's end");
  const viaRelay = (await downstream.get("sys/relay")) as unknown as QuantizerProxy;
  return { origin, downstream, viaRelay };
}

describe("a relay", () => {
  it("forwards a record it passes through unchecked; the node that binds it, and the caller, check it", async () => {
    const { origin, downstream, viaRelay } = await startRelay();
    // Who refused: the origin answering an error, or the caller failing a reply it was sent.
    const originErrors = vi.spyOn(origin.server as unknown as { sendError: () => void }, "sendError");
    const downstreamErrors = vi.spyOn(downstream as unknown as { replyError: () => void }, "replyError");
    // Each side that checks a record it decoded calls validate on it once; the senders' records
    // here skip their own check, so the count is the checks of the receivers alone.
    const validate = vi.spyOn(QuantizedTensor.prototype, "validate");
    try {
      expect(await failure(viaRelay.negate(unchecked(broken())))).toMatchObject(refusal(BROKEN));
      expect(origin.quantizer.received).toHaveLength(0);
      // The origin's check only: the relay checked neither the argument nor what it forwarded.
      expect(validate).toHaveBeenCalledTimes(1);
      expect(originErrors).toHaveBeenCalledTimes(1);
      downstreamErrors.mockClear();

      validate.mockClear();
      origin.quantizer.result = unchecked(broken());
      expect(await failure(viaRelay.make())).toMatchObject(refusal(BROKEN));
      // The caller's check only: the relay passed the reply on, and no error came downstream.
      expect(validate).toHaveBeenCalledTimes(1);
      expect(downstreamErrors).not.toHaveBeenCalled();
    } finally {
      validate.mockRestore();
    }
  });
});
