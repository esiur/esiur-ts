import { describe, it, expect } from "vitest";
import { EpConnection } from "../src/protocol/EpConnection.js";
import { SharedPropertyPacket } from "../src/protocol/SharedPropertyPacket.js";
import { compose, parse } from "../src/data/Codec.js";
import type { PlainTdu } from "../src/data/PlainTdu.js";
import { Uuid } from "../src/data/Uuid.js";
import { u32, u64 } from "../src/data/widths.js";
import { EpPacketNotification } from "../src/net/packets/EpPacketNotification.js";
import { ResourceCursor } from "../src/resource/ResourceCursor.js";
import type { EpResource } from "../src/protocol/EpResource.js";
import { ResourceId } from "../src/data/ResourceId.js";
import { Resource } from "../src/resource/Resource.js";
import { Export, getTemplate } from "../src/resource/decorators.js";
import { t, typedList } from "../src/data/descriptors.js";
import { Tensor } from "../src/data/Tensor.js";
import { TensorDeclarationError } from "../src/data/TensorCast.js";
import { TruTensor, TruTypeDef } from "../src/data/Tru.js";
import { TruIdentifier } from "../src/data/TruIdentifier.js";
import type { AsyncException } from "../src/core/AsyncException.js";
import { ErrorType } from "../src/core/ErrorType.js";
import { ExceptionCode } from "../src/core/ExceptionCode.js";
import { EpPacketRequest } from "../src/net/packets/EpPacketRequest.js";
import type { EpConnectionOptions } from "../src/protocol/EpConnection.js";
import type { LeaseHost } from "../src/protocol/EpConnectionLeases.js";
import { TensorLease } from "../src/protocol/index.js";
import { QuantizedTensor } from "../src/resource/QuantizedTensor.js";
import { Warehouse } from "../src/resource/Warehouse.js";

// Client-side stub of the C# `TensorProbe` resource (interop/TensorProbe.cs).
class TensorProbeStub extends Resource {
  @Export(t.tensor(t.f32, [null, 4])) accessor embeddings: Tensor | null = null;
  @Export(t.list(t.f32)) accessor weights: number[] = [];
  @Export(t.tensor(t.f32, [null, 4])) accessor grid: Tensor | null = null;
  @Export(t.list(t.i64), [t.tensor(t.i64)]) describe(_input: Tensor): unknown {
    return undefined;
  }
  @Export(t.void, [t.i32, t.f32]) growSilently(_rows: number, _value: number): void {}
  @Export(t.void, [t.i32]) resetGrid(_rows: number): void {}
  @Export(t.void, [t.i32, t.f32]) setRow(_row: number, _value: number): void {}
  @Export(t.tensor(t.f16), [t.tensor(t.f64)]) halve(_input: Tensor): unknown {
    return undefined;
  }
  @Export(t.tensor(t.bf16), [t.tensor(t.bf16)]) twice(_input: Tensor): unknown {
    return undefined;
  }
  @Export(t.void, [t.i32]) publish(_rows: number): void {}
  @Export(t.tensor(t.f32), [t.tensor(t.f32, [null, 4]), t.f32]) scale(
    _input: Tensor,
    _factor: number,
  ): unknown {
    return undefined;
  }
  @Export(t.f64, [t.list(t.f32)]) sum(_values: unknown): number {
    return 0;
  }
}

type Probe = {
  embeddings: Tensor;
  weights: number[];
  grid: Tensor;
  growSilently: (rows: number, value: number) => PromiseLike<void>;
  resetGrid: (rows: number) => PromiseLike<void>;
  setRow: (row: number, value: number) => PromiseLike<void>;
  describe: (input: Tensor) => PromiseLike<unknown[]>;
  halve: (input: Tensor) => PromiseLike<Tensor>;
  twice: (input: Tensor) => PromiseLike<Tensor>;
  publish: (rows: number) => PromiseLike<void>;
  scale: (input: Tensor, factor: number) => PromiseLike<Tensor>;
  sum: (values: unknown) => PromiseLike<number>;
};

/**
 * Tensors and packed float lists between the TypeScript client and the real C#
 * node (docs/tensor-type.md). The shared vectors pin the bytes; this pins that
 * the two runtimes exchange them over a connection, in both directions.
 */
describe("cross-language tensors: TS client ↔ C# Esiur server", () => {
  const configuredPort = process.env.ESIUR_INTEROP_PORT;
  const endpoint = configuredPort == null ? "ws://127.0.0.1" : `ws://127.0.0.1:${configuredPort}`;

  async function attach(): Promise<{ client: EpConnection; probe: Probe }> {
    const client = await EpConnection.connect(endpoint);
    const rid = (await client.getResourceIdByLink("sys/tensor")) as ResourceId;
    const probe = (await client.attach(rid.id, getTemplate(TensorProbeStub))) as unknown as Probe;
    return { client, probe };
  }

  it("reads a tensor property and a packed float list from the C# node", async () => {
    const { client, probe } = await attach();

    expect(probe.embeddings).toBeInstanceOf(Tensor);
    expect(probe.embeddings.element).toBe(TruIdentifier.Float32);
    // The shape is [2,4] until `publish` replaces the property (another test may have run it).
    expect(probe.embeddings.shape[1]).toBe(4);
    expect(probe.embeddings.data).toBeInstanceOf(Float32Array);

    expect(probe.weights).toHaveLength(5);
    expect(probe.weights.slice(0, 3)).toEqual([1, 2, 0.5]);
    expect(Object.is(probe.weights[3], -0)).toBe(true);
    expect(probe.weights[4]).toBe(Infinity);

    client.close();
  });

  it("sends a tensor to a C# function and gets one back", async () => {
    const { client, probe } = await attach();

    const input = new Tensor(t.f32, [2, 4], new Float32Array([1, 2, 3, 4, 5, 6, 7, 8]));
    const scaled = await probe.scale(input, 1.5);

    expect(scaled).toBeInstanceOf(Tensor);
    expect(scaled.shape).toEqual([2, 4]);
    expect(Array.from(scaled.data as Float32Array)).toEqual([1.5, 3, 4.5, 6, 7.5, 9, 10.5, 12]);

    client.close();
  });

  it("carries 64-bit and half-precision elements", async () => {
    const { client, probe } = await attach();

    const described = await probe.describe(
      new Tensor(t.i64, [2, 1, 3], new BigInt64Array([1n, 2n, 3n, 4n, 5n, -9007199254740993n])),
    );
    expect(described.map((x) => BigInt(x as number | bigint))).toEqual([
      3n,
      6n,
      -9007199254740993n,
    ]);

    const halved = await probe.halve(new Tensor(t.f64, [3], new Float64Array([2, -1, 65504 * 2])));
    expect(halved.element).toBe(TruIdentifier.Float16);
    expect(halved.shape).toEqual([3]);
    // Read as bit patterns, so the check does not depend on the host having Float16Array.
    const bits = new Uint16Array(halved.data.buffer, halved.data.byteOffset, 3);
    expect(Array.from(bits)).toEqual([0x3c00, 0xb800, 0x7bff]); // 1, -0.5, 65504

    client.close();
  });

  it("carries bfloat16 elements both ways, bit patterns intact", async () => {
    const { client, probe } = await attach();

    // 1, -2, a NaN with payload, the smallest subnormal, -0 and the largest finite value.
    const input = new Tensor(t.bf16, [2, 3], new Uint16Array([0x3f80, 0xc000, 0x7fc5, 0x0001, 0x8000, 0x7f7f]));
    const doubled = await probe.twice(input);

    expect(doubled.element).toBe(TruIdentifier.BFloat16);
    expect(doubled.shape).toEqual([2, 3]);
    expect(doubled.data).toBeInstanceOf(Uint16Array);
    // 2, -4, the same NaN, twice the subnormal, -0, and an overflow to infinity.
    expect(Array.from(doubled.data as Uint16Array)).toEqual([0x4000, 0xc080, 0x7fc5, 0x0002, 0x8000, 0x7f80]);

    client.close();
  });

  it("sends a packed float list to a C# function", async () => {
    const { client, probe } = await attach();

    expect(await probe.sum(typedList(t.f32, new Float32Array([1, 2, 0.5, 4])))).toBe(7.5);
    expect(await probe.sum(typedList(t.f32, [1, 2, 3]))).toBe(6);

    client.close();
  });

  it("receives a replaced tensor as a property notification", async () => {
    const { client, probe } = await attach();

    await probe.publish(3);
    await waitFor(() => probe.embeddings.shape[0] === 3);

    expect(probe.embeddings.shape).toEqual([3, 4]);
    expect((probe.embeddings.data as Float32Array)[11]).toBe(11.25);

    client.close();
  });

  it("is refused when the shape breaks the declaration, by the client and by the C# node", async () => {
    const { client, probe } = await attach();
    const refusal =
      "Argument `input` of `Scale` is declared Tensor<Float32>[*,4] and cannot hold Tensor<Float32>[2,3].";

    // The C# node declares Tensor<Float32>[*,4] for the argument.
    const wrong = new Tensor(t.f32, [2, 3], new Float32Array(6));

    // The client refuses it before anything is sent, under the declaration it received from the
    // node and with the names the node gives its members.
    let thrown: unknown;
    try {
      void probe.scale(wrong, 2);
    } catch (e) {
      thrown = e;
    }
    expect(thrown).toBeInstanceOf(TensorDeclarationError);
    expect((thrown as Error).message).toBe(refusal);
    expect(new TruTensor(TruIdentifier.Float32, false, [null, 4]).accepts(wrong.descriptor)).toBe(
      false,
    );

    // A call made on the connection itself is not checked by the client. The node answers it
    // with an execution error that says the same sentence.
    const resource = probe as unknown as EpResource;
    const scale = resource.typeDef.getFunctionByName("scale")!.index;
    await expect(
      client.invoke(resource.instanceId, scale, wrong, 2) as PromiseLike<unknown>,
    ).rejects.toMatchObject({ message: expect.stringContaining(refusal) as unknown });

    // The connection survives both refusals.
    const right = new Tensor(t.f32, [1, 4], new Float32Array([1, 2, 3, 4]));
    expect(Array.from((await probe.scale(right, 2)).data as Float32Array)).toEqual([2, 4, 6, 8]);

    client.close();
  });

  it("casts between lists and rank-1 tensors where the C# node declares the other", async () => {
    const { client, probe } = await attach();

    // A rank-1 tensor where the node declares a list of the same element type.
    expect(await probe.sum(new Tensor(t.f32, [3], new Float32Array([1, 2, 0.5])))).toBe(3.5);

    // A list of numbers where the node declares a tensor: rank 1, of the declared element type.
    const described = await probe.describe([1, 2, 7] as unknown as Tensor);
    expect(described.map((x) => BigInt(x as number | bigint))).toEqual([1n, 3n, 7n]);

    // No change of rank: a list is never the Tensor<Float32>[*,4] that `Scale` declares.
    expect(() => probe.scale([1, 2, 3, 4] as unknown as Tensor, 2)).toThrow(
      "Argument `input` of `Scale` is declared Tensor<Float32>[*,4] and cannot hold Tensor<Float32>[4].",
    );

    client.close();
  });

  // ---- region updates (docs/tensor-type.md, "Region updates") ----------------------------

  /** Every notification the C# node sends on a connection, as the bytes it sent. */
  function captureNotifications(client: EpConnection): Array<{ action: number; packet: Uint8Array }> {
    const captured: Array<{ action: number; packet: Uint8Array }> = [];
    const internals = client as unknown as {
      enqueueNotification(action: number, tdu: PlainTdu | null): void;
    };
    const enqueue = internals.enqueueNotification.bind(client);
    internals.enqueueNotification = (action, tdu) => {
      if (tdu) {
        const packet = new Uint8Array(1 + tdu.totalLength);
        packet[0] = 0x20 | action;
        packet.set(tdu.data.subarray(tdu.tduOffset, tdu.tduOffset + tdu.totalLength), 1);
        captured.push({ action, packet });
      }
      enqueue(action, tdu);
    };
    return captured;
  }

  const floats = (tensor: Tensor): number[] => Array.from(tensor.data as Float32Array);
  const counting = (count: number): number[] => Array.from({ length: count }, (_, index) => index);

  it("applies a region the C# node publishes, and composes the same bytes for it", async () => {
    const { client, probe } = await attach();
    const resource = probe as unknown as EpResource;
    const index = resource.typeDef.getPropertyByName("grid")!.index;

    // The grid may look the same before the reset, so only its age tells that it has arrived.
    const ageBefore = resource.getAge("grid");
    await probe.resetGrid(3);
    await waitFor(() => resource.getAge("grid") > ageBefore);

    const captured = captureNotifications(client);
    const before = probe.grid;
    // The age the grid has here and on the node: the revision the region builds on.
    const base = resource.getAge(index);
    expect(base).toBeGreaterThan(0);
    const seen: Tensor[] = [];
    resource.on(":grid", (value) => seen.push(value as Tensor));

    await probe.setRow(1, -1.5);
    await waitFor(() => seen.length === 1);

    // A new tensor object over the buffer the proxy held, and only the row changed.
    expect(probe.grid).not.toBe(before);
    expect(probe.grid.data).toBe(before.data);
    expect(probe.grid.shape).toEqual([3, 4]);
    expect(floats(probe.grid)).toEqual([0, 1, 2, 3, -1.5, -1.5, -1.5, -1.5, 8, 9, 10, 11]);
    expect(resource.getAge(index)).toBe(resource.age);

    // The node sent one PropertyRegionModified.
    const regions = captured.filter((entry) => entry.action === EpPacketNotification.PropertyRegionModified);
    expect(regions).toHaveLength(1);
    expect(captured.filter((entry) => entry.action === EpPacketNotification.PropertyModified)).toHaveLength(0);
    const sent = regions[0].packet;
    expect(sent[0]).toBe(0x22);

    // resourceId, generation, revision, recordedAt, index, base, offset, value
    const args = parse(sent, 1) as unknown[];
    expect(args).toHaveLength(8);
    expect(Number(args[0])).toBe(resource.instanceId);
    expect(Number(args[4])).toBe(index);
    expect(Number(args[5])).toBe(base);
    expect(args[6]).toEqual([1, 0]);
    expect((args[7] as Tensor).shape).toEqual([1, 4]);

    // The offset is a typed list of UInt32 in the group-varint form, where a value under 128 is one byte.
    expect(Array.from(compose(typedList(t.u32, [1, 0])))).toEqual([0x88, 0x04, 0x48, 0x08, 0x01, 0x00]);

    // Composed here from the same arguments, the packet is the node's, byte for byte. The node's
    // clock has 100 ns ticks and a JavaScript date has milliseconds, so the eight bytes of the
    // time are taken from the node's packet.
    const revision = BigInt(args[2] as number | bigint);
    const cursor = new ResourceCursor(new Uuid(args[1] as Uint8Array), revision);
    const recordedAt = args[3] as Date;
    const composed = SharedPropertyPacket.compose(
      EpPacketNotification.PropertyRegionModified,
      SharedPropertyPacket.head(resource.instanceId, cursor, recordedAt, index, [1, 0], base),
      args[7] as Tensor,
    ).packet;
    const timeAt =
      1 + // the packet's first byte
      2 + // the list: identifier and one length byte
      compose(u32(resource.instanceId)).length +
      compose(args[1]).length +
      compose(u64(revision)).length +
      1; // the identifier of the DateTime
    expect(sent.length).toBeLessThan(258);
    expect(composed.length).toBe(sent.length);
    expect(Math.abs(recordedAt.getTime() - Date.now())).toBeLessThan(60_000);
    composed.set(sent.subarray(timeAt, timeAt + 8), timeAt);
    expect(Array.from(composed)).toEqual(Array.from(sent));

    client.close();
  });

  it("discards a region that does not fit its copy and asks the C# node for the whole state", async () => {
    const { client, probe } = await attach();
    const resource = probe as unknown as EpResource;

    // The grid may look the same before the reset, so only its age tells that it has arrived.
    const ageBefore = resource.getAge("grid");
    await probe.resetGrid(3);
    await waitFor(() => resource.getAge("grid") > ageBefore);

    const captured = captureNotifications(client);
    const held = probe.grid;
    const seen: Tensor[] = [];
    resource.on(":grid", (value) => seen.push(value as Tensor));

    // The node now holds five rows and publishes the fifth; this proxy holds three.
    await probe.growSilently(5, 7.25);
    await waitFor(() => seen.length === 1);

    expect(captured.map((entry) => entry.action)).toEqual([EpPacketNotification.PropertyRegionModified]);
    // Nothing was applied to the tensor that was held.
    expect(floats(held)).toEqual(counting(12));
    expect(probe.grid).not.toBe(held);
    expect(probe.grid.shape).toEqual([5, 4]);
    expect(floats(probe.grid)).toEqual([...counting(16), 7.25, 7.25, 7.25, 7.25]);

    // The node accepted the reattach of a resource that was attached, and keeps delivering.
    const whole = probe.grid;
    await probe.setRow(0, 2.5);
    await waitFor(() => seen.length === 2);
    expect(probe.grid.data).toBe(whole.data);
    expect(floats(probe.grid).slice(0, 5)).toEqual([2.5, 2.5, 2.5, 2.5, 4]);
    expect(captured.map((entry) => entry.action)).toEqual([
      EpPacketNotification.PropertyRegionModified,
      EpPacketNotification.PropertyRegionModified,
    ]);

    client.close();
  });
});

async function waitFor(predicate: () => boolean, timeoutMs = 2_000): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (predicate()) return;
    await new Promise((resolve) => setTimeout(resolve, 10));
  }
  expect(predicate()).toBe(true);
}

/** The bit patterns of a tensor of FP8 elements. */
function bitsOf(tensor: unknown): number[] {
  expect(tensor).toBeInstanceOf(Tensor);
  return Array.from((tensor as Tensor).data as Uint8Array);
}

async function failureOf(reply: PromiseLike<unknown>): Promise<AsyncException> {
  try {
    await reply;
  } catch (error) {
    return error as AsyncException;
  }
  throw new Error("The request did not fail.");
}

/**
 * FP8 tensors and the well-known `QuantizedTensor` record between the TypeScript client and the
 * real C# node (docs/tensor-quantized.md, "Conformance", "Live exchange"). The node's
 * `QuantizedProbe` (interop/QuantizedProbe.cs) keeps the default limits; the client lowers its
 * inline limit to lease what it sends, and its allocation limit to have the node lease what it
 * returns.
 */
describe("cross-language quantized tensors: TS client ↔ C# Esiur server", () => {
  const configuredPort = process.env.ESIUR_INTEROP_PORT;
  const endpoint = configuredPort == null ? "ws://127.0.0.1" : `ws://127.0.0.1:${configuredPort}`;

  async function attach(settings: { allocation?: number; options?: EpConnectionOptions } = {}) {
    const warehouse = new Warehouse();
    if (settings.allocation) warehouse.configuration.parser.maximumAllocationSize = settings.allocation;
    const client = await EpConnection.connect(endpoint, warehouse, settings.options);
    const probe = await client.get("sys/quantized");
    const index = (name: string): number => {
      const fn = probe.typeDef.getFunctionByName(name);
      if (!fn) throw new Error(`The C# node has no function ${name}.`);
      return fn.index;
    };
    const property = (name: string): unknown =>
      probe.getResourceProperty(probe.typeDef.getPropertyByName(name)!.index);
    return { client, probe, index, property };
  }

  /** A record of FP8 values: 1, NaN, -0, the largest finite value, the smallest subnormal. */
  const e4m3 = (): QuantizedTensor =>
    new QuantizedTensor({
      Scale: new Tensor(t.f32, [], new Float32Array([0.25])),
      Values: new Tensor(t.f8e4m3, [5], new Uint8Array([0x38, 0x7f, 0x80, 0x7e, 0x01])),
    });

  /** Per-channel Int8 values of 4096 bytes, above an inline limit of 1024. */
  const perChannel = (): QuantizedTensor =>
    new QuantizedTensor({
      Blocks: [1, 0],
      Scale: new Tensor(t.f32, [64], Float32Array.from({ length: 64 }, (_, i) => 1 / (i + 1))),
      Values: new Tensor(t.i8, [64, 64], Int8Array.from({ length: 64 * 64 }, (_, i) => (i % 255) - 127)),
    });

  it("reads FP8 tensor properties and a QuantizedTensor property from the C# node", async () => {
    const { client, probe, property } = await attach();
    try {
      // The built-in definition, never fetched from the node.
      const declared = probe.typeDef.getPropertyByName("Weights")!.valueType as TruTypeDef;
      expect(declared).toBeInstanceOf(TruTypeDef);
      expect(declared.typeDef).toBe(t.quantizedTensor.typeDef);
      expect(bitsOf(property("Small"))).toEqual([0x38, 0xc0, 0x7e, 0x7f, 0x01, 0x80]);
      expect((property("Small") as Tensor).element).toBe(TruIdentifier.Float8E4M3);
      expect(bitsOf(property("Wide"))).toEqual([0x3c, 0xc0, 0x7b, 0x7c, 0x7e, 0x01]);
      expect((property("Wide") as Tensor).element).toBe(TruIdentifier.Float8E5M2);

      const weights = property("Weights") as QuantizedTensor;
      expect(weights).toBeInstanceOf(QuantizedTensor);
      expect(weights.Blocks).toEqual([1, 0]);
      expect(Array.from(weights.dequantize().data as Float32Array)).toEqual([0.5, -1, 1.5, -1, 1.25, -1.5]);
    } finally {
      client.close();
    }
  });

  it("has the C# node negate and double E4M3 and E5M2 records, every bit kept", async () => {
    const { client, probe, index } = await attach();
    try {
      const first = (await probe.invoke(index("NegateAndDouble"), [e4m3()])) as QuantizedTensor;
      expect(first).toBeInstanceOf(QuantizedTensor);
      expect(bitsOf(first.Values)).toEqual([0xb8, 0xff, 0x00, 0xfe, 0x81]);
      expect((first.Values as Tensor).element).toBe(TruIdentifier.Float8E4M3);
      expect(Array.from((first.Scale as Tensor).data as Float32Array)).toEqual([0.5]);
      expect(first.Blocks).toBeNull();

      const e5m2 = new QuantizedTensor({
        Blocks: [0, 1],
        Scale: new Tensor(t.f32, [5], new Float32Array([0.5, 3, 0.125, 7, 1.5])),
        Values: new Tensor(t.f8e5m2, [1, 5], new Uint8Array([0x3c, 0x7e, 0x80, 0x7b, 0x01])),
      });
      const second = (await probe.invoke(index("NegateAndDouble"), [e5m2])) as QuantizedTensor;
      expect(bitsOf(second.Values)).toEqual([0xbc, 0xfe, 0x00, 0xfb, 0x81]);
      expect((second.Values as Tensor).element).toBe(TruIdentifier.Float8E5M2);
      expect(Array.from((second.Scale as Tensor).data as Float32Array)).toEqual([1, 6, 0.25, 14, 3]);
      expect(second.Blocks).toEqual([0, 1]);
    } finally {
      client.close();
    }
  });

  it("leases per-channel Int8 values to the C# node and back, in both positions", async () => {
    const { client, probe, index } = await attach({ allocation: 2048, options: { inlineTensorLimit: 1024 } });
    try {
      const reads = countLeaseReads(client);
      const served = countServedReads(client);
      const sent = perChannel();
      const result = (await probe.invoke(index("NegateAndDouble"), [sent])) as QuantizedTensor;

      expect(result).toBeInstanceOf(QuantizedTensor);
      expect((result.Values as Tensor).shape).toEqual([64, 64]);
      expect(Array.from((result.Values as Tensor).data as Int8Array)).toEqual(
        Array.from((sent.Values as Tensor).data as Int8Array),
      );
      expect(Array.from((result.Scale as Tensor).data as Float32Array)).toEqual(
        Array.from((sent.Scale as Tensor).data as Float32Array, (x) => Math.fround(x * 2)),
      );
      // The argument's Values went as a head, which the C# node read from here (position 6); the
      // result's Values was a head, read here (position 8); the argument's lease ended with the call.
      expect(served.reads).toBeGreaterThanOrEqual(1);
      expect(reads.reads).toBeGreaterThanOrEqual(1);
      expect(client.leases.heldCount).toBe(0);
      await waitFor(() => client.leases.ownedCount === 0, 5_000);
    } finally {
      client.close();
    }
  });

  it("takes the leased record under the handle API and makes it whole with fromLeased", async () => {
    const { client, probe, index } = await attach({ allocation: 2048 });
    try {
      const sent = perChannel();
      const record = (await probe.invokeLeased(index("NegateAndDouble"), [sent])) as QuantizedTensor;
      expect(record).toBeInstanceOf(QuantizedTensor);
      const handle = record.Values as TensorLease;
      expect(handle).toBeInstanceOf(TensorLease);

      const whole = await QuantizedTensor.fromLeased(record);
      expect(Array.from((whole.Values as Tensor).data as Int8Array)).toEqual(
        Array.from((sent.Values as Tensor).data as Int8Array),
      );
      handle.release();
    } finally {
      client.close();
    }
  });

  it("is refused a record that breaks a rule, by the client and by the C# node", async () => {
    const { client, probe, index } = await attach({ options: { inlineTensorLimit: 1024 } });
    try {
      const broken = new QuantizedTensor({ Values: new Tensor(t.f32, [32, 32], new Float32Array(32 * 32)) });
      const message = "QuantizedTensor `Values` must be a tensor of a quantized element type, not Float32.";

      // The client refuses before anything is sent.
      expect(() => probe.invoke(index("NegateAndDouble"), [broken])).toThrow(message);

      // A relay's forward skips that check: the C# node refuses it from the head of the leased
      // Values, before reading it.
      const refused = await failureOf(
        client.invokeWith(probe.instanceId, index("NegateAndDouble"), [broken], { forward: true }),
      );
      expect(refused).toMatchObject({ type: ErrorType.Exception, code: ExceptionCode.RuntimeException, message });
      await waitFor(() => client.leases.ownedCount === 0, 5_000);

      // A result that breaks rule 3 is answered as an execution error by the C# node.
      const result = await failureOf(probe.invoke(index("Broken"), []));
      expect(result).toMatchObject({
        type: ErrorType.Exception,
        code: ExceptionCode.RuntimeException,
        message: "QuantizedTensor `Scale` must not be null.",
      });
    } finally {
      client.close();
    }
  });
});

/** Counts the lease reads a connection sends. */
/** Counts the reads the peer makes of this connection's own leases (GetLeaseRegion it serves). */
function countServedReads(connection: EpConnection): { reads: number } {
  const leases = connection.leases as unknown as {
    serveRead: (callbackId: number, tdu: PlainTdu | null) => Promise<void>;
  };
  const serveRead = leases.serveRead.bind(leases);
  const counter = { reads: 0 };
  leases.serveRead = (callbackId, tdu) => {
    counter.reads++;
    return serveRead(callbackId, tdu);
  };
  return counter;
}

function countLeaseReads(connection: EpConnection): { reads: number } {
  const host = (connection.leases as unknown as { host: LeaseHost }).host;
  const sendRequest = host.sendRequest.bind(host);
  const counter = { reads: 0 };
  (host as { sendRequest: LeaseHost["sendRequest"] }).sendRequest = (action, value) => {
    if (action === EpPacketRequest.GetLeaseRegion) counter.reads++;
    return sendRequest(action, value);
  };
  return counter;
}
