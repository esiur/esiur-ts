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
import { TruTensor } from "../src/data/Tru.js";
import { TruIdentifier } from "../src/data/TruIdentifier.js";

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

    await probe.resetGrid(3);
    await waitFor(() => probe.grid.shape[0] === 3 && floats(probe.grid)[4] === 4);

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

    await probe.resetGrid(3);
    await waitFor(() => probe.grid.shape[0] === 3 && floats(probe.grid)[4] === 4);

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
