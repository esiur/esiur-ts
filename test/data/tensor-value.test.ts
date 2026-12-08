import { afterEach, describe, it, expect, vi } from "vitest";
import { compose, parse, parseAsync } from "../../src/data/Codec.js";
import * as DC from "../../src/data/DC.js";
import { t } from "../../src/data/descriptors.js";
import { Tensor, type TensorData } from "../../src/data/Tensor.js";
import { TruIdentifier } from "../../src/data/TruIdentifier.js";

const hex = (b: Uint8Array) => DC.toHex(b);
const bytes = (h: string) => DC.fromHex(h, null);

// "88 23", the 11-byte descriptor of Tensor<Float32>[2,3], and six elements.
const DOC_EXAMPLE =
  "8823" + "490a020200000003000000" + "0000003f0000803e0000803f" + "000000400000404000008040";

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("tensor value compose", () => {
  it("composes the document's example", () => {
    const tensor = new Tensor(t.f32, [2, 3], new Float32Array([0.5, 0.25, 1, 2, 3, 4]));
    expect(hex(compose(tensor))).toBe(DOC_EXAMPLE);
  });

  it("writes the value's own descriptor, every size fixed, then the elements only", () => {
    // Typed (0x80) with one length byte, descriptor 49 07 01 03000000, elements.
    expect(hex(compose(new Tensor(t.i16, [3], new Int16Array([1, -1, 258]))))).toBe(
      "880d" + "49070103000000" + "0100ffff0201",
    );
  });

  it("composes a rank-0 tensor as one element", () => {
    expect(hex(compose(new Tensor(t.f64, [], new Float64Array([0.5]))))).toBe(
      "880b" + "490d00" + "000000000000e03f",
    );
  });

  it("composes an empty tensor as a descriptor with no content", () => {
    expect(hex(compose(new Tensor(t.f32, [0], new Float32Array(0))))).toBe("8807" + "490a0100000000");
    expect(hex(compose(new Tensor(t.f32, [2, 0, 3], new Float32Array(0))))).toBe(
      "880f" + "490a03020000000000000003000000",
    );
  });

  it("uses big-endian length bytes, as every other TDU does", () => {
    const composed = compose(new Tensor(t.u8, [300], new Uint8Array(300)));
    // 7 descriptor bytes + 300 elements = 307 = 0x0133, in two length bytes.
    expect(hex(composed.subarray(0, 10))).toBe("900133" + "4903012c010000");
    expect(composed.length).toBe(3 + 307);
  });

  it("composes 64-bit elements from the BigInt arrays", () => {
    expect(
      hex(compose(new Tensor(t.u64, [2], new BigUint64Array([1n, 0xffffffffffffffffn])))),
    ).toBe("8817" + "490b0102000000" + "0100000000000000ffffffffffffffff");
    expect(hex(compose(new Tensor(t.i64, [1], new BigInt64Array([-2n]))))).toBe(
      "880f" + "490c0101000000" + "feffffffffffffff",
    );
  });

  it("copies the right bytes from a typed array that is a view into a larger buffer", () => {
    const backing = new Float32Array([9, 9, 0.5, 0.25, 9]);
    const tensor = new Tensor(t.f32, [2], backing.subarray(2, 4));
    expect(hex(compose(tensor))).toBe("880f" + "490a0102000000" + "0000003f0000803e");
  });

  it("tells Bool from UInt8 by the explicit element", () => {
    const data = new Uint8Array([1, 0, 1]);
    expect(hex(compose(new Tensor(t.bool, [3], data)))).toBe("880a" + "49020103000000" + "010001");
    expect(hex(compose(new Tensor(t.u8, [3], data)))).toBe("880a" + "49030103000000" + "010001");
  });

  it("writes Bool elements as 0 and 1 whatever the array holds", () => {
    expect(hex(compose(new Tensor(t.bool, [4], new Uint8Array([0, 2, 255, 1]))))).toBe(
      "880b" + "49020104000000" + "00010101",
    );
  });

  it("composes Float16 from a Uint16Array of bit patterns", () => {
    // 1.0, -2.0, +Infinity
    const tensor = new Tensor(t.f16, [3], new Uint16Array([0x3c00, 0xc000, 0x7c00]));
    expect(hex(compose(tensor))).toBe("880d" + "49180103000000" + "003c00c0007c");
  });

  it("composes a null tensor as the Null TDU", () => {
    const tensor: Tensor | null = null;
    expect(hex(compose(tensor))).toBe("00");
  });
});

describe("Tensor construction", () => {
  it("requires as many elements as the shape states", () => {
    expect(() => new Tensor(t.f32, [2, 3], new Float32Array(5))).toThrow(RangeError);
    expect(() => new Tensor(t.f32, [], new Float32Array(0))).toThrow(RangeError);
    expect(() => new Tensor(t.f32, [0], new Float32Array(1))).toThrow(RangeError);
    expect(new Tensor(t.f32, [2, 3], new Float32Array(6)).rank).toBe(2);
  });

  it("requires the typed array of the element type", () => {
    expect(() => new Tensor(t.f32, [1], new Float64Array(1))).toThrow(TypeError);
    expect(() => new Tensor(t.u8, [1], new Int8Array(1))).toThrow(TypeError);
    expect(() => new Tensor(t.i64, [1], new BigUint64Array(1))).toThrow(TypeError);
    expect(() => new Tensor(t.f16, [1], new Int16Array(1))).toThrow(TypeError);
    expect(() => new Tensor(t.f32, [1], [1] as unknown as TensorData)).toThrow(TypeError);
  });

  it("rejects an element type or a shape no descriptor can carry", () => {
    expect(() => new Tensor(t.string, [1], new Uint8Array(1))).toThrow(RangeError);
    expect(() => new Tensor(t.f32, new Array<number>(9).fill(1), new Float32Array(1))).toThrow(RangeError);
    expect(() => new Tensor(t.f32, [-1], new Float32Array(0))).toThrow(RangeError);
    expect(() => new Tensor(t.f32, [null as unknown as number], new Float32Array(0))).toThrow(RangeError);
  });

  it("exposes its descriptor with every size fixed", () => {
    const tensor = new Tensor(TruIdentifier.Int32, [2, 2], new Int32Array(4));
    expect(tensor.descriptor.toString()).toBe("Tensor<Int32>[2,2]");
    expect(tensor.descriptor.isFixed).toBe(true);
    expect(tensor.element).toBe(TruIdentifier.Int32);
    expect(tensor.elementSize).toBe(4);
  });
});

describe("tensor value parse", () => {
  it("parses the document's example", () => {
    const tensor = parse(bytes(DOC_EXAMPLE)) as Tensor;
    expect(tensor).toBeInstanceOf(Tensor);
    expect(tensor.element).toBe(TruIdentifier.Float32);
    expect(tensor.shape).toEqual([2, 3]);
    expect(tensor.data).toBeInstanceOf(Float32Array);
    expect([...(tensor.data as Float32Array)]).toEqual([0.5, 0.25, 1, 2, 3, 4]);
  });

  it("returns the typed array of each element type", async () => {
    const cases: Array<[Tensor, new (...args: never[]) => unknown]> = [
      [new Tensor(t.bool, [2], new Uint8Array([1, 0])), Uint8Array],
      [new Tensor(t.u8, [2], new Uint8Array([1, 255])), Uint8Array],
      [new Tensor(t.i8, [2], new Int8Array([1, -128])), Int8Array],
      [new Tensor(t.u16, [2], new Uint16Array([1, 65535])), Uint16Array],
      [new Tensor(t.i16, [2], new Int16Array([1, -32768])), Int16Array],
      [new Tensor(t.u32, [2], new Uint32Array([1, 4294967295])), Uint32Array],
      [new Tensor(t.i32, [2], new Int32Array([1, -2147483648])), Int32Array],
      [new Tensor(t.f32, [2], new Float32Array([1.5, -0.25])), Float32Array],
      [new Tensor(t.u64, [2], new BigUint64Array([1n, 2n ** 64n - 1n])), BigUint64Array],
      [new Tensor(t.i64, [2], new BigInt64Array([1n, -(2n ** 63n)])), BigInt64Array],
      [new Tensor(t.f64, [2], new Float64Array([1.5, Math.PI])), Float64Array],
    ];
    for (const [tensor, type] of cases) {
      const composed = compose(tensor);
      for (const parsed of [parse(composed), (await parseAsync(composed, 0, null, undefined, null)).value]) {
        const decoded = parsed as Tensor;
        expect(decoded).toBeInstanceOf(Tensor);
        expect(decoded.element).toBe(tensor.element);
        expect(decoded.shape).toEqual(tensor.shape);
        expect(decoded.data).toBeInstanceOf(type);
        expect(decoded.data).toEqual(tensor.data);
      }
    }
  });

  it("parses rank 0 and empty tensors", () => {
    const scalar = parse(bytes("880b" + "490d00" + "000000000000e03f")) as Tensor;
    expect(scalar.shape).toEqual([]);
    expect([...(scalar.data as Float64Array)]).toEqual([0.5]);

    const empty = parse(bytes("880f" + "490a03020000000000000003000000")) as Tensor;
    expect(empty.shape).toEqual([2, 0, 3]);
    expect(empty.data.length).toBe(0);
    expect(empty.data).toBeInstanceOf(Float32Array);
  });

  it("reads any nonzero Bool byte as true", () => {
    const tensor = parse(bytes("880b" + "49020104000000" + "0002ff01")) as Tensor;
    expect(tensor.element).toBe(TruIdentifier.Bool);
    expect([...(tensor.data as Uint8Array)]).toEqual([0, 1, 1, 1]);
  });

  it("keeps IEEE-754 bit patterns: NaN payloads, signed infinities, -0 and subnormals", () => {
    const f32 = "45 23 c1 7f  00 00 80 7f  00 00 80 ff  00 00 00 80  01 00 00 00".replace(/ /g, "");
    const tensor = parse(bytes("881b" + "490a0105000000" + f32)) as Tensor;
    const data = tensor.data as Float32Array;
    expect(Number.isNaN(data[0])).toBe(true);
    expect(data[1]).toBe(Infinity);
    expect(data[2]).toBe(-Infinity);
    expect(Object.is(data[3], -0)).toBe(true);
    expect(data[4]).toBeGreaterThan(0);
    expect(hex(tensor.toBytes())).toBe(f32);
    expect(hex(compose(tensor))).toBe("881b" + "490a0105000000" + f32);

    const f64 = "4523010000 00f87f".replace(/ /g, "") + "000000000000f0ff" + "0100000000000000";
    const doubles = parse(bytes("881f" + "490d0103000000" + f64)) as Tensor;
    expect(hex(compose(doubles))).toBe("881f" + "490d0103000000" + f64);
  });

  it("copies the elements into a fresh, aligned buffer", () => {
    // One byte in front, so the elements start at an odd offset in the packet.
    const packet = bytes("00" + DOC_EXAMPLE);
    const tensor = parse(packet, 1) as Tensor;
    const data = tensor.data as Float32Array;
    expect(data.byteOffset).toBe(0);
    expect(data.buffer.byteLength).toBe(24);
    expect(data.buffer).not.toBe(packet.buffer);

    packet.fill(0xff);
    expect([...data]).toEqual([0.5, 0.25, 1, 2, 3, 4]);
  });

  it("reports the bytes it consumed", async () => {
    const packet = bytes(DOC_EXAMPLE + "0902");
    const parsed = await parseAsync(packet, 0, null, undefined, null);
    expect(parsed.length).toBe(37);
    expect((parsed.value as Tensor).shape).toEqual([2, 3]);
  });

  it("rejects content that is shorter or longer than the shape requires", () => {
    const descriptor = "490a020200000003000000";
    const data = "0000003f0000803e0000803f000000400000404000008040";
    expect(() => parse(bytes("8822" + descriptor + data.slice(0, 46)))).toThrow(/requires exactly 24/);
    expect(() => parse(bytes("8824" + descriptor + data + "00"))).toThrow(/requires exactly 24/);
    // No content at all is a head where a value is expected (docs/tensor-arguments.md).
    expect(() => parse(bytes("880b" + descriptor))).toThrow(/requires 24 content bytes; none follow the descriptor/);
    // An empty tensor has no content at all.
    expect(() => parse(bytes("880b" + "490a0100000000" + "0000803f"))).toThrow(/requires exactly 0/);
  });

  it("rejects a free size or any rank in the descriptor of a value", () => {
    expect(() => parse(bytes("880b" + "490a01ffffffff" + "0000803f"))).toThrow(/fixed/);
    expect(() => parse(bytes("8807" + "490aff" + "0000803f"))).toThrow(/fixed/);
  });

  it("rejects a shape whose byte size overflows, without wrapping", () => {
    // (2^31-1)^8 * 8 bytes, no content.
    expect(() => parse(bytes("8823" + "490d08" + "ffffff7f".repeat(8)))).toThrow();
    // 65536^4 = 2^64 bytes: zero if the product wrapped, which the empty content would match.
    expect(() => parse(bytes("8813" + "490304" + "00000100".repeat(4)))).toThrow();
  });
});

describe("Float16 tensors", () => {
  const VALUE = "880d" + "49180103000000" + "003c00c0007c";

  it("parses to a Uint16Array of bit patterns when the host has no Float16Array", () => {
    vi.stubGlobal("Float16Array", undefined);
    const tensor = parse(bytes(VALUE)) as Tensor;
    expect(tensor.element).toBe(TruIdentifier.Float16);
    expect(tensor.data).toBeInstanceOf(Uint16Array);
    expect([...(tensor.data as Uint16Array)]).toEqual([0x3c00, 0xc000, 0x7c00]);
    expect(hex(compose(tensor))).toBe(VALUE);
  });

  it("parses to a Float16Array when the host has one, and composes from it", () => {
    // Stand-in with the layout of the real thing: two bytes per element over a buffer.
    class FakeFloat16Array extends Uint16Array {}
    vi.stubGlobal("Float16Array", FakeFloat16Array);

    const tensor = parse(bytes(VALUE)) as Tensor;
    expect(tensor.data).toBeInstanceOf(FakeFloat16Array);
    expect(hex(compose(tensor))).toBe(VALUE);

    // Bit patterns in a Uint16Array stay accepted on such a host.
    const patterns = new Tensor(t.f16, [3], new Uint16Array([0x3c00, 0xc000, 0x7c00]));
    expect(hex(compose(patterns))).toBe(VALUE);
  });

  it("uses the native Float16Array where there is one", () => {
    const native = (globalThis as { Float16Array?: new (values: number[]) => TensorData }).Float16Array;
    if (!native) return; // Node 22 has none; covered by the stand-in above
    const tensor = new Tensor(t.f16, [3], new native([1, -2, Infinity]));
    expect(hex(compose(tensor))).toBe(VALUE);
    expect((parse(bytes(VALUE)) as Tensor).data).toBeInstanceOf(native);
  });
});

describe("tensors in self-describing lists and maps", () => {
  const a = new Tensor(t.f32, [2], new Float32Array([0.5, 0.25]));
  const b = new Tensor(t.f32, [2], new Float32Array([1, 2]));
  const c = new Tensor(t.f32, [1, 2], new Float32Array([3, 4]));

  it("continues the previous element only when the descriptor is equal, shape included", () => {
    // List (0x42): a complete, b as TypeContinuation (c8 08), c complete again.
    expect(hex(compose([a, b, c]))).toBe(
      "4a30" +
        "880f490a01020000000000003f0000803e" +
        "c8080000803f00000040" +
        "8813490a0201000000020000000000404000008040",
    );
    const decoded = parse(compose([a, b, c])) as Tensor[];
    expect(decoded.map((tensor) => tensor.shape)).toEqual([[2], [2], [1, 2]]);
    expect([...(decoded[1].data as Float32Array)]).toEqual([1, 2]);
    expect([...(decoded[2].data as Float32Array)]).toEqual([3, 4]);
  });

  it("round-trips as a value of a dynamic map", async () => {
    const map = new Map<unknown, unknown>([
      ["x", a],
      ["y", c],
    ]);
    const composed = compose(map);
    for (const parsed of [parse(composed), (await parseAsync(composed, 0, null, undefined, null)).value]) {
      const decoded = parsed as Map<string, Tensor>;
      expect(decoded.get("x")?.shape).toEqual([2]);
      expect(decoded.get("y")?.shape).toEqual([1, 2]);
    }
  });
});
