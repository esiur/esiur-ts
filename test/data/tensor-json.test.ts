import { afterEach, describe, expect, it, vi } from "vitest";
import { fromBase64, toBase64 } from "../../src/data/base64.js";
import * as DC from "../../src/data/DC.js";
import { t } from "../../src/data/descriptors.js";
import {
  Tensor,
  tensorDtypeName,
  tensorElementOfDtype,
  toFloat16Bits,
  toBFloat16Bits,
  fromBFloat16Bits,
  bfloat16FromFloat32,
  bfloat16ToFloat32,
  float8E4M3FromNumber,
  float8E4M3ToNumber,
  float8E5M2FromNumber,
  float8E5M2ToNumber,
} from "../../src/data/Tensor.js";
import { TruIdentifier } from "../../src/data/TruIdentifier.js";

const hex = (data: Uint8Array): string => DC.toHex(data);
const bytesOf = (text: string): Uint8Array => DC.fromHex(text, null);

/** The value of a binary16 bit pattern, exactly. */
function float16Value(bits: number): number {
  const sign = bits & 0x8000 ? -1 : 1;
  const exponent = (bits >> 10) & 0x1f;
  const fraction = bits & 0x3ff;
  if (exponent === 0x1f) return fraction ? NaN : sign * Infinity;
  if (exponent === 0) return sign * fraction * 2 ** -24;
  return sign * (1024 + fraction) * 2 ** (exponent - 25);
}

const DOC_JSON = '{"dtype":"float32","shape":[2,3],"data":"AAAAPwAAgD4AAIA/AAAAQAAAQEAAAIBA"}';

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("base64", () => {
  it("writes the standard alphabet with padding", () => {
    expect(toBase64(new Uint8Array(0))).toBe("");
    expect(toBase64(Uint8Array.of(0x66))).toBe("Zg==");
    expect(toBase64(Uint8Array.of(0x66, 0x6f))).toBe("Zm8=");
    expect(toBase64(Uint8Array.of(0x66, 0x6f, 0x6f))).toBe("Zm9v");
    expect(toBase64(Uint8Array.of(0x66, 0x6f, 0x6f, 0x62))).toBe("Zm9vYg==");
    // 62 and 63 are "+" and "/", not the URL-safe "-" and "_".
    expect(toBase64(Uint8Array.of(0xfb, 0xff, 0xbf))).toBe("+/+/");
  });

  it("agrees with Node's Buffer on every length up to a few blocks and on a large block", () => {
    for (let length = 0; length < 200; length++) {
      const data = Uint8Array.from({ length }, (_, i) => (i * 73 + length * 31) & 0xff);
      const text = toBase64(data);
      expect(text).toBe(Buffer.from(data).toString("base64"));
      expect(hex(fromBase64(text))).toBe(hex(data));
    }
    const large = Uint8Array.from({ length: 300_001 }, (_, i) => (i * 131) & 0xff);
    const text = toBase64(large);
    expect(text).toBe(Buffer.from(large).toString("base64"));
    expect(Buffer.from(fromBase64(text)).equals(Buffer.from(large))).toBe(true);
  });

  it("reads strictly", () => {
    expect(hex(fromBase64(""))).toBe("");
    expect(hex(fromBase64("AAAAAA=="))).toBe("00000000");
    for (const bad of [
      "AAAAAA", // no padding
      "AAAAAA=", // length not a multiple of 4
      "AAAAA===", // three padding characters
      "AA==AAAA", // padding that is not at the end
      "=AAAAAAA",
      "A=AA",
      "====",
      "AAAA*A==", // outside the alphabet
      "-_-_", // the URL-safe alphabet
      "AAAA AA=", // white space
      "AAAAAA==\n",
      " AAAAAA=",
      "AAAA\tAA=",
      "AAAAAé==",
    ])
      expect(() => fromBase64(bad), bad).toThrow(RangeError);
  });

  it("does not check the bits of the last character that no byte uses", () => {
    expect(hex(fromBase64("AR=="))).toBe("01");
    expect(hex(fromBase64("AQ=="))).toBe("01");
    expect(hex(fromBase64("AAF="))).toBe("0001");
  });
});

describe("tensor dtype names", () => {
  it("names every element type and reads every name back", () => {
    const names: Array<[TruIdentifier, string]> = [
      [TruIdentifier.Bool, "bool"],
      [TruIdentifier.UInt8, "uint8"],
      [TruIdentifier.Int8, "int8"],
      [TruIdentifier.UInt16, "uint16"],
      [TruIdentifier.Int16, "int16"],
      [TruIdentifier.UInt32, "uint32"],
      [TruIdentifier.Int32, "int32"],
      [TruIdentifier.UInt64, "uint64"],
      [TruIdentifier.Int64, "int64"],
      [TruIdentifier.Float16, "float16"],
      [TruIdentifier.Float32, "float32"],
      [TruIdentifier.Float64, "float64"],
    ];
    for (const [identifier, name] of names) {
      expect(tensorDtypeName(identifier)).toBe(name);
      expect(tensorElementOfDtype(name)).toBe(identifier);
    }
    expect(tensorDtypeName(t.f32)).toBe("float32");
  });

  it("knows no other name", () => {
    expect(tensorElementOfDtype("Float32")).toBeUndefined();
    expect(tensorElementOfDtype("double")).toBeUndefined();
    expect(tensorElementOfDtype("")).toBeUndefined();
    expect(() => tensorDtypeName(TruIdentifier.String)).toThrow(RangeError);
  });
});

describe("Tensor.toJSON", () => {
  it("writes the document's example as the canonical string", () => {
    const tensor = new Tensor(t.f32, [2, 3], new Float32Array([0.5, 0.25, 1, 2, 3, 4]));
    expect(JSON.stringify(tensor)).toBe(DOC_JSON);
    expect(Object.keys(tensor.toJSON())).toEqual(["dtype", "shape", "data"]);
  });

  it("writes rank 0 with an empty shape and an empty tensor with empty data", () => {
    expect(JSON.stringify(new Tensor(t.i16, [], new Int16Array([-2])))).toBe(
      '{"dtype":"int16","shape":[],"data":"/v8="}',
    );
    expect(JSON.stringify(new Tensor(t.f64, [0], new Float64Array(0)))).toBe(
      '{"dtype":"float64","shape":[0],"data":""}',
    );
    expect(JSON.stringify(new Tensor(t.u8, [2, 0, 3], new Uint8Array(0)))).toBe(
      '{"dtype":"uint8","shape":[2,0,3],"data":""}',
    );
  });

  it("writes the elements as they travel", () => {
    // Bool bytes are 0 and 1 whatever the array holds.
    expect(new Tensor(t.bool, [4], new Uint8Array([0, 2, 255, 1])).toJSON().data).toBe("AAEBAQ==");
    // A view into a larger buffer gives its own elements only.
    const backing = new Float32Array([9, 0.5, 0.25, 9]);
    expect(new Tensor(t.f32, [2], backing.subarray(1, 3)).toJSON().data).toBe("AAAAPwAAgD4=");
    // 64-bit elements and Float16 bit patterns.
    expect(new Tensor(t.i64, [1], new BigInt64Array([-2n])).toJSON()).toEqual({
      dtype: "int64",
      shape: [1],
      data: "/v////////8=",
    });
    expect(new Tensor(t.f16, [2], new Uint16Array([0x3c00, 0x7e2a])).toJSON()).toEqual({
      dtype: "float16",
      shape: [2],
      data: "ADwqfg==",
    });
  });

  it("is what JSON.stringify writes for a tensor inside another value", () => {
    const tensor = new Tensor(t.u8, [3], new Uint8Array([1, 2, 3]));
    expect(JSON.stringify({ name: "x", value: tensor })).toBe(
      '{"name":"x","value":{"dtype":"uint8","shape":[3],"data":"AQID"}}',
    );
  });

  it("keeps every bit pattern through a round trip", () => {
    const special = new Uint32Array([0x7fc12345, 0x7f800000, 0xff800000, 0x80000000, 0x00000001]);
    const tensor = new Tensor(t.f32, [5], new Float32Array(special.buffer));
    const back = Tensor.fromJSON(JSON.parse(JSON.stringify(tensor)));
    expect(hex(back.toBytes())).toBe("4523c17f0000807f000080ff0000008001000000");
    expect(back.shape).toEqual([5]);
    expect(back.element).toBe(TruIdentifier.Float32);
    expect(back.data).toBeInstanceOf(Float32Array);
  });

  it("names itself as its descriptor does", () => {
    expect(String(new Tensor(t.f32, [2, 3], new Float32Array(6)))).toBe("Tensor<Float32>[2,3]");
    expect(String(new Tensor(t.i8, [], new Int8Array(1)))).toBe("Tensor<Int8>[]");
  });
});

describe("Tensor.fromJSON, the object form", () => {
  it("reads the canonical string", () => {
    const tensor = Tensor.fromJSON(JSON.parse(DOC_JSON));
    expect(tensor.element).toBe(TruIdentifier.Float32);
    expect(tensor.shape).toEqual([2, 3]);
    expect([...(tensor.data as Float32Array)]).toEqual([0.5, 0.25, 1, 2, 3, 4]);
    expect(Tensor.fromJSON(JSON.parse(DOC_JSON), t.f32).shape).toEqual([2, 3]);
    expect(Tensor.fromJSON(JSON.parse(DOC_JSON), TruIdentifier.Float32).shape).toEqual([2, 3]);
  });

  it("takes the members in any order and ignores the ones it does not know", () => {
    const tensor = Tensor.fromJSON({
      note: "ignored",
      data: "AQID",
      extra: { dtype: "float64" },
      shape: [3],
      dtype: "uint8",
    });
    expect(tensor.element).toBe(TruIdentifier.UInt8);
    expect([...(tensor.data as Uint8Array)]).toEqual([1, 2, 3]);
  });

  it("reads any nonzero Bool byte as true", () => {
    const tensor = Tensor.fromJSON({ dtype: "bool", shape: [4], data: "AAL/AQ==" });
    expect(hex(tensor.toBytes())).toBe("00010101");
    expect([...(tensor.data as Uint8Array)]).toEqual([0, 1, 1, 1]);
  });

  it("reads rank 0, an empty tensor and 64-bit elements", () => {
    expect(Tensor.fromJSON({ dtype: "int16", shape: [], data: "/v8=" }).data).toEqual(new Int16Array([-2]));
    expect(Tensor.fromJSON({ dtype: "float64", shape: [2, 0], data: "" }).data).toEqual(new Float64Array(0));
    expect(Tensor.fromJSON({ dtype: "uint64", shape: [1], data: "//////////8=" }).data).toEqual(
      new BigUint64Array([0xffff_ffff_ffff_ffffn]),
    );
  });

  it("requires the three members, each of its JSON type", () => {
    const whole = { dtype: "uint8", shape: [3], data: "AQID" };
    for (const member of ["dtype", "shape", "data"] as const) {
      const partial: Record<string, unknown> = { ...whole };
      delete partial[member];
      expect(() => Tensor.fromJSON(partial), member).toThrow(new RegExp(`no "${member}" member`));
    }
    expect(() => Tensor.fromJSON({})).toThrow(TypeError);
    expect(() => Tensor.fromJSON({ ...whole, dtype: 3 })).toThrow(TypeError);
    expect(() => Tensor.fromJSON({ ...whole, dtype: null })).toThrow(TypeError);
    expect(() => Tensor.fromJSON({ ...whole, shape: "3" })).toThrow(TypeError);
    expect(() => Tensor.fromJSON({ ...whole, shape: 3 })).toThrow(TypeError);
    expect(() => Tensor.fromJSON({ ...whole, shape: { 0: 3 } })).toThrow(TypeError);
    expect(() => Tensor.fromJSON({ ...whole, shape: ["3"] })).toThrow(TypeError);
    expect(() => Tensor.fromJSON({ ...whole, shape: [null] })).toThrow(TypeError);
    expect(() => Tensor.fromJSON({ ...whole, data: [1, 2, 3] })).toThrow(TypeError);
    expect(() => Tensor.fromJSON({ ...whole, data: 5 })).toThrow(TypeError);
  });

  it("refuses an unknown dtype and one that differs from the declared element", () => {
    expect(() => Tensor.fromJSON({ dtype: "complex64", shape: [0], data: "" })).toThrow(
      /unknown dtype "complex64"/,
    );
    expect(() => Tensor.fromJSON({ dtype: "Float32", shape: [0], data: "" })).toThrow(RangeError);
    expect(() => Tensor.fromJSON({ dtype: "float64", shape: [0], data: "" }, t.f32)).toThrow(
      /dtype "float64" where "float32" is declared/,
    );
    expect(() => Tensor.fromJSON({ dtype: "uint8", shape: [0], data: "" }, t.bool)).toThrow(TypeError);
    expect(() => Tensor.fromJSON({ dtype: "uint8", shape: [0], data: "" }, t.string)).toThrow(RangeError);
  });

  it("refuses a shape no tensor has", () => {
    const of = (shape: unknown[]): unknown => ({ dtype: "uint8", shape, data: "" });
    expect(() => Tensor.fromJSON(of([-1]))).toThrow(RangeError);
    expect(() => Tensor.fromJSON(of([1.5]))).toThrow(RangeError);
    expect(() => Tensor.fromJSON(of([0xffff_ffff]))).toThrow(RangeError);
    expect(() => Tensor.fromJSON(of([0, 0, 0, 0, 0, 0, 0, 0, 0]))).toThrow(/at most 8/);
    // The largest size is accepted; the tensor is empty because of the 0.
    expect(Tensor.fromJSON(of([0, 0xffff_fffe])).shape).toEqual([0, 0xffff_fffe]);
    expect(Tensor.fromJSON(of([0, 0, 0, 0, 0, 0, 0, 0])).rank).toBe(8);
  });

  it("refuses data whose length disagrees with the shape", () => {
    expect(() => Tensor.fromJSON({ dtype: "float32", shape: [2], data: "AAAAAA==" })).toThrow(
      /is 4 bytes; shape \[2\] of float32 needs 8/,
    );
    expect(() => Tensor.fromJSON({ dtype: "float32", shape: [1], data: "AAAAAAA=" })).toThrow(RangeError);
    expect(() => Tensor.fromJSON({ dtype: "float32", shape: [0], data: "AAAAAA==" })).toThrow(RangeError);
    expect(() => Tensor.fromJSON({ dtype: "float32", shape: [1], data: "" })).toThrow(RangeError);
    // A shape whose byte size passes 2^64 is refused, not reduced to something small.
    expect(() =>
      Tensor.fromJSON({ dtype: "uint8", shape: [65536, 65536, 65536, 65536], data: "" }),
    ).toThrow(RangeError);
  });

  it("refuses data that is not strict base64", () => {
    for (const data of ["AAAA*A==", "AAAAAA", "AAAAA===", "AAAA AA=", "AAAAAA==\n", "-_-_"])
      expect(() => Tensor.fromJSON({ dtype: "float32", shape: [1], data }), data).toThrow(
        /"data": Invalid base64/,
      );
  });
});

describe("Tensor.fromJSON, nested arrays", () => {
  const read = (json: string, element: Parameters<typeof Tensor.fromJSON>[1]): Tensor =>
    Tensor.fromJSON(JSON.parse(json), element);

  it("takes the rank from the nesting depth", () => {
    expect(read("5", t.i32).shape).toEqual([]);
    expect(read("[1,2,3]", t.i32).shape).toEqual([3]);
    expect(read("[[1,2,3],[4,5,6]]", t.i32).shape).toEqual([2, 3]);
    expect(read("[[[1,2]],[[3,4]],[[5,6]]]", t.i32).shape).toEqual([3, 1, 2]);
    expect(read("[[[[[[[[7]]]]]]]]", t.i32).shape).toEqual([1, 1, 1, 1, 1, 1, 1, 1]);
    expect([...(read("[[1,2,3],[4,5,6]]", t.i32).data as Int32Array)]).toEqual([1, 2, 3, 4, 5, 6]);
  });

  it("reads empty arrays as sizes of 0", () => {
    expect(read("[]", t.f32).shape).toEqual([0]);
    expect(read("[[],[]]", t.f32).shape).toEqual([2, 0]);
    expect(read("[[[]],[[]],[[]]]", t.f32).shape).toEqual([3, 1, 0]);
    expect(read("[]", t.f32).data).toEqual(new Float32Array(0));
  });

  it("needs the element type", () => {
    expect(() => Tensor.fromJSON([1, 2, 3])).toThrow(TypeError);
    expect(() => Tensor.fromJSON(5)).toThrow(/element/);
    expect(() => Tensor.fromJSON([1, 2, 3], t.string)).toThrow(RangeError);
  });

  it("refuses arrays that are not rectangular", () => {
    for (const json of [
      "[[1,2],[3]]",
      "[[1],[2,3]]",
      "[[[1],[2]],[[3]]]",
      "[1,[2]]",
      "[[1,2],3]",
      "[[],[1]]",
      "[[],1]",
      "[[1],[]]",
      "[[[1]],[2]]",
    ])
      expect(() => read(json, t.f32), json).toThrow(/rectangular|an array where/);
  });

  it("refuses more than eight levels", () => {
    expect(() => read("[[[[[[[[[1]]]]]]]]]", t.f32)).toThrow(/more than 8 levels/);
    expect(() => read("[[[[[[[[[]]]]]]]]]", t.f32)).toThrow(RangeError);
  });

  it("reads integers within the range of the type", () => {
    expect(hex(read("[0,255]", t.u8).toBytes())).toBe("00ff");
    expect(hex(read("[-128,127,-1]", t.i8).toBytes())).toBe("807fff");
    expect(hex(read("[0,65535]", t.u16).toBytes())).toBe("0000ffff");
    expect(hex(read("[-32768,32767]", t.i16).toBytes())).toBe("0080ff7f");
    expect(hex(read("[0,4294967295]", t.u32).toBytes())).toBe("00000000ffffffff");
    expect(hex(read("[-2147483648,2147483647]", t.i32).toBytes())).toBe("00000080ffffff7f");
    expect(hex(read("[0,9007199254740991]", t.u64).toBytes())).toBe("0000000000000000ffffffffffff1f00");
    expect(hex(read("[-9007199254740991,-1]", t.i64).toBytes())).toBe("010000000000e0ffffffffffffffffff");
    expect(read("[1,2]", t.i64).data).toBeInstanceOf(BigInt64Array);
    // JSON does not tell 1.0 or 1e2 from an integer.
    expect(hex(read("[1.0,1e2,-0]", t.i8).toBytes())).toBe("016400");
  });

  it("refuses an integer out of range and a number that is not an integer", () => {
    const cases: Array<[string, Parameters<typeof Tensor.fromJSON>[1]]> = [
      ["[256]", t.u8],
      ["[-1]", t.u8],
      ["[128]", t.i8],
      ["[-129]", t.i8],
      ["[65536]", t.u16],
      ["[32768]", t.i16],
      ["[4294967296]", t.u32],
      ["[2147483648]", t.i32],
      ["[-2147483649]", t.i32],
      ["[-1]", t.u64],
      ["[18446744073709551616]", t.u64],
      ["[9223372036854775808]", t.i64],
      ["[9007199254740992]", t.i64], // not a safe integer
      ["[1.5]", t.i32],
      ["[0.5]", t.u8],
      ["[1.5]", t.i64],
    ];
    for (const [json, element] of cases) expect(() => read(json, element), json).toThrow(RangeError);
    expect(() => read("[1,2,300]", t.u8)).toThrow(/Element 2 of the nested arrays: 300 is outside the UInt8 range/);
  });

  it("accepts a bigint for an integer type, since a caller may pass one", () => {
    expect(Tensor.fromJSON([1n, -(2n ** 63n), 2n ** 63n - 1n], t.i64).data).toEqual(
      new BigInt64Array([1n, -(2n ** 63n), 2n ** 63n - 1n]),
    );
    expect(Tensor.fromJSON([2n ** 64n - 1n], t.u64).data).toEqual(new BigUint64Array([2n ** 64n - 1n]));
    expect(Tensor.fromJSON([7n], t.u8).data).toEqual(new Uint8Array([7]));
    expect(() => Tensor.fromJSON([2n ** 63n], t.i64)).toThrow(RangeError);
    expect(() => Tensor.fromJSON([-1n], t.u64)).toThrow(RangeError);
    expect(() => Tensor.fromJSON([256n], t.u8)).toThrow(RangeError);
    expect(() => Tensor.fromJSON([1n], t.f32)).toThrow(TypeError);
  });

  it("refuses what is not a number", () => {
    for (const json of ['["1"]', "[null]", "[true]", "[{}]", '"abc"', "null", "true"]) {
      expect(() => read(json, t.i32), json).toThrow(TypeError);
      expect(() => read(json, t.f32), json).toThrow(TypeError);
    }
    expect(() => read('[1,"2"]', t.f64)).toThrow(/Element 1 of the nested arrays: the string "2"/);
    expect(() => read('["true"]', t.bool)).toThrow(TypeError);
    expect(() => read("[null]", t.bool)).toThrow(TypeError);
  });

  it("reads booleans as true/false or as numbers", () => {
    expect(hex(read("[true,false,true]", t.bool).toBytes())).toBe("010001");
    expect(hex(read("[0,1,2,-1,0.5,-0]", t.bool).toBytes())).toBe("000101010100");
    expect(hex(read("[[true,0],[1,false]]", t.bool).toBytes())).toBe("01000100");
    expect(read("true", t.bool).shape).toEqual([]);
  });

  it("rounds a number to Float32", () => {
    expect(hex(read("[0.1]", t.f32).toBytes())).toBe("cdcccc3d");
    expect(hex(read("[0.5,-1.5,-0.0]", t.f32).toBytes())).toBe("0000003f0000c0bf00000080");
    // 16777217 is halfway between two floats; the tie goes to the even one.
    expect(hex(read("[16777217]", t.f32).toBytes())).toBe("0000804b");
    // Out of range becomes an infinity.
    expect(hex(read("[1e39,-1e39]", t.f32).toBytes())).toBe("0000807f000080ff");
    // The number is a double first: this one is the double 1 + 2^-24 exactly,
    // halfway between 1 and the next float, and rounds to the even one.
    expect(hex(read("[1.00000005960464477539062500000000000000001]", t.f32).toBytes())).toBe("0000803f");
  });

  it("keeps a number as it is for Float64", () => {
    expect(hex(read("[0.1,-0.0]", t.f64).toBytes())).toBe("9a9999999999b93f0000000000000080");
    // JSON.parse gives Infinity for a number beyond the range of a double.
    expect(hex(read("[1e400]", t.f64).toBytes())).toBe("000000000000f07f");
  });

  it("writes a NaN a caller passes as the one quiet NaN", () => {
    expect(hex(Tensor.fromJSON([NaN, Infinity, -Infinity], t.f32).toBytes())).toBe(
      "0000c07f0000807f000080ff",
    );
    expect(hex(Tensor.fromJSON([NaN], t.f64).toBytes())).toBe("000000000000f87f");
    expect(hex(Tensor.fromJSON([NaN, Infinity, -Infinity], t.f16).toBytes())).toBe("007e007c00fc");
  });

  it("converts a number to Float16 with round-to-nearest-even", () => {
    const bits = (json: string): number[] => [
      ...new Uint16Array(read(json, t.f16).toBytes().slice().buffer),
    ];
    expect(bits("[1,0.5,-2,65504,0.00006103515625,-0.0,0]")).toEqual([
      0x3c00, 0x3800, 0xc000, 0x7bff, 0x0400, 0x8000, 0x0000,
    ]);
    // Ties: 1 + 2^-11 lies between 0x3C00 and 0x3C01, 1 + 3 * 2^-11 between 0x3C01 and 0x3C02.
    expect(bits("[1.00048828125,1.00146484375]")).toEqual([0x3c00, 0x3c02]);
    // Just above a tie. Rounding to Float32 first would land on the tie and go the other way.
    expect(bits("[1.0004882812509095]")).toEqual([0x3c01]);
    expect(bits("[1.0004882812490905]")).toEqual([0x3c00]);
    // 65520 is the tie between the largest finite value and 2^16: an infinity.
    expect(bits("[65520,-65520,65519.99,1e10,-1e10]")).toEqual([0x7c00, 0xfc00, 0x7bff, 0x7c00, 0xfc00]);
    // Subnormals: 2^-24 is the smallest, 2^-25 is the tie between it and zero.
    expect(bits("[5.960464477539063e-8,2.9802322387695312e-8,2.9802322387695316e-8]")).toEqual([
      0x0001, 0x0000, 0x0001,
    ]);
    expect(bits("[8.940696716308594e-8,1e-10,-1e-10]")).toEqual([0x0002, 0x0000, 0x8000]);
    // The largest subnormal rounds up into the smallest normal number.
    expect(bits("[0.00006103515624]")).toEqual([0x0400]);
  });

  it("returns a Float16Array where the host has one", () => {
    class FakeFloat16Array extends Uint16Array {}
    vi.stubGlobal("Float16Array", FakeFloat16Array);
    const tensor = read("[1,-2]", t.f16);
    expect(tensor.data).toBeInstanceOf(FakeFloat16Array);
    expect(hex(tensor.toBytes())).toBe("003c00c0");
  });
});

describe("toFloat16Bits", () => {
  it("gives back every bit pattern from its own value", () => {
    for (let bits = 0; bits < 0x10000; bits++) {
      const value = float16Value(bits);
      if (Number.isNaN(value)) continue;
      if (toFloat16Bits(value) !== bits) throw new Error(`0x${bits.toString(16)} -> ${value}`);
    }
    expect(toFloat16Bits(NaN)).toBe(0x7e00);
  });

  it("rounds every midpoint to the even neighbour and its two sides to the nearer one", () => {
    // Doubles hold every binary16 value, every midpoint and the doubles next to it exactly.
    const scratch = new Float64Array(1);
    const words = new BigUint64Array(scratch.buffer);
    const next = (value: number, step: bigint): number => {
      scratch[0] = value;
      words[0] += step;
      return scratch[0];
    };

    for (let bits = 0; bits < 0x7c00; bits++) {
      const low = float16Value(bits);
      const high = bits === 0x7bff ? 65536 : float16Value(bits + 1);
      const middle = (low + high) / 2;
      const even = bits % 2 === 0 ? bits : bits + 1;

      const check = (value: number, expected: number): void => {
        if (toFloat16Bits(value) !== expected || toFloat16Bits(-value) !== (expected | 0x8000))
          throw new Error(`${value} between 0x${bits.toString(16)} and the next`);
      };
      check(middle, even);
      check(next(middle, -1n), bits);
      check(next(middle, 1n), bits + 1);
    }
  });

  it("agrees with the host's Math.f16round where there is one", () => {
    const f16round = (Math as { f16round?: (value: number) => number }).f16round;
    if (!f16round) return;
    let seed = 0x1234_5678;
    for (let i = 0; i < 20_000; i++) {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      const value = (seed / 2 ** 32 - 0.5) * 2 ** ((seed % 60) - 30);
      expect(float16Value(toFloat16Bits(value))).toBe(f16round(value));
    }
  });
});

describe("toBFloat16Bits", () => {
  it("gives back every bit pattern from its own value", () => {
    for (let bits = 0; bits < 0x10000; bits++) {
      const value = fromBFloat16Bits(bits);
      if (Number.isNaN(value)) continue;
      if (toBFloat16Bits(value) !== bits) throw new Error(`0x${bits.toString(16)} -> ${value}`);
    }
    expect(toBFloat16Bits(NaN)).toBe(0x7fc0);
  });

  it("rounds every midpoint to the even neighbour and its two sides to the nearer one", () => {
    // Doubles hold every bfloat16 value, every midpoint and the doubles next to it exactly.
    const scratch = new Float64Array(1);
    const words = new BigUint64Array(scratch.buffer);
    const next = (value: number, step: bigint): number => {
      scratch[0] = value;
      words[0] += step;
      return scratch[0];
    };

    for (let bits = 0; bits < 0x7f80; bits++) {
      const low = fromBFloat16Bits(bits);
      const high = bits === 0x7f7f ? 2 ** 128 : fromBFloat16Bits(bits + 1);
      const middle = (low + high) / 2;
      const even = bits % 2 === 0 ? bits : bits + 1;

      const check = (value: number, expected: number): void => {
        if (toBFloat16Bits(value) !== expected || toBFloat16Bits(-value) !== (expected | 0x8000))
          throw new Error(`${value} between 0x${bits.toString(16)} and the next`);
      };
      check(middle, even);
      check(next(middle, -1n), bits);
      check(next(middle, 1n), bits + 1);
    }
  });

  it("converts arrays of binary32 both ways, NaN payloads kept", () => {
    const singles = new Float32Array(new Uint32Array([0x3f800000, 0xc0000000, 0x3f808000, 0x3f818000, 0x3f808001, 0xffc12345, 0x7f800001, 0x7f7fffff, 0x00000001]).buffer);
    expect([...bfloat16FromFloat32(singles)]).toEqual([0x3f80, 0xc000, 0x3f80, 0x3f82, 0x3f81, 0xffc1, 0x7f81, 0x7f80, 0x0000]);
    const back = bfloat16ToFloat32(new Uint16Array([0x3f80, 0xffc1, 0x0001]));
    expect([...new Uint32Array(back.buffer)]).toEqual([0x3f800000, 0xffc10000, 0x00010000]);
  });

  it("is the element of a tensor and its JSON form", () => {
    const tensor = new Tensor(t.bf16, [2], new Uint16Array([0x3f80, 0xc000]));
    expect(hex(tensor.toBytes())).toBe("803f00c0");
    expect(JSON.stringify(tensor)).toBe('{"dtype":"bfloat16","shape":[2],"data":"gD8AwA=="}');
    expect(hex(Tensor.fromJSON([1, -2], TruIdentifier.BFloat16).toBytes())).toBe("803f00c0");
    expect(tensorDtypeName(TruIdentifier.BFloat16)).toBe("bfloat16");
  });
});

describe("FP8 narrowing and widening", () => {
  // docs/tensor-quantized.md, "Narrowing" and "Widening".
  const formats = [
    {
      name: "Float8E4M3",
      narrow: float8E4M3FromNumber,
      widen: float8E4M3ToNumber,
      largest: 0x7e,
      nan: 0x7f,
      overflow: 0x7f,
      fraction: 3,
      bias: 7,
    },
    {
      name: "Float8E5M2",
      narrow: float8E5M2FromNumber,
      widen: float8E5M2ToNumber,
      largest: 0x7b,
      nan: 0x7e,
      overflow: 0x7c,
      fraction: 2,
      bias: 15,
    },
  ] as const;

  const scratch = new Float64Array(1);
  const words = new BigUint64Array(scratch.buffer);
  const next = (value: number, step: bigint): number => {
    scratch[0] = value;
    words[0] += step;
    return scratch[0];
  };
  const ofBits = (bits: bigint): number => {
    words[0] = bits;
    return scratch[0];
  };

  it("widens every bit pattern exactly, by its fields", () => {
    for (const { name, widen, fraction, bias } of formats)
      for (let bits = 0; bits < 0x100; bits++) {
        const exponent = (bits & 0x7f) >> fraction;
        const mantissa = bits & ((1 << fraction) - 1);
        const sign = bits & 0x80 ? -1 : 1;
        const top = (0x7f >> fraction) === exponent;
        let expected: number;
        if (name === "Float8E5M2" && top) expected = mantissa === 0 ? sign * Infinity : NaN;
        else if (name === "Float8E4M3" && (bits & 0x7f) === 0x7f) expected = NaN;
        else if (exponent === 0) expected = sign * mantissa * 2 ** (1 - bias - fraction);
        else expected = sign * ((1 << fraction) + mantissa) * 2 ** (exponent - bias - fraction);
        expect(Object.is(widen(bits), expected) || (Number.isNaN(widen(bits)) && Number.isNaN(expected))).toBe(true);
      }
    expect(float8E4M3ToNumber(0x7e)).toBe(448);
    expect(float8E4M3ToNumber(0x01)).toBe(2 ** -9);
    expect(Object.is(float8E4M3ToNumber(0x80), -0)).toBe(true);
    expect(float8E5M2ToNumber(0x7b)).toBe(57344);
    expect(float8E5M2ToNumber(0xfc)).toBe(-Infinity);
    expect(float8E5M2ToNumber(0x01)).toBe(2 ** -16);
  });

  it("gives back every bit pattern from its own value, with or without saturate", () => {
    for (const { narrow, widen } of formats)
      for (let bits = 0; bits < 0x100; bits++) {
        const value = widen(bits);
        if (Number.isNaN(value)) continue;
        expect(narrow(value)).toBe(bits);
        if (Number.isFinite(value)) expect(narrow(value, true)).toBe(bits);
      }
  });

  it("rounds every midpoint to the even neighbour and its two sides to the nearer one", () => {
    for (const { narrow, widen } of formats)
      for (let bits = 0; bits < 0x7f; bits++) {
        const low = widen(bits);
        const high = widen(bits + 1);
        if (!Number.isFinite(high)) continue;
        const middle = (low + high) / 2;
        const even = bits % 2 === 0 ? bits : bits + 1;
        for (const [value, expected] of [
          [middle, even],
          [next(middle, -1n), bits],
          [next(middle, 1n), bits + 1],
        ]) {
          expect(narrow(value)).toBe(expected);
          expect(narrow(-value)).toBe(expected | 0x80);
        }
      }
  });

  it("overflows to NaN in E4M3 and to an infinity in E5M2, or saturates", () => {
    for (const { narrow, largest, overflow } of formats) {
      expect(narrow(Infinity)).toBe(overflow);
      expect(narrow(-Infinity)).toBe(overflow | 0x80);
      expect(narrow(1e300)).toBe(overflow);
      expect(narrow(Infinity, true)).toBe(largest);
      expect(narrow(-Infinity, true)).toBe(largest | 0x80);
      expect(narrow(-1e300, true)).toBe(largest | 0x80);
    }
    // The thresholds: above 464 in E4M3 (464 is the tie that goes to 448), at 61440 in E5M2.
    expect(float8E4M3FromNumber(464)).toBe(0x7e);
    expect(float8E4M3FromNumber(next(464, 1n))).toBe(0x7f);
    expect(float8E4M3FromNumber(465, true)).toBe(0x7e);
    expect(float8E4M3FromNumber(-1000)).toBe(0xff);
    expect(float8E5M2FromNumber(next(61440, -1n))).toBe(0x7b);
    expect(float8E5M2FromNumber(61440)).toBe(0x7c);
    expect(float8E5M2FromNumber(61440, true)).toBe(0x7b);
    expect(float8E5M2FromNumber(-1000)).toBe(0xe4);
  });

  it("rounds once from the double, never through Float32 or Float16", () => {
    expect(float8E4M3FromNumber(1.0625)).toBe(0x38);
    expect(float8E4M3FromNumber(1.0625 + 2 ** -30)).toBe(0x39);
    expect(float8E4M3FromNumber(Math.fround(1.0625 + 2 ** -30))).toBe(0x38);
    expect(float8E5M2FromNumber(1.125)).toBe(0x3c);
    expect(float8E5M2FromNumber(1.125 + 2 ** -20)).toBe(0x3d);
  });

  it("keeps the sign of zero and of an underflow", () => {
    for (const { narrow } of formats) {
      expect(narrow(0)).toBe(0x00);
      expect(narrow(-0)).toBe(0x80);
      expect(narrow(5e-324)).toBe(0x00);
      expect(narrow(-5e-324)).toBe(0x80);
    }
    expect(float8E4M3FromNumber(2 ** -10)).toBe(0x00);
    expect(float8E4M3FromNumber(1.5 * 2 ** -10)).toBe(0x01);
    expect(float8E5M2FromNumber(2 ** -17)).toBe(0x00);
    expect(float8E5M2FromNumber(-(2 ** -16))).toBe(0x81);
  });

  it("gives one NaN for every NaN, whatever its payload, saturated or not", () => {
    for (const { narrow, nan } of formats)
      for (const bits of [0x7ff8000000000000n, 0x7ff0000000000001n, 0x7ff4000000000000n, 0x7fffffffffffffffn])
        for (const saturate of [false, true]) expect(narrow(ofBits(bits), saturate)).toBe(nan);
  });

  it("is the element of a tensor, its JSON form and its nested arrays", () => {
    const e4m3 = new Tensor(t.f8e4m3, [2, 2], new Uint8Array([0x38, 0xc0, 0x30, 0x7e]));
    // docs/tensor-quantized.md, "JSON".
    expect(JSON.stringify(e4m3)).toBe('{"dtype":"float8_e4m3fn","shape":[2,2],"data":"OMAwfg=="}');
    expect(hex(Tensor.fromJSON(JSON.parse(JSON.stringify(e4m3))).toBytes())).toBe("38c0307e");
    expect(tensorDtypeName(TruIdentifier.Float8E4M3)).toBe("float8_e4m3fn");
    expect(tensorDtypeName(TruIdentifier.Float8E5M2)).toBe("float8_e5m2");
    expect(tensorElementOfDtype("float8_e5m2")).toBe(TruIdentifier.Float8E5M2);
    for (const other of ["float8_e4m3", "float8_e4m3fnuz", "float8_e5m2fnuz", "float8e4m3", "Float8E4M3"])
      expect(tensorElementOfDtype(other)).toBeUndefined();
    // The nested arrays narrow by the default rule: 1000 is NaN in E4M3 and -1e6 -Infinity in E5M2.
    expect(hex(Tensor.fromJSON([[1, -2], [0.5, 1000]], TruIdentifier.Float8E4M3).toBytes())).toBe("38c0307f");
    expect(hex(Tensor.fromJSON([1, -1e6, -0], TruIdentifier.Float8E5M2).toBytes())).toBe("3cfc80");
    expect(Tensor.fromJSON([1], TruIdentifier.Float8E5M2).data).toBeInstanceOf(Uint8Array);
    expect(() => Tensor.fromJSON(["1"], TruIdentifier.Float8E4M3)).toThrow(TypeError);
  });
});

describe("Tensor.fromArray", () => {
  it("reads a plain array as a rank-1 tensor under the per-element rules", () => {
    const tensor = Tensor.fromArray(t.f32, [0.5, 0.1, 2]);
    expect(tensor.shape).toEqual([3]);
    expect(hex(tensor.toBytes())).toBe("0000003f" + "cdcccc3d" + "00000040");
    expect(Tensor.fromArray(t.i64, [1, 2n]).data).toEqual(new BigInt64Array([1n, 2n]));
    expect(Tensor.fromArray(t.bool, [true, 0, 3]).data).toEqual(new Uint8Array([1, 0, 1]));
    expect(Tensor.fromArray(t.u8, []).shape).toEqual([0]);
  });

  it("wraps the typed array of the element type without a copy", () => {
    const data = new Float32Array([1, 2]);
    expect(Tensor.fromArray(t.f32, data).data).toBe(data);
    expect(Tensor.fromArray(t.f16, new Uint16Array([0x3c00])).data).toBeInstanceOf(Uint16Array);
    expect(Tensor.fromArray(t.bool, new Uint8Array([1, 0])).element).toBe(TruIdentifier.Bool);
  });

  it("flattens nothing and converts no element type", () => {
    expect(() => Tensor.fromArray(t.f32, [[1, 2]])).toThrow(/element 0: an array where/);
    expect(() => Tensor.fromArray(t.i8, [1, 300])).toThrow(/element 1: 300 is outside the Int8 range/);
    expect(() => Tensor.fromArray(t.f32, new Float64Array(2))).toThrow(/never converted/);
    expect(() => Tensor.fromArray(t.string, [])).toThrow(RangeError);
  });

  it("gives the same bytes as the nested form", () => {
    expect(hex(Tensor.fromArray(t.f16, [1, 65520, 1e-8]).toBytes())).toBe(
      hex(Tensor.fromJSON([1, 65520, 1e-8], t.f16).toBytes()),
    );
    expect(bytesOf("003c007c0000")).toEqual(Tensor.fromArray(t.f16, [1, 65520, 1e-8]).toBytes());
  });
});
