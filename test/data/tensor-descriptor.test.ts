import { describe, it, expect } from "vitest";
import { compose, parse } from "../../src/data/Codec.js";
import * as DC from "../../src/data/DC.js";
import { t } from "../../src/data/descriptors.js";
import { ParserLimitException, RemoteParserLimitException } from "../../src/data/ParserGuard.js";
import { Tensor } from "../../src/data/Tensor.js";
import { Tru, TruPrimitive, TruTensor, tensorElementSize } from "../../src/data/Tru.js";
import { TruIdentifier } from "../../src/data/TruIdentifier.js";

const hex = (b: Uint8Array) => DC.toHex(b);
const bytes = (h: string) => DC.fromHex(h, null);

describe("tensor identifiers", () => {
  it("adds Float16 and Tensor without moving anything", () => {
    expect(TruIdentifier.Float16).toBe(0x18);
    expect(TruIdentifier.Tensor).toBe(0x49);
    // Bit 6 marks a composite and bits 3-5 give its sub-type count: one, the element.
    expect(TruIdentifier.Tensor & 0x40).toBe(0x40);
    expect((TruIdentifier.Tensor >> 3) & 0x7).toBe(1);
  });

  it("knows the width of every element type and of nothing else", () => {
    const widths: Array<[TruIdentifier, number]> = [
      [TruIdentifier.Bool, 1],
      [TruIdentifier.UInt8, 1],
      [TruIdentifier.Int8, 1],
      [TruIdentifier.UInt16, 2],
      [TruIdentifier.Int16, 2],
      [TruIdentifier.UInt32, 4],
      [TruIdentifier.Int32, 4],
      [TruIdentifier.Float32, 4],
      [TruIdentifier.UInt64, 8],
      [TruIdentifier.Int64, 8],
      [TruIdentifier.Float64, 8],
      [TruIdentifier.Float16, 2],
      [TruIdentifier.BFloat16, 2],
      [TruIdentifier.Float8E4M3, 1],
      [TruIdentifier.Float8E5M2, 1],
    ];
    for (const [identifier, width] of widths) expect(tensorElementSize(identifier)).toBe(width);
    for (const other of [
      TruIdentifier.Void,
      TruIdentifier.Dynamic,
      TruIdentifier.Char,
      TruIdentifier.DateTime,
      TruIdentifier.UInt128,
      TruIdentifier.Int128,
      TruIdentifier.Decimal,
      TruIdentifier.String,
      TruIdentifier.RawData,
      TruIdentifier.Resource,
      TruIdentifier.Record,
      TruIdentifier.List,
      TruIdentifier.Map,
      TruIdentifier.TypedList,
      TruIdentifier.Tensor,
    ])
      expect(tensorElementSize(other)).toBe(0);
  });
});

describe("TruTensor compose", () => {
  it("composes the document's example, Tensor<Float32>[*,768]", () => {
    expect(hex(t.tensor(t.f32, [null, 768]).compose())).toBe("490a02ffffffff00030000");
  });

  it("writes rank 0xFF and no sizes for any rank", () => {
    expect(hex(t.tensor(t.f32).compose())).toBe("490aff");
    expect(t.tensor(t.f32).rank).toBeNull();
    expect(t.tensor(t.f32).sizes).toEqual([]);
  });

  it("writes rank 0 with no sizes, which is not the same as any rank", () => {
    expect(hex(t.tensor(t.f64, []).compose())).toBe("490d00");
    expect(t.tensor(t.f64, []).rank).toBe(0);
    expect(t.tensor(t.f64, []).match(t.tensor(t.f64))).toBe(false);
  });

  it("sets the high bit of the header for a nullable tensor", () => {
    expect(hex(t.nullable(t.tensor(t.u8, [2, 3])).compose())).toBe("c903020200000003000000");
    expect(hex(t.tensor(t.f16).toNullable().compose())).toBe("c918ff");
  });

  it("writes sizes as little-endian UInt32", () => {
    expect(hex(t.tensor(t.i16, [0x01020304]).compose())).toBe("49070104030201");
    expect(hex(t.tensor(t.i16, [0xfffffffe]).compose())).toBe("490701feffffff");
  });

  it("accepts the element as an identifier or a descriptor", () => {
    expect(hex(new TruTensor(TruIdentifier.Int64, false, [1]).compose())).toBe("490c0101000000");
    expect(hex(new TruTensor(new TruPrimitive(TruIdentifier.Int64), false, [1]).compose())).toBe(
      "490c0101000000",
    );
  });

  it("refuses to build a descriptor no parser accepts", () => {
    expect(() => t.tensor(t.string)).toThrow(RangeError);
    expect(() => t.tensor(t.char)).toThrow(RangeError);
    expect(() => t.tensor(t.datetime)).toThrow(RangeError);
    expect(() => t.tensor(t.list(t.f32))).toThrow(RangeError);
    expect(() => t.tensor(t.nullable(t.f32))).toThrow(RangeError);
    expect(() => t.tensor(t.f32, [1, 1, 1, 1, 1, 1, 1, 1, 1])).toThrow(RangeError);
    expect(() => t.tensor(t.f32, [-1])).toThrow(RangeError);
    expect(() => t.tensor(t.f32, [1.5])).toThrow(RangeError);
    // 0xFFFFFFFF is the free marker, so it is not a size.
    expect(() => t.tensor(t.f32, [0xffffffff])).toThrow(RangeError);
  });
});

describe("TruTensor parse", () => {
  it("round-trips through the sync and the async parser", async () => {
    const cases = [
      t.tensor(t.f32, [null, 768]),
      t.tensor(t.f32),
      t.tensor(t.bool, []),
      t.tensor(t.f16, [3]),
      t.tensor(t.u64, [1, 2, 3, 4, 5, 6, 7, 8]),
      t.tensor(t.i8, [null, null, 0]).toNullable(),
    ];
    for (const tru of cases) {
      const data = tru.compose();
      for (const parsed of [Tru.parseSync(data, 0), await Tru.parseAsync(data, 0)]) {
        expect(parsed.size).toBe(data.length);
        expect(parsed.value).toBeInstanceOf(TruTensor);
        expect(parsed.value.match(tru)).toBe(true);
        expect(parsed.value.nullable).toBe(tru.nullable);
        expect(parsed.value.toString()).toBe(tru.toString());
      }
    }
  });

  it("consumes exactly its own bytes inside a larger descriptor", () => {
    // TypedMap<String, Tensor<Float32>[2]>, then Tuple2<Tensor<UInt8>, Int32>
    const map = t.map(t.string, t.tensor(t.f32, [2]));
    expect(hex(map.compose())).toBe("5112490a0102000000");
    expect(Tru.parseSync(map.compose(), 0).value.match(map)).toBe(true);

    const tuple = t.tuple(t.tensor(t.u8), t.i32);
    expect(hex(tuple.compose())).toBe("504903ff09");
    const parsed = Tru.parseSync(tuple.compose(), 0);
    expect(parsed.size).toBe(5);
    expect(parsed.value.match(tuple)).toBe(true);
  });

  it("rejects a rank above 8 other than 0xFF", () => {
    expect(() => Tru.parseSync(bytes("490a09" + "01000000".repeat(9)), 0)).toThrow(/rank 9/i);
    expect(() => Tru.parseSync(bytes("490afe"), 0)).toThrow(/rank 254/i);
    expect(Tru.parseSync(bytes("490a08" + "01000000".repeat(8)), 0).size).toBe(35);
  });

  it("rejects a nullable element", () => {
    expect(() => Tru.parseSync(bytes("498a0101000000"), 0)).toThrow(/nullable/);
  });

  it("rejects an element type outside the table", () => {
    for (const element of ["00", "01", "05", "0e", "0f", "10", "11", "12", "13", "14", "15", "16", "17", "1c", "1d", "1e", "1f", "48", "49"])
      expect(() => Tru.parseSync(bytes(`49${element}ff`), 0)).toThrow(/not a tensor element type/);
  });

  it("rejects a truncated descriptor instead of reading past the buffer", () => {
    expect(() => Tru.parseSync(bytes("49"), 0)).toThrow(/Truncated/);
    expect(() => Tru.parseSync(bytes("490a"), 0)).toThrow(/Truncated/);
    expect(() => Tru.parseSync(bytes("490a020200000003"), 0)).toThrow(/Truncated/);
  });

  it("rejects the same descriptors on the async path", async () => {
    await expect(Tru.parseAsync(bytes("490a09" + "01000000".repeat(9)), 0)).rejects.toThrow();
    await expect(Tru.parseAsync(bytes("498a0101000000"), 0)).rejects.toThrow();
    await expect(Tru.parseAsync(bytes("4912ff"), 0)).rejects.toThrow();
    await expect(Tru.parseAsync(bytes("18"), 0)).rejects.toThrow();
  });
});

describe("Float16 outside a tensor", () => {
  it("is a tensor element", () => {
    expect(hex(t.tensor(t.f16, [4]).compose())).toBe("49180104000000");
    expect(Tru.parseSync(bytes("49180104000000"), 0).value.toString()).toBe("Tensor<Float16>[4]");
  });

  it("is rejected by the parser as a type of its own or inside another composite", () => {
    expect(() => Tru.parseSync(bytes("18"), 0)).toThrow(/Float16/);
    expect(() => Tru.parseSync(bytes("98"), 0)).toThrow(/Float16/); // nullable
    expect(() => Tru.parseSync(bytes("4818"), 0)).toThrow(/Float16/); // TypedList<Float16>
    expect(() => Tru.parseSync(bytes("511218"), 0)).toThrow(/Float16/); // TypedMap<String,Float16>
    expect(() => Tru.parseSync(bytes("500918"), 0)).toThrow(/Float16/); // Tuple2<Int32,Float16>
  });

  it("is rejected in a value: a TRU value, and a typed list of it", () => {
    expect(() => parse(bytes("8a0118"))).toThrow(/Float16/);
    expect(() => parse(bytes("88024818"))).toThrow(/Float16/);
  });

  it("cannot be composed as a type of its own or inside another composite", () => {
    expect(() => t.f16.compose()).toThrow(/Float16/);
    expect(() => t.list(t.f16).compose()).toThrow(/Float16/);
    expect(() => t.map(t.string, t.f16).compose()).toThrow(/Float16/);
    expect(() => compose(t.f16)).toThrow(/Float16/);
  });
});

describe("BFloat16 outside a tensor", () => {
  it("is 0x19 and a tensor element", () => {
    expect(TruIdentifier.BFloat16).toBe(0x19);
    expect(hex(t.tensor(t.bf16, [2, 3]).compose())).toBe("4919020200000003000000");
    expect(Tru.parseSync(bytes("4919020200000003000000"), 0).value.toString()).toBe("Tensor<BFloat16>[2,3]");
  });

  it("is rejected by the parser as a type of its own or inside another composite", () => {
    expect(() => Tru.parseSync(bytes("19"), 0)).toThrow(/BFloat16/);
    expect(() => Tru.parseSync(bytes("99"), 0)).toThrow(/BFloat16/); // nullable
    expect(() => Tru.parseSync(bytes("4819"), 0)).toThrow(/BFloat16/); // TypedList<BFloat16>
    expect(() => Tru.parseSync(bytes("511219"), 0)).toThrow(/BFloat16/); // TypedMap<String,BFloat16>
    expect(() => Tru.parseSync(bytes("500919"), 0)).toThrow(/BFloat16/); // Tuple2<Int32,BFloat16>
    expect(() => parse(bytes("8a0119"))).toThrow(/BFloat16/);
    expect(() => parse(bytes("88024819"))).toThrow(/BFloat16/);
  });

  it("cannot be composed as a type of its own or inside another composite", () => {
    expect(() => t.bf16.compose()).toThrow(/BFloat16/);
    expect(() => t.list(t.bf16).compose()).toThrow(/BFloat16/);
  });
});

describe("FP8 outside a tensor", () => {
  const cases = [
    { name: "Float8E4M3", identifier: TruIdentifier.Float8E4M3, code: 0x1a, tru: t.f8e4m3 },
    { name: "Float8E5M2", identifier: TruIdentifier.Float8E5M2, code: 0x1b, tru: t.f8e5m2 },
  ];

  it("are 0x1A and 0x1B and tensor elements", () => {
    expect(TruIdentifier.Float8E4M3).toBe(0x1a);
    expect(TruIdentifier.Float8E5M2).toBe(0x1b);
    // The declaration of docs/tensor-quantized.md, "Element types".
    expect(hex(t.tensor(t.f8e4m3, [null, 4096]).compose())).toBe("491a02ffffffff00100000");
    expect(Tru.parseSync(bytes("491a02ffffffff00100000"), 0).value.toString()).toBe("Tensor<Float8E4M3>[*,4096]");
    expect(Tru.parseSync(bytes("491b0105000000"), 0).value.toString()).toBe("Tensor<Float8E5M2>[5]");
  });

  it("are rejected by the parser as a type of their own or inside another composite, with the message of the document", () => {
    for (const { name, code } of cases) {
      const message = `${name} is valid only as the element type of a tensor.`;
      const id = code.toString(16);
      expect(() => Tru.parseSync(bytes(id), 0)).toThrow(message);
      expect(() => Tru.parseSync(bytes((code | 0x80).toString(16)), 0)).toThrow(message); // nullable
      expect(() => Tru.parseSync(bytes("48" + id), 0)).toThrow(message); // TypedList
      expect(() => Tru.parseSync(bytes("5112" + id), 0)).toThrow(message); // TypedMap<String,...>
      expect(() => Tru.parseSync(bytes("5009" + id), 0)).toThrow(message); // Tuple2<Int32,...>
      expect(() => parse(bytes("8a01" + id))).toThrow(message);
      expect(() => parse(bytes("880248" + id))).toThrow(message);
    }
  });

  it("cannot be composed as a type of their own or inside another composite", () => {
    for (const { name, tru } of cases) {
      expect(() => tru.compose()).toThrow(`${name} is valid only as the element type of a tensor.`);
      expect(() => t.list(tru).compose()).toThrow(name);
      expect(() => t.map(t.string, tru).compose()).toThrow(name);
    }
  });

  it("are the element of a tensor value, held as bit patterns in a Uint8Array", () => {
    // The two examples of docs/tensor-quantized.md, "Element types".
    const e4m3 = new Tensor(t.f8e4m3, [4], new Uint8Array([0x38, 0xc0, 0x7e, 0x7f]));
    expect(hex(compose(e4m3))).toBe("880b" + "491a0104000000" + "38c07e7f");
    const e5m2 = new Tensor(t.f8e5m2, [5], new Uint8Array([0x3c, 0xc0, 0x7b, 0x7c, 0x7e]));
    expect(hex(compose(e5m2))).toBe("880c" + "491b0105000000" + "3cc07b7c7e");

    const parsed = parse(bytes("880b491a010400000038c07e7f")) as Tensor;
    expect(parsed.element).toBe(TruIdentifier.Float8E4M3);
    expect(parsed.data).toBeInstanceOf(Uint8Array);
    expect([...(parsed.data as Uint8Array)]).toEqual([0x38, 0xc0, 0x7e, 0x7f]);
    // Told apart from UInt8 by the element alone: the same bytes are another tensor.
    expect((parse(bytes("880b49030104000000" + "38c07e7f")) as Tensor).element).toBe(TruIdentifier.UInt8);
    expect(() => new Tensor(t.f8e5m2, [1], new Int8Array(1))).toThrow(TypeError);
  });
});

describe("TruTensor match, accepts and isFixed", () => {
  const declared = t.tensor(t.f32, [null, 768]);

  it("match is an exact structural comparison and stays symmetric", () => {
    const value = t.tensor(t.f32, [10, 768]);
    expect(declared.match(t.tensor(t.f32, [null, 768]))).toBe(true);
    expect(declared.match(value)).toBe(false);
    expect(value.match(declared)).toBe(false);
    expect(t.tensor(t.f32).match(t.tensor(t.f32))).toBe(true);
    expect(t.tensor(t.f32).match(value)).toBe(false);
    expect(value.match(t.tensor(t.f32))).toBe(false);
    expect(value.match(t.tensor(t.f64, [10, 768]))).toBe(false);
    expect(value.match(t.tensor(t.f32, [10, 768, 1]))).toBe(false);
    expect(value.match(t.f32)).toBe(false);
    expect(t.f32.match(value)).toBe(false);
    expect(t.list(t.f32).match(value)).toBe(false);
    // Like every other Tru, nullability is not part of the comparison.
    expect(value.match(value.toNullable())).toBe(true);
  });

  it("accepts a value whose element is equal and whose sizes are equal or declared free", () => {
    expect(declared.accepts(t.tensor(t.f32, [10, 768]))).toBe(true);
    expect(declared.accepts(t.tensor(t.f32, [0, 768]))).toBe(true);
    expect(declared.accepts(t.tensor(t.f32, [10, 767]))).toBe(false);
    expect(declared.accepts(t.tensor(t.f32, [768]))).toBe(false);
    expect(declared.accepts(t.tensor(t.f32, [1, 10, 768]))).toBe(false);
    expect(declared.accepts(t.tensor(t.f64, [10, 768]))).toBe(false);
    expect(declared.accepts(t.f32)).toBe(false);
    expect(declared.accepts(t.list(t.f32))).toBe(false);
  });

  it("accepts every rank when the declared rank is free", () => {
    const any = t.tensor(t.i16);
    expect(any.accepts(t.tensor(t.i16, []))).toBe(true);
    expect(any.accepts(t.tensor(t.i16, [3]))).toBe(true);
    expect(any.accepts(t.tensor(t.i16, [1, 2, 3, 4, 5, 6, 7, 8]))).toBe(true);
    expect(any.accepts(t.tensor(t.u16, [3]))).toBe(false);
  });

  it("accepts the descriptor of an actual value", () => {
    const tensor = new Tensor(t.f32, [2, 768], new Float32Array(2 * 768));
    expect(declared.accepts(tensor.descriptor)).toBe(true);
    expect(t.tensor(t.f32, [2, 768]).match(tensor.descriptor)).toBe(true);
    expect(t.tensor(t.f32, [3, 768]).accepts(tensor.descriptor)).toBe(false);
  });

  it("is fixed only with a known rank and no free size", () => {
    expect(t.tensor(t.f32, [2, 3]).isFixed).toBe(true);
    expect(t.tensor(t.f32, []).isFixed).toBe(true);
    expect(t.tensor(t.f32, [0]).isFixed).toBe(true);
    expect(t.tensor(t.f32, [null, 3]).isFixed).toBe(false);
    expect(t.tensor(t.f32).isFixed).toBe(false);
  });

  it("computes the content length without overflow", () => {
    expect(t.tensor(t.f32, [2, 3]).contentLength).toBe(24);
    expect(t.tensor(t.f64, []).contentLength).toBe(8);
    expect(t.tensor(t.f64, [5, 0, 7]).contentLength).toBe(0);
    const huge = t.tensor(t.f64, new Array<number>(8).fill(2147483647));
    expect(huge.contentLength).toBe(Number.MAX_SAFE_INTEGER);
    // 2^64 exactly: zero for a wrapping 64-bit multiply.
    expect(t.tensor(t.u8, [65536, 65536, 65536, 65536]).contentLength).toBe(Number.MAX_SAFE_INTEGER);
    // A zero size makes the tensor empty whatever the other sizes are.
    expect(t.tensor(t.u8, [2147483647, 2147483647, 2147483647, 0]).contentLength).toBe(0);
    expect(() => t.tensor(t.f32, [null]).contentLength).toThrow();
    expect(() => t.tensor(t.f32).contentLength).toThrow();
  });
});

describe("TruTensor toString", () => {
  it("prints the readable form", () => {
    expect(t.tensor(t.f32, [null, 768]).toString()).toBe("Tensor<Float32>[*,768]");
    expect(t.tensor(t.f32).toString()).toBe("Tensor<Float32>");
    expect(t.tensor(t.f32, []).toString()).toBe("Tensor<Float32>[]");
    expect(t.tensor(t.f16, [3]).toString()).toBe("Tensor<Float16>[3]");
    expect(t.tensor(t.u8, [null, 224, 224, 3]).toNullable().toString()).toBe("Tensor<UInt8>[*,224,224,3]?");
    expect(t.tensor(t.i64).toNullable().toString()).toBe("Tensor<Int64>?");
    expect(t.list(t.tensor(t.f32, [2])).toString()).toBe("TypedList<Tensor<Float32>[2]>");
  });
});

describe("type-metadata depth guard", () => {
  const depthLimited = (maximumTypeMetadataDepth: number) => ({ parser: { maximumTypeMetadataDepth } });

  it("counts a tensor as two levels: the tensor and its element", async () => {
    const data = t.tensor(t.f32, [2]).compose();
    expect(() => Tru.parseSync(data, 0, depthLimited(1))).toThrow(ParserLimitException);
    expect(Tru.parseSync(data, 0, depthLimited(2)).size).toBe(data.length);
    await expect(Tru.parseAsync(data, 0, depthLimited(1))).rejects.toThrow(ParserLimitException);

    const nested = t.list(t.tensor(t.f32, [2])).compose();
    expect(() => Tru.parseSync(nested, 0, depthLimited(2))).toThrow(ParserLimitException);
    expect(Tru.parseSync(nested, 0, depthLimited(3)).size).toBe(nested.length);
  });

  it("applies the peer's depth limit when composing a tensor value", () => {
    const tensor = new Tensor(t.f32, [1], new Float32Array(1));
    const peer = (remoteMaximumTypeMetadataDepth: number) => ({ session: { remoteMaximumTypeMetadataDepth } });
    expect(() => compose(tensor, null, peer(1))).toThrow(RemoteParserLimitException);
    expect(() => compose(tensor, null, peer(2))).not.toThrow();
  });
});
