import { describe, it, expect } from "vitest";
import { compose, parse, parseAsync } from "../../src/data/Codec.js";
import * as DC from "../../src/data/DC.js";
import { t, typedList, typedMap } from "../../src/data/descriptors.js";
import { ParserLimitException, RemoteParserLimitException } from "../../src/data/ParserGuard.js";
import { f32 } from "../../src/data/widths.js";
import { Warehouse } from "../../src/resource/Warehouse.js";

const hex = (b: Uint8Array) => DC.toHex(b);
const bytes = (h: string) => DC.fromHex(h, null);

/** Same numbers, telling -0 from 0 and treating every NaN as equal. */
function expectNumbers(actual: unknown, expected: number[]): void {
  expect(Array.isArray(actual)).toBe(true);
  const list = actual as number[];
  expect(list.length).toBe(expected.length);
  expected.forEach((value, index) => expect(Object.is(list[index], value)).toBe(true));
}

describe("packed Float32 and Float64 lists", () => {
  it("composes the raw little-endian elements with nothing between them", () => {
    // Before: 88 0c 48 0a 1a 0000003f 1a 0000803e (one TDU per element).
    expect(hex(compose(typedList(t.f32, [0.5, 0.25])))).toBe("880a" + "480a" + "0000003f0000803e");
    expect(hex(compose(typedList(t.f64, [0.5, 0.25])))).toBe(
      "8812" + "480d" + "000000000000e03f000000000000d03f",
    );
  });

  it("keeps the descriptor it always had", () => {
    expect(hex(t.list(t.f32).compose())).toBe("480a");
    expect(hex(t.list(t.f64).compose())).toBe("480d");
  });

  it("no longer narrows whole numbers to integer TDUs", () => {
    // Before: 88 06 48 0a 09 01 09 02.
    expect(hex(compose(typedList(t.f32, [1, 2])))).toBe("880a" + "480a" + "0000803f00000040");
    expect(hex(compose(typedList(t.f64, [1])))).toBe("880a" + "480d" + "000000000000f03f");
  });

  it("composes an empty list as the descriptor alone", () => {
    expect(hex(compose(typedList(t.f32, [])))).toBe("8802480a");
    expect(hex(compose(typedList(t.f64, [])))).toBe("8802480d");
    expect(parse(bytes("8802480a"))).toEqual([]);
    expect(parse(bytes("8802480d"))).toEqual([]);
  });

  it("carries NaN, both infinities and -0, which the per-element form could not", () => {
    // Before: NaN, +Infinity and -Infinity were all the single byte 04.
    const values = [NaN, Infinity, -Infinity, -0];
    const single = compose(typedList(t.f32, values));
    expect(hex(single)).toBe("8812" + "480a" + "0000c07f" + "0000807f" + "000080ff" + "00000080");
    expectNumbers(parse(single), values);

    const double = compose(typedList(t.f64, values));
    expect(hex(double)).toBe(
      "8822" +
        "480d" +
        "000000000000f87f" +
        "000000000000f07f" +
        "000000000000f0ff" +
        "0000000000000080",
    );
    expectNumbers(parse(double), values);
  });

  it("parses to the plain number[] these lists have always been", async () => {
    const composed = compose(typedList(t.f32, [0.5, -1.25, 3]));
    for (const parsed of [parse(composed), (await parseAsync(composed, 0, null, undefined, null)).value]) {
      expect(Array.isArray(parsed)).toBe(true);
      expect(parsed).not.toBeInstanceOf(Float32Array);
      expect(parsed).toEqual([0.5, -1.25, 3]);
    }
    expect(parse(compose(typedList(t.f64, [0.1, Math.PI, 1e300])))).toEqual([0.1, Math.PI, 1e300]);
  });

  it("rounds a Float32 list to single precision, as the element type says", () => {
    expect(parse(compose(typedList(t.f32, [0.1])))).toEqual([Math.fround(0.1)]);
  });

  it("copies a typed array as one block and keeps every bit pattern", () => {
    // A quiet NaN with a payload and the smallest subnormal.
    const single = new Float32Array(new Uint32Array([0x7fc12345, 0x00000001]).buffer);
    expect(hex(compose(typedList(t.f32, single)))).toBe("880a" + "480a" + "4523c17f" + "01000000");

    const double = new Float64Array(new BigUint64Array([0x7ff8000000012345n]).buffer);
    expect(hex(compose(typedList(t.f64, double)))).toBe("880a" + "480d" + "452301000000f87f");

    // A view into a larger buffer contributes only its own elements.
    const backing = new Float32Array([9, 0.5, 0.25, 9]);
    expect(hex(compose(typedList(t.f32, backing.subarray(1, 3))))).toBe(
      "880a" + "480a" + "0000003f0000803e",
    );
  });

  it("converts a typed array of the other width instead of copying its bytes", () => {
    expect(hex(compose(typedList(t.f32, new Float64Array([0.5, 0.25]))))).toBe(
      "880a" + "480a" + "0000003f0000803e",
    );
    expect(hex(compose(typedList(t.f64, new Float32Array([0.5]))))).toBe(
      "880a" + "480d" + "000000000000e03f",
    );
  });

  it("accepts the f32 width wrapper as an element", () => {
    expect(hex(compose(typedList(t.f32, [f32(0.5), 0.25])))).toBe("880a" + "480a" + "0000003f0000803e");
  });

  it("refuses an element that is not a number", () => {
    expect(() => compose(typedList(t.f32, [0.5, null]))).toThrow(TypeError);
    expect(() => compose(typedList(t.f64, ["1"]))).toThrow(TypeError);
    expect(() => compose(typedList(t.f64, [1n]))).toThrow(TypeError);
  });

  it("refuses a float typed array for any other element type", () => {
    expect(() => compose(typedList(t.i32, new Float32Array([1, 2])))).toThrow(TypeError);
    expect(() => compose(typedList(t.nullable(t.f32), new Float32Array([1, 2])))).toThrow(TypeError);
  });

  it("rejects content whose length is not a multiple of the element size", async () => {
    expect(() => parse(bytes("8809" + "480a" + "0000003f000080"))).toThrow(/not a multiple of 4/);
    expect(() => parse(bytes("8803" + "480a" + "00"))).toThrow(/not a multiple of 4/);
    expect(() => parse(bytes("880e" + "480d" + "000000000000e03f0000803f"))).toThrow(/not a multiple of 8/);
    await expect(
      parseAsync(bytes("8809" + "480a" + "0000003f000080"), 0, null, undefined, null),
    ).rejects.toThrow(/not a multiple of 4/);
  });
});

describe("float lists with a nullable element", () => {
  it("keep one TDU per element, so they can carry Null", () => {
    const composed = compose(typedList(t.nullable(t.f32), [0.5, null, 2]));
    // Descriptor 48 8a, then Float32 0.5, Null, and 2 narrowed to Int8 as before.
    expect(hex(composed)).toBe("880a" + "488a" + "1a0000003f" + "00" + "0902");
    expect(parse(composed)).toEqual([0.5, null, 2]);
  });

  it("still collapse NaN and the infinities to the Infinity token", () => {
    expect(hex(compose(typedList(t.nullable(t.f64), [NaN, -Infinity])))).toBe("8804" + "488d" + "0404");
  });
});

describe("typed maps with float keys or values", () => {
  it("pack a Float32 value block like a list's content", () => {
    const composed = compose(
      typedMap(t.string, t.f32, [
        ["a", 0.5],
        ["b", 2],
      ]),
    );
    // TypedMap<String,Float32>; keys c9 06 (two String TDUs); values c9 08 (raw).
    expect(hex(composed)).toBe(
      "8815" + "51120a" + "c906" + "490161" + "490162" + "c908" + "0000003f00000040",
    );
    expect([...(parse(composed) as Map<string, number>).entries()]).toEqual([
      ["a", 0.5],
      ["b", 2],
    ]);
  });

  it("pack a Float64 key block as well", () => {
    const composed = compose(typedMap(t.f64, t.string, [[0.5, "a"]]));
    expect(hex(composed)).toBe("8812" + "510d12" + "c908" + "000000000000e03f" + "c903" + "490161");
    expect([...(parse(composed) as Map<number, string>).entries()]).toEqual([[0.5, "a"]]);
  });

  it("keep Int32 keys in the group-varint form beside packed values", async () => {
    const composed = compose(
      typedMap(t.i32, t.f32, [
        [1, 0.5],
        [2, 2],
        [3, NaN],
      ]),
    );
    expect(hex(composed)).toBe(
      "8816" + "51090a" + "c903" + "020406" + "c90c" + "0000003f" + "00000040" + "0000c07f",
    );
    for (const parsed of [parse(composed), (await parseAsync(composed, 0, null, undefined, null)).value]) {
      const map = parsed as Map<number, number>;
      expect([...map.keys()]).toEqual([1, 2, 3]);
      expectNumbers([...map.values()], [0.5, 2, NaN]);
    }
  });

  it("compose an empty map as two empty blocks", () => {
    expect(hex(compose(typedMap(t.i32, t.f32, [])))).toBe("8805" + "51090a" + "c1" + "c1");
    expect((parse(bytes("880551090ac1c1")) as Map<number, number>).size).toBe(0);
  });

  it("keep the per-element form for a nullable float value", () => {
    const composed = compose(
      typedMap(t.i32, t.nullable(t.f32), [
        [1, 0.5],
        [2, null],
      ]),
    );
    expect(hex(composed)).toBe("880f" + "51098a" + "c902" + "0204" + "c906" + "1a0000003f" + "00");
    expect([...(parse(composed) as Map<number, number | null>).entries()]).toEqual([
      [1, 0.5],
      [2, null],
    ]);
  });

  it("reject a value block whose length is not a multiple of the element size", () => {
    expect(() =>
      parse(bytes("8814" + "51090a" + "c903" + "020406" + "c90a" + "0000003f" + "00000040" + "0000")),
    ).toThrow(/not a multiple of 4/);
  });
});

describe("float lists and the collection-items limit", () => {
  it("count against the local limit when parsed", () => {
    const warehouse = new Warehouse();
    warehouse.configuration.parser.maximumCollectionItems = 3;
    const three = compose(typedList(t.f32, [1, 2, 3]));
    const four = compose(typedList(t.f32, [1, 2, 3, 4]));
    expect(parse(three, 0, warehouse)).toEqual([1, 2, 3]);
    expect(() => parse(four, 0, warehouse)).toThrow(ParserLimitException);
    expect(() => parse(compose(typedList(t.f64, [1, 2, 3, 4])), 0, warehouse)).toThrow(
      ParserLimitException,
    );
  });

  it("count against the peer's limit when composed", () => {
    const connection = { session: { remoteMaximumCollectionItems: 3 } };
    expect(() => compose(typedList(t.f32, [1, 2, 3]), null, connection)).not.toThrow();
    expect(() => compose(typedList(t.f32, [1, 2, 3, 4]), null, connection)).toThrow(
      RemoteParserLimitException,
    );
    expect(() => compose(typedList(t.f64, new Float64Array(4)), null, connection)).toThrow(
      RemoteParserLimitException,
    );
  });
});
