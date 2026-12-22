import { describe, expect, it } from "vitest";
import { compose, parse } from "../../src/data/Codec.js";
import { t, TypedList, TypedMap, TypedTuple } from "../../src/data/descriptors.js";
import { TruTypeDef } from "../../src/data/Tru.js";
import { Float32, Int32, Int64, UInt8, UInt64, i32 } from "../../src/data/widths.js";
import { Decimal128 } from "../../src/data/Decimal128.js";
import { TduIdentifier } from "../../src/data/TduIdentifier.js";
import { DeclaredTypeError, encodeDeclared } from "../../src/resource/declaredEncoding.js";
import { DeclaredRecord, Record } from "../../src/resource/records.js";
import { Export } from "../../src/resource/decorators.js";
import { Warehouse } from "../../src/resource/Warehouse.js";
import { Resource } from "../../src/resource/Resource.js";
import { MemoryStore } from "../../src/stores/MemoryStore.js";
import { EpConnection } from "../../src/protocol/EpConnection.js";
import { EpServer } from "../../src/protocol/EpServer.js";

const member = () => "Argument `value` of `Take`";
const encode = (declared: Parameters<typeof encodeDeclared>[0], value: unknown) =>
  encodeDeclared(declared, value, member);

class Point extends Record {
  @Export(t.i32) accessor X = 0;
  @Export(t.i64) accessor Y = 0n;
  @Export(t.nullable(t.i32)) accessor Rank: number | null = null;
}

describe("encodeDeclared: numbers", () => {
  it("writes a number as the declared integer width", () => {
    expect(encode(t.i32, 5)).toEqual(new Int32(5));
    expect(encode(t.u8, 255)).toEqual(new UInt8(255));
    expect(encode(t.i64, 5)).toEqual(new Int64(5n));
    expect(encode(t.u64, 2n ** 64n - 1n)).toEqual(new UInt64(2n ** 64n - 1n));
    expect(encode(t.i32, 7n)).toEqual(new Int32(7));
    expect(encode(t.f32, 1.5)).toEqual(new Float32(1.5));
    expect(encode(t.f64, 2.7)).toBe(2.7);
  });

  it("refuses a fraction, an out-of-range value and an unsafe 64-bit number", () => {
    expect(() => encode(t.i32, 2.7)).toThrow(
      new DeclaredTypeError("Argument `value` of `Take` is declared Int32 and cannot hold 2.7: it is not an integer."),
    );
    expect(() => encode(t.i32, 2 ** 31)).toThrow(/out of the range -2147483648 to 2147483647/);
    expect(() => encode(t.u8, -1)).toThrow(/out of the range 0 to 255/);
    expect(() => encode(t.i64, 2 ** 53 + 2)).toThrow(/pass a bigint/);
    expect(() => encode(t.i64, 2n ** 63n)).toThrow(DeclaredTypeError);
    expect(() => encode(t.i32, NaN)).toThrow(/not a finite number/);
    expect(() => encode(t.i32, "5")).toThrow(/a number or a bigint is expected/);
  });

  it("keeps an explicit width wrapper and anything declared Dynamic", () => {
    const pinned = i32(3);
    expect(encode(t.i64, pinned)).toBe(pinned);
    expect(encode(t.dynamic, 2.7)).toBe(2.7);
    expect(encode(undefined, 2.7)).toBe(2.7);
  });

  it("writes a decimal and a char", () => {
    expect(encode(t.decimal, 1.25)).toEqual(Decimal128.parse("1.25"));
    expect(encode(t.char, "A")).toMatchObject({ value: 65 });
  });
});

describe("encodeDeclared: null", () => {
  it("refuses null for a non-nullable value type and takes it for a nullable one", () => {
    expect(() => encode(t.i32, null)).toThrow(/declared Int32 and cannot hold null: the type is not nullable/);
    expect(() => encode(t.bool, undefined)).toThrow(DeclaredTypeError);
    expect(encode(t.nullable(t.i32), null)).toBeNull();
    expect(encode(t.nullable(t.i32), undefined)).toBeNull();
    // A reference type is left to the node.
    expect(encode(t.string, null)).toBeNull();
  });
});

describe("encodeDeclared: lists, maps and tuples", () => {
  it("makes a typed list of an array, each element by the element type", () => {
    const list = encode(t.list(t.i32), [1, 2, 3]) as TypedList;
    expect(list).toBeInstanceOf(TypedList);
    expect(list.values).toEqual([1, 2, 3]);
    expect((encode(t.list(t.i64), [1, 2n]) as TypedList).values).toEqual([1n, 2n]);
    expect(() => encode(t.list(t.i32), [1, 2.5])).toThrow(/Element 1 of Argument `value` of `Take` is declared Int32/);
    expect(() => encode(t.list(t.i32), [1, null])).toThrow(/holds no null/);
    const nullable = encode(t.list(t.nullable(t.u8)), [1, null]) as TypedList;
    expect(nullable.values).toEqual([new UInt8(1), null]);
  });

  it("round-trips the typed list it makes", () => {
    const bytes = compose(encode(t.list(t.i32), [1, -2, 300]));
    expect(parse(bytes, 0, new Warehouse())).toEqual([1, -2, 300]);
  });

  it("makes a typed map of a Map, or of a plain object keyed by strings", () => {
    const fromObject = encode(t.map(t.string, t.i32), { a: 1, b: 2 }) as TypedMap;
    expect(fromObject).toBeInstanceOf(TypedMap);
    expect(fromObject.entries).toEqual([
      ["a", new Int32(1)],
      ["b", new Int32(2)],
    ]);
    const fromMap = encode(t.map(t.i32, t.string), new Map([[1, "x"]])) as TypedMap;
    expect(fromMap.entries).toEqual([[new Int32(1), "x"]]);
    expect(() => encode(t.map(t.string, t.i32), { a: 1.5 })).toThrow(/The value at a of/);
  });

  it("makes a tuple of an array of its length", () => {
    const tuple = encode(t.tuple(t.i32, t.string), [1, "a"]) as TypedTuple;
    expect(tuple).toBeInstanceOf(TypedTuple);
    expect(tuple.values).toEqual([new Int32(1), "a"]);
    expect(() => encode(t.tuple(t.i32, t.string), [1])).toThrow(/a tuple of 2 elements is expected, not 1/);
  });
});

describe("encodeDeclared: records", () => {
  it("makes the declared record of a plain object, fields matched by exact name", () => {
    const wh = new Warehouse();
    const declared = new TruTypeDef(false, wh.getLocalTypeDefByType(Point));
    const record = encode(declared, { X: 3, Y: 2n ** 40n }) as DeclaredRecord;
    expect(record).toBeInstanceOf(DeclaredRecord);
    const decoded = parse(compose(record, wh), 0, wh) as Point;
    expect(decoded).toBeInstanceOf(Point);
    expect(decoded.X).toBe(3);
    expect(decoded.Y).toBe(2n ** 40n);
    expect(decoded.Rank).toBeNull();
  });

  it("names a field the record does not have, and the field it may have meant", () => {
    const wh = new Warehouse();
    const declared = new TruTypeDef(false, wh.getLocalTypeDefByType(Point));
    expect(() => encode(declared, { x: 3, Y: 1 })).toThrow(
      "Argument `value` of `Take` is declared Point, which has no field `x` (fields are matched by exact name: did you mean `X`?). Its fields are `X`, `Y`, `Rank`.",
    );
    expect(() => encode(declared, { X: 1.5, Y: 1 })).toThrow(/Field `X` of Argument `value` of `Take` is declared Int32/);
    expect(() => encode(declared, { Y: 1 })).toThrow(/Field `X` .* cannot hold undefined: the type is not nullable/);
  });

  it("leaves a record instance as it is", () => {
    const wh = new Warehouse();
    const point = new Point();
    expect(encode(new TruTypeDef(false, wh.getLocalTypeDefByType(Point)), point)).toBe(point);
  });

  it("encodes a list of records element by element", () => {
    const wh = new Warehouse();
    const declared = t.list(new TruTypeDef(false, wh.getLocalTypeDefByType(Point)));
    const list = encode(declared, [{ X: 1, Y: 1 }, { X: 2, Y: 2, Rank: 5 }]) as TypedList;
    const decoded = parse(compose(list, wh), 0, wh) as Point[];
    expect(decoded.map((p) => [p.X, p.Y, p.Rank])).toEqual([
      // As on .NET, a 64-bit value is written in the fewest bytes and read back as a number.
      [1, 1, null],
      [2, 2, 5],
    ]);
  });
});

/** A node whose functions say what they received, for a client that calls them through a proxy. */
class Taker extends Resource {
  @Export(t.i32) accessor level = 0;

  @Export(t.string, [t.i32, t.i64, t.nullable(t.i32), t.list(t.i32), t.dynamic])
  take(count: unknown, total: unknown, rank: unknown, codes: unknown, anything: unknown): string {
    return JSON.stringify([count, String(total), typeof total, rank, codes, typeof anything, String(anything)]);
  }

  @Export(t.string, [t.dynamic])
  wire(value: unknown): string {
    return value === null ? "null" : `${typeof value}:${String(value)}`;
  }
}

async function startTaker() {
  const warehouse = new Warehouse();
  await warehouse.put("sys", new MemoryStore());
  const taker = await warehouse.put("sys/taker", new Taker());
  await warehouse.open();
  const server = await EpServer.listen({ allowUnauthorized: true, port: 0, warehouse });
  const client = await EpConnection.connect(`ws://127.0.0.1:${server.port}`, new Warehouse());
  const proxy = (await client.get("sys/taker")) as unknown as {
    take(...args: unknown[]): PromiseLike<string>;
    level: number;
    setProperty(name: string, value: unknown): PromiseLike<void>;
  };
  return { taker, client, proxy, close: () => (client.close(), server.close()) };
}

describe("calls encode their arguments by the declared types", () => {
  it("sends each argument as its declared type through the proxy", async () => {
    const node = await startTaker();
    try {
      const answer = JSON.parse(await node.proxy.take(3, 2n ** 40n, null, [1, 2], 2.5));
      expect(answer).toEqual([3, String(2n ** 40n), "bigint", null, [1, 2], "number", "2.5"]);
    } finally {
      node.close();
    }
  });

  it("refuses a value the declaration does not hold before sending anything", async () => {
    const node = await startTaker();
    try {
      expect(() => node.proxy.take(2.7, 1, null, [], null)).toThrow(DeclaredTypeError);
      expect(() => node.proxy.take(2.7, 1, null, [], null)).toThrow(
        "Argument `arg0` of `take` is declared Int32 and cannot hold 2.7: it is not an integer.",
      );
    } finally {
      node.close();
    }
  });
});

describe("TduIdentifier of encoded values", () => {
  it("narrows like the .NET composers do", () => {
    expect(compose(encode(t.i64, 5))[0] & 0x3f).toBe(compose(5)[0] & 0x3f);
    expect(TduIdentifier.Int8).toBeDefined();
  });
});
