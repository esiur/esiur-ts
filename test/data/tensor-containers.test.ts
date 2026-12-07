import { describe, it, expect } from "vitest";
import { compose, parse, parseAsync } from "../../src/data/Codec.js";
import * as DC from "../../src/data/DC.js";
import { t, typedList, typedMap, typedTuple } from "../../src/data/descriptors.js";
import { Tensor } from "../../src/data/Tensor.js";
import { canUseTypeOfTarget } from "../../src/data/Tru.js";
import { Export } from "../../src/resource/decorators.js";
import { Record } from "../../src/resource/records.js";
import { Warehouse } from "../../src/resource/Warehouse.js";

const hex = (b: Uint8Array) => DC.toHex(b);
const bytes = (h: string) => DC.fromHex(h, null);

/**
 * docs/tensor-type.md, "Inside other values". A container leaves out an
 * element's descriptor in two ways: TypeOfTarget (c1, here c9 with one length
 * byte) when the element has the declared type, and TypeContinuation (c0, here
 * c8) when it has the type of the previous element. For a tensor the declared
 * descriptor is the whole type only when it fixes every size.
 */

const a = new Tensor(t.f32, [2], new Float32Array([0.5, 0.25]));
const b = new Tensor(t.f32, [2], new Float32Array([1, 2]));
const three = new Tensor(t.f32, [3], new Float32Array([1, 2, 3]));

const A_DATA = "0000003f0000803e";
const B_DATA = "0000803f00000040";
const THREE_DATA = "0000803f0000004000004040";
/** `a` as a complete typed value: Typed, 15 bytes, Tensor<Float32>[2], elements. */
const A_COMPLETE = "880f" + "490a0102000000" + A_DATA;
const THREE_COMPLETE = "8813" + "490a0103000000" + THREE_DATA;

function shapes(value: unknown): number[][] {
  return (value as Tensor[]).map((tensor) => {
    expect(tensor).toBeInstanceOf(Tensor);
    return tensor.shape;
  });
}

async function parseBoth(data: Uint8Array, warehouse: unknown = null): Promise<unknown[]> {
  return [parse(data, 0, warehouse), (await parseAsync(data, 0, warehouse, undefined, null)).value];
}

describe("the rule itself", () => {
  it("lets a fixed declaration stand in for an equal value descriptor only", () => {
    expect(canUseTypeOfTarget(t.tensor(t.f32, [2]), a.descriptor)).toBe(true);
    expect(canUseTypeOfTarget(t.tensor(t.f32, [2]).toNullable(), a.descriptor)).toBe(true);
    expect(canUseTypeOfTarget(t.tensor(t.f32, [3]), a.descriptor)).toBe(false);
    expect(canUseTypeOfTarget(t.tensor(t.f32, [null]), a.descriptor)).toBe(false);
    expect(canUseTypeOfTarget(t.tensor(t.f32), a.descriptor)).toBe(false);
    expect(canUseTypeOfTarget(t.tensor(t.f64, [2]), a.descriptor)).toBe(false);
    expect(canUseTypeOfTarget(t.dynamic, a.descriptor)).toBe(false);
    expect(canUseTypeOfTarget(t.list(t.f32), a.descriptor)).toBe(false);
  });

  it("never treats a declaration with a free size as a complete type, even against itself", () => {
    const free = t.tensor(t.f32, [null]);
    expect(free.match(free)).toBe(true);
    expect(canUseTypeOfTarget(free, free)).toBe(false);
    expect(canUseTypeOfTarget(t.tensor(t.f32), t.tensor(t.f32))).toBe(false);
  });

  it("leaves every other type as it was", () => {
    expect(canUseTypeOfTarget(t.list(t.i32), t.list(t.i32))).toBe(true);
    expect(canUseTypeOfTarget(t.list(t.i32), t.list(t.i64))).toBe(false);
    expect(canUseTypeOfTarget(t.list(t.tensor(t.f32, [null])), t.list(t.tensor(t.f32, [null])))).toBe(true);
  });
});

describe("typed lists of tensors", () => {
  it("declared with any rank: complete, then continuation while the shape repeats", async () => {
    const composed = compose(typedList(t.tensor(t.f32), [a, b, three, a]));
    expect(hex(composed)).toBe(
      "8845" + "48490aff" + A_COMPLETE + ("c808" + B_DATA) + THREE_COMPLETE + A_COMPLETE,
    );
    for (const parsed of await parseBoth(composed)) expect(shapes(parsed)).toEqual([[2], [2], [3], [2]]);
  });

  it("declared with a free size: complete, then continuation", async () => {
    const composed = compose(typedList(t.tensor(t.f32, [null]), [a, b]));
    expect(hex(composed)).toBe("8823" + "48490a01ffffffff" + A_COMPLETE + ("c808" + B_DATA));
    for (const parsed of await parseBoth(composed)) {
      expect(shapes(parsed)).toEqual([[2], [2]]);
      expect([...((parsed as Tensor[])[1].data as Float32Array)]).toEqual([1, 2]);
    }
  });

  it("declared with every size fixed: TypeOfTarget, the shape comes from the declaration", async () => {
    const composed = compose(typedList(t.tensor(t.f32, [2]), [a, b]));
    expect(hex(composed)).toBe("881c" + "48490a0102000000" + ("c908" + A_DATA) + ("c908" + B_DATA));
    for (const parsed of await parseBoth(composed)) {
      expect(shapes(parsed)).toEqual([[2], [2]]);
      expect([...((parsed as Tensor[])[0].data as Float32Array)]).toEqual([0.5, 0.25]);
      expect([...((parsed as Tensor[])[1].data as Float32Array)]).toEqual([1, 2]);
    }
  });

  it("writes a value of another shape complete even under a fixed declaration", async () => {
    // The codec does not validate shapes; it only never drops one.
    const composed = compose(typedList(t.tensor(t.f32, [2]), [a, three, three, b]));
    expect(hex(composed)).toBe(
      "883f" +
        "48490a0102000000" +
        ("c908" + A_DATA) +
        THREE_COMPLETE +
        ("c80c" + THREE_DATA) +
        ("c908" + B_DATA),
    );
    for (const parsed of await parseBoth(composed)) expect(shapes(parsed)).toEqual([[2], [3], [3], [2]]);
  });

  it("composes an empty list as the descriptor alone", () => {
    expect(hex(compose(typedList(t.tensor(t.f32), [])))).toBe("880448490aff");
    expect(parse(bytes("880448490aff"))).toEqual([]);
  });

  it("carries a null element of a nullable declaration", () => {
    const composed = compose(typedList(t.tensor(t.f32, [2]).toNullable(), [a, null]));
    expect(hex(composed)).toBe("8813" + "48c90a0102000000" + ("c908" + A_DATA) + "00");
    const parsed = parse(composed) as Array<Tensor | null>;
    expect(parsed[0]?.shape).toEqual([2]);
    expect(parsed[1]).toBeNull();
  });

  it("fails to parse a TypeOfTarget tensor when the declaration fixes no shape", async () => {
    const anyRank = "880a" + "48490aff" + "c904" + "0000803f";
    const freeSize = "880e" + "48490a01ffffffff" + "c904" + "0000803f";
    for (const data of [anyRank, freeSize]) {
      expect(() => parse(bytes(data))).toThrow(/fixed/);
      await expect(parseAsync(bytes(data), 0, null, undefined, null)).rejects.toThrow(/fixed/);
    }
  });

  it("fails to parse a TypeOfTarget tensor whose content disagrees with the declared shape", () => {
    // Declared Tensor<Float32>[2] needs 8 bytes; 4 follow.
    expect(() => parse(bytes("880e" + "48490a0102000000" + "c904" + "0000803f"))).toThrow(
      /requires exactly 8/,
    );
  });
});

describe("typed maps with tensor values", () => {
  it("declared with every size fixed: TypeOfTarget inside the value block", async () => {
    const composed = compose(typedMap(t.string, t.tensor(t.f32, [2]), [["a", a]]));
    expect(hex(composed)).toBe(
      "881a" + "5112490a0102000000" + ("c903" + "490161") + ("c90a" + "c908" + A_DATA),
    );
    for (const parsed of await parseBoth(composed)) {
      const map = parsed as Map<string, Tensor>;
      expect(map.get("a")?.shape).toEqual([2]);
      expect([...(map.get("a")?.data as Float32Array)]).toEqual([0.5, 0.25]);
    }
  });

  it("declared with a free size: complete, then continuation", async () => {
    const composed = compose(
      typedMap(t.string, t.tensor(t.f32, [null]), [
        ["a", a],
        ["b", b],
        ["c", three],
      ]),
    );
    expect(hex(composed)).toBe(
      "8846" +
        "5112490a01ffffffff" +
        ("c909" + "490161" + "490162" + "490163") +
        ("c930" + A_COMPLETE + ("c808" + B_DATA) + THREE_COMPLETE),
    );
    for (const parsed of await parseBoth(composed))
      expect(shapes([...(parsed as Map<string, Tensor>).values()])).toEqual([[2], [2], [3]]);
  });
});

describe("tuples with a tensor element", () => {
  it("declared with every size fixed: TypeOfTarget", async () => {
    const composed = compose(typedTuple([t.i32, t.tensor(t.f32, [2])], [5, a]));
    expect(hex(composed)).toBe("8815" + "5009490a0102000000" + "0905" + ("c908" + A_DATA));
    for (const parsed of await parseBoth(composed)) {
      const [first, second] = parsed as [number, Tensor];
      expect(first).toBe(5);
      expect(second.shape).toEqual([2]);
      expect([...(second.data as Float32Array)]).toEqual([0.5, 0.25]);
    }
  });

  it("declared with any rank or a free size: complete", async () => {
    const anyRank = compose(typedTuple([t.i32, t.tensor(t.f32)], [5, a]));
    expect(hex(anyRank)).toBe("8818" + "5009490aff" + "0905" + A_COMPLETE);
    const freeSize = compose(typedTuple([t.tensor(t.f32, [null]), t.i32], [three, 5]));
    expect(hex(freeSize)).toBe("8820" + "50490a01ffffffff09" + THREE_COMPLETE + "0905");
    for (const parsed of await parseBoth(anyRank)) expect((parsed as [number, Tensor])[1].shape).toEqual([2]);
    for (const parsed of await parseBoth(freeSize)) expect((parsed as [Tensor, number])[0].shape).toEqual([3]);
  });

  it("never continues the previous element in a tuple", () => {
    const composed = compose(typedTuple([t.tensor(t.f32), t.tensor(t.f32)], [a, a]));
    expect(hex(composed)).toBe("8829" + "50490aff490aff" + A_COMPLETE + A_COMPLETE);
  });
});

class TensorRecord extends Record {
  @Export(t.tensor(t.f32, [2])) accessor a: Tensor | null = null;
  @Export(t.tensor(t.f32, [null])) accessor b: Tensor | null = null;
  @Export(t.tensor(t.f32)) accessor c: Tensor | null = null;
  @Export(t.tensor(t.f32, [2]).toNullable()) accessor d: Tensor | null = null;
}

describe("records with tensor fields", () => {
  it("uses TypeOfTarget for a field declared with every size fixed, complete otherwise", async () => {
    const warehouse = new Warehouse();
    const record = new TensorRecord();
    record.a = a;
    record.b = three;
    record.c = b;
    record.d = null;

    const composed = compose(record, warehouse);
    // Typed, record TypeDef 40 01, then: a as TypeOfTarget, b and c complete, d Null.
    expect(hex(composed)).toBe(
      "8833" + "4001" + ("c908" + A_DATA) + THREE_COMPLETE + ("880f" + "490a0102000000" + B_DATA) + "00",
    );

    for (const parsed of await parseBoth(composed, warehouse)) {
      const decoded = parsed as TensorRecord;
      expect(decoded).toBeInstanceOf(TensorRecord);
      expect(decoded.a?.shape).toEqual([2]);
      expect([...(decoded.a?.data as Float32Array)]).toEqual([0.5, 0.25]);
      expect(decoded.b?.shape).toEqual([3]);
      expect(decoded.c?.shape).toEqual([2]);
      expect([...(decoded.c?.data as Float32Array)]).toEqual([1, 2]);
      expect(decoded.d).toBeNull();
    }
  });

  it("writes a value of another shape complete under a fixed declaration", async () => {
    const warehouse = new Warehouse();
    const record = new TensorRecord();
    record.a = three; // declared [2]
    record.d = a; // declared [2], nullable

    const composed = compose(record, warehouse);
    expect(hex(composed)).toBe("8823" + "4001" + THREE_COMPLETE + "00" + "00" + ("c908" + A_DATA));
    for (const parsed of await parseBoth(composed, warehouse)) {
      const decoded = parsed as TensorRecord;
      expect(decoded.a?.shape).toEqual([3]);
      expect(decoded.d?.shape).toEqual([2]);
    }
  });
});
