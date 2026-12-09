import { describe, expect, it } from "vitest";
import { compose, parse, parseAsync, parseStateAsync } from "../../src/data/Codec.js";
import * as DC from "../../src/data/DC.js";
import { t, typedList, typedMap, typedTuple } from "../../src/data/descriptors.js";
import { ParserLimitException, RemoteParserLimitException } from "../../src/data/ParserGuard.js";
import { RAGGED, RaggedListError, RaggedTensor } from "../../src/data/index.js";
import { Tensor } from "../../src/data/Tensor.js";
import { TensorHead } from "../../src/data/TensorHead.js";
import {
  TensorDeclarationError,
  castContained,
  castToDeclared,
  declaredMember,
  describeTensorMismatch,
} from "../../src/data/TensorCast.js";
import { TensorRegion } from "../../src/data/TensorRegion.js";
import { Tru, TruRagged, TruTensor, canUseTypeOfTarget } from "../../src/data/Tru.js";
import { TruIdentifier } from "../../src/data/TruIdentifier.js";
import { TypeDefKind } from "../../src/data/types/ITypeDef.js";
import { computeTypeDefSignature } from "../../src/protocol/typeDefSigning.js";
import { castArguments } from "../../src/resource/declaredValues.js";
import { Export } from "../../src/resource/decorators.js";
import { QuantizedTensor } from "../../src/resource/QuantizedTensor.js";
import { Record } from "../../src/resource/records.js";
import { Resource } from "../../src/resource/Resource.js";
import { ArgumentTemplate, FunctionTemplate } from "../../src/resource/template.js";
import { Warehouse } from "../../src/resource/Warehouse.js";

const hex = (data: Uint8Array): string => DC.toHex(data);
const bytes = (text: string): Uint8Array => DC.fromHex(text, null);

/** `Ragged<Int32>[2,~]` holding `[1, 2, 3]` and `[4]`: the first example of docs/tensor-ragged.md. */
const DOC_INT32 =
  "8827" + "4a090202000000feffffff" + "000000000300000004000000" + "01000000020000000300000004000000";

const int32Rows = (): RaggedTensor =>
  new RaggedTensor(t.i32, [2, RAGGED], [[0, 3, 4]], new Tensor(t.i32, [4], Int32Array.of(1, 2, 3, 4)));

/** The message of what `run` throws. */
function thrown(run: () => unknown): string {
  try {
    run();
  } catch (error) {
    return (error as Error).message;
  }
  throw new Error("Nothing was thrown.");
}

async function parseBoth(data: Uint8Array, warehouse: unknown = null): Promise<unknown[]> {
  return [parse(data, 0, warehouse), (await parseAsync(data, 0, warehouse, undefined, null)).value];
}

describe("the ragged descriptor (TRU 0x4A)", () => {
  it("is written and printed as the document gives it", () => {
    const declared = t.ragged(t.i32, [null, RAGGED, 768]);
    expect(declared).toBeInstanceOf(TruRagged);
    expect(declared.identifier).toBe(TruIdentifier.Ragged);
    expect(TruIdentifier.Ragged).toBe(0x4a);
    expect(hex(declared.compose())).toBe("4a0903fffffffffeffffff00030000");
    expect(declared.toString()).toBe("Ragged<Int32>[*,~,768]");
    expect(hex(declared.toNullable().compose())).toBe("ca0903fffffffffeffffff00030000");
    expect(declared.toNullable().toString()).toBe("Ragged<Int32>[*,~,768]?");
    expect(declared.isFixed).toBe(false);
    expect(declared.raggedDimensions).toEqual([1]);
    expect(t.ragged(t.i32, [2, RAGGED]).isFixed).toBe(true);
  });

  it("has a free rank, 0xFF, with no sizes after it", async () => {
    const any = t.ragged(t.f32);
    expect(any.rank).toBeNull();
    expect(any.toString()).toBe("Ragged<Float32>");
    expect(hex(any.compose())).toBe("4a0aff");
    for (const parsed of [Tru.parseSync(bytes("4a0aff"), 0), await Tru.parseAsync(bytes("4a0aff"), 0)]) {
      expect(parsed.size).toBe(3);
      expect(parsed.value).toBeInstanceOf(TruRagged);
      expect((parsed.value as TruRagged).rank).toBeNull();
    }
    // A free rank accepts every ragged value of the element and nothing else.
    expect(any.accepts(t.ragged(t.f32, [3, RAGGED, RAGGED, 4]))).toBe(true);
    expect(any.accepts(t.ragged(t.i32, [3, RAGGED]))).toBe(false);
    expect(any.accepts(t.tensor(t.f32, [3, 4]))).toBe(false);
  });

  it("parses back, after a header and before other bytes", () => {
    const data = bytes("ff" + "ca0d04" + "01000000" + "feffffff" + "fdffffff" + "feffffff" + "ee");
    const parsed = Tru.parseSync(data, 1);
    expect(parsed.size).toBe(19);
    expect(parsed.value.toString()).toBe("Ragged<Float64>[1,~,4294967293,~]?");
  });

  it("refuses a structure that is no ragged tensor when it is built", () => {
    expect(thrown(() => t.ragged(t.i32, [RAGGED]))).toBe("Ragged tensor rank 1 is outside 2 to 8.");
    expect(thrown(() => t.ragged(t.i32, new Array(9).fill(RAGGED)))).toBe("Ragged tensor rank 9 is outside 2 to 8.");
    expect(thrown(() => t.ragged(t.i32, [RAGGED, 2]))).toBe("Dimension 0 of a ragged tensor cannot be ragged.");
    expect(thrown(() => t.ragged(t.i32, [null, 2]))).toBe("A ragged tensor has at least one ragged dimension.");
    expect(() => t.ragged(t.i32, [0xfffffffe, RAGGED])).toThrow(/Invalid ragged tensor size/);
    expect(() => t.ragged(t.i32, [0xfffffffd, RAGGED])).not.toThrow();
    expect(() => t.ragged(t.string, [null, RAGGED])).toThrow(/not a tensor element type/);
    expect(() => t.ragged(t.i32.toNullable(), [null, RAGGED])).toThrow("A tensor element type cannot be nullable.");
  });

  it("accepts a value when every dimension is ragged in both or in neither and every size is free or equal", () => {
    const declared = t.ragged(t.f32, [null, RAGGED, 768]);
    expect(declared.accepts(t.ragged(t.f32, [2, RAGGED, 768]))).toBe(true);
    expect(declared.accepts(t.ragged(t.f32, [2, RAGGED, 512]))).toBe(false);
    expect(declared.accepts(t.ragged(t.f32, [2, 768, RAGGED]))).toBe(false);
    expect(declared.accepts(t.ragged(t.f32, [2, RAGGED]))).toBe(false);
    expect(declared.accepts(t.ragged(t.i32, [2, RAGGED, 768]))).toBe(false);
    // A free size is not a ragged one.
    expect(t.ragged(t.f32, [null, RAGGED, null]).accepts(t.ragged(t.f32, [2, RAGGED, RAGGED]))).toBe(false);
    // A tensor declaration accepts no ragged value, and the other way round.
    expect(t.tensor(t.f32).accepts(t.ragged(t.f32, [2, RAGGED]))).toBe(false);
    expect(declared.accepts(t.tensor(t.f32, [2, 3, 768]))).toBe(false);
    // Match is the exact structural comparison.
    expect(declared.match(t.ragged(t.f32, [null, RAGGED, 768]).toNullable())).toBe(true);
    expect(declared.match(t.ragged(t.f32, [2, RAGGED, 768]))).toBe(false);
  });

  it("counts two levels against the type metadata depth", () => {
    const warehouse = new Warehouse();
    warehouse.configuration.parser.maximumTypeMetadataDepth = 1;
    expect(() => Tru.parseSync(bytes("4a09ff"), 0, warehouse)).toThrow(ParserLimitException);
    warehouse.configuration.parser.maximumTypeMetadataDepth = 2;
    expect(Tru.parseSync(bytes("4a09ff"), 0, warehouse).value).toBeInstanceOf(TruRagged);
  });

  it("is part of the TypeDef signature: element, sizes and which dimension is ragged", () => {
    const probe = (type: Tru) => {
      class RaggedProbe extends Resource {
        @Export(type) accessor tokens: unknown = null;
      }
      return RaggedProbe;
    };
    const warehouse = new Warehouse();
    const signature = (type: Tru) => computeTypeDefSignature(TypeDefKind.Resource, warehouse.getTypeDef(probe(type)), warehouse);
    const base = signature(t.ragged(t.i32, [null, RAGGED, 768]));
    expect(signature(t.ragged(t.i32, [null, RAGGED, 768]))).toBe(base);
    expect(signature(t.ragged(t.i64, [null, RAGGED, 768]))).not.toBe(base);
    expect(signature(t.ragged(t.i32, [null, RAGGED, 512]))).not.toBe(base);
    expect(signature(t.ragged(t.i32, [null, 768, RAGGED]))).not.toBe(base);
    expect(signature(t.tensor(t.i32, [null, null, 768]))).not.toBe(base);
  });

  it("stands in for a value as TypeOfTarget only when it fixes every size that is not ragged", () => {
    const value = t.ragged(t.i32, [2, RAGGED]);
    expect(canUseTypeOfTarget(t.ragged(t.i32, [2, RAGGED]), value)).toBe(true);
    expect(canUseTypeOfTarget(t.ragged(t.i32, [null, RAGGED]), value)).toBe(false);
    expect(canUseTypeOfTarget(t.ragged(t.i32), value)).toBe(false);
    expect(canUseTypeOfTarget(t.ragged(t.i32, [3, RAGGED]), value)).toBe(false);
    expect(canUseTypeOfTarget(t.tensor(t.i32, [2, 2]), value)).toBe(false);
    expect(canUseTypeOfTarget(t.dynamic, value)).toBe(false);
  });
});

describe("the ragged value", () => {
  it("composes to the bytes of the document and parses back", async () => {
    const value = int32Rows();
    expect(hex(compose(value))).toBe(DOC_INT32);
    expect(value.toString()).toBe("Ragged<Int32>[2,~]");
    expect(value.rowCount).toBe(2);
    expect(value.offsetBytes).toBe(12);
    expect(value.contentLength).toBe(28);
    for (const read of await parseBoth(bytes(DOC_INT32))) {
      expect(read).toBeInstanceOf(RaggedTensor);
      const ragged = read as RaggedTensor;
      expect(ragged.shape).toEqual([2, RAGGED]);
      expect(Array.from(ragged.offsets[0])).toEqual([0, 3, 4]);
      expect(ragged.values.shape).toEqual([4]);
      expect(Array.from(ragged.values.data as Int32Array)).toEqual([1, 2, 3, 4]);
    }
  });

  it("checks its parts when it is built", () => {
    const values = new Tensor(t.i32, [4], Int32Array.of(1, 2, 3, 4));
    expect(thrown(() => new RaggedTensor(t.i32, [2, RAGGED], [[0, 4]], values))).toBe(
      "Ragged<Int32>[2,~] needs 3 offsets for dimension 1; 2 are given.",
    );
    expect(thrown(() => new RaggedTensor(t.i32, [2, RAGGED], [[1, 3, 4]], values))).toBe(
      "Offsets of dimension 1 start at 1, not 0.",
    );
    expect(thrown(() => new RaggedTensor(t.i32, [3, RAGGED], [[0, 3, 2, 4]], values))).toBe(
      "Offsets of dimension 1 decrease at entry 2: 2 after 3.",
    );
    expect(thrown(() => new RaggedTensor(t.i32, [2, RAGGED], [[0, 3, 5]], values))).toBe(
      "Ragged<Int32>[2,~] with these offsets has the values Tensor<Int32>[5]; received Tensor<Int32>[4].",
    );
    expect(thrown(() => new RaggedTensor(t.i32, [2, RAGGED], [], values))).toBe(
      "Ragged<Int32>[2,~] has 1 ragged dimensions; 0 offset lists are given.",
    );
    expect(() => new RaggedTensor(t.f32, [2, RAGGED], [[0, 3, 4]], values)).toThrow(/received Tensor<Int32>\[4\]/);
    expect(() => new RaggedTensor(t.i32, [2, RAGGED], [[0, 3, 4.5]], values)).toThrow(/not an unsigned 32-bit integer/);
  });

  it("has edge cases that are values all the same: an empty batch, empty rows, all rows empty", async () => {
    const empty = RaggedTensor.fromBytes(t.i32, [0, RAGGED], [[0]], new Uint8Array(0));
    expect(hex(compose(empty))).toBe("880f4a090200000000feffffff00000000");
    const emptyRow = RaggedTensor.fromBytes(t.i32, [3, RAGGED], [[0, 2, 2, 3]], bytes("010000000200000003000000"));
    const allEmpty = RaggedTensor.fromBytes(t.i32, [3, RAGGED], [[0, 0, 0, 0]], new Uint8Array(0));
    for (const value of [empty, emptyRow, allEmpty])
      for (const read of await parseBoth(compose(value))) {
        expect(hex(compose(read))).toBe(hex(compose(value)));
        expect((read as RaggedTensor).toString()).toBe(value.toString());
      }
    // A value without elements is never a head: its content is its offsets, and it is read as the value.
    const read = parse(compose(allEmpty)) as RaggedTensor;
    expect(read.values.shape).toEqual([0]);
    expect(Array.from(read.offsets[0])).toEqual([0, 0, 0, 0]);
    expect(emptyRow.rows(1, 1).values.shape).toEqual([0]);
  });

  it("nests: offsets of offsets, and uniform dimensions anywhere after the first", async () => {
    // Two documents: the sentences [1, 2], [3], and the one sentence [4, 5, 6].
    const documents = RaggedTensor.fromBytes(
      t.i32,
      [2, RAGGED, RAGGED],
      [[0, 2, 3], [0, 2, 3, 6]],
      bytes("010000000200000003000000040000000500000006000000"),
    );
    expect(hex(compose(documents)).slice(0, 4)).toBe("8843");
    expect(documents.values.shape).toEqual([6]);
    const [read] = await parseBoth(compose(documents));
    expect((read as RaggedTensor).offsets.map((list) => Array.from(list))).toEqual([[0, 2, 3], [0, 2, 3, 6]]);
    // The rows of dimension 0 are one run of the values tensor, whatever the nesting.
    const second = documents.rows(1, 1);
    expect(second.toString()).toBe("Ragged<Int32>[1,~,~]");
    expect(second.offsets.map((list) => Array.from(list))).toEqual([[0, 1], [0, 3]]);
    expect(Array.from(second.values.data as Int32Array)).toEqual([4, 5, 6]);

    // [*, ~, 4, ~]: a uniform dimension between two ragged ones.
    const mixed = RaggedTensor.fromBytes(
      t.i32,
      [2, RAGGED, 4, RAGGED],
      [[0, 1, 2], [0, 1, 1, 3, 4, 4, 4, 5, 8]],
      bytes("0100000002000000030000000400000005000000060000000700000008000000"),
    );
    expect(mixed.values.shape).toEqual([8]);
    expect(hex(compose(parse(compose(mixed)) as RaggedTensor))).toBe(hex(compose(mixed)));
    expect(Array.from(mixed.rows(1, 1).values.data as Int32Array)).toEqual([5, 6, 7, 8]);

    // A uniform dimension after the last ragged one is a size of the values tensor.
    const tokens = RaggedTensor.fromBytes(t.f32, [2, RAGGED, 2], [[0, 2, 3]], new Uint8Array(24));
    expect(tokens.values.shape).toEqual([3, 2]);
  });

  it("is read with its 8-byte elements aligned when the number of offsets is odd", async () => {
    for (const element of [t.f64, t.i64, t.u64]) {
      // Three offset entries: on the wire the elements start at byte 12 of the content.
      const value = RaggedTensor.fromBytes(element, [2, RAGGED], [[0, 1, 3]], bytes("01".repeat(24)));
      for (const read of [...(await parseBoth(compose(value))), RaggedTensor.parse(compose(value))]) {
        const values = (read as RaggedTensor).values;
        expect(values.data.byteOffset % 8).toBe(0);
        expect(values.data.length).toBe(3);
        expect(hex(values.toBytes())).toBe("01".repeat(24));
      }
    }
    // Inside a list too, where the TDU starts anywhere.
    const value = RaggedTensor.fromBytes(t.f64, [1, RAGGED], [[0, 1]], bytes("000000000000f03f"));
    const list = parse(compose([1, value])) as unknown[];
    expect(((list[1] as RaggedTensor).values.data as Float64Array)[0]).toBe(1);
  });

  it("keeps every bit pattern and normalizes Bool bytes", () => {
    const nan = RaggedTensor.fromBytes(t.f32, [1, RAGGED], [[0, 2]], bytes("0100c07f00000080"));
    expect(hex((parse(compose(nan)) as RaggedTensor).values.toBytes())).toBe("0100c07f00000080");
    const bools = parse(bytes("881a" + "4a020202000000feffffff" + "000000000100000003000000" + "000207"));
    expect(Array.from((bools as RaggedTensor).values.data as Uint8Array)).toEqual([0, 1, 1]);
  });

  it("is checked against the allocation limit with its content length, before anything is read", async () => {
    const warehouse = new Warehouse();
    warehouse.configuration.parser.maximumAllocationSize = 27;
    await expect(parseAsync(bytes(DOC_INT32), 0, warehouse, undefined, null)).rejects.toThrow(ParserLimitException);
    expect(() => parse(bytes(DOC_INT32), 0, warehouse)).toThrow(ParserLimitException);
    warehouse.configuration.parser.maximumAllocationSize = 28;
    expect(parse(bytes(DOC_INT32), 0, warehouse)).toBeInstanceOf(RaggedTensor);
    // A free size is refused before the limit (rule 1), the offsets after it (rule 3).
    warehouse.configuration.parser.maximumAllocationSize = 3;
    expect(() => parse(bytes("880f4a0902fffffffffeffffff00000000"), 0, warehouse)).toThrow(/needs a descriptor with a fixed rank/);
    // One object: the collection-items limit does not count its offsets or elements.
    warehouse.configuration.parser.maximumAllocationSize = 0;
    warehouse.configuration.parser.maximumCollectionItems = 2;
    expect(parse(bytes(DOC_INT32), 0, warehouse)).toBeInstanceOf(RaggedTensor);
    // A composer checks the peer's allocation limit with the content length.
    const connection = { session: { remoteMaximumAllocationSize: 27 } };
    expect(() => compose(int32Rows(), null, connection)).toThrow(RemoteParserLimitException);
  });

  it("checks a ragged head's content length against the allocation limit before its offsets are read", async () => {
    // The head of DOC_INT32: its 12 bytes of offsets and nothing else.
    const head = bytes("8817" + "4a090202000000feffffff" + "000000000300000004000000");
    const warehouse = new Warehouse();
    warehouse.configuration.parser.maximumAllocationSize = 11;
    await expect(parseStateAsync(head, 0, warehouse, undefined, null)).rejects.toThrow(
      "Decoded ragged tensor head allocation of 12 bytes exceeds the 11-byte limit.",
    );
    await expect(parseStateAsync(head, 0, warehouse, undefined, null)).rejects.toThrow(ParserLimitException);
    // A whole value where a head may be is checked by the same rule.
    await expect(parseStateAsync(bytes(DOC_INT32), 0, warehouse, undefined, null)).rejects.toThrow(ParserLimitException);
    warehouse.configuration.parser.maximumAllocationSize = 12;
    const read = (await parseStateAsync(head, 0, warehouse, undefined, null)).value as TensorHead;
    expect(read).toBeInstanceOf(TensorHead);
    expect(Array.from(read.ragged!.offsets[0])).toEqual([0, 3, 4]);
  });

  it("saturates every count, and prints the saturated value", () => {
    expect(() => parse(bytes("8817" + "4a0904" + "fdffffff".repeat(3) + "feffffff" + "00000000"))).toThrow(
      "Ragged<Int32>[4294967293,4294967293,4294967293,~] needs 18446744073709551615 offsets for dimension 3; 1 fit in the rest of the content.",
    );
  });

  it("is stored as its composed bytes, and nothing else is a stored ragged tensor", () => {
    const stored = int32Rows().compose();
    expect(hex(stored)).toBe(DOC_INT32);
    expect(hex(RaggedTensor.parse(stored).compose())).toBe(DOC_INT32);
    const refused = "The bytes are not a stored ragged tensor.";
    expect(() => RaggedTensor.parse(new Uint8Array(0))).toThrow(refused);
    expect(() => RaggedTensor.parse(compose(new Tensor(t.i32, [2], Int32Array.of(1, 2))))).toThrow(refused);
    expect(() => RaggedTensor.parse(stored.subarray(0, stored.length - 1))).toThrow(refused);
    const twice = new Uint8Array(stored.length * 2);
    twice.set(stored);
    twice.set(stored, stored.length);
    expect(() => RaggedTensor.parse(twice)).toThrow(refused);
    // Tensor.parse keeps refusing a ragged value.
    expect(() => Tensor.parse(stored)).toThrow("The bytes are not a stored tensor.");
  });

  it("copies and assigns regions of its values tensor, and names both in a refusal", () => {
    const value = int32Rows();
    expect(Array.from(value.copyRegion([1], [2]).data as Int32Array)).toEqual([2, 3]);
    expect(thrown(() => value.copyRegion([3], [2]))).toBe(
      "Ragged<Int32>[2,~] with values Tensor<Int32>[4] has no region of size [2] at offset [3].",
    );
    value.assignRegion(new TensorRegion([2], new Tensor(t.i32, [2], Int32Array.of(30, 40))));
    expect(Array.from(value.values.data as Int32Array)).toEqual([1, 2, 30, 40]);
    expect(Array.from(value.offsets[0])).toEqual([0, 3, 4]);
    expect(() => value.assignRegion(new TensorRegion([0], new Tensor(t.f32, [1], Float32Array.of(1))))).toThrow(
      /Ragged<Int32>\[2,~\] with values Tensor<Int32>\[4\] cannot take a region of Float32/,
    );
    expect(() => value.assignRegion(new TensorRegion([3], new Tensor(t.i32, [2], Int32Array.of(1, 2))))).toThrow(
      "Ragged<Int32>[2,~] with values Tensor<Int32>[4] has no region of size [2] at offset [3].",
    );
  });

  it("gives rows as a value of their own, rebased", () => {
    const value = int32Rows();
    const second = value.rows(1, 1);
    expect(second.toString()).toBe("Ragged<Int32>[1,~]");
    expect(Array.from(second.offsets[0])).toEqual([0, 1]);
    expect(Array.from(second.values.data as Int32Array)).toEqual([4]);
    expect(value.rows(2, 0).toString()).toBe("Ragged<Int32>[0,~]");
    expect(() => value.rows(1, 2)).toThrow(RangeError);
  });
});

class RaggedRecord extends Record {
  @Export(t.ragged(t.i32, [2, RAGGED])) accessor fixed: RaggedTensor | null = null;
  @Export(t.ragged(t.i32, [null, RAGGED])) accessor free: RaggedTensor | null = null;
  @Export(t.dynamic) accessor any: unknown = null;
}

describe("ragged values inside other values", () => {
  const content = "000000000300000004000000" + "01000000020000000300000004000000";

  it("uses TypeOfTarget under a declaration with every size fixed, and continues equal descriptors", async () => {
    // TypedList<Ragged<Int32>[2,~]>: each item is TypeOfTarget, its content only.
    const fixed = compose(typedList(t.ragged(t.i32, [2, RAGGED]), [int32Rows(), int32Rows()]));
    expect(hex(fixed)).toBe("8848" + "484a090202000000feffffff" + ("c91c" + content).repeat(2));
    // TypedList<Ragged<Int32>[*,~]>: the first complete, the next a continuation of it.
    const free = compose(typedList(t.ragged(t.i32, [null, RAGGED]), [int32Rows(), int32Rows()]));
    expect(hex(free)).toBe("8853" + "484a0902fffffffffeffffff" + DOC_INT32 + "c81c" + content);
    for (const data of [fixed, free])
      for (const read of await parseBoth(data)) {
        expect(read).toHaveLength(2);
        for (const item of read as RaggedTensor[]) expect(hex(compose(item))).toBe(DOC_INT32);
      }
  });

  it("travels as a record field, a tuple element, a map value and a list item", async () => {
    const warehouse = new Warehouse();
    const record = new RaggedRecord();
    record.fixed = int32Rows();
    record.free = int32Rows();
    record.any = int32Rows();
    const composed = compose(record, warehouse);
    expect(hex(composed)).toContain("c91c" + content);
    for (const read of await parseBoth(composed, warehouse)) {
      const decoded = read as RaggedRecord;
      expect(decoded).toBeInstanceOf(RaggedRecord);
      for (const field of [decoded.fixed, decoded.free, decoded.any]) expect(hex(compose(field))).toBe(DOC_INT32);
    }

    const tuple = compose(typedTuple([t.i32, t.ragged(t.i32, [2, RAGGED])], [5, int32Rows()]));
    const map = compose(typedMap(t.string, t.ragged(t.i32), [["a", int32Rows()]]));
    const list = compose([int32Rows(), "x"]);
    for (const data of [tuple, map, list])
      for (const read of await parseBoth(data)) {
        const items = read instanceof Map ? [...read.values()] : (read as unknown[]);
        expect(items.some((item) => item instanceof RaggedTensor && hex(compose(item)) === DOC_INT32)).toBe(true);
      }
  });

  it("turns lists into ragged values inside a container declared ragged (rule 2r)", async () => {
    const composed = compose(typedList(t.ragged(t.i32, [null, RAGGED]), [[[1, 2, 3], [4]]]));
    const [read] = await parseBoth(composed);
    expect(hex(compose((read as unknown[])[0]))).toBe(DOC_INT32);
    // Inside another value only the element is judged, as for a tensor.
    expect(castContained(t.ragged(t.i32, [3, RAGGED]), int32Rows(), () => "Element 0")).toBeInstanceOf(RaggedTensor);
    expect(() => castContained(t.ragged(t.f32, [null, RAGGED]), int32Rows(), () => "Element 0")).toThrow(
      "Element 0 is declared Ragged<Float32>[*,~] and cannot hold Ragged<Int32>[2,~].",
    );
  });

  it("is refused as Values of a QuantizedTensor by rule 1, named by its descriptor", () => {
    const record = new QuantizedTensor({
      Scale: new Tensor(t.f32, [], Float32Array.of(1)),
      Values: RaggedTensor.fromBytes(t.i8, [2, RAGGED], [[0, 1, 3]], bytes("01fe03")) as unknown as Tensor,
    });
    expect(() => record.validate()).toThrow(
      "QuantizedTensor `Values` must be a tensor of a quantized element type, not Ragged<Int8>[2,~].",
    );
    const read = parse(compose(record)) as QuantizedTensor;
    expect(read.Values).toBeInstanceOf(RaggedTensor);
    expect(() => read.validate()).toThrow("not Ragged<Int8>[2,~].");
  });
});

describe("casting and shape validation", () => {
  const ids = (): string => declaredMember.argument("ids", "Embed");

  it("builds the ragged value from a list of lists (rule 2r), on both sides", () => {
    for (const receive of [false, true]) {
      const value = castToDeclared(t.ragged(t.i32, [null, RAGGED]), [[101, 7592, 102], [101, 102]], ids, receive);
      expect(value).toBeInstanceOf(RaggedTensor);
      expect((value as RaggedTensor).toString()).toBe("Ragged<Int32>[2,~]");
      expect(Array.from((value as RaggedTensor).offsets[0])).toEqual([0, 3, 5]);
    }
  });

  it("takes tensors of the remaining dimensions as items", () => {
    const rows = [new Tensor(t.f32, [2, 2], Float32Array.of(1, 2, 3, 4)), new Tensor(t.f32, [1, 2], Float32Array.of(5, 6))];
    const value = castToDeclared(t.ragged(t.f32, [null, RAGGED, 2]), rows, ids) as RaggedTensor;
    expect(value.toString()).toBe("Ragged<Float32>[2,~,2]");
    expect(Array.from(value.values.data as Float32Array)).toEqual([1, 2, 3, 4, 5, 6]);
    // A free uniform size from the first tensor; a tensor of another shape is named.
    expect((castToDeclared(t.ragged(t.f32, [null, RAGGED, null]), rows, ids) as RaggedTensor).toString()).toBe(
      "Ragged<Float32>[2,~,2]",
    );
    expect(thrown(() => castToDeclared(t.ragged(t.f32, [null, RAGGED, 3]), rows, ids))).toBe(
      "Argument `ids` of `Embed` is declared Ragged<Float32>[*,~,3] and cannot hold this array: " +
        "item [0] is Tensor<Float32>[2,2] where Tensor<Float32>[*,3] is needed.",
    );
    expect(thrown(() => castToDeclared(t.ragged(t.i32, [null, RAGGED, 2]), rows, ids))).toMatch(
      /item \[0\] is Tensor<Float32>\[2,2\] where Tensor<Int32>\[\*,2\] is needed/,
    );
    // A tensor cannot hold a ragged dimension after its first.
    expect(thrown(() => castToDeclared(t.ragged(t.f32, [null, RAGGED, RAGGED]), rows, ids))).toMatch(/item \[0\] is not a list/);
  });

  it("gives the reasons of rule 2r", () => {
    const reason = (declared: TruRagged, value: unknown) => {
      try {
        RaggedTensor.fromList(declared, value);
      } catch (error) {
        expect(error).toBeInstanceOf(RaggedListError);
        return (error as Error).message;
      }
      return null;
    };
    const rows = t.ragged(t.i32, [null, RAGGED]);
    expect(reason(rows, [[1, 2], null])).toBe("item [1] is null");
    expect(reason(rows, [[1, null]])).toBe("item [0,1] is null");
    expect(reason(rows, [[1, 2], 3])).toBe("item [1] is not a list");
    expect(reason(rows, [[1, 2, 1.5]])).toBe("item [0,2] does not convert to Int32");
    expect(reason(rows, [[1, [2]]])).toBe("item [0,1] does not convert to Int32");
    expect(reason(rows, [[2 ** 31]])).toBe("item [0,0] does not convert to Int32");
    expect(reason(t.ragged(t.i32, [null, RAGGED, 2]), [[[1, 2], [3, 4]], [[5, 6, 7]]])).toBe(
      "item [1,0] has 3 entries where dimension 2 is 2",
    );
    expect(reason(t.ragged(t.f32, [null, RAGGED, null]), [[], []])).toBe("dimension 2 has no item to take its size from");
    // A uniform dimension before the ragged one.
    expect(reason(t.ragged(t.i32, [null, 2, RAGGED]), [[[1], [2, 3]], [[4]]])).toBe(
      "item [1] has 1 entries where dimension 1 is 2",
    );
    // No free uniform dimension: an empty list is the empty batch.
    expect(reason(rows, [])).toBeNull();
    expect(RaggedTensor.fromList(t.ragged(t.f32, [null, RAGGED, 768]), []).toString()).toBe("Ragged<Float32>[0,~,768]");
    // FP8 narrows by the default rule.
    const fp8 = RaggedTensor.fromList(t.ragged(t.f8e4m3, [null, RAGGED]), [[1, 465]]);
    expect(Array.from(fp8.values.data as Uint8Array)).toEqual([0x38, 0x7f]);
    // A typed array is a row when it holds the element type, as rule 2 takes one, its elements
    // as they are; raw data and an array of another type are not lists of numbers.
    expect(reason(rows, [Uint8Array.of(1, 2)])).toBe("item [0] does not convert to Int32");
    expect(reason(rows, [[1], Float32Array.of(1, 2)])).toBe("item [1] does not convert to Int32");
    expect(reason(rows, [[1], Int32Array.of(1, 2)])).toBeNull();
    const typed = RaggedTensor.fromList(rows, [Int32Array.of(1, 2), [3]]);
    expect(Array.from(typed.offsets[0])).toEqual([0, 2, 3]);
    expect(Array.from(typed.values.data as Int32Array)).toEqual([1, 2, 3]);
    const fp8Bits = RaggedTensor.fromList(t.ragged(t.f8e4m3, [null, RAGGED]), [Uint8Array.of(0x38, 0x7f)]);
    expect(Array.from(fp8Bits.values.data as Uint8Array)).toEqual([0x38, 0x7f]);
  });

  it("refuses a dense tensor for a ragged declaration and a ragged value for a tensor declaration", () => {
    const dense = new Tensor(t.i32, [2, 3], Int32Array.of(1, 2, 3, 4, 5, 6));
    for (const receive of [false, true]) {
      expect(thrown(() => castToDeclared(t.ragged(t.i32, [null, RAGGED]), dense, ids, receive))).toBe(
        "Argument `ids` of `Embed` is declared Ragged<Int32>[*,~] and cannot hold Tensor<Int32>[2,3].",
      );
      expect(thrown(() => castToDeclared(t.tensor(t.i32), int32Rows(), ids, receive))).toBe(
        "Argument `ids` of `Embed` is declared Tensor<Int32> and cannot hold Ragged<Int32>[2,~].",
      );
    }
    expect(describeTensorMismatch(t.ragged(t.i32, [null, RAGGED]), dense)).toBe(
      "is declared Ragged<Int32>[*,~] and cannot hold Tensor<Int32>[2,3].",
    );
    expect(describeTensorMismatch(t.ragged(t.i32, [null, RAGGED]).toNullable(), int32Rows())).toBeNull();
  });

  it("refuses a ragged value for a declared list", () => {
    for (const declared of [t.list(t.list(t.i32)), t.list(t.i32)])
      for (const receive of [false, true])
        expect(thrown(() => castToDeclared(declared, int32Rows(), ids, receive))).toBe(
          `Argument \`ids\` of \`Embed\` is declared ${declared.toString()} and cannot hold Ragged<Int32>[2,~]: ` +
            "a ragged value converts to no list.",
        );
  });

  it("checks the declared shape at the member boundary, a list as the value it becomes", () => {
    const embed = new FunctionTemplate("Embed", 0, t.ragged(t.f32, [null, RAGGED, 4]), [
      new ArgumentTemplate("ids", t.ragged(t.i32, [null, RAGGED])),
    ]);
    const cast = castArguments(embed, [[[1, 2], [3]]]) as unknown[];
    expect(cast[0]).toBeInstanceOf(RaggedTensor);
    const wrong = RaggedTensor.fromBytes(t.i32, [1, RAGGED, RAGGED], [[0, 1], [0, 1]], bytes("01000000"));
    expect(() => castArguments(embed, [wrong], true)).toThrow(
      "Argument `ids` of `Embed` is declared Ragged<Int32>[*,~] and cannot hold Ragged<Int32>[1,~,~].",
    );
    // A fixed row count: a list is checked as the value it becomes.
    expect(() => castToDeclared(t.ragged(t.i32, [3, RAGGED]), [[1], [2]], () => "Property `Batch`")).toThrow(
      "Property `Batch` is declared Ragged<Int32>[3,~] and cannot hold Ragged<Int32>[2,~].",
    );
    expect(castToDeclared(t.ragged(t.i32, [null, RAGGED]), null, ids)).toBeNull();
    expect(() => castToDeclared(t.ragged(t.i32), [[1], 2], ids)).toThrow(TensorDeclarationError);
  });

  it("refuses a value of another shape set on a declared property", () => {
    class Tokens extends Resource {
      @Export(t.ragged(t.i32, [null, RAGGED, 768])) accessor batch: unknown = null;
    }
    const resource = new Tokens();
    (resource as unknown as { instance: unknown }).instance = { modified: () => {} };
    expect(() => {
      resource.batch = int32Rows();
    }).toThrow("Property `batch` is declared Ragged<Int32>[*,~,768] and cannot hold Ragged<Int32>[2,~].");
  });
});

describe("the JSON form", () => {
  it("writes dtype, shape with null for a ragged dimension, offsets and data", () => {
    expect(JSON.stringify(int32Rows())).toBe(
      '{"dtype":"int32","shape":[2,null],"offsets":[[0,3,4]],"data":"AQAAAAIAAAADAAAABAAAAA=="}',
    );
    const nested = RaggedTensor.fromBytes(t.i32, [2, RAGGED, RAGGED], [[0, 2, 3], [0, 2, 3, 6]], bytes("01000000".repeat(6)));
    expect(JSON.stringify(nested)).toMatch(/^\{"dtype":"int32","shape":\[2,null,null\],"offsets":\[\[0,2,3\],\[0,2,3,6\]\],"data":/);
  });

  it("reads the object form back, and nested arrays against a declaration", () => {
    const text = JSON.stringify(int32Rows());
    expect(hex(compose(RaggedTensor.fromJSON(JSON.parse(text))))).toBe(DOC_INT32);
    expect(hex(compose(RaggedTensor.fromJSON([[1, 2, 3], [4]], t.ragged(t.i32, [null, RAGGED]))))).toBe(DOC_INT32);
    // [[],[]] is two empty rows, not the end of the nesting.
    const empty = RaggedTensor.fromJSON([[], []], t.ragged(t.f32, [null, RAGGED, 768]));
    expect(empty.toString()).toBe("Ragged<Float32>[2,~,768]");
    expect(Array.from(empty.offsets[0])).toEqual([0, 0, 0]);
    expect(() => RaggedTensor.fromJSON([[], []], t.ragged(t.f32, [null, RAGGED, null]))).toThrow(
      /dimension 2 has no item to take its size from/,
    );
  });

  it("refuses what the binary form refuses, a missing member and a dtype that is not declared", () => {
    const good = JSON.parse(JSON.stringify(int32Rows())) as { [member: string]: unknown };
    const rows = t.ragged(t.i32, [null, RAGGED]);
    const refuse = (members: { [member: string]: unknown }, declared?: TruRagged) =>
      expect(() => RaggedTensor.fromJSON({ ...good, ...members }, declared)).toThrow();
    refuse({ offsets: undefined });
    refuse({ offsets: [[0, 3]] });
    refuse({ offsets: [[1, 3, 4]] });
    refuse({ offsets: [[0, 3, 2]] });
    refuse({ offsets: [[0, 1.5, 4]] });
    refuse({ shape: [1, null], offsets: [[0, 4294967295]], data: "" });
    refuse({ shape: [2, 2], offsets: [] });
    refuse({ shape: [null, 2], offsets: [[0]] });
    refuse({ data: "AQAAAAIAAAADAAAA" });
    refuse({}, t.ragged(t.i64, [null, RAGGED]));
    refuse({}, t.ragged(t.i32, [3, RAGGED]));
    expect(() => RaggedTensor.fromJSON([[1], [2]], t.ragged(t.i32))).toThrow(/known rank/);
    expect(() => RaggedTensor.fromJSON([[1], [2]])).toThrow(/known rank/);
    expect(RaggedTensor.fromJSON(good, rows).toString()).toBe("Ragged<Int32>[2,~]");
  });
});

describe("TruTensor and TruRagged stay apart", () => {
  it("never reads one as the other", () => {
    expect(Tru.parseSync(bytes("4909020200000003000000"), 0).value).toBeInstanceOf(TruTensor);
    expect(Tru.parseSync(bytes("4a090202000000feffffff"), 0).value).toBeInstanceOf(TruRagged);
    // A tensor descriptor never takes 0xFFFFFFFE as a ragged size.
    expect((Tru.parseSync(bytes("49090202000000feffffff"), 0).value as TruTensor).sizes).toEqual([2, 0xfffffffe]);
    expect(() => Tru.parseSync(bytes("494a0102000000"), 0)).toThrow("TRU 0x4a is not a tensor element type.");
  });
});
