import { describe, expect, it } from "vitest";
import { compose, parse } from "../../src/data/Codec.js";
import * as DC from "../../src/data/DC.js";
import { t, typedTuple } from "../../src/data/descriptors.js";
import { LeaseRef } from "../../src/data/LeaseRef.js";
import { Tensor } from "../../src/data/Tensor.js";
import { TensorHead } from "../../src/data/TensorHead.js";
import { Tru, TruTypeDef } from "../../src/data/Tru.js";
import { TruIdentifier } from "../../src/data/TruIdentifier.js";
import { Uuid } from "../../src/data/Uuid.js";
import { TypeDefKind } from "../../src/data/types/ITypeDef.js";
import {
  QUANTIZED_TENSOR_NAME,
  QUANTIZED_TENSOR_TYPEDEF_ID,
  isWellKnownTypeDefId,
  wellKnownRecordsDecoded,
  wellKnownTypeDefById,
} from "../../src/data/wellKnown.js";
import {
  QuantizedPacking,
  QuantizedTensor,
  validateQuantizedDeep,
  validateQuantizedReceived,
} from "../../src/resource/QuantizedTensor.js";
import { Record as EsiurRecord } from "../../src/resource/records.js";
import { Export } from "../../src/resource/decorators.js";
import { defineEnum } from "../../src/resource/enums.js";
import type { IResource } from "../../src/resource/IResource.js";
import { ResourceCursor } from "../../src/resource/ResourceCursor.js";
import { ResourceJournalBuffer, ResourceJournalEntryKind } from "../../src/resource/ResourceJournal.js";
import { Warehouse } from "../../src/resource/Warehouse.js";

// The well-known record Esiur.QuantizedTensor (docs/tensor-quantized.md). The vectors shared with
// the other libraries are in test/conformance/tensor-fixtures.test.ts; these are this library's own.

const hex = (data: Uint8Array): string => DC.toHex(data);
const f32 = (shape: number[], values: number[]): Tensor => new Tensor(TruIdentifier.Float32, shape, new Float32Array(values));
const i8 = (shape: number[], values: number[]): Tensor => new Tensor(TruIdentifier.Int8, shape, new Int8Array(values));
const u8 = (shape: number[], values: number[]): Tensor => new Tensor(TruIdentifier.UInt8, shape, new Uint8Array(values));

const perChannel = (): QuantizedTensor =>
  new QuantizedTensor({ Blocks: [1, 0], Scale: f32([2], [0.5, 0.25]), Values: i8([2, 3], [1, -2, 3, -4, 5, -6]) });

/** A stand-in for a `TensorLease`: a head, and a load that counts. */
function handle(tensor: Tensor): { head: TensorHead; load: () => Promise<Tensor>; loads: number } {
  const lease = {
    head: TensorHead.of(tensor),
    loads: 0,
    load: async (): Promise<Tensor> => {
      lease.loads++;
      return tensor;
    },
  };
  return lease;
}

describe("the built-in definition of QuantizedTensor", () => {
  it("has the fixed id, name, kind and fields in the order of the document", () => {
    const definition = wellKnownTypeDefById(QUANTIZED_TENSOR_TYPEDEF_ID)!;
    expect(definition.id).toBe(0xffff_ffff_ffff_ff01n);
    expect(definition.name).toBe(QUANTIZED_TENSOR_NAME);
    expect(definition.kind).toBe(TypeDefKind.Record);
    expect(definition.template.version).toBe(1);
    expect(definition.properties.map((property) => `${property.name}: ${String(property.valueType)}`)).toEqual([
      "Blocks: TypedList<UInt32>?",
      "Packing: UInt8",
      "Scale: Dynamic",
      "Values: Dynamic",
      "Width: UInt32",
      "ZeroPoint: Dynamic",
    ]);
    expect(definition.createInstance()).toBeInstanceOf(QuantizedTensor);
  });

  it("reserves the range 0xFFFFFFFFFFFFFF00 to 0xFFFFFFFFFFFFFFFF", () => {
    expect(isWellKnownTypeDefId(0xffff_ffff_ffff_feffn)).toBe(false);
    expect(isWellKnownTypeDefId(0xffff_ffff_ffff_ff00n)).toBe(true);
    expect(isWellKnownTypeDefId(0xffff_ffff_ffff_ffffn)).toBe(true);
    expect(wellKnownTypeDefById(0xffff_ffff_ffff_ff00n)).toBeUndefined();
    expect(wellKnownTypeDefById(0xffff_ffff_ffff_ff02n)).toBeUndefined();
  });

  it("is what a warehouse gives for the class, without taking an id of its own", () => {
    const warehouse = new Warehouse();
    expect(warehouse.getLocalTypeDefByType(QuantizedTensor)).toBe(wellKnownTypeDefById(QUANTIZED_TENSOR_TYPEDEF_ID));
    expect(warehouse.getLocalTypeDefById(QUANTIZED_TENSOR_TYPEDEF_ID)).toBe(wellKnownTypeDefById(QUANTIZED_TENSOR_TYPEDEF_ID));
    expect(warehouse.localTypeDefList()).toEqual([]);

    class Layer extends EsiurRecord {
      @Export(t.quantizedTensor) accessor weights: QuantizedTensor | null = null;
    }
    expect(warehouse.getLocalTypeDefByType(Layer).id).toBe(1n);
    expect(() => warehouse.getLocalTypeDefById(0xffff_ffff_ffff_ff02n)).toThrow("TypeDef 18446744073709551362 not found.");
  });

  it("refuses a local type with the name of a well-known definition", () => {
    const warehouse = new Warehouse();
    class Impostor extends EsiurRecord {}
    Object.defineProperty(Impostor, "name", { value: QUANTIZED_TENSOR_NAME });
    expect(() => warehouse.getLocalTypeDefByType(Impostor)).toThrow(
      "TypeDef name Esiur.QuantizedTensor is reserved for a well-known definition.",
    );
    const Packing = defineEnum(QUANTIZED_TENSOR_NAME, { None: 0 });
    expect(() => warehouse.getLocalTypeDefByEnum(Packing)).toThrow(
      "TypeDef name Esiur.QuantizedTensor is reserved for a well-known definition.",
    );
    expect(warehouse.localTypeDefList()).toEqual([]);
  });

  it("is declared and referenced as LocalType64, on a connection or not", () => {
    expect(t.quantizedTensor).toBeInstanceOf(TruTypeDef);
    expect(hex(t.quantizedTensor.compose())).toBe("4601ffffffffffffff");
    expect(hex(t.quantizedTensor.compose({}))).toBe("4601ffffffffffffff");
    expect(hex(t.nullable(t.quantizedTensor).compose({}))).toBe("c601ffffffffffffff");
    // A record composed for a connection keeps LocalType64; a definition of this node would be RemoteType.
    expect(hex(compose(perChannel(), null, {})).slice(4, 22)).toBe("4601ffffffffffffff");
  });

  it("parses the range before any warehouse and refuses RemoteType64 and unknown ids", () => {
    const read = Tru.parseSync(DC.fromHex("4601ffffffffffffff", null), 0, null);
    expect((read.value as TruTypeDef).typeDef).toBe(wellKnownTypeDefById(QUANTIZED_TENSOR_TYPEDEF_ID));
    expect(() => Tru.parseSync(DC.fromHex("4701ffffffffffffff", null), 0)).toThrow(
      "TypeDef 18446744073709551361 is well-known and is referenced as LocalType64.",
    );
    expect(() => Tru.parseSync(DC.fromHex("46ffffffffffffffff", null), 0)).toThrow(
      "TypeDef 18446744073709551615 is reserved and not known here.",
    );
  });

  it("parses asynchronously without asking the resolver for a definition", async () => {
    const asked: bigint[] = [];
    const resolver = (id: bigint) => {
      asked.push(id);
      throw new Error("fetched");
    };
    const read = await Tru.parseAsync(DC.fromHex("c601ffffffffffffff", null), 0, null, resolver);
    expect((read.value as TruTypeDef).typeDef.name).toBe(QUANTIZED_TENSOR_NAME);
    expect(read.value.nullable).toBe(true);
    await expect(Tru.parseAsync(DC.fromHex("4701ffffffffffffff", null), 0, null, resolver)).rejects.toThrow(
      "TypeDef 18446744073709551361 is well-known and is referenced as LocalType64.",
    );
    expect(asked).toEqual([]);
  });
});

describe("a QuantizedTensor value", () => {
  it("writes its integer fields as their declared unsigned types, narrowest first", () => {
    const record = new QuantizedTensor({
      Blocks: [1, 300],
      Packing: QuantizedPacking.Int4,
      Width: 600,
      Scale: f32([2, 2], [1, 2, 3, 4]),
      Values: u8([2, 300], new Array<number>(600).fill(0)),
    });
    const bytes = hex(compose(record));
    // Blocks the declared TypedList<UInt32> as TypeOfTarget (1, then 300 in a group of two bytes), Packing UInt8 1.
    expect(bytes.slice(bytes.indexOf("4601ffffffffffffff") + 18).startsWith("c904" + "01812c01" + "0801")).toBe(true);
    // Width UInt16 600, ZeroPoint Null.
    expect(bytes.endsWith("105802" + "00")).toBe(true);
    const read = parse(compose(record)) as QuantizedTensor;
    expect([read.Blocks, read.Packing, read.Width]).toEqual([[1, 300], 1, 600]);
    expect(() => read.validate()).not.toThrow();
    // No blocks: Null.
    const perTensor = hex(compose(new QuantizedTensor({ Scale: f32([], [1]), Values: i8([1], [1]) })));
    expect(perTensor.slice(perTensor.indexOf("4601ffffffffffffff") + 18).startsWith("00" + "0800")).toBe(true);
  });

  it("serializes to JSON with exactly its six fields", () => {
    expect(JSON.stringify(perChannel())).toBe(
      '{"Blocks":[1,0],"Packing":0,"Scale":{"dtype":"float32","shape":[2],"data":"AAAAPwAAgD4="},' +
        '"Values":{"dtype":"int8","shape":[2,3],"data":"Af4D/AX6"},"Width":0,"ZeroPoint":null}',
    );
    // A decoded record has no other own property either.
    expect(Object.keys(parse(compose(perChannel())) as object)).toEqual([
      "Blocks", "Packing", "Scale", "Values", "Width", "ZeroPoint",
    ]);
  });

  it("builds the blocks of a per-axis and of a blocked record", () => {
    expect(QuantizedTensor.perAxis(2, 0)).toEqual([1, 0]);
    expect(QuantizedTensor.perAxis(3, 1)).toEqual([0, 1, 0]);
    expect(QuantizedTensor.blocked(2, 1, 4)).toEqual([1, 4]);
    expect(QuantizedTensor.blocked(3, 0, 32)).toEqual([32, 1, 1]);
    expect(() => QuantizedTensor.perAxis(2, 2)).toThrow("Axis 2 is outside rank 2.");
    expect(() => QuantizedTensor.blocked(2, -1, 4)).toThrow("Axis -1 is outside rank 2.");
    expect(() => QuantizedTensor.blocked(2, 1, 0)).toThrow("Block size 0 is not from 1 to 4294967295.");
  });

  it("names its packing codes", () => {
    expect(QuantizedPacking).toEqual({ None: 0, Int4: 1, UInt4: 2, Float4E2M1: 3 });
  });
});

describe("validate", () => {
  it("checks a field that is a lease by its head, without loading it", () => {
    const record = new QuantizedTensor({
      Blocks: [1, 0],
      Scale: f32([4096], new Array<number>(4096).fill(0.5)),
      Values: new LeaseRef(2, new TensorHead(TruIdentifier.Int8, [4096, 4096])),
    });
    expect(() => record.validate()).not.toThrow();
    record.Values = new LeaseRef(2, new TensorHead(TruIdentifier.Int8, [4095, 4096]));
    expect(() => record.validate()).toThrow(
      "QuantizedTensor `Scale` is Tensor<Float32>[4096]; blocks [1,0] of [4095,4096] need [4095].",
    );
    record.Values = new LeaseRef(2, new TensorHead(TruIdentifier.Float32, [4096, 4096]));
    expect(() => record.validate()).toThrow(
      "QuantizedTensor `Values` must be a tensor of a quantized element type, not Float32.",
    );
  });

  it("refuses a value that is not a tensor with the message that has no tail", () => {
    const record = new QuantizedTensor({ Scale: f32([], [1]) });
    (record as { Values: unknown }).Values = [1, 2, 3];
    expect(() => record.validate()).toThrow(/^QuantizedTensor `Values` must be a tensor of a quantized element type\.$/);
    record.Values = i8([3], [1, 2, 3]);
    (record as { Scale: unknown }).Scale = 0.5;
    expect(() => record.validate()).toThrow(
      /^QuantizedTensor `Scale` must be a tensor of Float16, BFloat16, Float32 or Float64\.$/,
    );
  });

  it("takes a scale of Float16, BFloat16, Float32 or Float64 and refuses any other element", () => {
    const record = new QuantizedTensor({
      Scale: new Tensor(TruIdentifier.Float64, [], Float64Array.of(0.001)),
      Values: i8([1], [5]),
    });
    // The Float64 scale is used as it is: one rounding of the product, to Float32.
    expect(Array.from(record.dequantize().data as Float32Array)).toEqual([Math.fround(5 * 0.001)]);
    expect(Math.fround(5 * 0.001)).not.toBe(Math.fround(5 * Math.fround(0.001)));
    record.Scale = new Tensor(TruIdentifier.BFloat16, [], Uint16Array.of(0x3f00));
    expect(Array.from(record.dequantize().data as Float32Array)).toEqual([2.5]);
    record.Scale = Tensor.fromBytes(TruIdentifier.Float16, [], Uint8Array.of(0x00, 0x34));
    expect(Array.from(record.dequantize().data as Float32Array)).toEqual([1.25]);
    record.Scale = new LeaseRef(2, new TensorHead(TruIdentifier.Float16, [1]));
    record.Blocks = [1];
    expect(() => record.validate()).not.toThrow();
    record.Scale = new Tensor(TruIdentifier.Int8, [2], Int8Array.of(1, 2));
    expect(() => record.validate()).toThrow(
      "QuantizedTensor `Scale` must be a tensor of Float16, BFloat16, Float32 or Float64, not Tensor<Int8>[2].",
    );
    record.Scale = null;
    expect(() => record.validate()).toThrow("QuantizedTensor `Scale` must not be null.");
  });

  it("gives the scale one element per block", () => {
    const values = i8([4, 6], Array.from({ length: 24 }, (_, i) => i));
    const scaleOf = (shape: number[]) => f32(shape, new Array<number>(shape.reduce((a, b) => a * b, 1)).fill(1));
    const accepts: Array<[number[] | null, number[]]> = [
      [null, []],
      [[0, 0], []],
      [[1, 0], [4]],
      [[0, 1], [6]],
      [[1, 4], [4, 2]],
      [[2, 3], [2, 2]],
      [[3, 4], [2, 2]],
      [[0, 4], [2]],
      [[100, 100], [1, 1]],
    ];
    for (const [Blocks, shape] of accepts)
      expect(() => new QuantizedTensor({ Blocks, Scale: scaleOf(shape), Values: values }).validate(), String(Blocks)).not.toThrow();
    expect(() => new QuantizedTensor({ Blocks: [1, 4], Scale: scaleOf([4, 1]), Values: values }).validate()).toThrow(
      "QuantizedTensor `Scale` is Tensor<Float32>[4,1]; blocks [1,4] of [4,6] need [4,2].",
    );
    expect(() => new QuantizedTensor({ Scale: scaleOf([4]), Values: values }).validate()).toThrow(
      "QuantizedTensor `Scale` is Tensor<Float32>[4]; blocks null of [4,6] need [].",
    );
    expect(() => new QuantizedTensor({ Blocks: [0, 0], Scale: scaleOf([4]), Values: values }).validate()).toThrow(
      "QuantizedTensor `Scale` is Tensor<Float32>[4]; blocks [0,0] of [4,6] need [].",
    );
    expect(() => new QuantizedTensor({ Blocks: [1, 0, 0], Scale: scaleOf([4]), Values: values }).validate()).toThrow(
      "QuantizedTensor `Blocks` has 3 items and the values have rank 2.",
    );
    expect(() => new QuantizedTensor({ Blocks: [], Scale: scaleOf([]), Values: values }).validate()).toThrow(
      "QuantizedTensor `Blocks` has 0 items and the values have rank 2.",
    );
    // A rank-0 Values takes an empty list as it takes Null.
    expect(() => new QuantizedTensor({ Blocks: [], Scale: scaleOf([]), Values: i8([], [1]) }).validate()).not.toThrow();
  });

  it("checks the reduced rules only for a packing code it does not know", () => {
    // The scale shape and ZeroPoint are not checked for code 9.
    const record = new QuantizedTensor({
      Packing: 9,
      Width: 5,
      Scale: f32([7], [1, 1, 1, 1, 1, 1, 1]),
      Values: u8([2, 3], [1, 2, 3, 4, 5, 6]),
      ZeroPoint: i8([], [1]),
    });
    expect(() => record.validate()).not.toThrow();
    expect(() => record.dequantize()).toThrow("Packing 9 is not known here.");
    // Rule 3 stays: the number of blocks.
    record.Blocks = [1, 1, 1];
    expect(() => record.validate()).toThrow("QuantizedTensor `Blocks` has 3 items and the values have rank 2.");
    record.Blocks = null;
    record.Width = 0;
    expect(() => record.validate()).toThrow(
      "QuantizedTensor `Width` 0 with packing 9 needs 0 in the last dimension of `Values`, not 3.",
    );
    record.Values = u8([2, 0], []);
    expect(() => record.validate()).not.toThrow();
  });
});

describe("validate, rule 0: the integer fields", () => {
  /** Blocked [4, 6] by 4 along axis 1, a scale of [4, 2]. */
  const blocked = (): QuantizedTensor =>
    new QuantizedTensor({
      Blocks: [1, 4],
      Scale: f32([4, 2], [0.5, 2, 0.25, 4, 1, 0.125, 3, 0.1]),
      Values: i8([4, 6], Array.from({ length: 24 }, (_, i) => i * 5 - 60)),
    });
  type Name = "Blocks" | "Packing" | "Width";
  /** Sets a field to a value of any type, as a decoded record can hold it. */
  const withField = (record: QuantizedTensor, name: Name, value: unknown) => {
    (record as unknown as { [key: string]: unknown })[name] = value;
    return record;
  };
  const refusal = (record: QuantizedTensor): string => {
    try {
      record.validate();
    } catch (error) {
      return (error as Error).message;
    }
    return "";
  };
  const PACKING = "QuantizedTensor `Packing` must be an integer from 0 to 255";
  const WIDTH = "QuantizedTensor `Width` must be an integer from 0 to 4294967295";
  const BLOCKS = "QuantizedTensor `Blocks` must be null or a list of integers from 0 to 4294967295.";
  /** The bytes of `record` with the TDU of one field replaced: fields are Blocks, Packing, ..., in order. */
  const wire = (record: QuantizedTensor, replace: { [name in Name]?: string }): Uint8Array => {
    const text = hex(compose(record));
    const start = text.indexOf("4601ffffffffffffff") + 18;
    // Blocks is c9 02 01 04, Packing 08 00; Width and ZeroPoint end the record: 08 00 00.
    expect(text.slice(start, start + 12)).toBe("c9020104" + "0800");
    expect(text.endsWith("080000")).toBe(true);
    const body =
      (replace.Blocks ?? "c9020104") +
      (replace.Packing ?? "0800") +
      text.slice(start + 12, -6) +
      (replace.Width ?? "0800") +
      "00";
    const content = "4601ffffffffffffff" + body;
    return DC.fromHex("88" + (content.length / 2).toString(16).padStart(2, "0") + content, null);
  };

  it("takes a bigint in range, which validates and dequantizes as the number would", () => {
    const expected = blocked().dequantize();
    const record = withField(withField(blocked(), "Width", 0n), "Blocks", [1n, 4n]);
    expect(() => record.validate()).not.toThrow();
    expect(record.dequantize().toBytes()).toEqual(expected.toBytes());
    // In range, each field is written as its declared type.
    expect(hex(compose(record))).toBe(hex(compose(blocked())));
  });

  it("names an integer out of range in decimal", () => {
    expect(refusal(withField(blocked(), "Width", 2n ** 32n))).toBe(`${WIDTH}, not 4294967296.`);
    expect(refusal(withField(blocked(), "Width", 2n ** 64n - 1n))).toBe(`${WIDTH}, not 18446744073709551615.`);
    expect(refusal(withField(blocked(), "Width", 1e21))).toBe(`${WIDTH}, not 1000000000000000000000.`);
    expect(refusal(withField(blocked(), "Width", -1))).toBe(`${WIDTH}, not -1.`);
    expect(refusal(withField(blocked(), "Packing", -3))).toBe(`${PACKING}, not -3.`);
    expect(refusal(withField(blocked(), "Packing", 256))).toBe(`${PACKING}, not 256.`);
  });

  it("refuses anything that is not an integer with the message that has no tail", () => {
    for (const value of [1.5, NaN, Infinity, true, "3", null, undefined, [1], {}]) {
      expect(refusal(withField(blocked(), "Packing", value)), String(value)).toBe(`${PACKING}.`);
      expect(refusal(withField(blocked(), "Width", value)), String(value)).toBe(`${WIDTH}.`);
    }
    // A record that breaks rule 1 too is refused by rule 0 first, and dequantize validates first.
    const both = withField(new QuantizedTensor({ Scale: f32([], [1]) }), "Width", null);
    expect(refusal(both)).toBe(`${WIDTH}.`);
    expect(() => both.dequantize()).toThrow(`${WIDTH}.`);
  });

  it("refuses Blocks that is not null or a list of integers in range, with one message", () => {
    for (const value of [3, "1,4", true, {}, [1, 1.5], [1, -1], [1, 2 ** 32], [1, null], [1, "4"], [[1], [4]], Float32Array.of(1, 4)])
      expect(refusal(withField(blocked(), "Blocks", value)), JSON.stringify(value)).toBe(BLOCKS);
    expect(refusal(withField(blocked(), "Blocks", Uint32Array.of(1, 4)))).toBe("");
    expect(refusal(withField(blocked(), "Blocks", undefined))).toContain("blocks null of [4,6] need [].");
  });

  it("checks the fields in the order Packing, Width, Blocks", () => {
    const record = blocked();
    withField(record, "Blocks", 3);
    withField(record, "Width", -1);
    withField(record, "Packing", -1);
    expect(refusal(record)).toContain("`Packing`");
    withField(record, "Packing", 0);
    expect(refusal(record)).toContain("`Width`");
    withField(record, "Width", 0);
    expect(refusal(record)).toBe(BLOCKS);
  });

  it("judges a decoded field by the type it was sent as", () => {
    const expected = blocked().dequantize();
    // Any integer type passes: Packing as Int16 0, Width as UInt64 0, Blocks as TypedList<UInt8> and <Int64>.
    for (const replace of [
      { Packing: "110000" },
      { Width: "200000000000000000" },
      { Blocks: "88064803" + "0801" + "0804" },
      { Blocks: "8804480c" + "0208" },
      { Blocks: "88044808" + "0104" },
    ]) {
      const read = parse(wire(blocked(), replace)) as QuantizedTensor;
      expect(refusal(read), JSON.stringify(replace)).toBe("");
      expect(read.dequantize().toBytes()).toEqual(expected.toBytes());
      expect(hex(compose(read))).toBe(hex(compose(blocked())));
    }
    // A float whose value is an integer decodes to the same number, and is refused all the same.
    const cases: Array<[{ [name in Name]?: string }, string]> = [
      [{ Packing: "1a00000000" }, `${PACKING}.`],
      [{ Packing: "220000000000000000" }, `${PACKING}.`],
      [{ Packing: "1a00009643" }, `${PACKING}.`], // Float32 300: never "not 300"
      [{ Packing: "2a" + "00".repeat(16) }, `${PACKING}.`],
      [{ Packing: "01" }, `${PACKING}.`],
      [{ Packing: "490130" }, `${PACKING}.`],
      [{ Packing: "00" }, `${PACKING}.`],
      [{ Width: "1a00000000" }, `${WIDTH}.`],
      [{ Width: "02" }, `${WIDTH}.`],
      [{ Blocks: "880a480a" + "0000803f" + "00008040" }, BLOCKS], // TypedList<Float32> [1, 4]
      [{ Blocks: "4a04" + "0801" + "0804" }, BLOCKS], // List [UInt8 1, UInt8 4]
      [{ Blocks: "0801" }, BLOCKS],
    ];
    for (const [replace, message] of cases) {
      const bytes = wire(blocked(), replace);
      const read = parse(bytes) as QuantizedTensor;
      expect(refusal(read), JSON.stringify(replace)).toBe(message);
      expect(() => read.dequantize()).toThrow(message);
      // A relay passes it on as it arrived, for the node that binds it to judge.
      expect(hex(compose(read)), JSON.stringify(replace)).toBe(hex(bytes));
    }
  });

  it("judges a field set in code by value, a decoded record included", () => {
    const read = parse(wire(blocked(), { Packing: "1a00000000", Blocks: "880a480a" + "0000803f" + "00008040" })) as QuantizedTensor;
    expect(read.Packing).toBe(0);
    expect(read.Blocks).toEqual([1, 4]);
    expect(refusal(read)).toBe(`${PACKING}.`);
    // The note is kept with the value the field decoded to: another value is judged by value.
    read.Packing = 1;
    expect(refusal(read)).toBe(BLOCKS);
    read.Packing = 0;
    expect(refusal(read)).toBe(`${PACKING}.`);
    // A record built in code from the decoded fields is judged by value alone.
    const built = new QuantizedTensor({ ...read });
    expect(refusal(built)).toBe("");
    expect(hex(compose(built))).toBe(hex(compose(blocked())));
  });

  it("composes a field out of range as it was received, never narrowed to the declared type", () => {
    for (const [name, value] of [
      ["Packing", 300],
      ["Width", -1],
      ["Width", 2 ** 32],
      ["Width", 2n ** 64n - 1n],
      ["Packing", 1.5],
      ["Packing", null],
      ["Blocks", [1, -1]],
      ["Blocks", [1, 1.5]],
    ] as const) {
      // The value is kept; a number beyond 32 bits comes back as a bigint, as a UInt64 decodes.
      const read = parse(compose(withField(blocked(), name, value))) as QuantizedTensor;
      expect(String(read[name]), `${name} ${String(value)}`).toBe(String(value));
      expect(refusal(read)).not.toBe("");
    }
  });
});

describe("dequantize", () => {
  it("evaluates in binary64 and rounds once to Float32", () => {
    // 16777217 × 3 = 50331651: 50331652 by this rule, 50331648 in Float32 throughout.
    const record = new QuantizedTensor({
      Scale: f32([], [3]),
      Values: new Tensor(TruIdentifier.Int32, [1], new Int32Array([16777217])),
    });
    expect(Array.from(record.dequantize().data as Float32Array)).toEqual([50331652]);
    expect(Math.fround(Math.fround(16777217) * 3)).toBe(50331648);
  });

  it("unpacks Int4, UInt4 and Float4E2M1, the first element in the low nibble", () => {
    const values = u8([1, 2], [0xf1, 0x87]);
    const unpacked = (Packing: number) =>
      Array.from(new QuantizedTensor({ Packing, Width: 4, Scale: f32([], [1]), Values: values }).dequantize().data as Float32Array);
    expect(unpacked(QuantizedPacking.Int4)).toEqual([1, -1, 7, -8]);
    expect(unpacked(QuantizedPacking.UInt4)).toEqual([1, 15, 7, 8]);
    expect(unpacked(QuantizedPacking.Float4E2M1)).toEqual([0.5, -6, 6, -0]);
  });

  it("takes the scale of the block each element is in", () => {
    // Blocks of 2 by 3 on [4, 6]: element (r, c) has scale (floor(r / 2), floor(c / 3)).
    const record = new QuantizedTensor({
      Blocks: [2, 3],
      Scale: f32([2, 2], [1, 10, 100, 1000]),
      Values: i8([4, 6], new Array<number>(24).fill(1)),
    });
    const row = (a: number, b: number) => [a, a, a, b, b, b];
    expect(Array.from(record.dequantize().data as Float32Array)).toEqual([
      ...row(1, 10), ...row(1, 10), ...row(100, 1000), ...row(100, 1000),
    ]);
    // A block that does not divide the size: the last block is short.
    record.Blocks = [3, 0];
    record.Scale = f32([2], [1, 2]);
    expect(Array.from(record.dequantize().data as Float32Array)).toEqual([
      ...new Array<number>(18).fill(1), ...new Array<number>(6).fill(2),
    ]);
    // Per axis on the last axis.
    record.Blocks = QuantizedTensor.perAxis(2, 1);
    record.Scale = f32([6], [1, 2, 3, 4, 5, 6]);
    expect(Array.from(record.dequantize().data as Float32Array).slice(6, 12)).toEqual([1, 2, 3, 4, 5, 6]);
    // All zeros is per tensor.
    record.Blocks = [0, 0];
    record.Scale = f32([], [7]);
    expect(Array.from(record.dequantize().data as Float32Array)).toEqual(new Array<number>(24).fill(7));
  });

  it("refuses a field that is still a lease", () => {
    const record = perChannel();
    record.Values = new LeaseRef(2, new TensorHead(TruIdentifier.Int8, [2, 3]));
    expect(() => record.dequantize()).toThrow(
      "QuantizedTensor `Values` is a lease; load the record with fromLeased first.",
    );
  });
});

describe("fromLeased", () => {
  it("validates against the heads first, then loads the leased fields", async () => {
    const values = handle(i8([2, 3], [1, -2, 3, -4, 5, -6]));
    const scale = handle(f32([2], [0.5, 0.25]));
    const leased = new QuantizedTensor({ Blocks: [1, 0], Scale: scale as never, Values: values as never });
    const whole = await QuantizedTensor.fromLeased(leased);
    expect(whole).not.toBe(leased);
    expect(whole.Values).toBeInstanceOf(Tensor);
    expect(whole.Scale).toBeInstanceOf(Tensor);
    expect(whole.ZeroPoint).toBeNull();
    expect([values.loads, scale.loads]).toEqual([1, 1]);
    expect(Array.from(whole.dequantize().data as Float32Array)).toEqual([0.5, -1, 1.5, -1, 1.25, -1.5]);
  });

  it("loads nothing for a record that fails", async () => {
    const values = handle(i8([2, 3], [1, -2, 3, -4, 5, -6]));
    const leased = new QuantizedTensor({ Blocks: [0, 1], Scale: f32([2], [0.5, 0.25]), Values: values as never });
    await expect(QuantizedTensor.fromLeased(leased)).rejects.toThrow(
      "QuantizedTensor `Scale` is Tensor<Float32>[2]; blocks [0,1] of [2,3] need [3].",
    );
    expect(values.loads).toBe(0);
  });

  it("refuses a lease reference it cannot load", async () => {
    const leased = perChannel();
    leased.Values = new LeaseRef(2, new TensorHead(TruIdentifier.Int8, [2, 3]));
    await expect(QuantizedTensor.fromLeased(leased)).rejects.toThrow(
      "QuantizedTensor `Values` is a lease reference with no handle to load it from.",
    );
  });
});

describe("the check of a received value", () => {
  const WIDTH = "QuantizedTensor `Width` must be 0 without a packing, not 3.";
  const SCALE = "QuantizedTensor `Scale` must not be null.";
  const wide = (): QuantizedTensor => new QuantizedTensor({ Scale: f32([], [1]), Values: i8([3], [1, 2, 3]), Width: 3 });
  const unscaled = (): QuantizedTensor => new QuantizedTensor({ Scale: null, Values: i8([3], [1, 2, 3]) });

  class Outer extends EsiurRecord {
    @Export(t.dynamic) accessor inner: unknown = null;
    plain: unknown = null;
  }

  it("finds a record in a list, a map value, a tuple and a field of a record, at any depth", () => {
    const outer = new Outer();
    outer.inner = wide();
    const own = new Outer();
    own.plain = [wide()];
    for (const value of [
      wide(),
      [1, "a", wide()],
      new Map<unknown, unknown>([["k", wide()]]),
      typedTuple([t.string, t.quantizedTensor], ["a", wide()]),
      [1, wide()], // a decoded tuple is an array
      outer,
      own,
      { inner: wide() }, // a record of a definition with no class here
      [[new Map([["k", { deep: [typedTuple([t.i32, t.dynamic], [1, outer])] }]])]],
    ])
      expect(() => validateQuantizedDeep(value)).toThrow(WIDTH);
  });

  it("passes a value whose records pass, and one that holds none", () => {
    const outer = new Outer();
    outer.inner = perChannel();
    for (const value of [null, undefined, 1, "a", [], new Map(), [perChannel(), outer], { a: [1, 2] }, f32([2], [1, 2])])
      expect(() => validateQuantizedDeep(value)).not.toThrow();
  });

  it("gives the message of the first record in the order of the value", () => {
    expect(() => validateQuantizedDeep([perChannel(), [unscaled()], wide()])).toThrow(SCALE);
    expect(() => validateQuantizedDeep([wide(), [unscaled()]])).toThrow(WIDTH);
    expect(() => validateQuantizedDeep(new Map<unknown, unknown>([["a", [wide()]], ["b", unscaled()]]))).toThrow(WIDTH);
  });

  it("goes through nothing else: a map key, a typed array, a tensor, an object of another class", () => {
    class Other {
      inner = wide();
    }
    for (const value of [new Map([[wide(), 1]]), new Float32Array(4), f32([2], [1, 2]), new Other(), new Set([wide()])])
      expect(() => validateQuantizedDeep(value)).not.toThrow();
  });

  it("is not limited by the depth of the value", () => {
    let value: unknown = wide();
    for (let depth = 0; depth < 200_000; depth++) value = [value];
    expect(() => validateQuantizedDeep(value)).toThrow(WIDTH);
  });

  it("walks only with the parser's note, and checks the top level without it", () => {
    expect(() => validateQuantizedReceived([wide()], false)).not.toThrow();
    expect(() => validateQuantizedReceived(wide(), false)).toThrow(WIDTH);
    expect(() => validateQuantizedReceived([wide()], true)).toThrow(WIDTH);
  });

  it("is noted by the parser for each well-known record it decodes, and for nothing else", () => {
    const warehouse = new Warehouse();
    let before = wellKnownRecordsDecoded();
    parse(compose([1, "a", f32([2], [1, 2]), new Map([["k", [1, 2]]])], warehouse), 0, warehouse);
    expect(wellKnownRecordsDecoded()).toBe(before);

    before = wellKnownRecordsDecoded();
    parse(compose([perChannel(), new Map([["k", [perChannel()]]])], warehouse), 0, warehouse);
    expect(wellKnownRecordsDecoded()).toBe(before + 2);
  });
});

describe("a journal bounded by bytes", () => {
  it("counts the tensors of a QuantizedTensor", () => {
    // Each record holds 6 bytes of values and 8 of scale: 14 bytes, so 40 bytes keep two.
    const journal = new ResourceJournalBuffer(100, 40);
    const resource = {} as IResource;
    const generation = Uuid.newUuid();
    for (let revision = 1; revision <= 3; revision++)
      journal.appendJournalEntry(
        resource,
        {
          cursor: new ResourceCursor(generation, BigInt(revision)),
          recordedAt: new Date(Date.UTC(2026, 0, 1) + revision * 1000),
          kind: ResourceJournalEntryKind.PropertyModified,
          memberIndex: 0,
          value: perChannel(),
        },
        true,
      );
    expect(journal.queryJournal(resource).entries.map((entry) => entry.cursor.revision)).toEqual([2n, 3n]);
  });
});
