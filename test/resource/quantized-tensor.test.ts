import { describe, expect, it } from "vitest";
import { compose, parse } from "../../src/data/Codec.js";
import * as DC from "../../src/data/DC.js";
import { t } from "../../src/data/descriptors.js";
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
  wellKnownTypeDefById,
} from "../../src/data/wellKnown.js";
import { QuantizedPacking, QuantizedTensor } from "../../src/resource/QuantizedTensor.js";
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
  new QuantizedTensor({ Axis: 0, Scale: f32([2], [0.5, 0.25]), Values: i8([2, 3], [1, -2, 3, -4, 5, -6]) });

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
      "Axis: UInt8?",
      "BlockSize: UInt32",
      "Packing: UInt8",
      "Scale: Tensor<Float32>",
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
  it("writes its four integer fields as their declared unsigned types, narrowest first", () => {
    const record = new QuantizedTensor({
      Axis: 1,
      BlockSize: 300,
      Scale: f32([2, 1], [1, 2]),
      Values: i8([2, 300], new Array<number>(600).fill(0)),
    });
    const bytes = hex(compose(record));
    // Axis UInt8 1, BlockSize UInt16 300, Packing UInt8 0.
    expect(bytes.slice(bytes.indexOf("4601ffffffffffffff") + 18).startsWith("0801" + "102c01" + "0800")).toBe(true);
    const read = parse(compose(record)) as QuantizedTensor;
    expect([read.Axis, read.BlockSize, read.Packing, read.Width]).toEqual([1, 300, 0, 0]);
  });

  it("serializes to JSON with exactly its seven fields", () => {
    expect(JSON.stringify(perChannel())).toBe(
      '{"Axis":0,"BlockSize":0,"Packing":0,"Scale":{"dtype":"float32","shape":[2],"data":"AAAAPwAAgD4="},' +
        '"Values":{"dtype":"int8","shape":[2,3],"data":"Af4D/AX6"},"Width":0,"ZeroPoint":null}',
    );
  });

  it("names its packing codes", () => {
    expect(QuantizedPacking).toEqual({ None: 0, Int4: 1, UInt4: 2, Float4E2M1: 3 });
  });
});

describe("validate", () => {
  it("checks a field that is a lease by its head, without loading it", () => {
    const record = new QuantizedTensor({
      Axis: 0,
      Scale: f32([4096], new Array<number>(4096).fill(0.5)),
      Values: new LeaseRef(2, new TensorHead(TruIdentifier.Int8, [4096, 4096])),
    });
    expect(() => record.validate()).not.toThrow();
    record.Values = new LeaseRef(2, new TensorHead(TruIdentifier.Int8, [4095, 4096]));
    expect(() => record.validate()).toThrow(
      "QuantizedTensor `Scale` is Tensor<Float32>[4096] and the values have 4095 along axis 0.",
    );
    record.Values = new LeaseRef(2, new TensorHead(TruIdentifier.Float32, [4096, 4096]));
    expect(() => record.validate()).toThrow(
      "QuantizedTensor `Values` must be a tensor of a quantized element type, not Float32.",
    );
  });

  it("names a value that is not a tensor", () => {
    const record = new QuantizedTensor({ Scale: f32([], [1]) });
    (record as { Values: unknown }).Values = [1, 2, 3];
    expect(() => record.validate()).toThrow("QuantizedTensor `Values` must be a tensor of a quantized element type, not Array.");
    record.Values = i8([3], [1, 2, 3]);
    (record as { Scale: unknown }).Scale = 0.5;
    expect(() => record.validate()).toThrow("QuantizedTensor `Scale` must be a tensor of Float32, not number.");
  });

  it("refuses a scale that is not Float32, which only a record built in code can hold", () => {
    // Every other library holds Scale as Tensor<Float32>; a Float64 scale would otherwise be
    // multiplied unrounded and give bits no other library gives.
    const record = new QuantizedTensor({
      Scale: new Tensor(TruIdentifier.Float64, [], Float64Array.of(0.001)),
      Values: i8([1], [5]),
    });
    expect(() => record.validate()).toThrow("QuantizedTensor `Scale` must be a tensor of Float32, not Tensor<Float64>[].");
    expect(() => record.dequantize()).toThrow("QuantizedTensor `Scale` must be a tensor of Float32, not Tensor<Float64>[].");
    record.Scale = new Tensor(TruIdentifier.BFloat16, [], Uint16Array.of(0x3f80));
    expect(() => record.validate()).toThrow("QuantizedTensor `Scale` must be a tensor of Float32, not Tensor<BFloat16>[].");
    record.Scale = new LeaseRef(2, new TensorHead(TruIdentifier.Float16, [1]));
    record.Axis = 0;
    expect(() => record.validate()).toThrow("QuantizedTensor `Scale` must be a tensor of Float32, not Tensor<Float16>[1].");
    record.Scale = f32([1], [0.001]);
    expect(Array.from(record.dequantize().data as Float32Array)).toEqual([Math.fround(5 * Math.fround(0.001))]);
  });

  it("checks the reduced rules only for a packing code it does not know", () => {
    // Scale and ZeroPoint are not checked for code 9.
    const record = new QuantizedTensor({
      Packing: 9,
      Width: 5,
      Scale: f32([7], [1, 1, 1, 1, 1, 1, 1]),
      Values: u8([2, 3], [1, 2, 3, 4, 5, 6]),
      ZeroPoint: i8([], [1]),
    });
    expect(() => record.validate()).not.toThrow();
    expect(() => record.dequantize()).toThrow("Packing 9 is not known here.");
    record.Width = 0;
    expect(() => record.validate()).toThrow(
      "QuantizedTensor `Width` 0 with packing 9 needs 0 in the last dimension of `Values`, not 3.",
    );
    record.Values = u8([2, 0], []);
    expect(() => record.validate()).not.toThrow();
  });
});

describe("validate, rule 0: the integer fields by value", () => {
  /** Blocked [4, 6] on axis 1, block size 4, a scale of [4, 2]. */
  const blocked = (): QuantizedTensor =>
    new QuantizedTensor({
      Axis: 1,
      BlockSize: 4,
      Scale: f32([4, 2], [0.5, 2, 0.25, 4, 1, 0.125, 3, 0.1]),
      Values: i8([4, 6], Array.from({ length: 24 }, (_, i) => i * 5 - 60)),
    });
  /** Sets a field to a value of any type, as a decoded record can hold it. */
  const withField = (record: QuantizedTensor, name: "Axis" | "BlockSize" | "Packing" | "Width", value: unknown) => {
    (record as unknown as { [key: string]: unknown })[name] = value;
    return record;
  };
  const UNSIGNED_32 = "an integer from 0 to 4294967295";

  it("takes a bigint BlockSize in range, which validates and dequantizes as the number would", () => {
    const expected = blocked().dequantize();
    const record = withField(blocked(), "BlockSize", 4n);
    expect(() => record.validate()).not.toThrow();
    expect(record.dequantize().toBytes()).toEqual(expected.toBytes());
    // As decoded from a UInt64 on the wire; the field keeps the bigint.
    const bytes = compose(blocked());
    const read = parse(bytes) as QuantizedTensor;
    withField(read, "BlockSize", 4n);
    withField(read, "Axis", 1n);
    expect(read.dequantize().toBytes()).toEqual(expected.toBytes());
    expect(read.BlockSize).toBe(4n);
  });

  it("refuses a bigint out of range, written in decimal", () => {
    expect(() => withField(blocked(), "BlockSize", 2n ** 32n).validate()).toThrow(
      `QuantizedTensor \`BlockSize\` must be ${UNSIGNED_32}, not 4294967296.`,
    );
    expect(() => withField(blocked(), "BlockSize", 2n ** 64n - 1n).validate()).toThrow(
      `QuantizedTensor \`BlockSize\` must be ${UNSIGNED_32}, not 18446744073709551615.`,
    );
    expect(() => withField(blocked(), "Axis", -1n).validate()).toThrow(
      "QuantizedTensor `Axis` must be null or an integer from 0 to 255, not -1.",
    );
  });

  it("refuses negative, fractional, non-finite, boolean and string fields", () => {
    const cases: Array<["Axis" | "BlockSize" | "Packing" | "Width", unknown, string]> = [
      ["Axis", -1, "QuantizedTensor `Axis` must be null or an integer from 0 to 255, not -1."],
      ["Axis", 256, "QuantizedTensor `Axis` must be null or an integer from 0 to 255, not 256."],
      ["Axis", 0.5, "QuantizedTensor `Axis` must be null or an integer from 0 to 255, not 0.5."],
      ["Packing", -3, "QuantizedTensor `Packing` must be an integer from 0 to 255, not -3."],
      ["Packing", 1.5, "QuantizedTensor `Packing` must be an integer from 0 to 255, not 1.5."],
      ["Packing", true, "QuantizedTensor `Packing` must be an integer from 0 to 255, not "],
      ["BlockSize", NaN, `QuantizedTensor \`BlockSize\` must be ${UNSIGNED_32}, not `],
      ["BlockSize", Infinity, `QuantizedTensor \`BlockSize\` must be ${UNSIGNED_32}, not `],
      ["Width", "3", `QuantizedTensor \`Width\` must be ${UNSIGNED_32}, not `],
      ["Width", 2 ** 32, `QuantizedTensor \`Width\` must be ${UNSIGNED_32}, not 4294967296.`],
      ["Width", 1e21, `QuantizedTensor \`Width\` must be ${UNSIGNED_32}, not 1000000000000000000000.`],
    ];
    for (const [name, value, start] of cases) {
      let message = "";
      try {
        withField(blocked(), name, value).validate();
      } catch (error) {
        message = (error as Error).message;
      }
      expect(message.startsWith(start), `${name} ${String(value)}: ${message}`).toBe(true);
      expect(message.endsWith("."), message).toBe(true);
    }
  });

  it("refuses Null in a field other than Axis, before any other rule", () => {
    for (const name of ["BlockSize", "Packing", "Width"] as const)
      for (const value of [null, undefined]) {
        const record = withField(blocked(), name, value);
        const range = name === "Packing" ? "an integer from 0 to 255" : UNSIGNED_32;
        expect(() => record.validate()).toThrow(`QuantizedTensor \`${name}\` must be ${range}, not Null.`);
        expect(() => record.dequantize()).toThrow(`QuantizedTensor \`${name}\` must be ${range}, not Null.`);
      }
    // A record that breaks rule 1 too is refused by rule 0 first.
    const both = withField(new QuantizedTensor({ Scale: f32([], [1]) }), "Width", null);
    expect(() => both.validate()).toThrow("QuantizedTensor `Width` must be an integer from 0 to 4294967295, not Null.");
    expect(() => withField(perChannel(), "Axis", undefined).validate()).toThrow("needs an `Axis`");
  });

  it("checks the fields in the order Axis, BlockSize, Packing, Width", () => {
    const record = blocked();
    withField(record, "Width", -1);
    withField(record, "Packing", -1);
    withField(record, "BlockSize", -1);
    withField(record, "Axis", -1);
    expect(() => record.validate()).toThrow("`Axis`");
    withField(record, "Axis", 1);
    expect(() => record.validate()).toThrow("`BlockSize`");
    withField(record, "BlockSize", 4);
    expect(() => record.validate()).toThrow("`Packing`");
    withField(record, "Packing", 0);
    expect(() => record.validate()).toThrow("`Width`");
  });

  it("composes a field out of range as it was received, never narrowed to the declared type", () => {
    for (const [name, value] of [
      ["Packing", 300],
      ["BlockSize", -1],
      ["Width", 2 ** 32],
      ["Width", 2n ** 64n - 1n],
      ["Axis", 1.5],
      ["Packing", null],
    ] as const) {
      // The value is kept; a number beyond 32 bits comes back as a bigint, as a UInt64 decodes.
      const read = parse(compose(withField(blocked(), name, value))) as QuantizedTensor;
      expect(String(read[name]), `${name} ${String(value)}`).toBe(String(value));
    }
    // In range, the field is written as its declared type.
    const record = withField(withField(blocked(), "BlockSize", 4n), "Axis", 1n);
    expect(hex(compose(record))).toBe(hex(compose(blocked())));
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
    const leased = new QuantizedTensor({ Axis: 0, Scale: scale as never, Values: values as never });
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
    const leased = new QuantizedTensor({ Axis: 1, Scale: f32([2], [0.5, 0.25]), Values: values as never });
    await expect(QuantizedTensor.fromLeased(leased)).rejects.toThrow(
      "QuantizedTensor `Scale` is Tensor<Float32>[2] and the values have 3 along axis 1.",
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
