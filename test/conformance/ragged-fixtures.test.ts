import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { compose, parse, parseAsync } from "../../src/data/Codec.js";
import * as DC from "../../src/data/DC.js";
import { RaggedTensor, type RaggedDimension } from "../../src/data/RaggedTensor.js";
import { Tensor, tensorDtypeName, tensorElementSize } from "../../src/data/index.js";
import { castToDeclared, describeTensorMismatch } from "../../src/data/TensorCast.js";
import { Tru, TruRagged, type RaggedSize } from "../../src/data/Tru.js";
import { TruIdentifier } from "../../src/data/TruIdentifier.js";

/**
 * The ragged sections of the tensor fixture (docs/tensor-ragged.md, "Conformance"):
 * `raggedDescriptors` holds descriptors that compose to `hex`, parse back and print as `text`;
 * `ragged` holds values that compose to `hex`, parse back and are written as `json` and read from
 * it; `raggedRejects` holds descriptors and values a parser refuses with `message`, word for word;
 * `raggedAccepts` which declarations accept which values; `raggedJson` nested arrays and objects a
 * reader takes or refuses; `raggedCasting` what the casting rules make of a value given where a
 * ragged tensor or a list is declared, on the sender and on the receiver.
 */

type ElementName = keyof typeof TruIdentifier & string;

interface RaggedFixture {
  raggedDescriptors: Array<{
    name: string;
    hex: string;
    text: string;
    element: ElementName;
    nullable: boolean;
    shape: RaggedSize[] | null;
  }>;
  ragged: Array<{
    name: string;
    element: ElementName;
    shape: RaggedDimension[];
    offsets: number[][];
    dataHex: string;
    hex: string;
    json: string;
  }>;
  raggedRejects: Array<{ name: string; kind: "descriptor" | "value"; hex: string; message: string }>;
  raggedAccepts: Array<{ name: string; declared: string; value: string; accepted: boolean; message: string | null }>;
  raggedJson: Array<
    | { name: string; kind: "nested"; declared: string; json: string; hex: string }
    | { name: string; kind: "read"; json: string; hex: string }
    | { name: string; kind: "reject"; declared: string; json: string; reason: string }
  >;
  raggedCasting: Array<{ name: string; declared: string; value: unknown; hex: string | null; message: string | null }>;
}

const fixture = JSON.parse(
  readFileSync(new URL("./fixtures/tensor-v1.json", import.meta.url), "utf8"),
) as RaggedFixture;

const bytes = (hex: string): Uint8Array => DC.fromHex(hex, null);
const hex = (data: Uint8Array): string => DC.toHex(data);
const names = (entries: ReadonlyArray<{ name: string }>): string[] => entries.map((entry) => entry.name);
const declaredOf = (text: string): Tru => Tru.parseSync(bytes(text), 0).value;
const ELEMENT_OF_DTYPE = new Map(
  Object.values(TruIdentifier)
    .filter((id): id is TruIdentifier => typeof id === "number" && tensorElementSize(id) > 0)
    .map((id) => [tensorDtypeName(id), id]),
);

function describeRagged(value: unknown): { element: string; shape: RaggedDimension[]; offsets: number[][]; dataHex: string } {
  expect(value).toBeInstanceOf(RaggedTensor);
  const ragged = value as RaggedTensor;
  return {
    element: TruIdentifier[ragged.element],
    shape: [...ragged.shape],
    offsets: ragged.offsets.map((list) => Array.from(list)),
    dataHex: hex(ragged.values.toBytes()),
  };
}

/** A value of `raggedCasting`: plain JSON, or a tagged tensor or ragged value. */
function castingValue(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(castingValue);
  if (value !== null && typeof value === "object") {
    if ("tensor" in value) {
      const { dtype, shape, data } = (value as { tensor: { dtype: string; shape: number[]; data: string } }).tensor;
      return Tensor.fromBytes(ELEMENT_OF_DTYPE.get(dtype)!, shape, bytes(data));
    }
    const { dtype, shape, offsets, data } = (
      value as { ragged: { dtype: string; shape: RaggedDimension[]; offsets: number[][]; data: string } }
    ).ragged;
    return RaggedTensor.fromBytes(ELEMENT_OF_DTYPE.get(dtype)!, shape, offsets, bytes(data));
  }
  return value;
}

describe("ragged conformance fixture (tensor-v1.json)", () => {
  it("has the sections and entries of the document", () => {
    expect(names(fixture.raggedDescriptors)).toEqual([
      "int32-any-rank",
      "int32-free-ragged",
      "doc-example-int32-tokens-768",
      "doc-example-int32-tokens-768-nullable",
      "float32-value-2-ragged-2",
      "int32-two-ragged",
      "int32-uniform-before-ragged",
      "int32-ragged-uniform-ragged",
      "float16-rank-8",
      "bool-fixed-rows",
    ]);
    expect(fixture.ragged).toHaveLength(26);
    expect(new Set(fixture.ragged.map((entry) => entry.element)).size).toBe(15);
    expect(names(fixture.ragged)).toEqual(
      expect.arrayContaining([
        "doc-example-int32",
        "doc-example-float32-tokens",
        "empty-batch",
        "empty-row",
        "all-rows-empty",
        "single-row",
        "nested-two-ragged",
        "nested-empty-inner",
        "uniform-before-ragged",
        "ragged-uniform-ragged",
        "rank-8",
      ]),
    );
    expect(fixture.raggedRejects.filter((entry) => entry.kind === "descriptor")).toHaveLength(12);
    expect(fixture.raggedRejects.filter((entry) => entry.kind === "value")).toHaveLength(12);
    expect(names(fixture.raggedAccepts)).toEqual([
      "free-rank",
      "free-rows",
      "fixed-768",
      "wrong-uniform-size",
      "ragged-position-differs",
      "rank-differs",
      "element-differs",
      "tensor-for-ragged",
      "ragged-for-tensor",
      "dynamic",
      "null-for-nullable",
    ]);
    expect(fixture.raggedJson.filter((entry) => entry.kind === "nested")).toHaveLength(5);
    expect(fixture.raggedJson.filter((entry) => entry.kind === "read")).toHaveLength(1);
    expect(fixture.raggedJson.filter((entry) => entry.kind === "reject")).toHaveLength(14);
    expect(names(fixture.raggedCasting)).toEqual([
      "list-of-lists",
      "list-of-tensors",
      "nested-lists-two-ragged",
      "free-uniform-from-the-first-item",
      "list-of-lists-wrong-uniform",
      "row-not-a-list",
      "null-item",
      "free-uniform-without-items",
      "tensor-not-converted",
      "ragged-for-list-of-lists",
    ]);
  });

  it("contains the examples of the document, byte for byte", () => {
    const of = (name: string) => fixture.ragged.find((entry) => entry.name === name)!.hex;
    expect(of("doc-example-int32")).toBe(
      "8827" + "4a090202000000feffffff" + "000000000300000004000000" + "01000000020000000300000004000000",
    );
    expect(of("empty-batch")).toBe("880f4a090200000000feffffff00000000");
    expect(fixture.raggedDescriptors.find((entry) => entry.name === "doc-example-int32-tokens-768")!.hex).toBe(
      "4a0903fffffffffeffffff00030000",
    );
    expect(fixture.ragged.find((entry) => entry.name === "doc-example-int32")!.json).toBe(
      '{"dtype":"int32","shape":[2,null],"offsets":[[0,3,4]],"data":"AQAAAAIAAAADAAAABAAAAA=="}',
    );
  });

  describe("ragged descriptors", () => {
    it.each(fixture.raggedDescriptors)("$name", async (entry) => {
      const declared = new TruRagged(TruIdentifier[entry.element], entry.nullable, entry.shape);
      expect(hex(declared.compose())).toBe(entry.hex);
      expect(declared.toString()).toBe(entry.text);
      for (const parsed of [Tru.parseSync(bytes(entry.hex), 0), await Tru.parseAsync(bytes(entry.hex), 0)]) {
        expect(parsed.size).toBe(entry.hex.length / 2);
        expect(parsed.value).toBeInstanceOf(TruRagged);
        expect(parsed.value.match(declared)).toBe(true);
        expect(parsed.value.nullable).toBe(entry.nullable);
        expect(parsed.value.toString()).toBe(entry.text);
      }
    });
  });

  describe("ragged values", () => {
    it.each(fixture.ragged)("$name", async (entry) => {
      const value = RaggedTensor.fromBytes(TruIdentifier[entry.element], entry.shape, entry.offsets, bytes(entry.dataHex));
      expect(hex(compose(value))).toBe(entry.hex);
      expect(hex(value.compose())).toBe(entry.hex);
      const expected = { element: entry.element, shape: entry.shape, offsets: entry.offsets, dataHex: entry.dataHex };
      for (const read of [
        parse(bytes(entry.hex)),
        (await parseAsync(bytes(entry.hex), 0, null, undefined, null)).value,
        RaggedTensor.parse(bytes(entry.hex)),
      ]) {
        expect(describeRagged(read)).toEqual(expected);
        // The elements of a received value are aligned, whatever the number of offsets.
        const values = (read as RaggedTensor).values;
        expect(values.data.byteOffset % values.elementSize).toBe(0);
      }
      expect(JSON.stringify(value)).toBe(entry.json);
      expect(hex(compose(RaggedTensor.fromJSON(JSON.parse(entry.json))))).toBe(entry.hex);
    });
  });

  describe("ragged rejects", () => {
    it.each(fixture.raggedRejects)("$name", async (entry) => {
      if (entry.kind === "descriptor") {
        expect(() => Tru.parseSync(bytes(entry.hex), 0)).toThrow(entry.message);
        await expect(Tru.parseAsync(bytes(entry.hex), 0)).rejects.toThrow(entry.message);
        // Word for word.
        try {
          Tru.parseSync(bytes(entry.hex), 0);
        } catch (error) {
          expect((error as Error).message).toBe(entry.message);
        }
      } else {
        expect(() => parse(bytes(entry.hex))).toThrow(entry.message);
        await expect(parseAsync(bytes(entry.hex), 0, null, undefined, null)).rejects.toThrow(entry.message);
        try {
          parse(bytes(entry.hex));
        } catch (error) {
          expect((error as Error).message).toBe(entry.message);
        }
        expect(() => RaggedTensor.parse(bytes(entry.hex))).toThrow("The bytes are not a stored ragged tensor.");
      }
    });
  });

  describe("ragged accepts", () => {
    it.each(fixture.raggedAccepts)("$name", (entry) => {
      const declared = declaredOf(entry.declared);
      const value = parse(bytes(entry.value));
      expect(describeTensorMismatch(declared, value)).toBe(entry.message);
      expect(entry.accepted).toBe(entry.message === null);
      for (const receive of [false, true]) {
        const cast = () => castToDeclared(declared, value, () => "Property `Batch`", receive);
        if (entry.accepted) expect(cast()).toBe(value);
        else expect(cast).toThrow(`Property \`Batch\` ${entry.message}`);
      }
    });
  });

  describe("ragged JSON", () => {
    it.each(fixture.raggedJson)("$name", (entry) => {
      switch (entry.kind) {
        case "nested":
          expect(hex(compose(RaggedTensor.fromJSON(JSON.parse(entry.json), declaredOf(entry.declared) as TruRagged)))).toBe(
            entry.hex,
          );
          break;
        case "read":
          expect(hex(compose(RaggedTensor.fromJSON(JSON.parse(entry.json))))).toBe(entry.hex);
          break;
        case "reject":
          expect(() => RaggedTensor.fromJSON(JSON.parse(entry.json), declaredOf(entry.declared) as TruRagged)).toThrow();
          break;
      }
    });
  });

  describe("ragged casting", () => {
    it.each(fixture.raggedCasting)("$name", (entry) => {
      const declared = declaredOf(entry.declared);
      const start = "Argument `ids` of `Embed`";
      for (const receive of [false, true]) {
        const cast = () => castToDeclared(declared, castingValue(entry.value), () => start, receive);
        if (entry.message === null) {
          const result = cast();
          expect(result).toBeInstanceOf(RaggedTensor);
          expect(hex(compose(result))).toBe(entry.hex);
        } else if (entry.message.startsWith("is declared ")) {
          expect(cast).toThrow(`${start} ${entry.message}`);
        } else {
          let said = "";
          try {
            cast();
          } catch (error) {
            said = (error as Error).message;
          }
          expect(said.startsWith(`${start} is declared `)).toBe(true);
          expect(said.endsWith(`: ${entry.message}.`)).toBe(true);
        }
      }
    });
  });
});
