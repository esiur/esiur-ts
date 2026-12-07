import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { AsyncReply } from "../../src/core/AsyncReply.js";
import { compose, parse, parseAsync } from "../../src/data/Codec.js";
import * as DC from "../../src/data/DC.js";
import { t, typedList, typedMap } from "../../src/data/descriptors.js";
import { Tensor, type TensorData } from "../../src/data/Tensor.js";
import { TensorRegion } from "../../src/data/TensorRegion.js";
import { Tru, TruTensor } from "../../src/data/Tru.js";
import { TruIdentifier } from "../../src/data/TruIdentifier.js";
import { Uuid } from "../../src/data/Uuid.js";
import { u8, u16, u32, u64 } from "../../src/data/widths.js";
import { EpPacketNotification } from "../../src/net/packets/EpPacketNotification.js";
import { EpPacketRequest } from "../../src/net/packets/EpPacketRequest.js";
import { EpConnection } from "../../src/protocol/EpConnection.js";
import { SharedPropertyPacket } from "../../src/protocol/SharedPropertyPacket.js";
import type { IResource } from "../../src/resource/IResource.js";
import { ResourceCursor } from "../../src/resource/ResourceCursor.js";
import {
  ResourceJournalBuffer,
  ResourceJournalEntryKind,
  ensureValidJournalQuery,
  type ResourceJournalEntry,
  type ResourceJournalPage,
  type ResourceJournalQuery,
} from "../../src/resource/ResourceJournal.js";

/**
 * Cross-implementation tensor vectors (docs/tensor-type.md, "Conformance").
 * The file is written by `tools/gen-tensor-fixture.mjs`; the .NET library reads
 * the same file. Every entry is checked in both directions: composing the
 * described value gives `hex`, and parsing `hex` gives the described value.
 * The JSON sections hold JSON text: `Tensor.toJSON` writes `json` exactly, and
 * `Tensor.fromJSON` reads it, the nested arrays of `jsonNested` and the texts
 * of `jsonReads`, and refuses every text of `jsonRejects`.
 * The region sections hold a tensor and a region of it: `copyRegion` gives
 * `region`, assigning `patch` gives `after`, and a region of `regionRejects`
 * fails with `message`. `notifications` holds whole packets of
 * `PropertyModified` and `PropertyRegionModified`: the composer of the shared
 * packet gives `packet` exactly, and `packet` parses to the described arguments.
 * The journal sections are for "Journaling region updates": `journalReplies`
 * holds replies to `QueryResourceJournal`, which the composer writes as
 * `payload` and the client reads as the described page; `journalScripts` holds
 * appends to a bounded journal, with what it retains afterwards and the state
 * of every property at every revision; `journalRejects` holds the queries a
 * journal refuses, with the text of the error.
 */

type ElementName =
  | "Bool"
  | "UInt8"
  | "Int8"
  | "UInt16"
  | "Int16"
  | "UInt32"
  | "Int32"
  | "Float32"
  | "UInt64"
  | "Int64"
  | "Float64"
  | "Float16";

interface TensorFixture {
  fixtureVersion: number;
  protocolVersion: number;
  producer: string;
  encoding: string;
  descriptors: Array<{
    name: string;
    element: ElementName;
    nullable: boolean;
    rank: number | null;
    sizes: Array<number | null>;
    hex: string;
  }>;
  tensors: Array<{ name: string; element: ElementName; shape: number[]; dataHex: string; hex: string }>;
  floatLists: Array<{ name: string; element: "Float32" | "Float64"; dataHex: string; hex: string }>;
  floatMaps: Array<{
    name: string;
    keys: number[];
    valueElement: "Float32" | "Float64";
    valuesHex: string;
    hex: string;
  }>;
  tensorLists: Array<{
    name: string;
    element: ElementName;
    items: Array<{ element: ElementName; shape: number[]; dataHex: string }>;
    hex: string;
  }>;
  rejects: Array<{ name: string; hex: string; reason: string }>;
  /** A tensor and the JSON text it is written as. */
  json: Array<{ name: string; element: ElementName; shape: number[]; dataHex: string; json: string }>;
  /** Nested arrays, as JSON text, and the tensor of `element` they are read as. */
  jsonNested: Array<{ name: string; element: ElementName; json: string; shape: number[]; dataHex: string }>;
  /** JSON text that a reader told `element` (null: told nothing) must refuse. */
  jsonRejects: Array<{ name: string; element: ElementName | null; json: string; reason: string }>;
  /** The object form in texts no writer here produces, and the tensor a reader told `declared` reads. */
  jsonReads: Array<{
    name: string;
    declared: ElementName | null;
    json: string;
    element: ElementName;
    shape: number[];
    dataHex: string;
  }>;
  /**
   * A region of a tensor. `whole`, `region`, `patch` and `after` are raw
   * little-endian elements in hex: the tensor, the region copied out of it,
   * other elements of the region's size, and the tensor once those are assigned.
   */
  regions: Array<{
    name: string;
    dtype: DtypeName;
    shape: number[];
    offset: number[];
    size: number[];
    whole: string;
    region: string;
    patch: string;
    after: string;
  }>;
  /** A region that does not exist in the tensor, and the text of the error. */
  regionRejects: Array<{
    name: string;
    dtype: DtypeName;
    shape: number[];
    offset: number[];
    size: number[];
    message: string;
  }>;
  /**
   * A notification as a node sends it. `action` is 0 (PropertyModified, `base`
   * and `offset` null) or 2 (PropertyRegionModified). `base` is the age the
   * property had before the region update, as a decimal string like `revision`.
   * `generation`, `data` and `packet` are hex; `packet` starts with the byte
   * 0x20 or 0x22.
   */
  notifications: Array<{
    name: string;
    action: 0 | 2;
    resourceId: number;
    generation: string;
    revision: string;
    recordedAt: string;
    index: number;
    base: string | null;
    offset: number[] | null;
    dtype: DtypeName;
    shape: number[];
    data: string;
    packet: string;
  }>;
  /**
   * A reply to `QueryResourceJournal`. `payload` is its nine arguments as one
   * list: the three cursors as generation and revision, `cursorExpired`,
   * `hasMore`, and the entries, each the list of generation, revision,
   * recordedAt, kind, memberIndex and value. The value of a kind 2 entry is the
   * list of the offset and the tensor.
   */
  journalReplies: Array<{
    name: string;
    oldestAvailable: JournalCursor;
    highWatermark: JournalCursor;
    next: JournalCursor;
    cursorExpired: boolean;
    hasMore: boolean;
    entries: Array<
      JournalCursor & { recordedAt: string; kind: 0 | 1 | 2; memberIndex: number; value: JournalValue }
    >;
    payload: string;
  }>;
  /**
   * Appends to a `ResourceJournalBuffer(maximumEntries, maximumBytes)`, one per
   * step, and what it holds afterwards. `whole` is the live tensor after the
   * change of a region step. `retained` is what a query from an empty cursor
   * returns, `propertyRevisions` the revisions it returns with `kind =
   * PropertyModified`, and `states` the answer to every state query.
   */
  journalScripts: Array<{
    name: string;
    maximumEntries: number;
    maximumBytes: number;
    generation: string;
    steps: Array<{
      op: "whole" | "region" | "event";
      revision: string;
      recordedAt: string;
      memberIndex: number;
      retain: boolean;
      value: JournalValue;
      whole: JournalTensor | null;
    }>;
    head: string;
    discardedThrough: string;
    oldestAvailable: string;
    retained: Array<{ revision: string; kind: 0 | 1 | 2; memberIndex: number; value: JournalValue }>;
    propertyRevisions: string[];
    states: Array<{
      memberIndex: number;
      throughRevision: string | null;
      cursorExpired: boolean;
      next: string;
      entry: { revision: string; recordedAt: string; value: JournalValue } | null;
    }>;
  }>;
  /** A query a journal refuses. `kind` and `memberIndex` are null when the query has none. */
  journalRejects: Array<{
    name: string;
    state: boolean;
    kind: 0 | 1 | 2 | null;
    memberIndex: number | null;
    message: string;
  }>;
}

interface JournalCursor {
  generation: string;
  revision: string;
}

interface JournalTensor {
  dtype: DtypeName;
  shape: number[];
  data: string;
}

/** A value in the journal sections: a tensor, a region of one, or a text. */
type JournalValue =
  | { tensor: JournalTensor }
  | { region: JournalTensor & { offset: number[] } }
  | { text: string };

/** The name of an element type in the JSON form, which the region sections use. */
type DtypeName = Lowercase<ElementName>;

const ELEMENT_OF: Record<DtypeName, ElementName> = {
  bool: "Bool",
  uint8: "UInt8",
  int8: "Int8",
  uint16: "UInt16",
  int16: "Int16",
  uint32: "UInt32",
  int32: "Int32",
  float32: "Float32",
  uint64: "UInt64",
  int64: "Int64",
  float64: "Float64",
  float16: "Float16",
};

const fixture = JSON.parse(
  readFileSync(new URL("./fixtures/tensor-v1.json", import.meta.url), "utf8"),
) as TensorFixture;

const bytes = (hex: string): Uint8Array => DC.fromHex(hex, null);

const NOT_A_STORED_TENSOR = "The bytes are not a stored tensor.";
const hex = (data: Uint8Array): string => DC.toHex(data);

/** The typed array a tensor of `element` is parsed into on this host. */
function arrayType(element: ElementName): new (buffer: ArrayBuffer) => TensorData {
  switch (element) {
    case "Bool":
    case "UInt8":
      return Uint8Array;
    case "Int8":
      return Int8Array;
    case "UInt16":
      return Uint16Array;
    case "Int16":
      return Int16Array;
    case "UInt32":
      return Uint32Array;
    case "Int32":
      return Int32Array;
    case "Float32":
      return Float32Array;
    case "UInt64":
      return BigUint64Array;
    case "Int64":
      return BigInt64Array;
    case "Float64":
      return Float64Array;
    case "Float16":
      return (
        (globalThis as { Float16Array?: new (buffer: ArrayBuffer) => TensorData }).Float16Array ??
        Uint16Array
      );
  }
}

/** The described tensor, built from the raw little-endian elements. */
function tensorOf(element: ElementName, shape: number[], dataHex: string): Tensor {
  const raw = bytes(dataHex);
  const buffer = new ArrayBuffer(raw.length);
  new Uint8Array(buffer).set(raw);
  // Float16 is given as bit patterns, which a Tensor accepts on every host.
  const Data = element === "Float16" ? Uint16Array : arrayType(element);
  return new Tensor(TruIdentifier[element], shape, new Data(buffer));
}

function expectTensor(
  value: unknown,
  expected: { element: ElementName; shape: number[]; dataHex: string },
): void {
  expect(value).toBeInstanceOf(Tensor);
  const tensor = value as Tensor;
  expect(TruIdentifier[tensor.element]).toBe(expected.element);
  expect(tensor.shape).toEqual(expected.shape);
  expect(tensor.data).toBeInstanceOf(arrayType(expected.element));
  expect(hex(tensor.toBytes())).toBe(expected.dataHex);
}

/** Bytes of one element. */
function elementWidth(element: ElementName): number {
  switch (element) {
    case "Bool":
    case "UInt8":
    case "Int8":
      return 1;
    case "UInt16":
    case "Int16":
    case "Float16":
      return 2;
    case "UInt32":
    case "Int32":
    case "Float32":
      return 4;
    default:
      return 8;
  }
}

function floats(element: "Float32" | "Float64", dataHex: string): Float32Array | Float64Array {
  const raw = bytes(dataHex);
  const buffer = new ArrayBuffer(raw.length);
  new Uint8Array(buffer).set(raw);
  return element === "Float32" ? new Float32Array(buffer) : new Float64Array(buffer);
}

/** The tensor a reader that is told `declared` (null: nothing) makes of a JSON text. */
function readJson(text: string, declared: ElementName | null): Tensor {
  return Tensor.fromJSON(JSON.parse(text), declared === null ? undefined : TruIdentifier[declared]);
}

const journalTensor = (value: JournalTensor): Tensor => tensorOf(ELEMENT_OF[value.dtype], value.shape, value.data);

/** A value of the journal sections as a journal entry holds it. */
function journalValue(value: JournalValue): unknown {
  if ("text" in value) return value.text;
  if ("tensor" in value) return journalTensor(value.tensor);
  return new TensorRegion(value.region.offset, journalTensor(value.region));
}

/** A value a journal gave, as the journal sections write it. */
function describeJournalValue(value: unknown): JournalValue {
  const describe = (tensor: Tensor): JournalTensor => ({
    dtype: TruIdentifier[tensor.element].toLowerCase() as DtypeName,
    shape: [...tensor.shape],
    data: hex(tensor.toBytes()),
  });
  if (typeof value === "string") return { text: value };
  if (value instanceof Tensor) return { tensor: describe(value) };
  if (value instanceof TensorRegion) {
    const { dtype, shape, data } = describe(value.value);
    return { region: { offset: [...value.offset], dtype, shape, data } };
  }
  throw new Error("A journal value of the fixture is a tensor, a region or a text.");
}

const journalCursor = (cursor: JournalCursor): ResourceCursor =>
  new ResourceCursor(new Uuid(bytes(cursor.generation)), BigInt(cursor.revision));

/** Same number, telling -0 from 0 and treating every NaN as equal. */
function expectSameNumbers(actual: unknown, expected: ArrayLike<number>): void {
  expect(Array.isArray(actual)).toBe(true);
  const list = actual as number[];
  expect(list.length).toBe(expected.length);
  for (let i = 0; i < expected.length; i++) expect(Object.is(list[i], expected[i])).toBe(true);
}

describe("tensor conformance fixture (tensor-v1.json)", () => {
  it("is the fixture this library version produces", () => {
    expect(fixture.fixtureVersion).toBe(1);
    expect(fixture.protocolVersion).toBe(2);
    expect(fixture.encoding).toBe("tensor");
  });

  it("contains the two examples of the document", () => {
    // Tensor<Float32>[*,768]
    expect(fixture.descriptors.map((d) => d.hex)).toContain("490a02ffffffff00030000");
    // Tensor<Float32>[2,3] holding 0.5, 0.25, 1, 2, 3, 4: "88 23", the 11-byte
    // descriptor and 24 bytes of elements.
    expect(fixture.tensors.map((d) => d.hex)).toContain(
      "8823" + "490a020200000003000000" + "0000003f0000803e0000803f" + "000000400000404000008040",
    );
  });

  it("covers every element type and every required case", () => {
    expect(new Set(fixture.tensors.map((d) => d.element)).size).toBe(12);
    for (const rank of [0, 1, 3])
      expect(new Set(fixture.tensors.filter((d) => d.shape.length === rank).map((d) => d.element)).size).toBe(12);
    expect(new Set(fixture.descriptors.map((d) => d.element)).size).toBe(12);
    for (const rank of [0, 1, 3, 8, null])
      expect(fixture.descriptors.some((d) => d.rank === rank)).toBe(true);
    expect(fixture.descriptors.some((d) => d.nullable)).toBe(true);
    expect(fixture.tensors.some((d) => d.shape.includes(0))).toBe(true);
  });

  it("contains the JSON example of the document, and every element type and rank in JSON", () => {
    expect(fixture.json.map((d) => d.json)).toContain(
      '{"dtype":"float32","shape":[2,3],"data":"AAAAPwAAgD4AAIA/AAAAQAAAQEAAAIBA"}',
    );
    for (const rank of [0, 1, 3])
      expect(new Set(fixture.json.filter((d) => d.shape.length === rank).map((d) => d.element)).size).toBe(12);
    for (const rank of [0, 1, 2, 3])
      expect(
        new Set(fixture.jsonNested.filter((d) => d.shape.length === rank).map((d) => d.element)).size,
      ).toBe(12);
    // Base64 with two, one and no padding characters.
    for (const padding of [/[^=]==",?\}$/, /[^=]=",?\}$/, /[^="]",?\}$/])
      expect(fixture.json.some((d) => padding.test(d.json))).toBe(true);
    expect(fixture.jsonNested.map((d) => d.json)).toEqual(expect.arrayContaining(["[]", "[[],[]]"]));
    expect(fixture.jsonRejects.some((d) => d.element === null)).toBe(true);
  });

  describe("descriptors", () => {
    it.each(fixture.descriptors)("$name", (entry) => {
      const tru = new TruTensor(
        TruIdentifier[entry.element],
        entry.nullable,
        entry.rank === null ? null : entry.sizes,
      );
      expect(hex(tru.compose())).toBe(entry.hex);

      const parsed = Tru.parseSync(bytes(entry.hex), 0);
      expect(parsed.size).toBe(entry.hex.length / 2);
      expect(parsed.value).toBeInstanceOf(TruTensor);
      const tensor = parsed.value as TruTensor;
      expect(TruIdentifier[tensor.element.identifier]).toBe(entry.element);
      expect(tensor.nullable).toBe(entry.nullable);
      expect(tensor.rank).toBe(entry.rank);
      expect([...tensor.sizes]).toEqual(entry.sizes);
      expect(tensor.match(tru)).toBe(true);
    });
  });

  describe("tensors", () => {
    it.each(fixture.tensors)("$name", async (entry) => {
      expect(hex(compose(tensorOf(entry.element, entry.shape, entry.dataHex)))).toBe(entry.hex);

      const parsed = parse(bytes(entry.hex));
      expectTensor(parsed, entry);

      const viaAsync = await parseAsync(bytes(entry.hex), 0, null, undefined, null);
      expect(viaAsync.length).toBe(entry.hex.length / 2);
      expectTensor(viaAsync.value, entry);
    });
  });

  // docs/tensor-type.md, "Stores": a stored tensor is the same bytes, written and read
  // without a connection or a warehouse.
  describe("tensors, as a store keeps them", () => {
    const refusal = (data: Uint8Array): unknown => {
      try {
        Tensor.parse(data);
      } catch (error) {
        return error;
      }
      throw new Error("The bytes were read as a tensor.");
    };
    const expectRefused = (data: Uint8Array): void => {
      const error = refusal(data);
      expect(error).toBeInstanceOf(Error);
      expect((error as Error).message).toBe(NOT_A_STORED_TENSOR);
    };

    it.each(fixture.tensors)("$name", (entry) => {
      const tensor = tensorOf(entry.element, entry.shape, entry.dataHex);
      const stored = tensor.compose();
      expect(hex(stored)).toBe(entry.hex);

      const read = Tensor.parse(bytes(entry.hex));
      expectTensor(read, entry);
      // Its own elements: not the bytes it was read from, and not the tensor that was stored.
      expect(read.data.buffer).not.toBe(stored.buffer);
      expect(hex(read.compose())).toBe(entry.hex);

      // The bytes inside a larger buffer, as a store that read a row hands them over.
      const framed = new Uint8Array(stored.length + 5);
      framed.set(stored, 3);
      expectTensor(Tensor.parse(framed.subarray(3, 3 + stored.length)), entry);

      // One byte more or one byte less is not a tensor.
      const longer = new Uint8Array(stored.length + 1);
      longer.set(stored);
      expectRefused(longer);
      expectRefused(stored.subarray(0, stored.length - 1));
    });

    it("refuses whatever is not exactly one tensor", () => {
      const stored = bytes(fixture.tensors.find((entry) => entry.element === "Float32" && entry.shape.join() === "2,3")!.hex);
      expectTensor(Tensor.parse(stored), { element: "Float32", shape: [2, 3], dataHex: hex(stored.subarray(13)) });

      expectRefused(new Uint8Array(0));
      // A packed float list, an integer, a text, a list holding a tensor, a descriptor alone.
      for (const entry of fixture.floatLists) expectRefused(bytes(entry.hex));
      expectRefused(compose(5));
      expectRefused(compose("tensor"));
      expectRefused(compose(null));
      expectRefused(compose([Tensor.parse(stored)]));
      for (const entry of fixture.tensorLists) expectRefused(bytes(entry.hex));
      expectRefused(compose(new TruTensor(TruIdentifier.Float32, false, [2, 3])));
      // Cut short anywhere: in the length, in the descriptor, in the elements.
      for (let length = 1; length < stored.length; length++) expectRefused(stored.subarray(0, length));
      // Two tensors one after the other.
      const twice = new Uint8Array(stored.length * 2);
      twice.set(stored);
      twice.set(stored, stored.length);
      expectRefused(twice);
      // The reason stays with the error.
      expect((refusal(bytes(fixture.rejects[0].hex)) as Error).message).toBe(NOT_A_STORED_TENSOR);
    });

    it.each(fixture.rejects)("refuses $name", (entry) => {
      expectRefused(bytes(entry.hex));
    });
  });

  describe("float lists", () => {
    it.each(fixture.floatLists)("$name", async (entry) => {
      const values = floats(entry.element, entry.dataHex);
      const element = entry.element === "Float32" ? t.f32 : t.f64;

      // A typed array carries every bit pattern, NaN payloads included.
      expect(hex(compose(typedList(element, values)))).toBe(entry.hex);

      // The parser returns the number[] it has always returned.
      const parsed = parse(bytes(entry.hex));
      expectSameNumbers(parsed, values);
      expectSameNumbers((await parseAsync(bytes(entry.hex), 0, null, undefined, null)).value, values);

      // A number[] gives the same bytes, except that it cannot hold a NaN payload.
      if (!(parsed as number[]).some(Number.isNaN))
        expect(hex(compose(typedList(element, parsed as number[])))).toBe(entry.hex);
    });
  });

  describe("float maps", () => {
    it.each(fixture.floatMaps)("$name", async (entry) => {
      const values = floats(entry.valueElement, entry.valuesHex);
      expect(values.length).toBe(entry.keys.length);
      const map = typedMap(
        t.i32,
        entry.valueElement === "Float32" ? t.f32 : t.f64,
        entry.keys.map((key, index) => [key, values[index]] as const),
      );
      expect(hex(compose(map))).toBe(entry.hex);

      for (const parsed of [
        parse(bytes(entry.hex)),
        (await parseAsync(bytes(entry.hex), 0, null, undefined, null)).value,
      ]) {
        expect(parsed).toBeInstanceOf(Map);
        const decoded = parsed as Map<number, number>;
        expect([...decoded.keys()]).toEqual(entry.keys);
        expectSameNumbers([...decoded.values()], values);
      }
    });
  });

  describe("lists of tensors", () => {
    it.each(fixture.tensorLists)("$name", async (entry) => {
      // TypedList<Tensor<element>> with any rank.
      const list = typedList(
        new TruTensor(TruIdentifier[entry.element]),
        entry.items.map((item) => tensorOf(item.element, item.shape, item.dataHex)),
      );
      expect(hex(compose(list))).toBe(entry.hex);

      for (const parsed of [
        parse(bytes(entry.hex)),
        (await parseAsync(bytes(entry.hex), 0, null, undefined, null)).value,
      ]) {
        expect(Array.isArray(parsed)).toBe(true);
        const decoded = parsed as unknown[];
        expect(decoded.length).toBe(entry.items.length);
        entry.items.forEach((item, index) => expectTensor(decoded[index], item));
      }
    });
  });

  describe("JSON, written and read back", () => {
    it.each(fixture.json)("$name", (entry) => {
      const tensor = tensorOf(entry.element, entry.shape, entry.dataHex);
      expect(JSON.stringify(tensor)).toBe(entry.json);
      expect(tensor.toJSON()).toEqual(JSON.parse(entry.json));

      expectTensor(readJson(entry.json, null), entry);
      expectTensor(readJson(entry.json, entry.element), entry);
    });
  });

  describe("JSON, nested arrays", () => {
    it.each(fixture.jsonNested)("$name", (entry) => {
      expectTensor(readJson(entry.json, entry.element), entry);
    });
  });

  describe("JSON, the object form as a reader takes it", () => {
    it.each(fixture.jsonReads)("$name", (entry) => {
      expectTensor(readJson(entry.json, entry.declared), entry);
    });
  });

  describe("JSON, rejections", () => {
    it.each(fixture.jsonRejects)("$name", (entry) => {
      // The text is JSON; it is the tensor reader that refuses it.
      expect(() => JSON.parse(entry.json) as unknown).not.toThrow();
      expect(() => readJson(entry.json, entry.element)).toThrow();
    });
  });

  describe("rejections", () => {
    it.each(fixture.rejects)("$name", async (entry) => {
      expect(() => parse(bytes(entry.hex))).toThrow();
      await expect(parseAsync(bytes(entry.hex), 0, null, undefined, null)).rejects.toThrow();
    });
  });

  it("covers every required case of regions and notifications", () => {
    const product = (sizes: number[]): number => sizes.reduce((a, b) => a * b, 1);
    for (const section of [fixture.regions, fixture.regionRejects, fixture.notifications])
      expect(new Set(section.map((d) => d.name)).size).toBe(section.length);

    expect(new Set(fixture.regions.map((d) => d.dtype)).size).toBe(12);
    for (const rank of [0, 1, 2, 3, 8]) expect(fixture.regions.some((d) => d.shape.length === rank)).toBe(true);
    // The whole tensor, an empty region, one row of a matrix, one column.
    expect(fixture.regions.some((d) => d.shape.length > 0 && d.size.join() === d.shape.join())).toBe(true);
    expect(fixture.regions.some((d) => product(d.size) === 0 && product(d.shape) > 0)).toBe(true);
    expect(fixture.regions.some((d) => d.shape.length === 2 && d.size[0] === 1 && d.size[1] === d.shape[1])).toBe(true);
    expect(fixture.regions.some((d) => d.shape.length === 2 && d.size[1] === 1 && d.size[0] === d.shape[0])).toBe(true);

    expect(fixture.regionRejects[0].message).toBe(
      "Tensor<Float32>[2,3] has no region of size [1,4] at offset [1,0].",
    );
    expect(fixture.regionRejects.some((d) => d.offset.length < d.shape.length)).toBe(true);
    expect(fixture.regionRejects.some((d) => d.offset.length > d.shape.length)).toBe(true);
    expect(fixture.regionRejects.some((d) => d.offset.some((start) => start < 0))).toBe(true);

    for (const action of [0, 2]) {
      const entries = fixture.notifications.filter((d) => d.action === action);
      expect(entries.some((d) => product(d.shape) === 0)).toBe(true);
      expect(entries.some((d) => d.shape.length === 0)).toBe(true);
      expect(entries.some((d) => d.data.length / 2 > 255)).toBe(true);
      expect(entries.some((d) => BigInt(d.revision) > 0xffffffffn)).toBe(true);
      expect(entries.some((d) => d.resourceId > 0xffff)).toBe(true);
      expect(entries.every((d) => (d.offset === null) === (action === 0))).toBe(true);
      expect(entries.every((d) => (d.base === null) === (action === 0))).toBe(true);
    }
    // What a region builds on: nothing, the revision before its own, and one past 32 bits.
    const bases = fixture.notifications.filter((d) => d.base !== null);
    expect(bases.some((d) => d.base === "0")).toBe(true);
    expect(bases.some((d) => BigInt(d.base!) === BigInt(d.revision) - 1n)).toBe(true);
    expect(bases.some((d) => BigInt(d.base!) > 0xffffffffn)).toBe(true);
    expect(bases.every((d) => BigInt(d.base!) < BigInt(d.revision))).toBe(true);
    for (const [low, high] of [[0x100n, 0xffffn], [0x10000n, 0xffffffffn]])
      expect(bases.some((d) => BigInt(d.base!) >= low && BigInt(d.base!) <= high)).toBe(true);
    expect(fixture.notifications.some((d) => d.data.length / 2 > 65535)).toBe(true);
    expect(fixture.notifications.some((d) => d.resourceId > 0xff && d.resourceId <= 0xffff)).toBe(true);
    expect(fixture.notifications.some((d) => d.index > 127)).toBe(true);
    // A member index is 16 bits wide: two bytes from 256 on, in a whole value and in a region.
    for (const index of [256, 65535])
      for (const action of [0, 2])
        expect(fixture.notifications.some((d) => d.index === index && d.action === action)).toBe(true);
  });

  describe("regions", () => {
    it.each(fixture.regions)("$name", (entry) => {
      const element = ELEMENT_OF[entry.dtype];
      const whole = tensorOf(element, entry.shape, entry.whole);

      const copied = whole.copyRegion(entry.offset, entry.size);
      expect(copied.element).toBe(whole.element);
      expect(copied.shape).toEqual(entry.size);
      // A Float16 tensor keeps the representation it has: here, bit patterns.
      expect(copied.data.constructor).toBe(whole.data.constructor);
      expect(hex(copied.toBytes())).toBe(entry.region);

      const region = new TensorRegion(entry.offset, tensorOf(element, entry.size, entry.patch));
      expect(region.fitsInto(whole)).toBe(true);
      whole.assignRegion(region);
      expect(hex(whole.toBytes())).toBe(entry.after);
      expect(whole.shape).toEqual(entry.shape);

      // The copy is not a view of the tensor, and the region can be read back.
      expect(hex(copied.toBytes())).toBe(entry.region);
      expect(hex(whole.copyRegion(entry.offset, entry.size).toBytes())).toBe(entry.patch);
    });
  });

  describe("regions that do not exist", () => {
    it.each(fixture.regionRejects)("$name", (entry) => {
      const element = ELEMENT_OF[entry.dtype];
      const width = elementWidth(element);
      const count = entry.shape.reduce((a, b) => a * b, 1);
      const before = "01".repeat(count * width);
      const whole = tensorOf(element, entry.shape, before);

      let thrown: unknown;
      try {
        whole.copyRegion(entry.offset, entry.size);
      } catch (error) {
        thrown = error;
      }
      expect(thrown).toBeInstanceOf(RangeError);
      expect((thrown as Error).message).toBe(entry.message);

      // Assigning a region of that size at that offset fails with the same
      // text and changes nothing. A region is not made of a negative offset or
      // size, nor of an offset and a size of different ranks.
      const makes =
        entry.offset.length === entry.size.length &&
        entry.offset.every((start) => start >= 0) &&
        entry.size.every((extent) => extent >= 0);
      if (!makes) return;
      const elements = entry.size.reduce((a, b) => a * b, 1);
      const region = new TensorRegion(entry.offset, tensorOf(element, entry.size, "00".repeat(elements * width)));
      expect(region.fitsInto(whole)).toBe(false);
      expect(() => whole.assignRegion(region)).toThrow(entry.message);
      expect(hex(whole.toBytes())).toBe(before);
    });
  });

  describe("notifications", () => {
    it.each(fixture.notifications)("$name", (entry) => {
      const element = ELEMENT_OF[entry.dtype];
      const action =
        entry.action === 2 ? EpPacketNotification.PropertyRegionModified : EpPacketNotification.PropertyModified;
      expect(entry.action).toBe(action);
      const generation = bytes(entry.generation);
      const cursor = new ResourceCursor(new Uuid(generation), BigInt(entry.revision));
      const recordedAt = new Date(entry.recordedAt);
      expect(recordedAt.toISOString()).toBe(entry.recordedAt);
      const tensor = tensorOf(element, entry.shape, entry.data);
      const offset = entry.offset ?? undefined;
      const base = BigInt(entry.base ?? "0");

      // The packet every connection shares.
      const shared = new SharedPropertyPacket(entry.resourceId, entry.index, tensor, offset, cursor, recordedAt, base);
      expect(shared.isRegion).toBe(entry.action === 2);
      expect(hex(shared.get())).toBe(entry.packet);
      expect(shared.get()).toBe(shared.get());

      // The general composer gives the same bytes for the same arguments.
      const args: unknown[] = [u32(entry.resourceId), generation, u64(cursor.revision), recordedAt, u16(entry.index)];
      if (entry.offset) args.push(u64(base), typedList(t.u32, entry.offset));
      args.push(tensor);
      expect(entry.packet.slice(0, 2)).toBe(entry.action === 2 ? "22" : "20");
      expect(hex(compose(args))).toBe(entry.packet.slice(2));

      // And the packet parses to those arguments.
      const parsed = parse(bytes(entry.packet), 1) as unknown[];
      expect(parsed).toHaveLength(entry.offset ? 8 : 6);
      expect(Number(parsed[0])).toBe(entry.resourceId);
      expect(hex(parsed[1] as Uint8Array)).toBe(entry.generation);
      expect(BigInt(parsed[2] as number | bigint)).toBe(BigInt(entry.revision));
      expect(parsed[3]).toBeInstanceOf(Date);
      expect((parsed[3] as Date).toISOString()).toBe(entry.recordedAt);
      expect(Number(parsed[4])).toBe(entry.index);
      if (entry.offset) {
        expect(BigInt(parsed[5] as number | bigint)).toBe(base);
        expect(parsed[6]).toEqual(entry.offset);
      }
      expectTensor(parsed[parsed.length - 1], { element, shape: entry.shape, dataHex: entry.data });
    });
  });

  it("covers every required case of the journal", () => {
    for (const section of [fixture.journalReplies, fixture.journalScripts, fixture.journalRejects])
      expect(new Set(section.map((d) => d.name)).size).toBe(section.length);

    const replies = fixture.journalReplies;
    const entries = replies.flatMap((d) => d.entries);
    expect(replies.some((d) => d.entries.length === 0 && !d.cursorExpired)).toBe(true);
    expect(replies.some((d) => d.cursorExpired && d.entries.length === 0)).toBe(true);
    expect(replies.some((d) => d.cursorExpired && d.entries.length > 0)).toBe(true);
    expect(replies.some((d) => d.hasMore)).toBe(true);
    // One reply holds a whole value, an event and a region.
    expect(replies.some((d) => [0, 1, 2].every((kind) => d.entries.some((entry) => entry.kind === kind)))).toBe(true);
    // A state reply: one whole value, at a revision before the one asked for.
    expect(
      replies.some(
        (d) => d.entries.length === 1 && d.entries[0].kind === 0 && BigInt(d.entries[0].revision) < BigInt(d.next.revision),
      ),
    ).toBe(true);
    const regions = entries.flatMap((entry) => ("region" in entry.value ? [entry.value.region] : []));
    for (const rank of [0, 1, 2, 3]) expect(regions.some((region) => region.offset.length === rank)).toBe(true);
    expect(new Set(regions.map((region) => region.dtype)).size).toBeGreaterThanOrEqual(2);
    expect(entries.every((entry) => (entry.kind === 2) === "region" in entry.value)).toBe(true);
    expect(entries.some((entry) => BigInt(entry.revision) > 0xffffffffn)).toBe(true);

    const scripts = fixture.journalScripts;
    const steps = scripts.flatMap((d) => d.steps);
    // Every step is in order and names what its kind needs.
    for (const script of scripts) {
      expect(script.steps.map((step) => step.revision)).toEqual(script.steps.map((_, at) => String(at + 1)));
      expect(script.head).toBe(String(script.steps.length));
    }
    expect(steps.every((step) => (step.op === "region") === (step.whole !== null))).toBe(true);
    expect(steps.every((step) => (step.op === "region") === "region" in step.value)).toBe(true);
    expect(steps.some((step) => !step.retain)).toBe(true);
    expect(steps.some((step) => step.op === "whole" && "text" in step.value)).toBe(true);
    // Nothing discarded; discarded by the bound on entries; discarded by the bound on bytes.
    expect(scripts.some((d) => d.discardedThrough === "0" && d.retained.some((entry) => entry.kind === 2))).toBe(true);
    expect(scripts.some((d) => d.discardedThrough !== "0" && d.retained.length === d.maximumEntries)).toBe(true);
    expect(scripts.some((d) => d.discardedThrough !== "0" && d.retained.length < d.maximumEntries)).toBe(true);
    // A region step that the journal holds as a whole value.
    expect(
      scripts.some((d) =>
        d.steps.some(
          (step) => step.op === "region" && d.retained.some((entry) => entry.revision === step.revision && entry.kind === 0),
        ),
      ),
    ).toBe(true);
    // A state that is built from discarded entries, one that has expired, and one of no change.
    expect(
      scripts.some((d) =>
        d.states.some((state) => state.entry !== null && BigInt(state.entry.revision) <= BigInt(d.discardedThrough)),
      ),
    ).toBe(true);
    const states = scripts.flatMap((d) => d.states);
    expect(states.some((state) => state.cursorExpired)).toBe(true);
    expect(states.every((state) => !state.cursorExpired || state.entry === null)).toBe(true);
    expect(states.some((state) => !state.cursorExpired && state.entry === null && state.next !== "0")).toBe(true);
    expect(states.some((state) => state.entry !== null && "text" in state.entry.value)).toBe(true);
    // Properties and events are numbered separately: a script uses one index for both.
    expect(
      scripts.some((d) =>
        d.steps.some((step) => step.op === "event" && d.steps.some((other) => other.op !== "event" && other.memberIndex === step.memberIndex)),
      ),
    ).toBe(true);

    expect(new Set(fixture.journalRejects.map((d) => d.message)).size).toBe(2);
  });

  describe("journal replies", () => {
    it.each(fixture.journalReplies)("$name", async (entry) => {
      // The reply as a node composes it.
      const wire = (cursor: JournalCursor): unknown[] => [bytes(cursor.generation), u64(BigInt(cursor.revision))];
      const args: unknown[] = [
        ...wire(entry.oldestAvailable),
        ...wire(entry.highWatermark),
        ...wire(entry.next),
        entry.cursorExpired,
        entry.hasMore,
        entry.entries.map((item) => [
          ...wire(item),
          new Date(item.recordedAt),
          u8(item.kind),
          u16(item.memberIndex),
          "region" in item.value
            ? [typedList(t.u32, item.value.region.offset), journalTensor(item.value.region)]
            : journalValue(item.value),
        ]),
      ];
      expect(hex(compose(args))).toBe(entry.payload);

      // And as the client reads it: a connection whose request is answered with the payload.
      const connection = new EpConnection();
      const sent: unknown[][] = [];
      connection.sendRequest = (...request: unknown[]) => {
        sent.push(request);
        return AsyncReply.fromResult(parse(bytes(entry.payload)));
      };
      const page: ResourceJournalPage = await connection.queryResourceJournal(7, { state: entry.name.startsWith("state-"), memberIndex: 3 });

      // The request has ten arguments, the last of them `State`.
      expect(sent).toHaveLength(1);
      expect(sent[0][0]).toBe(EpPacketRequest.QueryResourceJournal);
      expect(sent[0]).toHaveLength(11);
      expect(sent[0][10]).toBe(entry.name.startsWith("state-"));

      const read = (cursor: ResourceCursor): JournalCursor => ({
        generation: hex(cursor.generation.data),
        revision: String(cursor.revision),
      });
      expect(read(page.oldestAvailable)).toEqual(entry.oldestAvailable);
      expect(read(page.highWatermark)).toEqual(entry.highWatermark);
      expect(read(page.next)).toEqual(entry.next);
      expect(page.cursorExpired).toBe(entry.cursorExpired);
      expect(page.hasMore).toBe(entry.hasMore);
      expect(
        page.entries.map((item) => ({
          ...read(item.cursor),
          recordedAt: item.recordedAt.toISOString(),
          kind: item.kind,
          memberIndex: item.memberIndex,
          value: describeJournalValue(item.value),
        })),
      ).toEqual(entry.entries);
      for (const item of page.entries) {
        expect(item.value instanceof TensorRegion).toBe(item.kind === ResourceJournalEntryKind.PropertyRegionModified);
        expect(item.wholeValue).toBeUndefined();
      }
    });
  });

  describe("journal scripts", () => {
    const kinds = {
      whole: ResourceJournalEntryKind.PropertyModified,
      region: ResourceJournalEntryKind.PropertyRegionModified,
      event: ResourceJournalEntryKind.EventOccurred,
    };

    it.each(fixture.journalScripts)("$name", (script) => {
      const journal = new ResourceJournalBuffer(script.maximumEntries, script.maximumBytes);
      const resource = {} as IResource;
      const at = (revision: string | bigint): ResourceCursor =>
        journalCursor({ generation: script.generation, revision: String(revision) });
      const head = BigInt(script.head);
      const discardedThrough = BigInt(script.discardedThrough);

      // The live tensors of the node, which it goes on changing after every append.
      const live: Tensor[] = [];
      for (const step of script.steps) {
        const entry: ResourceJournalEntry = {
          cursor: at(step.revision),
          recordedAt: new Date(step.recordedAt),
          kind: kinds[step.op],
          memberIndex: step.memberIndex,
          value: journalValue(step.value),
        };
        if (step.whole) entry.wholeValue = journalTensor(step.whole);
        expect(journal.appendJournalEntry(resource, entry, step.retain)).toBe(true);
        if (step.op === "whole" && entry.value instanceof Tensor) live.push(entry.value);
        if (entry.wholeValue instanceof Tensor) live.push(entry.wholeValue);
        for (const tensor of live) new Uint8Array(tensor.data.buffer).fill(0xee);
      }

      const page = journal.queryJournal(resource, { limit: 10000 });
      expect(
        page.entries.map((entry) => ({
          revision: String(entry.cursor.revision),
          kind: entry.kind,
          memberIndex: entry.memberIndex,
          value: describeJournalValue(entry.value),
        })),
      ).toEqual(script.retained);
      expect(page.entries.every((entry) => entry.wholeValue === undefined)).toBe(true);
      expect(page.hasMore).toBe(false);
      expect(page.highWatermark.equals(at(head))).toBe(true);
      expect(page.next.equals(at(head))).toBe(true);
      expect(page.oldestAvailable.equals(at(script.oldestAvailable))).toBe(true);

      // A cursor expires when what follows it was discarded, and only then.
      expect(page.cursorExpired).toBe(discardedThrough > 0n);
      expect(journal.queryJournal(resource, { after: at(discardedThrough) }).cursorExpired).toBe(false);
      if (discardedThrough > 0n)
        expect(journal.queryJournal(resource, { after: at(discardedThrough - 1n) }).cursorExpired).toBe(true);

      // `PropertyModified` selects whole values and regions.
      const properties = journal.queryJournal(resource, {
        kind: ResourceJournalEntryKind.PropertyModified,
        limit: 10000,
      });
      expect(properties.entries.map((entry) => String(entry.cursor.revision))).toEqual(script.propertyRevisions);
      const events = journal.queryJournal(resource, { kind: ResourceJournalEntryKind.EventOccurred, limit: 10000 });
      expect(events.entries.map((entry) => String(entry.cursor.revision))).toEqual(
        script.retained.filter((entry) => entry.kind === 1).map((entry) => entry.revision),
      );

      // Every state, asked twice: answering one leaves the journal as it was.
      for (let round = 0; round < 2; round++)
        for (const state of script.states) {
          const query: ResourceJournalQuery = { state: true, memberIndex: state.memberIndex };
          if (state.throughRevision !== null) query.throughRevision = BigInt(state.throughRevision);
          const answer = journal.queryJournal(resource, query);
          const where = `property ${state.memberIndex} through ${state.throughRevision}`;
          expect(answer.cursorExpired, where).toBe(state.cursorExpired);
          expect(answer.next.equals(at(state.next)), where).toBe(true);
          expect(answer.hasMore, where).toBe(false);
          expect(answer.highWatermark.equals(at(head)), where).toBe(true);
          expect(answer.oldestAvailable.equals(at(script.oldestAvailable)), where).toBe(true);
          if (state.entry === null) {
            expect(answer.entries, where).toHaveLength(0);
            continue;
          }
          expect(answer.entries, where).toHaveLength(1);
          const [entry] = answer.entries;
          expect(entry.kind, where).toBe(ResourceJournalEntryKind.PropertyModified);
          expect(entry.memberIndex, where).toBe(state.memberIndex);
          expect(entry.cursor.equals(at(state.entry.revision)), where).toBe(true);
          expect(entry.recordedAt.toISOString(), where).toBe(state.entry.recordedAt);
          expect(describeJournalValue(entry.value), where).toEqual(state.entry.value);
          expect(entry.wholeValue, where).toBeUndefined();
        }

      // The retained entries are what they were before the states were asked for.
      expect(
        journal.queryJournal(resource, { limit: 10000 }).entries.map((entry) => describeJournalValue(entry.value)),
      ).toEqual(script.retained.map((entry) => entry.value));
    });
  });

  describe("journal queries that are refused", () => {
    it.each(fixture.journalRejects)("$name", (entry) => {
      const query: ResourceJournalQuery = { state: entry.state };
      if (entry.kind !== null) query.kind = entry.kind;
      if (entry.memberIndex !== null) query.memberIndex = entry.memberIndex;

      expect(() => ensureValidJournalQuery(query)).toThrow(RangeError);
      let thrown: unknown;
      try {
        new ResourceJournalBuffer().queryJournal({} as IResource, query);
      } catch (error) {
        thrown = error;
      }
      expect(thrown).toBeInstanceOf(RangeError);
      expect((thrown as Error).message).toBe(entry.message);
    });
  });
});
