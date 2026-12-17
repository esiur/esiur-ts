// Generates test/conformance/fixtures/tensor-v1.json, the vectors every Esiur
// library checks its tensor codec against (docs/tensor-type.md, "Conformance").
//
//   npm run build && node tools/gen-tensor-fixture.mjs
//
// Each vector is encoded twice: by the reference encoder in this file, which
// follows the document byte by byte and knows nothing about the library, and by
// the built library (dist/index.js). The file is written only when the two
// agree on every vector, so it is not merely a recording of what the library
// does. test/conformance/tensor-fixtures.test.ts then checks the sources
// against the file in both directions.
//
// The JSON sections (json, jsonNested, jsonReads, jsonRejects) are checked the
// same way: a reference writer and a reference reader in this file, which know
// the rules and not the library, have to agree with Tensor.toJSON and
// Tensor.fromJSON on every vector.
//
// The region sections (regions, regionRejects) hold a tensor, a region of it
// and what copying and assigning that region give; the reference here indexes
// one element at a time. The notifications section holds whole packets of
// PropertyModified and PropertyRegionModified, composed by the reference
// encoder and by the library's general composer.
//
// The journal sections (journalReplies, journalScripts, journalRejects) are
// for "Journaling region updates": replies to QueryResourceJournal as bytes,
// and sequences of appends to a bounded journal with what it then retains and
// the state of every property at every revision. The reference here keeps no
// regions at all: it knows the whole value after every step, because the
// script says it, and the journal has to arrive at the same tensors by
// folding regions into whole values.
//
// The sections for tensors beyond one packet (heads, headRejects, chunkPlans,
// regionReads: docs/tensor-large.md), for region writes (regionWrites:
// docs/tensor-region-writes.md) and for regions on reattach (regionLogs,
// reattach: docs/tensor-reattach.md) hold arguments as bytes, and two rules
// that are no bytes at all: how a box is cut into chunks, and what a change
// log holds and answers. Both rules are written a second time in this file.
//
// The lease sections (leasedCalls, leasedReplies, leaseReads, leaseChoices,
// leaseRejects, leaseScripts: docs/tensor-arguments.md) hold whole packets:
// call requests and Leased replies with heads and their lease ids, lease reads
// and ends, which tensors a sender leases, the messages a receiver refuses and
// packet sequences with the outcome the connection gives them.
//
// The callDeadlines section (docs/call-deadline.md) holds whole call requests that end in a
// Deadline, and the ones a node refuses for it.
//
// The stream sections (streamItems, streamItemRejects, pulls, pullRejects: docs/stream-items.md)
// hold whole Chunk replies and PullStream requests, and the ones a reader refuses.
//
// The token sections (tokenDerivations, tokenIdRejects, tokenHandshakes, tokenRequests,
// tokenReplies: docs/session-token.md of esiur-dotnet) hold the values a session token is made
// of, texts that are no id, a whole token-sha3-v1 handshake with fixed nonces, and the packets of
// `Token`. The hashes of the reference are Node's, not the library's.
//
// The quantized sections (wellKnown, quantized, quantizedAccepts, quantizedRejects,
// quantizedFields: docs/tensor-quantized.md) hold the built-in definition of
// Esiur.QuantizedTensor and records of it with their bytes, fields and dequantized values; the
// reference here composes them byte by byte and dequantizes them element by
// element in the document's evaluation order.
//
// The ragged sections (raggedDescriptors, ragged, raggedRejects, raggedAccepts, raggedJson,
// raggedCasting: docs/tensor-ragged.md) hold ragged descriptors and values with their bytes and
// JSON text, the bytes and messages a parser refuses, which declarations accept which values, and
// what the casting rules make of lists. Entries of existing sections whose value is ragged write a
// ragged dimension as "~" and carry `offsets`, one list per ragged dimension. The reference encoder
// for them is the "ragged reference encoder" below, which later ragged entries reuse.

import { mkdirSync, writeFileSync } from "node:fs";
import { dirname } from "node:path";
import { fileURLToPath } from "node:url";

const lib = await import(new URL("../dist/index.js", import.meta.url).href);
const { Codec, Tensor, TensorRegion, Tru, TruIdentifier, TruTensor, t, typedList, typedMap, u8, u16, u32: uint32, u64 } = lib;
const { castToDeclared, float8E4M3FromNumber, float8E4M3ToNumber, float8E5M2FromNumber, float8E5M2ToNumber } = lib;
const { ResourceCursor, ResourceJournalBuffer, ResourceJournalEntryKind, Uuid } = lib;
const { RaggedTensor, TruRagged, describeTensorMismatch } = lib;

if (new Uint8Array(new Uint16Array([1]).buffer)[0] !== 1)
  throw new Error("Run the generator on a little-endian host.");

// ---- reference encoder ----------------------------------------------------

/** Element name -> [TRU identifier, bytes per element], as in the document's table. */
const ELEMENTS = {
  Bool: [0x02, 1],
  UInt8: [0x03, 1],
  Int8: [0x04, 1],
  UInt16: [0x06, 2],
  Int16: [0x07, 2],
  UInt32: [0x08, 4],
  Int32: [0x09, 4],
  Float32: [0x0a, 4],
  UInt64: [0x0b, 8],
  Int64: [0x0c, 8],
  Float64: [0x0d, 8],
  Float16: [0x18, 2],
  BFloat16: [0x19, 2],
  Float8E4M3: [0x1a, 1],
  Float8E5M2: [0x1b, 1],
};
const ELEMENT_NAMES = Object.keys(ELEMENTS);

const TYPED = 0x80; // Typed TDU: a descriptor, then the content
const TRU = 0x82; // a descriptor as a value
const TYPE_CONTINUATION = 0xc0; // content only, type of the previous element
const TYPE_OF_TARGET = 0xc1; // content only, type the container declares

const hex = (bytes) => Buffer.from(bytes).toString("hex");
const concat = (...parts) => parts.flatMap((part) => [...part]);
const repeat = (bytes, count) => Array.from({ length: count }, () => bytes).flat();

/** UInt32, little-endian. */
function u32(value) {
  return [value & 0xff, (value >>> 8) & 0xff, (value >>> 16) & 0xff, (value >>> 24) & 0xff];
}

/** A length-prefixed TDU: identifier with the count of length bytes in bits 3-5, big-endian length. */
function tdu(identifier, content) {
  if (content.length === 0) return [identifier];
  const length = [];
  for (let rest = content.length; rest > 0; rest = Math.floor(rest / 256)) length.unshift(rest % 256);
  return [identifier | (length.length << 3), ...length, ...content];
}

/** Tensor TRU = header | element | rank | size[rank]. `rank` null is any rank, a null size is free. */
function descriptor(element, nullable, rank, sizes) {
  return [
    nullable ? 0xc9 : 0x49,
    ELEMENTS[element][0],
    rank === null ? 0xff : rank,
    ...sizes.flatMap((size) => u32(size === null ? 0xffffffff : size)),
  ];
}

/** A tensor value: Typed TDU = its own descriptor with every size fixed, then the elements. */
function tensorValue(element, shape, data) {
  return tdu(TYPED, concat(descriptor(element, false, shape.length, shape), data));
}

/** Raw little-endian elements. Float16, BFloat16 and FP8 values and `bits` are bit patterns. */
function elements(element, values, bits = false) {
  const width = ELEMENTS[element][1];
  const out = new Uint8Array(values.length * width);
  const view = new DataView(out.buffer);
  values.forEach((value, index) => {
    const at = index * width;
    switch (element) {
      case "Bool":
        view.setUint8(at, value ? 1 : 0);
        break;
      case "UInt8":
      case "Float8E4M3":
      case "Float8E5M2":
        view.setUint8(at, value);
        break;
      case "Int8":
        view.setInt8(at, value);
        break;
      case "UInt16":
      case "Float16":
      case "BFloat16":
        view.setUint16(at, value, true);
        break;
      case "Int16":
        view.setInt16(at, value, true);
        break;
      case "UInt32":
        view.setUint32(at, value, true);
        break;
      case "Int32":
        view.setInt32(at, value, true);
        break;
      case "Float32":
        if (bits) view.setUint32(at, value, true);
        else view.setFloat32(at, value, true);
        break;
      case "UInt64":
        view.setBigUint64(at, value, true);
        break;
      case "Int64":
        view.setBigInt64(at, value, true);
        break;
      case "Float64":
        if (bits) view.setBigUint64(at, value, true);
        else view.setFloat64(at, value, true);
        break;
      default:
        throw new Error(`Unknown element ${element}.`);
    }
  });
  return out;
}

// ---- ragged reference encoder (docs/tensor-ragged.md) -------------------------
//
// A shape here writes a ragged dimension as "~" and a free size as null, as the fixture does;
// offsets are lists of integers, one per ragged dimension, outermost first.

const RAGGED = "~";

/** Ragged TRU = header | element | rank | size[rank]; 0xFFFFFFFE is ragged, 0xFFFFFFFF free. */
function raggedDescriptor(element, nullable, rank, sizes) {
  return [
    nullable ? 0xca : 0x4a,
    ELEMENTS[element][0],
    rank === null ? 0xff : rank,
    ...sizes.flatMap((size) => u32(size === null ? 0xffffffff : size === RAGGED ? 0xfffffffe : size)),
  ];
}

/**
 * The shape of the values tensor by the counting rule of "Value", checking the offsets as it goes:
 * each list has the count before it plus one entries, starts at 0 and never decreases.
 */
function raggedValuesShape(shape, offsets) {
  let count = 1;
  let next = 0;
  let last = -1;
  shape.forEach((size, dimension) => {
    if (size !== RAGGED) {
      count *= size;
      return;
    }
    const list = offsets[next++];
    if (list.length !== count + 1 || list[0] !== 0 || list.some((offset, i) => i > 0 && offset < list[i - 1]))
      throw new Error(`The offsets ${JSON.stringify(list)} of dimension ${dimension} are not those of ${count} items.`);
    count = list[list.length - 1];
    last = dimension;
  });
  if (next !== offsets.length) throw new Error("More offset lists than ragged dimensions.");
  return [offsets[offsets.length - 1].at(-1), ...shape.slice(last + 1)];
}

/** A ragged value: Typed TDU = its descriptor (sizes fixed or ~), every offset list, the elements. */
function raggedValue(element, shape, offsets, data) {
  const valuesShape = raggedValuesShape(shape, offsets);
  if (data.length !== valuesShape.reduce((a, b) => a * b, 1) * ELEMENTS[element][1])
    throw new Error("The elements are not those of the offsets.");
  return tdu(TYPED, concat(raggedDescriptor(element, false, shape.length, shape), ...offsets.map((list) => list.flatMap(u32)), data));
}

/** The content of a ragged value without its descriptor: what a continuation or TypeOfTarget carries. */
function raggedContent(offsets, data) {
  return concat(...offsets.map((list) => list.flatMap(u32)), data);
}

/** The text of a ragged descriptor, `Ragged<Int32>[*,~,768]`, as the document writes it. */
function raggedText(element, nullable, rank, sizes) {
  const shape = rank === null ? "" : `[${sizes.map((size) => (size === null ? "*" : String(size))).join(",")}]`;
  return `Ragged<${element}>${shape}${nullable ? "?" : ""}`;
}

/** The JSON form of a ragged value: dtype, shape with null for ~, offsets, data, in that order. */
function raggedJsonText(element, shape, offsets, data) {
  return (
    `{"dtype":${JSON.stringify(DTYPES[element])},"shape":[${shape.map((size) => (size === RAGGED ? "null" : String(size))).join(",")}],` +
    `"offsets":[${offsets.map((list) => `[${list.join(",")}]`).join(",")}],"data":"${Buffer.from(data).toString("base64")}"}`
  );
}

// ---- the library under test ---------------------------------------------------

const ARRAYS = {
  Bool: Uint8Array,
  UInt8: Uint8Array,
  Int8: Int8Array,
  UInt16: Uint16Array,
  Int16: Int16Array,
  UInt32: Uint32Array,
  Int32: Int32Array,
  Float32: Float32Array,
  UInt64: BigUint64Array,
  Int64: BigInt64Array,
  Float64: Float64Array,
  Float16: Uint16Array, // bit patterns; accepted on every host
  BFloat16: Uint16Array, // bit patterns
  Float8E4M3: Uint8Array, // bit patterns
  Float8E5M2: Uint8Array, // bit patterns
};

/** The typed array of `element` over a private, aligned copy of `data`. */
function typedArray(element, data) {
  return new ARRAYS[element](Uint8Array.from(data).buffer);
}

function libTensor(element, shape, data) {
  return new Tensor(TruIdentifier[element], shape, typedArray(element, data));
}

function libDescriptor(element, nullable, rank, sizes) {
  return new TruTensor(TruIdentifier[element], nullable, rank === null ? null : sizes);
}

function libRaggedDescriptor(element, nullable, rank, sizes) {
  return new TruRagged(TruIdentifier[element], nullable, rank === null ? null : sizes);
}

/** A ragged value of the library, from offsets and elements as they travel. */
function libRagged(element, shape, offsets, data) {
  return RaggedTensor.fromBytes(TruIdentifier[element], shape, offsets, Uint8Array.from(data));
}

/** A ragged value of the library as the fixture describes one. */
function describeRagged(value) {
  if (!(value instanceof RaggedTensor)) throw new Error(`A ragged vector reads as ${String(value)}.`);
  return {
    element: TruIdentifier[value.element],
    shape: [...value.shape],
    offsets: value.offsets.map((list) => Array.from(list)),
    dataHex: hex(value.values.toBytes()),
  };
}

let checked = 0;
function agree(name, reference, actual) {
  const expected = hex(reference);
  const produced = hex(actual);
  if (expected !== produced)
    throw new Error(`${name}: the library disagrees with the reference encoder.\n  reference ${expected}\n  library   ${produced}`);
  checked++;
  return expected;
}

// ---- descriptors --------------------------------------------------------------

const descriptors = [];
function addDescriptor(name, element, nullable, rank, sizes) {
  const reference = descriptor(element, nullable, rank, sizes);
  const tru = libDescriptor(element, nullable, rank, sizes);
  const encoded = agree(`descriptors/${name}`, reference, tru.compose());
  const parsed = Tru.parseSync(Uint8Array.from(reference), 0);
  if (parsed.size !== reference.length || !tru.match(parsed.value) || parsed.value.nullable !== nullable)
    throw new Error(`descriptors/${name}: does not parse back.`);
  descriptors.push({ name, element, nullable, rank, sizes, hex: encoded });
}

addDescriptor("doc-example-float32-free-768", "Float32", false, 2, [null, 768]);
for (const element of ELEMENT_NAMES) {
  const lower = element.toLowerCase();
  addDescriptor(`${lower}-any-rank`, element, false, null, []);
  addDescriptor(`${lower}-rank2-free-16-nullable`, element, true, 2, [null, 16]);
}
addDescriptor("float32-any-rank-nullable", "Float32", true, null, []);
addDescriptor("float32-rank0", "Float32", false, 0, []);
addDescriptor("float32-rank0-nullable", "Float32", true, 0, []);
addDescriptor("float32-rank1-fixed", "Float32", false, 1, [3]);
addDescriptor("float32-rank1-free", "Float32", false, 1, [null]);
addDescriptor("float32-rank1-size-0", "Float32", false, 1, [0]);
addDescriptor("float32-rank1-size-int32-max", "Float32", false, 1, [2147483647]);
addDescriptor("float32-rank3-fixed", "Float32", false, 3, [2, 3, 4]);
addDescriptor("float32-rank3-mixed", "Float32", false, 3, [null, 224, 224]);
addDescriptor("float32-rank3-all-free-nullable", "Float32", true, 3, [null, null, null]);
addDescriptor("float16-rank3-mixed", "Float16", false, 3, [3, null, 5]);
addDescriptor("uint8-rank8-fixed", "UInt8", false, 8, [1, 2, 3, 4, 5, 6, 7, 8]);
addDescriptor("float64-rank8-mixed-nullable", "Float64", true, 8, [null, 2, null, 4, 65536, null, 1, 0]);

// ---- tensors ------------------------------------------------------------------

/** Sample values per element, repeated to fill a tensor. Float16, BFloat16 and FP8 entries are bit patterns. */
const SAMPLES = {
  Bool: [1, 0, 1, 1, 0, 0],
  UInt8: [0, 1, 127, 128, 255, 42],
  Int8: [0, 1, -1, 127, -128, 42],
  UInt16: [0, 1, 255, 256, 65535, 0x1234],
  Int16: [0, 1, -1, 32767, -32768, 0x1234],
  UInt32: [0, 1, 65536, 4294967295, 0x12345678, 255],
  Int32: [0, 1, -1, 2147483647, -2147483648, 0x12345678],
  Float32: [0.5, 0.25, 1, -1.5, 3.4028234663852886e38, 0.1],
  UInt64: [0n, 1n, 0xffffffffffffffffn, 0x0123456789abcdefn, 4294967296n, 255n],
  Int64: [0n, 1n, -1n, 9223372036854775807n, -9223372036854775808n, 0x0123456789abcdefn],
  Float64: [0.5, 0.1, 1, -2.5, 1e300, Math.PI],
  Float16: [0x3c00, 0x3800, 0xc000, 0x7bff, 0x0400, 0x3555], // 1, 0.5, -2, max, min normal, ~1/3
  BFloat16: [0x3f80, 0x3f00, 0xc000, 0x7f7f, 0x0080, 0x3eab], // 1, 0.5, -2, max, min normal, ~1/3
  Float8E4M3: [0x38, 0x30, 0xc0, 0x7e, 0x08, 0x2b], // 1, 0.5, -2, max (448), min normal (2^-6), ~1/3 (0.34375)
  Float8E5M2: [0x3c, 0x38, 0xc0, 0x7b, 0x04, 0x35], // 1, 0.5, -2, max (57344), min normal (2^-14), ~1/3 (0.3125)
};

function sample(element, count, start = 0) {
  const values = SAMPLES[element];
  return Array.from({ length: count }, (_, index) => values[(start + index) % values.length]);
}

const tensors = [];
function addTensor(name, element, shape, data) {
  const reference = tensorValue(element, shape, data);
  const encoded = agree(`tensors/${name}`, reference, Codec.compose(libTensor(element, shape, data)));
  tensors.push({ name, element, shape, dataHex: hex(data), hex: encoded });
}

addTensor("doc-example-float32-2x3", "Float32", [2, 3], elements("Float32", [0.5, 0.25, 1, 2, 3, 4]));
for (const element of ELEMENT_NAMES) {
  const lower = element.toLowerCase();
  addTensor(`${lower}-rank0`, element, [], elements(element, sample(element, 1, 2)));
  addTensor(`${lower}-rank1`, element, [4], elements(element, sample(element, 4)));
  addTensor(`${lower}-rank3`, element, [3, 1, 2], elements(element, sample(element, 6)));
  addTensor(`${lower}-empty`, element, [0], []);
}
addTensor("float32-empty-rank3", "Float32", [2, 0, 3], []);
addTensor("float32-rank8", "Float32", [1, 2, 1, 1, 2, 1, 1, 1], elements("Float32", sample("Float32", 4)));
// 400 content bytes: the TDU needs two length bytes.
addTensor(
  "float32-rank1-100",
  "Float32",
  [100],
  elements("Float32", Array.from({ length: 100 }, (_, index) => index * 0.5 - 10)),
);

/**
 * NaN with a payload, +Infinity, -Infinity, -0.0 and the smallest subnormal, as bit patterns.
 * The FP8 types have their own (docs/tensor-quantized.md, "Conformance"): E4M3 has no infinity
 * and two NaNs; E5M2 has six NaNs, every one listed with the sign clear.
 */
const SPECIALS = {
  Float16: [0x7e2a, 0x7c00, 0xfc00, 0x8000, 0x0001],
  BFloat16: [0x7fc5, 0x7f80, 0xff80, 0x8000, 0x0001],
  // NaN, -NaN, 0, -0, smallest subnormal, largest subnormal, smallest normal, 448, -448.
  Float8E4M3: [0x7f, 0xff, 0x00, 0x80, 0x01, 0x07, 0x08, 0x7e, 0xfe],
  // +Infinity, -Infinity, three NaNs, -NaN, 0, -0, smallest subnormal, smallest normal, 57344.
  Float8E5M2: [0x7c, 0xfc, 0x7d, 0x7e, 0x7f, 0xff, 0x00, 0x80, 0x01, 0x04, 0x7b],
  Float32: [0x7fc12345, 0x7f800000, 0xff800000, 0x80000000, 0x00000001],
  Float64: [
    0x7ff8000000012345n,
    0x7ff0000000000000n,
    0xfff0000000000000n,
    0x8000000000000000n,
    0x0000000000000001n,
  ],
};
for (const element of ["Float16", "BFloat16", "Float32", "Float64", "Float8E4M3", "Float8E5M2"])
  addTensor(
    `${element.toLowerCase()}-special-values`,
    element,
    [SPECIALS[element].length],
    elements(element, SPECIALS[element], true),
  );

// ---- float lists --------------------------------------------------------------

const LIST_DESCRIPTOR = 0x48; // TypedList, one sub-type

const floatLists = [];
function addFloatList(name, element, data) {
  const reference = tdu(TYPED, concat([LIST_DESCRIPTOR, ELEMENTS[element][0]], data));
  // A typed array keeps every bit pattern; a number[] cannot carry a NaN payload.
  const value = typedList(element === "Float32" ? t.f32 : t.f64, typedArray(element, data));
  const encoded = agree(`floatLists/${name}`, reference, Codec.compose(value));
  floatLists.push({ name, element, dataHex: hex(data), hex: encoded });
}

for (const element of ["Float32", "Float64"]) {
  const lower = element.toLowerCase();
  addFloatList(`${lower}-empty`, element, []);
  addFloatList(`${lower}-one`, element, elements(element, [1.5]));
  // Whole numbers used to be narrowed to Int8/Int16/Int32 TDUs; they are raw floats now.
  addFloatList(`${lower}-several`, element, elements(element, [1, 2, 3, 0.5, -4, 1000000, 0, 0.1]));
  addFloatList(`${lower}-special-values`, element, elements(element, SPECIALS[element], true));
}
addFloatList(
  "float32-100-elements",
  "Float32",
  elements("Float32", Array.from({ length: 100 }, (_, index) => index * 0.5 - 10)),
);

// ---- float maps ---------------------------------------------------------------

const MAP_DESCRIPTOR = 0x51; // TypedMap, two sub-types
const INT32 = 0x09;
/** Int32 keys 1, 2, 3 in the group-varint form typed Int32 arrays already use. */
const KEYS_1_2_3 = [0x02, 0x04, 0x06];
/** The quiet NaN a JS `NaN` is written as. */
const CANONICAL_NAN = { Float32: 0x7fc00000, Float64: 0x7ff8000000000000n };

const floatMaps = [];
function addFloatMap(name, keys, valueElement, values) {
  if (keys.length !== 0 && keys.join() !== "1,2,3") throw new Error("Reference keys are 1, 2, 3.");
  const reference = tdu(
    TYPED,
    concat(
      [MAP_DESCRIPTOR, INT32, ELEMENTS[valueElement][0]],
      // The key block and the value block, each a TypeOfTarget TDU.
      tdu(TYPE_OF_TARGET, keys.length === 0 ? [] : KEYS_1_2_3),
      tdu(TYPE_OF_TARGET, values),
    ),
  );
  const numbers = [...typedArray(valueElement, values)];
  const value = typedMap(
    t.i32,
    valueElement === "Float32" ? t.f32 : t.f64,
    keys.map((key, index) => [key, numbers[index]]),
  );
  const encoded = agree(`floatMaps/${name}`, reference, Codec.compose(value));
  floatMaps.push({ name, keys, valueElement, valuesHex: hex(values), hex: encoded });
}

for (const element of ["Float32", "Float64"]) {
  const lower = element.toLowerCase();
  const values = new Uint8Array(3 * ELEMENTS[element][1]);
  values.set(elements(element, [0.5]), 0);
  values.set(elements(element, [2]), ELEMENTS[element][1]); // a whole number
  values.set(elements(element, [CANONICAL_NAN[element]], true), 2 * ELEMENTS[element][1]);
  addFloatMap(`int32-to-${lower}`, [1, 2, 3], element, values);
  addFloatMap(`int32-to-${lower}-empty`, [], element, []);
}

// ---- lists of tensors ---------------------------------------------------------

const tensorLists = [];
function addTensorList(name, element, items) {
  // TypedList<Tensor<element>> with any rank. The declaration has no shape, so
  // no element is TypeOfTarget: an element is complete, or a TypeContinuation
  // when its descriptor equals the previous element's exactly, shape included.
  let previous = null;
  const content = items.flatMap((item) => {
    const own = hex(descriptor(element, false, item.shape.length, item.shape));
    const part = own === previous ? tdu(TYPE_CONTINUATION, item.data) : tensorValue(element, item.shape, item.data);
    previous = own;
    return part;
  });
  const reference = tdu(TYPED, concat([LIST_DESCRIPTOR, ...descriptor(element, false, null, [])], content));
  const value = typedList(
    libDescriptor(element, false, null, []),
    items.map((item) => libTensor(element, item.shape, item.data)),
  );
  const encoded = agree(`tensorLists/${name}`, reference, Codec.compose(value));
  tensorLists.push({
    name,
    element,
    items: items.map((item) => ({ element, shape: item.shape, dataHex: hex(item.data) })),
    hex: encoded,
  });
}

const item = (element, shape, start = 0) => ({
  shape,
  data: elements(element, sample(element, shape.reduce((a, b) => a * b, 1), start)),
});

addTensorList("float32-equal-shapes", "Float32", [
  item("Float32", [2], 0),
  item("Float32", [2], 2),
  item("Float32", [2], 4),
]);
addTensorList("float32-different-shapes", "Float32", [
  item("Float32", [2]),
  item("Float32", [3]),
  item("Float32", [1, 2]), // as many elements as the first, another rank
]);
addTensorList("float32-empty-list", "Float32", []);
addTensorList("float32-runs-of-equal-shapes", "Float32", [
  item("Float32", [2], 0),
  item("Float32", [2], 1),
  item("Float32", [2, 2], 0),
  item("Float32", [2, 2], 2),
  item("Float32", [2], 3),
]);
addTensorList("float16-equal-shapes", "Float16", [
  item("Float16", [1, 3], 0),
  item("Float16", [1, 3], 3),
]);
addTensorList("bfloat16-equal-shapes", "BFloat16", [
  item("BFloat16", [2, 2], 0),
  item("BFloat16", [2, 2], 2),
]);
addTensorList("float8e4m3-equal-shapes", "Float8E4M3", [
  item("Float8E4M3", [2, 3], 0),
  item("Float8E4M3", [2, 3], 1),
]);
addTensorList("int64-equal-rank0", "Int64", [item("Int64", [], 2), item("Int64", [], 3)]);
addTensorList("uint8-equal-empty-shapes", "UInt8", [item("UInt8", [0]), item("UInt8", [0])]);

// Ragged values in a TypedList<Ragged<element>> with any rank (docs/tensor-ragged.md, "Inside
// other values"): an item is a continuation when its descriptor equals the previous item's, which
// two values with the same shape and different rows have. Items carry `offsets`.
function addRaggedList(name, element, items) {
  let previous = null;
  const content = items.flatMap((item) => {
    const own = hex(raggedDescriptor(element, false, item.shape.length, item.shape));
    const part =
      own === previous
        ? tdu(TYPE_CONTINUATION, raggedContent(item.offsets, item.data))
        : raggedValue(element, item.shape, item.offsets, item.data);
    previous = own;
    return part;
  });
  const reference = tdu(TYPED, concat([LIST_DESCRIPTOR, ...raggedDescriptor(element, false, null, [])], content));
  const value = typedList(
    libRaggedDescriptor(element, false, null, []),
    items.map((item) => libRagged(element, item.shape, item.offsets, item.data)),
  );
  const encoded = agree(`tensorLists/${name}`, reference, Codec.compose(value));
  const read = Codec.parse(Uint8Array.from(reference));
  const described = items.map((item) => ({ element, shape: item.shape, offsets: item.offsets, dataHex: hex(item.data) }));
  if (!Array.isArray(read) || JSON.stringify(read.map(describeRagged)) !== JSON.stringify(described))
    throw new Error(`tensorLists/${name}: the library reads other values.`);
  tensorLists.push({ name, element, items: described, hex: encoded });
}

const int32s = (...values) => elements("Int32", values);
addRaggedList("ragged-continuation", "Int32", [
  { shape: [2, RAGGED], offsets: [[0, 1, 3]], data: int32s(1, 2, 3) },
  { shape: [2, RAGGED], offsets: [[0, 2, 2]], data: int32s(4, 5) },
]);
addRaggedList("ragged-different-shapes", "Int32", [
  { shape: [2, RAGGED], offsets: [[0, 1, 3]], data: int32s(1, 2, 3) },
  { shape: [3, RAGGED], offsets: [[0, 1, 1, 2]], data: int32s(4, 5) },
]);

// ---- rejections ---------------------------------------------------------------
//
// Every entry is one complete TDU. A value parser that is handed these bytes
// must fail; it must not return a value. Each is well-formed except for the
// one thing its reason names.

const rejects = [];
function addReject(name, bytes, reason) {
  const data = Uint8Array.from(bytes);
  let accepted = false;
  try {
    Codec.parse(data);
    accepted = true;
  } catch {
    // expected
  }
  if (accepted) throw new Error(`rejects/${name}: the library accepted it.`);
  checked++;
  rejects.push({ name, hex: hex(data), reason });
}

const ONE = elements("Float32", [1]);
const float32 = (shape) => descriptor("Float32", false, shape.length, shape);
const sixFloats = elements("Float32", [0.5, 0.25, 1, 2, 3, 4]);

addReject(
  "content-one-byte-short",
  tdu(TYPED, concat(float32([2, 3]), sixFloats.subarray(0, 23))),
  "Tensor<Float32>[2,3] requires 24 content bytes; 23 follow the descriptor.",
);
addReject(
  "content-one-byte-long",
  tdu(TYPED, concat(float32([2, 3]), sixFloats, [0])),
  "Tensor<Float32>[2,3] requires 24 content bytes; 25 follow the descriptor.",
);
addReject(
  "content-for-empty-tensor",
  tdu(TYPED, concat(float32([0]), ONE)),
  "Tensor<Float32>[0] requires 0 content bytes; 4 follow the descriptor.",
);

const rankNine = [0x49, 0x0a, 0x09, ...repeat(u32(1), 9)];
addReject(
  "rank-9-value",
  tdu(TYPED, concat(rankNine, ONE)),
  "Rank 9 in the descriptor of a value. The rank is 0 to 8, or 0xFF in a declaration.",
);
addReject("rank-9-descriptor", tdu(TRU, rankNine), "Rank 9 in a descriptor sent as a TRU value (0x82).");
addReject(
  "rank-254-descriptor",
  tdu(TRU, [0x49, 0x0a, 0xfe]),
  "Rank 0xFE in a descriptor sent as a TRU value. Only 0xFF means any rank.",
);

const nullableElement = [0x49, 0x8a, 0x01, ...u32(1)];
addReject(
  "nullable-element-value",
  tdu(TYPED, concat(nullableElement, ONE)),
  "The element type is nullable Float32 (0x8A). Elements are never nullable.",
);
addReject(
  "nullable-element-descriptor",
  tdu(TRU, nullableElement),
  "Nullable element type in a descriptor sent as a TRU value.",
);

addReject(
  "string-element-value",
  tdu(TYPED, [0x49, 0x12, 0x01, ...u32(0)]),
  "String (0x12) is not an element type. The shape is [0], so no content is expected either way.",
);
addReject(
  "string-element-descriptor",
  tdu(TRU, [0x49, 0x12, 0x01, ...u32(1)]),
  "String (0x12) as the element type in a descriptor sent as a TRU value.",
);
addReject(
  "char-element-descriptor",
  tdu(TRU, [0x49, 0x05, 0xff]),
  "Char (0x05) is not an element type.",
);
addReject(
  "datetime-element-descriptor",
  tdu(TRU, [0x49, 0x0e, 0xff]),
  "DateTime (0x0E) is not an element type.",
);

addReject(
  "free-size-in-value",
  tdu(TYPED, concat(descriptor("Float32", false, 1, [null]), ONE)),
  "The descriptor of a value has a free size (0xFFFFFFFF). A value's shape is always fixed.",
);
addReject(
  "any-rank-in-value",
  tdu(TYPED, concat(descriptor("Float32", false, null, []), ONE)),
  "The descriptor of a value has rank 0xFF (any rank). A value's rank is always known.",
);

addReject(
  "byte-size-overflows-64-bits",
  tdu(TYPED, descriptor("Float64", false, 8, repeat([2147483647], 8))),
  "Eight sizes of 2147483647 with 8-byte elements: the byte size is far above 2^64. No content follows.",
);
addReject(
  "byte-size-wraps-to-zero",
  tdu(TYPED, descriptor("UInt8", false, 4, repeat([65536], 4))),
  "Four sizes of 65536 with 1-byte elements: the byte size is exactly 2^64, which a wrapping multiply turns into 0 and then matches the empty content.",
);

addReject(
  "float16-descriptor-outside-tensor",
  tdu(TRU, [0x18]),
  "Float16 (0x18) as a descriptor of its own, sent as a TRU value. It is valid only as a tensor element.",
);
addReject(
  "float16-list-descriptor",
  tdu(TRU, [LIST_DESCRIPTOR, 0x18]),
  "TypedList<Float16> sent as a TRU value. Float16 is valid only as a tensor element.",
);
addReject(
  "float16-list-value",
  tdu(TYPED, [LIST_DESCRIPTOR, 0x18]),
  "An empty typed list whose element descriptor is Float16.",
);

addReject(
  "bfloat16-descriptor-outside-tensor",
  tdu(TRU, [0x19]),
  "BFloat16 (0x19) as a descriptor of its own, sent as a TRU value. It is valid only as a tensor element.",
);
addReject(
  "bfloat16-list-descriptor",
  tdu(TRU, [LIST_DESCRIPTOR, 0x19]),
  "TypedList<BFloat16> sent as a TRU value. BFloat16 is valid only as a tensor element.",
);
addReject(
  "bfloat16-list-value",
  tdu(TYPED, [LIST_DESCRIPTOR, 0x19]),
  "An empty typed list whose element descriptor is BFloat16.",
);

for (const [element, identifier] of [["Float8E4M3", 0x1a], ["Float8E5M2", 0x1b]]) {
  const lower = element.toLowerCase();
  const code = `0x${identifier.toString(16).toUpperCase()}`;
  addReject(
    `${lower}-descriptor-outside-tensor`,
    tdu(TRU, [identifier]),
    `${element} (${code}) as a descriptor of its own, sent as a TRU value. It is valid only as a tensor element.`,
  );
  addReject(
    `${lower}-list-descriptor`,
    tdu(TRU, [LIST_DESCRIPTOR, identifier]),
    `TypedList<${element}> sent as a TRU value. ${element} is valid only as a tensor element.`,
  );
  addReject(
    `${lower}-list-value`,
    tdu(TYPED, [LIST_DESCRIPTOR, identifier]),
    `An empty typed list whose element descriptor is ${element}.`,
  );
}

addReject(
  "float32-list-length-not-multiple-of-4",
  tdu(TYPED, concat([LIST_DESCRIPTOR, 0x0a], ONE, [0, 0, 0x80])),
  "TypedList<Float32> with 7 content bytes.",
);
addReject(
  "float64-list-length-not-multiple-of-8",
  tdu(TYPED, concat([LIST_DESCRIPTOR, 0x0d], elements("Float64", [1]), ONE)),
  "TypedList<Float64> with 12 content bytes.",
);
addReject(
  "float32-map-values-length-not-multiple-of-4",
  tdu(
    TYPED,
    concat([MAP_DESCRIPTOR, INT32, 0x0a], tdu(TYPE_OF_TARGET, KEYS_1_2_3), tdu(TYPE_OF_TARGET, [...ONE, ...ONE, 0, 0])),
  ),
  "TypedMap<Int32,Float32> with three keys and a value block of 10 bytes.",
);

addReject(
  "type-of-target-tensor-without-declared-shape",
  tdu(TYPED, concat([LIST_DESCRIPTOR, ...descriptor("Float32", false, null, [])], tdu(TYPE_OF_TARGET, ONE))),
  "TypedList<Tensor<Float32>> (any rank) whose element is a TypeOfTarget TDU. The declaration fixes no shape, so the element has none.",
);
addReject(
  "type-of-target-tensor-with-free-declared-size",
  tdu(TYPED, concat([LIST_DESCRIPTOR, ...descriptor("Float32", false, 1, [null])], tdu(TYPE_OF_TARGET, ONE))),
  "TypedList<Tensor<Float32>[*]> whose element is a TypeOfTarget TDU. The declared size is free, so the element has no shape.",
);

// ---- JSON form ----------------------------------------------------------------
//
// docs/tensor-type.md, "Tooling": a tensor is written to JSON as
//
//   {"dtype":"float32","shape":[2,3],"data":"AAAAPwAAgD4AAIA/AAAAQAAAQEAAAIBA"}
//
// with these three members in this order and nothing between them, `data` the
// standard base64 (RFC 4648 section 4, with padding) of the little-endian
// elements. A reader takes that object, with its members in any order and
// other members ignored, or nested arrays of numbers when it is told the
// element type. Every `json` below is JSON text, kept as a string so that the
// text a library is handed is exactly the text of the vector.

/** Element name -> the name `dtype` carries. */
const DTYPES = {
  Bool: "bool",
  UInt8: "uint8",
  Int8: "int8",
  UInt16: "uint16",
  Int16: "int16",
  UInt32: "uint32",
  Int32: "int32",
  UInt64: "uint64",
  Int64: "int64",
  Float16: "float16",
  BFloat16: "bfloat16",
  Float8E4M3: "float8_e4m3fn",
  Float8E5M2: "float8_e5m2",
  Float32: "float32",
  Float64: "float64",
};

/** Inclusive range of each integer element. */
const INTEGER_RANGES = {
  UInt8: [0n, 0xffn],
  Int8: [-0x80n, 0x7fn],
  UInt16: [0n, 0xffffn],
  Int16: [-0x8000n, 0x7fffn],
  UInt32: [0n, 0xffffffffn],
  Int32: [-0x80000000n, 0x7fffffffn],
  UInt64: [0n, 0xffffffffffffffffn],
  Int64: [-0x8000000000000000n, 0x7fffffffffffffffn],
};

/** [exponent bits, fraction bits] of each float element. */
const FLOAT_FORMATS = { Float16: [5, 10], BFloat16: [8, 7], Float32: [8, 23], Float64: [11, 52] };

/**
 * The FP8 elements (docs/tensor-quantized.md, "Element types"): exponent and fraction bits, and
 * whether the all-ones exponent is an infinity and NaNs as in IEEE (E5M2) or a binade of numbers
 * whose top value alone is NaN (E4M3, the OCP "fn" form).
 */
const FLOAT8_FORMATS = {
  Float8E4M3: { exponentBits: 4, fractionBits: 3, infinities: false },
  Float8E5M2: { exponentBits: 5, fractionBits: 2, infinities: true },
};

/**
 * Reference conversion of a binary64 number to the bits of an IEEE-754 binary
 * format, rounding to nearest with ties to even, in exact integer arithmetic.
 * A magnitude that rounds past the largest finite value is an infinity. It
 * converts in one step: going through binary32 on the way to binary16 would
 * round twice.
 *
 * `float8` makes it the narrowing of docs/tensor-quantized.md ("Narrowing")
 * instead: `{ infinities, saturate }` of an FP8 format. A magnitude that rounds
 * past the largest finite value, and an infinity, is then NaN in E4M3 and an
 * infinity in E5M2, or the largest finite value of the sign with `saturate`. A
 * NaN is the NaN of its sign (the quiet one in E5M2), whatever its payload.
 * `value` may be given as the binary64 bit pattern (a bigint), so that the sign
 * of a NaN reaches it.
 */
function referenceFloatBits(value, exponentBits, fractionBits, float8 = null) {
  let bits;
  if (typeof value === "bigint") bits = value;
  else {
    if (Number.isNaN(value) && float8 === null) throw new Error("A JSON number is never NaN.");
    const raw = new DataView(new ArrayBuffer(8));
    raw.setFloat64(0, value);
    bits = raw.getBigUint64(0);
  }
  const sign = (bits >> 63n) << BigInt(exponentBits + fractionBits);
  const allOnes = (1n << BigInt(exponentBits)) - 1n;
  const fractionOnes = (1n << BigInt(fractionBits)) - 1n;
  const infinity = sign | (allOnes << BigInt(fractionBits));
  const exponentField = Number((bits >> 52n) & 0x7ffn);
  const fractionField = bits & 0xfffffffffffffn;
  // What a magnitude past the largest finite value becomes.
  let overflow = infinity;
  if (float8 !== null) {
    const nan = float8.infinities ? infinity | (1n << BigInt(fractionBits - 1)) : infinity | fractionOnes;
    const largest = float8.infinities ? infinity - 1n : (infinity | fractionOnes) - 1n;
    overflow = float8.saturate ? largest : float8.infinities ? infinity : nan;
    if (exponentField === 0x7ff) return fractionField !== 0n ? nan : overflow;
  }
  if (exponentField === 0x7ff) return infinity;
  // value = mantissa * 2^exponent, exactly.
  const mantissa = exponentField === 0 ? fractionField : fractionField | (1n << 52n);
  const exponent = exponentField === 0 ? -1074 : exponentField - 1075;
  if (mantissa === 0n) return sign;

  const maxExponent = (1 << (exponentBits - 1)) - 1;
  const minExponent = 1 - maxExponent;
  const magnitude = mantissa.toString(2).length - 1 + exponent; // floor(log2(|value|))
  // The exponent of the last place the target keeps for this magnitude.
  let quantum = Math.max(magnitude, minExponent) - fractionBits;
  let scaled;
  if (exponent >= quantum) scaled = mantissa << BigInt(exponent - quantum);
  else {
    const shift = BigInt(quantum - exponent);
    scaled = mantissa >> shift;
    const rest = mantissa & ((1n << shift) - 1n);
    const half = 1n << (shift - 1n);
    if (rest > half || (rest === half && (scaled & 1n) === 1n)) scaled += 1n;
  }
  const implicit = 1n << BigInt(fractionBits);
  if (scaled >= implicit << 1n) {
    scaled >>= 1n;
    quantum += 1;
  }
  if (scaled < implicit) return sign | scaled; // subnormal, or zero
  const biased = quantum + fractionBits - minExponent + 1;
  if (float8 !== null && !float8.infinities) {
    // E4M3: the all-ones exponent holds numbers; only its largest significand is NaN.
    if (biased > Number(allOnes) || (biased === Number(allOnes) && scaled - implicit === fractionOnes)) return overflow;
  } else if (biased >= Number(allOnes)) return overflow;
  return sign | (BigInt(biased) << BigInt(fractionBits)) | (scaled - implicit);
}

/** The value of an FP8 bit pattern, by the fields of the format: the reference widening. */
function referenceFloat8Value(element, bits) {
  const { exponentBits, fractionBits, infinities } = FLOAT8_FORMATS[element];
  const allOnes = (1 << exponentBits) - 1;
  const bias = (1 << (exponentBits - 1)) - 1;
  const exponent = (bits >> fractionBits) & allOnes;
  const fraction = bits & ((1 << fractionBits) - 1);
  const sign = bits & 0x80 ? -1 : 1;
  if (infinities && exponent === allOnes) return fraction === 0 ? sign * Infinity : NaN;
  if (!infinities && exponent === allOnes && fraction === (1 << fractionBits) - 1) return NaN;
  if (exponent === 0) return sign * fraction * 2 ** (1 - bias - fractionBits);
  return sign * ((1 << fractionBits) + fraction) * 2 ** (exponent - bias - fractionBits);
}

/** The reference narrowing of `value` (a number, or binary64 bits as a bigint) to an FP8 element. */
function referenceFloat8(element, value, saturate = false) {
  const { exponentBits, fractionBits, infinities } = FLOAT8_FORMATS[element];
  return Number(referenceFloatBits(value, exponentBits, fractionBits, { infinities, saturate }));
}

const LIBRARY_FLOAT8 = {
  Float8E4M3: { narrow: float8E4M3FromNumber, widen: float8E4M3ToNumber },
  Float8E5M2: { narrow: float8E5M2FromNumber, widen: float8E5M2ToNumber },
};

// The reference narrowing is itself checked: every FP8 value narrows to its own
// bits, every midpoint between two neighbours goes to the even one and the
// binary64 on each side of it to the nearer one. The library is checked against
// it on all of them, with and without saturate, and its widening against the
// reference widening on every bit pattern.
for (const element of Object.keys(FLOAT8_FORMATS)) {
  const library = LIBRARY_FLOAT8[element];
  const nextDouble = (value, step) => {
    const raw = new DataView(new ArrayBuffer(8));
    raw.setFloat64(0, value);
    raw.setBigUint64(0, raw.getBigUint64(0) + step);
    return raw.getFloat64(0);
  };
  const both = (value, expected, why) => {
    for (const saturate of [false, true]) {
      const reference = referenceFloat8(element, value, saturate);
      if (reference !== expected) throw new Error(`The reference ${element} narrowing of ${value} is wrong (${why}).`);
      if (library.narrow(value, saturate) !== expected)
        throw new Error(`${element}: the library narrows ${value} to ${library.narrow(value, saturate)}, expected ${expected}.`);
    }
  };
  for (let bits = 0; bits < 0x100; bits++) {
    const value = referenceFloat8Value(element, bits);
    const widened = library.widen(bits);
    if (!(Object.is(widened, value) || (Number.isNaN(widened) && Number.isNaN(value))))
      throw new Error(`${element}: the library widens ${bits} to ${widened}, expected ${value}.`);
    if (Number.isNaN(value) || !Number.isFinite(value)) continue;
    both(value, bits, "its own value");
    const above = referenceFloat8Value(element, bits + 1);
    if ((bits & 0x7f) === 0x7f || !Number.isFinite(above) || Number.isNaN(above) || (bits & 0x80) !== 0) continue;
    // The midpoint above a positive value, and the doubles beside it.
    const middle = (value + above) / 2;
    const even = bits % 2 === 0 ? bits : bits + 1;
    both(middle, even, "a midpoint");
    both(-middle, even | 0x80, "a negative midpoint");
    both(nextDouble(middle, -1n), bits, "below a midpoint");
    both(nextDouble(middle, 1n), bits + 1, "above a midpoint");
  }
}

// The reference conversion is itself checked: against the identity for
// binary64 and against DataView for binary32.
for (const value of [0, -0, 1, -1.5, 0.1, 1e300, 5e-324, 2.2250738585072014e-308, 1.7976931348623157e308, Infinity, -Infinity]) {
  const own = new DataView(new ArrayBuffer(8));
  own.setFloat64(0, value);
  if (referenceFloatBits(value, 11, 52) !== own.getBigUint64(0))
    throw new Error(`The reference binary64 conversion of ${value} is wrong.`);
}
for (const value of [
  0, -0, 1, 0.1, -0.1, 16777217, 16777219, 1e39, -1e39, 1e-45, 7e-46, 7.1e-46, 1e-50, Math.PI,
  1.1754943508222875e-38, 3.4028234663852886e38, 3.4028235677973366e38, 3.4028235677973362e38,
]) {
  const own = new DataView(new ArrayBuffer(4));
  own.setFloat32(0, value);
  if (referenceFloatBits(value, 8, 23) !== BigInt(own.getUint32(0)))
    throw new Error(`The reference binary32 conversion of ${value} is wrong.`);
}

/** `count` little-endian bytes of a two's-complement integer or a bit pattern. */
function littleEndian(value, count) {
  const unsigned = BigInt.asUintN(count * 8, value);
  return Array.from({ length: count }, (_, index) => Number((unsigned >> BigInt(index * 8)) & 0xffn));
}

/** Reference rule for one element of nested arrays: its bytes, or an error. */
function referenceElement(element, value) {
  if (element === "Bool") {
    if (typeof value === "boolean") return [value ? 1 : 0];
    if (typeof value === "number") return [value !== 0 ? 1 : 0];
    throw new Error("A Bool element is true, false or a number.");
  }
  if (typeof value !== "number") throw new Error("An element is a number.");
  if (element in FLOAT8_FORMATS) return [referenceFloat8(element, value)];
  if (element in FLOAT_FORMATS) {
    const [exponentBits, fractionBits] = FLOAT_FORMATS[element];
    return littleEndian(referenceFloatBits(value, exponentBits, fractionBits), ELEMENTS[element][1]);
  }
  if (!Number.isSafeInteger(value)) throw new Error("An integer element is a whole number.");
  const [low, high] = INTEGER_RANGES[element];
  if (BigInt(value) < low || BigInt(value) > high) throw new Error("Out of the range of the element type.");
  return littleEndian(BigInt(value), ELEMENTS[element][1]);
}

/**
 * Reference reader of nested arrays. The rank and the sizes are found by
 * following the first element of each level, at most 8 levels; then every
 * array has to have the size of its level and every leaf has to be an element.
 */
function referenceNested(element, value) {
  if (element === null) throw new Error("Nested arrays name no element type.");
  const shape = [];
  for (let level = value; Array.isArray(level); level = level[0]) {
    if (shape.length === 8) throw new Error("More than 8 levels.");
    shape.push(level.length);
    if (level.length === 0) break;
  }
  const data = [];
  const walk = (node, depth) => {
    if (depth === shape.length) {
      data.push(...referenceElement(element, node));
      return;
    }
    if (!Array.isArray(node) || node.length !== shape[depth]) throw new Error("Not rectangular.");
    for (const child of node) walk(child, depth + 1);
  };
  walk(value, 0);
  return { element, shape, data };
}

const BASE64 = /^(?:[A-Za-z0-9+/]{4})*(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?$/;

/** Reference reader of the object form. `declared` is the element the reader is told, or null. */
function referenceObject(declared, value) {
  const { dtype, shape, data } = value;
  if (typeof dtype !== "string") throw new Error("dtype is a string.");
  const element = Object.keys(DTYPES).find((name) => DTYPES[name] === dtype);
  if (element === undefined) throw new Error("Unknown dtype.");
  if (declared !== null && declared !== element) throw new Error("The element type is never converted.");
  if (!Array.isArray(shape)) throw new Error("shape is an array.");
  if (shape.length > 8) throw new Error("More than 8 sizes.");
  let count = 1n;
  for (const size of shape) {
    if (typeof size !== "number" || !Number.isInteger(size) || size < 0 || size > 0xfffffffe)
      throw new Error("A size is a whole number from 0 to 0xFFFFFFFE.");
    count *= BigInt(size);
  }
  if (typeof data !== "string") throw new Error("data is a string.");
  if (!BASE64.test(data)) throw new Error("data is not base64.");
  const decoded = [...Buffer.from(data, "base64")];
  if (BigInt(decoded.length) !== count * BigInt(ELEMENTS[element][1]))
    throw new Error("data does not fill the shape.");
  return { element, shape, data: element === "Bool" ? decoded.map((byte) => (byte !== 0 ? 1 : 0)) : decoded };
}

/** What the reference reader makes of a JSON text. */
function referenceRead(declared, text) {
  const value = JSON.parse(text);
  return value !== null && typeof value === "object" && !Array.isArray(value)
    ? referenceObject(declared, value)
    : referenceNested(declared, value);
}

/** What the library makes of a JSON text, in the same form. */
function libraryRead(declared, text) {
  const tensor = Tensor.fromJSON(JSON.parse(text), declared === null ? undefined : TruIdentifier[declared]);
  return { element: TruIdentifier[tensor.element], shape: [...tensor.shape], data: [...tensor.toBytes()] };
}

const sameRead = (a, b) =>
  a.element === b.element && a.shape.join() === b.shape.join() && a.shape.length === b.shape.length && hex(a.data) === hex(b.data);

/** Checks that the reference reader and the library both read `text` as `expected`. */
function agreeRead(name, declared, text, expected) {
  const readers = [
    ["reference reader", referenceRead],
    ["library", libraryRead],
  ];
  for (const [who, read] of readers) {
    const got = read(declared, text);
    if (!sameRead(got, expected))
      throw new Error(
        `${name}: the ${who} reads ${got.element} [${got.shape}] ${hex(got.data)}, ` +
          `expected ${expected.element} [${expected.shape}] ${hex(expected.data)}.`,
      );
  }
  checked++;
}

// ---- json: the written form ---------------------------------------------------

const json = [];
function addJson(name, element, shape, data) {
  // The reference writer: the three members in order, nothing between them.
  const reference =
    `{"dtype":"${DTYPES[element]}","shape":[${shape.join(",")}],` +
    `"data":"${Buffer.from(data).toString("base64")}"}`;
  const written = JSON.stringify(libTensor(element, shape, data));
  if (written !== reference)
    throw new Error(
      `json/${name}: the library disagrees with the reference writer.\n  reference ${reference}\n  library   ${written}`,
    );
  checked++;
  // It reads back as the same tensor, whether the reader is told the element type or not.
  const expected = { element, shape, data: [...data] };
  agreeRead(`json/${name}`, null, reference, expected);
  agreeRead(`json/${name}`, element, reference, expected);
  json.push({ name, element, shape, dataHex: hex(data), json: reference });
}

addJson("doc-example-float32-2x3", "Float32", [2, 3], elements("Float32", [0.5, 0.25, 1, 2, 3, 4]));
for (const element of ELEMENT_NAMES) {
  const lower = element.toLowerCase();
  addJson(`${lower}-rank0`, element, [], elements(element, sample(element, 1, 2)));
  addJson(`${lower}-rank1`, element, [4], elements(element, sample(element, 4)));
  addJson(`${lower}-rank3`, element, [3, 1, 2], elements(element, sample(element, 6)));
  addJson(`${lower}-empty`, element, [0], []);
}
addJson("float32-empty-rank3", "Float32", [2, 0, 3], []);
addJson("float32-rank8", "Float32", [1, 2, 1, 1, 2, 1, 1, 1], elements("Float32", sample("Float32", 4)));
for (const element of ["Float16", "BFloat16", "Float32", "Float64", "Float8E4M3", "Float8E5M2"])
  addJson(
    `${element.toLowerCase()}-special-values`,
    element,
    [SPECIALS[element].length],
    elements(element, SPECIALS[element], true),
  );
// One, two and three bytes: two, one and no padding characters. The bytes need
// the two characters in which the base64 alphabets differ, + and /.
addJson("uint8-1-byte-two-padding", "UInt8", [1], [0xff]);
addJson("uint8-2-bytes-one-padding", "UInt8", [2], [0xfb, 0xff]);
addJson("uint8-3-bytes-no-padding", "UInt8", [3], [0xfb, 0xff, 0xbf]);

// ---- jsonNested: nested arrays ------------------------------------------------

/** Values per element as JSON has them, in the order of SAMPLES. 64-bit values stay within the safe integers. */
const NESTED = {
  Bool: [true, false, true, true, false, false],
  UInt8: SAMPLES.UInt8,
  Int8: SAMPLES.Int8,
  UInt16: SAMPLES.UInt16,
  Int16: SAMPLES.Int16,
  UInt32: SAMPLES.UInt32,
  Int32: SAMPLES.Int32,
  Float32: SAMPLES.Float32,
  UInt64: [0, 1, 9007199254740991, 4294967296, 255, 1234567890123456],
  Int64: [0, 1, -1, 9007199254740991, -9007199254740991, -4294967297],
  Float64: SAMPLES.Float64,
  Float16: [1, 0.5, -2, 65504, 0.00006103515625, 0.333251953125], // the values of SAMPLES.Float16
  BFloat16: [1, 0.5, -2, 3.3895313892515355e38, 1.1754943508222875e-38, 0.333984375], // SAMPLES.BFloat16
  Float8E4M3: [1, 0.5, -2, 448, 0.015625, 0.34375], // SAMPLES.Float8E4M3
  Float8E5M2: [1, 0.5, -2, 57344, 0.00006103515625, 0.3125], // SAMPLES.Float8E5M2
};

/** The elements that values of NESTED stand for, by the encoder of the binary sections. */
function nestedElements(element, values) {
  if (element === "Float16" || element === "BFloat16" || element in FLOAT8_FORMATS)
    return elements(
      element,
      values.map((value) => SAMPLES[element][NESTED[element].indexOf(value)]),
    );
  if (element === "UInt64" || element === "Int64") return elements(element, values.map(BigInt));
  return elements(element, values);
}

/** `values` as arrays nested to `shape`. */
function nest(values, shape) {
  if (shape.length === 0) return values[0];
  const step = values.length / shape[0];
  return Array.from({ length: shape[0] }, (_, index) =>
    nest(values.slice(index * step, (index + 1) * step), shape.slice(1)),
  );
}

const jsonNested = [];
/**
 * `dataHex` is typed in here, or comes from the encoder of the binary
 * sections. The reference reader and the library both have to give it.
 */
function addNested(name, element, text, shape, dataHex) {
  agreeRead(`jsonNested/${name}`, element, text, { element, shape, data: [...Buffer.from(dataHex, "hex")] });
  jsonNested.push({ name, element, json: text, shape, dataHex });
}

for (const element of ELEMENT_NAMES) {
  const lower = element.toLowerCase();
  const values = NESTED[element];
  const cases = [
    [0, [], values.slice(5, 6)],
    [1, [4], values.slice(0, 4)],
    [2, [2, 3], values],
    [3, [3, 1, 2], values],
  ];
  for (const [rank, shape, picked] of cases)
    addNested(
      `${lower}-rank${rank}`,
      element,
      JSON.stringify(nest(picked, shape)),
      shape,
      hex(nestedElements(element, picked)),
    );
  addNested(`${lower}-empty`, element, "[]", [0], "");
}

// An empty array ends the shape: nothing below it says how deep the tensor is.
addNested("float32-two-empty-rows", "Float32", "[[],[]]", [2, 0], "");
addNested("float32-2x1x0", "Float32", "[[[]],[[]]]", [2, 1, 0], "");
addNested("int32-two-empty-rows", "Int32", "[[],[]]", [2, 0], "");
addNested("float32-rank8", "Float32", "[[[[[[[[1.5,-2]]]]]]]]", [1, 1, 1, 1, 1, 1, 1, 2], "0000c03f" + "000000c0");
addNested("float32-whitespace", "Float32", "[ [1, 2],\n  [3, 4] ]", [2, 2], "0000803f" + "00000040" + "00004040" + "00008040");

// Bool: true and false, or a number, where 0 is false and every other number true.
addNested("bool-as-numbers", "Bool", "[0,1,2,-1]", [4], "00010101");
addNested("bool-mixed", "Bool", "[[true,0],[1,false]]", [2, 2], "01000100");

// Integers.
addNested("int8-negative", "Int8", "[-1,-128,-127]", [3], "ff8081");
addNested("int16-negative", "Int16", "[-1,-32768]", [2], "ffff" + "0080");
addNested("int32-negative", "Int32", "[-1,-2147483648]", [2], "ffffffff" + "00000080");
addNested(
  "int64-safe-integer-bounds",
  "Int64",
  "[-9007199254740991,9007199254740991]",
  [2],
  "010000000000e0ff" + "ffffffffffff1f00",
);
addNested("uint64-safe-integer-bound", "UInt64", "[9007199254740991]", [1], "ffffffffffff1f00");

// Float32 and Float64 take any JSON number. It is read as binary64 and, for
// Float32, rounded once to nearest, ties to even.
addNested("float32-rounding-0.1", "Float32", "[0.1,-0.1]", [2], "cdcccc3d" + "cdccccbd");
// 16777217 and 16777219 lie halfway between two neighbours: each goes to the even one.
addNested("float32-ties-to-even", "Float32", "[16777217,16777219]", [2], "0000804b" + "0200804b");
// A magnitude that rounds past the largest finite Float32 is an infinity.
addNested("float32-overflow-is-infinity", "Float32", "[1e39,-1e39]", [2], "0000807f" + "000080ff");
// 3.4028235677973366e+38 is exactly halfway between the largest finite Float32
// and 2^128 and goes up; the binary64 below it goes down.
addNested(
  "float32-largest-finite-boundary",
  "Float32",
  "[3.4028235677973366e+38,3.4028235677973362e+38]",
  [2],
  "0000807f" + "ffff7f7f",
);
// The smallest subnormal is 2^-149, about 1.4e-45; half of it is about 7.006e-46.
addNested(
  "float32-subnormals",
  "Float32",
  "[1e-45,7e-46,7.1e-46,1e-50]",
  [4],
  "01000000" + "00000000" + "01000000" + "00000000",
);
// The decimal is above 1 + 2^-24, the midpoint of 1 and its Float32 neighbour,
// by less than binary64 can tell. Read as binary64 it is the midpoint and
// rounds to even, which is 1. A reader that converts the text straight to
// Float32 gets the neighbour (0100803f).
addNested(
  "float32-number-is-binary64-first",
  "Float32",
  "[1.00000005960464477539062500000000000000001]",
  [1],
  "0000803f",
);
addNested(
  "float32-negative-zero",
  "Float32",
  "[-0.0,0.0,-0,0]",
  [4],
  "00000080" + "00000000" + "00000080" + "00000000",
);
addNested("float64-negative-zero", "Float64", "[-0.0,0.0]", [2], "0000000000000080" + "0000000000000000");
addNested(
  "float64-exponent-forms",
  "Float64",
  "[1e2,1E-2,2.5e+1,-1.25E+2]",
  [4],
  "0000000000005940" + "7b14ae47e17a843f" + "0000000000003940" + "0000000000405fc0",
);
addNested(
  "float64-extremes",
  "Float64",
  "[5e-324,1.7976931348623157e+308,2.2250738585072014e-308]",
  [3],
  "0100000000000000" + "ffffffffffffef7f" + "0000000000001000",
);

// Float16 rounds once from binary64 to nearest, ties to even.
// 1.00048828125 and 1.00146484375 are the midpoints above 3c00 and above 3c01.
addNested("float16-ties-to-even", "Float16", "[1.00048828125,1.00146484375]", [2], "003c" + "023c");
// Just above and just below the first midpoint, by less than Float32 can
// tell: a conversion that goes through Float32 lands on the midpoint and
// answers 3c00 for both.
addNested("float16-rounds-once", "Float16", "[1.0004882812509095,1.0004882812490905]", [2], "013c" + "003c");
// 65520 is halfway between the largest finite Float16 (65504) and 2^16.
addNested(
  "float16-overflow-is-infinity",
  "Float16",
  "[65520,-65520,65519.99,1e10,-1e10]",
  [5],
  "007c" + "00fc" + "ff7b" + "007c" + "00fc",
);
// The smallest subnormal is 2^-24, about 5.96e-8. Half of it is a tie and goes
// to zero; the binary64 above the half goes up. 0.00006103515624 is just under
// the smallest normal number and rounds up to it.
addNested(
  "float16-subnormals",
  "Float16",
  "[5.960464477539063e-8,2.9802322387695312e-8,2.9802322387695316e-8,8.940696716308594e-8,1e-10,-1e-10,0.00006103515624]",
  [7],
  "0100" + "0000" + "0100" + "0200" + "0000" + "0080" + "0004",
);
addNested("float16-negative-zero", "Float16", "[-0.0,0.0]", [2], "0080" + "0000");

// BFloat16 rounds once from binary64 to nearest, ties to even.
// 1.00390625 and 1.01171875 are the midpoints above 3f80 and above 3f81.
addNested("bfloat16-ties-to-even", "BFloat16", "[1.00390625,1.01171875]", [2], "803f" + "823f");
// Just above and just below the first midpoint, by less than Float32 can
// tell: a conversion that goes through Float32 lands on the midpoint and
// answers 3f80 for both.
addNested("bfloat16-rounds-once", "BFloat16", "[1.0039062500000002,1.0039062499999998]", [2], "813f" + "803f");
// 2^128 - 2^119 is halfway between the largest finite BFloat16 and 2^128. It
// is below the largest finite Float32, which does not stop it overflowing.
addNested(
  "bfloat16-overflow-is-infinity",
  "BFloat16",
  "[3.39617752923046e+38,-3.39617752923046e+38,3.3961775292304597e+38,3.4028234663852886e+38,1e39]",
  [5],
  "807f" + "80ff" + "7f7f" + "807f" + "807f",
);
// The smallest subnormal is 2^-133, about 9.18e-41. Half of it is a tie and
// goes to zero; the binary64 above the half goes up; 1.5 times it is a tie
// that goes to 2. The binary64 just under 2^-126 rounds up to it.
addNested(
  "bfloat16-subnormals",
  "BFloat16",
  "[9.183549615799121e-41,4.591774807899561e-41,4.591774807899562e-41,1.3775324423698682e-40,1e-45,-1e-45,1.1754943508222874e-38]",
  [7],
  "0100" + "0000" + "0100" + "0200" + "0000" + "0080" + "8000",
);
addNested("bfloat16-negative-zero", "BFloat16", "[-0.0,0.0]", [2], "0080" + "0000");

// The FP8 elements narrow once from binary64 to nearest, ties to even, by the
// default rule of docs/tensor-quantized.md ("Narrowing"): an overflow is NaN in
// Float8E4M3 and an infinity in Float8E5M2, never the largest finite value.
// Every value here was checked against ml_dtypes 0.7.0.
const json8 = (...values) => `[${values.map((value) => (Object.is(value, -0) ? "-0.0" : String(value))).join(",")}]`;
// 1.0625 is the midpoint of 1 (38) and 1.125 (39); 1.1875 that of 39 and 1.25 (3a).
addNested("float8e4m3-ties-to-even", "Float8E4M3", json8(1.0625, 1.1875), [2], "38" + "3a");
// Above and below the midpoint by less than Float32 can tell: through Float32
// both land on the midpoint and give 38.
addNested("float8e4m3-rounds-once", "Float8E4M3", json8(1.0625 + 2 ** -30, 1.0625 - 2 ** -30), [2], "39" + "38");
// 464 is the midpoint of 448 and 480, which E4M3 does not have; the tie goes to 448.
addNested("float8e4m3-464-is-max", "Float8E4M3", json8(464), [1], "7e");
addNested("float8e4m3-overflow-is-nan", "Float8E4M3", json8(464.0001, 465, -1000), [3], "7f" + "7f" + "ff");
// The subnormal unit is 2^-9: half of it is a tie that goes to zero, 1.5 units go to 2^-9.
addNested("float8e4m3-subnormals", "Float8E4M3", json8(2 ** -10, 1.5 * 2 ** -10, -(2 ** -10)), [3], "00" + "01" + "80");
// 1.125 is the midpoint of 1 (3c) and 1.25 (3d); through Float16 1.125 + 2^-20 becomes 1.125 and 3c.
addNested("float8e5m2-rounds-once", "Float8E5M2", json8(1.125 + 2 ** -20), [1], "3d");
// 61440 is the midpoint of 57344 and 2^16; the tie goes up, to the infinity. -1000 is not an overflow.
addNested("float8e5m2-overflow-is-infinity", "Float8E5M2", json8(61440, 61439, -1000), [3], "7c" + "7b" + "e4");
addNested("float8e5m2-subnormals", "Float8E5M2", json8(2 ** -17, 2 ** -16), [2], "00" + "01");
addNested("float8-negative-zero", "Float8E4M3", "[-0.0,0.0,-0,0]", [4], "80" + "00" + "80" + "00");
addNested("float8e5m2-negative-zero", "Float8E5M2", "[-0.0,0.0,-0,0]", [4], "80" + "00" + "80" + "00");

// ---- jsonReads: the object form as a reader has to take it --------------------
//
// Texts that a writer of these libraries does not produce and a reader
// accepts. `declared` is the element type the reader is told, or null;
// `element` is the element type of the tensor it reads.

const jsonReads = [];
function addRead(name, declared, text, element, shape, dataHex) {
  agreeRead(`jsonReads/${name}`, declared, text, { element, shape, data: [...Buffer.from(dataHex, "hex")] });
  jsonReads.push({ name, declared, json: text, element, shape, dataHex });
}

const SIX = "AAAAPwAAgD4AAIA/AAAAQAAAQEAAAIBA";
const SIX_HEX = "0000003f0000803e0000803f" + "000000400000404000008040";
// As docs/tensor-type.md prints it, with spaces.
addRead(
  "doc-example-as-printed",
  null,
  `{ "dtype": "float32", "shape": [2, 3], "data": "${SIX}" }`,
  "Float32",
  [2, 3],
  SIX_HEX,
);
addRead(
  "members-in-another-order",
  null,
  `{"data":"${SIX}","shape":[2,3],"dtype":"float32"}`,
  "Float32",
  [2, 3],
  SIX_HEX,
);
addRead(
  "unknown-members-are-ignored",
  null,
  `{"version":1,"dtype":"float32","note":{"shape":[9]},"shape":[2,3],"data":"${SIX}","extra":null}`,
  "Float32",
  [2, 3],
  SIX_HEX,
);
addRead(
  "declared-element-agrees",
  "Float32",
  `{"dtype":"float32","shape":[2,3],"data":"${SIX}"}`,
  "Float32",
  [2, 3],
  SIX_HEX,
);
// JSON allows / to be written \/ in a string; the reader sees the same data.
addRead(
  "escaped-solidus-in-data",
  null,
  `{"dtype":"float32","shape":[2,3],"data":"${SIX.replace("/", "\\/")}"}`,
  "Float32",
  [2, 3],
  SIX_HEX,
);
addRead(
  "line-breaks",
  null,
  '{\n  "dtype": "int16",\n  "shape": [\n    2\n  ],\n  "data": "AQD//w=="\n}',
  "Int16",
  [2],
  "0100" + "ffff",
);
// A Bool element is one byte, 0 or 1. Any other byte is read as 1.
addRead("bool-bytes-other-than-0-and-1", null, '{"dtype":"bool","shape":[4],"data":"AAL/AQ=="}', "Bool", [4], "00010101");
addRead("empty", null, '{"dtype":"int64","shape":[0],"data":""}', "Int64", [0], "");
addRead("empty-rank3", null, '{"dtype":"float32","shape":[2,0,3],"data":""}', "Float32", [2, 0, 3], "");
addRead("rank0", null, '{"dtype":"float64","shape":[],"data":"AAAAAAAA8D8="}', "Float64", [], "000000000000f03f");

// ---- jsonRejects --------------------------------------------------------------
//
// Every entry is well-formed JSON that a tensor reader must refuse; it must not
// return a tensor. `element` is the element type the reader is told, or null.
// Each differs from a text that is accepted (`twin`, checked here and not
// written to the file) only in the one thing its reason names.

const jsonRejects = [];
function addJsonReject(name, element, text, reason, twin, twinElement = element) {
  JSON.parse(text); // the refusal is the tensor reader's, not the JSON parser's
  const readers = [
    ["reference reader", referenceRead],
    ["library", libraryRead],
  ];
  for (const [who, read] of readers) {
    let accepted = false;
    try {
      read(element, text);
      accepted = true;
    } catch {
      // expected
    }
    if (accepted) throw new Error(`jsonRejects/${name}: the ${who} accepted it.`);
  }
  checked++;
  // The text beside it, without the fault, is read by both and alike.
  agreeRead(`jsonRejects/${name} (twin)`, twinElement, twin, referenceRead(twinElement, twin));
  jsonRejects.push({ name, element, json: text, reason });
}

// Nested arrays.
addJsonReject("nested-ragged", "Float32", "[[1,2],[3]]", "The second row has 1 element where the first has 2.", "[[1,2],[3,4]]");
addJsonReject(
  "nested-ragged-longer-row",
  "Float32",
  "[[1,2],[3,4,5]]",
  "The second row has 3 elements where the first has 2.",
  "[[1,2],[3,4]]",
);
addJsonReject(
  "nested-array-where-number",
  "Float32",
  "[1,[2]]",
  "The first element is a number, so the rank is 1; the second element is an array.",
  "[1,2]",
);
addJsonReject(
  "nested-number-where-array",
  "Float32",
  "[[1],2]",
  "The first element is an array, so the rank is 2; the second element is a number.",
  "[[1],[2]]",
);
addJsonReject(
  "nested-deeper-array-in-a-row",
  "Float32",
  "[[1,2],[3,[4]]]",
  "An array where the rank found from the first elements (2) has a number.",
  "[[1,2],[3,4]]",
);
addJsonReject(
  "nested-9-levels",
  "Float32",
  "[[[[[[[[[1]]]]]]]]]",
  "Nine levels of arrays. A tensor has at most 8 dimensions.",
  "[[[[[[[[1]]]]]]]]",
);
addJsonReject(
  "nested-9-levels-empty",
  "Float32",
  "[[[[[[[[[]]]]]]]]]",
  "Nine levels of arrays, the innermost empty.",
  "[[[[[[[[]]]]]]]]",
);
addJsonReject(
  "nested-without-element-type",
  null,
  "[1,2,3]",
  "Nested arrays, and no element type to read them as.",
  "[1,2,3]",
  "Float32",
);
addJsonReject(
  "number-without-element-type",
  null,
  "5",
  "A bare number (rank 0), and no element type to read it as.",
  "5",
  "Int32",
);
addJsonReject("nested-string-where-number", "Float32", '["1"]', "A string where a number is expected.", "[1]");
addJsonReject(
  "string-where-number",
  "Float32",
  '"1"',
  "A string as the whole value, where a number (rank 0), an array or the object form is expected.",
  "1",
);
addJsonReject("nested-null-where-number", "Float32", "[1,null]", "null where a number is expected.", "[1,2]");
addJsonReject(
  "nested-boolean-where-number",
  "Float32",
  "[true]",
  "true where a number is expected. Only a Bool element can be true or false.",
  "[1]",
);
addJsonReject(
  "nested-object-where-number",
  "Float32",
  '[{"dtype":"float32","shape":[],"data":"AACAPw=="}]',
  "The object form inside nested arrays. It is accepted only as the whole value.",
  "[1]",
);
addJsonReject(
  "nested-string-for-bool",
  "Bool",
  '["true"]',
  "A string where true, false or a number is expected.",
  "[true]",
);

// Elements of nested arrays.
addJsonReject("uint8-above-range", "UInt8", "[256]", "256 does not fit UInt8.", "[255]");
addJsonReject("uint8-negative", "UInt8", "[-1]", "-1 does not fit UInt8.", "[1]");
addJsonReject("int8-above-range", "Int8", "[128]", "128 does not fit Int8.", "[127]");
addJsonReject("int8-below-range", "Int8", "[-129]", "-129 does not fit Int8.", "[-128]");
addJsonReject("uint16-above-range", "UInt16", "[65536]", "65536 does not fit UInt16.", "[65535]");
addJsonReject("int16-above-range", "Int16", "[32768]", "32768 does not fit Int16.", "[32767]");
addJsonReject("int16-below-range", "Int16", "[-32769]", "-32769 does not fit Int16.", "[-32768]");
addJsonReject("uint32-above-range", "UInt32", "[4294967296]", "4294967296 does not fit UInt32.", "[4294967295]");
addJsonReject("int32-above-range", "Int32", "[2147483648]", "2147483648 does not fit Int32.", "[2147483647]");
addJsonReject("int32-below-range", "Int32", "[-2147483649]", "-2147483649 does not fit Int32.", "[-2147483648]");
addJsonReject("uint64-negative", "UInt64", "[-1]", "-1 does not fit UInt64.", "[1]");
addJsonReject(
  "uint64-above-range",
  "UInt64",
  "[18446744073709551616]",
  "2^64 does not fit UInt64.",
  "[9007199254740991]",
);
addJsonReject(
  "int64-above-range",
  "Int64",
  "[9223372036854775808]",
  "2^63 does not fit Int64.",
  "[9007199254740991]",
);
addJsonReject(
  "int32-not-an-integer",
  "Int32",
  "[1.5]",
  "1.5 for an integer element. Nothing is rounded or truncated.",
  "[1]",
);
addJsonReject("uint8-not-an-integer", "UInt8", "[0.5]", "0.5 for an integer element.", "[0]");
addJsonReject("int64-not-an-integer", "Int64", "[0.1]", "0.1 for an integer element.", "[0]");
addJsonReject(
  "int32-rank0-not-an-integer",
  "Int32",
  "2.5",
  "2.5 for an integer element, as a bare number.",
  "2",
);

// The object form. WHOLE is Tensor<Float32>[1] holding 1.0.
const object = (...members) => `{${members.join(",")}}`;
const DTYPE = '"dtype":"float32"';
const SHAPE_1 = '"shape":[1]';
const DATA_1 = '"data":"AACAPw=="';
const WHOLE = object(DTYPE, SHAPE_1, DATA_1);
const FLOAT64_ONE = '{"dtype":"float64","shape":[1],"data":"AAAAAAAA8D8="}';

addJsonReject(
  "object-unknown-dtype",
  null,
  '{"dtype":"complex64","shape":[1],"data":"AAAAAAAAAAA="}',
  "complex64 is not an element type.",
  '{"dtype":"float64","shape":[1],"data":"AAAAAAAAAAA="}',
);
// docs/tensor-quantized.md, "Which E4M3": float8_e4m3 (ml_dtypes' IEEE-like E4M3) and the FNUZ
// variants are other byte meanings, never mapped to Float8E4M3.
addJsonReject(
  "object-dtype-float8-e4m3",
  null,
  '{"dtype":"float8_e4m3","shape":[1],"data":"OA=="}',
  "float8_e4m3 is ml_dtypes' IEEE-like E4M3, with infinities; Float8E4M3 is float8_e4m3fn.",
  '{"dtype":"float8_e4m3fn","shape":[1],"data":"OA=="}',
);
addJsonReject(
  "object-dtype-float8-e4m3fnuz",
  null,
  '{"dtype":"float8_e4m3fnuz","shape":[1],"data":"OA=="}',
  "float8_e4m3fnuz (bias 8, NaN 0x80) is not an element type.",
  '{"dtype":"float8_e4m3fn","shape":[1],"data":"OA=="}',
);
addJsonReject(
  "object-dtype-in-another-case",
  null,
  object('"dtype":"Float32"', SHAPE_1, DATA_1),
  "The dtype names are lower case: float32, not Float32.",
  WHOLE,
);
addJsonReject(
  "object-dtype-not-declared-element",
  "Float32",
  FLOAT64_ONE,
  "The reader is told Float32 and the value says float64. The element type is never converted.",
  FLOAT64_ONE,
  "Float64",
);
addJsonReject(
  "object-dtype-of-the-same-width",
  "Int32",
  WHOLE,
  "The reader is told Int32 and the value says float32. The same width is still another element type.",
  WHOLE,
  "Float32",
);
addJsonReject("object-without-dtype", null, object(SHAPE_1, DATA_1), "No dtype member.", WHOLE);
addJsonReject(
  "object-without-dtype-with-declared-element",
  "Float32",
  object(SHAPE_1, DATA_1),
  "No dtype member. The element type the reader is told does not stand in for it.",
  WHOLE,
);
addJsonReject("object-without-shape", null, object(DTYPE, DATA_1), "No shape member.", WHOLE);
addJsonReject("object-without-data", null, object(DTYPE, SHAPE_1), "No data member.", WHOLE);
addJsonReject("object-empty", null, "{}", "No member at all.", WHOLE);
addJsonReject("object-dtype-not-a-string", null, object('"dtype":10', SHAPE_1, DATA_1), "dtype is a number.", WHOLE);
addJsonReject("object-shape-not-an-array", null, object(DTYPE, '"shape":1', DATA_1), "shape is a number.", WHOLE);
addJsonReject("object-shape-string-size", null, object(DTYPE, '"shape":["1"]', DATA_1), "A size is a string.", WHOLE);
addJsonReject("object-shape-fractional-size", null, object(DTYPE, '"shape":[1.5]', DATA_1), "A size is 1.5.", WHOLE);
addJsonReject("object-shape-negative-size", null, object(DTYPE, '"shape":[-1]', DATA_1), "A size is -1.", WHOLE);
addJsonReject(
  "object-shape-null-size",
  null,
  object(DTYPE, '"shape":[null]', DATA_1),
  "A size is null. A value has no free size.",
  WHOLE,
);
addJsonReject(
  "object-shape-9-sizes",
  null,
  object(DTYPE, '"shape":[1,1,1,1,1,1,1,1,1]', DATA_1),
  "Nine sizes. A tensor has at most 8 dimensions.",
  object(DTYPE, '"shape":[1,1,1,1,1,1,1,1]', DATA_1),
);
addJsonReject(
  "object-data-not-a-string",
  null,
  object(DTYPE, SHAPE_1, '"data":[0,0,128,63]'),
  "data is an array of numbers.",
  WHOLE,
);
addJsonReject("object-data-null", null, object(DTYPE, SHAPE_1, '"data":null'), "data is null.", WHOLE);
addJsonReject(
  "object-data-too-short",
  null,
  object(DTYPE, '"shape":[2]', DATA_1),
  "Tensor<Float32>[2] needs 8 bytes; data holds 4.",
  WHOLE,
);
addJsonReject(
  "object-data-too-long",
  null,
  object(DTYPE, SHAPE_1, '"data":"AACAPwAAgD8="'),
  "Tensor<Float32>[1] needs 4 bytes; data holds 8.",
  WHOLE,
);
addJsonReject(
  "object-data-not-whole-elements",
  null,
  object(DTYPE, SHAPE_1, '"data":"AACA"'),
  "Tensor<Float32>[1] needs 4 bytes; data holds 3.",
  WHOLE,
);
addJsonReject(
  "object-data-for-empty-tensor",
  null,
  object(DTYPE, '"shape":[0]', DATA_1),
  "Tensor<Float32>[0] needs 0 bytes; data holds 4.",
  object(DTYPE, '"shape":[0]', '"data":""'),
);
addJsonReject(
  "object-empty-data-for-rank0",
  null,
  object(DTYPE, '"shape":[]', '"data":""'),
  "Tensor<Float32>[] (rank 0) holds one element and needs 4 bytes; data is empty.",
  object(DTYPE, '"shape":[]', DATA_1),
);
addJsonReject(
  "object-element-count-wraps-to-zero",
  null,
  '{"dtype":"uint8","shape":[65536,65536,65536,65536],"data":""}',
  "Four sizes of 65536: the element count is exactly 2^64, which a wrapping multiply turns into 0 and then matches the empty data.",
  '{"dtype":"uint8","shape":[65536,65536,65536,0],"data":""}',
);
addJsonReject(
  "object-base64-bad-character",
  null,
  object(DTYPE, SHAPE_1, '"data":"AACA*w=="'),
  "* is not a base64 character.",
  WHOLE,
);
addJsonReject(
  "object-base64-url-alphabet",
  null,
  '{"dtype":"uint8","shape":[3],"data":"-_-_"}',
  "- and _ belong to the URL alphabet. data is standard base64, with + and /.",
  '{"dtype":"uint8","shape":[3],"data":"+/+/"}',
);
addJsonReject(
  "object-base64-space-inside",
  null,
  object(DTYPE, SHAPE_1, '"data":"AACA Pw=="'),
  "A space inside data. Nothing is skipped.",
  WHOLE,
);
addJsonReject(
  "object-base64-line-feed-inside",
  null,
  object(DTYPE, SHAPE_1, '"data":"AACA\\nPw=="'),
  "A line feed inside data. Nothing is skipped.",
  WHOLE,
);
addJsonReject(
  "object-base64-without-padding",
  null,
  object(DTYPE, SHAPE_1, '"data":"AACAPw"'),
  "The two padding characters are missing.",
  WHOLE,
);
addJsonReject(
  "object-base64-one-padding-short",
  null,
  object(DTYPE, SHAPE_1, '"data":"AACAPw="'),
  "One padding character where two are needed: the length is not a multiple of 4.",
  WHOLE,
);
addJsonReject(
  "object-base64-padding-too-long",
  null,
  object(DTYPE, SHAPE_1, '"data":"AACAPw==="'),
  "Three padding characters where two are needed.",
  WHOLE,
);
addJsonReject(
  "object-base64-padding-inside",
  null,
  '{"dtype":"uint8","shape":[2],"data":"AA==AA=="}',
  "Padding before the end: two padded texts joined.",
  '{"dtype":"uint8","shape":[2],"data":"AAA="}',
);
addJsonReject(
  "object-base64-padding-alone",
  null,
  '{"dtype":"uint8","shape":[0],"data":"===="}',
  "A group of padding alone.",
  '{"dtype":"uint8","shape":[0],"data":""}',
);
addJsonReject(
  "object-base64-three-padding",
  null,
  '{"dtype":"uint8","shape":[0],"data":"A==="}',
  "One character and three of padding. A group carries at least two characters.",
  '{"dtype":"uint8","shape":[0],"data":""}',
);

// ---- float8Narrowing -----------------------------------------------------------
//
// docs/tensor-quantized.md, "Narrowing": the narrowing helper of every library,
// from binary64 to an FP8 element, by the default rule (`bits`) and with
// `saturate` (`saturateBits`). Python and Go have no JSON form, so these are the
// vectors all four check their helpers against. `input` is the binary64 bit
// pattern, big-endian, in hex: a test builds the number from those bits, never
// from a platform NaN constant. `signVisible` marks an input whose result
// depends on the sign of a NaN, which a JavaScript number does not carry
// reliably; TypeScript skips those entries.
//
// The entry of kind "cast" is Casting rule 2 of docs/tensor-type.md, checked by
// .NET and TypeScript only: `list`, given where `declared` is declared, becomes a
// tensor of `dataHex`, on the sender and on the receiver alike.

const float8Narrowing = [];
const doubleBits = (value) => {
  const raw = new DataView(new ArrayBuffer(8));
  raw.setFloat64(0, value);
  return raw.getBigUint64(0);
};
const doubleOfBits = (bits) => {
  const raw = new DataView(new ArrayBuffer(8));
  raw.setBigUint64(0, bits);
  return raw.getFloat64(0);
};
function addNarrowing(name, element, input, bits, saturateBits, signVisible = false) {
  const pattern = typeof input === "bigint" ? input : doubleBits(input);
  for (const [saturate, expected] of [[false, bits], [true, saturateBits]]) {
    const reference = referenceFloat8(element, pattern, saturate);
    if (reference !== expected)
      throw new Error(`float8Narrowing/${name}: the reference gives ${reference.toString(16)}, expected ${expected.toString(16)}.`);
    if (!signVisible) {
      const produced = LIBRARY_FLOAT8[element].narrow(doubleOfBits(pattern), saturate);
      if (produced !== expected)
        throw new Error(`float8Narrowing/${name}: the library gives ${produced.toString(16)}, expected ${expected.toString(16)}.`);
    }
    checked++;
  }
  float8Narrowing.push({
    name,
    kind: "narrow",
    element,
    input: pattern.toString(16).padStart(16, "0"),
    bits: bits.toString(16).padStart(2, "0"),
    saturateBits: saturateBits.toString(16).padStart(2, "0"),
    signVisible,
  });
}

/** An entry whose result does not depend on `saturate`. */
const narrowing = (name, element, input, bits) => addNarrowing(name, element, input, bits, bits);

// Float8E4M3: bias 7, no infinities, NaN only at S.1111.111, largest finite 448.
narrowing("float8e4m3-one", "Float8E4M3", 1, 0x38);
narrowing("float8e4m3-tie-to-even-down", "Float8E4M3", 1.0625, 0x38);
narrowing("float8e4m3-tie-to-even-up", "Float8E4M3", 1.1875, 0x3a);
narrowing("float8e4m3-rounds-once-above", "Float8E4M3", 1.0625 + 2 ** -30, 0x39);
narrowing("float8e4m3-rounds-once-below", "Float8E4M3", 1.0625 - 2 ** -30, 0x38);
narrowing("float8e4m3-largest-finite", "Float8E4M3", 448, 0x7e);
narrowing("float8e4m3-negative-largest-finite", "Float8E4M3", -448, 0xfe);
narrowing("float8e4m3-464", "Float8E4M3", 464, 0x7e);
addNarrowing("float8e4m3-464.0001", "Float8E4M3", 464.0001, 0x7f, 0x7e);
addNarrowing("float8e4m3-465", "Float8E4M3", 465, 0x7f, 0x7e);
addNarrowing("float8e4m3-negative-1000", "Float8E4M3", -1000, 0xff, 0xfe);
addNarrowing("float8e4m3-1e300", "Float8E4M3", 1e300, 0x7f, 0x7e);
addNarrowing("float8e4m3-infinity", "Float8E4M3", Infinity, 0x7f, 0x7e);
addNarrowing("float8e4m3-negative-infinity", "Float8E4M3", -Infinity, 0xff, 0xfe);
narrowing("float8e4m3-smallest-normal", "Float8E4M3", 2 ** -6, 0x08);
narrowing("float8e4m3-tie-below-smallest-normal", "Float8E4M3", 2 ** -6 - 2 ** -10, 0x08);
narrowing("float8e4m3-largest-subnormal", "Float8E4M3", 7 * 2 ** -9, 0x07);
narrowing("float8e4m3-smallest-subnormal", "Float8E4M3", 2 ** -9, 0x01);
narrowing("float8e4m3-half-subnormal", "Float8E4M3", 2 ** -10, 0x00);
narrowing("float8e4m3-negative-half-subnormal", "Float8E4M3", -(2 ** -10), 0x80);
narrowing("float8e4m3-one-and-a-half-subnormals", "Float8E4M3", 1.5 * 2 ** -10, 0x01);
narrowing("float8e4m3-above-half-subnormal", "Float8E4M3", 2 ** -10 + 2 ** -40, 0x01);
narrowing("float8e4m3-smallest-double", "Float8E4M3", 5e-324, 0x00);
narrowing("float8e4m3-zero", "Float8E4M3", 0, 0x00);
narrowing("float8e4m3-negative-zero", "Float8E4M3", -0, 0x80);
narrowing("float8e4m3-nan", "Float8E4M3", 0x7ff8000000000000n, 0x7f);
narrowing("float8e4m3-nan-payload", "Float8E4M3", 0x7ff0000000000001n, 0x7f);
addNarrowing("float8e4m3-negative-nan", "Float8E4M3", 0xfff8000000000000n, 0xff, 0xff, true);

// Float8E5M2: bias 15, the upper byte of a binary16, largest finite 57344.
narrowing("float8e5m2-one", "Float8E5M2", 1, 0x3c);
narrowing("float8e5m2-tie-to-even", "Float8E5M2", 1.125, 0x3c);
narrowing("float8e5m2-rounds-once", "Float8E5M2", 1.125 + 2 ** -20, 0x3d);
narrowing("float8e5m2-largest-finite", "Float8E5M2", 57344, 0x7b);
narrowing("float8e5m2-61439", "Float8E5M2", 61439, 0x7b);
addNarrowing("float8e5m2-61440", "Float8E5M2", 61440, 0x7c, 0x7b);
addNarrowing("float8e5m2-negative-61440", "Float8E5M2", -61440, 0xfc, 0xfb);
narrowing("float8e5m2-negative-1000", "Float8E5M2", -1000, 0xe4);
addNarrowing("float8e5m2-negative-1e6", "Float8E5M2", -1e6, 0xfc, 0xfb);
addNarrowing("float8e5m2-infinity", "Float8E5M2", Infinity, 0x7c, 0x7b);
addNarrowing("float8e5m2-negative-infinity", "Float8E5M2", -Infinity, 0xfc, 0xfb);
narrowing("float8e5m2-smallest-normal", "Float8E5M2", 2 ** -14, 0x04);
narrowing("float8e5m2-smallest-subnormal", "Float8E5M2", 2 ** -16, 0x01);
narrowing("float8e5m2-half-subnormal", "Float8E5M2", 2 ** -17, 0x00);
narrowing("float8e5m2-negative-half-subnormal", "Float8E5M2", -(2 ** -17), 0x80);
narrowing("float8e5m2-one-and-a-half-subnormals", "Float8E5M2", 1.5 * 2 ** -16, 0x02);
narrowing("float8e5m2-zero", "Float8E5M2", 0, 0x00);
narrowing("float8e5m2-negative-zero", "Float8E5M2", -0, 0x80);
narrowing("float8e5m2-nan", "Float8E5M2", 0x7ff8000000000000n, 0x7e);
narrowing("float8e5m2-nan-payload", "Float8E5M2", 0x7ff0000000000001n, 0x7e);
narrowing("float8e5m2-nan-quiet-payload", "Float8E5M2", 0x7ff4000000000000n, 0x7e);
addNarrowing("float8e5m2-negative-nan", "Float8E5M2", 0xfff8000000000000n, 0xfe, 0xfe, true);

// Every input of the jsonNested entries of the FP8 elements is here too.
for (const entry of jsonNested.filter((entry) => entry.element in FLOAT8_FORMATS && !/-rank\d$|-empty$/.test(entry.name))) {
  const values = JSON.parse(entry.json).flat(Infinity);
  values.forEach((value, at) => {
    const known = float8Narrowing.some(
      (other) => other.element === entry.element && other.input === doubleBits(value).toString(16).padStart(16, "0"),
    );
    if (!known) throw new Error(`float8Narrowing: ${value} of jsonNested/${entry.name} has no entry.`);
    if (entry.dataHex.slice(at * 2, at * 2 + 2) !== referenceFloat8(entry.element, value).toString(16).padStart(2, "0"))
      throw new Error(`jsonNested/${entry.name}: element ${at} disagrees with the narrowing.`);
  });
}

// Casting rule 2: a list of numbers where a tensor of an FP8 element is declared.
function addCast(name, element, declared, list, dataHex) {
  const declaration = libDescriptor(element, false, declared.length, declared);
  for (const receive of [false, true]) {
    const tensor = castToDeclared(declaration, list, () => "Argument `values` of `Load`", receive);
    if (!(tensor instanceof Tensor) || TruIdentifier[tensor.element] !== element || hex(tensor.toBytes()) !== dataHex)
      throw new Error(`float8Narrowing/${name}: the library casts to ${tensor}.`);
    checked++;
  }
  const reference = hex(list.map((value) => referenceFloat8(element, value)));
  if (reference !== dataHex) throw new Error(`float8Narrowing/${name}: the reference gives ${reference}.`);
  float8Narrowing.push({
    name,
    kind: "cast",
    element,
    declared: hex(descriptor(element, false, declared.length, declared)),
    list,
    dataHex,
  });
}

addCast("float8e4m3-casting-rule-2", "Float8E4M3", [null], [1, 465], "38" + "7f");

// ---- regions ------------------------------------------------------------------
//
// docs/tensor-type.md, "Region updates". A region is `size` elements in every
// dimension, starting at `offset`. `whole` is the tensor's elements, `region`
// the elements of the region (what copying it out gives, in the row-major
// order of the region), `patch` other elements of the region's size and
// `after` the tensor's elements once `patch` is assigned at `offset`. All four
// are raw little-endian elements in hex, as `dataHex` is elsewhere. `dtype` is
// the name the JSON form uses.

/** `count` elements that differ from one another, so that a misplaced element shows. */
function distinct(element, count, seed = 0) {
  return Array.from({ length: count }, (_, index) => {
    switch (element) {
      case "Bool":
        return (index * 5 + seed) % 3 === 0 ? 1 : 0;
      case "UInt8":
        return (index * 7 + seed + 1) & 0xff;
      case "Int8":
        return ((index * 7 + seed) & 0xff) - 128;
      case "UInt16":
        return index * 257 + seed + 1;
      case "Int16":
        return index * 257 + seed - 1000;
      case "UInt32":
        return index * 65537 + seed + 1;
      case "Int32":
        return index * 65537 + seed - 100000;
      case "Float32":
        return index + seed + 0.5;
      case "UInt64":
        return BigInt(index) * 0x100000001n + BigInt(seed) + 1n;
      case "Int64":
        return BigInt(index) * 0x100000001n + BigInt(seed) - 0x200000000n;
      case "Float64":
        return index + seed + 0.1;
      case "Float16":
        return 0x3c00 + index + seed; // bit patterns: 1 and the values after it
      case "BFloat16":
        return 0x3f80 + index + seed; // bit patterns: 1 and the values after it
      case "Float8E4M3":
      case "Float8E5M2":
        return (0x38 + index + seed) & 0xff; // bit patterns
      default:
        throw new Error(`Unknown element ${element}.`);
    }
  });
}

const product = (sizes) => sizes.reduce((a, b) => a * b, 1);

/** Reference rule: the region has the rank of the tensor and lies inside it in every dimension. */
function referenceFits(shape, offset, size) {
  return (
    offset.length === shape.length &&
    size.length === shape.length &&
    shape.every((extent, i) => offset[i] >= 0 && size[i] >= 0 && offset[i] + size[i] <= extent)
  );
}

/**
 * Reference walk: the row-major position in the whole tensor of every element
 * of the region, in the row-major order of the region. One element at a time.
 */
function referencePositions(shape, offset, size) {
  const positions = [];
  const walk = (dimension, base) => {
    if (dimension === shape.length) {
      positions.push(base);
      return;
    }
    const stride = product(shape.slice(dimension + 1));
    for (let i = 0; i < size[dimension]; i++) walk(dimension + 1, base + (offset[dimension] + i) * stride);
  };
  walk(0, 0);
  return positions;
}

const regions = [];
function addRegion(name, element, shape, offset, size) {
  if (!referenceFits(shape, offset, size)) throw new Error(`regions/${name}: the region does not exist.`);
  const width = ELEMENTS[element][1];
  const whole = elements(element, distinct(element, product(shape)));
  const positions = referencePositions(shape, offset, size);
  if (positions.length !== product(size)) throw new Error(`regions/${name}: the reference walk is wrong.`);
  const patch = elements(element, distinct(element, positions.length, 100));
  const region = new Uint8Array(positions.length * width);
  const after = Uint8Array.from(whole);
  positions.forEach((position, index) => {
    region.set(whole.subarray(position * width, (position + 1) * width), index * width);
    after.set(patch.subarray(index * width, (index + 1) * width), position * width);
  });

  const tensor = libTensor(element, shape, whole);
  const copied = tensor.copyRegion(offset, size);
  if (copied.element !== tensor.element || copied.shape.length !== size.length || copied.shape.join() !== size.join())
    throw new Error(`regions/${name}: the copy is ${copied}.`);
  agree(`regions/${name} (copy)`, region, copied.toBytes());
  tensor.assignRegion(new TensorRegion(offset, libTensor(element, size, patch)));
  agree(`regions/${name} (assign)`, after, tensor.toBytes());
  // The copy is not a view: assigning to the tensor left it as it was.
  agree(`regions/${name} (copy after assign)`, region, copied.toBytes());

  regions.push({
    name,
    dtype: DTYPES[element],
    shape,
    offset,
    size,
    whole: hex(whole),
    region: hex(region),
    patch: hex(patch),
    after: hex(after),
  });
}

addRegion("float32-at-the-origin", "Float32", [4, 5], [0, 0], [2, 3]);
addRegion("float32-interior", "Float32", [4, 5], [1, 1], [2, 3]);
addRegion("float32-touching-the-far-edge", "Float32", [4, 5], [2, 3], [2, 2]);
addRegion("float32-whole-tensor", "Float32", [4, 5], [0, 0], [4, 5]);
addRegion("float32-one-row", "Float32", [4, 5], [2, 0], [1, 5]);
addRegion("float32-first-row", "Float32", [4, 5], [0, 0], [1, 5]);
addRegion("float32-last-row", "Float32", [4, 5], [3, 0], [1, 5]);
addRegion("float32-block-of-whole-rows", "Float32", [4, 5], [1, 0], [2, 5]);
addRegion("float32-one-column", "Float32", [4, 5], [0, 3], [4, 1]);
addRegion("float32-last-column", "Float32", [4, 5], [0, 4], [4, 1]);
addRegion("float32-one-element", "Float32", [4, 5], [3, 4], [1, 1]);
addRegion("float32-rank1", "Float32", [8], [3], [4]);
addRegion("float32-rank1-whole", "Float32", [8], [0], [8]);
addRegion("float32-rank1-last-element", "Float32", [8], [7], [1]);
// The trailing dimensions are whole, so the region is one run of elements.
addRegion("float32-rank3-whole-trailing-dimensions", "Float32", [3, 2, 4], [1, 0, 0], [2, 2, 4]);
addRegion("float32-rank3-whole-last-dimension", "Float32", [3, 2, 4], [0, 1, 0], [3, 1, 4]);
addRegion("float32-rank3-whole-middle-dimension", "Float32", [3, 2, 4], [1, 0, 1], [2, 2, 2]);
addRegion("float32-rank3-interior", "Float32", [3, 4, 5], [1, 1, 1], [1, 2, 3]);
addRegion("float32-rank3-far-corner", "Float32", [3, 4, 5], [2, 3, 4], [1, 1, 1]);
// A size of 0 is a region without elements. It exists wherever its offset does.
addRegion("float32-empty-region", "Float32", [4, 5], [1, 2], [0, 3]);
addRegion("float32-empty-region-in-the-last-dimension", "Float32", [4, 5], [1, 2], [2, 0]);
addRegion("float32-empty-region-at-the-end", "Float32", [4, 5], [4, 5], [0, 0]);
addRegion("float32-region-of-an-empty-tensor", "Float32", [0, 3], [0, 0], [0, 3]);
addRegion("uint8-rank8", "UInt8", [1, 2, 1, 2, 1, 2, 1, 2], [0, 1, 0, 0, 0, 1, 0, 0], [1, 1, 1, 2, 1, 1, 1, 2]);
for (const element of ELEMENT_NAMES) {
  const lower = element.toLowerCase();
  addRegion(`${lower}-3x4-interior`, element, [3, 4], [1, 1], [2, 2]);
  addRegion(`${lower}-3x4-one-row`, element, [3, 4], [2, 0], [1, 4]);
  // A tensor of rank 0 has one region: itself.
  addRegion(`${lower}-rank0`, element, [], [], []);
}

// ---- regionRejects ------------------------------------------------------------
//
// A region that does not exist in the tensor. Copying it out fails with
// `message`, exactly; so does assigning a region of that size at that offset.

const regionRejects = [];
function addRegionReject(name, element, shape, offset, size) {
  if (referenceFits(shape, offset, size)) throw new Error(`regionRejects/${name}: the region exists.`);
  const message =
    `Tensor<${element}>[${shape.join(",")}] has no region of size [${size.join(",")}] ` +
    `at offset [${offset.join(",")}].`;
  const tensor = libTensor(element, shape, elements(element, distinct(element, product(shape))));
  let thrown = null;
  try {
    tensor.copyRegion(offset, size);
  } catch (error) {
    thrown = error.message;
  }
  if (thrown !== message)
    throw new Error(`regionRejects/${name}: the library says ${JSON.stringify(thrown)}, expected ${JSON.stringify(message)}.`);
  checked++;
  regionRejects.push({ name, dtype: DTYPES[element], shape, offset, size, message });
}

// The error text is the same in every library; this is its example.
addRegionReject("size-larger-than-the-dimension-in-a-row", "Float32", [2, 3], [1, 0], [1, 4]);
addRegionReject("one-past-the-edge-rows", "Float32", [2, 3], [1, 0], [2, 3]);
addRegionReject("one-past-the-edge-columns", "Float32", [2, 3], [0, 1], [2, 3]);
addRegionReject("one-past-the-edge-one-element", "Float32", [2, 3], [1, 3], [1, 1]);
addRegionReject("offset-at-the-end-with-a-size", "Float32", [2, 3], [2, 0], [1, 3]);
addRegionReject("offset-at-the-end-in-the-last-dimension", "Float32", [2, 3], [0, 3], [2, 1]);
// An empty region exists at the end of a dimension and not past it.
addRegionReject("empty-region-past-the-end", "Float32", [2, 3], [3, 0], [0, 3]);
addRegionReject("too-few-dimensions", "Float32", [2, 3], [1], [1]);
addRegionReject("too-many-dimensions", "Float32", [2, 3], [0, 0, 0], [1, 1, 1]);
addRegionReject("offset-and-size-of-different-ranks", "Float32", [2, 3], [0, 0], [1]);
addRegionReject("dimensions-for-a-rank0-tensor", "Float32", [], [0], [1]);
addRegionReject("no-dimensions-for-a-rank1-tensor", "Float32", [4], [], []);
addRegionReject("negative-offset", "Float32", [2, 3], [-1, 0], [1, 3]);
addRegionReject("negative-offset-in-the-last-dimension", "Float32", [2, 3], [0, -1], [2, 3]);
addRegionReject("negative-size", "Float32", [2, 3], [0, 0], [-1, 3]);
addRegionReject("size-larger-than-the-dimension", "Float32", [2, 3], [0, 0], [3, 3]);
addRegionReject("size-larger-than-the-dimension-rank1", "Float32", [4], [0], [5]);
addRegionReject("rank1-one-past-the-edge", "Float32", [4], [2], [3]);
addRegionReject("rank3-one-past-the-edge-in-the-middle", "Float32", [3, 4, 5], [0, 3, 0], [3, 2, 5]);
addRegionReject("region-of-an-empty-tensor", "Float32", [0, 3], [0, 0], [1, 3]);
addRegionReject("int64-one-past-the-edge", "Int64", [2, 2], [1, 1], [1, 2]);
addRegionReject("float16-one-past-the-edge", "Float16", [2, 2], [1, 1], [2, 1]);
addRegionReject("bfloat16-one-past-the-edge", "BFloat16", [2, 2], [1, 1], [1, 2]);
addRegionReject("float8e5m2-one-past-the-edge", "Float8E5M2", [2, 2], [1, 1], [2, 1]);
addRegionReject("bool-size-larger-than-the-dimension", "Bool", [3], [0], [4]);

// ---- notifications ------------------------------------------------------------
//
// Whole packets, as a node sends them: PropertyModified (action 0) whose value
// is a tensor, and PropertyRegionModified (action 2). `packet` is every byte,
// the first included (0x20 or 0x22). The arguments are
//
//   ResourceId  UInt32, in the narrowest of UInt8, UInt16 and UInt32
//   Generation  16 bytes, as raw data
//   Revision    UInt64, in the narrowest of UInt8, UInt16, UInt32 and UInt64
//   RecordedAt  DateTime: 100 ns ticks since 0001-01-01 UTC, little-endian
//   Index       UInt8
//   Base        only for action 2: the age the property had before the region
//               update, 0 when it was never modified; UInt64, written as
//               Revision is
//   Offset      only for action 2: TypedList<UInt32>, group-varint
//   Value       the tensor; for action 2, the elements of the region
//
// `generation` and `data` are hex, `revision` and `base` are decimal strings
// and `recordedAt` an ISO-8601 UTC time with milliseconds. `base` and `offset`
// are null for action 0.

const LIST = 0x42;
const RAW_DATA = 0x40;
const DATE_TIME = 0x23;
const UINT8 = 0x08;
const UINT32_ELEMENT = 0x08; // the TRU identifier of UInt32, as in ELEMENTS
/** 0001-01-01 to 1970-01-01, in ticks of 100 ns. */
const UNIX_EPOCH_TICKS = 621355968000000000n;

/** An unsigned integer in the narrowest TDU that holds it. */
function unsigned(value) {
  if (value <= 0xffn) return [0x08, ...littleEndian(value, 1)];
  if (value <= 0xffffn) return [0x10, ...littleEndian(value, 2)];
  if (value <= 0xffffffffn) return [0x18, ...littleEndian(value, 4)];
  return [0x20, ...littleEndian(value, 8)];
}

/**
 * The group-varint form of UInt32 values. A value below 128 is one byte. Other
 * values go in runs of equal width: a header 1cccccww, with the count less one
 * in c and the width in bytes less one in w, then the values, little-endian.
 * A header counts up to 28 values, which is more than a shape has dimensions.
 */
function groupUInt32(values) {
  const widthOf = (value) => (value <= 0xff ? 1 : value <= 0xffff ? 2 : value <= 0xffffff ? 3 : 4);
  const out = [];
  for (let i = 0; i < values.length; ) {
    if (values[i] <= 0x7f) {
      out.push(values[i++]);
      continue;
    }
    const width = widthOf(values[i]);
    let count = 1;
    while (i + count < values.length && values[i + count] > 0x7f && widthOf(values[i + count]) === width) count++;
    if (count > 28) throw new Error("The reference encoder writes short runs only.");
    out.push(0x80 | ((count - 1) << 2) | (width - 1));
    for (let k = 0; k < count; k++) out.push(...littleEndian(BigInt(values[i + k]), width));
    i += count;
  }
  return out;
}

const notifications = [];
function addNotification(name, entry, element, shape, data) {
  const { action, resourceId, generation, revision, recordedAt, index, base, offset } = entry;
  if ((action === 2) !== (offset !== null)) throw new Error(`notifications/${name}: only a region has an offset.`);
  if ((action === 2) !== (base !== null)) throw new Error(`notifications/${name}: only a region has a base.`);
  if (offset !== null && offset.length !== shape.length)
    throw new Error(`notifications/${name}: the offset has one entry per dimension.`);
  const generationBytes = [...Buffer.from(generation, "hex")];
  if (generationBytes.length !== 16) throw new Error(`notifications/${name}: a generation is 16 bytes.`);
  const time = new Date(recordedAt);
  if (time.toISOString() !== recordedAt) throw new Error(`notifications/${name}: ${recordedAt} is not the form used here.`);
  if (String(BigInt(revision)) !== revision) throw new Error(`notifications/${name}: the revision is a decimal string.`);
  if (base !== null && (String(BigInt(base)) !== base || BigInt(base) >= BigInt(revision)))
    throw new Error(`notifications/${name}: the base is a decimal string, and a revision before the update's.`);

  const reference = concat(
    [0x20 | action],
    tdu(
      LIST,
      concat(
        unsigned(BigInt(resourceId)),
        tdu(RAW_DATA, generationBytes),
        unsigned(BigInt(revision)),
        [DATE_TIME, ...littleEndian(BigInt(time.getTime()) * 10000n + UNIX_EPOCH_TICKS, 8)],
        unsigned(BigInt(index)),
        base === null ? [] : unsigned(BigInt(base)),
        offset === null ? [] : tdu(TYPED, concat([LIST_DESCRIPTOR, UINT32_ELEMENT], groupUInt32(offset))),
        tensorValue(element, shape, data),
      ),
    ),
  );

  // The library's general composer, given the arguments with their widths.
  const args = [uint32(resourceId), Uint8Array.from(generationBytes), u64(BigInt(revision)), time, u16(index)];
  if (offset !== null) args.push(u64(BigInt(base)), typedList(t.u32, offset));
  args.push(libTensor(element, shape, data));
  const body = Codec.compose(args);
  const composed = new Uint8Array(1 + body.length);
  composed[0] = 0x20 | action;
  composed.set(body, 1);
  const packet = agree(`notifications/${name}`, reference, composed);

  // And it parses back to the same arguments.
  const parsed = Codec.parse(Uint8Array.from(reference), 1);
  const value = parsed[parsed.length - 1];
  if (
    !Array.isArray(parsed) ||
    parsed.length !== (offset === null ? 6 : 8) ||
    Number(parsed[0]) !== resourceId ||
    hex(parsed[1]) !== generation ||
    BigInt(parsed[2]) !== BigInt(revision) ||
    !(parsed[3] instanceof Date) ||
    parsed[3].getTime() !== time.getTime() ||
    Number(parsed[4]) !== index ||
    (base !== null && BigInt(parsed[5]) !== BigInt(base)) ||
    (offset !== null && (parsed[6].length !== offset.length || parsed[6].join() !== offset.join())) ||
    !(value instanceof Tensor) ||
    TruIdentifier[value.element] !== element ||
    value.shape.length !== shape.length ||
    value.shape.join() !== shape.join() ||
    hex(value.toBytes()) !== hex(data)
  )
    throw new Error(`notifications/${name}: does not parse back.`);
  checked++;

  notifications.push({
    name,
    action,
    resourceId,
    generation,
    revision,
    recordedAt,
    index,
    base,
    offset,
    dtype: DTYPES[element],
    shape,
    data: hex(data),
    packet,
  });
}

const GENERATION = "000102030405060708090a0b0c0d0e0f";
const OTHER_GENERATION = "f81d4fae7dec11d0a76500a0c91e6bf6";
const AT = "2026-01-02T03:04:05.678Z";
const whole = (resourceId, revision, index, more = {}) => ({
  action: 0,
  resourceId,
  generation: GENERATION,
  revision,
  recordedAt: AT,
  index,
  base: null,
  offset: null,
  ...more,
});
/** `base` is the revision the region builds on: the age the property had before the update. */
const part = (resourceId, revision, base, index, offset, more = {}) => ({
  ...whole(resourceId, revision, index, more),
  action: 2,
  base,
  offset,
});
const filled = (element, shape, seed = 0) => elements(element, distinct(element, product(shape), seed));

// The tensor of the document, whole, and then its second row as a region.
addNotification("whole-float32-2x3", whole(7, "1", 0), "Float32", [2, 3], elements("Float32", [0.5, 0.25, 1, 2, 3, 4]));
addNotification("region-float32-one-row", part(7, "2", "1", 0, [1, 0]), "Float32", [1, 3], elements("Float32", [2, 3, 4]));
addNotification("region-float32-interior", part(7, "3", "2", 1, [1, 2]), "Float32", [2, 2], filled("Float32", [2, 2]));

// An empty tensor, and a region without elements.
addNotification("whole-empty", whole(7, "4", 2), "UInt8", [0], []);
addNotification("whole-empty-rank3", whole(7, "5", 2), "Float32", [2, 0, 3], []);
addNotification("region-empty", part(7, "6", "0", 2, [2, 0]), "Float32", [0, 3], []);

// Rank 0: one element. The offset of the region is an empty list.
addNotification("whole-rank0", whole(7, "7", 3), "Float64", [], filled("Float64", []));
addNotification("region-rank0", part(7, "8", "7", 3, []), "Float64", [], filled("Float64", [], 1));

// Payloads that need two and three length bytes, in the tensor and in the list around it.
addNotification("whole-over-255-bytes", whole(7, "9", 4), "Float32", [10, 10], filled("Float32", [10, 10]));
addNotification("region-over-255-bytes", part(7, "10", "9", 4, [5, 0]), "Float32", [1, 100], filled("Float32", [1, 100], 7));
addNotification("region-over-65535-bytes", part(7, "11", "0", 5, [3, 0]), "UInt8", [2, 32768], filled("UInt8", [2, 32768], 3));

// Resource ids in one, two and four bytes; the index is one byte up to 255.
addNotification("whole-resource-id-255", whole(255, "12", 0), "Int16", [3], filled("Int16", [3]));
addNotification("whole-resource-id-256", whole(256, "13", 127), "Int16", [3], filled("Int16", [3]));
addNotification("region-resource-id-65535", part(65535, "14", "13", 128, [1]), "Int16", [2], filled("Int16", [2]));
addNotification("region-resource-id-65536", part(65536, "15", "3", 200, [1]), "Int16", [2], filled("Int16", [2]));
addNotification("whole-resource-id-largest", whole(4294967295, "16", 255), "Int16", [3], filled("Int16", [3]));

// Revisions in one, two, four and eight bytes.
addNotification("region-revision-255", part(7, "255", "254", 0, [0]), "UInt32", [2], filled("UInt32", [2]));
addNotification("region-revision-256", part(7, "256", "255", 0, [0]), "UInt32", [2], filled("UInt32", [2]));
addNotification("whole-revision-65536", whole(7, "65536", 0), "UInt32", [2], filled("UInt32", [2]));
addNotification("whole-revision-4294967295", whole(7, "4294967295", 0), "UInt32", [2], filled("UInt32", [2]));
addNotification("region-revision-above-2^32", part(7, "4294967297", "4294967296", 0, [1]), "UInt32", [1], filled("UInt32", [1]));
addNotification("whole-revision-above-2^53", whole(7, "9007199254740993", 0), "UInt32", [2], filled("UInt32", [2]));
addNotification("region-revision-largest", part(7, "18446744073709551615", "18446744073709551614", 0, [1]), "UInt32", [1], filled("UInt32", [1]));

// Offsets: values below 128 are one byte each; the others go in runs of equal width. The
// base is the revision before the update's when nothing else took a revision in between,
// and 0 when the region is the first modification of the property.
addNotification("region-offset-127-128", part(7, "20", "19", 0, [127, 128]), "Int8", [1, 2], filled("Int8", [1, 2]));
addNotification("region-offset-run-of-two-bytes", part(7, "21", "20", 0, [300, 400, 5]), "Int8", [1, 1, 2], filled("Int8", [1, 1, 2]));
addNotification(
  "region-offset-every-width",
  part(7, "22", "0", 0, [0, 255, 256, 65535, 65536, 16777215, 16777216, 2147483647]),
  "Int8",
  [1, 1, 1, 1, 1, 1, 1, 2],
  filled("Int8", [1, 1, 1, 1, 1, 1, 1, 2]),
);

// Other element types, another generation and other times; bases that fill two and four bytes.
addNotification(
  "whole-bool",
  whole(7, "30", 0, { generation: OTHER_GENERATION, recordedAt: "1970-01-01T00:00:00.000Z" }),
  "Bool",
  [2, 3],
  filled("Bool", [2, 3]),
);
addNotification(
  "region-int64",
  part(7, "70000", "65535", 0, [1, 0], { generation: OTHER_GENERATION, recordedAt: "1969-07-20T20:17:40.001Z" }),
  "Int64",
  [1, 2],
  filled("Int64", [1, 2]),
);
addNotification(
  "region-float16",
  part(7, "4294967296", "4294967295", 0, [0, 1], { generation: "00000000000000000000000000000000", recordedAt: "2000-02-29T23:59:59.999Z" }),
  "Float16",
  [2, 1],
  filled("Float16", [2, 1]),
);
addNotification(
  "region-bfloat16",
  part(7, "300", "299", 1, [1, 0], { generation: OTHER_GENERATION, recordedAt: "2026-12-08T00:00:00.000Z" }),
  "BFloat16",
  [1, 3],
  filled("BFloat16", [1, 3]),
);
addNotification(
  "whole-bfloat16-special-values",
  whole(7, "301", 1, { generation: OTHER_GENERATION, recordedAt: "2026-12-08T00:00:00.001Z" }),
  "BFloat16",
  [5],
  elements("BFloat16", SPECIALS.BFloat16, true),
);
addNotification(
  "region-float8e4m3",
  part(7, "302", "301", 1, [0, 1], { generation: OTHER_GENERATION, recordedAt: "2026-12-09T00:00:00.000Z" }),
  "Float8E4M3",
  [2, 2],
  filled("Float8E4M3", [2, 2]),
);
addNotification(
  "whole-float64-special-values",
  whole(7, "33", 0, { generation: "ffffffffffffffffffffffffffffffff", recordedAt: "2038-01-19T03:14:08.000Z" }),
  "Float64",
  [5],
  elements("Float64", SPECIALS.Float64, true),
);

// A member index is 0 to 65535, in the narrowest unsigned integer: two bytes from 256 on.
addNotification("wide-index-whole-256", whole(7, "34", 256), "Float32", [2, 3], elements("Float32", [0.5, 0.25, 1, 2, 3, 4]));
addNotification("wide-index-region-256", part(7, "35", "34", 256, [1, 0]), "Float32", [1, 3], elements("Float32", [2, 3, 4]));
addNotification("wide-index-whole-65535", whole(7, "36", 65535), "Int16", [3], filled("Int16", [3]));
addNotification("wide-index-region-65535", part(7, "37", "36", 65535, [1]), "Int16", [2], filled("Int16", [2]));

// ---- journal values -----------------------------------------------------------
//
// docs/tensor-type.md, "Journaling region updates". A value in the journal
// sections is a tagged object: { tensor: { dtype, shape, data } }, { region:
// { offset, dtype, shape, data } } or { text }, with `data` the raw
// little-endian elements in hex.

const ELEMENT_OF_DTYPE = Object.fromEntries(Object.entries(DTYPES).map(([element, dtype]) => [dtype, element]));
const STRING = 0x41;
const FALSE = 0x01;
const TRUE = 0x02;

const bytesOf = (text) => [...Buffer.from(text, "hex")];
const tensorV = (element, shape, data) => ({ tensor: { dtype: DTYPES[element], shape, data: hex(data) } });
const regionV = (offset, element, shape, data) => ({
  region: { offset, dtype: DTYPES[element], shape, data: hex(data) },
});
const textV = (text) => ({ text });

/**
 * Tensor bytes of a value: what a journal counts against its bound on bytes. A ragged value
 * counts its content, offsets and elements (docs/tensor-ragged.md, "The journal").
 */
const tensorBytesOfV = (value) =>
  "text" in value
    ? 0
    : "ragged" in value
      ? value.ragged.offsets.reduce((sum, list) => sum + 4 * list.length, 0) + value.ragged.data.length / 2
      : (value.tensor ?? value.region).data.length / 2;

/** Reference encoding of a value. A region is the list [Offset, Value] of the notification. */
function referenceValue(value) {
  if ("text" in value) return tdu(STRING, [...Buffer.from(value.text, "utf8")]);
  if ("tensor" in value)
    return tensorValue(ELEMENT_OF_DTYPE[value.tensor.dtype], value.tensor.shape, bytesOf(value.tensor.data));
  if ("ragged" in value) {
    const { dtype, shape, offsets, data } = value.ragged;
    return raggedValue(ELEMENT_OF_DTYPE[dtype], shape, offsets, bytesOf(data));
  }
  const { offset, dtype, shape, data } = value.region;
  return tdu(
    LIST,
    concat(
      tdu(TYPED, concat([LIST_DESCRIPTOR, UINT32_ELEMENT], groupUInt32(offset))),
      tensorValue(ELEMENT_OF_DTYPE[dtype], shape, bytesOf(data)),
    ),
  );
}

const tensorOfV = ({ dtype, shape, data }) => libTensor(ELEMENT_OF_DTYPE[dtype], shape, bytesOf(data));
const raggedOfV = ({ dtype, shape, offsets, data }) => libRagged(ELEMENT_OF_DTYPE[dtype], shape, offsets, bytesOf(data));
/** A ragged value of the library as a tagged value: { ragged: { dtype, shape, offsets, data } }. */
const raggedTagOf = (value) => ({
  ragged: {
    dtype: DTYPES[TruIdentifier[value.element]],
    shape: [...value.shape],
    offsets: value.offsets.map((list) => Array.from(list)),
    data: hex(value.values.toBytes()),
  },
});

/** The value as the library holds it in a journal entry. */
function libValue(value) {
  if ("text" in value) return value.text;
  if ("tensor" in value) return tensorOfV(value.tensor);
  if ("ragged" in value) return raggedOfV(value.ragged);
  return new TensorRegion(value.region.offset, tensorOfV(value.region));
}

/** A value the library gives, as a tagged value. */
function taggedValue(value) {
  if (typeof value === "string") return textV(value);
  if (value instanceof Tensor) return tensorV(TruIdentifier[value.element], [...value.shape], value.toBytes());
  if (value instanceof RaggedTensor) return raggedTagOf(value);
  if (value instanceof TensorRegion)
    return regionV(
      [...value.offset],
      TruIdentifier[value.value.element],
      [...value.value.shape],
      value.value.toBytes(),
    );
  throw new Error("A journal value here is a tensor, a ragged value, a region or a text.");
}

const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const isoTime = (text) => new Date(text).toISOString() === text;

// ---- journalReplies -----------------------------------------------------------
//
// The reply to QueryResourceJournal: `payload` is its nine arguments as one
// list, the bytes that follow the header of the reply.
//
//   OldestAvailable  Generation (16 bytes, raw data), Revision (UInt64, narrowed)
//   HighWatermark    the same two
//   Next             the same two
//   CursorExpired    Bool
//   HasMore          Bool
//   Entries          a list; each entry is the list
//                    [Generation, Revision, RecordedAt, Kind (UInt8), MemberIndex (UInt8), Value]
//
// Kind is 0 (PropertyModified), 1 (EventOccurred) or 2 (PropertyRegionModified).
// The value of a kind 2 entry is the list [Offset, Value]: the typed list of
// UInt32 and the tensor that a PropertyRegionModified notification carries.

const journalReplies = [];
function addJournalReply(name, page) {
  for (const entry of page.entries) {
    if (!isoTime(entry.recordedAt)) throw new Error(`journalReplies/${name}: ${entry.recordedAt} is not the form used here.`);
    if ((entry.kind === 2) !== ("region" in entry.value))
      throw new Error(`journalReplies/${name}: a region is the value of kind 2 and of no other.`);
  }

  const referenceCursor = ({ generation, revision }) =>
    concat(tdu(RAW_DATA, bytesOf(generation)), unsigned(BigInt(revision)));
  const reference = tdu(
    LIST,
    concat(
      referenceCursor(page.oldestAvailable),
      referenceCursor(page.highWatermark),
      referenceCursor(page.next),
      [page.cursorExpired ? TRUE : FALSE],
      [page.hasMore ? TRUE : FALSE],
      tdu(
        LIST,
        concat(
          ...page.entries.map((entry) =>
            tdu(
              LIST,
              concat(
                referenceCursor(entry),
                [DATE_TIME, ...littleEndian(BigInt(Date.parse(entry.recordedAt)) * 10000n + UNIX_EPOCH_TICKS, 8)],
                [UINT8, entry.kind],
                unsigned(BigInt(entry.memberIndex)),
                referenceValue(entry.value),
              ),
            ),
          ),
        ),
      ),
    ),
  );

  // The library's general composer, given the arguments as a node gives them.
  const wireCursor = ({ generation, revision }) => [Uint8Array.from(bytesOf(generation)), u64(BigInt(revision))];
  const wireValue = (value) =>
    "region" in value ? [typedList(t.u32, value.region.offset), tensorOfV(value.region)] : libValue(value);
  const composed = Codec.compose([
    ...wireCursor(page.oldestAvailable),
    ...wireCursor(page.highWatermark),
    ...wireCursor(page.next),
    page.cursorExpired,
    page.hasMore,
    page.entries.map((entry) => [
      ...wireCursor(entry),
      new Date(entry.recordedAt),
      u8(entry.kind),
      u16(entry.memberIndex),
      wireValue(entry.value),
    ]),
  ]);
  const payload = agree(`journalReplies/${name}`, reference, composed);

  // And it parses back to the same page.
  const parsed = Codec.parse(Uint8Array.from(reference));
  const readCursor = (at, from = parsed) => ({ generation: hex(from[at]), revision: String(BigInt(from[at + 1])) });
  const read = {
    oldestAvailable: readCursor(0),
    highWatermark: readCursor(2),
    next: readCursor(4),
    cursorExpired: parsed[6],
    hasMore: parsed[7],
    entries: parsed[8].map((item) => {
      const kind = Number(item[3]);
      const value = kind === 2 ? new TensorRegion(item[5][0].map(Number), item[5][1]) : item[5];
      return {
        ...readCursor(0, item),
        recordedAt: item[2].toISOString(),
        kind,
        memberIndex: Number(item[4]),
        value: taggedValue(value),
      };
    }),
  };
  if (parsed.length !== 9 || !same(read, page)) throw new Error(`journalReplies/${name}: does not parse back.`);
  checked++;

  journalReplies.push({ name, ...page, payload });
}

const cursorAt = (revision, generation = GENERATION) => ({ generation, revision: String(revision) });
const replyEntry = (revision, kind, memberIndex, value, more = {}) => ({
  ...cursorAt(revision),
  recordedAt: AT,
  kind,
  memberIndex,
  value,
  ...more,
});
const replyPage = (oldestAvailable, highWatermark, next, entries, more = {}) => ({
  oldestAvailable: cursorAt(oldestAvailable),
  highWatermark: cursorAt(highWatermark),
  next: cursorAt(next),
  cursorExpired: false,
  hasMore: false,
  entries,
  ...more,
});
const sixFloatsV = tensorV("Float32", [2, 3], elements("Float32", [0.5, 0.25, 1, 2, 3, 4]));

// Nothing after the cursor the reader gave.
addJournalReply("empty-page", replyPage(5, 5, 5, []));
// A whole value, an event, and regions of rank 2 and of rank 1 of two properties.
addJournalReply(
  "whole-event-and-regions",
  replyPage(3, 9, 8, [
    replyEntry(3, 0, 0, sixFloatsV),
    replyEntry(4, 1, 0, textV("started"), { recordedAt: "2026-01-02T03:04:06.000Z" }),
    replyEntry(5, 2, 0, regionV([1, 0], "Float32", [1, 3], elements("Float32", [7, 8, 9])), {
      recordedAt: "2026-01-02T03:04:07.250Z",
    }),
    replyEntry(6, 0, 1, tensorV("Int16", [4], elements("Int16", [1, -2, 3, -4]))),
    replyEntry(7, 2, 1, regionV([2], "Int16", [2], elements("Int16", [30, -40]))),
    replyEntry(8, 0, 2, textV("label")),
  ]),
);
// The page is full; the reader asks again from `next`.
addJournalReply(
  "page-with-more",
  replyPage(
    1,
    40,
    2,
    [
      replyEntry(1, 0, 0, tensorV("UInt8", [3], [1, 2, 3])),
      replyEntry(2, 2, 0, regionV([1], "UInt8", [1], [9])),
    ],
    { hasMore: true },
  ),
);
// A state query: the whole value as of revision 15, last changed at revision 12.
addJournalReply(
  "state-of-a-tensor",
  replyPage(10, 20, 15, [replyEntry(12, 0, 3, tensorV("Float64", [2, 2], elements("Float64", [1.5, -2, 0.1, 1e300])))]),
);
addJournalReply("state-of-a-text", replyPage(10, 20, 20, [replyEntry(11, 0, 4, textV("h\u00e9llo"))]));
// A state query of a property the journal holds no change of up to that revision.
addJournalReply("state-without-a-change", replyPage(10, 20, 10, []));
// A state before the reachable range: expired, and no entry.
addJournalReply("state-cursor-expired", replyPage(10, 20, 4, [], { cursorExpired: true }));
// A following query from a cursor that was discarded: expired, and the page starts at the oldest entry.
addJournalReply(
  "following-cursor-expired",
  replyPage(10, 20, 11, [replyEntry(10, 0, 0, sixFloatsV), replyEntry(11, 1, 5, textV("stopped"))], {
    cursorExpired: true,
  }),
);
// Revisions and offsets of every width, the largest member index, another generation.
addJournalReply("wide-revisions-and-offsets", {
  oldestAvailable: cursorAt(255, OTHER_GENERATION),
  highWatermark: cursorAt("18446744073709551615", OTHER_GENERATION),
  next: cursorAt("4294967297", OTHER_GENERATION),
  cursorExpired: false,
  hasMore: true,
  entries: [
    {
      ...cursorAt(256, OTHER_GENERATION),
      recordedAt: "1970-01-01T00:00:00.000Z",
      kind: 2,
      memberIndex: 255,
      value: regionV([300, 70000], "UInt8", [1, 2], [8, 9]),
    },
    {
      ...cursorAt(65536, OTHER_GENERATION),
      recordedAt: "1969-07-20T20:17:40.001Z",
      kind: 1,
      memberIndex: 255,
      value: tensorV("Float16", [2], elements("Float16", [0x3c00, 0xc000])),
    },
    {
      ...cursorAt("4294967297", OTHER_GENERATION),
      recordedAt: "2038-01-19T03:14:08.000Z",
      kind: 2,
      memberIndex: 0,
      value: regionV([0, 127, 128], "Int64", [1, 1, 2], elements("Int64", [-1n, 9223372036854775807n])),
    },
  ],
});
// A region of rank 0, a region without elements, and a tensor without elements.
addJournalReply(
  "regions-without-dimensions-or-elements",
  replyPage(1, 3, 3, [
    replyEntry(1, 2, 0, regionV([], "Float32", [], elements("Float32", [2.5]))),
    replyEntry(2, 2, 1, regionV([2, 0], "Float32", [0, 3], [])),
    replyEntry(3, 0, 2, tensorV("Bool", [0], [])),
  ]),
);

// ---- journalScripts -----------------------------------------------------------
//
// Appends to a bounded journal, `ResourceJournalBuffer(maximumEntries,
// maximumBytes)`, and what it holds afterwards. A step is one append:
//
//   whole   a whole value of the property `memberIndex` (kind 0)
//   region  a region of it (kind 2); `whole` is the live tensor after the
//           change, which goes with the entry
//   event   an occurrence of the event `memberIndex` (kind 1)
//
// `retained` is what a query from an empty cursor returns, `propertyRevisions`
// the revisions it returns with `kind = PropertyModified`, and every item of
// `states` the answer to a state query of one property through one revision
// (`throughRevision` null: through the high watermark).

const journalScripts = [];
/** The live value after a region, `{dtype, shape, data}` or with `offsets` for a ragged value, as a tagged value. */
const liveWholeV = (whole) => (whole.offsets ? { ragged: whole } : { tensor: whole });
/** What the reference knows of a whole value: the element type and the shape a region applies to. */
const knownWholeOf = (value) =>
  "ragged" in value
    ? { dtype: value.ragged.dtype, shape: raggedValuesShape(value.ragged.shape, value.ragged.offsets) }
    : (value.tensor ?? {});
/** A tagged ragged value from its parts. */
const raggedTagRaw = (element, shape, offsets, data) => ({ ragged: { dtype: DTYPES[element], shape, offsets, data: hex(data) } });
function addJournalScript(name, maximumEntries, maximumBytes, generation, build) {
  // The values of the properties as a node holds them: a region changes the tensor in place.
  const live = new Map();
  const steps = [];
  let revision = 0;
  const push = (op, memberIndex, retain, value, whole) => {
    revision++;
    const recordedAt = new Date(Date.UTC(2026, 2, 4, 5, 6, 7) + revision * 1500).toISOString();
    steps.push({ op, revision: String(revision), recordedAt, memberIndex, retain, value, whole });
  };
  build({
    whole(memberIndex, element, shape, seed = 0, retain = true) {
      const data = elements(element, distinct(element, product(shape), seed));
      live.set(memberIndex, { element, shape, data });
      push("whole", memberIndex, retain, tensorV(element, shape, data), null);
    },
    /** A whole ragged value: its regions are regions of its values tensor (docs/tensor-ragged.md). */
    ragged(memberIndex, element, raggedShape, offsets, seed = 0, retain = true) {
      const shape = raggedValuesShape(raggedShape, offsets);
      const data = elements(element, distinct(element, product(shape), seed));
      live.set(memberIndex, { element, shape, data, raggedShape, offsets });
      push("whole", memberIndex, retain, raggedTagRaw(element, raggedShape, offsets, data), null);
    },
    text(memberIndex, text, retain = true) {
      live.set(memberIndex, { text });
      push("whole", memberIndex, retain, textV(text), null);
    },
    /** Replaces the tensor without a step, as a node that does not publish the change. */
    silently(memberIndex, element, shape, seed = 0) {
      live.set(memberIndex, { element, shape, data: elements(element, distinct(element, product(shape), seed)) });
    },
    region(memberIndex, offset, size, seed, retain = true) {
      const tensor = live.get(memberIndex);
      if (!tensor?.data || !referenceFits(tensor.shape, offset, size))
        throw new Error(`journalScripts/${name}: the property has no such region.`);
      const width = ELEMENTS[tensor.element][1];
      const patch = elements(tensor.element, distinct(tensor.element, product(size), seed));
      referencePositions(tensor.shape, offset, size).forEach((position, index) =>
        tensor.data.set(patch.subarray(index * width, (index + 1) * width), position * width),
      );
      push(
        "region",
        memberIndex,
        retain,
        regionV(offset, tensor.element, size, patch),
        tensor.offsets
          ? { dtype: DTYPES[tensor.element], shape: tensor.raggedShape, offsets: tensor.offsets, data: hex(tensor.data) }
          : { dtype: DTYPES[tensor.element], shape: tensor.shape, data: hex(tensor.data) },
      );
    },
    event(memberIndex, text, retain = true) {
      push("event", memberIndex, retain, textV(text), null);
    },
  });

  // ---- the reference: whole values only ----
  const kept = [];
  const wholes = new Map(); // memberIndex -> the last whole value recorded: { dtype, shape }, or {} when it is no tensor
  let bytes = 0;
  let discardedThrough = 0n;
  for (const step of steps) {
    if (step.retain) {
      let kind = 1;
      let value = step.value;
      if (step.op === "whole") {
        kind = 0;
        wholes.set(step.memberIndex, knownWholeOf(step.value));
      } else if (step.op === "region") {
        const known = wholes.get(step.memberIndex);
        const region = step.value.region;
        if (known?.shape && known.dtype === region.dtype && referenceFits(known.shape, region.offset, region.shape))
          kind = 2;
        else {
          // Nothing recorded that the region is part of: the whole value is recorded.
          kind = 0;
          value = liveWholeV(step.whole);
          wholes.set(step.memberIndex, knownWholeOf(value));
        }
      }
      kept.push({ revision: step.revision, kind, memberIndex: step.memberIndex, value });
      bytes += tensorBytesOfV(value);
    }
    while (kept.length > maximumEntries || bytes > maximumBytes) {
      const oldest = kept.shift();
      bytes -= tensorBytesOfV(oldest.value);
      if (BigInt(oldest.revision) > discardedThrough) discardedThrough = BigInt(oldest.revision);
    }
  }
  const head = BigInt(revision);
  const oldestAvailable = kept.length > 0 ? kept[0].revision : String(head);
  const propertyRevisions = kept.filter((entry) => entry.kind !== 1).map((entry) => entry.revision);

  // The state of a property: the whole value after its last retained change up to there.
  const members = [...new Set(steps.filter((step) => step.op !== "event").map((step) => step.memberIndex))].sort(
    (a, b) => a - b,
  );
  const states = [];
  for (const memberIndex of members) {
    const asked = [...Array.from({ length: revision + 2 }, (_, at) => String(at)), null];
    for (const throughRevision of asked) {
      const through = throughRevision === null || BigInt(throughRevision) > head ? head : BigInt(throughRevision);
      const cursorExpired = through < discardedThrough;
      const last = cursorExpired
        ? undefined
        : steps.findLast(
            (step) =>
              step.retain && step.op !== "event" && step.memberIndex === memberIndex && BigInt(step.revision) <= through,
          );
      states.push({
        memberIndex,
        throughRevision,
        cursorExpired,
        next: String(through),
        entry: last
          ? {
              revision: last.revision,
              recordedAt: last.recordedAt,
              value: last.op === "whole" ? last.value : liveWholeV(last.whole),
            }
          : null,
      });
    }
  }

  // ---- the library ----
  const fail = (what) => {
    throw new Error(`journalScripts/${name}: the library disagrees with the reference on ${what}.`);
  };
  const id = new Uuid(Uint8Array.from(bytesOf(generation)));
  const cursor = (at) => new ResourceCursor(id, BigInt(at));
  const journal = new ResourceJournalBuffer(maximumEntries, maximumBytes);
  const resource = {};
  const kinds = {
    whole: ResourceJournalEntryKind.PropertyModified,
    region: ResourceJournalEntryKind.PropertyRegionModified,
    event: ResourceJournalEntryKind.EventOccurred,
  };
  for (const step of steps) {
    const entry = {
      cursor: cursor(step.revision),
      recordedAt: new Date(step.recordedAt),
      kind: kinds[step.op],
      memberIndex: step.memberIndex,
      value: libValue(step.value),
    };
    if (step.whole) entry.wholeValue = libValue(liveWholeV(step.whole));
    if (journal.appendJournalEntry(resource, entry, step.retain) !== true) fail(`step ${step.revision}`);
    // The node goes on changing its tensors in place; the journal must not follow.
    for (const tensor of [step.op === "whole" ? entry.value : undefined, entry.wholeValue]) {
      if (tensor instanceof Tensor) new Uint8Array(tensor.data.buffer).fill(0xee);
      if (tensor instanceof RaggedTensor) {
        const values = tensor.values.data;
        new Uint8Array(values.buffer, values.byteOffset, values.byteLength).fill(0xee);
      }
    }
  }

  const page = journal.queryJournal(resource, { limit: 10000 });
  const retained = page.entries.map((entry) => ({
    revision: String(entry.cursor.revision),
    kind: entry.kind,
    memberIndex: entry.memberIndex,
    value: taggedValue(entry.value),
  }));
  if (!same(retained, kept)) fail("the retained entries");
  if (page.entries.some((entry) => entry.wholeValue !== undefined)) fail("the whole value of a retained entry");
  if (page.highWatermark.revision !== head || !page.highWatermark.generation.equals(id)) fail("the head");
  if (String(page.oldestAvailable.revision) !== oldestAvailable) fail("the oldest entry");
  if (page.cursorExpired !== discardedThrough > 0n) fail("the expiry of an empty cursor");
  // The last discarded revision is the first cursor that has not expired.
  if (journal.queryJournal(resource, { after: cursor(discardedThrough) }).cursorExpired) fail("the discarded revisions");
  if (discardedThrough > 0n && !journal.queryJournal(resource, { after: cursor(discardedThrough - 1n) }).cursorExpired)
    fail("the discarded revisions");
  const properties = journal.queryJournal(resource, { kind: ResourceJournalEntryKind.PropertyModified, limit: 10000 });
  if (!same(properties.entries.map((entry) => String(entry.cursor.revision)), propertyRevisions))
    fail("the entries of properties");
  checked += 3;

  for (const state of states) {
    const query = { state: true, memberIndex: state.memberIndex };
    if (state.throughRevision !== null) query.throughRevision = BigInt(state.throughRevision);
    // What a state query ignores changes nothing.
    for (const ignored of [{}, { after: cursor(head), kind: ResourceJournalEntryKind.EventOccurred, limit: 1 }]) {
      const answer = journal.queryJournal(resource, { ...query, ...ignored });
      const got = {
        memberIndex: state.memberIndex,
        throughRevision: state.throughRevision,
        cursorExpired: answer.cursorExpired,
        next: String(answer.next.revision),
        entry:
          answer.entries.length === 0
            ? null
            : {
                revision: String(answer.entries[0].cursor.revision),
                recordedAt: answer.entries[0].recordedAt.toISOString(),
                value: taggedValue(answer.entries[0].value),
              },
      };
      if (
        !same(got, state) ||
        answer.entries.length > 1 ||
        answer.hasMore ||
        (answer.entries.length === 1 &&
          (answer.entries[0].kind !== ResourceJournalEntryKind.PropertyModified ||
            answer.entries[0].memberIndex !== state.memberIndex)) ||
        answer.highWatermark.revision !== head ||
        String(answer.oldestAvailable.revision) !== oldestAvailable ||
        !answer.next.generation.equals(id)
      )
        fail(`the state of property ${state.memberIndex} through ${state.throughRevision}`);
    }
    checked++;
  }

  journalScripts.push({
    name,
    maximumEntries,
    maximumBytes,
    generation,
    steps,
    head: String(head),
    discardedThrough: String(discardedThrough),
    oldestAvailable,
    retained: kept,
    propertyRevisions,
    states,
  });
}

const ROOMY = 1048576;

// Nothing is discarded: the regions are retained as regions after the whole value.
addJournalScript("whole-then-regions-nothing-discarded", 100, ROOMY, GENERATION, (s) => {
  s.whole(0, "Float32", [3, 4]);
  s.region(0, [1, 0], [1, 4], 10);
  s.region(0, [0, 1], [2, 2], 20);
  s.region(0, [2, 3], [1, 1], 30);
  s.region(0, [0, 0], [3, 4], 40);
});
// Three entries are kept. The whole value is discarded first and becomes the base; the
// regions discarded after it are folded into the base. States before the fold have expired.
addJournalScript("entry-bound-folds-regions-into-the-base", 3, ROOMY, GENERATION, (s) => {
  s.whole(0, "Float32", [3, 4]);
  s.region(0, [0, 0], [1, 4], 10);
  s.region(0, [1, 1], [2, 2], 20);
  s.region(0, [2, 0], [1, 4], 30);
  s.region(0, [0, 2], [3, 1], 40);
  s.region(0, [1, 0], [1, 4], 50);
});
// A later whole value replaces the base when it is discarded, and regions fold into that one.
addJournalScript("entry-bound-base-replaced-by-a-later-whole", 2, ROOMY, GENERATION, (s) => {
  s.whole(0, "Int16", [4]);
  s.region(0, [1], [2], 10);
  s.region(0, [0], [1], 20);
  s.whole(0, "Int16", [2, 2], 30);
  s.region(0, [1, 0], [1, 2], 40);
  s.region(0, [0, 1], [2, 1], 50);
  s.region(0, [0, 0], [1, 1], 60);
});
// 64 tensor bytes are kept: the whole value is 48 and a row is 16.
addJournalScript("byte-bound-discards-the-oldest", 100, 64, GENERATION, (s) => {
  s.whole(0, "Float32", [3, 4]);
  s.region(0, [0, 0], [1, 4], 10);
  s.region(0, [1, 0], [1, 4], 20);
  s.region(0, [2, 0], [1, 4], 30);
  s.region(0, [0, 0], [2, 4], 40);
});
// The whole value at revision 3 is 96 bytes: it is discarded as it is appended, with everything
// before it, and lives on as the base that the regions after it apply to.
addJournalScript("byte-bound-one-entry-larger-than-the-bound", 100, 64, GENERATION, (s) => {
  s.whole(0, "Float32", [2, 4]);
  s.region(0, [0, 0], [1, 4], 10);
  s.whole(0, "Float32", [6, 4], 20);
  s.region(0, [5, 0], [1, 4], 30);
  s.event(0, "tick");
  s.region(0, [0, 0], [4, 4], 40);
});
// The first region of a property the journal holds no whole value of is recorded as the whole value.
addJournalScript("region-on-a-property-never-journaled-whole", 100, ROOMY, GENERATION, (s) => {
  s.silently(0, "Float32", [2, 3]);
  s.region(0, [1, 0], [1, 3], 10);
  s.region(0, [0, 1], [1, 2], 20);
});
// A region is recorded as the whole value when the last whole value is not a tensor, has
// another shape that the region does not fit, or has another element type.
addJournalScript("region-with-no-whole-value-it-applies-to", 100, ROOMY, GENERATION, (s) => {
  s.text(0, "none");
  s.silently(0, "Float32", [3, 4]);
  s.region(0, [0, 0], [1, 4], 10);
  s.region(0, [2, 0], [1, 4], 20);
  s.silently(0, "Float32", [5, 4], 5);
  s.region(0, [4, 0], [1, 4], 30);
  s.region(0, [3, 0], [2, 4], 40);
  s.silently(0, "Float64", [5, 4], 7);
  s.region(0, [0, 0], [1, 4], 50);
  s.region(0, [1, 1], [1, 2], 60);
});
// Two tensor properties and two events. Property 0 and event 0 share an index, and so do
// property 1 and event 1: the kind keeps them apart.
addJournalScript("two-properties-and-events-interleaved", 6, ROOMY, OTHER_GENERATION, (s) => {
  s.whole(0, "Float32", [2, 3]);
  s.event(0, "started");
  s.whole(1, "Int16", [4], 5);
  s.event(1, "moved");
  s.region(0, [0, 0], [1, 3], 10);
  s.region(1, [1], [2], 20);
  s.event(0, "paused");
  s.region(0, [1, 1], [1, 2], 30);
  s.region(1, [3], [1], 40);
  s.event(0, "resumed");
});
// Property 1 has no change up to revision 3: no entry, and not expired.
addJournalScript("property-with-no-change-yet", 100, ROOMY, GENERATION, (s) => {
  s.whole(0, "Float32", [2, 2]);
  s.event(0, "a");
  s.region(0, [0, 0], [1, 2], 10);
  s.whole(1, "UInt8", [3], 1);
  s.region(1, [1], [1], 9);
});
// A historical property that is not a tensor has states too.
addJournalScript("text-property", 2, ROOMY, GENERATION, (s) => {
  s.text(0, "red");
  s.text(0, "green");
  s.text(0, "blue");
  s.event(0, "painted");
  s.text(0, "white");
});
// Steps that are not retained move the head and leave nothing: property 1 and the first
// event are not historical.
addJournalScript("steps-that-are-not-retained", 100, ROOMY, GENERATION, (s) => {
  s.whole(0, "Float32", [2, 2]);
  s.whole(1, "Int16", [3], 0, false);
  s.event(0, "transient", false);
  s.region(1, [0], [1], 10, false);
  s.region(0, [1, 0], [1, 2], 20);
  s.event(1, "kept");
});

// ---- journalRejects -----------------------------------------------------------
//
// Queries a journal refuses before anything else, with `message`. `kind` and
// `memberIndex` are null when the query has none.

const journalRejects = [];
function addJournalReject(name, state, kind, memberIndex, message) {
  const query = { state };
  if (kind !== null) query.kind = kind;
  if (memberIndex !== null) query.memberIndex = memberIndex;
  let thrown = null;
  try {
    new ResourceJournalBuffer().queryJournal({}, query);
  } catch (error) {
    thrown = error.message;
  }
  if (thrown !== message)
    throw new Error(`journalRejects/${name}: the library says ${JSON.stringify(thrown)}, expected ${JSON.stringify(message)}.`);
  checked++;
  journalRejects.push({ name, state, kind, memberIndex, message });
}

const STATE_MEMBER = "A state query names one property with `MemberIndex`.";
const REGION_FILTER =
  "`PropertyRegionModified` is not a journal filter; `PropertyModified` selects whole values and regions.";
addJournalReject("state-without-a-member", true, null, null, STATE_MEMBER);
addJournalReject("state-without-a-member-with-a-kind", true, 0, null, STATE_MEMBER);
// The state is looked at first: its kind is ignored, so it is not what is refused.
addJournalReject("state-without-a-member-with-the-region-kind", true, 2, null, STATE_MEMBER);
addJournalReject("region-kind-as-a-filter", false, 2, null, REGION_FILTER);
addJournalReject("region-kind-as-a-filter-of-one-member", false, 2, 0, REGION_FILTER);

// ---- heads --------------------------------------------------------------------
//
// docs/tensor-large.md, "Head". A head is a tensor without its elements: the
// Typed TDU of the tensor with every size fixed, whose content is the
// descriptor and nothing else. It is valid in four positions, and an entry
// names the one it shows in `position`:
//
//   value                   `hex` is the head alone, as it stands in each of
//                           the other positions. `byteLength` is the size of
//                           the elements it stands for.
//   propertyModified        `packet` is a PropertyModified whose value is the
//                           head: the arguments of `notifications`.
//   propertyRegionModified  `packet` is a PropertyRegionModified whose value is
//                           the head of the region: `shape` is the size of the
//                           region, and `base` and `offset` are as for a region
//                           with elements.
//   attach                  `payload` is the six arguments of the reply to
//                           AttachResource as one list: TypeDefId (UInt64),
//                           Generation, Revision (UInt64), Link, Hops (UInt8)
//                           and the property values as raw data. The raw data
//                           holds, for each property in index order, the TDUs
//                           of Age (UInt64), Date and Value.
//   reattach                `payload` is the first eight arguments of the reply
//                           to ReattachResource: ResourceId (UInt32),
//                           TypeDefId, Generation, Revision, Link, Hops, Reset
//                           (Bool) and the property values as raw data: for
//                           each property the TDUs of Index (UInt16), Age, Date
//                           and Value.
//
// The value of a property in `properties` is tagged like a journal value, and
// may also be { head: { dtype, shape } }. Unsigned integers are written in the
// narrowest form that holds them, as everywhere.

const { TensorHead, TensorChunks, RegionLog, EpConnection, EpAuthPacketHeader, Warehouse } = lib;

/** Reference encoding of a head: the Typed TDU of the tensor, without content after the descriptor. */
const referenceHead = (element, shape) => tdu(TYPED, descriptor(element, false, shape.length, shape));
/**
 * Reference encoding of a ragged head (docs/tensor-ragged.md, "Heads"): the Typed TDU of the
 * ragged value whose content is its offsets and nothing else.
 */
const referenceRaggedHead = (element, shape, offsets) =>
  tdu(TYPED, concat(raggedDescriptor(element, false, shape.length, shape), ...offsets.map((list) => list.flatMap(u32))));
/** A head as the fixture tags it; a ragged head has `offsets` and its shape writes "~". */
const headV = (element, shape, offsets) => ({
  head: offsets ? { dtype: DTYPES[element], shape, offsets } : { dtype: DTYPES[element], shape },
});
const referenceDate = (text) => [DATE_TIME, ...littleEndian(BigInt(Date.parse(text)) * 10000n + UNIX_EPOCH_TICKS, 8)];
/** TypedList<UInt32>. `continued` is the form of an item whose type is that of the item before it. */
const referenceUInt32List = (values, continued = false) =>
  continued
    ? tdu(TYPE_CONTINUATION, groupUInt32(values))
    : tdu(TYPED, concat([LIST_DESCRIPTOR, UINT32_ELEMENT], groupUInt32(values)));

const referenceAnyHead = ({ dtype, shape, offsets }) =>
  offsets
    ? referenceRaggedHead(ELEMENT_OF_DTYPE[dtype], shape, offsets)
    : referenceHead(ELEMENT_OF_DTYPE[dtype], shape);
const referenceState = (value) => ("head" in value ? referenceAnyHead(value.head) : referenceValue(value));
/** A head of the library; a ragged one is the head of its values tensor with its offsets. */
function libHead({ dtype, shape, offsets }) {
  const element = ELEMENT_OF_DTYPE[dtype];
  if (!offsets) return new TensorHead(TruIdentifier[element], shape);
  return new TensorHead(
    TruIdentifier[element],
    raggedValuesShape(shape, offsets),
    new lib.RaggedHead(libRaggedDescriptor(element, false, shape.length, shape), offsets.map((list) => Uint32Array.from(list))),
  );
}
const libState = (value) => ("head" in value ? libHead(value.head) : libValue(value));
/** A head of the library as the fixture tags it. */
const headTagOf = (value) =>
  value.ragged
    ? headV(TruIdentifier[value.element], [...value.ragged.descriptor.sizes], value.ragged.offsets.map((list) => Array.from(list)))
    : headV(TruIdentifier[value.element], [...value.shape]);
const taggedState = (value) => (value instanceof TensorHead ? headTagOf(value) : taggedValue(value));

/** Whether the library refuses the bytes. */
async function refuses(read) {
  try {
    await read();
  } catch {
    return true;
  }
  return false;
}

const heads = [];
async function addHead(name, element, shape) {
  const reference = referenceHead(element, shape);
  const head = new TensorHead(TruIdentifier[element], shape);
  const encoded = agree(`heads/${name}`, reference, Codec.compose(head));
  const byteLength = product(shape) * ELEMENTS[element][1];

  const data = Uint8Array.from(reference);
  const state = (await Codec.parseStateAsync(data, 0, null, undefined, null)).value;
  if (!(state instanceof TensorHead) || !same(taggedState(state), headV(element, shape)))
    throw new Error(`heads/${name}: does not read back.`);
  if (state.byteLength !== byteLength) throw new Error(`heads/${name}: the library counts ${state.byteLength} bytes.`);
  // Where a value is expected the same bytes are refused.
  if (!(await refuses(() => Codec.parse(data))) || !(await refuses(() => Codec.parseAsync(data, 0, null, undefined, null))))
    throw new Error(`heads/${name}: the library read a head as a value.`);
  checked++;

  heads.push({ name, position: "value", dtype: DTYPES[element], shape, byteLength, hex: encoded });
}

async function addHeadNotification(name, entry, element, shape) {
  const { action, resourceId, generation, revision, recordedAt, index, base, offset } = entry;
  if ((action === 2) !== (offset !== null) || (action === 2) !== (base !== null))
    throw new Error(`heads/${name}: only a region has a base and an offset.`);
  if (!isoTime(recordedAt)) throw new Error(`heads/${name}: ${recordedAt} is not the form used here.`);
  const generationBytes = bytesOf(generation);

  const reference = concat(
    [0x20 | action],
    tdu(
      LIST,
      concat(
        unsigned(BigInt(resourceId)),
        tdu(RAW_DATA, generationBytes),
        unsigned(BigInt(revision)),
        referenceDate(recordedAt),
        unsigned(BigInt(index)),
        base === null ? [] : unsigned(BigInt(base)),
        offset === null ? [] : referenceUInt32List(offset),
        referenceHead(element, shape),
      ),
    ),
  );

  const args = [uint32(resourceId), Uint8Array.from(generationBytes), u64(BigInt(revision)), new Date(recordedAt), u16(index)];
  if (offset !== null) args.push(u64(BigInt(base)), typedList(t.u32, offset));
  args.push(new TensorHead(TruIdentifier[element], shape));
  const body = Codec.compose(args);
  const composed = new Uint8Array(1 + body.length);
  composed[0] = 0x20 | action;
  composed.set(body, 1);
  const packet = agree(`heads/${name}`, reference, composed);

  // The value is the last argument, and the only one that may be a head.
  const data = Uint8Array.from(reference);
  const stateIndex = offset === null ? 5 : 7;
  const parsed = await Codec.parseNotificationAsync(data, 1, stateIndex, null, undefined, null);
  if (
    parsed.length !== stateIndex + 1 ||
    Number(parsed[0]) !== resourceId ||
    hex(parsed[1]) !== generation ||
    BigInt(parsed[2]) !== BigInt(revision) ||
    parsed[3].toISOString() !== recordedAt ||
    Number(parsed[4]) !== index ||
    (base !== null && BigInt(parsed[5]) !== BigInt(base)) ||
    (offset !== null && (parsed[6].length !== offset.length || parsed[6].join() !== offset.join())) ||
    !(parsed[stateIndex] instanceof TensorHead) ||
    !same(taggedState(parsed[stateIndex]), headV(element, shape))
  )
    throw new Error(`heads/${name}: does not parse back.`);
  if (!(await refuses(() => Codec.parse(data, 1)))) throw new Error(`heads/${name}: a value parser read the packet.`);
  checked++;

  heads.push({
    name,
    position: action === 2 ? "propertyRegionModified" : "propertyModified",
    action,
    resourceId,
    generation,
    revision,
    recordedAt,
    index,
    base,
    offset,
    dtype: DTYPES[element],
    shape,
    packet,
  });
}

/** The property values of an attach or reattach reply: with `indexed`, each is preceded by its index. */
function referenceStates(properties, indexed) {
  return concat(
    ...properties.map((property) =>
      concat(
        indexed ? unsigned(BigInt(property.index)) : [],
        unsigned(BigInt(property.age)),
        referenceDate(property.recordedAt),
        referenceState(property.value),
      ),
    ),
  );
}

function libStates(properties, indexed) {
  return Uint8Array.from(
    concat(
      ...properties.map((property) =>
        concat(
          indexed ? Codec.compose(u16(property.index)) : [],
          Codec.compose(u64(BigInt(property.age))),
          Codec.compose(new Date(property.recordedAt)),
          Codec.compose(libState(property.value)),
        ),
      ),
    ),
  );
}

/** Reads the property values back, as a proxy does: the value is where a head may be. */
async function readStates(raw, indexed) {
  const properties = [];
  for (let at = 0; at < raw.length; ) {
    const next = async (state = false) => {
      const item = state
        ? await Codec.parseStateAsync(raw, at, null, undefined, null)
        : await Codec.parseAsync(raw, at, null, undefined, null);
      at += item.length;
      return item.value;
    };
    const property = {};
    if (indexed) property.index = Number(await next());
    property.age = String(BigInt(await next()));
    property.recordedAt = (await next()).toISOString();
    property.value = taggedState(await next(true));
    properties.push(property);
  }
  return properties;
}

async function addHeadAttach(name, reply) {
  const { typeDefId, generation, revision, link, hops, properties } = reply;
  const reference = tdu(
    LIST,
    concat(
      unsigned(BigInt(typeDefId)),
      tdu(RAW_DATA, bytesOf(generation)),
      unsigned(BigInt(revision)),
      tdu(STRING, [...Buffer.from(link, "utf8")]),
      [UINT8, hops],
      tdu(RAW_DATA, referenceStates(properties, false)),
    ),
  );
  const composed = Codec.compose([
    u64(BigInt(typeDefId)),
    Uint8Array.from(bytesOf(generation)),
    u64(BigInt(revision)),
    link,
    u8(hops),
    libStates(properties, false),
  ]);
  const payload = agree(`heads/${name}`, reference, composed);

  const parsed = Codec.parse(Uint8Array.from(reference));
  const read = {
    typeDefId: String(BigInt(parsed[0])),
    generation: hex(parsed[1]),
    revision: String(BigInt(parsed[2])),
    link: parsed[3],
    hops: Number(parsed[4]),
    properties: await readStates(parsed[5], false),
  };
  if (parsed.length !== 6 || !same(read, reply)) throw new Error(`heads/${name}: does not parse back.`);
  checked++;

  heads.push({ name, position: "attach", ...reply, payload });
}

/** The first eight arguments of a reattach reply, by the reference encoder. */
function referenceReattachHead(reply) {
  return concat(
    unsigned(BigInt(reply.resourceId)),
    unsigned(BigInt(reply.typeDefId)),
    tdu(RAW_DATA, bytesOf(reply.generation)),
    unsigned(BigInt(reply.revision)),
    tdu(STRING, [...Buffer.from(reply.link, "utf8")]),
    [UINT8, reply.hops],
    [reply.reset ? TRUE : FALSE],
    tdu(RAW_DATA, referenceStates(reply.properties, true)),
  );
}

function libReattachHead(reply) {
  return [
    uint32(reply.resourceId),
    u64(BigInt(reply.typeDefId)),
    Uint8Array.from(bytesOf(reply.generation)),
    u64(BigInt(reply.revision)),
    reply.link,
    u8(reply.hops),
    reply.reset,
    libStates(reply.properties, true),
  ];
}

async function readReattachHead(parsed) {
  return {
    resourceId: Number(parsed[0]),
    typeDefId: String(BigInt(parsed[1])),
    generation: hex(parsed[2]),
    revision: String(BigInt(parsed[3])),
    link: parsed[4],
    hops: Number(parsed[5]),
    reset: parsed[6],
    properties: await readStates(parsed[7], true),
  };
}

async function addHeadReattach(name, reply) {
  const payload = agree(`heads/${name}`, tdu(LIST, referenceReattachHead(reply)), Codec.compose(libReattachHead(reply)));
  const parsed = Codec.parse(Uint8Array.from(bytesOf(payload)));
  if (parsed.length !== 8 || !same(await readReattachHead(parsed), reply))
    throw new Error(`heads/${name}: does not parse back.`);
  checked++;
  heads.push({ name, position: "reattach", ...reply, payload });
}

await addHead("float32-2x3", "Float32", [2, 3]);
await addHead("int16-4", "Int16", [4]);
await addHead("float64-1000x768", "Float64", [1000, 768]);
await addHead("uint8-70000x3x2", "UInt8", [70000, 3, 2]);
for (const element of ELEMENT_NAMES) {
  const lower = element.toLowerCase();
  await addHead(`${lower}-3x4`, element, [3, 4]);
  // A tensor of rank 0 has one element, so it has a head.
  await addHead(`${lower}-rank0`, element, []);
}
await addHead("uint8-rank8", "UInt8", [1, 2, 1, 2, 1, 2, 1, 2]);
// 16 GiB of elements and more: no length field of a TDU has to hold them.
await addHead("float32-65536x65536", "Float32", [65536, 65536]);
await addHead("float64-1048576x1024x1024", "Float64", [1048576, 1024, 1024]);

await addHeadNotification("modified-float32-64x256", whole(7, "3", 0), "Float32", [64, 256]);
await addHeadNotification("modified-float64-1000x768", whole(70000, "300", 5), "Float64", [1000, 768]);
await addHeadNotification("modified-uint8-rank0", whole(7, "4", 1), "UInt8", []);
await addHeadNotification("region-float32-40-rows", part(7, "5", "3", 0, [8, 0]), "Float32", [40, 256]);
await addHeadNotification("region-float32-whole", part(7, "6", "5", 0, [0, 0]), "Float32", [64, 256]);
await addHeadNotification("region-int16-rank1", part(300, "70000", "65535", 2, [1000]), "Int16", [100000]);
await addHeadNotification("region-first-update", part(7, "1", "0", 0, [0, 0, 0]), "Float32", [16, 32, 32]);

const stateOf = (age, value) => ({ age: String(age), recordedAt: AT, value });
const indexedState = (index, age, value) => ({ index, ...stateOf(age, value) });
await addHeadAttach("attach-one-head", {
  typeDefId: "1234605616436508552",
  generation: GENERATION,
  revision: "9",
  link: "sys/large",
  hops: 0,
  properties: [stateOf(9, headV("Float32", [64, 256]))],
});
await addHeadAttach("attach-head-between-values", {
  typeDefId: "1",
  generation: GENERATION,
  revision: "300",
  link: "sys/large",
  hops: 1,
  properties: [
    stateOf(0, sixFloatsV),
    stateOf(300, headV("Float64", [1000, 768])),
    stateOf(2, textV("layer")),
    stateOf(7, headV("UInt8", [70000, 3, 2])),
  ],
});
// A relay reports no type and no link of its own.
await addHeadAttach("attach-through-a-relay", {
  typeDefId: "0",
  generation: OTHER_GENERATION,
  revision: "70000",
  link: "",
  hops: 2,
  properties: [stateOf(70000, headV("Float32", [64, 256])), stateOf(0, headV("Int16", [4]))],
});

const reattachReply = (revision, reset, properties, more = {}) => ({
  resourceId: 7,
  typeDefId: "1234605616436508552",
  generation: GENERATION,
  revision: String(revision),
  link: "sys/large",
  hops: 0,
  reset,
  properties,
  ...more,
});
await addHeadReattach("reattach-one-head", reattachReply(12, false, [indexedState(0, 12, headV("Float32", [64, 256]))]));
await addHeadReattach(
  "reattach-head-and-values",
  reattachReply(300, false, [
    indexedState(1, 300, headV("Float64", [1000, 768])),
    indexedState(3, 299, sixFloatsV),
    indexedState(4, 298, textV("layer")),
  ]),
);
await addHeadReattach(
  "reattach-reset",
  reattachReply(2, true, [indexedState(0, 2, headV("Float32", [64, 256])), indexedState(1, 0, sixFloatsV)], {
    generation: OTHER_GENERATION,
    resourceId: 70000,
  }),
);
await addHeadReattach("reattach-far-index", reattachReply(12, false, [indexedState(300, 12, headV("Int16", [4]))]));
await addHeadReattach("reattach-nothing-changed", reattachReply(12, false, []));

// ---- headRejects --------------------------------------------------------------
//
// A head anywhere but in the four positions is the parse error it always was:
// a tensor whose content disagrees with its shape. `hex` is one complete TDU.
// With `stateIndex` null a value parser that is handed the bytes must fail.
// Otherwise the bytes are the arguments of a property notification whose value
// is item `stateIndex`, and the reader of that notification must fail: the
// head is in another item, or inside the value.

const headRejects = [];
async function addHeadReject(name, bytes, reason, stateIndex = null) {
  const data = Uint8Array.from(bytes);
  const refused =
    stateIndex === null
      ? (await refuses(() => Codec.parse(data))) && (await refuses(() => Codec.parseAsync(data, 0, null, undefined, null)))
      : await refuses(() => Codec.parseNotificationAsync(data, 0, stateIndex, null, undefined, null, stateIndex !== 7));
  if (!refused) throw new Error(`headRejects/${name}: the library accepted it.`);
  checked++;
  headRejects.push({ name, hex: hex(data), stateIndex, reason });
}

const HEAD_2X3 = referenceHead("Float32", [2, 3]);
const NOT_A_VALUE = "Tensor<Float32>[2,3] requires 24 content bytes; none follow the descriptor.";
const notificationStart = concat(unsigned(7n), tdu(RAW_DATA, bytesOf(GENERATION)), unsigned(2n), referenceDate(AT));
const journalCursorBytes = concat(tdu(RAW_DATA, bytesOf(GENERATION)), unsigned(2n));
const journalReplyWith = (kind, value) =>
  tdu(
    LIST,
    concat(
      journalCursorBytes,
      journalCursorBytes,
      journalCursorBytes,
      [FALSE],
      [FALSE],
      tdu(LIST, tdu(LIST, concat(journalCursorBytes, referenceDate(AT), [UINT8, kind], unsigned(0n), value))),
    ),
  );

await addHeadReject("as-a-value", HEAD_2X3, NOT_A_VALUE);
await addHeadReject("in-a-list", tdu(LIST, concat(unsigned(1n), HEAD_2X3)), NOT_A_VALUE);
await addHeadReject("alone-in-a-list", tdu(LIST, HEAD_2X3), NOT_A_VALUE);
await addHeadReject(
  "after-its-tensor-in-a-list",
  tdu(LIST, concat(tensorValue("Float32", [2, 3], sixFloats), HEAD_2X3)),
  NOT_A_VALUE,
);
// A head as an argument is in leaseRejects (head-with-leases-null): a call request now ends in Leases.
// SetProperty: ResourceId, Index, Value. A client never sends a head.
await addHeadReject("as-a-written-value", tdu(LIST, concat(unsigned(7n), unsigned(0n), HEAD_2X3)), NOT_A_VALUE);
// SetPropertyRegion: ResourceId, Index, Base, Offset, Value.
await addHeadReject(
  "as-a-written-region",
  tdu(LIST, concat(unsigned(7n), unsigned(0n), [0x00], referenceUInt32List([1, 0]), HEAD_2X3)),
  NOT_A_VALUE,
);
// The reply to GetPropertyRegion: Age, Value.
await addHeadReject("as-a-region-that-was-read", tdu(LIST, concat(unsigned(12n), HEAD_2X3)), NOT_A_VALUE);
await addHeadReject("in-a-journal-entry", journalReplyWith(0, HEAD_2X3), NOT_A_VALUE);
await addHeadReject(
  "in-a-region-journal-entry",
  journalReplyWith(2, tdu(LIST, concat(referenceUInt32List([1, 0]), HEAD_2X3))),
  NOT_A_VALUE,
);
await addHeadReject(
  "inside-the-value-of-a-notification",
  tdu(LIST, concat(notificationStart, unsigned(0n), tdu(LIST, HEAD_2X3))),
  NOT_A_VALUE,
  5,
);
await addHeadReject(
  "before-the-value-of-a-notification",
  tdu(LIST, concat(notificationStart, HEAD_2X3, unsigned(0n))),
  NOT_A_VALUE,
  5,
);
await addHeadReject(
  "after-the-value-of-a-notification",
  tdu(LIST, concat(notificationStart, unsigned(0n), unsigned(1n), HEAD_2X3)),
  NOT_A_VALUE,
  5,
);
await addHeadReject(
  "where-a-region-notification-has-its-offset",
  tdu(LIST, concat(notificationStart, unsigned(0n), unsigned(1n), HEAD_2X3, tensorValue("Float32", [2, 3], sixFloats))),
  NOT_A_VALUE,
  7,
);
// Not a head at all: content that is short but not absent.
await addHeadReject(
  "content-short-but-not-absent",
  tdu(TYPED, concat(float32([2, 3]), ONE)),
  "Tensor<Float32>[2,3] requires 24 content bytes; 4 follow the descriptor.",
);
await addHeadReject(
  "content-short-but-not-absent-as-the-value-of-a-notification",
  tdu(LIST, concat(notificationStart, unsigned(0n), tdu(TYPED, concat(float32([2, 3]), ONE)))),
  "Tensor<Float32>[2,3] requires 24 content bytes; 4 follow the descriptor.",
  5,
);

// ---- chunkPlans ---------------------------------------------------------------
//
// docs/tensor-large.md, "Chunks". The box of `size` at `offset` (the whole
// tensor when `offset` is all zeros and `size` is its shape) is cut into
// `chunks` of at most `maximumBytes`, in row-major order: along the first
// dimension into slabs of whole rows; a single row that is still too large
// along the next dimension, and so on. An element larger than `maximumBytes` is
// a chunk of its own, and a box without elements has no chunks.
//
// `limits`, when not null, says where `maximumBytes` comes from: the chunk size
// the proxy is configured with, never more than what either peer allocates for
// one value or half of what it accepts in one packet. A limit of 0 is no limit.

/** Reference rule, by the sentence above. */
function referenceChunks(offset, size, elementSize, maximumBytes) {
  const chunks = [];
  if (size.some((extent) => extent === 0)) return chunks;
  const most = Math.max(1, Math.floor(maximumBytes / elementSize));
  const at = (values, dimension, value) => values.map((old, i) => (i === dimension ? value : old));

  const cut = (boxOffset, boxSize, dimension) => {
    if (product(boxSize) <= most || dimension === boxSize.length) {
      chunks.push({ offset: boxOffset, size: boxSize });
      return;
    }
    const row = product(boxSize.slice(dimension + 1));
    if (row > most) {
      for (let i = 0; i < boxSize[dimension]; i++)
        cut(at(boxOffset, dimension, boxOffset[dimension] + i), at(boxSize, dimension, 1), dimension + 1);
      return;
    }
    const rows = Math.floor(most / row);
    for (let done = 0; done < boxSize[dimension]; done += rows)
      chunks.push({
        offset: at(boxOffset, dimension, boxOffset[dimension] + done),
        size: at(boxSize, dimension, Math.min(rows, boxSize[dimension] - done)),
      });
  };
  cut([...offset], [...size], 0);
  return chunks;
}

function referenceChunkBytes(limits) {
  let bytes = Math.max(limits.chunkSize, 1);
  for (const [limit, divisor] of [
    [limits.localAllocation, 1],
    [limits.localPacket, 2],
    [limits.remoteAllocation, 1],
    [limits.remotePacket, 2],
    // Encrypted, a packet is also cut into records: half of either side's record limit.
    [limits.encrypted ? limits.localEncryptedRecord : 0, 2],
    [limits.encrypted ? limits.remoteEncryptedRecord : 0, 2],
  ])
    if (limit > 0) bytes = Math.min(bytes, Math.floor(limit / divisor));
  return Math.max(bytes, 1);
}

function libChunkBytes(limits) {
  const connection = new EpConnection();
  connection.warehouse = new Warehouse();
  connection.warehouse.configuration.parser.maximumAllocationSize = limits.localAllocation;
  connection.warehouse.configuration.parser.maximumPacketSize = limits.localPacket;
  connection.remoteHeaders.set(EpAuthPacketHeader.MaximumAllocationSize, limits.remoteAllocation);
  connection.remoteHeaders.set(EpAuthPacketHeader.MaximumPacketSize, limits.remotePacket);
  connection.warehouse.configuration.encryption.maximumRecordSize = limits.localEncryptedRecord;
  connection.remoteHeaders.set(EpAuthPacketHeader.MaximumEncryptedRecordSize, limits.remoteEncryptedRecord);
  connection.encryptionActive = limits.encrypted;
  connection.tensorChunkSize = limits.chunkSize;
  return connection.chunkBytes;
}

const chunkPlans = [];
function addChunkPlan(name, offset, size, elementSize, maximumBytes, limits = null) {
  if (limits !== null) {
    if (referenceChunkBytes(limits) !== maximumBytes) throw new Error(`chunkPlans/${name}: the limits give another size.`);
    if (libChunkBytes(limits) !== maximumBytes)
      throw new Error(`chunkPlans/${name}: the library takes chunks of ${libChunkBytes(limits)} bytes.`);
    checked++;
  }
  const chunks = referenceChunks(offset, size, elementSize, maximumBytes);

  // The chunks are the box: each element once, and none of them too large.
  const shape = size.map((extent, i) => offset[i] + extent);
  const expected = size.includes(0) ? [] : referencePositions(shape, offset, size);
  const covered = chunks.flatMap((chunk) => referencePositions(shape, chunk.offset, chunk.size));
  if ([...covered].sort((a, b) => a - b).join() !== expected.join())
    throw new Error(`chunkPlans/${name}: the chunks are not the box.`);
  const most = Math.max(1, Math.floor(maximumBytes / elementSize));
  if (chunks.some((chunk) => product(chunk.size) > most)) throw new Error(`chunkPlans/${name}: a chunk is too large.`);

  const planned = TensorChunks.planBox(offset, size, elementSize, maximumBytes);
  if (!same(planned, chunks)) throw new Error(`chunkPlans/${name}: the library plans ${JSON.stringify(planned)}.`);
  if (offset.every((start) => start === 0) && !same(TensorChunks.plan(size, elementSize, maximumBytes), chunks))
    throw new Error(`chunkPlans/${name}: the library plans the whole tensor otherwise.`);
  checked++;

  chunkPlans.push({ name, offset, size, elementSize, maximumBytes, limits, chunks });
}

const MIB = 1024 * 1024;
// `encrypted` says whether the connection encrypts; the record limits count only then.
const limitsOf = (
  chunkSize,
  localAllocation,
  localPacket,
  remoteAllocation,
  remotePacket,
  encrypted = false,
  localEncryptedRecord = 0,
  remoteEncryptedRecord = 0,
) => ({
  chunkSize,
  localAllocation,
  localPacket,
  remoteAllocation,
  remotePacket,
  encrypted,
  localEncryptedRecord,
  remoteEncryptedRecord,
});
addChunkPlan("slabs-of-whole-rows", [0, 0], [64, 256], 4, 16 * 1024);
addChunkPlan("last-slab-takes-what-is-left", [0, 0], [7, 4], 2, 24);
addChunkPlan("one-chunk-when-it-fits", [0, 0], [7, 4], 2, 56);
addChunkPlan("one-chunk-with-room-to-spare", [0, 0], [7, 4], 2, 1000);
addChunkPlan("one-row-each", [0, 0], [5, 4], 4, 16);
addChunkPlan("rows-that-do-not-fill-a-chunk", [0, 0], [5, 4], 4, 23);
addChunkPlan("row-too-large", [0, 0], [2, 10], 4, 16);
addChunkPlan("plane-too-large-row-not", [0, 0, 0], [2, 2, 3], 1, 4);
addChunkPlan("cut-in-every-dimension", [0, 0, 0], [2, 3, 5], 8, 16);
addChunkPlan("element-larger-than-the-bound", [0], [2], 8, 4);
addChunkPlan("bound-of-zero", [0, 0], [2, 2], 4, 0);
addChunkPlan("rank1", [0], [10], 2, 8);
addChunkPlan("rank0", [], [], 8, 4);
addChunkPlan("rank0-with-room", [], [], 8, 64);
addChunkPlan("no-elements", [0, 0], [0, 3], 4, 24);
addChunkPlan("no-elements-in-the-last-dimension", [0, 0], [3, 0], 4, 24);
addChunkPlan("bytes-that-are-no-whole-element", [0, 0], [4, 3], 8, 50);
addChunkPlan("box-keeps-its-offset", [8, 2], [5, 3], 4, 24);
addChunkPlan("box-whose-row-is-too-large", [3, 1], [2, 7], 4, 12);
addChunkPlan("box-rank3", [1, 2, 3], [2, 2, 4], 2, 12);
addChunkPlan("box-without-elements", [4, 0], [0, 3], 4, 24);
addChunkPlan("rank8", [0, 0, 0, 0, 0, 0, 0, 0], [1, 2, 1, 2, 1, 2, 1, 2], 1, 3);
// The limits of the two peers.
addChunkPlan("limits-none", [0, 0], [3, 1024], 4, 4096, limitsOf(4096, 0, 0, 0, 0));
addChunkPlan("limits-local-allocation", [0, 0], [64, 256], 4, 16384, limitsOf(MIB, 16384, 8 * MIB, 4 * MIB, 8 * MIB));
addChunkPlan("limits-remote-allocation", [0, 0], [64, 256], 4, 8192, limitsOf(MIB, 16384, 8 * MIB, 8192, 8 * MIB));
addChunkPlan("limits-half-a-local-packet", [0, 0], [64, 256], 4, 32768, limitsOf(MIB, 4 * MIB, 65536, 4 * MIB, 8 * MIB));
addChunkPlan("limits-half-a-remote-packet", [0, 0], [64, 256], 4, 20000, limitsOf(MIB, 4 * MIB, 65536, 4 * MIB, 40001));
addChunkPlan("limits-chunk-size", [0, 0], [64, 256], 4, 4096, limitsOf(4096, 16384, 65536, 8192, 65536));
addChunkPlan("limits-chunk-size-of-zero", [0], [3], 4, 1, limitsOf(0, 0, 0, 0, 0));
// docs/tensor-arguments.md, "Chunks": half of an encrypted record, when it is below half a packet.
addChunkPlan(
  "limits-half-a-local-encrypted-record",
  [0, 0],
  [64, 256],
  4,
  12000,
  limitsOf(MIB, 4 * MIB, 8 * MIB, 4 * MIB, 8 * MIB, true, 24000, 8 * MIB + 1024),
);
addChunkPlan(
  "limits-half-a-remote-encrypted-record",
  [0, 0],
  [64, 256],
  4,
  10000,
  limitsOf(MIB, 4 * MIB, 8 * MIB, 4 * MIB, 8 * MIB, true, 8 * MIB + 1024, 20001),
);
// The default record limit, 8 MiB + 1024, against a default chunk of 1 MiB: the chunk is kept.
addChunkPlan(
  "limits-encrypted-record-above-the-chunk",
  [0, 0],
  [512, 1024],
  4,
  MIB,
  limitsOf(MIB, 64 * MIB, 64 * MIB, 64 * MIB, 64 * MIB, true, 8 * MIB + 1024, 8 * MIB + 1024),
);
// Not encrypted: the record limits do not count.
addChunkPlan(
  "limits-record-limits-without-encryption",
  [0, 0],
  [64, 256],
  4,
  32768,
  limitsOf(MIB, 4 * MIB, 65536, 4 * MIB, 8 * MIB, false, 1000, 1000),
);

// ---- regionLogs ---------------------------------------------------------------
//
// docs/tensor-reattach.md, "The change log". A script of modifications of one
// tensor property of `shape`, each at the next revision, the first at revision
// 1: a whole value (`op` "whole") or a region (`op` "region", with `offset`
// and `size`). The log holds at most `maximumEntries` boxes and a reattach
// answers with at most `maximumBoxes`.
//
// After each step: `floor` is the revision from which the log is complete, or
// null when the property has no log; `log` is its boxes, oldest first; and
// `answers` says what a reattach answers a proxy that names `age` for the
// property: "nothing" (the proxy is current), "whole" (the whole value) or the
// boxes whose elements it is sent. Revisions and ages are decimal strings.

const NO_NODE_HAS_THIS_AGE = 0xffffffffffffffffn;

const boxContains = (outer, inner) =>
  outer.offset.every((start, i) => start <= inner.offset[i] && inner.offset[i] + inner.size[i] <= start + outer.size[i]);
function boundingBox(a, b) {
  const offset = a.offset.map((start, i) => Math.min(start, b.offset[i]));
  return {
    offset,
    size: a.offset.map((start, i) => Math.max(start + a.size[i], b.offset[i] + b.size[i]) - offset[i]),
  };
}

/** Reference log, by the rules of the document. Entries are { revision, offset, size }. */
function referenceLogAdd(entries, revision, box, maximum) {
  // A box that contains another replaces it, keeping the later revision.
  let added = { revision, ...box };
  let kept = entries.filter((entry) => !boxContains(added, entry));
  const outer = kept.find((entry) => boxContains(entry, added));
  if (outer) {
    kept = kept.filter((entry) => entry !== outer);
    added = { revision, offset: outer.offset, size: outer.size };
  }
  kept.push(added);

  // One more than the log holds: the two oldest become their bounding box.
  while (kept.length > Math.max(maximum, 1)) {
    const [first, second, ...rest] = kept;
    const merged = { revision: second.revision, ...boundingBox(first, second) };
    for (const entry of rest) if (boxContains(merged, entry)) merged.revision = Math.max(merged.revision, entry.revision);
    kept = rest.filter((entry) => !boxContains(merged, entry));
    let place = 0;
    while (place < kept.length && kept[place].revision < merged.revision) place++;
    kept.splice(place, 0, merged);
  }
  return kept;
}

/** Reference answer to a proxy at `age`, by the node's rules 2 to 5. */
function referenceAnswer(state, shape, age, maximumBoxes) {
  if (age === BigInt(state.age)) return "nothing";
  if (age > BigInt(state.age) || state.floor === null || age < BigInt(state.floor)) return "whole";

  let boxes = state.log.filter((entry) => BigInt(entry.revision) > age).map(({ offset, size }) => ({ offset, size }));
  if (boxes.length === 0) return "whole";
  // Merged, nearest first: the pair whose bounding box is the smallest.
  while (boxes.length > Math.max(maximumBoxes, 1)) {
    let best = null;
    for (let i = 0; i < boxes.length; i++)
      for (let j = i + 1; j < boxes.length; j++) {
        const volume = product(boundingBox(boxes[i], boxes[j]).size);
        if (best === null || volume < best.volume) best = { i, j, volume };
      }
    const merged = boundingBox(boxes[best.i], boxes[best.j]);
    boxes = boxes
      .map((box, at) => (at === best.i ? merged : box))
      .filter((box, at) => at !== best.j && (box === merged || !boxContains(merged, box)));
  }
  // A delta is never larger than the value it replaces.
  const covered = boxes.reduce((sum, box) => sum + product(box.size), 0);
  return covered * 2 > product(shape) ? "whole" : boxes;
}

const regionLogs = [];
function addRegionLog(name, shape, maximumEntries, maximumBoxes, script) {
  const reference = { age: 0, floor: null, log: [] };
  let libLog = null;
  let libAge = 0;
  const libAnswer = (age) => {
    if (age === BigInt(libAge)) return "nothing";
    if (age > BigInt(libAge) || libLog === null) return "whole";
    return libLog.since(Number(age), shape, maximumBoxes) ?? "whole";
  };

  const steps = script.map((step, at) => {
    const revision = at + 1;
    if (step === null) {
      // A whole value ends the log.
      reference.floor = null;
      reference.log = [];
      libLog = null;
    } else {
      const [offset, size] = step;
      if (!referenceFits(shape, offset, size)) throw new Error(`regionLogs/${name}: step ${revision} is no region of the tensor.`);
      // The floor of a new log is the age the property had before its first region.
      if (reference.floor === null) reference.floor = reference.age;
      reference.log = referenceLogAdd(reference.log, revision, { offset, size }, maximumEntries);
      libLog ??= new RegionLog(libAge);
      libLog.add(revision, offset, size, maximumEntries);
    }
    reference.age = revision;
    libAge = revision;

    const log = reference.log.map((entry) => ({ revision: String(entry.revision), offset: entry.offset, size: entry.size }));
    const produced = (libLog?.entries ?? []).map((entry) => ({
      revision: String(entry.revision),
      offset: [...entry.offset],
      size: [...entry.size],
    }));
    if (!same(produced, log) || (libLog?.floor ?? null) !== reference.floor)
      throw new Error(`regionLogs/${name}: after step ${revision} the library holds ${JSON.stringify(produced)}, not ${JSON.stringify(log)}.`);
    checked++;

    const ages = [...Array.from({ length: revision + 2 }, (_, age) => BigInt(age)), NO_NODE_HAS_THIS_AGE];
    const answers = ages.map((age) => {
      const answer = referenceAnswer(reference, shape, age, maximumBoxes);
      if (!same(libAnswer(age), answer))
        throw new Error(
          `regionLogs/${name}: after step ${revision} the library answers age ${age} with ${JSON.stringify(libAnswer(age))}, not ${JSON.stringify(answer)}.`,
        );
      checked++;
      return { age: String(age), answer };
    });

    return {
      op: step === null ? "whole" : "region",
      revision: String(revision),
      offset: step === null ? null : step[0],
      size: step === null ? null : step[1],
      floor: reference.floor === null ? null : String(reference.floor),
      log,
      answers,
    };
  });

  regionLogs.push({ name, shape, maximumEntries, maximumBoxes, steps });
}

const rowBox = (row, count = 1, columns = 4) => [
  [row, 0],
  [count, columns],
];
addRegionLog("rows-one-after-another", [100, 4], 64, 16, [rowBox(0), rowBox(20, 2), rowBox(40)]);
addRegionLog("log-starts-after-a-whole-value", [100, 4], 64, 16, [null, null, rowBox(3), rowBox(5)]);
addRegionLog("whole-value-ends-the-log", [100, 4], 64, 16, [rowBox(3), rowBox(5), null, rowBox(7), null]);
addRegionLog("no-box-inside-another", [3, 4], 64, 16, [
  rowBox(0),
  rowBox(2),
  // The same row again: one box, at the later revision.
  rowBox(0),
  // A part of a box that is there: the box stays, and is newer.
  [
    [2, 1],
    [1, 2],
  ],
  // A box that covers both replaces both.
  rowBox(0, 3),
]);
// Rows 0 and 5 become rows 0 to 5; that box holds row 2, so it is the newest.
addRegionLog("two-oldest-become-one", [100, 4], 3, 16, [rowBox(0), rowBox(5), rowBox(9), rowBox(2)]);
addRegionLog("two-oldest-become-one-again", [100, 4], 2, 16, [rowBox(0), rowBox(50), rowBox(10), rowBox(90), rowBox(5)]);
addRegionLog("log-of-one-box", [100, 4], 1, 16, [
  rowBox(0),
  rowBox(9),
  [
    [4, 1],
    [1, 2],
  ],
  rowBox(30),
]);
// Rows 0 and 2 are the nearest pair; one box of rows 0 to 40 is still a delta.
addRegionLog("answer-merges-the-nearest", [100, 4], 64, 2, [rowBox(0), rowBox(2), rowBox(40)]);
addRegionLog("answer-of-one-box", [100, 4], 64, 1, [rowBox(0), rowBox(2), rowBox(40)]);
// Of 80 rows the one box is more than half.
addRegionLog("answer-above-half-is-the-whole-value", [80, 4], 64, 1, [rowBox(0), rowBox(2), rowBox(40)]);
addRegionLog("exactly-half-is-a-delta", [4, 4], 64, 16, [rowBox(0), rowBox(1), rowBox(3)]);
addRegionLog("columns-and-cells", [6, 6], 64, 2, [
  [
    [0, 0],
    [6, 1],
  ],
  [
    [2, 2],
    [1, 1],
  ],
  [
    [5, 5],
    [1, 1],
  ],
  [
    [2, 3],
    [1, 1],
  ],
]);
addRegionLog("rank1", [50], 4, 2, [
  [[0], [2]],
  [[10], [5]],
  [[40], [1]],
  [[12], [1]],
  [[30], [3]],
  [[45], [5]],
]);
addRegionLog("rank3", [4, 4, 4], 3, 2, [
  [
    [0, 0, 0],
    [1, 1, 4],
  ],
  [
    [3, 3, 0],
    [1, 1, 4],
  ],
  [
    [0, 1, 0],
    [1, 1, 2],
  ],
  [
    [1, 1, 1],
    [1, 1, 1],
  ],
]);

// ---- regionReads --------------------------------------------------------------
//
// docs/tensor-large.md, "GetPropertyRegion". `request` is the four arguments
// as one list: ResourceId (UInt32), Index (UInt16), Offset and Size
// (TypedList<UInt32> each; the second is written as a continuation of the
// first, having its type). `reply` is the two arguments of the answer as one
// list: Age (UInt64) and the region as a tensor. `whole` is the tensor the
// property holds and `region` the elements of the answer, raw little-endian
// elements in hex.

const regionReads = [];
function addRegionRead(name, { resourceId, index, age }, element, shape, offset, size) {
  if (!referenceFits(shape, offset, size)) throw new Error(`regionReads/${name}: the region does not exist.`);
  const width = ELEMENTS[element][1];
  const wholeData = elements(element, distinct(element, product(shape)));
  const positions = referencePositions(shape, offset, size);
  const region = new Uint8Array(positions.length * width);
  positions.forEach((position, at) => region.set(wholeData.subarray(position * width, (position + 1) * width), at * width));

  const request = agree(
    `regionReads/${name} (request)`,
    tdu(
      LIST,
      concat(unsigned(BigInt(resourceId)), unsigned(BigInt(index)), referenceUInt32List(offset), referenceUInt32List(size, true)),
    ),
    Codec.compose([uint32(resourceId), u16(index), typedList(t.u32, offset), typedList(t.u32, size)]),
  );
  const reply = agree(
    `regionReads/${name} (reply)`,
    tdu(LIST, concat(unsigned(BigInt(age)), tensorValue(element, size, region))),
    Codec.compose([u64(BigInt(age)), libTensor(element, shape, wholeData).copyRegion(offset, size)]),
  );

  const asked = Codec.parse(Uint8Array.from(bytesOf(request)));
  const answered = Codec.parse(Uint8Array.from(bytesOf(reply)));
  if (
    asked.length !== 4 ||
    Number(asked[0]) !== resourceId ||
    Number(asked[1]) !== index ||
    asked[2].length !== offset.length ||
    asked[3].length !== size.length ||
    asked[2].join() !== offset.join() ||
    asked[3].join() !== size.join() ||
    answered.length !== 2 ||
    BigInt(answered[0]) !== BigInt(age) ||
    !same(taggedValue(answered[1]), tensorV(element, size, region))
  )
    throw new Error(`regionReads/${name}: does not parse back.`);
  checked++;

  regionReads.push({
    name,
    resourceId,
    index,
    dtype: DTYPES[element],
    shape,
    whole: hex(wholeData),
    offset,
    size,
    age: String(age),
    request,
    region: hex(region),
    reply,
  });
}

const readOf = (resourceId, index, age) => ({ resourceId, index, age });
addRegionRead("float32-one-row", readOf(7, 2, 12), "Float32", [3, 3], [1, 0], [1, 3]);
addRegionRead("float32-interior", readOf(7, 0, 1), "Float32", [4, 5], [1, 1], [2, 3]);
addRegionRead("float32-whole", readOf(7, 0, 0), "Float32", [2, 3], [0, 0], [2, 3]);
addRegionRead("float32-one-element", readOf(7, 1, 255), "Float32", [4, 5], [3, 4], [1, 1]);
addRegionRead("float32-no-elements", readOf(7, 1, 256), "Float32", [4, 5], [1, 2], [0, 3]);
addRegionRead("float64-rank3", readOf(70000, 300, 65536), "Float64", [3, 4, 5], [1, 1, 1], [1, 2, 3]);
addRegionRead("uint8-far-rows", readOf(7, 0, 4294967296), "UInt8", [300, 2], [200, 0], [100, 2]);
addRegionRead("int16-rank1", readOf(255, 255, 3), "Int16", [1000], [130], [200]);
addRegionRead("uint8-rank8", readOf(7, 0, 3), "UInt8", [1, 2, 1, 2, 1, 2, 1, 2], [0, 1, 0, 0, 0, 1, 0, 0], [1, 1, 1, 2, 1, 1, 1, 2]);
for (const element of ELEMENT_NAMES) {
  const lower = element.toLowerCase();
  addRegionRead(`${lower}-3x4-interior`, readOf(7, 0, 5), element, [3, 4], [1, 1], [2, 2]);
  // A tensor of rank 0 has one region: itself. Two empty lists ask for it.
  addRegionRead(`${lower}-rank0`, readOf(7, 0, 5), element, [], [], []);
}

// ---- regionWrites -------------------------------------------------------------
//
// docs/tensor-region-writes.md. `request` is the five arguments of
// SetPropertyRegion as one list: ResourceId (UInt32), Index (UInt16), Base
// (UInt64, or null for a write that depends on no revision), Offset
// (TypedList<UInt32>) and the elements as a tensor. `base` is null or the
// revision the write builds on; the write is applied because that is the `age`
// the property has. `reply` is the one argument of the answer: the revision the
// write was given. `whole` is the tensor before the write, `patch` the elements
// that are written and `after` the tensor after it. `notification` is the
// PropertyRegionModified every subscriber receives, the writer included: its
// Base is `age`, whatever the request named.

const regionWrites = [];
function addRegionWrite(name, entry, element, shape, offset, size) {
  const { resourceId, index, base, age, revision, generation, recordedAt } = entry;
  if (!referenceFits(shape, offset, size)) throw new Error(`regionWrites/${name}: the region does not exist.`);
  if (base !== null && base !== age) throw new Error(`regionWrites/${name}: a write that builds on another revision is refused.`);
  if (BigInt(revision) <= BigInt(age)) throw new Error(`regionWrites/${name}: a write takes a later revision.`);
  if (!isoTime(recordedAt)) throw new Error(`regionWrites/${name}: ${recordedAt} is not the form used here.`);

  const width = ELEMENTS[element][1];
  const wholeData = elements(element, distinct(element, product(shape)));
  const positions = referencePositions(shape, offset, size);
  const patch = elements(element, distinct(element, positions.length, 100));
  const after = Uint8Array.from(wholeData);
  positions.forEach((position, at) => after.set(patch.subarray(at * width, (at + 1) * width), position * width));

  const request = agree(
    `regionWrites/${name} (request)`,
    tdu(
      LIST,
      concat(
        unsigned(BigInt(resourceId)),
        unsigned(BigInt(index)),
        base === null ? [0x00] : unsigned(BigInt(base)),
        referenceUInt32List(offset),
        tensorValue(element, size, patch),
      ),
    ),
    Codec.compose([
      uint32(resourceId),
      u16(index),
      base === null ? null : u64(BigInt(base)),
      typedList(t.u32, offset),
      libTensor(element, size, patch),
    ]),
  );
  const reply = agree(`regionWrites/${name} (reply)`, unsigned(BigInt(revision)), Codec.compose(u64(BigInt(revision))));

  // The node applies what the request holds.
  const asked = Codec.parse(Uint8Array.from(bytesOf(request)));
  if (
    asked.length !== 5 ||
    Number(asked[0]) !== resourceId ||
    Number(asked[1]) !== index ||
    (base === null ? asked[2] !== null : BigInt(asked[2]) !== BigInt(base)) ||
    asked[3].length !== offset.length ||
    asked[3].join() !== offset.join() ||
    !(asked[4] instanceof Tensor) ||
    BigInt(Codec.parse(Uint8Array.from(bytesOf(reply)))) !== BigInt(revision)
  )
    throw new Error(`regionWrites/${name}: does not parse back.`);
  const tensor = libTensor(element, shape, wholeData);
  tensor.assignRegion(new TensorRegion(asked[3].map(Number), asked[4]));
  agree(`regionWrites/${name} (after)`, after, tensor.toBytes());

  const generationBytes = bytesOf(generation);
  const referenceNotification = concat(
    [0x22],
    tdu(
      LIST,
      concat(
        unsigned(BigInt(resourceId)),
        tdu(RAW_DATA, generationBytes),
        unsigned(BigInt(revision)),
        referenceDate(recordedAt),
        unsigned(BigInt(index)),
        unsigned(BigInt(age)),
        referenceUInt32List(offset),
        tensorValue(element, size, patch),
      ),
    ),
  );
  const body = Codec.compose([
    uint32(resourceId),
    Uint8Array.from(generationBytes),
    u64(BigInt(revision)),
    new Date(recordedAt),
    u16(index),
    u64(BigInt(age)),
    typedList(t.u32, offset),
    asked[4],
  ]);
  const composed = new Uint8Array(1 + body.length);
  composed[0] = 0x22;
  composed.set(body, 1);
  const notification = agree(`regionWrites/${name} (notification)`, referenceNotification, composed);

  regionWrites.push({
    name,
    resourceId,
    index,
    dtype: DTYPES[element],
    shape,
    whole: hex(wholeData),
    offset,
    size,
    patch: hex(patch),
    base,
    age,
    generation,
    revision,
    recordedAt,
    request,
    reply,
    after: hex(after),
    notification,
  });
}

const writeOf = (resourceId, index, base, age, revision, more = {}) => ({
  resourceId,
  index,
  base: base === null ? null : String(base),
  age: String(age),
  revision: String(revision),
  generation: GENERATION,
  recordedAt: AT,
  ...more,
});
addRegionWrite("float32-one-row", writeOf(7, 2, null, 12, 13), "Float32", [3, 3], [1, 0], [1, 3]);
addRegionWrite("float32-one-row-on-a-base", writeOf(7, 2, 9, 9, 10), "Float32", [3, 3], [1, 0], [1, 3]);
addRegionWrite("float32-first-modification", writeOf(7, 0, null, 0, 1), "Float32", [4, 5], [1, 1], [2, 3]);
addRegionWrite("float32-on-base-zero", writeOf(7, 0, 0, 0, 1), "Float32", [4, 5], [1, 1], [2, 3]);
addRegionWrite("float32-whole", writeOf(7, 0, 300, 300, 301), "Float32", [2, 3], [0, 0], [2, 3]);
addRegionWrite("float32-no-elements", writeOf(7, 0, null, 4, 5), "Float32", [4, 5], [1, 2], [0, 3]);
addRegionWrite(
  "float64-rank3-wide-numbers",
  writeOf(70000, 300, 4294967296, 4294967296, 4294967297),
  "Float64",
  [3, 4, 5],
  [1, 1, 1],
  [1, 2, 3],
);
addRegionWrite("revisions-apart", writeOf(7, 1, null, 3, 70000, { generation: OTHER_GENERATION }), "Int16", [1000], [130], [200]);
for (const element of ELEMENT_NAMES) {
  const lower = element.toLowerCase();
  addRegionWrite(`${lower}-3x4-one-row`, writeOf(7, 0, 5, 5, 6), element, [3, 4], [2, 0], [1, 4]);
  addRegionWrite(`${lower}-rank0`, writeOf(7, 0, null, 5, 6), element, [], [], []);
}

// ---- reattach -----------------------------------------------------------------
//
// docs/tensor-reattach.md, "Wire". An entry is a request or a reply (`kind`).
//
// request  `payload` is the arguments of ReattachResource as one list: the
//          link (`link`) or the id (`resourceId`, UInt32) of the resource, the
//          other being null; Generation; Revision (UInt64); and, when `ages`
//          is not null, Ages: TypedMap<UInt16, UInt64> from the index of a
//          property to the age of the proxy's copy, here as [index, age] pairs.
// reply    `payload` is the arguments of the answer as one list: the eight of
//          `heads`, position "reattach", and, when `regions` is not null,
//          Regions: TypedMap<UInt16, dynamic> from the index of a property to
//          the list [Age (UInt64), Date, Base (UInt64), Boxes]. Boxes is a list
//          of [Offset, Value]: a TypedList<UInt32> and a tensor, as in a
//          PropertyRegionModified.
//
// In a typed map the keys and the values are each one TDU that takes its type
// from the map: the keys and UInt64 values in the group-varint form, values of
// no fixed type as the TDUs of a list.

const MAP_UINT16 = 0x06;
const MAP_UINT64 = 0x0b;
const MAP_DYNAMIC = 0x01;

/** Group-varint of unsigned integers: `widthBits` of the header say how wide the values of a run are. */
function groupUnsigned(values, widthBits) {
  const widthOf = (value) => {
    let width = 1;
    while (value >> BigInt(8 * width) > 0n) width++;
    return width;
  };
  const longest = 1 << (7 - widthBits);
  const out = [];
  for (let i = 0; i < values.length; ) {
    if (values[i] <= 0x7fn) {
      out.push(Number(values[i++]));
      continue;
    }
    const width = widthOf(values[i]);
    let count = 1;
    while (i + count < values.length && values[i + count] > 0x7fn && widthOf(values[i + count]) === width) count++;
    if (count >= longest) throw new Error("The reference encoder writes short runs only.");
    out.push(0x80 | ((count - 1) << widthBits) | (width - 1));
    for (let k = 0; k < count; k++) out.push(...littleEndian(values[i + k], width));
    i += count;
  }
  return out;
}

const referenceIndexKeys = (indexes) => tdu(TYPE_OF_TARGET, groupUnsigned(indexes.map(BigInt), 1));

const reattach = [];
function addReattachRequest(name, request) {
  const { link, resourceId, generation, revision, ages } = request;
  if ((link === null) === (resourceId === null)) throw new Error(`reattach/${name}: a resource is named by its link or by its id.`);

  const reference = tdu(
    LIST,
    concat(
      link === null ? unsigned(BigInt(resourceId)) : tdu(STRING, [...Buffer.from(link, "utf8")]),
      tdu(RAW_DATA, bytesOf(generation)),
      unsigned(BigInt(revision)),
      ages === null
        ? []
        : tdu(
            TYPED,
            concat(
              [MAP_DESCRIPTOR, MAP_UINT16, MAP_UINT64],
              referenceIndexKeys(ages.map(([index]) => index)),
              tdu(
                TYPE_OF_TARGET,
                groupUnsigned(
                  ages.map(([, age]) => BigInt(age)),
                  3,
                ),
              ),
            ),
          ),
    ),
  );
  const args = [link === null ? uint32(resourceId) : link, Uint8Array.from(bytesOf(generation)), u64(BigInt(revision))];
  if (ages !== null) args.push(typedMap(t.u16, t.u64, new Map(ages.map(([index, age]) => [index, BigInt(age)]))));
  const payload = agree(`reattach/${name}`, reference, Codec.compose(args));

  const parsed = Codec.parse(Uint8Array.from(reference));
  const read = {
    link: typeof parsed[0] === "string" ? parsed[0] : null,
    resourceId: typeof parsed[0] === "string" ? null : Number(parsed[0]),
    generation: hex(parsed[1]),
    revision: String(BigInt(parsed[2])),
    ages: parsed.length > 3 ? [...parsed[3]].map(([index, age]) => [Number(index), String(BigInt(age))]) : null,
  };
  if (parsed.length !== (ages === null ? 3 : 4) || !same(read, request)) throw new Error(`reattach/${name}: does not parse back.`);
  checked++;

  reattach.push({ name, kind: "request", ...request, payload });
}

async function addReattachReply(name, reply) {
  const { regions, ...head } = reply;
  for (const region of regions ?? [])
    if (BigInt(region.base) >= BigInt(region.age) || !isoTime(region.recordedAt) || region.boxes.length === 0)
      throw new Error(`reattach/${name}: a delta has boxes and builds on an earlier age.`);

  const referenceBox = (box) =>
    tdu(LIST, concat(referenceUInt32List(box.offset), tensorValue(ELEMENT_OF_DTYPE[box.dtype], box.shape, bytesOf(box.data))));
  const reference = tdu(
    LIST,
    concat(
      referenceReattachHead(head),
      regions === null
        ? []
        : tdu(
            TYPED,
            concat(
              [MAP_DESCRIPTOR, MAP_UINT16, MAP_DYNAMIC],
              referenceIndexKeys(regions.map((region) => region.index)),
              tdu(
                TYPE_OF_TARGET,
                concat(
                  ...regions.map((region) =>
                    tdu(
                      LIST,
                      concat(
                        unsigned(BigInt(region.age)),
                        referenceDate(region.recordedAt),
                        unsigned(BigInt(region.base)),
                        tdu(LIST, concat(...region.boxes.map(referenceBox))),
                      ),
                    ),
                  ),
                ),
              ),
            ),
          ),
    ),
  );

  const args = libReattachHead(head);
  if (regions !== null)
    args.push(
      typedMap(
        t.u16,
        t.dynamic,
        new Map(
          regions.map((region) => [
            region.index,
            [
              u64(BigInt(region.age)),
              new Date(region.recordedAt),
              u64(BigInt(region.base)),
              region.boxes.map((box) => [typedList(t.u32, box.offset), tensorOfV(box)]),
            ],
          ]),
        ),
      ),
    );
  const payload = agree(`reattach/${name}`, reference, Codec.compose(args));

  const parsed = Codec.parse(Uint8Array.from(reference));
  const read = {
    ...(await readReattachHead(parsed)),
    regions:
      parsed.length > 8
        ? [...parsed[8]].map(([index, delta]) => ({
            index: Number(index),
            age: String(BigInt(delta[0])),
            recordedAt: delta[1].toISOString(),
            base: String(BigInt(delta[2])),
            boxes: delta[3].map(([offset, value]) => ({ offset: offset.map(Number), ...taggedValue(value).tensor })),
          }))
        : null,
  };
  if (parsed.length !== (regions === null ? 8 : 9) || !same(read, reply)) throw new Error(`reattach/${name}: does not parse back.`);
  checked++;

  reattach.push({ name, kind: "reply", ...reply, payload });
}

const reattachRequest = (target, revision, ages, more = {}) => ({
  link: typeof target === "string" ? target : null,
  resourceId: typeof target === "string" ? null : target,
  generation: GENERATION,
  revision: String(revision),
  ages: ages === null ? null : ages.map(([index, age]) => [index, String(age)]),
  ...more,
});
addReattachRequest("request-without-ages", reattachRequest("sys/large", 12, null));
addReattachRequest("request-by-id-without-ages", reattachRequest(7, 12, null));
addReattachRequest("request-one-tensor", reattachRequest("sys/large", 12, [[0, 9]]));
// A copy the proxy does not trust is named with the largest UInt64.
addReattachRequest(
  "request-an-untrusted-copy",
  reattachRequest("sys/large", 12, [
    [0, 5],
    [3, NO_NODE_HAS_THIS_AGE],
  ]),
);
addReattachRequest(
  "request-every-property",
  reattachRequest("sys/large", 300, [
    [0, 0],
    [1, 127],
    [2, 128],
    [3, 300],
    [4, 70000],
    [5, 4294967296],
  ]),
);
addReattachRequest("request-by-id", reattachRequest(70000, 65536, [[2, 65535]]));
addReattachRequest(
  "request-far-indexes",
  reattachRequest("sys/large", 12, [
    [127, 1],
    [128, 2],
    [300, 3],
    [65535, 4],
  ]),
);
addReattachRequest("request-a-proxy-that-held-nothing", reattachRequest("sys/large", 0, [[0, 0]], { generation: OTHER_GENERATION }));

const boxOf = (element, offset, shape, seed = 0) => ({
  offset,
  dtype: DTYPES[element],
  shape,
  data: hex(filled(element, shape, seed)),
});
const deltaOf = (index, age, base, boxes) => ({ index, age: String(age), recordedAt: AT, base: String(base), boxes });
// The reply esiur-dotnet composes for one row of a tensor; its Regions are typed in below.
await addReattachReply(
  "reply-one-box",
  reattachReply(13, false, [], {
    regions: [
      {
        index: 2,
        age: "13",
        recordedAt: "2026-01-02T03:04:05.000Z",
        base: "9",
        boxes: [{ offset: [1, 0], dtype: "float32", shape: [1, 3], data: hex(elements("Float32", [7, 8, 9])) }],
      },
    ],
  }),
);
await addReattachReply(
  "reply-two-boxes",
  reattachReply(15, false, [], {
    regions: [deltaOf(0, 15, 12, [boxOf("Float32", [30, 0], [1, 4]), boxOf("Float32", [50, 0], [2, 4], 10)])],
  }),
);
await addReattachReply(
  "reply-boxes-and-whole-values",
  reattachReply(300, false, [indexedState(1, 300, sixFloatsV), indexedState(4, 298, textV("layer"))], {
    regions: [
      deltaOf(0, 299, 255, [boxOf("Float64", [1, 1, 1], [1, 2, 3])]),
      deltaOf(3, 297, 0, [boxOf("UInt8", [200, 0], [2, 2]), boxOf("UInt8", [0, 1], [1, 1], 5), boxOf("UInt8", [299, 0], [1, 2], 9)]),
    ],
  }),
);
await addReattachReply(
  "reply-boxes-and-a-head",
  reattachReply(70000, false, [indexedState(0, 70000, headV("Float32", [64, 256]))], {
    regions: [deltaOf(2, 65536, 65535, [boxOf("Int16", [130], [3])])],
    resourceId: 70000,
  }),
);
// One box that is a tensor of rank 0, and one that is the whole of a small tensor.
await addReattachReply(
  "reply-rank0-and-whole",
  reattachReply(9, false, [], {
    regions: [deltaOf(5, 9, 8, [boxOf("Float64", [], [])]), deltaOf(6, 7, 6, [boxOf("Float32", [0, 0], [2, 3])])],
  }),
);
await addReattachReply("reply-without-regions", reattachReply(12, false, [indexedState(1, 12, sixFloatsV)], { regions: null }));
await addReattachReply(
  "reply-reset-has-no-regions",
  reattachReply(2, true, [indexedState(0, 2, sixFloatsV)], { regions: null, generation: OTHER_GENERATION }),
);

// ---- write --------------------------------------------------------------------

// The two examples of docs/tensor-type.md, typed in from the document.
const DOC_DESCRIPTOR = "490a02ffffffff00030000";
const DOC_TENSOR =
  "8823" + // Typed, one length byte, 35 bytes follow
  "490a020200000003000000" + // Tensor<Float32>, rank 2, sizes 2 and 3
  "0000003f0000803e0000803f" + // 0.5 0.25 1
  "000000400000404000008040"; // 2 3 4
if (descriptors[0].hex !== DOC_DESCRIPTOR) throw new Error("The document's descriptor example changed.");
if (tensors[0].hex !== DOC_TENSOR) throw new Error("The document's tensor example changed.");
// The same tensor in JSON, as the writer gives it, and the base64 of the three
// padding cases, typed in.
const DOC_JSON = '{"dtype":"float32","shape":[2,3],"data":"AAAAPwAAgD4AAIA/AAAAQAAAQEAAAIBA"}';
if (json[0].json !== DOC_JSON) throw new Error("The document's JSON example changed.");
const PADDING = {
  "uint8-1-byte-two-padding": '{"dtype":"uint8","shape":[1],"data":"/w=="}',
  "uint8-2-bytes-one-padding": '{"dtype":"uint8","shape":[2],"data":"+/8="}',
  "uint8-3-bytes-no-padding": '{"dtype":"uint8","shape":[3],"data":"+/+/"}',
};
for (const [name, text] of Object.entries(PADDING))
  if (json.find((entry) => entry.name === name).json !== text) throw new Error(`json/${name} changed.`);
// The error text of a region that does not exist, and two packets, typed in.
if (regionRejects[0].message !== "Tensor<Float32>[2,3] has no region of size [1,4] at offset [1,0].")
  throw new Error("The message of a missing region changed.");
const HEAD =
  "0807" + // ResourceId 7
  "4810000102030405060708090a0b0c0d0e0f"; // Generation: raw data, 16 bytes
const RECORDED_AT = "23" + "e0741e97ab49de08"; // 2026-01-02T03:04:05.678Z
const WHOLE_PACKET =
  "20" + // notification, PropertyModified
  "4a46" + // List, one length byte, 70 bytes follow
  HEAD +
  "0801" + // Revision 1
  RECORDED_AT +
  "0800" + // Index 0
  DOC_TENSOR;
const REGION_PACKET =
  "22" + // notification, PropertyRegionModified
  "4a42" + // List, one length byte, 66 bytes follow
  HEAD +
  "0802" + // Revision 2
  RECORDED_AT +
  "0800" + // Index 0
  "0801" + // Base: the property was at revision 1
  "880448080100" + // Offset: TypedList<UInt32> holding 1, 0
  "8817" + // Typed, one length byte, 23 bytes follow
  "490a020100000003000000" + // Tensor<Float32>, rank 2, sizes 1 and 3
  "000000400000404000008040"; // 2 3 4
if (notifications[0].packet !== WHOLE_PACKET) throw new Error("The packet of a whole tensor changed.");
if (notifications[1].packet !== REGION_PACKET) throw new Error("The packet of a region changed.");


// What esiur-dotnet composes for the same values, typed in from its output.
const named = (section, name) => {
  const entry = section.find((candidate) => candidate.name === name);
  if (!entry) throw new Error(`There is no vector named ${name}.`);
  return entry;
};
const DOTNET_ROW = "8817490a0201000000030000000000e0400000004100001041"; // one row: 7 8 9
const DOTNET = [
  [named(heads, "float32-2x3").hex, "880b490a020200000003000000"],
  [named(heads, "int16-4").hex, "880749070104000000"],
  [named(heads, "float64-1000x768").hex, "880b490d02e803000000030000"],
  [named(heads, "uint8-70000x3x2").hex, "880f490303701101000300000002000000"],
  [named(regionReads, "float32-one-row").request, "4a0e08070802880448080100c8020103"],
  [named(regionWrites, "float32-one-row").request.slice(0, 52), "4a2408070802008804480801008817490a020100000003000000"],
  [named(regionWrites, "float32-one-row").reply, "080d"],
  [
    named(regionWrites, "float32-one-row-on-a-base").request.slice(0, 54),
    "4a250807080208098804480801008817490a020100000003000000",
  ],
  [named(reattach, "request-an-untrusted-copy").payload.slice(-42), "881351060bc9020003c90a0587ffffffffffffffff"],
  [
    named(reattach, "reply-one-box").payload.slice(-120),
    "883a510601c90102c9324a30080d238000b796ab49de0808094a214a1f880448080100" + DOTNET_ROW,
  ],
];
DOTNET.forEach(([produced, expected], at) => {
  if (produced !== expected) throw new Error(`Vector ${at} is not what esiur-dotnet composes: ${produced}, not ${expected}.`);
});

// ---- leases (docs/tensor-arguments.md) -----------------------------------------
//
// Tensors above the limits as arguments and return values. A tensor that does
// not travel inline is a head, paired in byte order with a lease id of the
// `Leases` item of its message; the receiver reads its elements with
// GetLeaseRegion. Packets are whole: the header byte [method:2][hasValue:1]
// [code:5], the callback id (UInt32, little-endian) of a request or reply, then
// the value.
//
// A value in `arguments` and `value` is tagged:
//
//   { lease, head: { dtype, shape } }   a head, paired with the lease id `lease`
//   { text } and { tensor }             as in the journal sections
//   { record: { typeDefId, fields } }   a Record: its fields in declared order,
//                                       its type in the entry's `records`; the
//                                       TypeDef id is a decimal string, as every
//                                       TypeDef id of the file
//                                       (docs/tensor-quantized.md, "The record")
//   { tuple: { types, elements } }      a Tuple: the TRU of each element (hex)
//                                       and the elements
//
// `records` gives each record type an entry uses: { typeDefId, name, fields:
// [{ name, type }] }, `type` the TRU of the field in hex. The TypeDef is local
// to the sender, written as LocalType8 (0x40) and its id.
//
// `opened` says whether the sender of the message opened the connection: its
// lease ids are then even, and odd otherwise (docs/tensor-arguments.md, "Lease
// ids"). A head whose id has the receiver's parity is a return to owner
// (`returned`). Each head is listed in `heads` with the argument it is in (null
// in a reply) and the field or element (`member`, null when the head is the
// argument or the value itself).

const {
  LeaseRef,
  composeCallRequest,
  readCallRequest,
  composeLeasedReply,
  readLeasedReply,
  chooseLeases,
  composeLeaseRegionRequest,
  readLeaseRegionRequest,
  composeRegionReply,
  readRegionReply,
  composeLeaseEnded,
  readLeaseEnded,
  LeaseErrors,
  callTargetCount,
  isLeasedAnswerable,
  EpPacket,
  EpPacketRequest,
  EpPacketReply,
  EpPacketNotification,
  ExceptionCode,
  Record: LibRecord,
  MemberType,
  typedTuple,
} = lib;

// The codes of the document, checked against the library's.
const CODES = {
  request: { InvokeFunction: 0x0, GetPropertyRegion: 0x6, GetLeaseRegion: 0x7, ProcedureCall: 0x19, StaticCall: 0x1a, PullStream: 0x1c },
  reply: { Completed: 0x0, Leased: 0x3, PermissionError: 0x4, ExecutionError: 0x5, Chunk: 0x9 },
  notification: { EventOccurred: 0x1, LeaseEnded: 0xc },
  exception: { RuntimeException: 0, ParseError: 36, Timeout: 37, ParserLimitExceeded: 42, LeaseNotFound: 48, TransferFailed: 49, DeadlineExceeded: 50 },
};
for (const [name, code] of Object.entries(CODES.request))
  if (EpPacketRequest[name] !== code) throw new Error(`The library's ${name} is ${EpPacketRequest[name]}.`);
for (const [name, code] of Object.entries(CODES.reply))
  if (EpPacketReply[name] !== code) throw new Error(`The library's ${name} is ${EpPacketReply[name]}.`);
for (const [name, code] of Object.entries(CODES.notification))
  if (EpPacketNotification[name] !== code) throw new Error(`The library's ${name} is ${EpPacketNotification[name]}.`);
for (const [name, code] of Object.entries(CODES.exception))
  if (ExceptionCode[name] !== code) throw new Error(`The library's ${name} is ${ExceptionCode[name]}.`);

const HAS_VALUE = 0x20;
const referenceRequest = (code, callbackId, value) => concat([0x40 | HAS_VALUE | code], u32(callbackId), value);
const referenceReply = (code, callbackId, value) => concat([0x80 | HAS_VALUE | code], u32(callbackId), value);
const referenceNotification = (code, value) => concat([HAS_VALUE | code], value);
/** `Leases`: Null without heads, a TypedList<UInt32> otherwise. */
const referenceLeases = (ids) => (ids.length === 0 ? [0x00] : referenceUInt32List(ids));

const UINT8_TRU = 0x03;
const DYNAMIC_TRU = 0x01;
const STRING_TRU = 0x12;
const TUPLE_TRU = { 2: 0x50, 3: 0x58, 4: 0x60 };
const LOCAL_TYPE8 = 0x40;

// A declared type: { tensor: { dtype, shape } } (shape null for any rank), "String" or "Dynamic".
const declaredTensor = (element, shape) => ({ tensor: { dtype: DTYPES[element], shape } });
function referenceDeclared(type) {
  if (type === "String") return [STRING_TRU];
  if (type === "Dynamic") return [DYNAMIC_TRU];
  const { dtype, shape } = type.tensor;
  return descriptor(ELEMENT_OF_DTYPE[dtype], false, shape === null ? null : shape.length, shape ?? []);
}
function libDeclared(type) {
  if (type === "String") return t.string;
  if (type === "Dynamic") return t.dynamic;
  const { dtype, shape } = type.tensor;
  return libDescriptor(ELEMENT_OF_DTYPE[dtype], false, shape === null ? null : shape.length, shape ?? []);
}

/** A record class of the library, declared without decorators: the metadata they would leave. */
function libRecordClass(name, fields) {
  const Class = { [name]: class extends LibRecord {} }[name];
  Object.defineProperty(Class, Symbol.metadata, {
    value: {
      [Symbol.for("esiur.members")]: fields.map(([field, type]) => ({
        kind: MemberType.Property,
        name: field,
        type: libDeclared(type),
      })),
    },
  });
  return Class;
}

// The record types, registered in this order: their TypeDef ids are 1 and 2.
const LEASE_WAREHOUSE = new Warehouse();
const RECORD_TYPES = {
  LeasedLayer: [
    ["weights", declaredTensor("Float32", [2048, 1024])],
    ["moments", declaredTensor("Float32", null)],
    ["bias", declaredTensor("Float32", [2])],
    ["label", "String"],
  ],
  LeasedOuter: [
    ["inner", "Dynamic"],
    ["step", "String"],
  ],
};
const RECORDS = {};
Object.entries(RECORD_TYPES).forEach(([name, fields], at) => {
  const Class = libRecordClass(name, fields);
  const typeDef = LEASE_WAREHOUSE.getLocalTypeDefByType(Class);
  if (Number(typeDef.id) !== at + 1) throw new Error(`leases: the record ${name} is TypeDef ${typeDef.id}.`);
  RECORDS[name] = { typeDefId: String(at + 1), id: at + 1, Class, fields };
});
const recordOf = (typeDefId) => Object.entries(RECORDS).find(([, record]) => record.typeDefId === typeDefId)?.[0];

// The well-known Esiur.QuantizedTensor (docs/tensor-quantized.md, "Heads and leases"): its
// definition is built into every library, so an entry that holds one names no record type in
// `records`, and its id is read from the built-in table, never from the fixture. Its other
// fields take four value kinds of their own: {"null":true}, {"uint8":n} and {"uint32":n}, each
// written as its declared TRU in the narrowest form that holds it, and {"uint32List":[n, ...]}
// for `Blocks`, written as TypeOfTarget with the content of the declared TypedList<UInt32>.
const LEASE_QUANTIZED_ID = 0xffffffffffffff01n;
const LEASE_QUANTIZED = String(LEASE_QUANTIZED_ID);
const LEASE_QUANTIZED_FIELDS = [
  ["Blocks", "UInt32List?"],
  ["Packing", "UInt8"],
  ["Scale", "Dynamic"],
  ["Values", "Dynamic"],
  ["Width", "UInt32"],
  ["ZeroPoint", "Dynamic"],
];
/** The fields of a record of the lease sections, with the type each is declared as. */
const recordFieldsOf = (typeDefId) =>
  typeDefId === LEASE_QUANTIZED ? LEASE_QUANTIZED_FIELDS : RECORDS[recordOf(typeDefId)].fields;
/** The reference of a record's type: LocalType64 for the well-known one, LocalType8 for a counted one. */
const recordReference = (typeDefId) =>
  typeDefId === LEASE_QUANTIZED ? [0x46, ...littleEndian(LEASE_QUANTIZED_ID, 8)] : [LOCAL_TYPE8, Number(typeDefId)];
const recordDefinition = (name) => ({
  typeDefId: RECORDS[name].typeDefId,
  name,
  fields: RECORDS[name].fields.map(([field, type]) => ({ name: field, type: hex(referenceDeclared(type)) })),
});

// Tagged values.
const leaseV = (lease, element, shape, offsets) => ({ lease, ...headV(element, shape, offsets) });
const recordV = (name, fields) => ({ record: { typeDefId: RECORDS[name].typeDefId, fields } });
const quantizedV = (fields) => ({
  record: {
    typeDefId: LEASE_QUANTIZED,
    fields: LEASE_QUANTIZED_FIELDS.map(([field]) => {
      if (!(field in fields)) throw new Error(`A QuantizedTensor of the lease sections names its ${field}.`);
      return fields[field];
    }),
  },
});
const nullV = { null: true };
const uint8V = (value) => ({ uint8: value });
const uint32V = (value) => ({ uint32: value });
const uint32ListV = (values) => ({ uint32List: values });
const tupleV = (types, elements) => ({ tuple: { types: types.map((type) => hex(referenceDeclared(type))), elements, declared: types } });
/** A List<Int32> (TypedList<Int32>); the reference writes values 0 to 63, one zigzag byte each. */
const int32ListV = (values) => ({ int32List: values });

/**
 * The type and the content of a value whose TDU is Typed, apart; null for any other value and
 * for a head, which is always written in full and is never the type a continuation takes.
 */
function referenceTypedParts(value) {
  if ("tensor" in value)
    return {
      metadata: descriptor(ELEMENT_OF_DTYPE[value.tensor.dtype], false, value.tensor.shape.length, value.tensor.shape),
      content: bytesOf(value.tensor.data),
    };
  if ("int32List" in value) {
    if (value.int32List.some((v) => !Number.isInteger(v) || v < 0 || v > 63))
      throw new Error("The reference writes Int32 list values 0 to 63 only.");
    return { metadata: [LIST_DESCRIPTOR, INT32], content: value.int32List.map((v) => v * 2) };
  }
  if ("record" in value || "tuple" in value) {
    const full = referenceArgument(value);
    const metadata =
      "record" in value
        ? recordReference(value.record.typeDefId)
        : [TUPLE_TRU[value.tuple.declared.length], ...value.tuple.declared.flatMap(referenceDeclared)];
    const lengthBytes = (full[0] >> 3) & 0x7;
    return { metadata, content: full.slice(1 + lengthBytes + metadata.length) };
  }
  return null;
}

/**
 * The items of a list or of the value block of a TypedMap<UInt8, Dynamic>, as every composer
 * writes them: a Typed item whose type is that of the item before it is a TypeContinuation, its
 * content alone. A head is written in full and breaks the run: the item after it is complete.
 */
function referenceItems(values) {
  const out = [];
  let previous = null;
  for (const value of values) {
    const parts = "lease" in value ? null : referenceTypedParts(value);
    if (parts && previous && same(parts.metadata, previous)) out.push(...tdu(TYPE_CONTINUATION, parts.content));
    else out.push(...referenceArgument(value));
    previous = parts ? parts.metadata : null;
  }
  return out;
}

/** Whether a tensor value is written as TypeOfTarget where `type` is declared: every size fixed and equal. */
function fitsDeclared(type, value) {
  if (typeof type !== "object" || !("tensor" in value)) return false;
  const declared = type.tensor;
  return declared.shape !== null && declared.dtype === value.tensor.dtype && same(declared.shape, value.tensor.shape);
}

/** Reference encoding of a member (a field or a tuple element) declared as `type`. A head is always complete. */
function referenceMember(type, value) {
  if ("uint32List" in value) {
    if (type !== "UInt32List?") throw new Error("A uint32List is the value of a field declared TypedList<UInt32>.");
    return tdu(TYPE_OF_TARGET, groupUInt32(value.uint32List));
  }
  if (fitsDeclared(type, value)) return tdu(TYPE_OF_TARGET, bytesOf(value.tensor.data));
  return referenceArgument(value);
}

function referenceArgument(value) {
  if ("lease" in value) return referenceAnyHead(value.head);
  if ("null" in value) return [0x00];
  if ("uint8" in value) return unsigned(BigInt(value.uint8));
  if ("uint32" in value) return unsigned(BigInt(value.uint32));
  if ("int32List" in value) {
    const { metadata, content } = referenceTypedParts(value);
    return tdu(TYPED, concat(metadata, content));
  }
  if ("record" in value) {
    const fields = recordFieldsOf(value.record.typeDefId);
    return tdu(
      TYPED,
      concat(
        recordReference(value.record.typeDefId),
        ...value.record.fields.map((field, at) => referenceMember(fields[at][1], field)),
      ),
    );
  }
  if ("tuple" in value) {
    const { declared, elements: members } = value.tuple;
    return tdu(
      TYPED,
      concat(
        [TUPLE_TRU[declared.length]],
        ...declared.map(referenceDeclared),
        ...members.map((member, at) => referenceMember(declared[at], member)),
      ),
    );
  }
  return referenceValue(value);
}

function libArgument(value) {
  if ("lease" in value) return new LeaseRef(value.lease, libHead(value.head));
  if ("null" in value) return null;
  // A plain number: the record composer writes it as the field's declared TRU.
  if ("uint8" in value) return value.uint8;
  if ("uint32" in value) return value.uint32;
  // A plain array: the record composer writes it as the declared TypedList<UInt32>.
  if ("uint32List" in value) return [...value.uint32List];
  if ("record" in value && value.record.typeDefId === LEASE_QUANTIZED) {
    const record = new lib.QuantizedTensor();
    LEASE_QUANTIZED_FIELDS.forEach(([field], at) => (record[field] = libArgument(value.record.fields[at])));
    return record;
  }
  if ("record" in value) {
    const name = recordOf(value.record.typeDefId);
    const record = new RECORDS[name].Class();
    RECORDS[name].fields.forEach(([field], at) => (record[field] = libArgument(value.record.fields[at])));
    return record;
  }
  if ("tuple" in value) return typedTuple(value.tuple.declared.map(libDeclared), value.tuple.elements.map(libArgument));
  if ("int32List" in value) return typedList(t.i32, value.int32List);
  return libValue(value);
}

/** What the library read, as a tagged value. */
function taggedArgument(value) {
  if (value instanceof LeaseRef) return { lease: value.leaseId, ...headTagOf(value.head) };
  if (value instanceof lib.QuantizedTensor)
    return quantizedV(
      Object.fromEntries(
        LEASE_QUANTIZED_FIELDS.map(([field, type]) => {
          const read = value[field];
          if (read === null) return [field, nullV];
          if (typeof read === "number") return [field, type.startsWith("UInt8") ? uint8V(read) : uint32V(read)];
          if (type === "UInt32List?") return [field, uint32ListV([...read])];
          return [field, taggedArgument(read)];
        }),
      ),
    );
  for (const [name, record] of Object.entries(RECORDS))
    if (value instanceof record.Class)
      return recordV(
        name,
        record.fields.map(([field]) => taggedArgument(value[field])),
      );
  // A List<Int32> reads as an array of numbers; a tuple here never holds a bare number.
  if (Array.isArray(value) && value.length > 0 && value.every((item) => typeof item === "number"))
    return int32ListV(value);
  if (Array.isArray(value)) return { tuple: value.map(taggedArgument) };
  return taggedValue(value);
}

/** The tagged value as it is compared with what was read: a tuple by its elements alone. */
function comparable(value) {
  if ("tuple" in value) return { tuple: value.tuple.elements.map(comparable) };
  if ("record" in value) return { record: { typeDefId: value.record.typeDefId, fields: value.record.fields.map(comparable) } };
  return value;
}

/** The tagged value as the fixture holds it. */
function stored(value) {
  if ("tuple" in value) return { tuple: { types: value.tuple.types, elements: value.tuple.elements.map(stored) } };
  if ("record" in value) return { record: { typeDefId: value.record.typeDefId, fields: value.record.fields.map(stored) } };
  return value;
}

/** The heads of a value in byte order, with the member each is in. */
function headsOf(value, argument, receiverParity) {
  const head = (lease, member) => ({
    leaseId: lease.lease,
    argument,
    member,
    returned: (lease.lease & 1) === receiverParity,
    dtype: lease.head.dtype,
    shape: lease.head.shape,
    ...(lease.head.offsets ? { offsets: lease.head.offsets } : {}),
  });
  if ("lease" in value) return [head(value, null)];
  const members = "record" in value ? value.record.fields : "tuple" in value ? value.tuple.elements : [];
  return members.flatMap((member, at) => ("lease" in member ? [head(member, at)] : []));
}

const recordsUsed = (values) => {
  const names = new Set();
  const walk = (value) => {
    if ("record" in value) {
      // A well-known record is built in: no entry names its definition.
      if (value.record.typeDefId !== LEASE_QUANTIZED) names.add(recordOf(value.record.typeDefId));
      value.record.fields.forEach(walk);
    }
    if ("tuple" in value) value.tuple.elements.forEach(walk);
  };
  values.forEach(walk);
  return [...names].map(recordDefinition);
};

const libLeases = (leases) =>
  leases.map((lease) => ({
    leaseId: lease.leaseId,
    argument: lease.position.argument,
    member: lease.position.member,
    returned: lease.returned,
    ...(({ dtype, shape, offsets }) => (offsets ? { dtype, shape, offsets } : { dtype, shape }))(headTagOf(lease.head).head),
  }));

/** The thrown message, or null when nothing is thrown. */
async function thrown(run) {
  try {
    await run();
  } catch (error) {
    return error instanceof Error ? error.message : String(error);
  }
  return null;
}

// ---- leasedCalls --------------------------------------------------------------
//
// Call requests whose arguments hold heads. `request` names the request and
// `target` the items before Arguments: { resourceId, index } for
// InvokeFunction, { typeId, index } for StaticCall (typeId a decimal string),
// { procedure } for ProcedureCall. `form` is "list" (a positional List) or
// "map" (a TypedMap<UInt8, Dynamic> keyed by argument index); `arguments` is
// [{ index, value }] in byte order. `leases` is the Leases item, [] for Null.

const leasedCalls = [];

function referenceCallTarget(request, target) {
  if (request === "InvokeFunction") return concat(unsigned(BigInt(target.resourceId)), unsigned(BigInt(target.index)));
  if (request === "StaticCall") return concat(unsigned(BigInt(target.typeId)), unsigned(BigInt(target.index)));
  return tdu(STRING, [...Buffer.from(target.procedure, "utf8")]);
}
function libCallTarget(request, target) {
  if (request === "InvokeFunction") return [uint32(target.resourceId), u16(target.index)];
  if (request === "StaticCall") return [u64(BigInt(target.typeId)), u16(target.index)];
  return [target.procedure];
}

/** Reference Arguments: items of one type in a row are continuations, in a list and in the value block of a map. */
function referenceArguments(form, args) {
  const values = args.map(({ value }) => value);
  if (form === "list") return tdu(LIST, referenceItems(values));
  return tdu(
    TYPED,
    concat(
      [MAP_DESCRIPTOR, UINT8_TRU, DYNAMIC_TRU],
      // UInt8 keys are each a UInt8 TDU, as in any TypedList<UInt8>.
      tdu(TYPE_OF_TARGET, concat(...args.map(({ index }) => unsigned(BigInt(index))))),
      tdu(TYPE_OF_TARGET, referenceItems(values)),
    ),
  );
}

function referenceCall(request, callbackId, target, form, args, leases, argumentBytes = null) {
  return referenceRequest(
    CODES.request[request],
    callbackId,
    tdu(LIST, concat(referenceCallTarget(request, target), argumentBytes ?? referenceArguments(form, args), referenceLeases(leases))),
  );
}

function libCall(request, callbackId, target, form, args, opened) {
  const values = form === "list" ? args.map(({ value }) => libArgument(value)) : new Map(args.map(({ index, value }) => [index, libArgument(value)]));
  const composed = composeCallRequest(libCallTarget(request, target), values, {
    warehouse: LEASE_WAREHOUSE,
    senderParity: opened ? 0 : 1,
  });
  return { packet: EpPacket.composeRequest(EpPacketRequest[request], callbackId, composed.value), leases: composed.leases };
}

async function addLeasedCall(name, { request = "InvokeFunction", callbackId = 5, opened = true, target, form = "list", args, argumentBytes = null }) {
  if (form === "list" && args.some(({ index }, at) => index !== at)) throw new Error(`leasedCalls/${name}: a list is positional.`);
  const receiverParity = opened ? 1 : 0;
  const heads = args.flatMap(({ index, value }) => headsOf(value, index, receiverParity));
  const leases = heads.map((head) => head.leaseId);

  const reference = referenceCall(request, callbackId, target, form, args, leases, argumentBytes);
  const lib = libCall(request, callbackId, target, form, args, opened);
  const packet = agree(`leasedCalls/${name}`, reference, lib.packet);
  if (!same(lib.leases, leases)) throw new Error(`leasedCalls/${name}: the library names the leases ${lib.leases}.`);

  // The node reads it back: the target, the arguments, and each head with its id.
  const read = await readCallRequest(Uint8Array.from(reference), 5, callTargetCount(EpPacketRequest[request]), {
    senderParity: opened ? 0 : 1,
    warehouse: LEASE_WAREHOUSE,
  });
  const readArgs =
    read.form === "list"
      ? read.arguments.map((value, index) => ({ index, value: taggedArgument(value) }))
      : [...read.arguments].map(([index, value]) => ({ index, value: taggedArgument(value) }));
  if (
    read.form !== form ||
    !same(readArgs, args.map(({ index, value }) => ({ index, value: comparable(value) }))) ||
    !same(libLeases(read.leases), heads) ||
    read.target.length !== libCallTarget(request, target).length
  )
    throw new Error(`leasedCalls/${name}: does not read back.\n  ${JSON.stringify({ form: read.form, readArgs, leases: libLeases(read.leases) })}`);
  checked++;

  const values = args.map(({ value }) => value);
  // A call that names no counted record is composed and read the same with no warehouse: a
  // well-known record's lease positions come from the built-in definition.
  if (recordsUsed(values).length === 0) {
    const bare = composeCallRequest(
      libCallTarget(request, target),
      form === "list" ? args.map(({ value }) => libArgument(value)) : new Map(args.map(({ index, value }) => [index, libArgument(value)])),
      { senderParity: opened ? 0 : 1 },
    );
    if (hex(EpPacket.composeRequest(EpPacketRequest[request], callbackId, bare.value)) !== packet || !same(bare.leases, leases))
      throw new Error(`leasedCalls/${name}: composes otherwise with no warehouse.`);
    const bareRead = await readCallRequest(Uint8Array.from(reference), 5, callTargetCount(EpPacketRequest[request]), {
      senderParity: opened ? 0 : 1,
    });
    const bareArgs =
      bareRead.form === "list"
        ? bareRead.arguments.map((value, index) => ({ index, value: taggedArgument(value) }))
        : [...bareRead.arguments].map(([index, value]) => ({ index, value: taggedArgument(value) }));
    if (!same(bareArgs, readArgs) || !same(libLeases(bareRead.leases), heads))
      throw new Error(`leasedCalls/${name}: reads otherwise with no warehouse.`);
    checked++;
  }
  leasedCalls.push({
    name,
    request,
    callbackId,
    opened,
    target,
    form,
    arguments: args.map(({ index, value }) => ({ index, value: stored(value) })),
    leases,
    heads,
    records: recordsUsed(values),
    packet,
  });
  return packet;
}

const HEAD_8MIB = leaseV(2, "Float32", [2048, 1024]);
const at0 = (...values) => values.map((value, index) => ({ index, value }));
const sixFloatsTensor = tensorV("Float32", [2, 3], sixFloats);
const INVOKE_7_0 = { resourceId: 7, index: 0 };

// docs/tensor-arguments.md, "Bytes": the first example.
const DOC_CALL = "6005000000" + "4a18" + "0807" + "0800" + "4a0d" + "880b490a02" + "0008000000040000" + "8803480802";
const docCall = await addLeasedCall("doc-example", { target: INVOKE_7_0, args: at0(HEAD_8MIB) });
if (docCall !== DOC_CALL) throw new Error(`leasedCalls/doc-example: the document has ${DOC_CALL}, the rules give ${docCall}.`);
// The same call with an argument that fits: Leases is Null.
const inlineCall = await addLeasedCall("inline-argument", { target: INVOKE_7_0, args: at0(sixFloatsTensor) });
if (!inlineCall.endsWith("00")) throw new Error("leasedCalls/inline-argument: Leases is not Null.");
await addLeasedCall("map-head-at-index-1", { target: INVOKE_7_0, form: "map", args: [{ index: 1, value: HEAD_8MIB }] });
await addLeasedCall("map-inline-and-head", {
  target: INVOKE_7_0,
  form: "map",
  args: [
    { index: 0, value: textV("adam") },
    { index: 3, value: leaseV(2, "Float16", [4096, 1024]) },
  ],
});
await addLeasedCall("two-heads-inline-between", {
  target: INVOKE_7_0,
  args: at0(HEAD_8MIB, sixFloatsTensor, leaseV(4, "Int8", [8 * MIB + 1])),
});
// A head breaks a run of type continuations: the tensor after it is complete.
await addLeasedCall("continuation-broken-by-a-head", {
  target: INVOKE_7_0,
  args: at0(sixFloatsTensor, sixFloatsTensor, leaseV(2, "Float32", [2, 3]), sixFloatsTensor),
  argumentBytes: tdu(
    LIST,
    concat(
      tensorValue("Float32", [2, 3], sixFloats),
      tdu(TYPE_CONTINUATION, sixFloats),
      referenceHead("Float32", [2, 3]),
      tensorValue("Float32", [2, 3], sixFloats),
    ),
  ),
});
const twoFloats = elements("Float32", [1.5, -2]);
// The field is declared with every size fixed; the head is complete all the same, the bias is TypeOfTarget.
await addLeasedCall("record-field", {
  target: INVOKE_7_0,
  args: at0(recordV("LeasedLayer", [HEAD_8MIB, sixFloatsTensor, tensorV("Float32", [2], twoFloats), textV("dense")])),
});
await addLeasedCall("tuple-element", {
  target: INVOKE_7_0,
  args: at0(tupleV([declaredTensor("Float32", [4096, 1024]), "String"], [leaseV(2, "Float32", [4096, 1024]), textV("q")])),
});
await addLeasedCall("static-call", {
  request: "StaticCall",
  target: { typeId: "1234605616436508552", index: 3 },
  args: at0(HEAD_8MIB),
});
await addLeasedCall("procedure-call", { request: "ProcedureCall", target: { procedure: "train" }, args: at0(textV("x"), HEAD_8MIB) });
// From the side that accepted the connection: odd ids.
await addLeasedCall("from-the-accepting-side", { opened: false, callbackId: 70000, target: { resourceId: 70000, index: 300 }, args: at0(leaseV(3, "Float64", [1024, 1024])) });
await addLeasedCall("return-to-owner", { target: INVOKE_7_0, args: at0(leaseV(1, "Float32", [4096, 1024])) });
await addLeasedCall("return-to-owner-twice", {
  target: INVOKE_7_0,
  args: at0(leaseV(1, "Float32", [4096, 1024]), leaseV(1, "Float32", [4096, 1024])),
});
await addLeasedCall("own-and-returned", {
  target: INVOKE_7_0,
  args: at0(leaseV(1, "Float32", [4096, 1024]), HEAD_8MIB),
});
await addLeasedCall("far-lease-id", { target: INVOKE_7_0, args: at0(leaseV(0xfffffffe, "UInt8", [5 * MIB])) });
await addLeasedCall("no-head", { target: INVOKE_7_0, args: at0(textV("x"), sixFloatsTensor) });
await addLeasedCall("no-arguments", { target: INVOKE_7_0, args: [] });

// Three or more arguments of one type in a row: every composer chains them as continuations,
// in a list and in the value block of a map alike, and a head breaks the run. The tensors
// differ in their elements so that a reader that takes them in the wrong order is caught.
const floats2x3 = (first) => tensorV("Float32", [2, 3], elements("Float32", [0, 1, 2, 3, 4, 5].map((i) => first + i)));
const [tensorA, tensorB, tensorC, tensorD] = [10, 20, 30, 40].map(floats2x3);
const LEASE_2X3 = leaseV(2, "Float32", [2, 3]);
const continuationCalls = {
  "three-int32-lists": [int32ListV([1, 2, 3]), int32ListV([4, 5]), int32ListV([6, 63, 0])],
  "three-tensors-then-a-head": [tensorA, tensorB, tensorC, LEASE_2X3],
  "head-between-two-pairs": [tensorA, tensorB, LEASE_2X3, tensorC, tensorD],
};
for (const [name, values] of Object.entries(continuationCalls))
  for (const form of ["list", "map"])
    await addLeasedCall(`continuations-${name}${form === "map" ? "-map" : ""}`, { target: INVOKE_7_0, form, args: at0(...values) });

// docs/tensor-quantized.md, "Bytes": a QuantizedTensor argument (position 5) whose `Values` is
// a head (position 6), Tensor<Int8>[4096,4096] leased as 2, with a per-tensor scale inline. No
// record is named: the definition is built in.
const quantizedLeased = (fields) =>
  quantizedV({
    Blocks: nullV,
    Packing: uint8V(0),
    Scale: tensorV("Float32", [], elements("Float32", [0.25])),
    Width: uint32V(0),
    ZeroPoint: nullV,
    ...fields,
  });
// The 39 bytes of that record: the reference, the six fields, the head of `Values`.
const DOC_QUANTIZED_RECORD =
  "8825" + "4601ffffffffffffff" + "00" + "0800" + "8807490a00" + "0000803e" +
  "880b490402" + "00100000" + "00100000" + "0800" + "00";
const DOC_QUANTIZED_CALL = "6005000000" + "4a32" + "0807" + "0800" + "4a27" + DOC_QUANTIZED_RECORD + "8803480802";
const quantizedCall = await addLeasedCall("quantized-values-leased", {
  target: INVOKE_7_0,
  args: at0(quantizedLeased({ Values: leaseV(2, "Int8", [4096, 4096]) })),
});
if (quantizedCall !== DOC_QUANTIZED_CALL)
  throw new Error(`leasedCalls/quantized-values-leased: the document has ${DOC_QUANTIZED_CALL}, the rules give ${quantizedCall}.`);
// `Scale` may be a head too, counted in byte order with `Values`: a blocked scale
// Tensor<Float32>[4096,128] (blocks [1,32]) leased as 2, before `Values` as 4.
await addLeasedCall("quantized-scale-and-values-leased", {
  target: INVOKE_7_0,
  args: at0(
    quantizedLeased({
      Blocks: uint32ListV([1, 32]),
      Scale: leaseV(2, "Float32", [4096, 128]),
      Values: leaseV(4, "Int8", [4096, 4096]),
    }),
  ),
});

// ---- leasedReplies ------------------------------------------------------------
//
// Leased (0x3) replies: `value` is the result, `leases` the Leases item. The
// sender is the node.

const leasedReplies = [];
async function addLeasedReply(name, { callbackId = 5, opened = false, value }) {
  const receiverParity = opened ? 1 : 0;
  const heads = headsOf(value, null, receiverParity);
  const leases = heads.map((head) => head.leaseId);
  if (leases.length === 0) throw new Error(`leasedReplies/${name}: a result without a head is Completed.`);

  const reference = referenceReply(CODES.reply.Leased, callbackId, tdu(LIST, concat(referenceArgument(value), referenceLeases(leases))));
  const composed = composeLeasedReply(libArgument(value), { warehouse: LEASE_WAREHOUSE, senderParity: opened ? 0 : 1 });
  const packet = agree(`leasedReplies/${name}`, reference, EpPacket.composeReply(EpPacketReply.Leased, callbackId, composed.value));
  if (!same(composed.leases, leases)) throw new Error(`leasedReplies/${name}: the library names the leases ${composed.leases}.`);

  const read = await readLeasedReply(Uint8Array.from(reference), 5, { senderParity: opened ? 0 : 1, warehouse: LEASE_WAREHOUSE });
  if (!same(taggedArgument(read.value), comparable(value)) || !same(libLeases(read.leases), heads))
    throw new Error(`leasedReplies/${name}: does not read back.`);
  checked++;
  // A reply that names no counted record is composed and read the same with no warehouse.
  if (recordsUsed([value]).length === 0) {
    const bare = composeLeasedReply(libArgument(value), { senderParity: opened ? 0 : 1 });
    if (hex(EpPacket.composeReply(EpPacketReply.Leased, callbackId, bare.value)) !== packet || !same(bare.leases, leases))
      throw new Error(`leasedReplies/${name}: composes otherwise with no warehouse.`);
    const bareRead = await readLeasedReply(Uint8Array.from(reference), 5, { senderParity: opened ? 0 : 1 });
    if (!same(taggedArgument(bareRead.value), comparable(value)) || !same(libLeases(bareRead.leases), heads))
      throw new Error(`leasedReplies/${name}: reads otherwise with no warehouse.`);
    checked++;
  }

  leasedReplies.push({ name, callbackId, opened, value: stored(value), leases, heads, records: recordsUsed([value]), packet });
  return packet;
}

const DOC_LEASED = "a305000000" + "4a12" + "880b490a02" + "0010000000040000" + "8803480801";
const docLeased = await addLeasedReply("doc-example", { value: leaseV(1, "Float32", [4096, 1024]) });
if (docLeased !== DOC_LEASED) throw new Error(`leasedReplies/doc-example: the document has ${DOC_LEASED}, the rules give ${docLeased}.`);
await addLeasedReply("record-two-heads-one-inline", {
  value: recordV("LeasedLayer", [
    leaseV(1, "Float32", [2048, 1024]),
    leaseV(3, "Float32", [64, 4096, 8]),
    tensorV("Float32", [2], twoFloats),
    textV("dense"),
  ]),
});
await addLeasedReply("tuple", {
  value: tupleV(
    [declaredTensor("Float32", null), declaredTensor("Float32", [2, 3]), "String"],
    [leaseV(1, "Float32", [4096, 1024]), sixFloatsTensor, textV("loss")],
  ),
});
// A tuple is not a list: its elements are never continuations, so three equal inline tensors
// are each written in full, and so is the head after them.
await addLeasedReply("tuple-three-equal-inline-tensors-and-a-head", {
  value: tupleV(
    [declaredTensor("Float32", null), declaredTensor("Float32", null), declaredTensor("Float32", null), declaredTensor("Float32", null)],
    [tensorA, tensorB, tensorC, leaseV(1, "Float32", [2, 3])],
  ),
});
// The node returns the caller's own lease: the caller uses its tensor.
await addLeasedReply("return-to-owner", { value: leaseV(2, "Float32", [2048, 1024]) });
await addLeasedReply("from-the-opening-side", { opened: true, callbackId: 1, value: leaseV(2, "BFloat16", [3 * MIB]) });
// docs/tensor-quantized.md, "Bytes": the record of quantized-values-leased as the value of a
// Leased reply (position 7), its `Values` (position 8) leased as 1.
const DOC_QUANTIZED_LEASED = "a305000000" + "4a2c" + DOC_QUANTIZED_RECORD + "8803480801";
const quantizedReply = await addLeasedReply("quantized-values-leased", {
  value: quantizedLeased({ Values: leaseV(1, "Int8", [4096, 4096]) }),
});
if (quantizedReply !== DOC_QUANTIZED_LEASED)
  throw new Error(`leasedReplies/quantized-values-leased: the document has ${DOC_QUANTIZED_LEASED}, the rules give ${quantizedReply}.`);
await addLeasedReply("quantized-scale-and-values-leased", {
  value: quantizedLeased({
    Blocks: uint32ListV([1, 32]),
    Scale: leaseV(1, "Float32", [4096, 128]),
    Values: leaseV(3, "Int8", [4096, 4096]),
  }),
});

// ---- leaseReads ---------------------------------------------------------------
//
// `kind` "read": a GetLeaseRegion (`request`, a whole packet) of the region
// `offset`/`size` of a lease holding `shape`, and the Completed reply [Age,
// Value] (`reply`), Age 0, as `regionReads` has them; `whole` and `region` are
// raw little-endian elements in hex. For a lease too large to write here,
// `whole`, `region` and `reply` are null.
//
// `kind` "ended": a LeaseEnded `packet` with its `leases` and `code` (null for
// a release), sent `from` the owner or the holder.

const leaseReads = [];
async function addLeaseRead(name, { leaseId, callbackId = 9 }, element, raggedOrTensorShape, offset, size, withReply = true, offsets = null) {
  // A lease of a ragged value reads its values tensor (docs/tensor-ragged.md, "Leases").
  const shape = offsets ? raggedValuesShape(raggedOrTensorShape, offsets) : raggedOrTensorShape;
  if (!referenceFits(shape, offset, size)) throw new Error(`leaseReads/${name}: the region does not exist.`);
  const request = agree(
    `leaseReads/${name} (request)`,
    referenceRequest(
      CODES.request.GetLeaseRegion,
      callbackId,
      tdu(LIST, concat(unsigned(BigInt(leaseId)), referenceUInt32List(offset), referenceUInt32List(size, true))),
    ),
    EpPacket.composeRequest(EpPacketRequest.GetLeaseRegion, callbackId, composeLeaseRegionRequest(leaseId, offset, size)),
  );
  const asked = await readLeaseRegionRequest(Uint8Array.from(bytesOf(request)), 5);
  if (asked.leaseId !== leaseId || !same(asked.offset, offset) || !same(asked.size, size))
    throw new Error(`leaseReads/${name}: the request does not read back.`);

  let whole = null;
  let region = null;
  let reply = null;
  if (withReply) {
    const width = ELEMENTS[element][1];
    const wholeData = elements(element, distinct(element, product(shape)));
    const positions = referencePositions(shape, offset, size);
    const regionData = new Uint8Array(positions.length * width);
    positions.forEach((position, at) => regionData.set(wholeData.subarray(position * width, (position + 1) * width), at * width));
    reply = agree(
      `leaseReads/${name} (reply)`,
      referenceReply(CODES.reply.Completed, callbackId, tdu(LIST, concat(unsigned(0n), tensorValue(element, size, regionData)))),
      EpPacket.composeReply(
        EpPacketReply.Completed,
        callbackId,
        composeRegionReply(0, libTensor(element, shape, wholeData).copyRegion(offset, size)),
      ),
    );
    const answered = readRegionReply(Codec.parse(Uint8Array.from(bytesOf(reply)), 5));
    if (answered.age !== 0n || !same(taggedValue(answered.value), tensorV(element, size, regionData)))
      throw new Error(`leaseReads/${name}: the reply does not read back.`);
    whole = hex(wholeData);
    region = hex(regionData);
  }
  checked++;
  leaseReads.push({
    name,
    kind: "read",
    leaseId,
    callbackId,
    dtype: DTYPES[element],
    shape: raggedOrTensorShape,
    ...(offsets ? { offsets } : {}),
    whole,
    offset,
    size,
    region,
    request,
    reply,
  });
  return { request, reply };
}

async function addLeaseEnded(name, from, leases, code) {
  const packet = agree(
    `leaseReads/${name}`,
    referenceNotification(CODES.notification.LeaseEnded, tdu(LIST, concat(referenceUInt32List(leases), code === null ? [0x00] : unsigned(BigInt(code))))),
    EpPacket.composeNotification(EpPacketNotification.LeaseEnded, composeLeaseEnded(leases, code)),
  );
  const read = await readLeaseEnded(Uint8Array.from(bytesOf(packet)), 1);
  if (!same(read, { leases, code })) throw new Error(`leaseReads/${name}: does not read back.`);
  checked++;
  leaseReads.push({ name, kind: "ended", from, leases, code, packet });
  return packet;
}

// docs/tensor-arguments.md, "Bytes": the read of a small lease and its end.
const DOC_READ = "67090000004a0c0801880448080000c8020203";
const DOC_REPLY = "a0090000004a2708008823490a020200000003000000";
const docRead = await addLeaseRead("doc-float32-whole", { leaseId: 1 }, "Float32", [2, 3], [0, 0], [2, 3]);
if (docRead.request !== DOC_READ) throw new Error(`leaseReads/doc-float32-whole: the document has ${DOC_READ}, the rules give ${docRead.request}.`);
if (!docRead.reply.startsWith(DOC_REPLY) || docRead.reply.length !== DOC_REPLY.length + 48)
  throw new Error(`leaseReads/doc-float32-whole: the document's reply starts ${DOC_REPLY}, the rules give ${docRead.reply}.`);
// The reply of a lease read is the reply of a property read at age 0.
const propertyRead = regionReads.find((entry) => entry.name === "float32-whole");
if (propertyRead.age !== "0" || docRead.reply.slice(10) !== propertyRead.reply)
  throw new Error("leaseReads/doc-float32-whole: the reply is not the float32-whole reply of regionReads.");
const DOC_FIRST_CHUNK = "6709000000" + "4a0f" + "0801" + "880448080000" + "c805850001" + "0004";
const docChunk = await addLeaseRead("doc-first-chunk", { leaseId: 1 }, "Float32", [4096, 1024], [0, 0], [256, 1024], false);
if (docChunk.request !== DOC_FIRST_CHUNK)
  throw new Error(`leaseReads/doc-first-chunk: the document has ${DOC_FIRST_CHUNK}, the rules give ${docChunk.request}.`);
await addLeaseRead("float32-interior", { leaseId: 3, callbackId: 10 }, "Float32", [4, 5], [1, 1], [2, 3]);
await addLeaseRead("float32-one-element", { leaseId: 2, callbackId: 11 }, "Float32", [4, 5], [3, 4], [1, 1]);
await addLeaseRead("uint8-far-rows", { leaseId: 0x80000001, callbackId: 70000 }, "UInt8", [300, 2], [200, 0], [100, 2]);
await addLeaseRead("int16-rank0", { leaseId: 5 }, "Int16", [], [], []);
await addLeaseRead("float16-3x4-interior", { leaseId: 7 }, "Float16", [3, 4], [1, 1], [2, 2]);
await addLeaseRead("bfloat16-3x4-interior", { leaseId: 9 }, "BFloat16", [3, 4], [1, 1], [2, 2]);
await addLeaseRead("float8e4m3-3x4-interior", { leaseId: 11 }, "Float8E4M3", [3, 4], [1, 1], [2, 2]);
await addLeaseRead("float8e5m2-3x4-interior", { leaseId: 12 }, "Float8E5M2", [3, 4], [1, 1], [2, 2]);
await addLeaseRead("float64-rank3", { leaseId: 4 }, "Float64", [3, 4, 5], [1, 1, 1], [1, 2, 3]);

const DOC_ENDED_RELEASE = "2c4a06880348080100";
const DOC_ENDED_TIMEOUT = "2c4a078803480801" + "0825";
if ((await addLeaseEnded("doc-released-by-the-holder", "holder", [1], null)) !== DOC_ENDED_RELEASE)
  throw new Error("leaseReads/doc-released-by-the-holder: the document disagrees.");
if ((await addLeaseEnded("doc-ended-by-the-owner", "owner", [1], CODES.exception.Timeout)) !== DOC_ENDED_TIMEOUT)
  throw new Error("leaseReads/doc-ended-by-the-owner: the document disagrees.");
await addLeaseEnded("several-released", "holder", [1, 3, 5], null);
await addLeaseEnded("several-ended", "owner", [2, 4, 300], CODES.exception.Timeout);
// A code this library does not know is kept as its number.
await addLeaseEnded("unknown-code", "owner", [1], 999);
await addLeaseEnded("far-ids", "holder", [0x80000001, 0xfffffffe], null);

// ---- leaseChoices -------------------------------------------------------------
//
// docs/tensor-arguments.md, "Sender: head or inline", rules 1 to 3. `limits`
// are the peer's MaximumAllocationSize and MaximumPacketSize, the sender's
// InlineTensorLimit (0 for none of them) and the bytes of tensor elements the
// message holds inline besides these tensors (`alreadyInline`). `byteLengths`
// are the bytes of the elements of each tensor in byte order, and `leased`
// says which of them are leased.

/** Reference choice, by the rules of the document. */
function referenceChoice(byteLengths, limits) {
  const leased = byteLengths.map(
    (bytes) =>
      bytes > 0 &&
      ((limits.maximumAllocationSize > 0 && bytes > limits.maximumAllocationSize) ||
        (limits.inlineTensorLimit > 0 && bytes > limits.inlineTensorLimit)),
  );
  const inlineTotal = () => byteLengths.reduce((sum, bytes, at) => (leased[at] ? sum : sum + bytes), limits.alreadyInline);
  if (limits.maximumPacketSize > 0)
    while (inlineTotal() > Math.floor(limits.maximumPacketSize / 2)) {
      let largest = -1;
      byteLengths.forEach((bytes, at) => {
        if (!leased[at] && bytes > 0 && (largest < 0 || bytes > byteLengths[largest])) largest = at;
      });
      if (largest < 0) break;
      leased[largest] = true;
    }
  return leased;
}

const leaseChoices = [];
function addLeaseChoice(name, [maximumAllocationSize, maximumPacketSize, inlineTensorLimit, alreadyInline = 0], byteLengths) {
  const limits = { maximumAllocationSize, maximumPacketSize, inlineTensorLimit, alreadyInline };
  const leased = referenceChoice(byteLengths, limits);
  const chosen = chooseLeases(byteLengths, limits);
  if (!same(chosen, leased)) throw new Error(`leaseChoices/${name}: the library leases ${JSON.stringify(chosen)}.`);
  checked++;
  leaseChoices.push({ name, limits, byteLengths, leased });
}

const DEFAULTS = [4 * MIB, 8 * MIB, 0];
addLeaseChoice("default-limits-8mib-argument", DEFAULTS, [8 * MIB]);
addLeaseChoice("default-limits-small-arguments", DEFAULTS, [24, 1000, 4096]);
addLeaseChoice("default-limits-at-the-allocation-limit", DEFAULTS, [4 * MIB]);
addLeaseChoice("default-limits-one-byte-above", DEFAULTS, [4 * MIB + 1]);
addLeaseChoice("default-limits-two-of-3mib", DEFAULTS, [3 * MIB, 3 * MIB]);
addLeaseChoice("default-limits-16mib-result", DEFAULTS, [16 * MIB]);
addLeaseChoice("above-the-inline-limit", [0, 0, 1000], [24, 1001, 1000]);
addLeaseChoice("half-a-packet-largest-first", [0, 1000, 0], [300, 400, 200]);
addLeaseChoice("half-a-packet-two-leased", [0, 1000, 0], [300, 300, 300]);
addLeaseChoice("equal-largest-earlier-first", [0, 1000, 0], [250, 260, 260]);
addLeaseChoice("exactly-half-a-packet", [0, 1000, 0], [250, 250]);
addLeaseChoice("no-elements-never-leased", [0, 0, 1], [0, 5, 0]);
addLeaseChoice("already-inline-counts", [0, 1000, 0, 450], [100]);
addLeaseChoice("already-inline-above-half", [0, 1000, 0, 600], [10, 20]);
addLeaseChoice("rules-together", [4096, 10000, 2048], [5000, 3000, 2049, 2048, 2000, 1000]);
addLeaseChoice("no-limits", [0, 0, 0], [2 ** 31, 24]);
addLeaseChoice("no-tensors", DEFAULTS, []);

// ---- leaseRejects -------------------------------------------------------------
//
// Messages a receiver refuses. `message` names the message: a request is
// answered with the Management error ParseError, a reply fails its request
// with ParseError, a notification is dropped; the connection stays open.
// `answers` names the request a reply answers. `opened` says whether the
// sender opened the connection. `error` is the message the refusal carries
// when the document gives it, null where the general parser refuses the value
// (the text is each library's own).

const leaseRejects = [];
async function addLeaseReject(name, { message, answers = null, opened = true, packet, error = null, reason }) {
  const data = Uint8Array.from(packet);
  const senderParity = opened ? 0 : 1;
  let refusal;
  if (message in CODES.request) {
    refusal = await thrown(() =>
      readCallRequest(data, 5, callTargetCount(EpPacketRequest[message]), { senderParity, warehouse: LEASE_WAREHOUSE }),
    );
  } else if (message === "Leased") {
    refusal = await thrown(() => readLeasedReply(data, 5, { senderParity, warehouse: LEASE_WAREHOUSE }));
    // A Leased reply to a request that is no call is refused for that alone.
    if (refusal === null && !isLeasedAnswerable(EpPacketRequest[answers])) refusal = "";
  } else {
    const at = message in CODES.notification ? 1 : 5;
    refusal = await thrown(() => Codec.parseAsync(data, at, LEASE_WAREHOUSE, undefined, null));
  }
  if (refusal === null) throw new Error(`leaseRejects/${name}: the library accepted it.`);
  if (error !== null && refusal !== error) throw new Error(`leaseRejects/${name}: the library says "${refusal}", not "${error}".`);
  checked++;
  leaseRejects.push({ name, message, answers, opened, packet: hex(data), error, reason });
}

const call = (args, leases, { request = "InvokeFunction", target = INVOKE_7_0 } = {}) =>
  referenceRequest(CODES.request[request], 5, tdu(LIST, concat(referenceCallTarget(request, target), args, leases)));
const listOf = (...items) => tdu(LIST, concat(...items));

// Formerly headRejects/as-an-argument: the same bytes with the Leases item, Null.
await addLeaseReject("head-with-leases-null", {
  message: "InvokeFunction",
  packet: call(listOf(HEAD_2X3), [0x00]),
  error: LeaseErrors.leasesNull(1),
  reason: "A head in Arguments beside Leases Null.",
});
await addLeaseReject("more-ids-than-heads", {
  message: "InvokeFunction",
  packet: call(listOf(HEAD_2X3), referenceLeases([2, 4])),
  error: LeaseErrors.leasesCount(2, 1),
  reason: "Leases names two ids for one head.",
});
await addLeaseReject("fewer-ids-than-heads", {
  message: "InvokeFunction",
  packet: call(listOf(HEAD_2X3, HEAD_2X3), referenceLeases([2])),
  error: LeaseErrors.leasesCount(1, 2),
  reason: "Leases names one id for two heads.",
});
await addLeaseReject("ids-without-a-head", {
  message: "InvokeFunction",
  packet: call(listOf(tensorValue("Float32", [2, 3], sixFloats)), referenceLeases([2])),
  error: LeaseErrors.leasesCount(1, 0),
  reason: "Leases names an id and Arguments has no head.",
});
await addLeaseReject("empty-leases-without-a-head", {
  message: "InvokeFunction",
  packet: call(listOf(tdu(STRING, [0x78])), referenceUInt32List([])),
  error: LeaseErrors.leasesEmpty,
  reason: "Leases is an empty list; it is Null when there is no head.",
});
await addLeaseReject("repeated-id-of-the-sender", {
  message: "InvokeFunction",
  packet: call(listOf(HEAD_2X3, HEAD_2X3), referenceLeases([2, 2])),
  error: LeaseErrors.leaseRepeated(2),
  reason: "The sender names its own lease 2 twice.",
});
await addLeaseReject("repeated-id-of-the-sender-that-accepted", {
  message: "InvokeFunction",
  opened: false,
  packet: call(listOf(HEAD_2X3, HEAD_2X3), referenceLeases([3, 3])),
  error: LeaseErrors.leaseRepeated(3),
  reason: "The sender that accepted the connection names its own lease 3 twice.",
});
await addLeaseReject("id-zero", {
  message: "InvokeFunction",
  packet: call(listOf(HEAD_2X3), referenceLeases([0])),
  error: LeaseErrors.leaseZero,
  reason: "0 is no lease id.",
});
await addLeaseReject("leases-a-list", {
  message: "InvokeFunction",
  packet: call(listOf(HEAD_2X3), listOf(unsigned(2n))),
  error: LeaseErrors.leasesType,
  reason: "Leases is a List, not a TypedList<UInt32>.",
});
await addLeaseReject("leases-of-uint16", {
  message: "InvokeFunction",
  packet: call(listOf(HEAD_2X3), tdu(TYPED, concat([LIST_DESCRIPTOR, 0x06], [0x02]))),
  error: LeaseErrors.leasesType,
  reason: "Leases is a TypedList<UInt16>.",
});
await addLeaseReject("leases-missing", {
  message: "InvokeFunction",
  packet: referenceRequest(CODES.request.InvokeFunction, 5, listOf(unsigned(7n), unsigned(0n), listOf(HEAD_2X3))),
  error: LeaseErrors.callItems(3, 4),
  reason: "The request has no Leases item.",
});
await addLeaseReject("head-as-the-bare-arguments", {
  message: "InvokeFunction",
  packet: call(HEAD_2X3, referenceLeases([2])),
  error: LeaseErrors.arguments,
  reason: "Arguments is a head, not a list or an indexed map.",
});
await addLeaseReject("arguments-a-bare-value", {
  message: "InvokeFunction",
  packet: call(tdu(STRING, [0x78]), [0x00]),
  error: LeaseErrors.arguments,
  reason: "Arguments is a String.",
});
await addLeaseReject("arguments-map-twice-the-same-index", {
  message: "InvokeFunction",
  packet: call(
    tdu(
      TYPED,
      concat([MAP_DESCRIPTOR, UINT8_TRU, DYNAMIC_TRU], tdu(TYPE_OF_TARGET, concat(unsigned(1n), unsigned(1n))), tdu(TYPE_OF_TARGET, concat(HEAD_2X3, tdu(STRING, [0x78])))),
    ),
    referenceLeases([2]),
  ),
  error: LeaseErrors.argumentRepeated(1),
  reason: "The indexed map names argument 1 twice.",
});
await addLeaseReject("head-in-a-list-in-an-argument", {
  message: "InvokeFunction",
  packet: call(listOf(listOf(HEAD_2X3)), referenceLeases([2])),
  reason: "A head as an item of a list that is an argument.",
});
await addLeaseReject("head-in-a-map-in-an-argument", {
  message: "InvokeFunction",
  packet: call(
    listOf(tdu(TYPED, concat([MAP_DESCRIPTOR, UINT8_TRU, DYNAMIC_TRU], tdu(TYPE_OF_TARGET, unsigned(0n)), tdu(TYPE_OF_TARGET, HEAD_2X3)))),
    referenceLeases([2]),
  ),
  reason: "A head as a value of a TypedMap<UInt8, Dynamic> that is an argument.",
});
const innerLayer = tdu(
  TYPED,
  concat([LOCAL_TYPE8, RECORDS.LeasedLayer.id], referenceHead("Float32", [2048, 1024]), tensorValue("Float32", [2, 3], sixFloats), tdu(TYPE_OF_TARGET, twoFloats), tdu(STRING, [0x78])),
);
await addLeaseReject("head-two-records-deep", {
  message: "InvokeFunction",
  packet: call(listOf(tdu(TYPED, concat([LOCAL_TYPE8, RECORDS.LeasedOuter.id], innerLayer, tdu(STRING, [0x31])))), referenceLeases([2])),
  reason: "A head as a field of a record that is a field of the argument.",
});
await addLeaseReject("head-as-type-of-target", {
  message: "InvokeFunction",
  packet: call(
    listOf(
      tdu(
        TYPED,
        concat([LOCAL_TYPE8, RECORDS.LeasedLayer.id], [TYPE_OF_TARGET], tensorValue("Float32", [2, 3], sixFloats), tdu(TYPE_OF_TARGET, twoFloats), tdu(STRING, [0x78])),
      ),
    ),
    referenceLeases([2]),
  ),
  reason: "The field declared Tensor<Float32>[2048,1024] is TypeOfTarget without content: a tensor without its elements, not a head.",
});
await addLeaseReject("head-as-a-continuation-in-a-tuple", {
  message: "InvokeFunction",
  packet: call(
    listOf(
      tdu(
        TYPED,
        concat(
          [TUPLE_TRU[2]],
          referenceDeclared(declaredTensor("Float32", null)),
          referenceDeclared(declaredTensor("Float32", null)),
          tensorValue("Float32", [2, 3], sixFloats),
          [TYPE_CONTINUATION],
        ),
      ),
    ),
    referenceLeases([2]),
  ),
  reason: "The second element continues the type of the first and has no content: not a head.",
});
await addLeaseReject("head-in-a-static-call-with-leases-null", {
  message: "StaticCall",
  packet: call(listOf(HEAD_2X3), [0x00], { request: "StaticCall", target: { typeId: "1234605616436508552", index: 3 } }),
  error: LeaseErrors.leasesNull(1),
  reason: "A head in the Arguments of a StaticCall beside Leases Null.",
});
await addLeaseReject("head-in-a-procedure-call-with-leases-null", {
  message: "ProcedureCall",
  packet: call(listOf(HEAD_2X3, HEAD_2X3), [0x00], { request: "ProcedureCall", target: { procedure: "train" } }),
  error: LeaseErrors.leasesNull(2),
  reason: "Two heads in the Arguments of a ProcedureCall beside Leases Null.",
});
await addLeaseReject("head-in-completed", {
  message: "Completed",
  answers: "InvokeFunction",
  opened: false,
  packet: referenceReply(CODES.reply.Completed, 5, HEAD_2X3),
  reason: "A head as the value of Completed.",
});
await addLeaseReject("head-in-chunk", {
  message: "Chunk",
  answers: "InvokeFunction",
  opened: false,
  packet: referenceReply(CODES.reply.Chunk, 5, HEAD_2X3),
  reason: "A head as a Chunk of a stream.",
});
await addLeaseReject("head-in-event-occurred", {
  message: "EventOccurred",
  opened: false,
  packet: referenceNotification(CODES.notification.EventOccurred, listOf(notificationStart, unsigned(0n), HEAD_2X3)),
  reason: "A head as the value of an event.",
});
await addLeaseReject("head-as-a-lease-region", {
  message: "Completed",
  answers: "GetLeaseRegion",
  opened: false,
  packet: referenceReply(CODES.reply.Completed, 9, listOf(unsigned(0n), HEAD_2X3)),
  reason: "A head as the Value of the reply to GetLeaseRegion.",
});
await addLeaseReject("head-as-a-property-region", {
  message: "Completed",
  answers: "GetPropertyRegion",
  opened: false,
  packet: referenceReply(CODES.reply.Completed, 9, listOf(unsigned(12n), HEAD_2X3)),
  reason: "A head as the Value of the reply to GetPropertyRegion.",
});
await addLeaseReject("leased-without-a-head", {
  message: "Leased",
  answers: "InvokeFunction",
  opened: false,
  packet: referenceReply(CODES.reply.Leased, 5, listOf(tensorValue("Float32", [2, 3], sixFloats), [0x00])),
  error: LeaseErrors.noHead,
  reason: "A Leased reply whose value has no head.",
});
await addLeaseReject("leased-without-a-head-with-ids", {
  message: "Leased",
  answers: "InvokeFunction",
  opened: false,
  packet: referenceReply(CODES.reply.Leased, 5, listOf(tensorValue("Float32", [2, 3], sixFloats), referenceLeases([1]))),
  error: LeaseErrors.noHead,
  reason: "A Leased reply whose value has no head, with an id.",
});
await addLeaseReject("leased-head-with-leases-null", {
  message: "Leased",
  answers: "InvokeFunction",
  opened: false,
  packet: referenceReply(CODES.reply.Leased, 5, listOf(HEAD_2X3, [0x00])),
  error: LeaseErrors.leasesNull(1),
  reason: "A Leased reply with a head beside Leases Null.",
});
await addLeaseReject("leased-head-in-a-list", {
  message: "Leased",
  answers: "InvokeFunction",
  opened: false,
  packet: referenceReply(CODES.reply.Leased, 5, listOf(listOf(HEAD_2X3), referenceLeases([1]))),
  reason: "A head as an item of a list that is the value of a Leased reply.",
});
await addLeaseReject("leased-answering-a-property-read", {
  message: "Leased",
  answers: "GetPropertyRegion",
  opened: false,
  packet: referenceReply(CODES.reply.Leased, 9, listOf(HEAD_2X3, referenceLeases([1]))),
  reason: "Leased answers only a call request of a function that does not stream.",
});

// ---- leaseScripts -------------------------------------------------------------
//
// What one side does with the packets it receives. `side` is the role of the
// side under test: "owner" (it owns the leases in `leases`, results of an
// earlier call, each holding `dtype`/`shape` with the elements `distinct`
// gives, as in regionReads), "caller" or "node". `opened` says whether that
// side opened the connection. `limits` are its own MaximumAllocationSize and
// MaximumPacketSize (0: none). `steps` are the packets in order, each
// `from` "peer" (received) or "self" (sent by the side under test, as its
// behaviour requires). `expect` is the outcome of the last step:
//
//   { kind: "error", on, errorType, code, message }  an error: `on` "reply"
//        when the side answers the last packet with it, "call" when it ends
//        the call of the script (callback id 5): a node answers that call
//        with it, a caller fails it with it. errorType "Management"
//        (PermissionError) or "Exception" (ExecutionError); message null
//        where the document gives none
//   { kind: "reply", packet }                    the side answers with these bytes
//   { kind: "ownTensor", leaseId }               the call's result is the
//        side's own tensor of that lease, and nothing is read
//   { kind: "ignored" }                          nothing is sent, nothing fails

const leaseScripts = [];
function addLeaseScript(name, { side, opened, leases = [], limits = { maximumAllocationSize: 0, maximumPacketSize: 0 }, steps, expect }) {
  leaseScripts.push({
    name,
    side,
    opened,
    leases: leases.map(({ leaseId, element, shape, offsets }) => ({
      leaseId,
      dtype: DTYPES[element],
      shape,
      ...(offsets ? { offsets } : {}),
    })),
    limits,
    steps,
    expect,
  });
}

const LEASE_1 = { leaseId: 1, element: "Float32", shape: [2, 3] };
const readPacket = (leaseId, offset, size, callbackId = 9) =>
  agree(
    "leaseScripts (GetLeaseRegion)",
    referenceRequest(
      CODES.request.GetLeaseRegion,
      callbackId,
      tdu(LIST, concat(unsigned(BigInt(leaseId)), referenceUInt32List(offset), referenceUInt32List(size, true))),
    ),
    EpPacket.composeRequest(EpPacketRequest.GetLeaseRegion, callbackId, composeLeaseRegionRequest(leaseId, offset, size)),
  );
const endedPacket = (ids, code) =>
  agree(
    "leaseScripts (LeaseEnded)",
    referenceNotification(CODES.notification.LeaseEnded, tdu(LIST, concat(referenceUInt32List(ids), code === null ? [0x00] : unsigned(BigInt(code))))),
    EpPacket.composeNotification(EpPacketNotification.LeaseEnded, composeLeaseEnded(ids, code)),
  );
const callPacket = (args, opened = true, callbackId = 5) =>
  agree(
    "leaseScripts (InvokeFunction)",
    referenceCall("InvokeFunction", callbackId, INVOKE_7_0, "list", at0(...args), args.flatMap((value) => headsOf(value, 0, 0).map((head) => head.leaseId))),
    libCall("InvokeFunction", callbackId, INVOKE_7_0, "list", at0(...args), opened).packet,
  );
const notHeld = (leaseId) => ({
  kind: "error",
  errorType: "Management",
  code: CODES.exception.LeaseNotFound,
  message: LeaseErrors.leaseNotFound(leaseId),
});
const transferFailed = { kind: "error", errorType: "Management", code: CODES.exception.TransferFailed, message: null };
const wholeOf = (element, shape) => elements(element, distinct(element, product(shape)));

addLeaseScript("read-after-lease-ended", {
  side: "owner",
  opened: false,
  leases: [LEASE_1],
  steps: [
    { from: "peer", packet: endedPacket([1], null) },
    { from: "peer", packet: readPacket(1, [0, 0], [2, 3]) },
  ],
  expect: { ...notHeld(1), on: "reply" },
});
addLeaseScript("read-of-an-id-of-the-readers-parity", {
  side: "owner",
  opened: false,
  leases: [LEASE_1],
  steps: [{ from: "peer", packet: readPacket(2, [0, 0], [2, 3]) }],
  expect: { ...notHeld(2), on: "reply" },
});
addLeaseScript("read-of-lease-zero", {
  side: "owner",
  opened: false,
  leases: [LEASE_1],
  steps: [{ from: "peer", packet: readPacket(0, [0, 0], [2, 3]) }],
  expect: { ...notHeld(0), on: "reply" },
});
addLeaseScript("region-outside-the-shape", {
  side: "owner",
  opened: false,
  leases: [LEASE_1],
  steps: [{ from: "peer", packet: readPacket(1, [1, 0], [1, 4]) }],
  expect: {
    kind: "error",
    on: "reply",
    errorType: "Exception",
    code: CODES.exception.RuntimeException,
    message: LeaseErrors.leaseRegion(1, new TensorHead(TruIdentifier.Float32, [2, 3]), [1, 0], [1, 4]),
  },
});
if (leaseScripts.at(-1).expect.message !== "Lease 1 is Tensor<Float32>[2,3] and has no region of size [1,4] at offset [1,0].")
  throw new Error("leaseScripts/region-outside-the-shape: the message is not the document's.");
// An argument lease ends with the call's ending reply.
addLeaseScript("read-after-the-ending-reply", {
  side: "caller",
  opened: true,
  steps: [
    { from: "self", packet: callPacket([leaseV(2, "Float32", [2, 3])]) },
    { from: "peer", packet: agree("leaseScripts (Completed)", referenceReply(CODES.reply.Completed, 5, [0x00]), EpPacket.composeReply(EpPacketReply.Completed, 5, Codec.compose(null))) },
    { from: "peer", packet: readPacket(2, [0, 0], [2, 3]) },
  ],
  expect: { ...notHeld(2), on: "reply" },
});
const loadStart = [
  { from: "peer", packet: callPacket([leaseV(2, "Float32", [2, 3])]) },
  { from: "self", packet: readPacket(2, [0, 0], [2, 3], 1) },
];
addLeaseScript("lease-ended-by-the-owner-during-a-load", {
  side: "node",
  opened: false,
  steps: [...loadStart, { from: "peer", packet: endedPacket([2], null) }],
  expect: { ...transferFailed, on: "call" },
});
addLeaseScript("lease-read-with-an-age-other-than-0", {
  side: "node",
  opened: false,
  steps: [
    ...loadStart,
    {
      from: "peer",
      packet: agree(
        "leaseScripts (region reply)",
        referenceReply(CODES.reply.Completed, 1, tdu(LIST, concat(unsigned(1n), tensorValue("Float32", [2, 3], wholeOf("Float32", [2, 3]))))),
        EpPacket.composeReply(EpPacketReply.Completed, 1, composeRegionReply(1, libTensor("Float32", [2, 3], wholeOf("Float32", [2, 3])))),
      ),
    },
  ],
  expect: { ...transferFailed, on: "call" },
});
addLeaseScript("unknown-return-to-owner", {
  side: "node",
  opened: false,
  steps: [{ from: "peer", packet: callPacket([leaseV(3, "Float32", [2, 3])]) }],
  expect: { ...transferFailed, on: "call" },
});
addLeaseScript("leased-returns-an-argument-lease", {
  side: "caller",
  opened: true,
  steps: [
    { from: "self", packet: callPacket([leaseV(2, "Float32", [2, 3])]) },
    {
      from: "peer",
      packet: agree(
        "leaseScripts (Leased)",
        referenceReply(CODES.reply.Leased, 5, tdu(LIST, concat(referenceHead("Float32", [2, 3]), referenceLeases([2])))),
        EpPacket.composeReply(EpPacketReply.Leased, 5, composeLeasedReply(new LeaseRef(2, new TensorHead(TruIdentifier.Float32, [2, 3]))).value),
      ),
    },
  ],
  expect: { kind: "ownTensor", leaseId: 2 },
});
addLeaseScript("region-above-the-owners-bound", {
  side: "owner",
  opened: false,
  leases: [LEASE_1],
  limits: { maximumAllocationSize: 16, maximumPacketSize: 0 },
  steps: [{ from: "peer", packet: readPacket(1, [0, 0], [2, 3]) }],
  expect: { kind: "error", on: "reply", errorType: "Exception", code: CODES.exception.ParserLimitExceeded, message: null },
});
addLeaseScript("region-above-half-the-owners-packet", {
  side: "owner",
  opened: false,
  leases: [LEASE_1],
  limits: { maximumAllocationSize: 0, maximumPacketSize: 40 },
  steps: [{ from: "peer", packet: readPacket(1, [0, 0], [2, 3]) }],
  expect: { kind: "error", on: "reply", errorType: "Exception", code: CODES.exception.ParserLimitExceeded, message: null },
});
addLeaseScript("lease-ended-for-an-unknown-id", {
  side: "owner",
  opened: false,
  leases: [LEASE_1],
  steps: [{ from: "peer", packet: endedPacket([7], null) }],
  expect: { kind: "ignored" },
});
addLeaseScript("read-after-an-unknown-id-ended", {
  side: "owner",
  opened: false,
  leases: [LEASE_1],
  steps: [
    { from: "peer", packet: endedPacket([7], null) },
    { from: "peer", packet: readPacket(1, [0, 0], [2, 3]) },
  ],
  expect: { kind: "reply", packet: docRead.reply },
});
addLeaseScript("read-of-a-lease", {
  side: "owner",
  opened: false,
  leases: [{ leaseId: 3, element: "Float32", shape: [4, 5] }],
  steps: [{ from: "peer", packet: readPacket(3, [1, 1], [2, 3], 10) }],
  expect: { kind: "reply", packet: leaseReads.find((entry) => entry.name === "float32-interior").reply },
});

// ---- callDeadlines (docs/call-deadline.md) ----------------------------------------
//
// Call requests with a fifth item (the fourth of a ProcedureCall), the Deadline. `request`,
// `callbackId`, `target`, `arguments` (always a positional List) and `leases` are as in
// leasedCalls, and the sender opened the connection. `deadline` is what a node reads: the
// milliseconds, or null for none. `composed` says whether a sender composes these bytes for
// `deadline`; the others are only read. `error` is the message of the ParseError that answers
// the request, null when it is accepted; `deadline` is then null.

const callDeadlines = [];
async function addCallDeadline(name, { request = "InvokeFunction", target = INVOKE_7_0, args = [{ text: "x" }], item, deadline = null, composed = false, error = null }) {
  const callbackId = 5;
  const tagged = args.map((value, index) => ({ index, value }));
  const heads = tagged.flatMap(({ index, value }) => headsOf(value, index, 1));
  const leases = heads.map((head) => head.leaseId);
  const reference = referenceRequest(
    CODES.request[request],
    callbackId,
    tdu(LIST, concat(referenceCallTarget(request, target), referenceArguments("list", tagged), referenceLeases(leases), item)),
  );
  const packet = hex(reference);
  const compose = (milliseconds) =>
    composeCallRequest(libCallTarget(request, target), args.map(libArgument), {
      warehouse: LEASE_WAREHOUSE,
      senderParity: 0,
      deadline: milliseconds,
    }).value;
  const libPacket = error === null ? hex(EpPacket.composeRequest(EpPacketRequest[request], callbackId, compose(deadline))) : null;
  if ((libPacket === packet) !== composed) throw new Error(`callDeadlines/${name}: the library composes ${libPacket}.`);

  const read = () =>
    readCallRequest(Uint8Array.from(reference), 5, callTargetCount(EpPacketRequest[request]), {
      senderParity: 0,
      warehouse: LEASE_WAREHOUSE,
    });
  if (error !== null) {
    const refusal = await thrown(read);
    if (refusal !== error) throw new Error(`callDeadlines/${name}: the library says ${JSON.stringify(refusal)}.`);
  } else {
    const result = await read();
    if (result.deadline !== deadline || !same(libLeases(result.leases), heads))
      throw new Error(`callDeadlines/${name}: the library reads ${result.deadline}.`);
  }
  checked++;
  callDeadlines.push({ name, request, callbackId, target, arguments: tagged, leases, deadline, composed, error, packet });
}

for (const [short, request, target] of [
  ["invoke", "InvokeFunction", INVOKE_7_0],
  ["static", "StaticCall", { typeId: "1311768467463790320", index: 3 }],
  ["procedure", "ProcedureCall", { procedure: "Esiur.Sum" }],
])
  for (const deadline of [0, 250, 70_000, 2_147_483_647])
    await addCallDeadline(`${short}-${deadline}`, { request, target, item: unsigned(BigInt(deadline)), deadline, composed: true });
await addCallDeadline("invoke-after-leases", {
  args: [{ lease: 2, head: { dtype: "float32", shape: [2048, 1024] } }],
  item: unsigned(250n),
  deadline: 250,
  composed: true,
});
// Read at any width, signed or not.
await addCallDeadline("invoke-250-as-int64", { item: [0x21, ...littleEndian(250n, 8)], deadline: 250 });
await addCallDeadline("invoke-null", { item: [0x00] });
for (const [name, item] of [
  ["negative", [0x09, 0xff]],
  ["above-the-bound", unsigned(2_147_483_648n)],
  ["string", tdu(STRING, [...Buffer.from("250", "utf8")])],
  ["boolean", [TRUE]],
  ["float", [0x1a, ...elements("Float32", [250])]],
])
  await addCallDeadline(name, { item, error: "The deadline must be an integer from 0 to 2147483647." });

// ---- streams (docs/stream-items.md) ------------------------------------------------
//
// `streamItems` holds Chunk replies, each a list that starts with `value`, the item: tagged as in
// the lease sections, with { list: [...] } for a List. `records` is as there. `composed` says
// whether a node composes these bytes; the others have items after the value, which a reader
// ignores. `streamItemRejects` holds Chunk replies that end the request with the Management error
// ParseError and `message`. `pulls` holds PullStream requests for the stream `execution`, and
// `pullRejects` the ones a node answers with ParseError and `message`.

const { composeStreamItem, readStreamItem, composePullStream, readPullStream, StreamErrors } = lib;

const listV = (...values) => ({ list: values });
const referenceItem = (value) => ("list" in value ? tdu(LIST, value.list.flatMap(referenceItem)) : referenceArgument(value));
const libItem = (value) =>
  "list" in value ? value.list.map(libItem) : "uint8" in value ? u8(value.uint8) : libArgument(value);
const taggedItem = (value) =>
  value === null
    ? nullV
    : typeof value === "number"
      ? uint8V(value)
      : Array.isArray(value)
        ? listV(...value.map(taggedItem))
        : taggedArgument(value);
/** The value of a whole packet, measured. */
function valueOf(bytes, action) {
  const packet = new EpPacket();
  if (packet.parse(Uint8Array.from(bytes), 0, bytes.length) !== bytes.length || packet.action !== action)
    throw new Error(`streams: ${hex(bytes)} is not the packet it is meant to be.`);
  return packet.tdu;
}

const streamItems = [];
function addStreamItem(name, value, more = null) {
  const callbackId = 5;
  const reference = referenceReply(CODES.reply.Chunk, callbackId, tdu(LIST, concat(referenceItem(value), more ?? [])));
  const library = EpPacket.composeReply(EpPacketReply.Chunk, callbackId, composeStreamItem(libItem(value), LEASE_WAREHOUSE));
  if (more === null) agree(`streamItems/${name}`, reference, library);
  else if (hex(library) === hex(reference)) throw new Error(`streamItems/${name}: a node composes no more than the value.`);
  const item = readStreamItem(valueOf(reference, EpPacketReply.Chunk));
  const read = taggedItem(Codec.parse(item.data, item.tduOffset, LEASE_WAREHOUSE));
  if (!same(read, value)) throw new Error(`streamItems/${name}: the library reads ${JSON.stringify(read)}.`);
  checked++;
  streamItems.push({ name, callbackId, value, records: recordsUsed([value]), composed: more === null, packet: hex(reference) });
}
addStreamItem("null", nullV);
addStreamItem("integer", uint8V(5));
addStreamItem("text", textV("Hello"));
// 303 bytes of value: the length of the list takes two bytes.
addStreamItem("text-of-300", textV("x".repeat(300)));
addStreamItem("empty-list", listV());
addStreamItem("list", listV(uint8V(1), uint8V(2)));
addStreamItem("tensor", tensorV("Float32", [2, 3], sixFloats));
addStreamItem("record", recordV("LeasedOuter", [textV("a"), textV("b")]));
addStreamItem("two-items-after-the-value", textV("Hello"), concat(referenceUInt32List([1, 3]), referenceValue(textV("a later item"))));
// The example under "Cost" of the document.
if (streamItems.find((entry) => entry.name === "text").packet !== "a905000000" + "4a07" + "490548656c6c6f")
  throw new Error("streamItems/text: not the bytes of the document.");

const streamItemRejects = [];
function addStreamItemReject(name, value) {
  const callbackId = 5;
  // A reply without a value has no HAS_VALUE bit and ends after the callback id.
  const reference = value === null ? concat([0x80 | CODES.reply.Chunk], u32(callbackId)) : referenceReply(CODES.reply.Chunk, callbackId, value);
  const refusal = thrownNow(() => readStreamItem(valueOf(reference, EpPacketReply.Chunk)));
  if (refusal !== StreamErrors.item) throw new Error(`streamItemRejects/${name}: the library says ${JSON.stringify(refusal)}.`);
  checked++;
  streamItemRejects.push({ name, callbackId, message: refusal, packet: hex(reference) });
}
addStreamItemReject("no-value", null);
addStreamItemReject("bare-text", referenceValue(textV("Hello")));
addStreamItemReject("bare-null", [0x00]);
// A typed list is a value, and no List.
addStreamItemReject("bare-typed-list", referenceUInt32List([1, 2]));
addStreamItemReject("empty-list", tdu(LIST, []));

const pulls = [];
function addPull(name, execution, { item = null, more = [] } = {}) {
  const callbackId = 7;
  const composed = item === null && more.length === 0;
  const reference = referenceRequest(
    CODES.request.PullStream, callbackId, tdu(LIST, concat(item ?? unsigned(BigInt(execution)), more)));
  const library = EpPacket.composeRequest(EpPacketRequest.PullStream, callbackId, composePullStream(execution));
  if (composed) agree(`pulls/${name}`, reference, library);
  else if (hex(library) === hex(reference)) throw new Error(`pulls/${name}: a caller composes this.`);
  if (readPullStream(valueOf(reference, EpPacketRequest.PullStream)) !== execution)
    throw new Error(`pulls/${name}: the library reads another id.`);
  checked++;
  pulls.push({ name, callbackId, execution, composed, packet: hex(reference) });
}
addPull("one-byte", 5);
addPull("two-bytes", 300);
addPull("four-bytes", 70_000);
addPull("largest", 0xffffffff);
// Read at any width, signed or not.
addPull("as-int64", 5, { item: [0x21, ...littleEndian(5n, 8)] });
addPull("an-item-after-the-id", 5, { more: unsigned(16n) });

const pullRejects = [];
function addPullReject(name, value) {
  const callbackId = 7;
  const reference = referenceRequest(CODES.request.PullStream, callbackId, value);
  const refusal = thrownNow(() => readPullStream(valueOf(reference, EpPacketRequest.PullStream)));
  if (refusal !== StreamErrors.pull) throw new Error(`pullRejects/${name}: the library says ${JSON.stringify(refusal)}.`);
  checked++;
  pullRejects.push({ name, callbackId, message: refusal, packet: hex(reference) });
}
addPullReject("bare-id", unsigned(5n));
addPullReject("empty-list", tdu(LIST, []));
addPullReject("text-first", tdu(LIST, referenceValue(textV("5"))));
addPullReject("float-first", tdu(LIST, [0x1a, ...elements("Float32", [5])]));
addPullReject("negative-first", tdu(LIST, [0x09, 0xff]));

// ---- quantized tensors (docs/tensor-quantized.md) --------------------------------
//
// The well-known record Esiur.QuantizedTensor, TypeDef 0xFFFFFFFFFFFFFF01, built into every
// library and referenced as LocalType64. Every TypeDef id here is a decimal string.
//
// `wellKnown` pins the definition: its fields with the TRU each is declared as (hex), the two
// byte strings of its fixed TypeDefInfo (`canonical`: Id 0 and no Signature; `answer`: what
// TypeDefById answers) and the signature, a decimal string, which every library must hold.
// It also pins the references to it, and RemoteType64 as a reject with its message.
//
// `quantized` holds records with their bytes and fields and the dequantized Float32 values,
// `{ shape, data }` with the bit patterns little-endian in hex, or the message `dequantize`
// refuses the record with. A tensor field is `{ dtype, shape, data }` as in the lease sections,
// or null. Each library composes the fields to the bytes, reads the bytes back to the fields
// and dequantizes.
//
// `quantizedAccepts` holds declarations (hex) and values (hex) that a member accepts.
//
// `quantizedRejects` holds, for each message of "Validation", a record that decodes and is
// refused at the member boundary with that message (`kind: "record"`), with the outcome at each
// boundary; that record inside another value, which a receiver refuses with the record's message
// and a sender does not check (`kind: "nested"`, with the `container` it is in, the bytes of the
// whole value and the `records` it needs); and references that fail to parse (`kind: "reference"`).

const { QuantizedTensor, QUANTIZED_TENSOR_TYPEDEF_ID, wellKnownTypeDefById } = lib;
const { createHash } = await import("node:crypto");

const QUANTIZED_ID = 0xffffffffffffff01n;
const QUANTIZED_NAME = "Esiur.QuantizedTensor";
const LOCAL_TYPE64 = 0x46;
const REMOTE_TYPE64 = 0x47;
if (QUANTIZED_TENSOR_TYPEDEF_ID !== QUANTIZED_ID) throw new Error("The library's QuantizedTensor id is not 0xFFFFFFFFFFFFFF01.");

/** The fields of Esiur.QuantizedTensor in order, with the TRU each is declared as. */
const QUANTIZED_FIELDS = [
  ["Blocks", [0xc8, 0x08]], // TypedList<UInt32>?
  ["Packing", [0x03]], // UInt8
  ["Scale", [0x01]], // Dynamic
  ["Values", [0x01]], // Dynamic
  ["Width", [0x08]], // UInt32
  ["ZeroPoint", [0x01]], // Dynamic
];
const PACKINGS = ["none", "Int4", "UInt4", "Float4E2M1"];
const QUANTIZED_ELEMENTS = ["Int8", "UInt8", "Int16", "UInt16", "Int32", "Float8E4M3", "Float8E5M2"];
const SCALE_ELEMENTS = ["Float16", "BFloat16", "Float32", "Float64"];

const referenceTypeDefRef = (identifier, id, nullable = false) => [(nullable ? 0x80 : 0) | identifier, ...littleEndian(id, 8)];
/** SHA-256 of the bytes, first 8 bytes little-endian; 0 is reserved for "unknown" (docs/typedef-sync.md). */
function referenceSignature(bytes) {
  const digest = createHash("sha256").update(Uint8Array.from(bytes)).digest();
  let value = 0n;
  for (let i = 7; i >= 0; i--) value = (value << 8n) | BigInt(digest[i]);
  return value === 0n ? 1n : value;
}
const referenceName64 = (name) => {
  const digest = createHash("sha256").update(name, "utf8").digest();
  return littleEndian(digest.readBigUInt64LE(0), 8);
};

// ---- wellKnown ----------------------------------------------------------------

const wellKnown = [];
{
  const builtIn = wellKnownTypeDefById(QUANTIZED_ID);
  if (!builtIn || builtIn.name !== QUANTIZED_NAME) throw new Error("wellKnown: the library has no Esiur.QuantizedTensor.");
  const { canonical, answer, signature } = builtIn.info;

  // The constant has to say what "The fixed TypeDefInfo" says, member by member.
  const absent = ["namespace", "parent", "usage", "description", "example", "category", "since", "annotations"];
  const memberAbsent = [
    "description", "usage", "examples", "tags", "unit", "minimum", "maximum", "allowedValues", "pattern",
    "format", "preconditions", "postconditions", "warnings", "relatedMembers", "deprecationMessage",
    "annotations", "defaultValue",
  ];
  for (const [form, bytes, id, sig] of [["canonical", canonical, 0n, undefined], ["answer", answer, QUANTIZED_ID, signature]]) {
    const info = Codec.parse(bytes);
    const fail = (what) => {
      throw new Error(`wellKnown: the ${form} TypeDefInfo ${what}.`);
    };
    if (info.version !== 1) fail(`has version ${info.version}`);
    if (BigInt(info.id) !== id) fail(`has id ${info.id}`);
    if (info.name !== QUANTIZED_NAME) fail(`is named ${info.name}`);
    if (info.kind !== 1) fail("is not a Record");
    if (sig === undefined ? info.signature !== undefined : BigInt(info.signature) !== sig) fail("has the wrong signature");
    for (const member of absent) if (info[member] !== undefined) fail(`has ${member}`);
    for (const list of ["functions", "events", "constants"])
      if (!Array.isArray(info[list]) || info[list].length !== 0) fail(`has ${list}`);
    if (info.properties.length !== QUANTIZED_FIELDS.length) fail("has another number of properties");
    info.properties.forEach((property, index) => {
      const [name, type] = QUANTIZED_FIELDS[index];
      if (property.index !== index || property.name !== name) fail(`has ${property.name} at ${index}`);
      if (hex(property.valueType.compose()) !== hex(type)) fail(`declares ${name} as ${property.valueType}`);
      if (property.flags !== 0 || property.orderingControl !== 0 || property.historyControl !== 0)
        fail(`has flags or controls on ${name}`);
      for (const member of memberAbsent) if (property[member] !== undefined) fail(`has ${member} on ${name}`);
    });
    checked++;
  }
  if (hex(canonical) === hex(answer)) throw new Error("wellKnown: the canonical form is the answer.");
  if (referenceSignature(canonical) !== signature) throw new Error("wellKnown: the signature is not that of the canonical form.");
  checked++;

  wellKnown.push({
    name: "quantized-tensor",
    kind: "definition",
    typeDefId: String(QUANTIZED_ID),
    typeName: QUANTIZED_NAME,
    fields: QUANTIZED_FIELDS.map(([name, type]) => ({ name, type: hex(type) })),
    canonical: hex(canonical),
    answer: hex(answer),
    signature: String(signature),
  });

  // The references: LocalType64 and the id; in a signature, the hash of the name.
  const declared = t.quantizedTensor;
  const references = [
    ["quantized-tensor-reference", false, agree("wellKnown/quantized-tensor-reference", referenceTypeDefRef(LOCAL_TYPE64, QUANTIZED_ID), declared.compose(null))],
    [
      "quantized-tensor-nullable-reference",
      true,
      agree("wellKnown/quantized-tensor-nullable-reference", referenceTypeDefRef(LOCAL_TYPE64, QUANTIZED_ID, true), t.nullable(declared).compose(null)),
    ],
  ];
  // A connection does not make it RemoteType: the id means the same to every receiver.
  agree("wellKnown/quantized-tensor-reference on a connection", referenceTypeDefRef(LOCAL_TYPE64, QUANTIZED_ID), declared.compose({}));
  for (const [name, nullable, bytes] of references) {
    const parsed = Tru.parseSync(Uint8Array.from(bytesOf(bytes)), 0);
    if (parsed.value.typeDef !== wellKnownTypeDefById(QUANTIZED_ID) || parsed.value.nullable !== nullable)
      throw new Error(`wellKnown/${name}: the library does not read the built-in definition.`);
    wellKnown.push({ name, kind: "reference", hex: bytes, typeDefId: String(QUANTIZED_ID), nullable });
  }
  wellKnown.push({
    name: "quantized-tensor-signature-reference",
    kind: "signatureReference",
    hex: hex([LOCAL_TYPE64, ...referenceName64(QUANTIZED_NAME)]),
  });

  const remote = referenceTypeDefRef(REMOTE_TYPE64, QUANTIZED_ID);
  const message = `TypeDef ${QUANTIZED_ID} is well-known and is referenced as LocalType64.`;
  let refused = null;
  try {
    Tru.parseSync(Uint8Array.from(remote), 0);
  } catch (error) {
    refused = error.message;
  }
  if (refused !== message) throw new Error(`wellKnown/remote: the library says ${refused}.`);
  checked++;
  wellKnown.push({ name: "quantized-tensor-remote-reference", kind: "reject", hex: hex(remote), message });
}

// ---- quantized ----------------------------------------------------------------

const qTensor = (element, shape, values) => ({ dtype: DTYPES[element], shape, data: hex(elements(element, values)) });
const qBits = (element, shape, bits) => ({ dtype: DTYPES[element], shape, data: hex(bits) });
const qRecord = (fields) => ({ Blocks: null, Packing: 0, Scale: null, Values: null, Width: 0, ZeroPoint: null, ...fields });

/**
 * Reference encoding of a record: Typed, LocalType64 and the id, then the fields in order.
 * `Blocks` is Null or TypeOfTarget with the content of the declared TypedList<UInt32>; `Packing`
 * and `Width` are the narrowest unsigned TDU. `raw` gives the bytes of a field written as some
 * other TDU than that (rules 0, 1 and 3).
 */
function referenceQuantized(record, raw = {}) {
  // A field with `offsets` is a ragged value (docs/tensor-ragged.md, "Inside other values").
  const field = (tensor) =>
    tensor === null
      ? [0x00]
      : tensor.offsets
        ? raggedValue(ELEMENT_OF_DTYPE[tensor.dtype], tensor.shape, tensor.offsets, bytesOf(tensor.data))
        : tensorValue(ELEMENT_OF_DTYPE[tensor.dtype], tensor.shape, bytesOf(tensor.data));
  return tdu(
    TYPED,
    concat(
      referenceTypeDefRef(LOCAL_TYPE64, QUANTIZED_ID),
      raw.Blocks ?? (record.Blocks === null ? [0x00] : tdu(TYPE_OF_TARGET, groupUInt32(record.Blocks))),
      raw.Packing ?? unsigned(BigInt(record.Packing)),
      raw.Scale ?? field(record.Scale),
      raw.Values ?? field(record.Values),
      raw.Width ?? unsigned(BigInt(record.Width)),
      field(record.ZeroPoint),
    ),
  );
}

function libQuantized(record) {
  const field = (tensor) =>
    tensor === null
      ? null
      : tensor.offsets
        ? libRagged(ELEMENT_OF_DTYPE[tensor.dtype], tensor.shape, tensor.offsets, bytesOf(tensor.data))
        : tensorOfV(tensor);
  return new QuantizedTensor({
    Blocks: record.Blocks,
    Packing: record.Packing,
    Scale: field(record.Scale),
    Values: field(record.Values),
    Width: record.Width,
    ZeroPoint: field(record.ZeroPoint),
  });
}

/** The record as the library read it, in the form of the fixture. */
function taggedQuantized(value) {
  if (!(value instanceof QuantizedTensor)) throw new Error("A quantized vector reads as something else.");
  const field = (tensor) =>
    tensor === null
      ? null
      : tensor instanceof RaggedTensor
        ? {
            dtype: DTYPES[TruIdentifier[tensor.element]],
            shape: [...tensor.shape],
            offsets: tensor.offsets.map((list) => Array.from(list)),
            data: hex(tensor.values.toBytes()),
          }
        : !Array.isArray(tensor.shape)
          ? { other: typeof tensor } // not a tensor: a field of `quantizedFields`
          : { dtype: DTYPES[TruIdentifier[tensor.element]], shape: [...tensor.shape], data: hex(tensor.toBytes()) };
  return {
    Blocks: value.Blocks,
    Packing: value.Packing,
    Scale: field(value.Scale),
    Values: field(value.Values),
    Width: value.Width,
    ZeroPoint: field(value.ZeroPoint),
  };
}

/** The elements of a tensor field as numbers, by the reference widening. */
function referenceNumbers(tensor) {
  const element = ELEMENT_OF_DTYPE[tensor.dtype];
  const bytes = Uint8Array.from(bytesOf(tensor.data));
  const view = new DataView(bytes.buffer);
  const width = ELEMENTS[element][1];
  return Array.from({ length: bytes.length / width }, (_, i) => {
    switch (element) {
      case "Int8": return view.getInt8(i);
      case "UInt8": return view.getUint8(i);
      case "Int16": return view.getInt16(i * 2, true);
      case "UInt16": return view.getUint16(i * 2, true);
      case "Int32": return view.getInt32(i * 4, true);
      case "Float32": return view.getFloat32(i * 4, true);
      case "Float64": return view.getFloat64(i * 8, true);
      case "Float16":
      case "BFloat16": return referenceFloat16Value(element, view.getUint16(i * 2, true));
      case "Float8E4M3":
      case "Float8E5M2": return referenceFloat8Value(element, bytes[i]);
      default: throw new Error(`No quantized ${element} here.`);
    }
  });
}

/** A Float16 or BFloat16 bit pattern as a number, by its fields: exact, since binary64 holds both. */
function referenceFloat16Value(element, bits) {
  const [exponentBits, fractionBits] = FLOAT_FORMATS[element];
  const sign = bits >> 15 ? -1 : 1;
  const exponent = (bits >> fractionBits) & ((1 << exponentBits) - 1);
  const fraction = bits & ((1 << fractionBits) - 1);
  const bias = (1 << (exponentBits - 1)) - 1;
  if (exponent === (1 << exponentBits) - 1) return fraction === 0 ? sign * Infinity : NaN;
  if (exponent === 0) return sign * fraction * 2 ** (1 - bias - fractionBits);
  return sign * (1 + fraction / 2 ** fractionBits) * 2 ** (exponent - bias);
}

/**
 * The shape of `Scale` (docs/tensor-quantized.md, "QuantizedTensor"): the logical shape without
 * the dimensions whose block is 0, and ceil(D[d] / Blocks[d]) in each of the others.
 */
const referenceScaleShape = (logical, blocks) =>
  blocks === null ? [] : logical.flatMap((size, d) => (blocks[d] === 0 ? [] : [Math.ceil(size / blocks[d])]));

/** OCP MX FP4 E2M1 by its fields: bias 1, one fraction bit, no NaN or infinity. */
const referenceFloat4 = (code) => {
  const sign = code & 8 ? -1 : 1;
  const exponent = (code >> 1) & 3;
  const fraction = code & 1;
  return exponent === 0 ? sign * fraction / 2 : sign * (2 + fraction) * 2 ** (exponent - 2);
};

/**
 * Reference dequantization, element by element, in the evaluation order of "Dequantization":
 * value and zero point as binary64, subtracted, multiplied by the scale as binary64, and the
 * product rounded once to binary32 by the reference conversion.
 */
function referenceDequantize(record) {
  const values = record.Values;
  const logical = record.Packing === 0 ? [...values.shape] : [...values.shape.slice(0, -1), record.Width];
  const count = product(logical);
  let valueAt;
  if (record.Packing === 0) {
    const numbers = referenceNumbers(values);
    valueAt = (index) => numbers[index];
  } else {
    const bytes = bytesOf(values.data);
    const rowBytes = Math.ceil(record.Width / 2);
    const decode = [null, (c) => (c < 8 ? c : c - 16), (c) => c, referenceFloat4][record.Packing];
    valueAt = (index) => {
      const coordinates = coordinatesOf(index, logical);
      const last = coordinates[coordinates.length - 1];
      const row = Math.floor(index / record.Width);
      const byte = bytes[row * rowBytes + Math.floor(last / 2)];
      return decode(last % 2 === 0 ? byte & 0x0f : byte >> 4);
    };
  }
  const scales = referenceNumbers(record.Scale);
  const zeros = record.ZeroPoint === null ? null : referenceNumbers(record.ZeroPoint);
  const scaleShape = record.Scale.shape;
  if (!same(scaleShape, referenceScaleShape(logical, record.Blocks))) throw new Error("The scale has another shape than its blocks give.");
  const blocks = record.Blocks ?? logical.map(() => 0);
  const out = [];
  for (let index = 0; index < count; index++) {
    const coordinates = coordinatesOf(index, logical);
    // j is i without the dimensions whose block is 0, and floor(i[d] / Blocks[d]) in the others.
    const at = coordinates.flatMap((c, d) => (blocks[d] === 0 ? [] : [Math.floor(c / blocks[d])]));
    const j = at.reduce((flat, c, d) => flat * scaleShape[d] + c, 0);
    const real = (valueAt(index) - (zeros ? zeros[j] : 0)) * scales[j];
    out.push(...littleEndian(referenceFloatBits(real, 8, 23), 4));
  }
  return { shape: logical, data: hex(out) };
}

/** The coordinates of a flat row-major index. */
function coordinatesOf(index, shape) {
  const out = new Array(shape.length);
  for (let d = shape.length - 1; d >= 0; d--) {
    out[d] = index % shape[d];
    index = Math.floor(index / shape[d]);
  }
  return out;
}

/** The thrown message of a synchronous call, or null. */
function thrownNow(run) {
  try {
    run();
  } catch (error) {
    return error instanceof Error ? error.message : String(error);
  }
  return null;
}

const quantized = [];
function addQuantized(name, fields, expectedHex = null, refusal = null) {
  const record = qRecord(fields);
  const reference = referenceQuantized(record);
  if (expectedHex !== null && hex(reference) !== expectedHex.replace(/ /g, "").toLowerCase())
    throw new Error(`quantized/${name}: the reference is not the document's bytes.\n  ${hex(reference)}`);
  const encoded = agree(`quantized/${name}`, reference, Codec.compose(libQuantized(record)));
  const read = Codec.parse(Uint8Array.from(reference));
  if (!same(taggedQuantized(read), record)) throw new Error(`quantized/${name}: the library reads other fields.`);
  if (thrownNow(() => read.validate()) !== null) throw new Error(`quantized/${name}: the library refuses it: ${thrownNow(() => read.validate())}`);
  checked++;

  const entry = { name, hex: encoded, fields: record };
  if (refusal !== null) {
    const message = thrownNow(() => read.dequantize());
    if (message !== refusal) throw new Error(`quantized/${name}: dequantize says ${message}.`);
    entry.dequantized = null;
    entry.refusal = refusal;
  } else {
    const expected = referenceDequantize(record);
    const produced = read.dequantize();
    const actual = { shape: [...produced.shape], data: hex(produced.toBytes()) };
    if (!same(actual, expected))
      throw new Error(`quantized/${name}: the library dequantizes to ${JSON.stringify(actual)}, not ${JSON.stringify(expected)}.`);
    // The reference rounding agrees with the host's binary32 rounding.
    const host = Float32Array.from(new Float32Array(Uint8Array.from(bytesOf(expected.data)).buffer));
    if (hex(new Uint8Array(host.buffer)) !== expected.data) throw new Error(`quantized/${name}: not binary32.`);
    entry.dequantized = expected;
    entry.refusal = null;
  }
  checked++;
  quantized.push(entry);
}

const scalar = (value) => qTensor("Float32", [], [value]);

// The three examples under "Bytes".
addQuantized(
  "per-channel-int8",
  { Blocks: [1, 0], Scale: qTensor("Float32", [2], [0.5, 0.25]), Values: qTensor("Int8", [2, 3], [1, -2, 3, -4, 5, -6]) },
  "88 36 46 01 FF FF FF FF FF FF FF C9 02 01 00 08 00 88 0F 49 0A 01 02 00 00 00 00 00 00 3F 00 00 80 3E" +
    "88 11 49 04 02 02 00 00 00 03 00 00 00 01 FE 03 FC 05 FA 08 00 00",
);
addQuantized(
  "packed-int4",
  { Packing: 1, Width: 3, Scale: scalar(0.125), Values: qBits("UInt8", [2, 2], [0xe1, 0x03, 0x78, 0x00]) },
  "88 29 46 01 FF FF FF FF FF FF FF 00 08 01 88 07 49 0A 00 00 00 00 3E" +
    "88 0F 49 03 02 02 00 00 00 02 00 00 00 E1 03 78 00 08 03 00",
);
addQuantized(
  "per-tensor-float8e4m3",
  { Scale: scalar(0.25), Values: qBits("Float8E4M3", [2, 2], [0x38, 0xc0, 0x30, 0x7e]) },
  "88 29 46 01 FF FF FF FF FF FF FF 00 08 00 88 07 49 0A 00 00 00 80 3E" +
    "88 0F 49 1A 02 02 00 00 00 02 00 00 00 38 C0 30 7E 08 00 00",
);
// Per tensor UInt8 with a zero point of 128.
addQuantized("per-tensor-uint8-zero-point", {
  Scale: scalar(0.5),
  Values: qTensor("UInt8", [5], [0, 1, 127, 128, 255]),
  ZeroPoint: qTensor("UInt8", [], [128]),
});
// Per axis on the last axis, with a zero point per channel.
addQuantized("per-axis-last-axis", {
  Blocks: [0, 1],
  Scale: qTensor("Float32", [3], [1, 0.5, 0.1]),
  Values: qTensor("Int8", [2, 3], [10, -20, 30, -40, 50, -60]),
  ZeroPoint: qTensor("Int8", [3], [0, 2, -3]),
});
// Blocked: [4, 6] by 4 along axis 1, a scale of [4, 2].
addQuantized("blocked-axis-1", {
  Blocks: [1, 4],
  Scale: qTensor("Float32", [4, 2], [0.5, 2, 0.25, 4, 1, 0.125, 3, 0.1]),
  Values: qTensor("Int8", [4, 6], Array.from({ length: 24 }, (_, i) => i * 5 - 60)),
  ZeroPoint: qTensor("Int8", [4, 2], [0, 1, -1, 2, -2, 3, -3, 4]),
});
// Per channel Float8E5M2 on axis 1 of a rank-3 tensor.
addQuantized("per-channel-float8e5m2-rank-3", {
  Blocks: [0, 1, 0],
  Scale: qTensor("Float32", [3], [2, 0.5, 0.3]),
  Values: qBits("Float8E5M2", [2, 3, 2], [0x3c, 0xc0, 0x7b, 0x01, 0x04, 0x80, 0x38, 0x45, 0xbc, 0x3e, 0x00, 0x7c]),
});
// Int16 per tensor, a zero point and a scale that is not a power of two.
addQuantized("per-tensor-int16", {
  Scale: scalar(0.001),
  Values: qTensor("Int16", [4], [-32768, -1, 1000, 32767]),
  ZeroPoint: qTensor("Int16", [], [100]),
});
// Int32 with |v - z| above 2^24 and a scale that is not a power of two: 16777217 × 3 is
// 50331651, which is 50331652 in Float32 by this rule and 50331648 computed in Float32.
addQuantized("per-tensor-int32-beyond-2-24", {
  Scale: scalar(3),
  Values: qTensor("Int32", [3], [16777224, -16777210, 2000000007]),
  ZeroPoint: qTensor("Int32", [], [7]),
});
// UInt4 and Float4E2M1 packing with an even width.
addQuantized("packed-uint4-even-width", {
  Packing: 2,
  Width: 4,
  Scale: scalar(0.5),
  Values: qBits("UInt8", [2, 2], [0x10, 0x32, 0xf8, 0x7e]),
  ZeroPoint: qTensor("UInt8", [], [8]),
});
addQuantized("packed-float4e2m1-even-width", {
  Packing: 3,
  Width: 8,
  Blocks: [1, 0],
  Scale: qTensor("Float32", [2], [1, 0.25]),
  Values: qBits("UInt8", [2, 4], [0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe]),
});
// A rank-0 Values.
addQuantized("rank-0-values", { Scale: scalar(0.5), Values: qTensor("Int8", [], [-7]) });
// An empty Values with a rank-1 scale of size 0.
addQuantized("empty-values-empty-scale", { Blocks: [1], Scale: qTensor("Float32", [0], []), Values: qTensor("Int8", [0], []) });
// An empty packed Int4 Values with Width 0 and a rank-0 scale.
addQuantized("empty-packed-int4", { Packing: 1, Width: 0, Scale: scalar(1), Values: qBits("UInt8", [2, 0], []) });
// An unknown packing code: it passes the reduced check and round-trips; dequantize refuses it.
addQuantized(
  "unknown-packing-9",
  { Packing: 9, Width: 5, Scale: scalar(1), Values: qBits("UInt8", [2, 3], [1, 2, 3, 4, 5, 6]) },
  null,
  "Packing 9 is not known here.",
);
// UInt16, the one element of rule 1 the document's list leaves out.
addQuantized("per-axis-uint16", {
  Blocks: [1, 0],
  Scale: qTensor("Float32", [2], [0.25, 0.75]),
  Values: qTensor("UInt16", [2, 2], [0, 65535, 32768, 1]),
  ZeroPoint: qTensor("UInt16", [2], [32768, 0]),
});
// Two-dimensional blocks: [4, 6] in blocks of 2 by 3, a scale and a zero point of [2, 2].
addQuantized("blocks-2-by-3", {
  Blocks: [2, 3],
  Scale: qTensor("Float32", [2, 2], [0.5, 2, 0.25, 0.1]),
  Values: qTensor("Int8", [4, 6], Array.from({ length: 24 }, (_, i) => i * 7 - 80)),
  ZeroPoint: qTensor("Int8", [2, 2], [0, 1, -1, 2]),
});
// Blocks that do not divide the sizes: [5, 7] in blocks of 2 by 3 has a scale of [3, 3], and the
// last block of each dimension is short.
addQuantized("blocks-2-by-3-short-last-block", {
  Blocks: [2, 3],
  Scale: qTensor("Float32", [3, 3], [1, 2, 3, 0.5, 0.25, 0.125, 10, 100, 0.1]),
  Values: qTensor("Int16", [5, 7], Array.from({ length: 35 }, (_, i) => i * 1000 - 17000)),
});
// A dimension one scale covers, one with a scale per element and one in blocks of 2: [2, 3, 4]
// has a scale of [3, 2].
addQuantized("blocks-rank-3-mixed", {
  Blocks: [0, 1, 2],
  Scale: qTensor("Float32", [3, 2], [1, 0.5, 2, 0.25, 4, 0.1]),
  Values: qTensor("Int8", [2, 3, 4], Array.from({ length: 24 }, (_, i) => 11 * i - 127)),
  ZeroPoint: qTensor("Int8", [3, 2], [0, 1, 2, 3, -4, -5]),
});
// A list of zeros means what Null means: one scale of rank 0.
addQuantized("blocks-all-zero", {
  Blocks: [0, 0],
  Scale: scalar(0.5),
  Values: qTensor("Int8", [2, 3], [1, -2, 3, -4, 5, -6]),
});
// A Float64 scale is used as it is: 0.001 as binary64 is not the Float32 nearest to 0.001, and
// 32767 × 0.001 rounds to another Float32 than 32767 × Float32(0.001) does.
addQuantized("scale-float64", {
  Blocks: [1, 0],
  Scale: qTensor("Float64", [2], [0.001, 1 / 3]),
  Values: qTensor("Int16", [2, 2], [32767, -32768, 1000, 30000]),
});
if (quantized.at(-1).dequantized.data.slice(0, 8) === hex(littleEndian(referenceFloatBits(32767 * Math.fround(0.001), 8, 23), 4)))
  throw new Error("quantized/scale-float64: the vector does not tell a Float64 scale from a narrowed one.");
// Float16 and BFloat16 scales (bit patterns): 1, 0.5 and about 1/3; 0.5, 2, about 1/3 and -1.
addQuantized("scale-float16", {
  Blocks: [0, 1],
  Scale: qBits("Float16", [3], elements("Float16", [0x3c00, 0x3800, 0x3555])),
  Values: qTensor("Int8", [2, 3], [10, -20, 30, -40, 50, -60]),
  ZeroPoint: qTensor("Int8", [3], [0, 2, -3]),
});
addQuantized("scale-bfloat16", {
  Blocks: [1, 2],
  Scale: qBits("BFloat16", [2, 2], elements("BFloat16", [0x3f00, 0x4000, 0x3eab, 0xbf80])),
  Values: qBits("Float8E4M3", [2, 4], [0x38, 0xc0, 0x30, 0x7e, 0x01, 0x80, 0x45, 0xbc]),
});
for (const element of QUANTIZED_ELEMENTS)
  if (!quantized.some((entry) => entry.fields.Packing === 0 && entry.fields.Values.dtype === DTYPES[element]))
    throw new Error(`quantized: no vector has Values of ${element}.`);
for (const element of SCALE_ELEMENTS)
  if (!quantized.some((entry) => entry.fields.Scale.dtype === DTYPES[element])) throw new Error(`quantized: no vector has a Scale of ${element}.`);
PACKINGS.forEach((packing, code) => {
  if (!quantized.some((entry) => entry.fields.Packing === code)) throw new Error(`quantized: no vector packs ${packing}.`);
});
if (!quantized.some((entry) => entry.fields.Values.dtype === DTYPES.Int32 && entry.dequantized.data.startsWith(hex(littleEndian(referenceFloatBits(50331652, 8, 23), 4)))))
  throw new Error("quantized: no vector shows 16777217 × 3 as 50331652.");

// ---- quantizedAccepts -----------------------------------------------------------

const quantizedAccepts = [];
function addQuantizedAccept(name, declaredBytes, valueBytes) {
  const declared = Tru.parseSync(Uint8Array.from(declaredBytes), 0).value;
  const value = Codec.parse(Uint8Array.from(valueBytes));
  if (declared.typeDef !== wellKnownTypeDefById(QUANTIZED_ID)) throw new Error(`quantizedAccepts/${name}: not the built-in.`);
  if (value === null ? !declared.nullable : !(value instanceof QuantizedTensor))
    throw new Error(`quantizedAccepts/${name}: the value does not fit the declaration.`);
  if (castToDeclared(declared, value, () => name) !== value) throw new Error(`quantizedAccepts/${name}: the library refuses it.`);
  checked++;
  quantizedAccepts.push({ name, declared: hex(declaredBytes), value: hex(valueBytes) });
}
const firstRecord = bytesOf(quantized[0].hex);
addQuantizedAccept("record-for-record", referenceTypeDefRef(LOCAL_TYPE64, QUANTIZED_ID), firstRecord);
addQuantizedAccept("record-for-nullable-record", referenceTypeDefRef(LOCAL_TYPE64, QUANTIZED_ID, true), firstRecord);
addQuantizedAccept("null-for-nullable-record", referenceTypeDefRef(LOCAL_TYPE64, QUANTIZED_ID, true), [0x00]);

// ---- quantizedRejects -----------------------------------------------------------

// The outcome at each member boundary of a record that fails validation (docs/tensor-quantized.md,
// "Validation"): Execution RuntimeException with the rule's message where a request or a reply
// carries it, the attach failing in an attach or reattach reply, and a notification dropped
// without a reattach. A sender refuses the record before anything is stored or sent.
const QUANTIZED_OUTCOMES = {
  send: "refused",
  argument: { errorType: "Exception", code: CODES.exception.RuntimeException },
  writtenProperty: { errorType: "Exception", code: CODES.exception.RuntimeException },
  returnValue: { errorType: "Exception", code: CODES.exception.RuntimeException },
  reply: { errorType: "Exception", code: CODES.exception.RuntimeException, local: true },
  attachReply: "attachFails",
  notification: "dropped",
};
// The outcomes of a record inside another value: a sender checks the top level only, so the
// value is sent, a function's return value included; every receiver refuses it as it refuses the
// record itself, and a stream item ends its stream with the error, at the caller.
const QUANTIZED_NESTED_OUTCOMES = {
  send: "notChecked",
  argument: QUANTIZED_OUTCOMES.argument,
  writtenProperty: QUANTIZED_OUTCOMES.writtenProperty,
  returnValue: "notChecked",
  reply: QUANTIZED_OUTCOMES.reply,
  attachReply: "attachFails",
  notification: "dropped",
  streamItem: { errorType: "Exception", code: CODES.exception.RuntimeException, local: true },
};

const quantizedRejects = [];
function addQuantizedReject(name, fields, message) {
  const record = qRecord(fields);
  const reference = referenceQuantized(record);
  const encoded = agree(`quantizedRejects/${name}`, reference, Codec.compose(libQuantized(record)));
  // The parser never validates: the record decodes, and is refused only at a member.
  const read = Codec.parse(Uint8Array.from(reference));
  if (!same(taggedQuantized(read), record)) throw new Error(`quantizedRejects/${name}: the library reads other fields.`);
  const said = thrownNow(() => read.validate());
  if (said !== `QuantizedTensor ${message}`) throw new Error(`quantizedRejects/${name}: the library says ${said}.`);
  if (thrownNow(() => read.dequantize()) !== said) throw new Error(`quantizedRejects/${name}: dequantize does not validate first.`);
  checked++;
  quantizedRejects.push({ name, kind: "record", hex: encoded, fields: record, message: `QuantizedTensor ${message}`, outcomes: QUANTIZED_OUTCOMES });
}

const int8x3 = qTensor("Int8", [3], [1, 2, 3]);
const rows = (shape) => qTensor("Int8", shape, Array.from({ length: product(shape) }, (_, i) => i - 4));
// Rule 1.
addQuantizedReject("values-float32", { Scale: scalar(1), Values: qTensor("Float32", [2], [1, 2]) },
  "`Values` must be a tensor of a quantized element type, not Float32.");
addQuantizedReject("values-null", { Scale: scalar(1) }, "`Values` must be a tensor of a quantized element type, not Null.");
// Rule 2.
addQuantizedReject("packing-int4-values-int8", { Packing: 1, Width: 6, Scale: scalar(1), Values: int8x3 },
  "`Values` with packing Int4 must be a tensor of UInt8 of rank 1 or more, not Tensor<Int8>[3].");
addQuantizedReject("packing-int4-rank-0", { Packing: 1, Width: 1, Scale: scalar(1), Values: qTensor("UInt8", [], [1]) },
  "`Values` with packing Int4 must be a tensor of UInt8 of rank 1 or more, not Tensor<UInt8>[].");
addQuantizedReject("packing-int4-width-7-last-3", { Packing: 1, Width: 7, Scale: scalar(1), Values: qTensor("UInt8", [2, 3], [1, 2, 3, 4, 5, 6]) },
  "`Values` with packing Int4 and width 7 must have 4 in its last dimension, not 3.");
addQuantizedReject("width-without-packing", { Width: 3, Scale: scalar(1), Values: int8x3 },
  "`Width` must be 0 without a packing, not 3.");
// Rule 3.
addQuantizedReject("scale-null", { Values: int8x3 }, "`Scale` must not be null.");
addQuantizedReject("scale-int8", { Blocks: [1], Scale: qTensor("Int8", [2], [1, 2]), Values: qTensor("Int8", [2], [1, 2]) },
  "`Scale` must be a tensor of Float16, BFloat16, Float32 or Float64, not Tensor<Int8>[2].");
// A ragged scale is named by its descriptor, as a ragged `Values` is.
addQuantizedReject(
  "scale-ragged",
  { Scale: { dtype: "float32", shape: [2, RAGGED], offsets: [[0, 1, 3]], data: hex(elements("Float32", [1, 2, 3])) }, Values: int8x3 },
  "`Scale` must be a tensor of Float16, BFloat16, Float32 or Float64, not Ragged<Float32>[2,~].",
);
addQuantizedReject("blocks-count", { Blocks: [1, 0, 0], Scale: qTensor("Float32", [2], [1, 2]), Values: rows([2, 3]) },
  "`Blocks` has 3 items and the values have rank 2.");
// An empty list is not Null: it has no item for either dimension.
addQuantizedReject("blocks-empty-rank-2", { Blocks: [], Scale: scalar(1), Values: rows([2, 3]) },
  "`Blocks` has 0 items and the values have rank 2.");
// Rule 4.
addQuantizedReject("scale-shape-per-tensor", { Scale: qTensor("Float32", [3], [1, 2, 3]), Values: int8x3 },
  "`Scale` is Tensor<Float32>[3]; blocks null of [3] need [].");
addQuantizedReject("scale-shape-all-zero-blocks", { Blocks: [0, 0], Scale: qTensor("Float32", [2], [1, 2]), Values: rows([2, 3]) },
  "`Scale` is Tensor<Float32>[2]; blocks [0,0] of [2,3] need [].");
addQuantizedReject("scale-rank-0-with-blocks", { Blocks: [1, 0], Scale: scalar(1), Values: rows([2, 3]) },
  "`Scale` is Tensor<Float32>[]; blocks [1,0] of [2,3] need [2].");
addQuantizedReject("scale-shape-per-axis", { Blocks: [1, 0], Scale: qTensor("Float32", [3], [1, 2, 3]), Values: rows([4, 2]) },
  "`Scale` is Tensor<Float32>[3]; blocks [1,0] of [4,2] need [4].");
addQuantizedReject("scale-shape-blocked", { Blocks: [1, 4], Scale: qTensor("Float32", [4, 1], [1, 2, 3, 4]), Values: rows([4, 6]) },
  "`Scale` is Tensor<Float32>[4,1]; blocks [1,4] of [4,6] need [4,2].");
addQuantizedReject("scale-shape-2-by-3", { Blocks: [2, 3], Scale: qTensor("Float64", [4, 2], [1, 2, 3, 4, 5, 6, 7, 8]), Values: rows([4, 6]) },
  "`Scale` is Tensor<Float64>[4,2]; blocks [2,3] of [4,6] need [2,2].");
// With a packing the blocks are those of the logical shape, [2, 6] here, not of the bytes.
addQuantizedReject("scale-shape-packed", { Packing: 1, Width: 6, Blocks: [0, 4], Scale: qTensor("Float32", [1], [1]), Values: qTensor("UInt8", [2, 3], [1, 2, 3, 4, 5, 6]) },
  "`Scale` is Tensor<Float32>[1]; blocks [0,4] of [2,6] need [2].");
// Rule 5.
addQuantizedReject("zero-point-element", { Blocks: [1, 0], Scale: qTensor("Float32", [2], [1, 2]), Values: rows([2, 3]), ZeroPoint: qTensor("UInt8", [2], [1, 2]) },
  "`ZeroPoint` must be null or a tensor of Int8 with shape [2].");
addQuantizedReject("zero-point-shape", { Blocks: [1, 0], Scale: qTensor("Float32", [2], [1, 2]), Values: rows([2, 3]), ZeroPoint: qTensor("Int8", [], [1]) },
  "`ZeroPoint` must be null or a tensor of Int8 with shape [2].");
addQuantizedReject("zero-point-int4-is-int8", { Packing: 1, Width: 2, Scale: scalar(1), Values: qTensor("UInt8", [3, 1], [1, 2, 3]), ZeroPoint: qTensor("UInt8", [], [1]) },
  "`ZeroPoint` must be null or a tensor of Int8 with shape [].");
addQuantizedReject("zero-point-float4e2m1", { Packing: 3, Width: 2, Scale: scalar(1), Values: qTensor("UInt8", [3, 1], [1, 2, 3]), ZeroPoint: qTensor("UInt8", [], [1]) },
  "`ZeroPoint` must be null with packing Float4E2M1.");
// An unknown packing code: the reduced rules.
addQuantizedReject("packing-9-values-int8", { Packing: 9, Width: 3, Scale: scalar(1), Values: int8x3 },
  "`Values` with packing 9 must be a tensor of UInt8 of rank 1 or more, not Tensor<Int8>[3].");
addQuantizedReject("packing-9-width-0", { Packing: 9, Width: 0, Scale: scalar(1), Values: qTensor("UInt8", [2, 3], [1, 2, 3, 4, 5, 6]) },
  "`Width` 0 with packing 9 needs 0 in the last dimension of `Values`, not 3.");
// The reduced check keeps rule 3 and skips rule 4: the number of blocks is checked, the scale shape is not.
addQuantizedReject("packing-9-blocks-count", { Packing: 9, Width: 5, Blocks: [1, 1, 1], Scale: qTensor("Float32", [2], [1, 2]), Values: qTensor("UInt8", [2, 3], [1, 2, 3, 4, 5, 6]) },
  "`Blocks` has 3 items and the values have rank 2.");

// The record of values-float32 inside another value: a list, a map value, a tuple element and a
// field of another record. A sender checks the top level only, so each of them is sent; a
// receiver checks every record in the value, at any depth, and refuses it with the record's
// message (docs/tensor-quantized.md, "Validation").
{
  const DYNAMIC_MAP = 0x46;
  const record = qRecord({ Scale: scalar(1), Values: qTensor("Float32", [2], [1, 2]) });
  const message = "QuantizedTensor `Values` must be a tensor of a quantized element type, not Float32.";
  const inner = referenceQuantized(record);
  // The record as an element declared as its own type: TypeOfTarget and the fields alone.
  const innerFields = inner.slice(1 + ((inner[0] >> 3) & 0x7) + 9);
  const outer = () => {
    const value = new RECORDS.LeasedOuter.Class();
    value.inner = libQuantized(record);
    value.step = "x";
    return value;
  };
  const containers = [
    // [record]
    ["list", tdu(LIST, inner), () => [libQuantized(record)], (read) => read[0], []],
    // The dynamic Map {"k": record}.
    ["map", tdu(DYNAMIC_MAP, concat(tdu(STRING, [0x6b]), inner)), () => new Map([["k", libQuantized(record)]]), (read) => read.get("k"), []],
    // Tuple2<String, QuantizedTensor> ("a", record).
    [
      "tuple",
      tdu(TYPED, concat([TUPLE_TRU[2], STRING_TRU], referenceTypeDefRef(LOCAL_TYPE64, QUANTIZED_ID), tdu(STRING, [0x61]), tdu(TYPE_OF_TARGET, innerFields))),
      () => typedTuple([t.string, t.quantizedTensor], ["a", libQuantized(record)]),
      (read) => read[1],
      [],
    ],
    // The record LeasedOuter of the lease sections, { inner: record, step: "x" }.
    [
      "record",
      tdu(TYPED, concat([LOCAL_TYPE8, RECORDS.LeasedOuter.id], inner, tdu(STRING, [0x78]))),
      outer,
      (read) => read.inner,
      [recordDefinition("LeasedOuter")],
    ],
  ];
  for (const [container, reference, value, innerOf, records] of containers) {
    const name = `nested-in-${container}`;
    const encoded = agree(`quantizedRejects/${name}`, reference, Codec.compose(value(), LEASE_WAREHOUSE));
    const decodedBefore = lib.wellKnownRecordsDecoded();
    const read = Codec.parse(Uint8Array.from(reference), 0, LEASE_WAREHOUSE);
    // The parser notes the record, which is what makes a receiver walk the value.
    if (lib.wellKnownRecordsDecoded() !== decodedBefore + 1) throw new Error(`quantizedRejects/${name}: the parser notes no record.`);
    if (!same(taggedQuantized(innerOf(read)), record)) throw new Error(`quantizedRejects/${name}: the library reads something else.`);
    // On send the value passes; on receipt it is refused with the record's message.
    if (thrownNow(() => lib.validateQuantizedValue(value())) !== null) throw new Error(`quantizedRejects/${name}: a sender checks it.`);
    const said = thrownNow(() => lib.validateQuantizedDeep(read));
    if (said !== message) throw new Error(`quantizedRejects/${name}: the library says ${said}.`);
    checked++;
    quantizedRejects.push({ name, kind: "nested", container, hex: encoded, fields: record, message, records, outcomes: QUANTIZED_NESTED_OUTCOMES });
  }
}

// References that fail to parse.
for (const [name, bytes, message] of [
  ["reserved-unknown-reference", referenceTypeDefRef(LOCAL_TYPE64, 0xffffffffffffff02n), "TypeDef 18446744073709551362 is reserved and not known here."],
  ["reserved-unknown-nullable-reference", referenceTypeDefRef(LOCAL_TYPE64, 0xffffffffffffff02n, true), "TypeDef 18446744073709551362 is reserved and not known here."],
]) {
  const said = thrownNow(() => Tru.parseSync(Uint8Array.from(bytes), 0));
  if (said !== message) throw new Error(`quantizedRejects/${name}: the library says ${said}.`);
  // As the type of a value, the parse fails the same way.
  if (thrownNow(() => Codec.parse(Uint8Array.from(tdu(TYPED, bytes)))) === null) throw new Error(`quantizedRejects/${name}: a value parses.`);
  checked++;
  quantizedRejects.push({ name, kind: "reference", hex: hex(bytes), message });
}

// Rule 1 for a ragged `Values` (docs/tensor-ragged.md, "Inside other values"): `Values` is declared
// Dynamic, so a decoded record can hold one; it is named by its descriptor, the same in every library.
addQuantizedReject(
  "values-ragged",
  { Scale: scalar(1), Values: { dtype: "int8", shape: [2, RAGGED], offsets: [[0, 1, 3]], data: hex(elements("Int8", [1, -2, 3])) } },
  "`Values` must be a tensor of a quantized element type, not Ragged<Int8>[2,~].",
);

// ---- quantizedFields ------------------------------------------------------------

// docs/tensor-quantized.md, rule 0 of "Validation": a record of a `quantized` entry with a field
// written as another TDU than a conforming writer's. An entry is the bytes alone, decoded and
// checked. Rule 0 goes by wire type, then by value: `Packing` and `Width` sent as any integer type
// and in range, and `Blocks` sent as a typed list of any integer type, are the record it would be
// with the declared types; an integer out of range is named in decimal; anything else (a float,
// a decimal, a Bool, a string, a Null outside `Blocks`) is refused with the message that has no
// tail, the same in every library. Each record is otherwise valid (its `quantized` entry is), so
// the rule named is its first failure. Two entries pin the same cure in rules 1 and 3: a `Values`
// and a `Scale` that are no tensor.

/** The TDUs a field is written as here. */
const fieldTdu = {
  null: () => [0x00],
  false: () => [0x01],
  true: () => [0x02],
  int8: (value) => [0x09, ...littleEndian(BigInt.asUintN(8, BigInt(value)), 1)],
  uint8: (value) => [0x08, value],
  uint16: (value) => [0x10, ...littleEndian(BigInt(value), 2)],
  int64: (value) => [0x21, ...littleEndian(BigInt.asUintN(64, BigInt(value)), 8)],
  uint64: (value) => [0x20, ...littleEndian(BigInt(value), 8)],
  float32: (value) => [0x1a, ...elements("Float32", [value])],
  float64: (value) => [0x22, ...elements("Float64", [value])],
  /** Decimal128 of a small non-negative integer: flags (scale 0), high, low and middle words. */
  decimal: (value) => [0x2a, ...u32(0), ...u32(0), ...u32(value), ...u32(0)],
  string: (text) => tdu(0x41, [...Buffer.from(text, "utf8")]),
  /** TypedList<UInt32> in its complete typed form, not the TypeOfTarget a writer uses. */
  uint32List: (values) => referenceUInt32List(values),
  /** TypedList<UInt8>: each item a UInt8 TDU. */
  uint8List: (values) => tdu(TYPED, concat([LIST_DESCRIPTOR, 0x03], values.flatMap((value) => [0x08, value]))),
  /** TypedList<Int32> of small values: one zigzag byte each. */
  int32List: (values) => tdu(TYPED, concat([LIST_DESCRIPTOR, INT32], values.map((value) => (value < 0 ? -2 * value - 1 : 2 * value)))),
  /** TypedList<UInt64>; a value below 128 is one byte, 2^32 a run of one value of five bytes. */
  uint64List: (values) =>
    tdu(TYPED, concat([LIST_DESCRIPTOR, 0x0b], values.flatMap((value) => (value <= 0x7f ? [value] : [0x84, ...littleEndian(BigInt(value), 5)])))),
  /** TypedList<Float32>: the elements packed. */
  float32List: (values) => tdu(TYPED, concat([LIST_DESCRIPTOR, ELEMENTS.Float32[0]], elements("Float32", values))),
  /** A List of UInt8 items: a list, but not a typed list of an integer type. */
  list: (values) => tdu(LIST, values.flatMap((value) => [0x08, value])),
};

const quantizedFields = [];
/**
 * `base` names the `quantized` entry; `raw` gives the bytes of each changed field, `decoded` what
 * the library reads `Blocks`, `Packing` or `Width` as, and `message` the refusal (without its
 * prefix) or null. `relayed` is false for a record a relay does not pass on byte for byte; what
 * it passes on is then refused the same.
 */
function addQuantizedField(name, base, raw, decoded, message, relayed = true) {
  const entry = quantized.find((candidate) => candidate.name === base);
  if (!entry || entry.dequantized === null) throw new Error(`quantizedFields/${name}: no quantized entry ${base}.`);
  const bytes = referenceQuantized(entry.fields, raw);
  const encoded = hex(bytes);
  if (encoded === entry.hex) throw new Error(`quantizedFields/${name}: the bytes are those of ${base}.`);
  // The parser keeps each field as the wire gave it, and refuses nothing.
  const read = Codec.parse(Uint8Array.from(bytes));
  if (!(read instanceof QuantizedTensor)) throw new Error(`quantizedFields/${name}: reads as something else.`);
  for (const key of ["Scale", "Values", "ZeroPoint"])
    if (!(key in raw) && !same(taggedQuantized(read)[key], entry.fields[key])) throw new Error(`quantizedFields/${name}: the library reads another ${key}.`);
  const text = (value) => JSON.stringify(value, (_, item) => (typeof item === "bigint" ? `${item}n` : item));
  for (const key of ["Blocks", "Packing", "Width"]) {
    const expected = key in decoded ? decoded[key] : entry.fields[key];
    if (text(read[key]) !== text(expected)) throw new Error(`quantizedFields/${name}: the library reads ${key} as ${text(read[key])}.`);
  }
  if (message !== null) {
    const said = thrownNow(() => read.validate());
    if (said !== `QuantizedTensor ${message}`) throw new Error(`quantizedFields/${name}: the library says ${said}.`);
    if (thrownNow(() => read.dequantize()) !== said) throw new Error(`quantizedFields/${name}: dequantize does not validate first.`);
    // A relay forwards the record as it was received, never narrowed to the declared types.
    const forwarded = Codec.compose(read);
    if (relayed ? hex(forwarded) !== encoded : thrownNow(() => Codec.parse(forwarded).validate()) !== said)
      throw new Error(`quantizedFields/${name}: the library composes it otherwise.`);
  } else {
    if (thrownNow(() => read.validate()) !== null) throw new Error(`quantizedFields/${name}: the library refuses it: ${thrownNow(() => read.validate())}`);
    const produced = read.dequantize();
    const actual = { shape: [...produced.shape], data: hex(produced.toBytes()) };
    if (!same(actual, entry.dequantized)) throw new Error(`quantizedFields/${name}: the library dequantizes to ${JSON.stringify(actual)}.`);
    // Composed again, the fields are written as their declared types: the bytes of the entry.
    if (hex(Codec.compose(read)) !== entry.hex) throw new Error(`quantizedFields/${name}: the library composes other bytes than ${base}.`);
  }
  checked++;
  quantizedFields.push({
    name,
    hex: encoded,
    message: message === null ? null : `QuantizedTensor ${message}`,
    dequantized: message === null ? entry.dequantized : null,
  });
}

const PACKING_RULE = "`Packing` must be an integer from 0 to 255";
const WIDTH_RULE = "`Width` must be an integer from 0 to 4294967295";
const BLOCKS_RULE = "`Blocks` must be null or a list of integers from 0 to 4294967295.";

// An integer out of range, named in decimal. Read as an unknown packing code, 300 would pass the
// reduced rules.
addQuantizedField("packing-uint16-300", "packed-int4", { Packing: fieldTdu.uint16(300) }, { Packing: 300 }, `${PACKING_RULE}, not 300.`);
addQuantizedField("width-uint64-2pow32", "packed-int4", { Width: fieldTdu.uint64(2 ** 32) }, { Width: 2n ** 32n }, `${WIDTH_RULE}, not 4294967296.`);
addQuantizedField("width-int8-minus-1", "packed-int4", { Width: fieldTdu.int8(-1) }, { Width: -1 }, `${WIDTH_RULE}, not -1.`);
// Null outside `Blocks`: never read as 0, which would fail a later rule.
addQuantizedField("packing-null", "packed-int4", { Packing: fieldTdu.null() }, { Packing: null }, `${PACKING_RULE}.`);
addQuantizedField("width-null", "packed-int4", { Width: fieldTdu.null() }, { Width: null }, `${WIDTH_RULE}.`);
// A float is refused whatever its value: 1 is the packing of the entry, and 300 is not named.
addQuantizedField("packing-float32", "packed-int4", { Packing: fieldTdu.float32(1) }, { Packing: 1 }, `${PACKING_RULE}.`);
addQuantizedField("packing-float32-300", "packed-int4", { Packing: fieldTdu.float32(300) }, { Packing: 300 }, `${PACKING_RULE}.`);
addQuantizedField("packing-float64-fraction", "packed-int4", { Packing: fieldTdu.float64(1.5) }, { Packing: 1.5 }, `${PACKING_RULE}.`);
addQuantizedField("width-float64", "packed-int4", { Width: fieldTdu.float64(3) }, { Width: 3 }, `${WIDTH_RULE}.`);
// A decimal, a Bool and a string.
{
  const one = Codec.parse(Uint8Array.from(fieldTdu.decimal(1)));
  if (String(one) !== "1") throw new Error("quantizedFields: the reference decimal is not 1.");
  addQuantizedField("packing-decimal", "packed-int4", { Packing: fieldTdu.decimal(1) }, { Packing: one }, `${PACKING_RULE}.`);
}
addQuantizedField("packing-bool", "packed-int4", { Packing: fieldTdu.true() }, { Packing: true }, `${PACKING_RULE}.`);
addQuantizedField("width-bool", "packed-int4", { Width: fieldTdu.false() }, { Width: false }, `${WIDTH_RULE}.`);
addQuantizedField("width-string", "packed-int4", { Width: fieldTdu.string("3") }, { Width: "3" }, `${WIDTH_RULE}.`);
// `Packing` is checked before `Width`, and `Width` before `Blocks`.
addQuantizedField("packing-and-width", "packed-int4", { Packing: fieldTdu.float32(1), Width: fieldTdu.null() }, { Packing: 1, Width: null }, `${PACKING_RULE}.`);
addQuantizedField("width-and-blocks", "blocked-axis-1", { Width: fieldTdu.float32(0), Blocks: fieldTdu.float32List([1, 4]) }, { Width: 0 }, `${WIDTH_RULE}.`);
// `Blocks`: one message for whatever is not Null or a typed list of an integer type in range.
addQuantizedField("blocks-float32-list", "blocked-axis-1", { Blocks: fieldTdu.float32List([1, 4]) }, {}, BLOCKS_RULE);
addQuantizedField("blocks-list", "blocked-axis-1", { Blocks: fieldTdu.list([1, 4]) }, {}, BLOCKS_RULE);
addQuantizedField("blocks-uint8", "blocked-axis-1", { Blocks: fieldTdu.uint8(4) }, { Blocks: 4 }, BLOCKS_RULE);
addQuantizedField("blocks-string", "blocked-axis-1", { Blocks: fieldTdu.string("1,4") }, { Blocks: "1,4" }, BLOCKS_RULE);
addQuantizedField("blocks-int32-list-negative", "blocked-axis-1", { Blocks: fieldTdu.int32List([1, -1]) }, { Blocks: [1, -1] }, BLOCKS_RULE, false);
addQuantizedField("blocks-uint64-list-2pow32", "blocked-axis-1", { Blocks: fieldTdu.uint64List([1, 2 ** 32]) }, { Blocks: [1n, 2n ** 32n] }, BLOCKS_RULE, false);
// Rules 1 and 3: a `Values` and a `Scale` that are no tensor, refused with no tail either.
addQuantizedField("values-uint8", "per-channel-int8", { Values: fieldTdu.uint8(5) }, {}, "`Values` must be a tensor of a quantized element type.", false);
addQuantizedField("scale-string", "per-channel-int8", { Scale: fieldTdu.string("0.5") }, {}, "`Scale` must be a tensor of Float16, BFloat16, Float32 or Float64.");
// In range as other integer types: the record of the entry, which validates and dequantizes the same.
addQuantizedField("width-uint16", "packed-int4", { Width: fieldTdu.uint16(3) }, { Width: 3 }, null);
addQuantizedField("packing-int64-width-uint64", "packed-int4", { Packing: fieldTdu.int64(1), Width: fieldTdu.uint64(3) }, { Packing: 1n, Width: 3n }, null);
addQuantizedField("blocks-typed", "blocked-axis-1", { Blocks: fieldTdu.uint32List([1, 4]) }, {}, null);
addQuantizedField("blocks-uint8-list", "blocked-axis-1", { Blocks: fieldTdu.uint8List([1, 4]) }, {}, null);
addQuantizedField("blocks-int32-list", "blocked-axis-1", { Blocks: fieldTdu.int32List([1, 4]) }, {}, null);
addQuantizedField("blocks-uint64-list", "blocked-axis-1", { Blocks: fieldTdu.uint64List([1, 4]) }, { Blocks: [1n, 4n] }, null);

// ---- raggedDescriptors (docs/tensor-ragged.md, "Type descriptor") ---------------
//
// A ragged descriptor alone: composed to `hex`, parsed back and printed as `text`. `shape` is null
// for any rank.

const raggedDescriptors = [];
function addRaggedDescriptor(name, element, nullable, shape, text, expectedHex = null) {
  const rank = shape === null ? null : shape.length;
  const sizes = shape ?? [];
  const reference = raggedDescriptor(element, nullable, rank, sizes);
  if (expectedHex !== null && hex(reference) !== expectedHex.replace(/ /g, "").toLowerCase())
    throw new Error(`raggedDescriptors/${name}: the reference is not the document's bytes.`);
  if (raggedText(element, nullable, rank, sizes) !== text) throw new Error(`raggedDescriptors/${name}: the reference prints otherwise.`);
  const tru = libRaggedDescriptor(element, nullable, rank, sizes);
  const encoded = agree(`raggedDescriptors/${name}`, reference, tru.compose());
  const parsed = Tru.parseSync(Uint8Array.from(reference), 0);
  if (parsed.size !== reference.length || !(parsed.value instanceof TruRagged) || !tru.match(parsed.value) || parsed.value.nullable !== nullable)
    throw new Error(`raggedDescriptors/${name}: does not parse back.`);
  if (parsed.value.toString() !== text || tru.toString() !== text)
    throw new Error(`raggedDescriptors/${name}: the library prints ${parsed.value.toString()}.`);
  raggedDescriptors.push({ name, hex: encoded, text, element, nullable, shape });
}

addRaggedDescriptor("int32-any-rank", "Int32", false, null, "Ragged<Int32>", "4A 09 FF");
addRaggedDescriptor("int32-free-ragged", "Int32", false, [null, RAGGED], "Ragged<Int32>[*,~]");
addRaggedDescriptor("doc-example-int32-tokens-768", "Int32", false, [null, RAGGED, 768], "Ragged<Int32>[*,~,768]",
  "4A 09 03 FF FF FF FF FE FF FF FF 00 03 00 00");
addRaggedDescriptor("doc-example-int32-tokens-768-nullable", "Int32", true, [null, RAGGED, 768], "Ragged<Int32>[*,~,768]?",
  "CA 09 03 FF FF FF FF FE FF FF FF 00 03 00 00");
addRaggedDescriptor("float32-value-2-ragged-2", "Float32", false, [2, RAGGED, 2], "Ragged<Float32>[2,~,2]");
addRaggedDescriptor("int32-two-ragged", "Int32", false, [null, RAGGED, RAGGED], "Ragged<Int32>[*,~,~]");
addRaggedDescriptor("int32-uniform-before-ragged", "Int32", false, [null, 4, RAGGED], "Ragged<Int32>[*,4,~]");
addRaggedDescriptor("int32-ragged-uniform-ragged", "Int32", false, [null, RAGGED, 4, RAGGED], "Ragged<Int32>[*,~,4,~]");
addRaggedDescriptor("float16-rank-8", "Float16", false, [null, RAGGED, 2, 1, 2, 1, 2, RAGGED], "Ragged<Float16>[*,~,2,1,2,1,2,~]");
addRaggedDescriptor("bool-fixed-rows", "Bool", false, [3, RAGGED], "Ragged<Bool>[3,~]");

// ---- ragged (docs/tensor-ragged.md, "Value" and "JSON") ---------------------------
//
// A ragged value: composed to `hex`, parsed back, written as `json` and read from it. `dataHex` is
// the elements as they travel. A value of 8-byte elements is read with its elements aligned.

const ragged = [];
function addRagged(name, element, shape, offsets, data, expectedHex = null) {
  const reference = raggedValue(element, shape, offsets, data);
  if (expectedHex !== null && hex(reference) !== expectedHex.replace(/ /g, "").toLowerCase())
    throw new Error(`ragged/${name}: the reference is not the document's bytes.\n  ${hex(reference)}`);
  const value = libRagged(element, shape, offsets, data);
  const encoded = agree(`ragged/${name}`, reference, Codec.compose(value));
  if (hex(value.compose()) !== encoded) throw new Error(`ragged/${name}: compose() writes other bytes.`);
  const described = { element, shape, offsets, dataHex: hex(data) };
  for (const read of [Codec.parse(Uint8Array.from(reference)), RaggedTensor.parse(Uint8Array.from(reference))]) {
    if (JSON.stringify(describeRagged(read)) !== JSON.stringify(described)) throw new Error(`ragged/${name}: the library reads another value.`);
    if (read.values.data.byteOffset % ELEMENTS[element][1] !== 0) throw new Error(`ragged/${name}: the elements are not aligned.`);
  }
  const json = raggedJsonText(element, shape, offsets, data);
  if (JSON.stringify(value) !== json) throw new Error(`ragged/${name}: the library writes ${JSON.stringify(value)}.`);
  if (hex(Codec.compose(RaggedTensor.fromJSON(JSON.parse(json)))) !== encoded) throw new Error(`ragged/${name}: the library reads the JSON otherwise.`);
  checked++;
  ragged.push({ name, element, shape, offsets, dataHex: hex(data), hex: encoded, json });
}

// One per element type, rows of 1 and 2 elements; the float ones hold a NaN with a payload and -0.0.
const TWO_ROWS = {
  Bool: [[1, 0, 1]],
  UInt8: [[0, 255, 42]],
  Int8: [[-128, 127, -1]],
  UInt16: [[0, 65535, 0x1234]],
  Int16: [[-32768, 32767, -1]],
  UInt32: [[0, 0xffffffff, 42]],
  Int32: [[-2147483648, 2147483647, -1]],
  Float32: [[0x3fc00000, 0x7fc00001, 0x80000000], true],
  UInt64: [[0n, 2n ** 64n - 1n, 42n]],
  Int64: [[-(2n ** 63n), 2n ** 63n - 1n, -1n]],
  Float64: [[0x3ff8000000000000n, 0x7ff8000000000001n, 0x8000000000000000n], true],
  Float16: [[0x3e00, 0x7e01, 0x8000]],
  BFloat16: [[0x3fc0, 0x7fc1, 0x8000]],
  Float8E4M3: [[0x3c, 0xff, 0x80]],
  Float8E5M2: [[0x3e, 0x7d, 0x80]],
};
for (const element of ELEMENT_NAMES) {
  const [values, bits = false] = TWO_ROWS[element];
  addRagged(`${element.toLowerCase()}-two-rows`, element, [2, RAGGED], [[0, 1, 3]], elements(element, values, bits));
}
// The examples under "Value", byte for byte.
addRagged("doc-example-int32", "Int32", [2, RAGGED], [[0, 3, 4]], int32s(1, 2, 3, 4),
  "88 27 4A 09 02 02 00 00 00 FE FF FF FF 00 00 00 00 03 00 00 00 04 00 00 00 01 00 00 00 02 00 00 00 03 00 00 00 04 00 00 00");
addRagged("doc-example-float32-tokens", "Float32", [2, RAGGED, 2], [[0, 2, 3]], elements("Float32", [0.5, 0.25, 1, 2, 3, 4]),
  "88 33 4A 0A 03 02 00 00 00 FE FF FF FF 02 00 00 00 00 00 00 00 02 00 00 00 03 00 00 00 " +
    "00 00 00 3F 00 00 80 3E 00 00 80 3F 00 00 00 40 00 00 40 40 00 00 80 40");
addRagged("empty-batch", "Int32", [0, RAGGED], [[0]], [], "88 0F 4A 09 02 00 00 00 00 FE FF FF FF 00 00 00 00");
addRagged("empty-row", "Int32", [3, RAGGED], [[0, 2, 2, 3]], int32s(1, 2, 3),
  "88 27 4A 09 02 03 00 00 00 FE FF FF FF 00 00 00 00 02 00 00 00 02 00 00 00 03 00 00 00 01 00 00 00 02 00 00 00 03 00 00 00");
addRagged("all-rows-empty", "Int32", [3, RAGGED], [[0, 0, 0, 0]], []);
addRagged("single-row", "Int32", [1, RAGGED], [[0, 3]], int32s(7, 8, 9));
addRagged("nested-two-ragged", "Int32", [2, RAGGED, RAGGED], [[0, 2, 3], [0, 2, 3, 6]], int32s(1, 2, 3, 4, 5, 6),
  "88 43 4A 09 03 02 00 00 00 FE FF FF FF FE FF FF FF 00 00 00 00 02 00 00 00 03 00 00 00 " +
    "00 00 00 00 02 00 00 00 03 00 00 00 06 00 00 00 " +
    "01 00 00 00 02 00 00 00 03 00 00 00 04 00 00 00 05 00 00 00 06 00 00 00");
// A document with no sentences, and a document whose first sentence has no tokens.
addRagged("nested-empty-inner", "Int32", [2, RAGGED, RAGGED], [[0, 0, 2], [0, 0, 2]], int32s(1, 2));
addRagged("uniform-before-ragged", "Int32", [2, 2, RAGGED], [[0, 1, 1, 3, 4]], int32s(1, 2, 3, 4),
  "88 33 4A 09 03 02 00 00 00 02 00 00 00 FE FF FF FF 00 00 00 00 01 00 00 00 01 00 00 00 03 00 00 00 04 00 00 00 " +
    "01 00 00 00 02 00 00 00 03 00 00 00 04 00 00 00");
addRagged("ragged-uniform-ragged", "Int32", [2, RAGGED, 4, RAGGED], [[0, 1, 2], [0, 1, 1, 3, 4, 4, 4, 5, 8]], int32s(1, 2, 3, 4, 5, 6, 7, 8));
addRagged("rank-8", "Int32", [1, RAGGED, 1, 1, 1, 1, 1, RAGGED], [[0, 2], [0, 1, 3]], int32s(1, 2, 3));

const raggedEntry = (name) => ragged.find((entry) => entry.name === name);
if (raggedEntry("float64-two-rows").offsets[0].length % 2 !== 1)
  throw new Error("ragged/float64-two-rows: its elements have to start at an odd multiple of 4.");

// ---- raggedRejects (docs/tensor-ragged.md, "Type descriptor", "Validation of a value") ----
//
// `kind` "descriptor": the bytes of a type descriptor alone, handed to the TRU parser. `kind`
// "value": one complete TDU, handed to the value parser. Each is refused with `message`, word for
// word.

const raggedRejects = [];
function addRaggedReject(name, kind, bytes, message, expectedHex = null) {
  if (expectedHex !== null && hex(bytes) !== expectedHex.replace(/ /g, "").toLowerCase())
    throw new Error(`raggedRejects/${name}: the bytes are not the document's.\n  ${hex(bytes)}`);
  const said =
    kind === "descriptor"
      ? thrownNow(() => Tru.parseSync(Uint8Array.from(bytes), 0))
      : thrownNow(() => Codec.parse(Uint8Array.from(bytes)));
  if (said !== message) throw new Error(`raggedRejects/${name}: the library says ${said}.`);
  if (kind === "value" && thrownNow(() => RaggedTensor.parse(Uint8Array.from(bytes))) === null)
    throw new Error(`raggedRejects/${name}: RaggedTensor.parse reads it.`);
  checked++;
  raggedRejects.push({ name, kind, hex: hex(bytes), message });
}

const RANK_MESSAGE = (rank) => `Ragged tensor rank ${rank} is outside 2 to 8.`;
const TRUNCATED_RAGGED = "Truncated ragged tensor type descriptor.";
const ragged2 = raggedDescriptor("Int32", false, 2, [2, RAGGED]);
// Rules 1 to 8 of "Type descriptor".
addRaggedReject("rank-0", "descriptor", [0x4a, 0x09, 0x00], RANK_MESSAGE(0));
addRaggedReject("rank-1", "descriptor", [0x4a, 0x09, 0x01, ...u32(2)], RANK_MESSAGE(1));
addRaggedReject("rank-9", "descriptor", [0x4a, 0x09, 0x09, ...u32(1), ...u32(0xfffffffe), ...repeat(u32(1), 7)], RANK_MESSAGE(9));
addRaggedReject("dimension-0-ragged", "descriptor", raggedDescriptor("Int32", false, 2, [RAGGED, RAGGED]),
  "Dimension 0 of a ragged tensor cannot be ragged.");
addRaggedReject("no-ragged-dimension", "descriptor", raggedDescriptor("Int32", false, 2, [null, 3]),
  "A ragged tensor has at least one ragged dimension.");
addRaggedReject("nullable-element", "descriptor", [0x4a, 0x89, 0x02, ...u32(0xffffffff), ...u32(0xfffffffe)],
  "A tensor element type cannot be nullable.");
addRaggedReject("string-element", "descriptor", [0x4a, 0x12, 0x02, ...u32(0xffffffff), ...u32(0xfffffffe)],
  "TRU 0x12 is not a tensor element type.");
// A ragged descriptor is no tensor element: the message .NET adopts with this design.
addRaggedReject("ragged-as-tensor-element", "descriptor", [0x49, 0x4a, 0x01, ...u32(2)], "TRU 0x4a is not a tensor element type.");
addRaggedReject("truncated-descriptor", "descriptor", raggedDescriptor("Int32", false, 3, [null, RAGGED, 768]).slice(0, -2), TRUNCATED_RAGGED,
  "4A 09 03 FF FF FF FF FE FF FF FF 00 03");
addRaggedReject("truncated-before-the-rank", "descriptor", [0x4a, 0x09], TRUNCATED_RAGGED);
addRaggedReject("truncated-sizes-dimension-0-ragged", "descriptor", [0x4a, 0x09, 0x02, ...u32(0xfffffffe)], TRUNCATED_RAGGED);
addRaggedReject("rank-1-with-a-ragged-size", "descriptor", [0x4a, 0x09, 0x01, ...u32(0xfffffffe)], RANK_MESSAGE(1));
// Rules 1 and 3 to 5 of "Validation of a value". Rule 2, the allocation limit, has each library's own text.
addRaggedReject("free-size-in-value", "value", tdu(TYPED, concat(raggedDescriptor("Int32", false, 2, [null, RAGGED]), u32(0))),
  "A ragged tensor value needs a descriptor with a fixed rank and fixed sizes; received Ragged<Int32>[*,~].");
addRaggedReject("free-rank-in-value", "value", tdu(TYPED, concat(raggedDescriptor("Int32", false, null, []), u32(0))),
  "A ragged tensor value needs a descriptor with a fixed rank and fixed sizes; received Ragged<Int32>.");
addRaggedReject("offsets-truncated", "value", tdu(TYPED, concat(ragged2, u32(0), u32(3))),
  "Ragged<Int32>[2,~] needs 3 offsets for dimension 1; 2 fit in the rest of the content.");
addRaggedReject("nested-offsets-truncated", "value",
  tdu(TYPED, concat(raggedDescriptor("Int32", false, 3, [2, RAGGED, RAGGED]), [0, 2, 3].flatMap(u32), [0, 2].flatMap(u32))),
  "Ragged<Int32>[2,~,~] needs 4 offsets for dimension 2; 2 fit in the rest of the content.");
addRaggedReject("first-offset-not-zero", "value", tdu(TYPED, concat(ragged2, [1, 3, 4].flatMap(u32), int32s(1, 2, 3, 4))),
  "Offsets of dimension 1 start at 1, not 0.");
addRaggedReject("offsets-decrease", "value",
  tdu(TYPED, concat(raggedDescriptor("Int32", false, 2, [3, RAGGED]), [0, 5, 3, 6].flatMap(u32), int32s(1, 2, 3, 4, 5, 6))),
  "Offsets of dimension 1 decrease at entry 2: 3 after 5.");
addRaggedReject("offset-above-the-largest", "value", tdu(TYPED, concat(raggedDescriptor("Int8", false, 2, [1, RAGGED]), u32(0), u32(0xffffffff))),
  "Offsets of dimension 1 reach 4294967295 at entry 1; an offset is at most 4294967294.",
  "88 13 4A 04 02 01 00 00 00 FE FF FF FF 00 00 00 00 FF FF FF FF");
addRaggedReject("content-one-element-short", "value", tdu(TYPED, concat(ragged2, [0, 3, 4].flatMap(u32), int32s(1, 2, 3))),
  "Ragged<Int32>[2,~] with these offsets requires 28 content bytes; 24 follow the descriptor.");
addRaggedReject("content-one-byte-long", "value", tdu(TYPED, concat(ragged2, [0, 3, 4].flatMap(u32), int32s(1, 2, 3, 4), [0])),
  "Ragged<Int32>[2,~] with these offsets requires 28 content bytes; 29 follow the descriptor.");
addRaggedReject("head-outside-head-position", "value", tdu(TYPED, concat(ragged2, [0, 3, 4].flatMap(u32))),
  "Ragged<Int32>[2,~] has 4 elements; only its offsets follow the descriptor.");
addRaggedReject("rows-product-overflow", "value",
  tdu(TYPED, concat(raggedDescriptor("Int32", false, 4, [4294967293, 4294967293, 4294967293, RAGGED]), u32(0))),
  "Ragged<Int32>[4294967293,4294967293,4294967293,~] needs 18446744073709551615 offsets for dimension 3; 1 fit in the rest of the content.",
  "88 17 4A 09 04 FD FF FF FF FD FF FF FF FD FF FF FF FE FF FF FF 00 00 00 00");
addRaggedReject("content-bytes-overflow", "value",
  tdu(TYPED, concat(raggedDescriptor("Float64", false, 4, [1, RAGGED, 4294967293, 4294967293]), u32(0), u32(1), new Array(8).fill(0))),
  "Ragged<Float64>[1,~,4294967293,4294967293] with these offsets requires 18446744073709551615 content bytes; 16 follow the descriptor.",
  "88 23 4A 0D 04 01 00 00 00 FE FF FF FF FD FF FF FF FD FF FF FF 00 00 00 00 01 00 00 00 00 00 00 00 00 00 00 00");

// ---- raggedAccepts (docs/tensor-ragged.md, "Type descriptor", "Shape validation") ----
//
// `declared` is the bytes of a declared type, `value` one complete TDU. `message` is the tail of
// the shape-check message, or null when the declaration accepts the value.

const raggedAccepts = [];
function addRaggedAccept(name, declaredBytes, valueBytes, message) {
  const declared = Tru.parseSync(Uint8Array.from(declaredBytes), 0).value;
  const value = Codec.parse(Uint8Array.from(valueBytes));
  const said = describeTensorMismatch(declared, value);
  if (said !== message) throw new Error(`raggedAccepts/${name}: the library says ${said}.`);
  // The member boundary refuses exactly what the shape check refuses, on both sides.
  for (const receive of [false, true]) {
    const refused = thrownNow(() => castToDeclared(declared, value, () => "The value", receive));
    if (message === null ? refused !== null : refused !== `The value ${message}`)
      throw new Error(`raggedAccepts/${name}: the boundary says ${refused}.`);
  }
  checked++;
  raggedAccepts.push({ name, declared: hex(declaredBytes), value: hex(valueBytes), accepted: message === null, message });
}

const docInt32 = bytesOf(raggedEntry("doc-example-int32").hex);
const docTokens = bytesOf(raggedEntry("doc-example-float32-tokens").hex);
addRaggedAccept("free-rank", raggedDescriptor("Int32", false, null, []), docInt32, null);
addRaggedAccept("free-rows", raggedDescriptor("Int32", false, 2, [null, RAGGED]), docInt32, null);
addRaggedAccept("fixed-768", raggedDescriptor("Float32", false, 3, [null, RAGGED, 768]),
  raggedValue("Float32", [2, RAGGED, 768], [[0, 1, 1]], elements("Float32", Array.from({ length: 768 }, (_, i) => i / 4))), null);
addRaggedAccept("wrong-uniform-size", raggedDescriptor("Float32", false, 3, [null, RAGGED, 768]), docTokens,
  "is declared Ragged<Float32>[*,~,768] and cannot hold Ragged<Float32>[2,~,2].");
addRaggedAccept("ragged-position-differs", raggedDescriptor("Int32", false, 3, [null, 2, RAGGED]),
  raggedValue("Int32", [2, RAGGED, 2], [[0, 1, 2]], int32s(1, 2, 3, 4)),
  "is declared Ragged<Int32>[*,2,~] and cannot hold Ragged<Int32>[2,~,2].");
addRaggedAccept("rank-differs", raggedDescriptor("Int32", false, 3, [null, RAGGED, RAGGED]), docInt32,
  "is declared Ragged<Int32>[*,~,~] and cannot hold Ragged<Int32>[2,~].");
addRaggedAccept("element-differs", raggedDescriptor("Int64", false, 2, [null, RAGGED]), docInt32,
  "is declared Ragged<Int64>[*,~] and cannot hold Ragged<Int32>[2,~].");
addRaggedAccept("tensor-for-ragged", raggedDescriptor("Int32", false, 2, [null, RAGGED]), tensorValue("Int32", [2, 3], int32s(1, 2, 3, 4, 5, 6)),
  "is declared Ragged<Int32>[*,~] and cannot hold Tensor<Int32>[2,3].");
addRaggedAccept("ragged-for-tensor", descriptor("Int32", false, 2, [null, null]), docInt32,
  "is declared Tensor<Int32>[*,*] and cannot hold Ragged<Int32>[2,~].");
addRaggedAccept("dynamic", [0x01], docInt32, null);
addRaggedAccept("null-for-nullable", raggedDescriptor("Int32", true, 2, [null, RAGGED]), [0x00], null);

// ---- raggedJson (docs/tensor-ragged.md, "JSON") ---------------------------------
//
// `nested`: nested arrays read against `declared` (the bytes of a declared type) as the value
// `hex`. `read`: an object no writer produces that a reader takes. `reject`: JSON a reader told
// `declared` refuses; `reason` says why and is not pinned as text, as in jsonRejects.

const raggedJson = [];
function addRaggedJsonNested(name, declaredBytes, json, valueHex) {
  const declared = Tru.parseSync(Uint8Array.from(declaredBytes), 0).value;
  const read = RaggedTensor.fromJSON(JSON.parse(json), declared);
  if (hex(Codec.compose(read)) !== valueHex) throw new Error(`raggedJson/${name}: the library reads ${read.toString()}.`);
  checked++;
  raggedJson.push({ name, kind: "nested", declared: hex(declaredBytes), json, hex: valueHex });
}
function addRaggedJsonRead(name, json, valueHex) {
  const read = RaggedTensor.fromJSON(JSON.parse(json));
  if (hex(Codec.compose(read)) !== valueHex) throw new Error(`raggedJson/${name}: the library reads ${read.toString()}.`);
  checked++;
  raggedJson.push({ name, kind: "read", json, hex: valueHex });
}
// What the library's refusal says for each reject, so that each is refused for its reason.
const RAGGED_JSON_REFUSALS = {
  "object-offsets-missing": /no "offsets" member/,
  "object-offsets-wrong-count": /needs 3 offsets for dimension 1; 2 are given/,
  "object-offsets-not-from-zero": /start at 1, not 0/,
  "object-offsets-decrease": /decrease at entry 2/,
  "object-offset-not-an-integer": /is 1\.5; an offset is an integer/,
  "object-offset-out-of-range": /is 4294967295; an offset is an integer from 0 to 4294967294/,
  "object-rank-9": /rank 9 is outside 2 to 8/,
  "object-no-ragged-dimension": /at least one ragged dimension/,
  "object-shape-ragged-dimension-0": /Dimension 0 of a ragged tensor cannot be ragged/,
  "nested-free-rank": /known rank/,
  "nested-uniform-dimension-differs": /item \[1,0\] has 3 entries where dimension 2 is 2/,
  "object-dtype-differs": /dtype "int32" where "int64" is declared/,
  "object-data-length": /has 4 elements, 16 bytes; 12 are given/,
  "nested-free-uniform-without-items": /dimension 2 has no item to take its size from/,
};
function addRaggedJsonReject(name, declaredBytes, json, reason) {
  const declared = Tru.parseSync(Uint8Array.from(declaredBytes), 0).value;
  const said = thrownNow(() => RaggedTensor.fromJSON(JSON.parse(json), declared));
  if (said === null) throw new Error(`raggedJson/${name}: the library reads it.`);
  if (!RAGGED_JSON_REFUSALS[name].test(said)) throw new Error(`raggedJson/${name}: the library refuses it with ${said}`);
  checked++;
  raggedJson.push({ name, kind: "reject", declared: hex(declaredBytes), json, reason });
}

const INT32_ROWS = raggedDescriptor("Int32", false, 2, [null, RAGGED]);
const docInt32Json = raggedEntry("doc-example-int32").json;
addRaggedJsonNested("nested-int32-two-rows", INT32_ROWS, "[[1,2,3],[4]]", raggedEntry("doc-example-int32").hex);
addRaggedJsonNested("nested-empty-batch", INT32_ROWS, "[]", raggedEntry("empty-batch").hex);
addRaggedJsonNested("nested-empty-row", INT32_ROWS, "[[1,2],[],[3]]", raggedEntry("empty-row").hex);
addRaggedJsonNested("nested-two-ragged", raggedDescriptor("Int32", false, 3, [null, RAGGED, RAGGED]), "[[[1,2],[3]],[[4,5,6]]]",
  raggedEntry("nested-two-ragged").hex);
addRaggedJsonNested("nested-tokens-by-2", raggedDescriptor("Float32", false, 3, [null, RAGGED, 2]), "[[[0.5,0.25],[1,2]],[[3,4]]]",
  raggedEntry("doc-example-float32-tokens").hex);
addRaggedJsonRead("object-members-any-order",
  '{"data":"AQAAAAIAAAADAAAABAAAAA==","offsets":[[0,3,4]],"unknown":true,"shape":[2,null],"dtype":"int32"}',
  raggedEntry("doc-example-int32").hex);
const withMembers = (members) => JSON.stringify({ ...JSON.parse(docInt32Json), ...members });
addRaggedJsonReject("object-offsets-missing", INT32_ROWS, '{"dtype":"int32","shape":[2,null],"data":"AQAAAAIAAAADAAAABAAAAA=="}',
  "An object without offsets is a tensor; a declared ragged member refuses it.");
addRaggedJsonReject("object-offsets-wrong-count", INT32_ROWS, withMembers({ offsets: [[0, 4]] }), "Dimension 1 of [2,~] needs 3 offsets; 2 are given.");
addRaggedJsonReject("object-offsets-not-from-zero", INT32_ROWS, withMembers({ offsets: [[1, 3, 4]] }), "The offsets do not start at 0.");
addRaggedJsonReject("object-offsets-decrease", INT32_ROWS, withMembers({ shape: [3, null], offsets: [[0, 3, 2, 4]] }), "The offsets decrease.");
addRaggedJsonReject("object-offset-not-an-integer", INT32_ROWS, withMembers({ offsets: [[0, 1.5, 4]] }), "An offset is an integer.");
addRaggedJsonReject("object-offset-out-of-range", INT32_ROWS, withMembers({ shape: [1, null], offsets: [[0, 4294967295]], data: "" }),
  "An offset is at most 4294967294.");
addRaggedJsonReject("object-rank-9", INT32_ROWS, withMembers({ shape: [1, null, 1, 1, 1, 1, 1, 1, 1], offsets: [[0, 4]] }),
  "A ragged tensor has 2 to 8 dimensions.");
addRaggedJsonReject("object-no-ragged-dimension", INT32_ROWS, withMembers({ shape: [2, 2], offsets: [] }),
  "A ragged tensor has at least one ragged dimension.");
addRaggedJsonReject("object-shape-ragged-dimension-0", INT32_ROWS, withMembers({ shape: [null, 2], offsets: [[0]] }),
  "Dimension 0 of a ragged tensor cannot be ragged.");
addRaggedJsonReject("nested-free-rank", raggedDescriptor("Int32", false, null, []), "[[1,2,3],[4]]",
  "Nested arrays do not say which dimensions are ragged; a declaration with a free rank refuses them.");
addRaggedJsonReject("nested-uniform-dimension-differs", raggedDescriptor("Int32", false, 3, [null, RAGGED, 2]), "[[[1,2],[3,4]],[[5,6,7]]]",
  "item [1,0] has 3 entries where dimension 2 is 2");
addRaggedJsonReject("object-dtype-differs", raggedDescriptor("Int64", false, 2, [null, RAGGED]), docInt32Json,
  "The dtype is int32 where Int64 is declared; element types are never converted.");
addRaggedJsonReject("object-data-length", INT32_ROWS, withMembers({ data: "AQAAAAIAAAADAAAA" }),
  "The data holds 3 elements where the offsets give 4.");
addRaggedJsonReject("nested-free-uniform-without-items", raggedDescriptor("Float32", false, 3, [null, RAGGED, null]), "[[],[]]",
  "dimension 2 has no item to take its size from");

// ---- raggedCasting (docs/tensor-ragged.md, "Casting") -----------------------------
//
// A value given where `declared` (the bytes of a declared type) is declared, on the sender and on
// the receiver: `hex` is the ragged value an accepted one becomes, `message` the part of a refusal
// every library writes alike: the reason of rule 2r or of the refusal of a ragged value for a
// list, or the tail of the shape-check message. `value` is plain JSON for lists and numbers,
// `{"tensor": {dtype, shape, data}}` for a tensor and `{"ragged": {dtype, shape, offsets, data}}`
// for a ragged value.

const raggedCasting = [];
function castingValue(value) {
  if (Array.isArray(value)) return value.map(castingValue);
  if (value !== null && typeof value === "object") {
    if ("tensor" in value) return tensorOfV(value.tensor);
    const { dtype, shape, offsets, data } = value.ragged;
    return libRagged(ELEMENT_OF_DTYPE[dtype], shape, offsets, bytesOf(data));
  }
  return value;
}
function addRaggedCast(name, declaredBytes, value, valueHex, message) {
  const declared = Tru.parseSync(Uint8Array.from(declaredBytes), 0).value;
  const start = "Argument `ids` of `Embed`";
  for (const receive of [false, true]) {
    let result;
    let said = null;
    try {
      result = castToDeclared(declared, castingValue(value), () => start, receive);
    } catch (error) {
      said = error.message;
    }
    if (message === null) {
      if (said !== null || !(result instanceof RaggedTensor) || hex(Codec.compose(result)) !== valueHex)
        throw new Error(`raggedCasting/${name}: the library gives ${said ?? String(result)}.`);
    } else {
      const expected = message.startsWith("is declared ") ? `${start} ${message}` : null;
      if (said === null || (expected !== null ? said !== expected : !said.startsWith(`${start} is declared `) || !said.endsWith(`: ${message}.`)))
        throw new Error(`raggedCasting/${name}: the library says ${said}.`);
    }
  }
  checked++;
  raggedCasting.push({ name, declared: hex(declaredBytes), value, hex: valueHex, message });
}

const raggedTag = (element, shape, offsets, data) => ({ ragged: { dtype: DTYPES[element], shape, offsets, data: hex(data) } });
addRaggedCast("list-of-lists", INT32_ROWS, [[101, 7592, 102], [101, 102]],
  hex(raggedValue("Int32", [2, RAGGED], [[0, 3, 5]], int32s(101, 7592, 102, 101, 102))), null);
addRaggedCast("list-of-tensors", raggedDescriptor("Int32", false, 3, [null, RAGGED, 2]),
  [{ tensor: qTensor("Int32", [2, 2], [1, 2, 3, 4]) }, { tensor: qTensor("Int32", [1, 2], [5, 6]) }],
  hex(raggedValue("Int32", [2, RAGGED, 2], [[0, 2, 3]], int32s(1, 2, 3, 4, 5, 6))), null);
addRaggedCast("nested-lists-two-ragged", raggedDescriptor("Int32", false, 3, [null, RAGGED, RAGGED]), [[[1, 2], [3]], [[4, 5, 6]]],
  raggedEntry("nested-two-ragged").hex, null);
addRaggedCast("free-uniform-from-the-first-item", raggedDescriptor("Int32", false, 3, [null, RAGGED, null]), [[], [[1, 2, 3]]],
  hex(raggedValue("Int32", [2, RAGGED, 3], [[0, 0, 1]], int32s(1, 2, 3))), null);
addRaggedCast("list-of-lists-wrong-uniform", raggedDescriptor("Int32", false, 3, [null, RAGGED, 2]), [[[1, 2], [3, 4]], [[5, 6, 7]]], null,
  "item [1,0] has 3 entries where dimension 2 is 2");
addRaggedCast("row-not-a-list", INT32_ROWS, [[1, 2], 3], null, "item [1] is not a list");
addRaggedCast("null-item", INT32_ROWS, [[1, 2], null], null, "item [1] is null");
addRaggedCast("free-uniform-without-items", raggedDescriptor("Float32", false, 3, [null, RAGGED, null]), [[], []], null,
  "dimension 2 has no item to take its size from");
addRaggedCast("tensor-not-converted", INT32_ROWS, { tensor: qTensor("Int32", [2, 3], [1, 2, 3, 4, 5, 6]) }, null,
  "is declared Ragged<Int32>[*,~] and cannot hold Tensor<Int32>[2,3].");
addRaggedCast("ragged-for-list-of-lists", [LIST_DESCRIPTOR, LIST_DESCRIPTOR, 0x09], raggedTag("Int32", [2, RAGGED], [[0, 3, 4]], int32s(1, 2, 3, 4)), null,
  "a ragged value converts to no list");

// ---- ragged values in the existing sections (docs/tensor-ragged.md, "Conformance") ----------
//
// An entry whose value is ragged has its section's form with `shape` writing a ragged dimension
// as "~" and `offsets` holding the offsets; where the section addresses a region, the region
// members address the values tensor, which a reader derives from `shape` and `offsets`.

const { planLeases, raggedRowsRegion, raggedLengthMismatch, raggedRegionValueMessage } = lib;

const TOKENS = { element: "Int32", shape: [2, RAGGED], offsets: [[0, 3, 4]] };
const TOKENS_DATA = int32s(101, 7592, 102, 103);
const CALL_HEAD = { element: "Float32", shape: [2, RAGGED, 1024], offsets: [[0, 1500, 4000]] };
/** The describing start of a region message of a ragged value: `Ragged<Int32>[2,~] with values Tensor<Int32>[4]`. */
const withValues = ({ element, shape, offsets }) =>
  `${raggedText(element, false, shape.length, shape.map((size) => (size === RAGGED ? RAGGED : size)))} with values ` +
  `Tensor<${element}>[${raggedValuesShape(shape, offsets).join(",")}]`;

// heads: a ragged head alone (position value) and as the value of a PropertyModified.
{
  const { element, shape, offsets } = CALL_HEAD;
  const reference = referenceRaggedHead(element, shape, offsets);
  const head = libHead(headV(element, shape, offsets).head);
  const encoded = agree("heads/ragged-float32-head", reference, Codec.compose(head));
  if (encoded !== "881b4a0a0302000000feffffff0004000000000000dc050000a00f0000")
    throw new Error(`heads/ragged-float32-head: the document's head is not ${encoded}.`);
  const valuesShape = raggedValuesShape(shape, offsets);
  const byteLength = product(valuesShape) * ELEMENTS[element][1];
  const data = Uint8Array.from(reference);
  const state = (await Codec.parseStateAsync(data, 0, null, undefined, null)).value;
  if (!(state instanceof TensorHead) || !same(taggedState(state), headV(element, shape, offsets)) || state.byteLength !== byteLength)
    throw new Error("heads/ragged-float32-head: does not read back.");
  if (state.toString() !== "Ragged<Float32>[2,~,1024]" || state.descriptor.toString() !== "Tensor<Float32>[4000,1024]")
    throw new Error(`heads/ragged-float32-head: the library names it ${state} with values ${state.descriptor}.`);
  // Where a value is expected the same bytes are refused, by rule 4.
  if (!(await refuses(() => Codec.parse(data))) || !(await refuses(() => Codec.parseAsync(data, 0, null, undefined, null))))
    throw new Error("heads/ragged-float32-head: the library read a head as a value.");
  checked++;
  heads.push({ name: "ragged-float32-head", position: "value", dtype: DTYPES[element], shape, offsets, byteLength, hex: encoded });
}
{
  const name = "ragged-head-property-modified";
  const { element, shape, offsets } = CALL_HEAD;
  const entry = whole(7, "9", 3);
  const { action, resourceId, generation, revision, recordedAt, index } = entry;
  const reference = concat(
    [0x20 | action],
    tdu(
      LIST,
      concat(
        unsigned(BigInt(resourceId)),
        tdu(RAW_DATA, bytesOf(generation)),
        unsigned(BigInt(revision)),
        referenceDate(recordedAt),
        unsigned(BigInt(index)),
        referenceRaggedHead(element, shape, offsets),
      ),
    ),
  );
  const head = libHead(headV(element, shape, offsets).head);
  const body = Codec.compose([uint32(resourceId), Uint8Array.from(bytesOf(generation)), u64(BigInt(revision)), new Date(recordedAt), u16(index), head]);
  const composed = new Uint8Array(1 + body.length);
  composed[0] = 0x20 | action;
  composed.set(body, 1);
  const packet = agree(`heads/${name}`, reference, composed);
  const parsed = await Codec.parseNotificationAsync(Uint8Array.from(reference), 1, 5, null, undefined, null, true);
  if (parsed.length !== 6 || !(parsed[5] instanceof TensorHead) || !same(taggedState(parsed[5]), headV(element, shape, offsets)))
    throw new Error(`heads/${name}: does not parse back.`);
  if (!(await refuses(() => Codec.parse(Uint8Array.from(reference), 1)))) throw new Error(`heads/${name}: a value parser read the packet.`);
  checked++;
  heads.push({ name, position: "propertyModified", ...entry, dtype: DTYPES[element], shape, offsets, packet });
}

// headRejects: a ragged head in a list, and as the Value of a region notification (allowRagged false).
{
  const head = referenceRaggedHead(TOKENS.element, TOKENS.shape, TOKENS.offsets);
  const reason = "Ragged<Int32>[2,~] has 4 elements; only its offsets follow the descriptor.";
  const said = await thrown(() => Codec.parse(Uint8Array.from(head)));
  if (said !== reason) throw new Error(`headRejects: the library refuses a ragged head with ${JSON.stringify(said)}.`);
  await addHeadReject("ragged-head-in-list", tdu(LIST, concat(unsigned(1n), head)), reason);
  const bytes = tdu(LIST, concat(notificationStart, unsigned(0n), unsigned(1n), referenceUInt32List([0]), head));
  // The same bytes with a ragged head allowed there would read; the reader of a region notification does not allow it.
  if (await refuses(() => Codec.parseNotificationAsync(Uint8Array.from(bytes), 0, 7, null, undefined, null, true)))
    throw new Error("headRejects/ragged-head-as-the-value-of-a-region-notification: not a head where one is allowed.");
  await addHeadReject("ragged-head-as-the-value-of-a-region-notification", bytes, reason, 7);
}

// regions: a region of the values tensor, by RaggedTensor's copyRegion and assignRegion.
{
  const name = "ragged-values-region";
  const element = "Int32";
  const shape = [3, RAGGED, 2];
  const offsets = [[0, 2, 3, 5]];
  const valuesShape = raggedValuesShape(shape, offsets);
  const [offset, size] = [[1, 0], [3, 2]];
  const width = ELEMENTS[element][1];
  const wholeData = filled(element, valuesShape);
  const positions = referencePositions(valuesShape, offset, size);
  const patch = filled(element, size, 100);
  const region = new Uint8Array(positions.length * width);
  const after = Uint8Array.from(wholeData);
  positions.forEach((position, at) => {
    region.set(wholeData.subarray(position * width, (position + 1) * width), at * width);
    after.set(patch.subarray(at * width, (at + 1) * width), position * width);
  });
  const value = libRagged(element, shape, offsets, wholeData);
  const copied = value.copyRegion(offset, size);
  agree(`regions/${name} (copy)`, region, copied.toBytes());
  value.assignRegion(new TensorRegion(offset, libTensor(element, size, patch)));
  agree(`regions/${name} (assign)`, after, value.values.toBytes());
  if (!same(describeRagged(value).offsets, offsets)) throw new Error(`regions/${name}: a region changed the offsets.`);
  agree(`regions/${name} (copy after assign)`, region, copied.toBytes());
  regions.push({
    name,
    dtype: DTYPES[element],
    shape,
    offsets,
    offset,
    size,
    whole: hex(wholeData),
    region: hex(region),
    patch: hex(patch),
    after: hex(after),
  });
}

// regionRejects: one past the edge of the values tensor.
{
  const name = "ragged-one-past-the-edge";
  const { element, shape, offsets } = TOKENS;
  const [offset, size] = [[3], [2]];
  const message = `${withValues(TOKENS)} has no region of size [2] at offset [3].`;
  if (message !== "Ragged<Int32>[2,~] with values Tensor<Int32>[4] has no region of size [2] at offset [3].")
    throw new Error(`regionRejects/${name}: the message is not the document's.`);
  const value = libRagged(element, shape, offsets, TOKENS_DATA);
  for (const attempt of [
    () => value.copyRegion(offset, size),
    () => value.assignRegion(new TensorRegion(offset, libTensor(element, size, int32s(1, 2)))),
  ]) {
    const said = await thrown(attempt);
    if (said !== message) throw new Error(`regionRejects/${name}: the library says ${JSON.stringify(said)}.`);
  }
  checked++;
  regionRejects.push({ name, dtype: DTYPES[element], shape, offsets, offset, size, message });
}

// regionReads: rows read as one run of the values tensor, and a ragged value as the reply's region.
{
  const name = "ragged-rows-read";
  const { resourceId, index, age } = readOf(7, 4, 21);
  const element = "Int32";
  const shape = [3, RAGGED];
  const offsets = [[0, 2, 5, 6]];
  const rows = { first: 1, count: 2 };
  const valuesShape = raggedValuesShape(shape, offsets);
  // The reference run: rows [1, 3) are entries offsets[1] to offsets[3] of the values tensor.
  const offset = [offsets[0][rows.first]];
  const size = [offsets[0][rows.first + rows.count] - offsets[0][rows.first]];
  const run = raggedRowsRegion(shape, offsets.map((list) => Uint32Array.from(list)), rows.first, rows.count);
  if (!same(run.offset, offset) || !same(run.size, size) || !same(run.offsets.map((list) => Array.from(list)), [[0, 3, 4]]))
    throw new Error(`regionReads/${name}: the library's run is ${JSON.stringify(run)}.`);
  const wholeData = filled(element, valuesShape);
  const width = ELEMENTS[element][1];
  const region = wholeData.slice(offset[0] * width, (offset[0] + size[0]) * width);
  const request = agree(
    `regionReads/${name} (request)`,
    tdu(LIST, concat(unsigned(BigInt(resourceId)), unsigned(BigInt(index)), referenceUInt32List(offset), referenceUInt32List(size, true))),
    Codec.compose([uint32(resourceId), u16(index), typedList(t.u32, offset), typedList(t.u32, size)]),
  );
  const reply = agree(
    `regionReads/${name} (reply)`,
    tdu(LIST, concat(unsigned(BigInt(age)), tensorValue(element, size, region))),
    Codec.compose([u64(BigInt(age)), libRagged(element, shape, offsets, wholeData).copyRegion(offset, size)]),
  );
  // The rows the reply makes, with their offsets rebased.
  const answered = Codec.parse(Uint8Array.from(bytesOf(reply)));
  const rowsRead = new RaggedTensor(TruIdentifier[element], [rows.count, RAGGED], run.offsets, answered[1]);
  if (!same(describeRagged(rowsRead), describeRagged(libRagged(element, shape, offsets, wholeData).rows(rows.first, rows.count))))
    throw new Error(`regionReads/${name}: the rows read are not those of the value.`);
  checked++;
  regionReads.push({
    name,
    resourceId,
    index,
    dtype: DTYPES[element],
    shape,
    offsets,
    rows,
    whole: hex(wholeData),
    offset,
    size,
    age: String(age),
    request,
    region: hex(region),
    reply,
  });
}
{
  const name = "ragged-value-as-a-region-that-was-read";
  const { resourceId, index, age } = readOf(7, 4, 22);
  const { element, shape, offsets } = TOKENS;
  const [offset, size] = [[0], [4]];
  const request = agree(
    `regionReads/${name} (request)`,
    tdu(LIST, concat(unsigned(BigInt(resourceId)), unsigned(BigInt(index)), referenceUInt32List(offset), referenceUInt32List(size, true))),
    Codec.compose([uint32(resourceId), u16(index), typedList(t.u32, offset), typedList(t.u32, size)]),
  );
  const reply = agree(
    `regionReads/${name} (reply)`,
    tdu(LIST, concat(unsigned(BigInt(age)), raggedValue(element, shape, offsets, TOKENS_DATA))),
    Codec.compose([u64(BigInt(age)), libRagged(element, shape, offsets, TOKENS_DATA)]),
  );
  const answered = Codec.parse(Uint8Array.from(bytesOf(reply)));
  const message = raggedRegionValueMessage(answered[1]);
  if (message !== "The value of a region is a tensor, not Ragged<Int32>[2,~].") throw new Error(`regionReads/${name}: ${message}`);
  if ((await thrown(() => readRegionReply(answered))) !== message) throw new Error(`regionReads/${name}: the region reader takes it.`);
  checked++;
  regionReads.push({
    name,
    resourceId,
    index,
    dtype: DTYPES[element],
    shape,
    offsets,
    whole: hex(TOKENS_DATA),
    offset,
    size,
    age: String(age),
    request,
    reply,
    message,
  });
}

// regionWrites: rows written through SetRows, and two writes the node refuses.
{
  const name = "ragged-rows-write";
  const { resourceId, index, base, age, revision, generation, recordedAt } = writeOf(7, 4, 21, 21, 22);
  const element = "Int32";
  const shape = [3, RAGGED];
  const offsets = [[0, 2, 5, 6]];
  const rows = { first: 1, count: 2 };
  const valuesShape = raggedValuesShape(shape, offsets);
  const held = offsets.map((list) => Uint32Array.from(list));
  const run = raggedRowsRegion(shape, held, rows.first, rows.count);
  const offset = [offsets[0][rows.first]];
  const size = [offsets[0][rows.first + rows.count] - offsets[0][rows.first]];
  if (!same(run.offset, offset) || !same(run.size, size)) throw new Error(`regionWrites/${name}: the library's run is ${JSON.stringify(run)}.`);
  const width = ELEMENTS[element][1];
  const wholeData = filled(element, valuesShape);
  const patch = filled(element, size, 100);
  const after = Uint8Array.from(wholeData);
  after.set(patch, offset[0] * width);
  // The rows given keep the lengths: SetRows sends them as the region.
  const given = libRagged(element, [rows.count, RAGGED], [[0, 3, 4]], patch);
  if (raggedLengthMismatch([rows.count, RAGGED], run.offsets, given.offsets) !== null)
    throw new Error(`regionWrites/${name}: the library finds the lengths differ.`);
  const request = agree(
    `regionWrites/${name} (request)`,
    tdu(LIST, concat(unsigned(BigInt(resourceId)), unsigned(BigInt(index)), unsigned(BigInt(base)), referenceUInt32List(offset), tensorValue(element, size, patch))),
    Codec.compose([uint32(resourceId), u16(index), u64(BigInt(base)), typedList(t.u32, run.offset), given.values]),
  );
  const reply = agree(`regionWrites/${name} (reply)`, unsigned(BigInt(revision)), Codec.compose(u64(BigInt(revision))));
  const asked = Codec.parse(Uint8Array.from(bytesOf(request)));
  const value = libRagged(element, shape, offsets, wholeData);
  value.assignRegion(new TensorRegion(asked[3].map(Number), asked[4]));
  agree(`regionWrites/${name} (after)`, after, value.values.toBytes());
  const body = Codec.compose([
    uint32(resourceId),
    Uint8Array.from(bytesOf(generation)),
    u64(BigInt(revision)),
    new Date(recordedAt),
    u16(index),
    u64(BigInt(age)),
    typedList(t.u32, offset),
    asked[4],
  ]);
  const composed = new Uint8Array(1 + body.length);
  composed[0] = 0x22;
  composed.set(body, 1);
  const notification = agree(
    `regionWrites/${name} (notification)`,
    concat(
      [0x22],
      tdu(
        LIST,
        concat(
          unsigned(BigInt(resourceId)),
          tdu(RAW_DATA, bytesOf(generation)),
          unsigned(BigInt(revision)),
          referenceDate(recordedAt),
          unsigned(BigInt(index)),
          unsigned(BigInt(age)),
          referenceUInt32List(offset),
          tensorValue(element, size, patch),
        ),
      ),
    ),
    composed,
  );
  regionWrites.push({
    name,
    resourceId,
    index,
    dtype: DTYPES[element],
    shape,
    offsets,
    rows,
    whole: hex(wholeData),
    offset,
    size,
    patch: hex(patch),
    base,
    age,
    generation,
    revision,
    recordedAt,
    request,
    reply,
    after: hex(after),
    notification,
  });
}
{
  const name = "ragged-wrong-element-write";
  const { resourceId, index, age } = writeOf(7, 4, null, 21, 22);
  const { element, shape, offsets } = TOKENS;
  const [offset, size] = [[0], [2]];
  const patch = filled("Float32", size, 100);
  const request = agree(
    `regionWrites/${name} (request)`,
    tdu(LIST, concat(unsigned(BigInt(resourceId)), unsigned(BigInt(index)), [0x00], referenceUInt32List(offset), tensorValue("Float32", size, patch))),
    Codec.compose([uint32(resourceId), u16(index), null, typedList(t.u32, offset), libTensor("Float32", size, patch)]),
  );
  const message = `Property \`Tokens\` is ${withValues(TOKENS)} and cannot take a region of Tensor<Float32>.`;
  if (message !== "Property `Tokens` is Ragged<Int32>[2,~] with values Tensor<Int32>[4] and cannot take a region of Tensor<Float32>.")
    throw new Error(`regionWrites/${name}: the message is not the document's.`);
  if (libRagged(element, shape, offsets, TOKENS_DATA).describeWithValues() !== withValues(TOKENS))
    throw new Error(`regionWrites/${name}: the library names the value otherwise.`);
  checked++;
  regionWrites.push({
    name,
    resourceId,
    index,
    dtype: DTYPES[element],
    shape,
    offsets,
    whole: hex(TOKENS_DATA),
    offset,
    size,
    patchDtype: DTYPES.Float32,
    patch: hex(patch),
    base: null,
    age,
    request,
    message,
  });
}
{
  const name = "ragged-value-as-a-written-region";
  const { resourceId, index, age } = writeOf(7, 4, null, 21, 22);
  const { element, shape, offsets } = TOKENS;
  const offset = [0];
  const request = agree(
    `regionWrites/${name} (request)`,
    tdu(LIST, concat(unsigned(BigInt(resourceId)), unsigned(BigInt(index)), [0x00], referenceUInt32List(offset), raggedValue(element, shape, offsets, TOKENS_DATA))),
    Codec.compose([uint32(resourceId), u16(index), null, typedList(t.u32, offset), libRagged(element, shape, offsets, TOKENS_DATA)]),
  );
  const asked = Codec.parse(Uint8Array.from(bytesOf(request)));
  if (!(asked[4] instanceof RaggedTensor)) throw new Error(`regionWrites/${name}: the request does not parse.`);
  const message = raggedRegionValueMessage(asked[4]);
  if (message !== "The value of a region is a tensor, not Ragged<Int32>[2,~].") throw new Error(`regionWrites/${name}: ${message}`);
  checked++;
  regionWrites.push({
    name,
    resourceId,
    index,
    dtype: DTYPES[element],
    shape,
    offsets,
    whole: hex(TOKENS_DATA),
    offset,
    base: null,
    age,
    request,
    message,
  });
}

// notifications: whole ragged values; one with no element, which a head position reads as a value.
async function addRaggedNotification(name, entry, element, shape, offsets, data) {
  const { action, resourceId, generation, revision, recordedAt, index } = entry;
  const reference = concat(
    [0x20 | action],
    tdu(
      LIST,
      concat(
        unsigned(BigInt(resourceId)),
        tdu(RAW_DATA, bytesOf(generation)),
        unsigned(BigInt(revision)),
        referenceDate(recordedAt),
        unsigned(BigInt(index)),
        raggedValue(element, shape, offsets, data),
      ),
    ),
  );
  const body = Codec.compose([uint32(resourceId), Uint8Array.from(bytesOf(generation)), u64(BigInt(revision)), new Date(recordedAt), u16(index), libRagged(element, shape, offsets, data)]);
  const composed = new Uint8Array(1 + body.length);
  composed[0] = 0x20 | action;
  composed.set(body, 1);
  const packet = agree(`notifications/${name}`, reference, composed);
  // Read where the value may be a head, as a proxy reads it.
  const parsed = await Codec.parseNotificationAsync(Uint8Array.from(reference), 1, 5, null, undefined, null, true);
  if (parsed.length !== 6 || !same(taggedValue(parsed[5]), raggedTagRaw(element, shape, offsets, data)))
    throw new Error(`notifications/${name}: does not parse back.`);
  checked++;
  notifications.push({ name, ...entry, dtype: DTYPES[element], shape, offsets, data: hex(data), packet });
}
await addRaggedNotification("whole-ragged-int32", whole(7, "10", 4), TOKENS.element, TOKENS.shape, TOKENS.offsets, TOKENS_DATA);
await addRaggedNotification("whole-ragged-all-rows-empty", whole(7, "11", 4), "Int32", [3, RAGGED], [[0, 0, 0, 0]], []);

// reattach: a property as a ragged value and one as a ragged head, and a delta of a values tensor.
await addReattachReply(
  "ragged-delta",
  reattachReply(
    30,
    false,
    [
      indexedState(0, 30, headV(CALL_HEAD.element, CALL_HEAD.shape, CALL_HEAD.offsets)),
      indexedState(1, 29, raggedTagRaw(TOKENS.element, TOKENS.shape, TOKENS.offsets, TOKENS_DATA)),
    ],
    // Property 4 is Ragged<Int32>[3,~] with offsets 0 2 5 6: a box of its values tensor, [6].
    { regions: [deltaOf(4, 28, 21, [boxOf("Int32", [2], [3])])] },
  ),
);

// leasedCalls and leasedReplies: the call of docs/tensor-ragged.md, "Heads", and a result leased as 1.
{
  const RAGGED_CALL = "6005000000" + "4a28" + "0807" + "0800" + "4a1d" + "881b4a0a0302000000feffffff00040000" + "00000000dc050000a00f0000" + "8803480802";
  const packet = await addLeasedCall("ragged-leased", {
    target: INVOKE_7_0,
    args: at0(leaseV(2, CALL_HEAD.element, CALL_HEAD.shape, CALL_HEAD.offsets)),
  });
  if (packet !== RAGGED_CALL) throw new Error(`leasedCalls/ragged-leased: the document has ${RAGGED_CALL}, the rules give ${packet}.`);
  await addLeasedReply("ragged-leased", { value: leaseV(1, CALL_HEAD.element, CALL_HEAD.shape, CALL_HEAD.offsets) });
}

// leaseReads: a read of the values tensor of a ragged lease.
await addLeaseRead("ragged-values-read", { leaseId: 3, callbackId: 12 }, "Float32", [2, RAGGED, 2], [1, 0], [2, 2], true, [[0, 1, 3]]);

// leaseScripts: a read outside the values tensor of a ragged lease.
{
  const head = libHead(headV(CALL_HEAD.element, CALL_HEAD.shape, CALL_HEAD.offsets).head);
  addLeaseScript("ragged-region-outside-the-values", {
    side: "owner",
    opened: false,
    leases: [{ leaseId: 1, ...CALL_HEAD }],
    steps: [{ from: "peer", packet: readPacket(1, [0, 0], [1, 2048]) }],
    expect: {
      kind: "error",
      on: "reply",
      errorType: "Exception",
      code: CODES.exception.RuntimeException,
      message: LeaseErrors.leaseRegion(1, head, [0, 0], [1, 2048]),
    },
  });
  if (
    leaseScripts.at(-1).expect.message !==
    "Lease 1 is Ragged<Float32>[2,~,1024] with values Tensor<Float32>[4000,1024] and has no region of size [1,2048] at offset [0,0]."
  )
    throw new Error("leaseScripts/ragged-region-outside-the-values: the message is not the document's.");
}

// leaseChoices: ragged items, sized by their content length; sender rule 6.
/** Reference choice with offsets, by the rules of docs/tensor-ragged.md, "Leases". */
function referenceRaggedChoice(byteLengths, offsetBytes, limits) {
  const half = Math.floor(limits.maximumPacketSize / 2);
  const leased = byteLengths.map(() => false);
  const tooLarge = (bytes) =>
    (limits.maximumAllocationSize > 0 && bytes > limits.maximumAllocationSize) ||
    (limits.maximumPacketSize > 0 && bytes > half);
  if (offsetBytes.some(tooLarge)) return { leased, refused: true };
  const content = byteLengths.map((bytes, at) => bytes + offsetBytes[at]);
  byteLengths.forEach((bytes, at) => {
    leased[at] =
      bytes > 0 &&
      ((limits.maximumAllocationSize > 0 && content[at] > limits.maximumAllocationSize) ||
        (limits.inlineTensorLimit > 0 && content[at] > limits.inlineTensorLimit));
  });
  // Inline: the content of what is not leased, and the offsets of what is.
  const inlineTotal = () =>
    byteLengths.reduce((sum, bytes, at) => sum + (leased[at] ? offsetBytes[at] : content[at]), limits.alreadyInline);
  if (limits.maximumPacketSize > 0)
    while (inlineTotal() > half) {
      let largest = -1;
      byteLengths.forEach((bytes, at) => {
        if (!leased[at] && bytes > 0 && (largest < 0 || content[at] > content[largest])) largest = at;
      });
      if (largest < 0) return { leased, refused: offsetBytes.reduce((a, b) => a + b, 0) > half };
      leased[largest] = true;
    }
  return { leased, refused: false };
}
function addRaggedLeaseChoice(name, [maximumAllocationSize, maximumPacketSize, inlineTensorLimit, alreadyInline = 0], byteLengths, offsetBytes) {
  const limits = { maximumAllocationSize, maximumPacketSize, inlineTensorLimit, alreadyInline };
  const reference = referenceRaggedChoice(byteLengths, offsetBytes, limits);
  const plan = planLeases(byteLengths, offsetBytes, limits);
  if (!same(plan, reference)) throw new Error(`leaseChoices/${name}: the library gives ${JSON.stringify(plan)}.`);
  checked++;
  leaseChoices.push({ name, limits, byteLengths, offsetBytes, leased: reference.leased, ...(reference.refused ? { refused: true } : {}) });
  return reference;
}
// Leased first, its 220 bytes of offsets still inline: the tensor after it is leased too.
if (!same(addRaggedLeaseChoice("ragged-offsets-count", [0, 1000, 0], [600, 300], [220, 0]).leased, [true, true]))
  throw new Error("leaseChoices/ragged-offsets-count: the offsets do not count.");
addRaggedLeaseChoice("ragged-offsets-alone-too-large", [0, 1000, 0], [4000], [600]);
addRaggedLeaseChoice("ragged-all-leased-offsets-pass-half", [0, 1000, 0], [1000, 1000], [300, 300]);
addRaggedLeaseChoice("ragged-no-elements-stays-inline", [0, 1000, 100], [0], [200]);

// journalScripts: a whole ragged value, two regions of its values tensor, a discard that folds a
// region into the base, and a whole value with new offsets.
addJournalScript("ragged-history", 2, ROOMY, GENERATION, (s) => {
  s.ragged(0, "Int32", [2, RAGGED], [[0, 3, 5]]);
  s.region(0, [1], [2], 10);
  s.region(0, [3], [2], 20);
  s.ragged(0, "Int32", [3, RAGGED], [[0, 1, 3, 5]], 30);
});

// ---- session tokens (docs/session-token.md of esiur-dotnet) ------------------------
//
// Byte strings are hex. `tokenDerivations`: the id as text, and what the key of a session and the
// id give: the secret the client keeps and the verifier the node keeps. `tokenIdRejects`: texts
// that are not the one text of an id.
//
// `tokenHandshakes`: the three AuthenticationData values of a token-sha3-v1 handshake, composed,
// with the nonces given, and the session key both sides end with.
//
// `tokenRequests`: requests of `Token`. `arguments` are what they say, `composed` whether a client
// composes these bytes for them, and `error` the name of the exception code a node with a token
// store answers them with whatever its state, null when the arguments are accepted (the answer
// then depends on the node). `tokenReplies`: the replies, with `id` and `expiry`, or `count`.

const {
  AuthenticationDirection, AuthenticationMode, PasswordAuthenticationHandler, PasswordAuthenticationProvider, PasswordHash,
  SessionToken, SessionTokenCredentialProvider,
  decodeSessionTokenId, deriveSessionTokenSecret, deriveSessionTokenVerifier, encodeSessionTokenId,
} = lib;
if (EpPacketRequest.Token !== 0xd) throw new Error(`The library's Token is ${EpPacketRequest.Token}.`);

const sha3 = (bits, ...parts) => [...createHash(`sha3-${bits}`).update(Buffer.from(concat(...parts))).digest()];
const utf8 = (text) => [...Buffer.from(text, "utf8")];
const counting = (first, length) => Array.from({ length }, (_, i) => first + i);
const fromHex = (text) => [...Buffer.from(text, "hex")];
const referenceText = (text) => tdu(STRING, utf8(text));

const tokenDerivations = [];
function addTokenDerivation(name, sessionKey, idBytes) {
  const id = Buffer.from(idBytes).toString("base64url");
  const secret = sha3(256, utf8("esiur-session-token-v1"), sessionKey, idBytes);
  const verifier = sha3(256, utf8("esiur-token-verifier-v1"), secret);
  const bytes = Uint8Array.from(idBytes);
  if (encodeSessionTokenId(bytes) !== id || hex(decodeSessionTokenId(id)) !== hex(idBytes))
    throw new Error(`tokenDerivations/${name}: the library writes the id ${encodeSessionTokenId(bytes)}.`);
  agree(`tokenDerivations/${name} (secret)`, secret, deriveSessionTokenSecret(Uint8Array.from(sessionKey), bytes));
  agree(`tokenDerivations/${name} (verifier)`, verifier, deriveSessionTokenVerifier(Uint8Array.from(secret)));
  const entry = { name, sessionKey: hex(sessionKey), idBytes: hex(idBytes), id, secret: hex(secret), verifier: hex(verifier) };
  tokenDerivations.push(entry);
  return entry;
}
const TOKEN = addTokenDerivation("document", counting(0, 64), fromHex("fbffbf00112233445566778899aabbcc"));
addTokenDerivation("zeros", new Array(64).fill(0), new Array(16).fill(0));
addTokenDerivation("ones", new Array(64).fill(0xff), new Array(16).fill(0xff));
addTokenDerivation("a-key-of-32-bytes", counting(0x80, 32), counting(0x10, 16));
// The values of the document, computed before this section was written.
if (TOKEN.id !== "-_-_ABEiM0RVZneImaq7zA"
  || TOKEN.secret !== "973db98266eaf86831a7940d5ab4d88698a922bd54fc288e1929e70fc1ab77e6"
  || TOKEN.verifier !== "c76f38ba14598e10038d709748e9a8b69c8aa6edd1dfd2fb3df6e161102fb4e2")
  throw new Error("tokenDerivations/document: not the values of the document.");

const tokenIdRejects = [];
for (const [name, text] of [
  ["empty", ""],
  ["21-characters", TOKEN.id.slice(0, 21)],
  ["23-characters", `${TOKEN.id}A`],
  ["padded", `${TOKEN.id}==`],
  ["padding-in-place", `${TOKEN.id.slice(0, 21)}=`],
  ["base64-not-base64url", "+/+/ABEiM0RVZneImaq7zA"],
  ["bits-beyond-16-bytes", `${TOKEN.id.slice(0, 21)}B`],
  ["another-character", `${TOKEN.id.slice(0, 21)}.`],
  ["a-space-before", ` ${TOKEN.id.slice(1)}`],
]) {
  if (/^[A-Za-z0-9_-]{21}[AQgw]$/.test(text) || decodeSessionTokenId(text) !== null)
    throw new Error(`tokenIdRejects/${name}: this is an id.`);
  checked++;
  tokenIdRejects.push({ name, text });
}

const tokenHandshakes = [];
function addTokenHandshake(name, token, initiatorNonce, responderNonce) {
  const verifier = fromHex(token.verifier);
  const raw = (bytes) => tdu(RAW_DATA, bytes);
  const references = [
    concat(raw(initiatorNonce), referenceText(token.id)),
    concat(raw(responderNonce), raw([]), raw(sha3(256, responderNonce, verifier, initiatorNonce))),
    raw(sha3(256, initiatorNonce, verifier, responderNonce)),
  ].map((items) => tdu(LIST, items));
  const sessionKey = sha3(512, utf8(token.id), verifier, initiatorNonce, responderNonce);

  class Node extends PasswordAuthenticationProvider {
    getHostedAccountCredential() {
      return new PasswordHash(Uint8Array.from(verifier), new Uint8Array());
    }
  }
  const side = (direction, provider, nonce) =>
    new PasswordAuthenticationHandler(
      AuthenticationMode.InitializerIdentity, direction, null, null, null, "test", provider, Uint8Array.from(nonce));
  const credential = new SessionToken(token.id, Uint8Array.from(fromHex(token.secret)), new Date("2026-12-14T20:00:00Z"));
  const initiator = side(AuthenticationDirection.Initiator, new SessionTokenCredentialProvider(credential), initiatorNonce);
  const responder = side(AuthenticationDirection.Responder, new Node(), responderNonce);
  const first = initiator.process(null);
  const second = responder.process(first.authenticationData);
  const third = initiator.process(second.authenticationData);
  const last = responder.process(third.authenticationData);
  const messages = [first, second, third].map((step, at) =>
    agree(`tokenHandshakes/${name} (${at + 1})`, references[at], Codec.compose(step.authenticationData)));
  agree(`tokenHandshakes/${name} (initiator's key)`, sessionKey, third.sessionKey);
  agree(`tokenHandshakes/${name} (responder's key)`, sessionKey, last.sessionKey);
  tokenHandshakes.push({
    name, domain: "test", id: token.id, secret: token.secret, verifier: token.verifier,
    initiatorNonce: hex(initiatorNonce), responderNonce: hex(responderNonce), messages, sessionKey: hex(sessionKey),
  });
}
addTokenHandshake("document", TOKEN, counting(0x20, 20), counting(0x40, 20));
addTokenHandshake("zeros", tokenDerivations[1], new Array(20).fill(0), new Array(20).fill(0xff));

const tokenRequests = [];
/** An argument as the fixture says it: a number, a string, a boolean or null. */
const referenceTokenItem = (value) =>
  value === null ? [0x00]
    : typeof value === "string" ? referenceText(value)
      : typeof value === "boolean" ? [value ? TRUE : FALSE]
        : unsigned(BigInt(value));
/** The rules of the document, "Request: `Token`" and "Wire", 6 to 8: what any node refuses. */
function tokenRequestIsRefused(items) {
  const integer = (value) => typeof value === "number";
  const [action, argument, label] = items;
  if (!integer(action) || action > 2) return true;
  if (action > 0) return items.length < 2 || !(argument === null || typeof argument === "string");
  return items.length < 3
    || !(argument === null || (integer(argument) && argument >= 1 && argument <= 0xffffffff))
    || !(label === null || (typeof label === "string" && label.length <= 128));
}
function addTokenRequest(name, items, { composed = false, bytes } = {}) {
  const callbackId = 7;
  const reference = referenceRequest(
    EpPacketRequest.Token, callbackId,
    tdu(LIST, bytes ?? items.flatMap(referenceTokenItem)));
  const packet = hex(reference);
  if (composed) {
    const [action, argument, ...rest] = items;
    const values = [u8(action), typeof argument === "number" ? uint32(argument) : argument, ...rest];
    agree(`tokenRequests/${name}`, reference, EpPacket.composeRequest(EpPacketRequest.Token, callbackId, Codec.compose(values)));
  } else checked++;
  const error = tokenRequestIsRefused(items) ? "ParseError" : null;
  if (composed && error) throw new Error(`tokenRequests/${name}: a client does not send what is refused.`);
  tokenRequests.push({ name, callbackId, arguments: items, composed, error, packet });
}
addTokenRequest("issue", [0, 28800, "Chrome on Windows"], { composed: true });
addTokenRequest("issue-node-default", [0, null, null], { composed: true });
addTokenRequest("issue-shortest", [0, 1, null], { composed: true });
addTokenRequest("issue-longest", [0, 0xffffffff, "\u00e9\u4e2d\ud83d\ude00"], { composed: true });
addTokenRequest("issue-label-of-128", [0, 60, "x".repeat(128)], { composed: true });
addTokenRequest("renew", [1, TOKEN.id], { composed: true });
addTokenRequest("renew-own", [1, null], { composed: true });
addTokenRequest("revoke", [2, TOKEN.id], { composed: true });
addTokenRequest("revoke-own", [2, null], { composed: true });
// Read at any width, signed or not, and whatever follows.
addTokenRequest("issue-lifetime-as-int64", [0, 60, null], { bytes: concat(unsigned(0n), [0x21, ...littleEndian(60n, 8)], [0x00]) });
addTokenRequest("issue-with-more", [0, 60, null, "a later item", 42]);
addTokenRequest("renew-with-more", [1, null, "a later item"]);
for (const [name, items] of [
  ["no-arguments", []],
  ["unknown-action", [3, null, null]],
  ["action-as-text", ["issue", null, null]],
  ["issue-too-few", [0, 60]],
  ["issue-lifetime-0", [0, 0, null]],
  ["issue-lifetime-above-the-bound", [0, 0x100000000, null]],
  ["issue-lifetime-as-text", [0, "an hour", null]],
  ["issue-lifetime-as-boolean", [0, true, null]],
  ["issue-label-not-text", [0, null, 5]],
  ["issue-label-of-129", [0, null, "x".repeat(129)]],
  ["renew-too-few", [1]],
  ["renew-id-not-text", [1, 5]],
  ["revoke-too-few", [2]],
  ["revoke-id-not-text", [2, 5]],
]) {
  addTokenRequest(name, items);
  if (tokenRequests.at(-1).error === null) throw new Error(`tokenRequests/${name}: this is accepted.`);
}

const tokenReplies = [];
function addTokenReply(name, { id, expiry, count }) {
  const callbackId = 7;
  const items = count === undefined ? concat(referenceText(id), referenceDate(expiry)) : unsigned(BigInt(count));
  const packet = agree(
    `tokenReplies/${name}`,
    referenceReply(CODES.reply.Completed, callbackId, tdu(LIST, items)),
    EpPacket.composeReply(EpPacketReply.Completed, callbackId, Codec.compose(count === undefined ? [id, new Date(expiry)] : [uint32(count)])));
  tokenReplies.push({ name, callbackId, ...(count === undefined ? { id, expiry } : { count }), packet });
}
addTokenReply("issued", { id: TOKEN.id, expiry: "2026-12-14T20:00:00.000Z" });
addTokenReply("issued-to-the-millisecond", { id: tokenDerivations[1].id, expiry: "2099-12-31T23:59:59.999Z" });
addTokenReply("revoked", { count: 1 });
addTokenReply("revoked-none", { count: 0 });

const sections = {
  descriptors,
  tensors,
  floatLists,
  floatMaps,
  tensorLists,
  rejects,
  json,
  jsonNested,
  jsonRejects,
  jsonReads,
  float8Narrowing,
  regions,
  regionRejects,
  notifications,
  journalReplies,
  journalScripts,
  journalRejects,
  heads,
  headRejects,
  chunkPlans,
  regionLogs,
  regionReads,
  regionWrites,
  reattach,
  leasedCalls,
  leasedReplies,
  leaseReads,
  leaseChoices,
  leaseRejects,
  leaseScripts,
  callDeadlines,
  streamItems,
  streamItemRejects,
  pulls,
  pullRejects,
  wellKnown,
  quantized,
  quantizedAccepts,
  quantizedRejects,
  quantizedFields,
  raggedDescriptors,
  ragged,
  raggedRejects,
  raggedAccepts,
  raggedJson,
  raggedCasting,
  tokenDerivations,
  tokenIdRejects,
  tokenHandshakes,
  tokenRequests,
  tokenReplies,
};
for (const [section, entries] of Object.entries(sections))
  if (new Set(entries.map((entry) => entry.name)).size !== entries.length)
    throw new Error(`${section}: two entries have the same name.`);

// The file is ASCII: a character outside it is written as its escape, which reads back the same.
const ascii = (text) =>
  text.replace(/[^ -~]/g, (character) => "\\u" + character.charCodeAt(0).toString(16).padStart(4, "0"));

const lines = ["{"];
lines.push('  "fixtureVersion": 1,');
lines.push('  "protocolVersion": 2,');
lines.push('  "producer": "esiur-ts",');
lines.push('  "encoding": "tensor",');
const names = Object.keys(sections);
names.forEach((name, index) => {
  lines.push(`  ${JSON.stringify(name)}: [`);
  const entries = sections[name];
  entries.forEach((entry, at) => {
    lines.push(`    ${ascii(JSON.stringify(entry))}${at === entries.length - 1 ? "" : ","}`);
  });
  lines.push(`  ]${index === names.length - 1 ? "" : ","}`);
});
lines.push("}");

const target = fileURLToPath(new URL("../test/conformance/fixtures/tensor-v1.json", import.meta.url));
mkdirSync(dirname(target), { recursive: true });
writeFileSync(target, lines.join("\n") + "\n");

const counts = names.map((name) => `${sections[name].length} ${name}`).join(", ");
console.log(`Wrote ${target}`);
console.log(`${counts}; ${checked} vectors checked against the library.`);
