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

import { mkdirSync, writeFileSync } from "node:fs";
import { dirname } from "node:path";
import { fileURLToPath } from "node:url";

const lib = await import(new URL("../dist/index.js", import.meta.url).href);
const { Codec, Tensor, TensorRegion, Tru, TruIdentifier, TruTensor, t, typedList, typedMap, u8, u16, u32: uint32, u64 } = lib;
const { ResourceCursor, ResourceJournalBuffer, ResourceJournalEntryKind, Uuid } = lib;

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

/** Raw little-endian elements. Float16 values and `bits` are IEEE-754 bit patterns. */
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
        view.setUint8(at, value);
        break;
      case "Int8":
        view.setInt8(at, value);
        break;
      case "UInt16":
      case "Float16":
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

/** Sample values per element, repeated to fill a tensor. Float16 entries are bit patterns. */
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

/** NaN with a payload, +Infinity, -Infinity, -0.0 and the smallest subnormal, as bit patterns. */
const SPECIALS = {
  Float16: [0x7e2a, 0x7c00, 0xfc00, 0x8000, 0x0001],
  Float32: [0x7fc12345, 0x7f800000, 0xff800000, 0x80000000, 0x00000001],
  Float64: [
    0x7ff8000000012345n,
    0x7ff0000000000000n,
    0xfff0000000000000n,
    0x8000000000000000n,
    0x0000000000000001n,
  ],
};
for (const element of ["Float16", "Float32", "Float64"])
  addTensor(
    `${element.toLowerCase()}-special-values`,
    element,
    [5],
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
addTensorList("int64-equal-rank0", "Int64", [item("Int64", [], 2), item("Int64", [], 3)]);
addTensorList("uint8-equal-empty-shapes", "UInt8", [item("UInt8", [0]), item("UInt8", [0])]);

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
const FLOAT_FORMATS = { Float16: [5, 10], Float32: [8, 23], Float64: [11, 52] };

/**
 * Reference conversion of a binary64 number to the bits of an IEEE-754 binary
 * format, rounding to nearest with ties to even, in exact integer arithmetic.
 * A magnitude that rounds past the largest finite value is an infinity. It
 * converts in one step: going through binary32 on the way to binary16 would
 * round twice.
 */
function referenceFloatBits(value, exponentBits, fractionBits) {
  if (Number.isNaN(value)) throw new Error("A JSON number is never NaN.");
  const raw = new DataView(new ArrayBuffer(8));
  raw.setFloat64(0, value);
  const bits = raw.getBigUint64(0);
  const sign = (bits >> 63n) << BigInt(exponentBits + fractionBits);
  const allOnes = (1n << BigInt(exponentBits)) - 1n;
  const infinity = sign | (allOnes << BigInt(fractionBits));
  const exponentField = Number((bits >> 52n) & 0x7ffn);
  const fractionField = bits & 0xfffffffffffffn;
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
  if (biased >= Number(allOnes)) return infinity;
  return sign | (BigInt(biased) << BigInt(fractionBits)) | (scaled - implicit);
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
for (const element of ["Float16", "Float32", "Float64"])
  addJson(`${element.toLowerCase()}-special-values`, element, [5], elements(element, SPECIALS[element], true));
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
};

/** The elements that values of NESTED stand for, by the encoder of the binary sections. */
function nestedElements(element, values) {
  if (element === "Float16")
    return elements(
      element,
      values.map((value) => SAMPLES.Float16[NESTED.Float16.indexOf(value)]),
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

/** Tensor bytes of a value: what a journal counts against its bound on bytes. */
const tensorBytesOfV = (value) => ("text" in value ? 0 : (value.tensor ?? value.region).data.length / 2);

/** Reference encoding of a value. A region is the list [Offset, Value] of the notification. */
function referenceValue(value) {
  if ("text" in value) return tdu(STRING, [...Buffer.from(value.text, "utf8")]);
  if ("tensor" in value)
    return tensorValue(ELEMENT_OF_DTYPE[value.tensor.dtype], value.tensor.shape, bytesOf(value.tensor.data));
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

/** The value as the library holds it in a journal entry. */
function libValue(value) {
  if ("text" in value) return value.text;
  if ("tensor" in value) return tensorOfV(value.tensor);
  return new TensorRegion(value.region.offset, tensorOfV(value.region));
}

/** A value the library gives, as a tagged value. */
function taggedValue(value) {
  if (typeof value === "string") return textV(value);
  if (value instanceof Tensor) return tensorV(TruIdentifier[value.element], [...value.shape], value.toBytes());
  if (value instanceof TensorRegion)
    return regionV(
      [...value.offset],
      TruIdentifier[value.value.element],
      [...value.value.shape],
      value.value.toBytes(),
    );
  throw new Error("A journal value here is a tensor, a region or a text.");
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
      push("region", memberIndex, retain, regionV(offset, tensor.element, size, patch), {
        dtype: DTYPES[tensor.element],
        shape: tensor.shape,
        data: hex(tensor.data),
      });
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
        wholes.set(step.memberIndex, step.value.tensor ?? {});
      } else if (step.op === "region") {
        const known = wholes.get(step.memberIndex);
        const region = step.value.region;
        if (known?.shape && known.dtype === region.dtype && referenceFits(known.shape, region.offset, region.shape))
          kind = 2;
        else {
          // Nothing recorded that the region is part of: the whole value is recorded.
          kind = 0;
          value = { tensor: step.whole };
          wholes.set(step.memberIndex, step.whole);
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
              value: last.op === "whole" ? last.value : { tensor: last.whole },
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
    if (step.whole) entry.wholeValue = tensorOfV(step.whole);
    if (journal.appendJournalEntry(resource, entry, step.retain) !== true) fail(`step ${step.revision}`);
    // The node goes on changing its tensors in place; the journal must not follow.
    for (const tensor of [step.op === "whole" ? entry.value : undefined, entry.wholeValue])
      if (tensor instanceof Tensor) new Uint8Array(tensor.data.buffer).fill(0xee);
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
  regions,
  regionRejects,
  notifications,
  journalReplies,
  journalScripts,
  journalRejects,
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
