import { Tdu } from "./Tdu.js";
import { TduIdentifier } from "./TduIdentifier.js";
import { TduClass } from "./TduClass.js";
import { ParsedTdu } from "./ParsedTdu.js";
import * as D from "./DataDeserializer.js";
import { Decimal128 } from "./Decimal128.js";
import { Uuid } from "./Uuid.js";
import { merge } from "./DC.js";
import { Tru, TruComposite, TruTypeDef, canUseTypeOfTarget, type RemoteTypeDefResolver } from "./Tru.js";
import { Tensor } from "./Tensor.js";
import { RaggedTensor } from "./RaggedTensor.js";
import { TensorHead } from "./TensorHead.js";
import { TensorSource, misplacedSource } from "./TensorSource.js";
import { RemoteParserLimitException, ensureValueDepth } from "./ParserGuard.js";
import { LeaseRef } from "./LeaseRef.js";
import { castContained, isCastDeclaration } from "./TensorCast.js";
import { TruIdentifier } from "./TruIdentifier.js";
import {
  TypedList,
  TypedMap,
  TypedTuple,
  tupleIdentifier,
  type TypedListValues,
} from "./descriptors.js";
import { IndexedStructure } from "./IndexedStructure.js";
import { TypeDefInfo } from "./types/TypeDefInfo.js";
import {
  GroupInt16Codec,
  GroupInt32Codec,
  GroupInt64Codec,
  GroupUInt16Codec,
  GroupUInt32Codec,
  GroupUInt64Codec,
} from "./gvwie/index.js";
import {
  Int8,
  UInt8,
  Int16,
  UInt16,
  Int32,
  UInt32,
  Int64,
  UInt64,
  Float32,
  Char16,
} from "./widths.js";
import * as S from "./DataSerializer.js";
import {
  ensureRemoteCollectionCount,
  ensureRemotePacketSize,
} from "./ParserGuard.js";

/**
 * Self-describing value codec (port of C# `Codec`). Encodes a value to its
 * type-prefixed TDU representation.
 *
 * Type mapping for bare JS values:
 *  - `null`/`undefined` → Null
 *  - `boolean` → True/False
 *  - `number` → C# `double` semantics (narrowed; integral → smallest int)
 *  - `bigint` → C# `long` semantics (narrowed)
 *  - `string` → String
 *  - `Date` → DateTime, `Uuid` → UUID, `Decimal128` → Decimal128
 *  - width wrappers (`u8`, `i32`, `f32`, …) pin an explicit wire width
 *
 * Collections, maps, records and resources require the type registry and
 * connection context and are added in the Phase 2 continuation.
 *
 * A {@link LeaseRef} composes only inside {@link composeLeased}, as its head.
 */
export function composeInternal(
  value: unknown,
  warehouse: unknown = null,
  connection: unknown = null,
): Tdu {
  if (leaseScope !== null) return composeInLeaseScope(leaseScope, value, warehouse, connection);
  if (value instanceof LeaseRef)
    throw new Error("A leased tensor is composed only as an argument of a call or as the value of a Leased reply.");
  return composeValue(value, warehouse, connection);
}

// ---- leased values (docs/tensor-arguments.md) ---------------------------------

interface LeaseScope {
  /** The lease ids of the heads written so far, in byte order. */
  readonly ids: number[];
  /** For every value being composed, outermost first: the heads written directly inside it. */
  readonly frames: number[];
}

let leaseScope: LeaseScope | null = null;

const MISPLACED_LEASE =
  "A leased tensor is an argument, the value of a Leased reply, or a field or element of a record or tuple that is one; it cannot be inside anything else.";

/**
 * Composes the values `compose` composes through {@link composeInternal} where a leased value
 * may be (docs/tensor-arguments.md, "Where a head is valid"): each such value may be a
 * {@link LeaseRef}, or a record or tuple with `LeaseRef` fields or elements, and nothing deeper.
 * A `LeaseRef` is written as its head, always in the complete typed form; a `TensorHead` that
 * is no lease is refused. The ids come back in the order of the heads in the bytes.
 *
 * @internal
 */
export function composeLeased<T>(compose: () => T): { result: T; leases: number[] } {
  const outer = leaseScope;
  const scope: LeaseScope = { ids: [], frames: [] };
  leaseScope = scope;
  try {
    return { result: compose(), leases: scope.ids };
  } finally {
    leaseScope = outer;
  }
}

function composeInLeaseScope(scope: LeaseScope, value: unknown, warehouse: unknown, connection: unknown): Tdu {
  const depth = scope.frames.length;
  if (value instanceof LeaseRef) {
    if (depth > 1) throw new Error(MISPLACED_LEASE);
    // One level down: the value around it has to be a record or a tuple, checked when it ends.
    if (depth === 1) scope.frames[0]++;
    scope.ids.push(value.leaseId);
    return S.tensorHeadComposer(value.head, connection);
  }
  if (value instanceof TensorHead)
    throw new Error("A tensor head that no lease serves is neither an argument nor a returned value.");

  scope.frames.push(0);
  let heads = 0;
  let tdu: Tdu;
  try {
    tdu = composeValue(value, warehouse, connection);
  } finally {
    heads = scope.frames.pop() ?? 0;
  }
  if (heads > 0 && !(depth === 0 && holdsMembers(tdu))) throw new Error(MISPLACED_LEASE);
  return tdu;
}

/** A record or a tuple: what may hold a head one level down. */
function holdsMembers(tdu: Tdu): boolean {
  if (tdu.identifier !== TduIdentifier.Typed) return false;
  const tru = tdu.metadata;
  return (
    tru instanceof TruTypeDef ||
    (tru instanceof TruComposite && TUPLE_IDENTIFIERS.has(tru.identifier))
  );
}

/** The tuple identifiers, tested one by one: TypedMap (0x51) lies between Tuple2 and Tuple3. */
const TUPLE_IDENTIFIERS: ReadonlySet<TruIdentifier> = new Set([
  TruIdentifier.Tuple2,
  TruIdentifier.Tuple3,
  TruIdentifier.Tuple4,
  TruIdentifier.Tuple5,
  TruIdentifier.Tuple6,
  TruIdentifier.Tuple7,
]);

function composeValue(value: unknown, warehouse: unknown, connection: unknown): Tdu {
  if (value === null || value === undefined)
    return new Tdu(TduIdentifier.Null, null, 0);

  // Explicit width wrappers
  if (value instanceof UInt8) return S.uint8Composer(value.value);
  if (value instanceof Int8) return S.int8Composer(value.value);
  if (value instanceof UInt16) return S.uint16Composer(value.value);
  if (value instanceof Int16) return S.int16Composer(value.value);
  if (value instanceof UInt32) return S.uint32Composer(value.value);
  if (value instanceof Int32) return S.int32Composer(value.value);
  if (value instanceof UInt64) return S.uint64Composer(value.value);
  if (value instanceof Int64) return S.int64Composer(value.value);
  if (value instanceof Float32) return S.float32Composer(value.value);
  if (value instanceof Char16) return S.char16Composer(value.value);

  switch (typeof value) {
    case "boolean":
      return S.boolComposer(value);
    case "number":
      return S.float64Composer(value);
    case "bigint":
      return S.int64Composer(value);
    case "string":
      return S.stringComposer(value, connection);
  }

  if (value instanceof Date) return S.dateTimeComposer(value);
  if (value instanceof Uuid) return S.uuidComposer(value);
  if (value instanceof Decimal128) return S.decimal128Composer(value);
  if (value instanceof Uint8Array) return S.rawDataComposer(value, connection);
  if (value instanceof Tensor) return S.tensorComposer(value, connection);
  if (value instanceof RaggedTensor) return S.raggedComposer(value, connection);
  // A source is read on demand: it travels only as a head, which the call composers write in
  // its place where a head is valid. Anywhere else it is refused as a tensor above the limits is.
  if (value instanceof TensorSource) throw new RemoteParserLimitException(misplacedSource(value));
  if (typeof Blob === "function" && value instanceof Blob)
    throw new TypeError(
      "A Blob is sent as a call argument or a result where a UInt8 tensor is declared, or as " +
        "TensorSource.fromBlob(blob).",
    );
  if (value instanceof TensorHead) return S.tensorHeadComposer(value, connection);
  if (value instanceof TypedList) return typedListComposer(value, warehouse, connection);
  if (value instanceof TypedMap) return typedMapComposer(value, warehouse, connection);
  if (value instanceof TypedTuple) return tupleComposer(value, warehouse, connection);
  if (value instanceof Map) return mapComposer(value, warehouse, connection);

  // Resource/record/enum hooks must see collection values before a bare JS
  // array falls back to the generic List encoding. In particular,
  // IResource[] is a ResourceList on the EP wire and materializes as an
  // IResource[] in dotnet rather than object[].
  for (const fn of structuredComposers) {
    const tdu = fn(value, warehouse, connection);
    if (tdu) return tdu;
  }

  // A bare JS array becomes a dynamic, self-describing List (each element keeps
  // its own type tag). Typed Gvwie arrays are produced from explicit typed-list
  // values via the Tru family.
  if (Array.isArray(value))
    return listComposer(value, TduIdentifier.List, warehouse, connection);
  if (value instanceof Map)
    return mapComposer(value, warehouse, connection);

  // A `Tru` value composes into its own dedicated, metadata-free TDU slot; a
  // `TypeDefInfo` composes into its own dedicated slot wrapping a structure
  // payload; any other `IndexedStructure` composes as a plain sparse
  // `TypedMap<u8, dynamic>` (see `IndexedStructureCodec`).
  if (value instanceof Tru) return S.truComposer(value, warehouse, connection);
  if (value instanceof TypeDefInfo) return S.typeDefComposer(value, warehouse, connection);
  if (value instanceof IndexedStructure)
    return S.structureComposer(value, warehouse, connection);

  throw new Error(
    `Codec.compose: serialization for ${describe(value)} is not supported.`,
  );
}

/**
 * Hooks for composing registered structured types (records, enums). Installed by
 * the resource layer; each returns a {@link Tdu} for a recognized value or
 * undefined. They are tried in registration order.
 */
const structuredComposers: Array<
  (value: unknown, warehouse: unknown, connection: unknown) => Tdu | undefined
> = [];

/** Register a structured-type composer hook (called by the resource layer). */
export function registerComposer(
  fn: (value: unknown, warehouse: unknown, connection: unknown) => Tdu | undefined,
): void {
  structuredComposers.push(fn);
}

/** Encode a value to its self-describing TDU bytes (leading identifier included). */
export function compose(
  value: unknown,
  warehouse: unknown = null,
  connection: unknown = null,
): Uint8Array {
  const composed = composeInternal(value, warehouse, connection).composed;
  ensureRemotePacketSize(connection, composed.length);
  return composed;
}

/**
 * Compose a self-describing array as a single Dynamic TDU. Consecutive items of
 * the same typed shape collapse to a TypeContinuation (matching C#
 * `DynamicArrayComposer`); primitives never match, so each is emitted in full.
 */
function listComposer(
  value: Iterable<unknown>,
  identifier: TduIdentifier,
  warehouse: unknown,
  connection: unknown,
): Tdu {
  const items: Tdu[] = [];
  for (const el of value) {
    ensureRemoteCollectionCount(connection, items.length + 1, 8);
    items.push(composeInternal(el, warehouse, connection));
  }

  const content = joinItems(items, null);
  return new Tdu(identifier, content, content.length);
}

/**
 * The content of a container whose items are `items`, composed: an item whose type is the one
 * the container declares (`declared`, `null` for a dynamic container) is written as
 * `TypeOfTarget`, one whose type is that of the item before it as `TypeContinuation`, and any
 * other in full. A tensor head is always written in full, and the item after it is not a
 * continuation of it (docs/tensor-arguments.md, "Where a head is valid").
 *
 * @internal
 */
export function joinItems(items: readonly Tdu[], declared: Tru | null): Uint8Array {
  const parts: Uint8Array[] = [];
  let previous: Tdu | null = null;
  for (const tdu of items) {
    if (
      declared !== null &&
      !tdu.head &&
      tdu.tduClass === TduClass.Typed &&
      tdu.metadata &&
      canUseTypeOfTarget(declared, tdu.metadata as Tru)
    ) {
      // Element's type matches the declared element type: strip its metadata.
      // A tensor qualifies only when the declaration fixes every size
      // (docs/tensor-type.md, "Inside other values"); `matchType` below
      // compares tensor descriptors shape included.
      const d = tdu.composed.subarray(tdu.contentOffset);
      parts.push(new Tdu(TduIdentifier.TypeOfTarget, d, d.length).composed);
    } else if (previous && !tdu.head && tdu.matchType(previous)) {
      const d = tdu.composed.subarray(tdu.contentOffset);
      parts.push(new Tdu(TduIdentifier.TypeContinuation, d, d.length).composed);
    } else {
      parts.push(tdu.composed);
    }
    previous = tdu.head ? null : tdu;
  }
  return merge(...parts);
}

/** Compose a dynamic Map TDU as alternating key/value self-describing TDUs. */
function mapComposer(
  value: Map<unknown, unknown>,
  warehouse: unknown,
  connection: unknown,
): Tdu {
  const flat: unknown[] = [];
  for (const [key, item] of value.entries()) {
    flat.push(key, item);
  }
  return listComposer(flat, TduIdentifier.Map, warehouse, connection);
}

/** Compose an explicitly-typed array as a Typed TDU with `TypedList<element>`. */
function typedListComposer(value: TypedList, warehouse: unknown, connection: unknown): Tdu {
  const payload = typedArrayComposer(value.values, value.element, warehouse, connection);
  const metadata = new TruComposite(TruIdentifier.TypedList, false, [value.element]);
  return new Tdu(TduIdentifier.Typed, payload, payload.length, metadata, connection);
}

/**
 * Encode the elements of a typed array. The 16/32/64-bit integer element types
 * use the compact Gvwie group encoding and non-nullable `Float32`/`Float64`
 * are packed as raw little-endian elements; other element types fall back to a
 * concatenation of self-describing TDUs (matching C#
 * `DataSerializer.TypedArrayComposer`). Typed maps compose their key block and
 * their value block through here as well, so the same forms apply to them.
 */
function typedArrayComposer(
  values: TypedListValues,
  element: Tru,
  warehouse: unknown,
  connection: unknown,
  container = "a typed list",
): Uint8Array {
  ensureRemoteCollectionCount(connection, values.length, typedArrayElementSize(element));
  if (isPackedFloat(element)) return packedFloatComposer(values, element);
  if (!Array.isArray(values))
    throw new TypeError(
      `A ${describe(values)} can only be the values of a non-nullable Float32 or Float64 typed list.`,
    );

  let composed: Uint8Array;
  switch (element.identifier) {
    case TruIdentifier.Int16:
      composed = GroupInt16Codec.encode(values as number[]);
      break;
    case TruIdentifier.Int32:
      composed = GroupInt32Codec.encode(values as number[]);
      break;
    case TruIdentifier.Int64:
      composed = GroupInt64Codec.encode(values as bigint[]);
      break;
    case TruIdentifier.UInt16:
      composed = GroupUInt16Codec.encode(values as number[]);
      break;
    case TruIdentifier.UInt32:
      composed = GroupUInt32Codec.encode(values as number[]);
      break;
    case TruIdentifier.UInt64:
      composed = GroupUInt64Codec.encode(values as bigint[]);
      break;
    default: {
      const items: Tdu[] = [];
      // The tensor casting rules (docs/tensor-type.md, "Casting") apply to an
      // element declared as a tensor or as a list: a list of numbers becomes
      // the rank-1 tensor, a rank-1 tensor becomes the list, and a tensor of
      // another element type is refused.
      const casts = isCastDeclaration(element);
      let index = 0;
      for (let v of values) {
        if (casts) {
          const at = index;
          v = castContained(element, v, () => `Element ${at} of ${container}`);
        }
        index++;
        // JavaScript numbers do not retain their declared wire width. A typed
        // collection does, so compose primitive values using the collection's
        // target TRU instead of letting the generic number composer choose a
        // signed/narrowed representation. This is especially important for
        // IndexedStructure keys (`TypedMap<u8, dynamic>`): .NET materializes
        // those keys as byte[], and cannot unbox a signed Int8 as a UInt8.
        items.push(composeTypedPrimitive(v, element, warehouse, connection));
      }
      composed = joinItems(items, element);
      break;
    }
  }
  return composed;
}

function typedArrayElementSize(element: Tru): number {
  if (isPackedFloat(element)) return element.identifier === TruIdentifier.Float32 ? 4 : 8;
  switch (element.identifier) {
    case TruIdentifier.Int16:
    case TruIdentifier.UInt16:
      return 2;
    case TruIdentifier.Int32:
    case TruIdentifier.UInt32:
      return 4;
    case TruIdentifier.Int64:
    case TruIdentifier.UInt64:
      return 8;
    default:
      return 8;
  }
}

/**
 * True for the element types whose typed arrays are packed: `Float32` and
 * `Float64`, unless nullable. A nullable element keeps one TDU per element,
 * since it has to be able to carry `Null`.
 */
function isPackedFloat(element: Tru): boolean {
  return (
    !element.nullable &&
    (element.identifier === TruIdentifier.Float32 || element.identifier === TruIdentifier.Float64)
  );
}

const littleEndianHost = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;

/**
 * Compose a float array as its raw little-endian elements with nothing between
 * them. A typed array of the element type is copied as one block, bit patterns
 * included; a plain array is converted first, as a JS `number[]` is not a block.
 */
function packedFloatComposer(values: TypedListValues, element: Tru): Uint8Array {
  const single = element.identifier === TruIdentifier.Float32;
  let block: Float32Array | Float64Array;

  if (single && values instanceof Float32Array) block = values;
  else if (!single && values instanceof Float64Array) block = values;
  else {
    block = single ? new Float32Array(values.length) : new Float64Array(values.length);
    // A JS number does not keep a NaN's sign and payload reliably, and which
    // bits an engine stores for one is its own choice. So every NaN that
    // arrives as a number is written as the one quiet NaN, bit by bit:
    // 7FC00000, or 7FF8000000000000. A typed array keeps its bit patterns.
    const words = new Uint32Array(block.buffer);
    const high = littleEndianHost ? 1 : 0;
    for (let i = 0; i < values.length; i++) {
      const value = requireFloat(values[i], single ? "Float32" : "Float64");
      if (!Number.isNaN(value)) block[i] = value;
      else if (single) words[i] = 0x7fc00000;
      else {
        words[2 * i + high] = 0x7ff80000;
        words[2 * i + (1 - high)] = 0;
      }
    }
  }

  // The caller copies the block into the TDU it builds, so a view is enough.
  const view = new Uint8Array(block.buffer, block.byteOffset, block.byteLength);
  if (littleEndianHost) return view;

  const swapped = view.slice();
  const width = single ? 4 : 8;
  for (let offset = 0; offset < swapped.length; offset += width)
    swapped.subarray(offset, offset + width).reverse();
  return swapped;
}

/** Like {@link requireNumber}, but NaN and the infinities are values a packed float carries. */
function requireFloat(value: unknown, target: string): number {
  const candidate =
    value != null && typeof value === "object" && "value" in value
      ? (value as { value: unknown }).value
      : value;
  if (typeof candidate !== "number")
    throw new TypeError(`Typed ${target} values must be numbers; received ${describe(value)}.`);
  return candidate;
}

function composeTypedPrimitive(
  value: unknown,
  target: Tru,
  warehouse: unknown,
  connection: unknown,
): Tdu {
  switch (target.identifier) {
    case TruIdentifier.UInt8:
      return S.uint8Composer(requireNumber(value, "UInt8"));
    case TruIdentifier.Int8:
      return S.int8Composer(requireNumber(value, "Int8"));
    case TruIdentifier.Char:
      return S.char16Composer(requireNumber(value, "Char"));
    default:
      return composeInternal(value, warehouse, connection);
  }
}

function requireNumber(value: unknown, target: string): number {
  const candidate =
    value != null && typeof value === "object" && "value" in value
      ? (value as { value: unknown }).value
      : value;
  if (typeof candidate !== "number" || !Number.isFinite(candidate))
    throw new TypeError(
      `Typed ${target} values must be finite numbers; received ${describe(value)}.`,
    );
  return candidate;
}

/** Compose an explicitly-typed map as a Typed TDU (`TypedMap<key,value>`). */
function typedMapComposer(value: TypedMap, warehouse: unknown, connection: unknown): Tdu {
  const keys = value.entries.map((e) => e[0]);
  const values = value.entries.map((e) => e[1]);
  const composedKeys = typedArrayComposer(
    keys,
    value.keyType,
    warehouse,
    connection,
    "the keys of a typed map",
  );
  const composedValues = typedArrayComposer(
    values,
    value.valueType,
    warehouse,
    connection,
    "the values of a typed map",
  );

  const keysTdu = new Tdu(TduIdentifier.TypeOfTarget, composedKeys, composedKeys.length).composed;
  const valuesTdu = new Tdu(TduIdentifier.TypeOfTarget, composedValues, composedValues.length).composed;
  const all = merge(keysTdu, valuesTdu);

  const metadata = new TruComposite(TruIdentifier.TypedMap, false, [value.keyType, value.valueType]);
  return new Tdu(TduIdentifier.Typed, all, all.length, metadata, connection);
}

/** Compose an explicitly-typed tuple as a Typed TDU (`TupleN<...>`). */
function tupleComposer(value: TypedTuple, warehouse: unknown, connection: unknown): Tdu {
  const parts: Uint8Array[] = [];
  for (let i = 0; i < value.values.length; i++) {
    const target = value.elements[i];
    const tdu = composeInternal(
      isCastDeclaration(target)
        ? castContained(target, value.values[i], () => `Element ${i} of a tuple`)
        : value.values[i],
      warehouse,
      connection,
    );
    // A head is written in full, even where the declared element fixes every size.
    if (
      !tdu.head &&
      tdu.tduClass === TduClass.Typed &&
      tdu.metadata &&
      canUseTypeOfTarget(target, tdu.metadata as Tru)
    ) {
      const d = tdu.composed.subarray(tdu.contentOffset);
      parts.push(new Tdu(TduIdentifier.TypeOfTarget, d, d.length).composed);
    } else {
      parts.push(tdu.composed);
    }
  }
  const all = merge(...parts);
  const metadata = new TruComposite(
    tupleIdentifier(value.elements.length),
    false,
    value.elements as Tru[],
  );
  return new Tdu(TduIdentifier.Typed, all, all.length, metadata, connection);
}

function describe(value: unknown): string {
  if (Array.isArray(value)) return "array";
  const ctor = (value as { constructor?: { name?: string } })?.constructor?.name;
  return ctor ?? typeof value;
}

// ---- decode -----------------------------------------------------------------

/** Sync parser dispatch table, indexed `[exponent][index]` for Fixed TDUs. */
const fixedParsers: D.Parser[][] = [
  [D.nullParser, D.booleanFalseParser, D.booleanTrueParser, D.notModifiedParser, D.infinityParser],
  [D.uint8Parser, D.int8Parser, D.char8Parser, D.localResource8Parser, D.resource8Parser],
  [D.uint16Parser, D.int16Parser, D.char16Parser, D.localResource16Parser, D.resource16Parser],
  [D.uint32Parser, D.int32Parser, D.float32Parser, D.localResource32Parser, D.resource32Parser],
  [D.uint64Parser, D.int64Parser, D.float64Parser, D.dateTimeParser],
  [D.uint128Parser, D.int128Parser, D.decimal128Parser, D.uuidParser],
];

const dynamicParsers: D.Parser[] = [
  D.rawDataParser,
  D.stringParser,
  D.listParser,
  D.resourceListParser,
  D.recordListParser,
  D.resourceLinkParser,
  D.mapParser,
  D.mapListParser,
];

const typedParsers: D.Parser[] = [D.typedParser, D.typeDefInfoParser, D.truParser];

/** Dispatch an already-parsed TDU header to the matching value parser. */
export function parseSyncTdu(tdu: ParsedTdu, warehouse: unknown = null): unknown {
  if (tdu.depth > 0) ensureValueDepth(warehouse, tdu.depth);
  switch (tdu.tduClass) {
    case TduClass.Fixed:
      return fixedParsers[tdu.exponent][tdu.index](tdu, warehouse);
    case TduClass.Dynamic:
      return dynamicParsers[tdu.index](tdu, warehouse);
    case TduClass.Typed:
      return typedParsers[tdu.index](tdu, warehouse);
    case TduClass.Extension:
      throw new Error("Extension TDUs are not supported.");
    default:
      throw new Error("Invalid TDU.");
  }
}

/** Decode one value at `offset`; returns the value and bytes consumed. */
export function parseSync(
  data: Uint8Array,
  offset = 0,
  warehouse: unknown = null,
  /** How many values the one at `offset` is inside, when it is read out of another. */
  depth = 0,
): { value: unknown; length: number } {
  const tdu = ParsedTdu.parseSync(data, offset, data.length, warehouse);
  if (tdu.tduClass === TduClass.Invalid)
    throw new Error("DataType can't be parsed.");
  tdu.depth = depth;
  return { value: parseSyncTdu(tdu, warehouse), length: tdu.totalLength };
}

/** Decode one value at `offset` and return just the value. */
export function parse(data: Uint8Array, offset = 0, warehouse: unknown = null): unknown {
  return parseSync(data, offset, warehouse).value;
}

// ---- async decode -------------------------------------------------------
//
// Parallel to the sync pipeline above, needed only because a `Tru`/`TypeDef`
// value anywhere in a decoded tree may reference a not-yet-fetched remote
// TypeDef. Most callers (regular request/reply decoding) never need this —
// it exists for `RemoteTypeDef`'s new-format (`TduIdentifier.TypeDef`, 0x81)
// decode path, which commonly contains member value-types that reference
// other remote TypeDefs on the same connection.

const dynamicAsyncParsers: D.AsyncParser[] = [
  D.rawDataParserAsync,
  D.stringParserAsync,
  D.listParserAsync,
  D.resourceListParserAsync,
  D.recordListParserAsync,
  D.resourceLinkParserAsync,
  D.mapParserAsync,
  D.mapListParserAsync,
];

const typedAsyncParsers: D.AsyncParser[] = [
  D.typedParserAsync,
  D.typeDefInfoParserAsync,
  D.truParserAsync,
];

/** Async twin of {@link parseSyncTdu}. */
export async function parseAsyncTdu(
  tdu: ParsedTdu,
  warehouse: unknown,
  remoteResolver: RemoteTypeDefResolver | undefined,
  requestSequence: readonly bigint[] | null,
): Promise<unknown> {
  if (tdu.depth > 0) ensureValueDepth(warehouse, tdu.depth);
  switch (tdu.tduClass) {
    case TduClass.Fixed:
      if (
        tdu.identifier === TduIdentifier.LocalResource8 ||
        tdu.identifier === TduIdentifier.RemoteResource8 ||
        tdu.identifier === TduIdentifier.LocalResource16 ||
        tdu.identifier === TduIdentifier.RemoteResource16 ||
        tdu.identifier === TduIdentifier.LocalResource32 ||
        tdu.identifier === TduIdentifier.RemoteResource32
      )
        return D.resourceReferenceParserAsync(tdu, warehouse, remoteResolver, requestSequence);
      return fixedParsers[tdu.exponent][tdu.index](tdu, warehouse);
    case TduClass.Dynamic:
      return dynamicAsyncParsers[tdu.index](tdu, warehouse, remoteResolver, requestSequence);
    case TduClass.Typed:
      return typedAsyncParsers[tdu.index](tdu, warehouse, remoteResolver, requestSequence);
    case TduClass.Extension:
      throw new Error("Extension TDUs are not supported.");
    default:
      throw new Error("Invalid TDU.");
  }
}

/** Async twin of {@link parseSync}. */
export async function parseAsync(
  data: Uint8Array,
  offset: number,
  warehouse: unknown,
  remoteResolver: RemoteTypeDefResolver | undefined,
  requestSequence: readonly bigint[] | null,
  /** How many values the one at `offset` is inside, when it is read out of another. */
  depth = 0,
): Promise<{ value: unknown; length: number }> {
  const tdu = await ParsedTdu.parseAsync(
    data,
    offset,
    data.length,
    warehouse,
    remoteResolver,
    requestSequence,
  );
  if (tdu.tduClass === TduClass.Invalid) throw new Error("DataType can't be parsed.");
  tdu.depth = depth;
  return {
    value: await parseAsyncTdu(tdu, warehouse, remoteResolver, requestSequence),
    length: tdu.totalLength,
  };
}

/**
 * Decode the value of a property where it is the state of that property: in an attach or a
 * reattach reply. That is one of the positions where a tensor may arrive without its elements
 * (docs/tensor-large.md, "Head"), so it is read as a {@link TensorHead} there and nowhere
 * inside it. Anything else is decoded as {@link parseAsync} decodes it.
 *
 * @internal
 */
export async function parseStateAsync(
  data: Uint8Array,
  offset: number,
  warehouse: unknown,
  remoteResolver: RemoteTypeDefResolver | undefined,
  requestSequence: readonly bigint[] | null,
): Promise<{ value: unknown; length: number }> {
  const tdu = await ParsedTdu.parseAsync(
    data,
    offset,
    data.length,
    warehouse,
    remoteResolver,
    requestSequence,
  );
  if (tdu.tduClass === TduClass.Invalid) throw new Error("DataType can't be parsed.");
  const head = TensorHead.tryRead(tdu, true, warehouse);
  return {
    value: head ?? (await parseAsyncTdu(tdu, warehouse, remoteResolver, requestSequence)),
    length: tdu.totalLength,
  };
}

/**
 * Decode the arguments of a property notification: a list whose item `stateIndex` is the value
 * of the property, which may be a {@link TensorHead} (docs/tensor-large.md, "Head"). No other
 * item may be one, and nothing inside the value. The value of a `PropertyModified` may be a
 * ragged head; the `Value` of a `PropertyRegionModified` is a region of a values tensor, and
 * `allowRagged` is false for it (docs/tensor-ragged.md, "Heads").
 *
 * @internal
 */
export async function parseNotificationAsync(
  data: Uint8Array,
  offset: number,
  stateIndex: number,
  warehouse: unknown,
  remoteResolver: RemoteTypeDefResolver | undefined,
  requestSequence: readonly bigint[] | null,
  allowRagged = true,
): Promise<unknown> {
  const tdu = await ParsedTdu.parseAsync(
    data,
    offset,
    data.length,
    warehouse,
    remoteResolver,
    requestSequence,
  );
  if (tdu.tduClass === TduClass.Invalid) throw new Error("DataType can't be parsed.");
  if (tdu.identifier !== TduIdentifier.List)
    return parseAsyncTdu(tdu, warehouse, remoteResolver, requestSequence);
  return D.stateListParserAsync(tdu, stateIndex, warehouse, remoteResolver, requestSequence, allowRagged);
}
