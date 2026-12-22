import { ParsedTdu } from "./ParsedTdu.js";
import { TduClass } from "./TduClass.js";
import { TduIdentifier } from "./TduIdentifier.js";
import { NotModified } from "./NotModified.js";
import { Uuid } from "./Uuid.js";
import { Int128 } from "./Int128.js";
import { UInt128 } from "./UInt128.js";
import { Decimal128 } from "./Decimal128.js";
import { ResourceId } from "./ResourceId.js";
import { ResourceLink } from "./ResourceLink.js";
import * as DC from "./DC.js";
import { parseAsyncTdu, parseAsync, parseSync, parseSyncTdu } from "./Codec.js";
import { Tru, TruComposite, TruRagged, TruTensor, TruTypeDef, type RemoteTypeDefResolver } from "./Tru.js";
import { Tensor } from "./Tensor.js";
import { RaggedTensor, parseRaggedContent } from "./RaggedTensor.js";
import { TensorHead } from "./TensorHead.js";
import { TruIdentifier } from "./TruIdentifier.js";
import { TypeDefKind, type ITypeDef } from "./types/ITypeDef.js";
import {
  arrivedOutsideIntegerDeclaration,
  isWellKnownTypeDef,
  noteWellKnownRecord,
  noteWireField,
  type WireFieldNote,
} from "./wellKnown.js";
import { fromIndexedMap } from "./IndexedStructureCodec.js";
import { TypeDefInfo } from "./types/TypeDefInfo.js";
import { PropertyDefInfo } from "./types/PropertyDefInfo.js";
import { FunctionDefInfo } from "./types/FunctionDefInfo.js";
import { EventDefInfo } from "./types/EventDefInfo.js";
import { ConstantDefInfo } from "./types/ConstantDefInfo.js";
import { ArgumentDefInfo } from "./types/ArgumentDefInfo.js";
import {
  GroupInt16Codec,
  GroupInt32Codec,
  GroupInt64Codec,
  GroupUInt16Codec,
  GroupUInt32Codec,
  GroupUInt64Codec,
} from "./gvwie/index.js";
import { ensureAllocation, ensureCollectionCount, saturatedMultiply } from "./ParserGuard.js";

const pointerSize = 8;

function ensureTypedArrayBudget(tdu: ParsedTdu, warehouse: unknown, elementSize: number): void {
  ensureAllocation(warehouse, saturatedMultiply(tdu.payloadLength, elementSize), "typed array");
}

function decodedArrayGuard(warehouse: unknown, elementSize: number): (count: number) => void {
  return (count) => ensureCollectionCount(warehouse, count, elementSize);
}

/**
 * Sync value parsers (port of the sync parsers in C# `DataDeserializer`). Each
 * reads its value from `tdu.data` at `tdu.payloadOffset`. Returned JS types:
 * integers ≤32-bit and floats → `number`, 64-bit → `bigint`, decimal →
 * {@link Decimal128}, datetime → `Date`, uuid → {@link Uuid}.
 */
export type Parser = (tdu: ParsedTdu, warehouse: unknown) => unknown;

/**
 * Async twin of {@link Parser}, used where a `Tru`/`TypeDef`-family value
 * anywhere in the tree may need to resolve a not-yet-fetched remote TypeDef
 * reference via `remoteResolver`.
 */
export type AsyncParser = (
  tdu: ParsedTdu,
  warehouse: unknown,
  remoteResolver: RemoteTypeDefResolver | undefined,
  requestSequence: readonly bigint[] | null,
) => Promise<unknown>;

export const nullParser: Parser = () => null;
export const booleanTrueParser: Parser = () => true;
export const booleanFalseParser: Parser = () => false;
export const notModifiedParser: Parser = () => NotModified.Default;
export const infinityParser: Parser = () => Number.POSITIVE_INFINITY;

export const uint8Parser: Parser = (t) => DC.getUint8(t.data, t.payloadOffset);
export const int8Parser: Parser = (t) => DC.getInt8(t.data, t.payloadOffset);
export const char8Parser: Parser = (t) => DC.getUint8(t.data, t.payloadOffset);
export const char16Parser: Parser = (t) => DC.getUint16(t.data, t.payloadOffset);
export const int16Parser: Parser = (t) => DC.getInt16(t.data, t.payloadOffset);
export const uint16Parser: Parser = (t) => DC.getUint16(t.data, t.payloadOffset);
export const int32Parser: Parser = (t) => DC.getInt32(t.data, t.payloadOffset);
export const uint32Parser: Parser = (t) => DC.getUint32(t.data, t.payloadOffset);
export const float32Parser: Parser = (t) => DC.getFloat32(t.data, t.payloadOffset);
export const float64Parser: Parser = (t) => DC.getFloat64(t.data, t.payloadOffset);
export const int64Parser: Parser = (t) => DC.getInt64(t.data, t.payloadOffset);
export const uint64Parser: Parser = (t) => DC.getUint64(t.data, t.payloadOffset);
export const dateTimeParser: Parser = (t) => DC.getDateTime(t.data, t.payloadOffset);

export const decimal128Parser: Parser = (t) =>
  Decimal128.fromBytes(t.data, t.payloadOffset);
export const uuidParser: Parser = (t) => new Uuid(t.data, t.payloadOffset);

export const int128Parser: Parser = (t) =>
  new Int128(
    DC.getUint64(t.data, t.payloadOffset),
    DC.getUint64(t.data, t.payloadOffset + 8),
  );
export const uint128Parser: Parser = (t) =>
  new UInt128(
    DC.getUint64(t.data, t.payloadOffset),
    DC.getUint64(t.data, t.payloadOffset + 8),
  );

export const resourceLinkParser: Parser = (t, w) => {
  ensureAllocation(w, saturatedMultiply(t.payloadLength, 2), "resource link");
  return new ResourceLink(DC.getString(t.data, t.payloadOffset, t.payloadLength));
};

export const rawDataParser: Parser = (t, w) => {
  ensureAllocation(w, t.payloadLength, "raw data");
  return t.data.slice(t.payloadOffset, t.payloadOffset + t.payloadLength);
};
export const stringParser: Parser = (t, w) => {
  ensureAllocation(w, saturatedMultiply(t.payloadLength, 2), "string");
  return DC.getString(t.data, t.payloadOffset, t.payloadLength);
};

// Resource references (sync path returns placeholders).
export const resource8Parser: Parser = (t) => new ResourceId(false, DC.getUint8(t.data, t.payloadOffset));
export const resource16Parser: Parser = (t) => new ResourceId(false, DC.getUint16(t.data, t.payloadOffset));
export const resource32Parser: Parser = (t) => new ResourceId(false, DC.getUint32(t.data, t.payloadOffset));
export const localResource8Parser: Parser = (t) => new ResourceId(true, DC.getUint8(t.data, t.payloadOffset));
export const localResource16Parser: Parser = (t) => new ResourceId(true, DC.getUint16(t.data, t.payloadOffset));
export const localResource32Parser: Parser = (t) => new ResourceId(true, DC.getUint32(t.data, t.payloadOffset));

function resourceReferenceId(tdu: ParsedTdu): number {
  switch (tdu.identifier) {
    case TduIdentifier.LocalResource8:
    case TduIdentifier.RemoteResource8:
      return DC.getUint8(tdu.data, tdu.payloadOffset);
    case TduIdentifier.LocalResource16:
    case TduIdentifier.RemoteResource16:
      return DC.getUint16(tdu.data, tdu.payloadOffset);
    case TduIdentifier.LocalResource32:
    case TduIdentifier.RemoteResource32:
      return DC.getUint32(tdu.data, tdu.payloadOffset);
    default:
      throw new Error(`TDU ${tdu.identifier} is not a resource reference.`);
  }
}

/** Resolve resource references on the async/connection-aware decode path. */
export async function resourceReferenceParserAsync(
  tdu: ParsedTdu,
  warehouse: unknown,
  remoteResolver: RemoteTypeDefResolver | undefined,
  requestSequence: readonly bigint[] | null,
): Promise<unknown> {
  const id = resourceReferenceId(tdu);
  const local =
    tdu.identifier === TduIdentifier.LocalResource8 ||
    tdu.identifier === TduIdentifier.LocalResource16 ||
    tdu.identifier === TduIdentifier.LocalResource32;

  if (local) {
    if (remoteResolver?.resolveLocalResource)
      return await remoteResolver.resolveLocalResource(id);
    const candidate = warehouse as { getById?: (resourceId: number) => unknown } | null;
    return candidate?.getById?.(id) ?? new ResourceId(true, id);
  }

  if (remoteResolver?.resolveRemoteResource)
    return await remoteResolver.resolveRemoteResource(id, requestSequence);
  return new ResourceId(false, id);
}

/** Parse a self-describing array payload, honouring TypeContinuation runs. */
function parseDynamicArray(tdu: ParsedTdu, warehouse: unknown): unknown[] {
  const list: unknown[] = [];
  let offset = tdu.payloadOffset;
  let length = tdu.payloadLength;
  const ends = offset + length;
  let previous: ParsedTdu | null = null;

  while (length > 0) {
    const current = ParsedTdu.parseSync(tdu.data, offset, ends, warehouse);
    current.depth = tdu.depth + 1;
    if (current.tduClass === TduClass.Invalid) throw new Error("Unknown type.");

    if (current.identifier === TduIdentifier.TypeContinuation && previous) {
      current.tduClass = previous.tduClass;
      current.identifier = previous.identifier;
      current.metadata = previous.metadata;
    }

    list.push(parseSyncTdu(current, warehouse));
    ensureCollectionCount(warehouse, list.length, pointerSize);

    if (current.totalLength <= 0)
      throw new Error("Error while parsing structured data.");
    offset += current.totalLength;
    length -= current.totalLength;
    previous = current;
  }

  return list;
}

export const listParser: Parser = (t, w) => parseDynamicArray(t, w);
export const resourceListParser: Parser = (t, w) => parseDynamicArray(t, w);
export const recordListParser: Parser = (t, w) => parseDynamicArray(t, w);
export const mapParser: Parser = (t, w) => {
  const flat = parseDynamicArray(t, w);
  const map = new Map<unknown, unknown>();
  for (let i = 0; i + 1 < flat.length; i += 2)
    map.set(flat[i], flat[i + 1]);
  return map;
};
export const mapListParser: Parser = (t, w) => parseDynamicArray(t, w);

export const typedParser: Parser = (tdu, warehouse) => {
  const tru = tdu.metadata;
  if (tru instanceof TruComposite) {
    switch (tru.identifier) {
      case TruIdentifier.TypedList:
        return typedArrayParser(tdu, tru.subTypes[0], warehouse);
      case TruIdentifier.TypedMap:
        return typedMapParser(tdu, tru.subTypes[0], tru.subTypes[1], warehouse);
      case TruIdentifier.Tuple2:
      case TruIdentifier.Tuple3:
      case TruIdentifier.Tuple4:
      case TruIdentifier.Tuple5:
      case TruIdentifier.Tuple6:
      case TruIdentifier.Tuple7:
        return tupleParser(tdu, tru.subTypes, warehouse);
      default:
        throw new Error("Unsupported type for typed parser.");
    }
  }
  if (tru instanceof TruTensor) return tensorParser(tdu, tru, warehouse);
  if (tru instanceof TruRagged) return raggedParser(tdu, tru, warehouse);
  if (tru instanceof TruTypeDef) return typedObjectParser(tdu, tru.typeDef, warehouse);
  throw new Error("Unknown TRU.");
};

/**
 * Decode a tensor: the descriptor gives the element type and the shape, the
 * payload is the elements and nothing else. The descriptor is the value's own,
 * or the declared one when a container wrote the value as `TypeOfTarget`;
 * either way it must have a known rank and fixed sizes.
 *
 * The byte size is taken from the shape and checked against the allocation
 * limit before anything is allocated. A tensor is one object and is not
 * counted against the collection-items limit.
 */
function tensorParser(tdu: ParsedTdu, tru: TruTensor, warehouse: unknown): Tensor {
  if (!tru.isFixed)
    throw new Error(
      `A tensor value needs a descriptor with a fixed rank and fixed sizes; received ${tru.toString()}.`,
    );

  const length = tru.contentLength; // saturated, so a hostile shape cannot overflow it
  // A head (docs/tensor-large.md, "Head") outside the positions that read one is a value that
  // cannot be decoded: a parse error, whatever its size (docs/tensor-arguments.md, "Where a head
  // is valid"), and never a reason to refuse it as too large.
  if (tdu.payloadLength === 0 && length > 0)
    throw new Error(`${tru.toString()} requires ${length} content bytes; none follow the descriptor.`);
  ensureAllocation(warehouse, length, "tensor");
  if (tdu.payloadLength !== length)
    throw new Error(
      `Tensor content is ${tdu.payloadLength} bytes; ${tru.toString()} requires exactly ${length}.`,
    );

  return Tensor.fromBytes(
    tru.element.identifier,
    tru.sizes as number[],
    tdu.data.subarray(tdu.payloadOffset, tdu.payloadOffset + length),
  );
}

/**
 * Decode a ragged tensor (docs/tensor-ragged.md, "Validation of a value"): the descriptor, the
 * value's own or the declared one of a `TypeOfTarget`, must have a fixed rank and every size fixed
 * or ragged; the content length is checked against the allocation limit before anything is read;
 * then the offsets of each ragged dimension, outermost first, and the elements, exactly. A ragged
 * value is one object and is not counted against the collection-items limit; its offsets are not
 * items.
 */
function raggedParser(tdu: ParsedTdu, tru: TruRagged, warehouse: unknown): RaggedTensor {
  return parseRaggedContent(tru, tdu.data, tdu.payloadOffset, tdu.payloadLength, (size) =>
    ensureAllocation(warehouse, size, "ragged tensor"),
  );
}

/** True for the element types whose typed arrays are raw elements (see `Codec.typedArrayComposer`). */
function isPackedFloat(element: Tru): boolean {
  return (
    !element.nullable &&
    (element.identifier === TruIdentifier.Float32 || element.identifier === TruIdentifier.Float64)
  );
}

const littleEndianHost = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;

/**
 * Decode the content of a packed `Float32`/`Float64` array: raw little-endian
 * elements, their count being the content length over the element size. The
 * block is copied into an aligned buffer and returned as a `number[]`, the
 * runtime type these lists have always had. They count against the
 * collection-items limit like any other list.
 */
function packedFloatParser(tdu: ParsedTdu, element: Tru, warehouse: unknown): number[] {
  const width = element.identifier === TruIdentifier.Float32 ? 4 : 8;
  const length = tdu.payloadLength;
  if (length < 0 || length % width !== 0)
    throw new Error(
      `${TruIdentifier[element.identifier]} array content of ${length} bytes is not a multiple of ${width}.`,
    );

  ensureCollectionCount(warehouse, length / width, pointerSize);

  const buffer = new ArrayBuffer(length);
  const bytes = new Uint8Array(buffer);
  bytes.set(tdu.data.subarray(tdu.payloadOffset, tdu.payloadOffset + length));
  if (!littleEndianHost)
    for (let offset = 0; offset < length; offset += width)
      bytes.subarray(offset, offset + width).reverse();

  return Array.from(width === 4 ? new Float32Array(buffer) : new Float64Array(buffer));
}

/** Dispatch a TypeDef-described typed value to the record/enum parser. */
function typedObjectParser(tdu: ParsedTdu, typeDef: ITypeDef, warehouse: unknown): unknown {
  if (typeDef.kind === TypeDefKind.Record) return recordParser(tdu, typeDef, warehouse);
  if (typeDef.kind === TypeDefKind.Enum) return enumParser(tdu, typeDef);
  throw new Error("Typed resource parsing is not supported yet.");
}

/** Decode a record TDU: parse each property in TypeDef order, then build the instance. */
function recordParser(tdu: ParsedTdu, typeDef: ITypeDef, warehouse: unknown): object {
  ensureCollectionCount(warehouse, typeDef.properties.length, pointerSize);
  const values: unknown[] = [];
  let offset = tdu.payloadOffset;
  let length = tdu.payloadLength;
  const ends = offset + length;
  let previous: ParsedTdu | null = null;
  const wellKnown = isWellKnownTypeDef(typeDef);
  const notes: Array<[string, WireFieldNote]> = [];

  for (let i = 0; i < typeDef.properties.length; i++) {
    const current = ParsedTdu.parseSync(tdu.data, offset, ends, warehouse);
    current.depth = tdu.depth + 1;
    if (current.tduClass === TduClass.Invalid) throw new Error("Unknown type.");
    const short = current.tduClass === TduClass.Extension;

    if (current.identifier === TduIdentifier.TypeContinuation && previous) {
      current.tduClass = previous.tduClass;
      current.identifier = previous.identifier;
      current.metadata = previous.metadata;
    } else if (current.identifier === TduIdentifier.TypeOfTarget) {
      current.tduClass = TduClass.Typed;
      current.identifier = TduIdentifier.Typed;
      current.metadata = typeDef.properties[i].valueType ?? null;
      current.index = TduIdentifier.Typed & 0x7;
    }

    values.push(parseSyncTdu(current, warehouse));

    if (current.totalLength <= 0)
      throw new Error("Error while parsing structured data.");
    if (wellKnown) noteField(notes, typeDef, i, current, short, tdu.data, offset, values[i]);
    offset += current.totalLength;
    length -= current.totalLength;
    previous = current;
  }

  const instance = typeDef.createInstance();
  for (let i = 0; i < typeDef.properties.length; i++)
    typeDef.setProperty(instance, typeDef.properties[i].name, values[i]);
  for (const [name, note] of notes) noteWireField(instance, name, note);
  if (wellKnown) noteWellKnownRecord();
  return instance;
}

/**
 * Rule 0 of docs/tensor-quantized.md, "Validation", goes by wire type: for a well-known record,
 * an integer field that arrived as anything but an integer is noted with the record, and its
 * `validate` reads the note. The parser itself refuses nothing.
 */
function noteField(
  notes: Array<[string, WireFieldNote]>,
  typeDef: ITypeDef,
  index: number,
  current: ParsedTdu,
  short: boolean,
  data: Uint8Array,
  offset: number,
  value: unknown,
): void {
  const property = typeDef.properties[index];
  if (!arrivedOutsideIntegerDeclaration(property.valueType, current.identifier, current.metadata)) return;
  notes.push([
    property.name,
    { value, bytes: short ? null : data.slice(offset, offset + current.totalLength) },
  ]);
}

/** Decode an enum TDU: a single constant-index byte resolved via the typedef. */
function enumParser(tdu: ParsedTdu, typeDef: ITypeDef): unknown {
  const index = tdu.data[tdu.payloadOffset];
  return typeDef.constants?.[index]?.value;
}

/** Decode the payload of a `TypedList<element>` TDU into a JS array. */
function typedArrayParser(tdu: ParsedTdu, element: Tru, warehouse: unknown): unknown[] {
  const start = tdu.payloadOffset;
  const end = start + tdu.payloadLength;

  if (isPackedFloat(element)) return packedFloatParser(tdu, element, warehouse);

  switch (element.identifier) {
    case TruIdentifier.Int16:
      ensureTypedArrayBudget(tdu, warehouse, 2);
      return GroupInt16Codec.decode(tdu.data, start, end, decodedArrayGuard(warehouse, 2));
    case TruIdentifier.Int32:
      ensureTypedArrayBudget(tdu, warehouse, 4);
      return GroupInt32Codec.decode(tdu.data, start, end, decodedArrayGuard(warehouse, 4));
    case TruIdentifier.Int64:
      ensureTypedArrayBudget(tdu, warehouse, 8);
      return GroupInt64Codec.decode(tdu.data, start, end, decodedArrayGuard(warehouse, 8));
    case TruIdentifier.UInt16:
      ensureTypedArrayBudget(tdu, warehouse, 2);
      return GroupUInt16Codec.decode(tdu.data, start, end, decodedArrayGuard(warehouse, 2));
    case TruIdentifier.UInt32:
      ensureTypedArrayBudget(tdu, warehouse, 4);
      return GroupUInt32Codec.decode(tdu.data, start, end, decodedArrayGuard(warehouse, 4));
    case TruIdentifier.UInt64:
      ensureTypedArrayBudget(tdu, warehouse, 8);
      return GroupUInt64Codec.decode(tdu.data, start, end, decodedArrayGuard(warehouse, 8));
    default: {
      const list: unknown[] = [];
      let offset = start;
      let length = tdu.payloadLength;
      let previous: ParsedTdu | null = null;

      while (length > 0) {
        const current = ParsedTdu.parseSync(tdu.data, offset, end, warehouse);
        current.depth = tdu.depth + 1;
        if (current.tduClass === TduClass.Invalid) throw new Error("Unknown type.");

        if (current.identifier === TduIdentifier.TypeContinuation && previous) {
          current.tduClass = previous.tduClass;
          current.identifier = previous.identifier;
          current.metadata = previous.metadata;
        } else if (current.identifier === TduIdentifier.TypeOfTarget) {
          current.tduClass = TduClass.Typed;
          current.identifier = TduIdentifier.Typed;
          current.metadata = element;
          current.index = TduIdentifier.Typed & 0x7;
        }

        list.push(parseSyncTdu(current, warehouse));
        ensureCollectionCount(warehouse, list.length, pointerSize);

        if (current.totalLength <= 0)
          throw new Error("Error while parsing structured data.");
        offset += current.totalLength;
        length -= current.totalLength;
        previous = current;
      }
      return list;
    }
  }
}

/** Decode a `TypedMap<key,value>` TDU (two TypeOfTarget-wrapped arrays) to a JS Map. */
function typedMapParser(
  tdu: ParsedTdu,
  keyTru: Tru,
  valueTru: Tru,
  warehouse: unknown,
): Map<unknown, unknown> {
  const keysTdu = ParsedTdu.parseSync(
    tdu.data,
    tdu.payloadOffset,
    tdu.payloadOffset + tdu.payloadLength,
    warehouse,
  );
  const valuesTdu = ParsedTdu.parseSync(
    tdu.data,
    keysTdu.payloadOffset + keysTdu.payloadLength,
    tdu.ends,
    warehouse,
  );
  keysTdu.depth = valuesTdu.depth = tdu.depth;

  const keys = typedArrayParser(keysTdu, keyTru, warehouse);
  const values = typedArrayParser(valuesTdu, valueTru, warehouse);
  ensureCollectionCount(warehouse, keys.length, pointerSize * 2);

  const map = new Map<unknown, unknown>();
  for (let i = 0; i < keys.length; i++) map.set(keys[i], values[i]);
  return map;
}

/**
 * The type an element of a tuple is read as: `TypeOfTarget` takes the declared type of the
 * element, `TypeContinuation` the type of the element before it, as in a list (the TDU rules
 * allow both in any container). A continuation of the first element is left as it is and
 * fails as an extension TDU.
 */
function tupleElementType(current: ParsedTdu, declared: Tru, previous: ParsedTdu | null): void {
  if (current.identifier === TduIdentifier.TypeOfTarget) {
    current.tduClass = TduClass.Typed;
    current.identifier = TduIdentifier.Typed;
    current.metadata = declared;
    current.index = TduIdentifier.Typed & 0x7;
  } else if (current.identifier === TduIdentifier.TypeContinuation && previous) {
    current.tduClass = previous.tduClass;
    current.identifier = previous.identifier;
    current.metadata = previous.metadata;
    current.index = previous.index;
  }
}

/** Decode a `TupleN<...>` TDU to a JS array (in element order). */
function tupleParser(tdu: ParsedTdu, subTrus: Tru[], warehouse: unknown): unknown[] {
  ensureCollectionCount(warehouse, subTrus.length, pointerSize);
  const results: unknown[] = [];
  let offset = tdu.payloadOffset;
  let length = tdu.payloadLength;
  const ends = offset + length;
  let previous: ParsedTdu | null = null;

  for (let i = 0; i < subTrus.length; i++) {
    const current = ParsedTdu.parseSync(tdu.data, offset, ends, warehouse);
    current.depth = tdu.depth + 1;
    if (current.tduClass === TduClass.Invalid) throw new Error("Unknown type.");

    tupleElementType(current, subTrus[i], previous);
    results.push(parseSyncTdu(current, warehouse));

    if (current.totalLength <= 0)
      throw new Error("Error while parsing structured data.");
    offset += current.totalLength;
    length -= current.totalLength;
    previous = current;
  }

  return results;
}

/** Decode a `TduIdentifier.TypeDef` (0x81) payload into a {@link TypeDefInfo}. */
export const typeDefInfoParser: Parser = (tdu, warehouse) => {
  const parsed = parseSync(tdu.data, tdu.payloadOffset, warehouse, tdu.depth + 1);
  if (parsed.length !== tdu.payloadLength)
    throw new Error("The TypeDef payload contains trailing or incomplete data.");
  return hydrateTypeDefInfo(fromIndexedMap(TypeDefInfo, parsed.value));
};

/** Decode a `TduIdentifier.TRU` (0x82) payload into a standalone {@link Tru} value. */
export const truParser: Parser = (tdu, warehouse) => {
  const parsed = Tru.parseSync(tdu.data, tdu.payloadOffset, warehouse);
  if (parsed.size !== tdu.payloadLength)
    throw new Error("The TRU payload contains trailing or incomplete data.");
  return parsed.value;
};

/**
 * `fromIndexedMap` only assigns already-fully-decoded values generically; the
 * member-list fields (`properties`/`functions`/`events`/`constants`, and a
 * function's `arguments`) decode as arrays of plain `Map`s (each a nested,
 * generically-decoded `IndexedStructure` payload) that must be converted to
 * their concrete `*DefInfo` classes by hand at this known call site.
 */
function hydrateTypeDefInfo(info: TypeDefInfo): TypeDefInfo {
  // Dynamic numeric TDUs use the narrowest lossless width, so small UInt64
  // values decode as numbers. Normalize protocol identifiers back to bigint
  // at the typed structure boundary; callers must never observe a lossy or
  // width-dependent TypeDef id representation.
  info.id = BigInt(info.id);
  if (info.parent != null) info.parent = BigInt(info.parent);
  if (Array.isArray(info.properties))
    info.properties = info.properties.map((m) => fromIndexedMap(PropertyDefInfo, m));
  if (Array.isArray(info.functions))
    info.functions = info.functions.map((m) => hydrateFunctionDefInfo(fromIndexedMap(FunctionDefInfo, m)));
  if (Array.isArray(info.events))
    info.events = info.events.map((m) => fromIndexedMap(EventDefInfo, m));
  if (Array.isArray(info.constants))
    info.constants = info.constants.map((m) => fromIndexedMap(ConstantDefInfo, m));
  return info;
}

function hydrateFunctionDefInfo(fn: FunctionDefInfo): FunctionDefInfo {
  if (Array.isArray(fn.arguments))
    fn.arguments = fn.arguments.map((a) => fromIndexedMap(ArgumentDefInfo, a));
  return fn;
}

// ---- async parsers ------------------------------------------------------
//
// Async twins of the parsers above, needed only because a `Tru`/`TypeDef`
// value anywhere in a decoded tree (most commonly a `PropertyDefInfo.valueType`
// or `FunctionDefInfo.returnType` inside a `TypeDefInfo`) may reference a
// remote TypeDef that hasn't been fetched yet. Each is a mechanical
// `await`-ified copy of its sync counterpart — matching the C# source, which
// also doesn't share code between its sync and async parser families.

/**
 * Async twin of {@link parseDynamicArray}. `stateIndex` names the one item that is the state
 * of a property and may therefore be a tensor head (docs/tensor-large.md, "Head"); a list has
 * none unless a caller says so.
 */
async function parseDynamicArrayAsync(
  tdu: ParsedTdu,
  warehouse: unknown,
  remoteResolver: RemoteTypeDefResolver | undefined,
  requestSequence: readonly bigint[] | null,
  stateIndex = -1,
  allowRagged = false,
): Promise<unknown[]> {
  const list: unknown[] = [];
  let offset = tdu.payloadOffset;
  let length = tdu.payloadLength;
  const ends = offset + length;
  let previous: ParsedTdu | null = null;

  while (length > 0) {
    const current = await ParsedTdu.parseAsync(
      tdu.data,
      offset,
      ends,
      warehouse,
      remoteResolver,
      requestSequence,
    );
    current.depth = tdu.depth + 1;
    if (current.tduClass === TduClass.Invalid) throw new Error("Unknown type.");

    if (current.identifier === TduIdentifier.TypeContinuation && previous) {
      current.tduClass = previous.tduClass;
      current.identifier = previous.identifier;
      current.metadata = previous.metadata;
    }

    // The value of a property notification may be a tensor without its elements.
    const head = list.length === stateIndex ? TensorHead.tryRead(current, allowRagged, warehouse) : null;
    list.push(head ?? (await parseAsyncTdu(current, warehouse, remoteResolver, requestSequence)));
    ensureCollectionCount(warehouse, list.length, pointerSize);

    if (current.totalLength <= 0)
      throw new Error("Error while parsing structured data.");
    offset += current.totalLength;
    length -= current.totalLength;
    previous = current;
  }

  return list;
}

export const listParserAsync: AsyncParser = (t, w, r, s) => parseDynamicArrayAsync(t, w, r, s);

/**
 * The arguments of a property notification: a list whose item `stateIndex` is the value of the
 * property, the one item that may be a {@link TensorHead}; a ragged head only where
 * `allowRagged` is true.
 *
 * @internal
 */
export function stateListParserAsync(
  tdu: ParsedTdu,
  stateIndex: number,
  warehouse: unknown,
  remoteResolver: RemoteTypeDefResolver | undefined,
  requestSequence: readonly bigint[] | null,
  allowRagged = false,
): Promise<unknown[]> {
  return parseDynamicArrayAsync(tdu, warehouse, remoteResolver, requestSequence, stateIndex, allowRagged);
}
export const resourceListParserAsync: AsyncParser = (t, w, r, s) => parseDynamicArrayAsync(t, w, r, s);
export const recordListParserAsync: AsyncParser = (t, w, r, s) => parseDynamicArrayAsync(t, w, r, s);
export const mapParserAsync: AsyncParser = async (t, w, r, s) => {
  const flat = await parseDynamicArrayAsync(t, w, r, s);
  const map = new Map<unknown, unknown>();
  for (let i = 0; i + 1 < flat.length; i += 2) map.set(flat[i], flat[i + 1]);
  return map;
};
export const mapListParserAsync: AsyncParser = (t, w, r, s) => parseDynamicArrayAsync(t, w, r, s);
export const rawDataParserAsync: AsyncParser = async (t, w) => rawDataParser(t, w);
export const stringParserAsync: AsyncParser = async (t, w) => stringParser(t, w);
export const resourceLinkParserAsync: AsyncParser = async (t, w, r) => {
  const link = resourceLinkParser(t, w) as ResourceLink;
  return r?.resolveResourceLink ? await r.resolveResourceLink(link.link) : link;
};

export const typedParserAsync: AsyncParser = async (tdu, warehouse, remoteResolver, requestSequence) => {
  const tru = tdu.metadata;
  if (tru instanceof TruComposite) {
    switch (tru.identifier) {
      case TruIdentifier.TypedList:
        return typedArrayParserAsync(tdu, tru.subTypes[0], warehouse, remoteResolver, requestSequence);
      case TruIdentifier.TypedMap:
        return typedMapParserAsync(
          tdu,
          tru.subTypes[0],
          tru.subTypes[1],
          warehouse,
          remoteResolver,
          requestSequence,
        );
      case TruIdentifier.Tuple2:
      case TruIdentifier.Tuple3:
      case TruIdentifier.Tuple4:
      case TruIdentifier.Tuple5:
      case TruIdentifier.Tuple6:
      case TruIdentifier.Tuple7:
        return tupleParserAsync(tdu, tru.subTypes, warehouse, remoteResolver, requestSequence);
      default:
        throw new Error("Unsupported type for typed parser.");
    }
  }
  if (tru instanceof TruTensor) return tensorParser(tdu, tru, warehouse);
  if (tru instanceof TruRagged) return raggedParser(tdu, tru, warehouse);
  if (tru instanceof TruTypeDef)
    return typedObjectParserAsync(tdu, tru.typeDef, warehouse, remoteResolver, requestSequence);
  throw new Error("Unknown TRU.");
};

async function typedObjectParserAsync(
  tdu: ParsedTdu,
  typeDef: ITypeDef,
  warehouse: unknown,
  remoteResolver: RemoteTypeDefResolver | undefined,
  requestSequence: readonly bigint[] | null,
): Promise<unknown> {
  if (typeDef.kind === TypeDefKind.Record)
    return recordParserAsync(tdu, typeDef, warehouse, remoteResolver, requestSequence);
  if (typeDef.kind === TypeDefKind.Enum) return enumParser(tdu, typeDef);
  throw new Error("Typed resource parsing is not supported yet.");
}

async function recordParserAsync(
  tdu: ParsedTdu,
  typeDef: ITypeDef,
  warehouse: unknown,
  remoteResolver: RemoteTypeDefResolver | undefined,
  requestSequence: readonly bigint[] | null,
  onHead?: HeadReader,
): Promise<object> {
  ensureCollectionCount(warehouse, typeDef.properties.length, pointerSize);
  const values: unknown[] = [];
  let offset = tdu.payloadOffset;
  let length = tdu.payloadLength;
  const ends = offset + length;
  let previous: ParsedTdu | null = null;
  const wellKnown = isWellKnownTypeDef(typeDef);
  const notes: Array<[string, WireFieldNote]> = [];

  for (let i = 0; i < typeDef.properties.length; i++) {
    const current = await ParsedTdu.parseAsync(
      tdu.data,
      offset,
      ends,
      warehouse,
      remoteResolver,
      requestSequence,
    );
    current.depth = tdu.depth + 1;
    if (current.tduClass === TduClass.Invalid) throw new Error("Unknown type.");
    const short = current.tduClass === TduClass.Extension;

    // A field of a record in a position that leases (docs/tensor-arguments.md) may be a head,
    // in its complete typed form only: it is read before a short form takes another's type.
    const head = onHead ? TensorHead.tryRead(current, true, warehouse) : null;
    if (head) values.push(onHead!(head, i));
    else {
      if (current.identifier === TduIdentifier.TypeContinuation && previous) {
        current.tduClass = previous.tduClass;
        current.identifier = previous.identifier;
        current.metadata = previous.metadata;
      } else if (current.identifier === TduIdentifier.TypeOfTarget) {
        current.tduClass = TduClass.Typed;
        current.identifier = TduIdentifier.Typed;
        current.metadata = typeDef.properties[i].valueType ?? null;
        current.index = TduIdentifier.Typed & 0x7;
      }

      values.push(await parseAsyncTdu(current, warehouse, remoteResolver, requestSequence));
    }

    if (current.totalLength <= 0)
      throw new Error("Error while parsing structured data.");
    // A head is a tensor, which the value itself says; only a decoded field is noted.
    if (wellKnown && !head) noteField(notes, typeDef, i, current, short, tdu.data, offset, values[i]);
    offset += current.totalLength;
    length -= current.totalLength;
    previous = current;
  }

  const instance = typeDef.createInstance();
  for (let i = 0; i < typeDef.properties.length; i++)
    typeDef.setProperty(instance, typeDef.properties[i].name, values[i]);
  for (const [name, note] of notes) noteWireField(instance, name, note);
  if (wellKnown) noteWellKnownRecord();
  return instance;
}

async function typedArrayParserAsync(
  tdu: ParsedTdu,
  element: Tru,
  warehouse: unknown,
  remoteResolver: RemoteTypeDefResolver | undefined,
  requestSequence: readonly bigint[] | null,
): Promise<unknown[]> {
  const start = tdu.payloadOffset;
  const end = start + tdu.payloadLength;

  if (isPackedFloat(element)) return packedFloatParser(tdu, element, warehouse);

  switch (element.identifier) {
    case TruIdentifier.Int16:
      ensureTypedArrayBudget(tdu, warehouse, 2);
      return GroupInt16Codec.decode(tdu.data, start, end, decodedArrayGuard(warehouse, 2));
    case TruIdentifier.Int32:
      ensureTypedArrayBudget(tdu, warehouse, 4);
      return GroupInt32Codec.decode(tdu.data, start, end, decodedArrayGuard(warehouse, 4));
    case TruIdentifier.Int64:
      ensureTypedArrayBudget(tdu, warehouse, 8);
      return GroupInt64Codec.decode(tdu.data, start, end, decodedArrayGuard(warehouse, 8));
    case TruIdentifier.UInt16:
      ensureTypedArrayBudget(tdu, warehouse, 2);
      return GroupUInt16Codec.decode(tdu.data, start, end, decodedArrayGuard(warehouse, 2));
    case TruIdentifier.UInt32:
      ensureTypedArrayBudget(tdu, warehouse, 4);
      return GroupUInt32Codec.decode(tdu.data, start, end, decodedArrayGuard(warehouse, 4));
    case TruIdentifier.UInt64:
      ensureTypedArrayBudget(tdu, warehouse, 8);
      return GroupUInt64Codec.decode(tdu.data, start, end, decodedArrayGuard(warehouse, 8));
    default: {
      const list: unknown[] = [];
      let offset = start;
      let length = tdu.payloadLength;
      let previous: ParsedTdu | null = null;

      while (length > 0) {
        const current = await ParsedTdu.parseAsync(
          tdu.data,
          offset,
          end,
          warehouse,
          remoteResolver,
          requestSequence,
        );
        current.depth = tdu.depth + 1;
        if (current.tduClass === TduClass.Invalid) throw new Error("Unknown type.");

        if (current.identifier === TduIdentifier.TypeContinuation && previous) {
          current.tduClass = previous.tduClass;
          current.identifier = previous.identifier;
          current.metadata = previous.metadata;
        } else if (current.identifier === TduIdentifier.TypeOfTarget) {
          current.tduClass = TduClass.Typed;
          current.identifier = TduIdentifier.Typed;
          current.metadata = element;
          current.index = TduIdentifier.Typed & 0x7;
        }

        list.push(await parseAsyncTdu(current, warehouse, remoteResolver, requestSequence));
        ensureCollectionCount(warehouse, list.length, pointerSize);

        if (current.totalLength <= 0)
          throw new Error("Error while parsing structured data.");
        offset += current.totalLength;
        length -= current.totalLength;
        previous = current;
      }
      return list;
    }
  }
}

async function typedMapParserAsync(
  tdu: ParsedTdu,
  keyTru: Tru,
  valueTru: Tru,
  warehouse: unknown,
  remoteResolver: RemoteTypeDefResolver | undefined,
  requestSequence: readonly bigint[] | null,
): Promise<Map<unknown, unknown>> {
  const keysTdu = await ParsedTdu.parseAsync(
    tdu.data,
    tdu.payloadOffset,
    tdu.payloadOffset + tdu.payloadLength,
    warehouse,
    remoteResolver,
    requestSequence,
  );
  const valuesTdu = await ParsedTdu.parseAsync(
    tdu.data,
    keysTdu.payloadOffset + keysTdu.payloadLength,
    tdu.ends,
    warehouse,
    remoteResolver,
    requestSequence,
  );
  keysTdu.depth = valuesTdu.depth = tdu.depth;

  const keys = await typedArrayParserAsync(keysTdu, keyTru, warehouse, remoteResolver, requestSequence);
  const values = await typedArrayParserAsync(
    valuesTdu,
    valueTru,
    warehouse,
    remoteResolver,
    requestSequence,
  );
  ensureCollectionCount(warehouse, keys.length, pointerSize * 2);

  const map = new Map<unknown, unknown>();
  for (let i = 0; i < keys.length; i++) map.set(keys[i], values[i]);
  return map;
}

async function tupleParserAsync(
  tdu: ParsedTdu,
  subTrus: Tru[],
  warehouse: unknown,
  remoteResolver: RemoteTypeDefResolver | undefined,
  requestSequence: readonly bigint[] | null,
  onHead?: HeadReader,
): Promise<unknown[]> {
  ensureCollectionCount(warehouse, subTrus.length, pointerSize);
  const results: unknown[] = [];
  let offset = tdu.payloadOffset;
  let length = tdu.payloadLength;
  const ends = offset + length;
  let previous: ParsedTdu | null = null;

  for (let i = 0; i < subTrus.length; i++) {
    const current = await ParsedTdu.parseAsync(
      tdu.data,
      offset,
      ends,
      warehouse,
      remoteResolver,
      requestSequence,
    );
    current.depth = tdu.depth + 1;
    if (current.tduClass === TduClass.Invalid) throw new Error("Unknown type.");

    // As for the fields of a record: a head in its complete typed form only, looked at
    // before a continuation takes the type of the element before it.
    const head = onHead ? TensorHead.tryRead(current, true, warehouse) : null;
    if (head) results.push(onHead!(head, i));
    else {
      tupleElementType(current, subTrus[i], previous);
      results.push(await parseAsyncTdu(current, warehouse, remoteResolver, requestSequence));
    }

    if (current.totalLength <= 0)
      throw new Error("Error while parsing structured data.");
    offset += current.totalLength;
    length -= current.totalLength;
    previous = current;
  }

  return results;
}

/**
 * What a reader does with a head it finds where a head may be: `member` is the field of the
 * record or the element of the tuple that holds it, or `null` when the head is the item itself.
 * What it returns stands in the decoded value where the head was.
 *
 * @internal
 */
export type HeadReader = (head: TensorHead, member: number | null) => unknown;

const TUPLES: ReadonlySet<TruIdentifier> = new Set([
  TruIdentifier.Tuple2,
  TruIdentifier.Tuple3,
  TruIdentifier.Tuple4,
  TruIdentifier.Tuple5,
  TruIdentifier.Tuple6,
  TruIdentifier.Tuple7,
]);

/**
 * Decode one item where a leased value may be (docs/tensor-arguments.md, "Where a head is
 * valid"): an argument of a call, or the value of a `Leased` reply. The item may be a head; a
 * `Record` or `Tuple` may hold heads as fields or elements, one level down and no deeper.
 * Anything else, and everything inside, is decoded as {@link parseAsyncTdu} decodes it, which
 * never reads a head. A head is recognized only in its complete typed form, so `current` is
 * looked at before a `TypeContinuation` takes the type of `previous`.
 *
 * @internal
 */
export async function leasedItemParserAsync(
  current: ParsedTdu,
  previous: ParsedTdu | null,
  warehouse: unknown,
  remoteResolver: RemoteTypeDefResolver | undefined,
  requestSequence: readonly bigint[] | null,
  onHead: HeadReader,
): Promise<unknown> {
  const head = TensorHead.tryRead(current, true, warehouse);
  if (head) return onHead(head, null);

  if (current.identifier === TduIdentifier.TypeContinuation && previous) {
    current.tduClass = previous.tduClass;
    current.identifier = previous.identifier;
    current.metadata = previous.metadata;
  }

  if (current.tduClass === TduClass.Typed && current.identifier === TduIdentifier.Typed) {
    const tru = current.metadata;
    if (tru instanceof TruTypeDef && tru.typeDef.kind === TypeDefKind.Record)
      return recordParserAsync(current, tru.typeDef, warehouse, remoteResolver, requestSequence, onHead);
    if (tru instanceof TruComposite && TUPLES.has(tru.identifier))
      return tupleParserAsync(current, tru.subTypes, warehouse, remoteResolver, requestSequence, onHead);
  }
  return parseAsyncTdu(current, warehouse, remoteResolver, requestSequence);
}

/**
 * The items of a typed array, decoded as its parser decodes them.
 *
 * @internal
 */
export function typedArrayItemsAsync(
  tdu: ParsedTdu,
  element: Tru,
  warehouse: unknown,
  remoteResolver: RemoteTypeDefResolver | undefined,
  requestSequence: readonly bigint[] | null,
): Promise<unknown[]> {
  return typedArrayParserAsync(tdu, element, warehouse, remoteResolver, requestSequence);
}

/** Async twin of {@link typeDefInfoParser}. */
export const typeDefInfoParserAsync: AsyncParser = async (
  tdu,
  warehouse,
  remoteResolver,
  requestSequence,
) => {
  const parsed = await parseAsync(
    tdu.data,
    tdu.payloadOffset,
    warehouse,
    remoteResolver,
    requestSequence,
    tdu.depth + 1,
  );
  if (parsed.length !== tdu.payloadLength)
    throw new Error("The TypeDef payload contains trailing or incomplete data.");
  return hydrateTypeDefInfo(fromIndexedMap(TypeDefInfo, parsed.value));
};

/** Async twin of {@link truParser}. */
export const truParserAsync: AsyncParser = async (tdu, warehouse, remoteResolver, requestSequence) => {
  const parsed = await Tru.parseAsync(
    tdu.data,
    tdu.payloadOffset,
    warehouse,
    remoteResolver,
    requestSequence,
  );
  if (parsed.size !== tdu.payloadLength)
    throw new Error("The TRU payload contains trailing or incomplete data.");
  return parsed.value;
};
