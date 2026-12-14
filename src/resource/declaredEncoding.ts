import { Tru, TruComposite, TruPrimitive, TruRagged, TruTensor, TruTypeDef } from "../data/Tru.js";
import { TruIdentifier } from "../data/TruIdentifier.js";
import { TypedList, TypedMap, TypedTuple, type TypedListValues } from "../data/descriptors.js";
import { TypeDefKind, type ITypeDef } from "../data/types/ITypeDef.js";
import {
  Char16,
  Float32,
  Int16,
  Int32,
  Int64,
  Int8,
  UInt16,
  UInt32,
  UInt64,
  UInt8,
} from "../data/widths.js";
import { Decimal128 } from "../data/Decimal128.js";
import { DeclaredRecord } from "./records.js";

/**
 * Raised when a value about to be sent does not fit the type its member declares: a fraction or
 * an out-of-range number where an integer is declared, a plain object with a field the record
 * does not have, `null` where a value type is declared. The message names the member, the
 * declared type and why:
 *
 * ```
 * Argument `count` of `TakeInt` is declared Int32 and cannot hold 2.7: it is not an integer.
 * ```
 *
 * It is raised before anything is sent (docs/declared-types.md).
 */
export class DeclaredTypeError extends TypeError {
  constructor(message: string) {
    super(message);
    this.name = "DeclaredTypeError";
  }
}

interface IntegerRange {
  readonly min: bigint;
  readonly max: bigint;
  readonly wrap: (value: bigint) => unknown;
}

const INTEGERS: ReadonlyMap<TruIdentifier, IntegerRange> = new Map<TruIdentifier, IntegerRange>([
  [TruIdentifier.Int8, { min: -128n, max: 127n, wrap: (v) => new Int8(Number(v)) }],
  [TruIdentifier.UInt8, { min: 0n, max: 255n, wrap: (v) => new UInt8(Number(v)) }],
  [TruIdentifier.Int16, { min: -32768n, max: 32767n, wrap: (v) => new Int16(Number(v)) }],
  [TruIdentifier.UInt16, { min: 0n, max: 65535n, wrap: (v) => new UInt16(Number(v)) }],
  [TruIdentifier.Char, { min: 0n, max: 65535n, wrap: (v) => new Char16(Number(v)) }],
  [TruIdentifier.Int32, { min: -(2n ** 31n), max: 2n ** 31n - 1n, wrap: (v) => new Int32(Number(v)) }],
  [TruIdentifier.UInt32, { min: 0n, max: 2n ** 32n - 1n, wrap: (v) => new UInt32(Number(v)) }],
  [TruIdentifier.Int64, { min: -(2n ** 63n), max: 2n ** 63n - 1n, wrap: (v) => new Int64(v) }],
  [TruIdentifier.UInt64, { min: 0n, max: 2n ** 64n - 1n, wrap: (v) => new UInt64(v) }],
]);

/** The element types a typed list writes in the Gvwie group form, which takes bare numbers. */
const GROUPED: ReadonlySet<TruIdentifier> = new Set([
  TruIdentifier.Int16,
  TruIdentifier.UInt16,
  TruIdentifier.Int32,
  TruIdentifier.UInt32,
  TruIdentifier.Int64,
  TruIdentifier.UInt64,
]);

/** The declared types that are .NET value types: `null` is refused unless they are nullable. */
const VALUE_TYPES: ReadonlySet<TruIdentifier> = new Set([
  ...INTEGERS.keys(),
  TruIdentifier.Bool,
  TruIdentifier.Float32,
  TruIdentifier.Float64,
  TruIdentifier.DateTime,
  TruIdentifier.Decimal,
  TruIdentifier.Int128,
  TruIdentifier.UInt128,
]);

const WIDTH_WRAPPERS = [Int8, UInt8, Int16, UInt16, Int32, UInt32, Int64, UInt64, Float32, Char16];

function isWidthWrapper(value: unknown): boolean {
  return WIDTH_WRAPPERS.some((wrapper) => value instanceof wrapper);
}

/** An object written as `{ ... }` or made with `Object.create(null)`: what a record is given as. */
export function isPlainObject(value: unknown): value is { [key: string]: unknown } {
  if (value === null || typeof value !== "object") return false;
  const prototype = Object.getPrototypeOf(value);
  return prototype === Object.prototype || prototype === null;
}

function show(value: unknown): string {
  if (typeof value === "bigint") return `${value}n`;
  if (typeof value === "string") return JSON.stringify(value);
  if (Array.isArray(value)) return "an array";
  if (value instanceof Map) return "a Map";
  if (isPlainObject(value)) return "a plain object";
  if (value !== null && typeof value === "object") return `a ${value.constructor?.name ?? "value"}`;
  return String(value);
}

function declaredName(declared: Tru): string {
  const text = declared.toString();
  return declared.nullable && text.endsWith("?") ? text.slice(0, -1) : text;
}

function refuse(member: string, declared: Tru, value: unknown, why: string): never {
  throw new DeclaredTypeError(`${member} is declared ${declaredName(declared)} and cannot hold ${show(value)}: ${why}.`);
}

/**
 * The value to send for a member declared as `declared`, encoded by that type
 * (docs/declared-types.md):
 *
 * - a number or a `bigint` where an integer type is declared becomes that width, after checking
 *   that it is an integer the type holds (a 64-bit number must be a safe integer; pass a `bigint`
 *   beyond 2^53); a number where `Float32` is declared is written as one;
 * - a plain object where a record is declared becomes that record, its own fields matched to the
 *   record's by exact name, recursively; a field the record does not have is an error;
 * - an array where a typed list is declared becomes that list, each element encoded by the
 *   element type; an array where a tuple is declared becomes that tuple; a `Map`, or a plain
 *   object for a map keyed by strings, becomes the typed map;
 * - `null` or `undefined` where a non-nullable value type (a number, `Bool`, `DateTime`) is
 *   declared is an error;
 * - a value already in a typed form (a width wrapper such as `i32(5)`, a `TypedList`, a record
 *   instance, a tensor, a resource) and anything where `Dynamic` is declared is sent as it is.
 *
 * Tensors and ragged tensors are not judged here: `castToDeclared` applies their own rules.
 *
 * @param member the start of the error's sentence, such as ``Argument `count` of `Take` ``
 */
export function encodeDeclared(declared: Tru | null | undefined, value: unknown, member: () => string): unknown {
  if (declared == null) return value;
  const id = declared.identifier;
  if (id === TruIdentifier.Dynamic || id === TruIdentifier.Void) return value;

  if (value === null || value === undefined) {
    if (!declared.nullable && declared instanceof TruPrimitive && VALUE_TYPES.has(id))
      refuse(member(), declared, value, "the type is not nullable");
    return null;
  }

  if (declared instanceof TruTensor || declared instanceof TruRagged) return value;
  if (isWidthWrapper(value)) return value;

  if (declared instanceof TruPrimitive) return encodePrimitive(declared, value, member);
  if (declared instanceof TruTypeDef) return encodeTypeDef(declared, value, member);
  if (declared instanceof TruComposite) return encodeComposite(declared, value, member);
  return value;
}

function encodePrimitive(declared: TruPrimitive, value: unknown, member: () => string): unknown {
  const id = declared.identifier;
  if (id === TruIdentifier.Char && typeof value === "string" && value.length === 1)
    return new Char16(value.charCodeAt(0));
  const range = INTEGERS.get(id);
  if (range) return range.wrap(integerOf(declared, range, value, member));

  switch (id) {
    case TruIdentifier.Float32:
    case TruIdentifier.Float64: {
      let number: number;
      if (typeof value === "number") number = value;
      else if (typeof value === "bigint") {
        number = Number(value);
        if (BigInt(number) !== value) refuse(member(), declared, value, "it has no exact floating-point value");
      } else return refuse(member(), declared, value, "a number is expected");
      return id === TruIdentifier.Float32 ? new Float32(number) : number;
    }
    case TruIdentifier.Decimal:
      if (typeof value === "number") {
        if (!Number.isFinite(value)) refuse(member(), declared, value, "a decimal is finite");
        return Decimal128.fromNumber(value);
      }
      if (typeof value === "bigint") return Decimal128.parse(value.toString());
      return value;
    case TruIdentifier.Bool:
      if (typeof value !== "boolean") refuse(member(), declared, value, "a boolean is expected");
      return value;
    default:
      return value;
  }
}

/** The integer `value` stands for under `declared`, or a {@link DeclaredTypeError}. */
function integerOf(declared: Tru, range: IntegerRange, value: unknown, member: () => string): bigint {
  let integer: bigint;
  if (typeof value === "bigint") integer = value;
  else if (typeof value === "number") {
    if (!Number.isFinite(value)) refuse(member(), declared, value, "it is not a finite number");
    if (!Number.isInteger(value)) refuse(member(), declared, value, "it is not an integer");
    if (!Number.isSafeInteger(value))
      refuse(member(), declared, value, "it is beyond 2^53 and may have lost precision; pass a bigint");
    integer = BigInt(value);
  } else return refuse(member(), declared, value, "a number or a bigint is expected");
  if (integer < range.min || integer > range.max)
    refuse(member(), declared, value, `it is out of the range ${range.min} to ${range.max}`);
  return integer;
}

function encodeTypeDef(declared: TruTypeDef, value: unknown, member: () => string): unknown {
  const typeDef = declared.typeDef;
  if (typeDef.kind !== TypeDefKind.Record || !isPlainObject(value)) return value;
  return encodeRecord(typeDef, value, member);
}

/**
 * A plain object as the record `typeDef` declares. Fields are matched by their exact names, as
 * a received record has them (`{ Id, Total }` for a .NET record), so a received record can be
 * sent back as it is. A field the record does not have is an error; one the object leaves out is
 * sent as `null`.
 */
function encodeRecord(typeDef: ITypeDef, value: { [key: string]: unknown }, member: () => string): DeclaredRecord {
  const names = new Set(typeDef.properties.map((property) => property.name));
  for (const key of Object.keys(value))
    if (!names.has(key)) {
      const near = typeDef.properties.find((property) => property.name.toLowerCase() === key.toLowerCase());
      throw new DeclaredTypeError(
        `${member()} is declared ${typeDef.name}, which has no field \`${key}\`` +
          (near ? ` (fields are matched by exact name: did you mean \`${near.name}\`?)` : "") +
          `. Its fields are ${[...names].map((name) => `\`${name}\``).join(", ")}.`,
      );
    }
  const fields = typeDef.properties.map((property) =>
    encodeDeclared(property.valueType, value[property.name], () => `Field \`${property.name}\` of ${member()}`),
  );
  return new DeclaredRecord(typeDef, fields);
}

function encodeComposite(declared: TruComposite, value: unknown, member: () => string): unknown {
  switch (declared.identifier) {
    case TruIdentifier.TypedList: {
      if (!Array.isArray(value)) return value;
      return new TypedList(declared.subTypes[0], listValues(declared.subTypes[0], value, member));
    }
    case TruIdentifier.TypedMap: {
      const [keyType, valueType] = declared.subTypes;
      let entries: Array<readonly [unknown, unknown]>;
      if (value instanceof Map) entries = [...value.entries()];
      else if (isPlainObject(value) && keyType.identifier === TruIdentifier.String)
        entries = Object.entries(value);
      else return value;
      return new TypedMap(
        keyType,
        valueType,
        entries.map(([key, item]) => [
          encodeDeclared(keyType, key, () => `A key of ${member()}`),
          encodeDeclared(valueType, item, () => `The value at ${String(key)} of ${member()}`),
        ]),
      );
    }
    case TruIdentifier.Tuple2:
    case TruIdentifier.Tuple3:
    case TruIdentifier.Tuple4:
    case TruIdentifier.Tuple5:
    case TruIdentifier.Tuple6:
    case TruIdentifier.Tuple7: {
      if (!Array.isArray(value)) return value;
      if (value.length !== declared.subTypes.length)
        refuse(member(), declared, value, `a tuple of ${declared.subTypes.length} elements is expected, not ${value.length}`);
      return new TypedTuple(
        declared.subTypes,
        value.map((item, index) => encodeDeclared(declared.subTypes[index], item, () => `Element ${index} of ${member()}`)),
      );
    }
    default:
      return value;
  }
}

/**
 * The values of a typed list of `element`: the Gvwie group forms and the packed float forms take
 * bare numbers (a `bigint` for 64 bits), every other element is encoded on its own.
 */
function listValues(element: Tru, values: readonly unknown[], member: () => string): TypedListValues {
  const at = (index: number) => () => `Element ${index} of ${member()}`;
  if (element instanceof TruPrimitive && GROUPED.has(element.identifier)) {
    const range = INTEGERS.get(element.identifier)!;
    const wide = element.identifier === TruIdentifier.Int64 || element.identifier === TruIdentifier.UInt64;
    return values.map((item, index) => {
      const raw = item != null && typeof item === "object" && isWidthWrapper(item) ? (item as { value: unknown }).value : item;
      if (raw == null) refuse(at(index)(), element, raw, "a list of this element type holds no null");
      const integer = integerOf(element, range, raw, at(index));
      return wide ? integer : Number(integer);
    }) as TypedListValues;
  }
  if (
    element instanceof TruPrimitive &&
    !element.nullable &&
    (element.identifier === TruIdentifier.Float32 || element.identifier === TruIdentifier.Float64)
  )
    return values.map((item, index) => {
      if (typeof item !== "number") refuse(at(index)(), element, item, "a number is expected");
      return item;
    }) as TypedListValues;
  return values.map((item, index) => encodeDeclared(element, item, at(index))) as TypedListValues;
}
