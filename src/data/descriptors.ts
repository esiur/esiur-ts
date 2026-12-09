import {
  Tru,
  TruPrimitive,
  TruComposite,
  TruRagged,
  TruTensor,
  type RaggedSize,
  type TensorSize,
  type TruTypeDef,
} from "./Tru.js";
import { TruIdentifier } from "./TruIdentifier.js";
import { QUANTIZED_TENSOR_TYPEDEF_ID, wellKnownTru } from "./wellKnown.js";

/**
 * Type descriptors — the TypeScript stand-in for C#'s reflection-driven
 * `Tru.FromType`. Use these to declare element/key/value types where the wire
 * needs a type representation (typed lists/maps/tuples), e.g.
 * `t.list(t.i32)` or `t.map(t.string, t.f64)`. The codegen CLI emits these.
 */
export function tupleIdentifier(count: number): TruIdentifier {
  switch (count) {
    case 2: return TruIdentifier.Tuple2;
    case 3: return TruIdentifier.Tuple3;
    case 4: return TruIdentifier.Tuple4;
    case 5: return TruIdentifier.Tuple5;
    case 6: return TruIdentifier.Tuple6;
    case 7: return TruIdentifier.Tuple7;
    default:
      throw new RangeError("Tuples must have between 2 and 7 elements.");
  }
}

export const t = {
  void: new TruPrimitive(TruIdentifier.Void),
  dynamic: new TruPrimitive(TruIdentifier.Dynamic),
  bool: new TruPrimitive(TruIdentifier.Bool),
  char: new TruPrimitive(TruIdentifier.Char),
  u8: new TruPrimitive(TruIdentifier.UInt8),
  i8: new TruPrimitive(TruIdentifier.Int8),
  u16: new TruPrimitive(TruIdentifier.UInt16),
  i16: new TruPrimitive(TruIdentifier.Int16),
  u32: new TruPrimitive(TruIdentifier.UInt32),
  i32: new TruPrimitive(TruIdentifier.Int32),
  u64: new TruPrimitive(TruIdentifier.UInt64),
  i64: new TruPrimitive(TruIdentifier.Int64),
  u128: new TruPrimitive(TruIdentifier.UInt128),
  i128: new TruPrimitive(TruIdentifier.Int128),
  f32: new TruPrimitive(TruIdentifier.Float32),
  f64: new TruPrimitive(TruIdentifier.Float64),
  /** IEEE-754 binary16. Valid only as a tensor element: `t.tensor(t.f16, ...)`. */
  f16: new TruPrimitive(TruIdentifier.Float16),
  /** bfloat16, the upper half of a binary32. Valid only as a tensor element: `t.tensor(t.bf16, ...)`. */
  bf16: new TruPrimitive(TruIdentifier.BFloat16),
  /** OCP E4M3 (`float8_e4m3fn`). Valid only as a tensor element: `t.tensor(t.f8e4m3, ...)`. */
  f8e4m3: new TruPrimitive(TruIdentifier.Float8E4M3),
  /** OCP E5M2 (`float8_e5m2`). Valid only as a tensor element: `t.tensor(t.f8e5m2, ...)`. */
  f8e5m2: new TruPrimitive(TruIdentifier.Float8E5M2),
  decimal: new TruPrimitive(TruIdentifier.Decimal),
  string: new TruPrimitive(TruIdentifier.String),
  rawData: new TruPrimitive(TruIdentifier.RawData),
  datetime: new TruPrimitive(TruIdentifier.DateTime),
  resource: new TruPrimitive(TruIdentifier.Resource),
  record: new TruPrimitive(TruIdentifier.Record),
  /**
   * The well-known record `Esiur.QuantizedTensor` (docs/tensor-quantized.md), for a member of that
   * type: `46 01 FF FF FF FF FF FF FF`; `t.nullable(t.quantizedTensor)` when it may be `Null`.
   */
  get quantizedTensor(): TruTypeDef {
    return wellKnownTru(QUANTIZED_TENSOR_TYPEDEF_ID);
  },

  list: (element: Tru): TruComposite =>
    new TruComposite(TruIdentifier.TypedList, false, [element]),
  map: (key: Tru, value: Tru): TruComposite =>
    new TruComposite(TruIdentifier.TypedMap, false, [key, value]),
  tuple: (...subTypes: Tru[]): TruComposite =>
    new TruComposite(tupleIdentifier(subTypes.length), false, subTypes),
  /**
   * A tensor of `element`. `shape` lists the sizes, with `null` for a free
   * one: `t.tensor(t.f32, [null, 768])` is `Tensor<Float32>[*,768]`. Leave
   * `shape` out to accept any rank.
   */
  tensor: (element: Tru, shape?: readonly TensorSize[]): TruTensor =>
    new TruTensor(element, false, shape ?? null),
  /**
   * A ragged tensor of `element` (docs/tensor-ragged.md). `shape` lists the sizes, with `"~"`
   * (`RAGGED`) for a ragged dimension and `null` for a free size:
   * `t.ragged(t.i32, [null, "~", 768])` is `Ragged<Int32>[*,~,768]`. Leave `shape` out to accept
   * any rank.
   */
  ragged: (element: Tru, shape?: readonly RaggedSize[]): TruRagged =>
    new TruRagged(element, false, shape ?? null),
  nullable: (type: Tru): Tru => type.toNullable(),
} as const;

/**
 * The values of a {@link TypedList}. A `Float32Array` or `Float64Array` is
 * accepted for a non-nullable `Float32`/`Float64` list, whose content is the
 * raw elements: it is copied as one block and keeps every bit pattern, which a
 * `number[]` cannot do for a NaN payload. Decoding returns a `number[]` either way.
 */
export type TypedListValues = readonly unknown[] | Float32Array | Float64Array;

/**
 * An explicitly-typed array value. Composing it produces a Typed TDU whose
 * metadata is `TypedList<element>`; the 16/32/64-bit integer element types use
 * the compact Gvwie group encoding and non-nullable floats are packed.
 */
export class TypedList {
  constructor(
    readonly element: Tru,
    readonly values: TypedListValues,
  ) {}
}

/** Construct a {@link TypedList} value, e.g. `typedList(t.i32, [1, 2, 3])`. */
export function typedList(element: Tru, values: TypedListValues): TypedList {
  return new TypedList(element, values);
}

/**
 * An explicitly-typed map value. Composing it produces a Typed TDU with
 * metadata `TypedMap<key, value>` whose payload is the keys array followed by
 * the values array.
 */
export class TypedMap {
  readonly entries: ReadonlyArray<readonly [unknown, unknown]>;
  constructor(
    readonly keyType: Tru,
    readonly valueType: Tru,
    entries: Map<unknown, unknown> | ReadonlyArray<readonly [unknown, unknown]>,
  ) {
    this.entries = entries instanceof Map ? [...entries.entries()] : entries;
  }
}

/** Construct a {@link TypedMap}, e.g. `typedMap(t.string, t.i32, myMap)`. */
export function typedMap(
  keyType: Tru,
  valueType: Tru,
  entries: Map<unknown, unknown> | ReadonlyArray<readonly [unknown, unknown]>,
): TypedMap {
  return new TypedMap(keyType, valueType, entries);
}

/**
 * An explicitly-typed tuple value (2-7 elements). Composing it produces a Typed
 * TDU with metadata `TupleN<...elementTypes>`.
 */
export class TypedTuple {
  constructor(
    readonly elements: readonly Tru[],
    readonly values: readonly unknown[],
  ) {
    if (elements.length !== values.length)
      throw new RangeError("Tuple element-type count must match value count.");
  }
}

/** Construct a {@link TypedTuple}, e.g. `typedTuple([t.i32, t.string], [1, "a"])`. */
export function typedTuple(elements: readonly Tru[], values: readonly unknown[]): TypedTuple {
  return new TypedTuple(elements, values);
}
