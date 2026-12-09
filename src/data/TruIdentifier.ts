/**
 * Type-Representation Unit identifier (port of C# `TruIdentifier`).
 *
 * Values < 0x40 are primitives. Values ≥ 0x40 set bit 6 (the "composite/ref"
 * flag); their bits 3-5 encode the sub-type count, so `TypedList` (0x48) implies
 * one sub-type and `TypedMap`/`Tuple2` (0x50/0x51) imply two. `Tensor` (0x49) has
 * one sub-type as well, and so does `Ragged` (0x4A); they are the only composites with bytes
 * after their sub-types.
 */
export enum TruIdentifier {
  Void = 0x0,
  Dynamic = 0x1,
  Bool = 0x2,
  UInt8 = 0x3,
  Int8 = 0x4,
  Char = 0x5,
  UInt16 = 0x6,
  Int16 = 0x7,
  UInt32 = 0x8,
  Int32 = 0x9,
  Float32 = 0xa,
  UInt64 = 0xb,
  Int64 = 0xc,
  Float64 = 0xd,
  DateTime = 0xe,
  UInt128 = 0xf,
  Int128 = 0x10,
  Decimal = 0x11,
  String = 0x12,
  RawData = 0x13,
  Resource = 0x14,
  Record = 0x15,
  List = 0x16,
  Map = 0x17,
  /** IEEE-754 binary16. Valid only as the element type of a {@link TruIdentifier.Tensor}. */
  Float16 = 0x18,
  /** bfloat16, the upper half of an IEEE-754 binary32. Valid only as the element type of a {@link TruIdentifier.Tensor}. */
  BFloat16 = 0x19,
  /**
   * OCP 8-bit E4M3 (`float8_e4m3fn`): bias 7, no infinities, NaN only at `S.1111.111`, largest
   * finite 448. Valid only as the element type of a {@link TruIdentifier.Tensor}.
   */
  Float8E4M3 = 0x1a,
  /**
   * OCP 8-bit E5M2 (`float8_e5m2`), the upper byte of an IEEE-754 binary16. Valid only as the
   * element type of a {@link TruIdentifier.Tensor}.
   */
  Float8E5M2 = 0x1b,

  LocalType8 = 0x40,
  RemoteType8 = 0x41,
  LocalType16 = 0x42,
  RemoteType16 = 0x43,
  LocalType32 = 0x44,
  RemoteType32 = 0x45,
  LocalType64 = 0x46,
  RemoteType64 = 0x47,

  TypedList = 0x48,
  /** One sub-type (the element), followed by a rank byte and the sizes (see `TruTensor`). */
  Tensor = 0x49,
  /**
   * A ragged tensor (docs/tensor-ragged.md): one sub-type (the element), followed by a rank byte
   * and the sizes, with `0xFFFFFFFE` for a ragged dimension (see `TruRagged`).
   */
  Ragged = 0x4a,

  Tuple2 = 0x50,
  TypedMap = 0x51,
  Tuple3 = 0x58,
  Tuple4 = 0x60,
  Tuple5 = 0x68,
  Tuple6 = 0x70,
  Tuple7 = 0x78,
}
