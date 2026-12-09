import { ParsedTdu } from "./ParsedTdu.js";
import { Tdu } from "./Tdu.js";
import { TduClass } from "./TduClass.js";
import { TduIdentifier } from "./TduIdentifier.js";
import { Tru, TruTensor, tensorElementSize } from "./Tru.js";
import { TruIdentifier } from "./TruIdentifier.js";
import { fromBase64, toBase64 } from "./base64.js";
import { describeMissingRegion, forEachRegionRun, regionFits, type TensorRegion } from "./TensorRegion.js";

/**
 * Minimal shape of the ES2025 `Float16Array`. The library compiles against the
 * ES2022 lib, which does not declare it, and runs on hosts that lack it.
 */
export interface Float16ArrayLike extends ArrayBufferView {
  readonly length: number;
  [index: number]: number;
}

/** The typed arrays a {@link Tensor} can hold, one per element type. */
export type TensorData =
  | Uint8Array
  | Int8Array
  | Uint16Array
  | Int16Array
  | Uint32Array
  | Int32Array
  | Float32Array
  | Float64Array
  | BigUint64Array
  | BigInt64Array
  | Float16ArrayLike;

type TypedArrayConstructor = new (buffer: ArrayBuffer) => TensorData;

/** The host's `Float16Array`, looked up on use so a later polyfill is seen. */
function float16ArrayConstructor(): TypedArrayConstructor | undefined {
  return (globalThis as { Float16Array?: TypedArrayConstructor }).Float16Array;
}

/** The typed array a parsed tensor of `element` is returned in. */
function dataConstructor(element: TruIdentifier): TypedArrayConstructor {
  switch (element) {
    case TruIdentifier.Bool:
    case TruIdentifier.UInt8:
      return Uint8Array;
    case TruIdentifier.Int8:
      return Int8Array;
    case TruIdentifier.UInt16:
      return Uint16Array;
    case TruIdentifier.Int16:
      return Int16Array;
    case TruIdentifier.UInt32:
      return Uint32Array;
    case TruIdentifier.Int32:
      return Int32Array;
    case TruIdentifier.Float32:
      return Float32Array;
    case TruIdentifier.UInt64:
      return BigUint64Array;
    case TruIdentifier.Int64:
      return BigInt64Array;
    case TruIdentifier.Float64:
      return Float64Array;
    case TruIdentifier.Float16:
      // Without a native Float16Array the elements are kept as bit patterns.
      return float16ArrayConstructor() ?? Uint16Array;
    case TruIdentifier.BFloat16:
      // No runtime has a bfloat16 array: the elements are bit patterns.
      return Uint16Array;
    case TruIdentifier.Float8E4M3:
    case TruIdentifier.Float8E5M2:
      // No runtime has an FP8 array: the elements are bit patterns, told apart by the element.
      return Uint8Array;
    default:
      throw new RangeError(`${TruIdentifier[element] ?? element} is not a tensor element type.`);
  }
}

/**
 * Whether `data` is the typed array a tensor of `element` holds its elements in: what rule 2 of
 * docs/tensor-type.md takes as it is, and rule 2r of docs/tensor-ragged.md takes as a row.
 *
 * @internal
 */
export function holdsElement(data: unknown, element: TruIdentifier): boolean {
  if (element === TruIdentifier.Float16) {
    const float16 = float16ArrayConstructor();
    return data instanceof Uint16Array || (float16 !== undefined && data instanceof float16);
  }
  return data instanceof dataConstructor(element);
}

/** The typed array type a tensor's elements are held in: what a copy of part of it is held in too. */
function arrayTypeOf(tensor: Tensor): TypedArrayConstructor {
  // Float16 bit patterns stay bit patterns, whether or not the host has a Float16Array.
  if (tensor.element === TruIdentifier.Float16 && tensor.data instanceof Uint16Array) return Uint16Array;
  return dataConstructor(tensor.element);
}

const littleEndianHost = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;

/** Reverse the bytes of every `width`-byte element in place. */
function swapElementBytes(bytes: Uint8Array, width: number): void {
  if (width < 2) return;
  for (let offset = 0; offset + width <= bytes.length; offset += width)
    bytes.subarray(offset, offset + width).reverse();
}

/** The JSON form of a tensor (docs/tensor-type.md, "Tooling"): what {@link Tensor.toJSON} returns. */
export interface TensorJson {
  /** The element type: one of the names {@link tensorDtypeName} gives. */
  dtype: string;
  /** The sizes; empty for rank 0. */
  shape: number[];
  /** Standard base64, with padding, of the little-endian row-major elements. */
  data: string;
}

/** Element type and its name in the JSON form, in the order of the document's table. */
const DTYPES: ReadonlyArray<readonly [TruIdentifier, string]> = [
  [TruIdentifier.Bool, "bool"],
  [TruIdentifier.UInt8, "uint8"],
  [TruIdentifier.Int8, "int8"],
  [TruIdentifier.UInt16, "uint16"],
  [TruIdentifier.Int16, "int16"],
  [TruIdentifier.UInt32, "uint32"],
  [TruIdentifier.Int32, "int32"],
  [TruIdentifier.UInt64, "uint64"],
  [TruIdentifier.Int64, "int64"],
  [TruIdentifier.Float16, "float16"],
  [TruIdentifier.BFloat16, "bfloat16"],
  [TruIdentifier.Float8E4M3, "float8_e4m3fn"],
  [TruIdentifier.Float8E5M2, "float8_e5m2"],
  [TruIdentifier.Float32, "float32"],
  [TruIdentifier.Float64, "float64"],
];

function identifierOf(element: TruIdentifier | Tru): TruIdentifier {
  return typeof element === "number" ? element : element.identifier;
}

/**
 * The `dtype` name of a tensor element type in the JSON form: `"float32"` for
 * `Float32`, `"uint8"` for `UInt8`, `"bool"` for `Bool` and so on.
 */
export function tensorDtypeName(element: TruIdentifier | Tru): string {
  const identifier = identifierOf(element);
  for (const [candidate, name] of DTYPES) if (candidate === identifier) return name;
  throw new RangeError(`${TruIdentifier[identifier] ?? identifier} is not a tensor element type.`);
}

/** The element type a `dtype` name stands for, or `undefined` when it is not one. Names are case-sensitive. */
export function tensorElementOfDtype(name: string): TruIdentifier | undefined {
  for (const [identifier, candidate] of DTYPES) if (candidate === name) return identifier;
  return undefined;
}

const float64Scratch = new Float64Array(1);
const float64Words = new Uint32Array(float64Scratch.buffer);
const float64HighWord = littleEndianHost ? 1 : 0;

/** Round to an integer, a tie going to the even one. Exact for the magnitudes used here. */
function roundHalfEven(value: number): number {
  const floor = Math.floor(value);
  const rest = value - floor;
  if (rest > 0.5) return floor + 1;
  if (rest < 0.5) return floor;
  return floor % 2 === 0 ? floor : floor + 1;
}

/**
 * The IEEE-754 binary16 bit pattern nearest to `value`, a tie going to the
 * even significand. A magnitude of 65520 or more is an infinity, a magnitude
 * below half the smallest subnormal is a zero that keeps its sign, and a NaN
 * is the quiet NaN `0x7E00`. The conversion is from the double directly, so
 * it does not round twice as one through `Math.fround` would.
 */
export function toFloat16Bits(value: number): number {
  if (value !== value) return 0x7e00;

  float64Scratch[0] = value;
  const high = float64Words[float64HighWord];
  const sign = (high >>> 31) << 15;
  const magnitude = Math.abs(value);

  if (magnitude === 0) return sign;
  // 65520 is halfway between the largest finite value, 65504, and 2^16; the tie goes up.
  if (magnitude >= 65520) return sign | 0x7c00;
  // Below 2^-14 the result is subnormal: a count of 2^-24 units. A count that
  // rounds up to 1024 is the smallest normal number, which is the same bits.
  if (magnitude < 6.103515625e-5) return sign | roundHalfEven(magnitude * 16777216);

  // A normal double, so its exponent field is the exponent. Scaling by a power
  // of two is exact; the significand lands in [1024, 2048].
  let exponent = ((high >>> 20) & 0x7ff) - 1023;
  let significand = roundHalfEven(magnitude * 2 ** (10 - exponent));
  if (significand === 2048) {
    significand = 1024;
    exponent++;
  }
  return sign | ((exponent + 15) << 10) | (significand - 1024);
}

/**
 * The bfloat16 bit pattern nearest to `value`, a tie going to the even
 * significand (docs/tensor-bfloat16.md). A magnitude of 2^128 - 2^119 or more
 * is an infinity, a magnitude below half the smallest subnormal is a zero that
 * keeps its sign, and a NaN is the quiet NaN `0x7FC0`. The conversion is from
 * the double directly, so it does not round twice as one through
 * `Math.fround` would.
 */
export function toBFloat16Bits(value: number): number {
  if (value !== value) return 0x7fc0;

  float64Scratch[0] = value;
  const high = float64Words[float64HighWord];
  const sign = (high >>> 31) << 15;
  const magnitude = Math.abs(value);

  if (magnitude === 0) return sign;
  // Halfway between the largest finite value, (2 - 2^-7) * 2^127, and 2^128; the tie goes up.
  if (magnitude >= 3.39617752923046e38) return sign | 0x7f80;
  // Below 2^-126 the result is subnormal: a count of 2^-133 units. A count
  // that rounds up to 128 is the smallest normal number, which is the same bits.
  if (magnitude < 1.1754943508222875e-38) return sign | roundHalfEven(magnitude * 2 ** 133);

  // A normal double, so its exponent field is the exponent. Scaling by a power
  // of two is exact; the significand lands in [128, 256].
  let exponent = ((high >>> 20) & 0x7ff) - 1023;
  let significand = roundHalfEven(magnitude * 2 ** (7 - exponent));
  if (significand === 256) {
    significand = 128;
    exponent++;
  }
  return sign | ((exponent + 127) << 7) | (significand - 128);
}

const float32Scratch = new Float32Array(1);
const float32Word = new Uint32Array(float32Scratch.buffer);

/** The value of a bfloat16 bit pattern. Exact: every bfloat16 is a binary32. */
export function fromBFloat16Bits(bits: number): number {
  float32Word[0] = (bits & 0xffff) << 16;
  return float32Scratch[0];
}

/** The bfloat16 bits of binary32 bits: round to nearest even; a NaN keeps its sign and top payload bits. */
function bfloat16OfSingleBits(single: number): number {
  if ((single & 0x7f800000) === 0x7f800000 && (single & 0x7fffff) !== 0) {
    const nan = single >>> 16;
    // Keep it a NaN even when the payload's top seven bits are zero.
    return (nan & 0x7f) === 0 ? nan | 1 : nan;
  }
  const rest = single & 0xffff;
  const result = single >>> 16;
  return rest > 0x8000 || (rest === 0x8000 && (result & 1) !== 0) ? result + 1 : result;
}

/**
 * The elements of a `BFloat16` tensor for `values`: each rounded to nearest,
 * ties to even. A NaN keeps its sign and the top seven bits of its payload.
 */
export function bfloat16FromFloat32(values: Float32Array): Uint16Array {
  const words = new Uint32Array(values.buffer, values.byteOffset, values.length);
  const bits = new Uint16Array(values.length);
  for (let i = 0; i < words.length; i++) bits[i] = bfloat16OfSingleBits(words[i]);
  return bits;
}

/** The values of bfloat16 bit patterns, such as the data of a `BFloat16` tensor. Exact. */
export function bfloat16ToFloat32(bits: Uint16Array): Float32Array {
  const words = new Uint32Array(bits.length);
  for (let i = 0; i < bits.length; i++) words[i] = bits[i] << 16;
  return new Float32Array(words.buffer);
}

/** The sign bit of a number, read from its binary64 bits, so -0 has it. */
function signOf(value: number): number {
  float64Scratch[0] = value;
  return float64Words[float64HighWord] >>> 31;
}

/**
 * The `Float8E4M3` (OCP E4M3, `float8_e4m3fn`) bit pattern nearest to `value`, a tie going to
 * the even significand (docs/tensor-quantized.md, "Narrowing"). The number is narrowed from the
 * double directly, never through binary32 or binary16, so it rounds once.
 *
 * - A magnitude above 464 and an infinity overflow: by default to the NaN of the sign, `0x7F`
 *   or `0xFF`; with `saturate`, to ±448, `0x7E` or `0xFE`. 464 itself rounds to 448.
 * - A magnitude of 2^-10 (half the smallest subnormal) or below is a zero of the sign.
 * - A NaN is `0x7F`, whatever its payload and with or without `saturate`. A JavaScript number
 *   does not carry the sign of a NaN reliably, so it is never read.
 *
 * @param saturate clamp an overflow to the largest finite value instead of NaN
 */
export function float8E4M3FromNumber(value: number, saturate = false): number {
  if (value !== value) return 0x7f;

  const sign = signOf(value) << 7;
  const magnitude = Math.abs(value);
  if (magnitude === 0) return sign;
  // 464 is halfway between the largest finite value, 448, and 480; the tie goes to 448.
  if (magnitude > 464) return sign | (saturate ? 0x7e : 0x7f);
  // Below 2^-6 the result is subnormal: a count of 2^-9 units. A count that
  // rounds up to 8 is the smallest normal number, which is the same bits.
  if (magnitude < 0.015625) return sign | roundHalfEven(magnitude * 512);

  // A normal double, so its exponent field is the exponent. Scaling by a power
  // of two is exact; the significand lands in [8, 16].
  let exponent = ((float64Words[float64HighWord] >>> 20) & 0x7ff) - 1023;
  let significand = roundHalfEven(magnitude * 2 ** (3 - exponent));
  if (significand === 16) {
    significand = 8;
    exponent++;
  }
  return sign | ((exponent + 7) << 3) | (significand - 8);
}

/**
 * The value of a `Float8E4M3` bit pattern. Exact: exponent 0 is the subnormal `m × 2^-9`,
 * exponents 1 to 15 are `(1 + m/8) × 2^(e-7)`, and `S.1111.111` is NaN.
 */
export function float8E4M3ToNumber(bits: number): number {
  const exponent = (bits >> 3) & 0xf;
  const fraction = bits & 0x7;
  if (exponent === 0xf && fraction === 0x7) return NaN;
  const magnitude = exponent === 0 ? fraction * 2 ** -9 : (8 + fraction) * 2 ** (exponent - 10);
  return bits & 0x80 ? -magnitude : magnitude;
}

/**
 * The `Float8E5M2` (OCP E5M2, `float8_e5m2`) bit pattern nearest to `value`, a tie going to the
 * even significand (docs/tensor-quantized.md, "Narrowing"). The number is narrowed from the
 * double directly, never through binary32 or binary16, so it rounds once.
 *
 * - A magnitude of 61440 or more (halfway between 57344 and 2^16) overflows: by default to the
 *   infinity of the sign, `0x7C` or `0xFC`; with `saturate`, to ±57344, `0x7B` or `0xFB`. An
 *   infinity is kept, or with `saturate` becomes ±57344.
 * - A magnitude of 2^-17 (half the smallest subnormal) or below is a zero of the sign.
 * - A NaN is the quiet NaN `0x7E`, whatever its payload and with or without `saturate`. A
 *   JavaScript number does not carry the sign of a NaN reliably, so it is never read.
 *
 * @param saturate clamp an overflow and an infinity to the largest finite value
 */
export function float8E5M2FromNumber(value: number, saturate = false): number {
  if (value !== value) return 0x7e;

  const sign = signOf(value) << 7;
  const magnitude = Math.abs(value);
  if (magnitude === 0) return sign;
  if (magnitude >= 61440) return sign | (saturate ? 0x7b : 0x7c);
  // Below 2^-14 the result is subnormal: a count of 2^-16 units. A count that
  // rounds up to 4 is the smallest normal number, which is the same bits.
  if (magnitude < 0.00006103515625) return sign | roundHalfEven(magnitude * 65536);

  // A normal double, so its exponent field is the exponent. Scaling by a power
  // of two is exact; the significand lands in [4, 8].
  let exponent = ((float64Words[float64HighWord] >>> 20) & 0x7ff) - 1023;
  let significand = roundHalfEven(magnitude * 2 ** (2 - exponent));
  if (significand === 8) {
    significand = 4;
    exponent++;
  }
  return sign | ((exponent + 15) << 2) | (significand - 4);
}

/**
 * The value of a `Float8E5M2` bit pattern: the value of the binary16 whose upper byte it is.
 * Exact; exponent 31 is an infinity or, with a fraction, NaN.
 */
export function float8E5M2ToNumber(bits: number): number {
  const exponent = (bits >> 2) & 0x1f;
  const fraction = bits & 0x3;
  let magnitude: number;
  if (exponent === 0x1f) {
    if (fraction !== 0) return NaN;
    magnitude = Infinity;
  } else magnitude = exponent === 0 ? fraction * 2 ** -16 : (4 + fraction) * 2 ** (exponent - 17);
  return bits & 0x80 ? -magnitude : magnitude;
}

const INTEGER_RANGES: Partial<Record<TruIdentifier, readonly [number, number]>> = {
  [TruIdentifier.UInt8]: [0, 0xff],
  [TruIdentifier.Int8]: [-0x80, 0x7f],
  [TruIdentifier.UInt16]: [0, 0xffff],
  [TruIdentifier.Int16]: [-0x8000, 0x7fff],
  [TruIdentifier.UInt32]: [0, 0xffff_ffff],
  [TruIdentifier.Int32]: [-0x8000_0000, 0x7fff_ffff],
};

const BIG_INTEGER_RANGES: Partial<Record<TruIdentifier, readonly [bigint, bigint]>> = {
  [TruIdentifier.UInt64]: [0n, 2n ** 64n - 1n],
  [TruIdentifier.Int64]: [-(2n ** 63n), 2n ** 63n - 1n],
};

/** How a value that is not an element reads in an error message. */
function describeJson(value: unknown): string {
  if (value === null) return "null";
  if (Array.isArray(value)) return "an array";
  switch (typeof value) {
    case "string":
      return `the string ${JSON.stringify(value)}`;
    case "number":
    case "bigint":
    case "boolean":
      return String(value);
    case "undefined":
      return "undefined";
    default:
      return `a ${(value as { constructor?: { name?: string } })?.constructor?.name ?? typeof value}`;
  }
}

/**
 * The elements of a tensor being built from JSON numbers, one {@link set} per element.
 *
 * @internal
 */
export interface ElementWriter {
  readonly data: TensorData;
  /** Store `value` as element `index`, or throw saying why it is not one. */
  set(index: number, value: unknown): void;
}

/**
 * A writer for `count` elements of `element` that applies the rules of the
 * nested-array JSON form to each value:
 *
 * - an integer type takes a number that is an integer within the type's range
 *   (a safe integer for the 64-bit types), or a `bigint` within the range;
 * - `Float32` and `Float64` take a number, which is rounded to the type;
 * - `Float16` takes a number, converted by {@link toFloat16Bits};
 * - `BFloat16` takes a number, converted by {@link toBFloat16Bits};
 * - `Float8E4M3` and `Float8E5M2` take a number, narrowed by {@link float8E4M3FromNumber} and
 *   {@link float8E5M2FromNumber} with the default rule: an overflow is NaN in `Float8E4M3` and
 *   an infinity in `Float8E5M2`, never the largest finite value;
 * - `Bool` takes `true`/`false`, or a number: 0 is false, anything else true.
 *
 * A NaN, which JSON cannot write but a caller's array can hold, is stored as
 * the one quiet NaN of the type, as in a packed float list.
 *
 * @internal
 */
export function elementWriter(element: TruIdentifier, count: number): ElementWriter {
  const name = TruIdentifier[element];
  const width = tensorElementSize(element);
  if (width === 0) throw new RangeError(`${name ?? element} is not a tensor element type.`);
  const buffer = new ArrayBuffer(count * width);

  const number = (value: unknown): number => {
    if (typeof value !== "number")
      throw new TypeError(`${describeJson(value)} where a ${name} number is expected`);
    return value;
  };

  const integerRange = INTEGER_RANGES[element];
  if (integerRange) {
    const [minimum, maximum] = integerRange;
    const data = new (dataConstructor(element))(buffer) as Int32Array;
    return {
      data,
      set(index, value) {
        const integer = typeof value === "bigint" ? Number(value) : number(value);
        if (!Number.isInteger(integer)) throw new RangeError(`${String(value)} is not an integer (${name})`);
        if (integer < minimum || integer > maximum)
          throw new RangeError(`${String(value)} is outside the ${name} range ${minimum} to ${maximum}`);
        data[index] = integer;
      },
    };
  }

  const bigRange = BIG_INTEGER_RANGES[element];
  if (bigRange) {
    const [minimum, maximum] = bigRange;
    const data = new (dataConstructor(element))(buffer) as BigInt64Array;
    return {
      data,
      set(index, value) {
        let integer: bigint;
        if (typeof value === "bigint") integer = value;
        else {
          const given = number(value);
          if (!Number.isInteger(given)) throw new RangeError(`${given} is not an integer (${name})`);
          if (!Number.isSafeInteger(given))
            throw new RangeError(
              `${given} is not a safe integer; ${name} values beyond 2^53 have to be given as a bigint`,
            );
          integer = BigInt(given);
        }
        if (integer < minimum || integer > maximum)
          throw new RangeError(`${integer} is outside the ${name} range ${minimum} to ${maximum}`);
        data[index] = integer;
      },
    };
  }

  switch (element) {
    case TruIdentifier.Bool: {
      const data = new Uint8Array(buffer);
      return {
        data,
        set(index, value) {
          if (typeof value === "boolean") data[index] = value ? 1 : 0;
          else if (typeof value === "number") data[index] = value === 0 ? 0 : 1;
          else throw new TypeError(`${describeJson(value)} where true, false or a number is expected`);
        },
      };
    }
    case TruIdentifier.Float32: {
      const data = new Float32Array(buffer);
      const bits = new Uint32Array(buffer);
      return {
        data,
        set(index, value) {
          const given = number(value);
          if (given !== given) bits[index] = 0x7fc00000;
          else data[index] = given;
        },
      };
    }
    case TruIdentifier.Float64: {
      const data = new Float64Array(buffer);
      const bits = new BigUint64Array(buffer);
      return {
        data,
        set(index, value) {
          const given = number(value);
          if (given !== given) bits[index] = 0x7ff8000000000000n;
          else data[index] = given;
        },
      };
    }
    case TruIdentifier.BFloat16: {
      const data = new Uint16Array(buffer);
      return {
        data,
        set(index, value) {
          data[index] = toBFloat16Bits(number(value));
        },
      };
    }
    case TruIdentifier.Float16: {
      // Bit patterns, in the host's Float16Array where it has one.
      const bits = new Uint16Array(buffer);
      return {
        data: new (dataConstructor(element))(buffer),
        set(index, value) {
          bits[index] = toFloat16Bits(number(value));
        },
      };
    }
    case TruIdentifier.Float8E4M3: {
      const data = new Uint8Array(buffer);
      return {
        data,
        set(index, value) {
          data[index] = float8E4M3FromNumber(number(value));
        },
      };
    }
    case TruIdentifier.Float8E5M2: {
      const data = new Uint8Array(buffer);
      return {
        data,
        set(index, value) {
          data[index] = float8E5M2FromNumber(number(value));
        },
      };
    }
    default:
      // Every element type has a case above: a new one is reported, never written as another.
      throw new RangeError(`${name ?? element} has no writer for its elements.`);
  }
}

function isTypedArray(value: unknown): value is TensorData {
  return ArrayBuffer.isView(value) && !(value instanceof DataView);
}

/** Read the object form of the JSON: `{ dtype, shape, data }`. */
function tensorFromJsonObject(
  json: { readonly [member: string]: unknown },
  declared: TruIdentifier | undefined,
): Tensor {
  for (const member of ["dtype", "shape", "data"])
    if (json[member] === undefined) throw new TypeError(`Tensor JSON has no "${member}" member.`);

  const { dtype, shape, data } = json;

  if (typeof dtype !== "string")
    throw new TypeError(`Tensor JSON "dtype" must be a string; received ${describeJson(dtype)}.`);
  const element = tensorElementOfDtype(dtype);
  if (element === undefined) throw new RangeError(`Tensor JSON has the unknown dtype ${JSON.stringify(dtype)}.`);
  if (declared !== undefined && declared !== element)
    throw new TypeError(
      `Tensor JSON has dtype "${dtype}" where "${tensorDtypeName(declared)}" is declared; ` +
        "element types are never converted.",
    );

  if (!Array.isArray(shape))
    throw new TypeError(`Tensor JSON "shape" must be an array of sizes; received ${describeJson(shape)}.`);
  if (shape.length > TruTensor.maximumRank)
    throw new RangeError(
      `Tensor JSON "shape" has ${shape.length} sizes; a tensor has at most ${TruTensor.maximumRank} dimensions.`,
    );
  for (const size of shape as unknown[]) {
    if (typeof size !== "number")
      throw new TypeError(`Tensor JSON "shape" must hold numbers; received ${describeJson(size)}.`);
    if (!Number.isInteger(size) || size < 0 || size >= TruTensor.freeSize)
      throw new RangeError(
        `Tensor JSON "shape" has the size ${size}; a size is an integer from 0 to ${TruTensor.freeSize - 1}.`,
      );
  }

  if (typeof data !== "string")
    throw new TypeError(`Tensor JSON "data" must be a base64 string; received ${describeJson(data)}.`);
  let bytes: Uint8Array;
  try {
    bytes = fromBase64(data);
  } catch (error) {
    throw new RangeError(`Tensor JSON "data": ${(error as Error).message}`);
  }

  // Saturated, so a hostile shape cannot wrap to a small number.
  const expected = new TruTensor(element, false, shape as number[]).contentLength;
  if (bytes.length !== expected)
    throw new RangeError(
      `Tensor JSON "data" is ${bytes.length} bytes; shape [${shape.join(",")}] of ${dtype} needs ${expected}.`,
    );

  return Tensor.fromBytes(element, shape as number[], bytes);
}

/** Read nested arrays of numbers as a tensor of `element`. */
function tensorFromNested(value: unknown, element: TruIdentifier): Tensor {
  // The rank is the nesting depth along the first elements.
  const shape: number[] = [];
  for (let node = value; Array.isArray(node); node = node[0]) {
    if (shape.length === TruTensor.maximumRank)
      throw new RangeError(
        `The arrays are nested more than ${TruTensor.maximumRank} levels deep; ` +
          `a tensor has at most ${TruTensor.maximumRank} dimensions.`,
      );
    shape.push(node.length);
    if (node.length === 0) break;
  }

  let count = 1;
  for (const size of shape) count *= size;
  const writer = elementWriter(element, count);
  let written = 0;

  const read = (node: unknown, depth: number): void => {
    if (depth === shape.length) {
      try {
        writer.set(written, node);
      } catch (error) {
        const Kind = error instanceof RangeError ? RangeError : TypeError;
        throw new Kind(`Element ${written} of the nested arrays: ${(error as Error).message}.`);
      }
      written++;
      return;
    }
    if (!Array.isArray(node))
      throw new TypeError(
        `The nested arrays are not rectangular: ${describeJson(node)} where an array of ` +
          `${shape[depth]} is expected at depth ${depth}.`,
      );
    if (node.length !== shape[depth])
      throw new RangeError(
        `The nested arrays are not rectangular: an array of ${node.length} at depth ${depth} ` +
          `where the first one has ${shape[depth]}.`,
      );
    for (let i = 0; i < node.length; i++) read(node[i], depth + 1);
  };
  read(value, 0);

  return new Tensor(element, shape, writer.data);
}

/**
 * A tensor over `count` elements of `buffer` starting at `byteOffset`, a multiple of the element
 * width, that hold elements as they travel. They are made the host's in place: a `Bool` byte
 * other than 0 becomes 1 and, on a big-endian host, every element is swapped. Nothing is copied;
 * the caller owns the buffer.
 *
 * @internal
 */
export function tensorOverWireElements(
  element: TruIdentifier,
  shape: readonly number[],
  buffer: ArrayBuffer,
  byteOffset: number,
  count: number,
): Tensor {
  const width = tensorElementSize(element);
  const bytes = new Uint8Array(buffer, byteOffset, count * width);
  if (element === TruIdentifier.Bool) {
    for (let i = 0; i < bytes.length; i++) if (bytes[i] !== 0) bytes[i] = 1;
  } else if (!littleEndianHost) {
    swapElementBytes(bytes, width);
  }
  const Type = dataConstructor(element) as unknown as new (buffer: ArrayBuffer, byteOffset: number, length: number) => TensorData;
  return new Tensor(element, shape, new Type(buffer, byteOffset, count));
}

const NOT_A_STORED_TENSOR = "The bytes are not a stored tensor.";

/**
 * A block of numbers: an element type, a shape and the elements in row-major
 * (C) order (docs/tensor-type.md). On the wire it is one descriptor and one
 * contiguous block of little-endian elements.
 *
 * `data` is the typed array of the element type. Five element types share an
 * array type with another, which is why the element is stated explicitly:
 *
 * - `Bool` is a `Uint8Array` holding 0 and 1;
 * - `Float16` is a `Float16Array` where the host has one, otherwise a
 *   `Uint16Array` of IEEE-754 binary16 bit patterns. Both are accepted on
 *   every host.
 * - `BFloat16` is a `Uint16Array` of bfloat16 bit patterns, the same array
 *   type as `UInt16`; {@link bfloat16FromFloat32} and
 *   {@link bfloat16ToFloat32} convert.
 * - `Float8E4M3` and `Float8E5M2` are a `Uint8Array` of their bit patterns,
 *   the same array type as `UInt8` and `Bool`; {@link float8E4M3FromNumber},
 *   {@link float8E4M3ToNumber}, {@link float8E5M2FromNumber} and
 *   {@link float8E5M2ToNumber} convert one element.
 *
 * 64-bit integers use `BigInt64Array` and `BigUint64Array`.
 */
export class Tensor {
  /** Element type: one of the identifiers `tensorElementSize` knows. */
  readonly element: TruIdentifier;
  /** Size of each dimension. Empty for a rank-0 tensor, which has one element. */
  readonly shape: number[];
  /** The elements, `product(shape)` of them. Not copied by the constructor. */
  readonly data: TensorData;

  /**
   * @param element the element type, as an identifier or a descriptor such as `t.f32`
   * @param shape 0 to 8 sizes, each 0 to 0xFFFFFFFE
   * @param data the typed array of that element type, with `product(shape)` elements
   */
  constructor(element: TruIdentifier | Tru, shape: readonly number[], data: TensorData) {
    // TruTensor validates the element type and the shape (rank and size range).
    const descriptor = new TruTensor(element, false, shape);
    if (!descriptor.isFixed)
      throw new RangeError("The shape of a tensor value cannot have a free size.");
    this.element = descriptor.element.identifier;
    this.shape = [...shape];

    if (!holdsElement(data, this.element))
      throw new TypeError(
        `A ${TruIdentifier[this.element]} tensor requires a ${dataConstructor(this.element).name}` +
          (this.element === TruIdentifier.Float16 ? " or a Uint16Array of bit patterns" : "") +
          `; received ${(data as { constructor?: { name?: string } })?.constructor?.name ?? typeof data}.`,
      );

    let count = 1;
    for (const size of this.shape) count *= size;
    if (data.length !== count)
      throw new RangeError(
        `A tensor of shape [${this.shape.join(",")}] has ${count} elements; the data has ${data.length}.`,
      );

    this.data = data;
  }

  /** Number of dimensions. */
  get rank(): number {
    return this.shape.length;
  }

  /** Bytes per element. */
  get elementSize(): number {
    return tensorElementSize(this.element);
  }

  /** The descriptor of this value: its element type and its shape, every size fixed. */
  get descriptor(): TruTensor {
    return new TruTensor(this.element, false, this.shape);
  }

  /**
   * The elements as they travel: little-endian, row-major, no padding. On a
   * little-endian host this is a view over `data` and nothing is copied,
   * except for `Bool`, whose bytes are normalized to 0 and 1.
   */
  toBytes(): Uint8Array {
    const view = new Uint8Array(this.data.buffer, this.data.byteOffset, this.data.byteLength);

    if (this.element === TruIdentifier.Bool) {
      const normalized = new Uint8Array(view.length);
      for (let i = 0; i < view.length; i++) normalized[i] = view[i] === 0 ? 0 : 1;
      return normalized;
    }

    if (littleEndianHost || this.elementSize === 1) return view;
    const swapped = view.slice();
    swapElementBytes(swapped, this.elementSize);
    return swapped;
  }

  /**
   * Copy a rectangular part of the tensor into a new tensor of shape `size`
   * (docs/tensor-type.md, "Region updates"). `offset` and `size` have one
   * entry per dimension, and `offset + size` must lie inside the shape in
   * every dimension. A size of 0 is a region without elements.
   *
   * @throws RangeError when the tensor has no such region
   */
  copyRegion(offset: readonly number[], size: readonly number[]): Tensor {
    if (!regionFits(this.shape, offset, size))
      throw new RangeError(`${this.toString()} ${describeMissingRegion(offset, size)}.`);

    const width = this.elementSize;
    let count = 1;
    for (const extent of size) count *= extent;

    // Copied as bytes, so every bit pattern survives and a Float16 tensor
    // keeps the representation it has (a Float16Array or bit patterns).
    const buffer = new ArrayBuffer(count * width);
    const to = new Uint8Array(buffer);
    const from = new Uint8Array(this.data.buffer, this.data.byteOffset, this.data.byteLength);
    forEachRegionRun(this.shape, offset, size, (wholeStart, regionStart, length) => {
      to.set(from.subarray(wholeStart * width, (wholeStart + length) * width), regionStart * width);
    });

    return new Tensor(this.element, size, new (arrayTypeOf(this))(buffer));
  }

  /**
   * Assign the elements of a region into this tensor at the region's offset.
   * The region must have this tensor's element type and rank and lie inside
   * its shape; nothing outside the region changes, and the shape never does.
   *
   * @throws TypeError when the element types differ: they are never converted
   * @throws RangeError when the tensor has no such region
   */
  assignRegion(region: TensorRegion): void {
    const elements = region?.value;
    if (!(elements instanceof Tensor)) throw new TypeError("A region needs the tensor of its elements.");
    if (elements.element !== this.element)
      throw new TypeError(
        `${this.toString()} cannot take a region of ${TruIdentifier[elements.element]}: ` +
          "the element type of a tensor is never converted.",
      );
    if (!regionFits(this.shape, region.offset, elements.shape))
      throw new RangeError(`${this.toString()} ${describeMissingRegion(region.offset, elements.shape)}.`);

    const width = this.elementSize;
    const to = new Uint8Array(this.data.buffer, this.data.byteOffset, this.data.byteLength);
    const from = new Uint8Array(elements.data.buffer, elements.data.byteOffset, elements.data.byteLength);
    forEachRegionRun(this.shape, region.offset, elements.shape, (wholeStart, regionStart, length) => {
      to.set(from.subarray(regionStart * width, (regionStart + length) * width), wholeStart * width);
    });
  }

  /**
   * A new tensor object over the same elements. A proxy replaces its tensor
   * with one after a region update, so that code comparing references sees a
   * change and no element is copied.
   *
   * @internal
   */
  withSameBuffer(): Tensor {
    return new Tensor(this.element, this.shape, this.data);
  }

  /** `Tensor<Float32>[2,3]`: the element type and the shape, as the descriptor prints them. */
  toString(): string {
    return this.descriptor.toString();
  }

  /**
   * The tensor as one binary value: its descriptor followed by its elements,
   * the same bytes a connection sends for it. This is the form a store keeps a
   * tensor in (docs/tensor-type.md, "Stores"); {@link Tensor.parse} reads it
   * back.
   */
  compose(): Uint8Array {
    const elements = this.toBytes();
    return new Tdu(TduIdentifier.Typed, elements, elements.length, this.descriptor).composed;
  }

  /**
   * Read a tensor from the bytes {@link compose} gives. The bytes are the
   * node's own, so no parser limit applies and no warehouse is needed.
   * Anything that is not exactly one tensor is refused: another value, bytes
   * after the tensor, a tensor cut short, no bytes at all.
   *
   * @throws Error `The bytes are not a stored tensor.`
   */
  static parse(bytes: Uint8Array): Tensor {
    try {
      if (bytes.length > 0) {
        // A limit of 0 is no limit on the length the bytes declare.
        const tdu = ParsedTdu.parseSync(bytes, 0, bytes.length, null, 0);
        const descriptor = tdu.metadata;

        if (
          tdu.tduClass === TduClass.Typed &&
          tdu.identifier === TduIdentifier.Typed &&
          descriptor instanceof TruTensor &&
          descriptor.isFixed &&
          tdu.totalLength === bytes.length &&
          tdu.payloadLength === descriptor.contentLength
        )
          return Tensor.fromBytes(
            descriptor.element.identifier,
            descriptor.sizes as number[],
            bytes.subarray(tdu.payloadOffset, tdu.payloadOffset + tdu.payloadLength),
          );
      }
    } catch (cause) {
      throw new Error(NOT_A_STORED_TENSOR, { cause });
    }

    throw new Error(NOT_A_STORED_TENSOR);
  }

  /**
   * The JSON form (docs/tensor-type.md, "Tooling"), with the members in the
   * order `dtype`, `shape`, `data`, so `JSON.stringify(tensor)` is the
   * canonical string every Esiur library writes:
   *
   * ```json
   * {"dtype":"float32","shape":[2,3],"data":"AAAAPwAAgD4AAIA/AAAAQAAAQEAAAIBA"}
   * ```
   *
   * `data` is the standard base64, with padding, of {@link toBytes}: the
   * elements as they travel, so every bit pattern survives. It is `""` for an
   * empty tensor.
   */
  toJSON(): TensorJson {
    return {
      dtype: tensorDtypeName(this.element),
      shape: [...this.shape],
      data: toBase64(this.toBytes()),
    };
  }

  /**
   * Read a tensor from parsed JSON (the result of `JSON.parse`), in either of
   * the two forms a reader accepts:
   *
   * - the object {@link toJSON} writes. Its members may come in any order and
   *   members it does not know are ignored. `shape` holds at most 8 sizes,
   *   each an integer from 0 to `0xFFFFFFFE`, and `data` must be strict base64
   *   of exactly `product(shape)` elements. A `Bool` byte other than 0 reads
   *   as true.
   * - nested arrays of numbers, which needs `element`. The rank is the nesting
   *   depth along the first elements, so `[]` has the shape `[0]`, `[[],[]]`
   *   the shape `[2,0]`, and a bare number is a rank-0 tensor. The arrays must
   *   be rectangular. Each number must be a value of the element type: an
   *   integer in range for an integer type (a safe integer, or a `bigint`, for
   *   the 64-bit ones), any number for a float type (rounded to nearest, ties
   *   to even, out of range becoming an infinity, or NaN for `Float8E4M3`),
   *   and `true`/`false` or a number for `Bool`.
   *
   * @param element the declared element type. The element type is never
   *   converted, so a `dtype` that differs from it is an error.
   * @throws TypeError for a value of the wrong kind, RangeError for one out of range
   */
  static fromJSON(value: unknown, element?: TruIdentifier | Tru): Tensor {
    let declared: TruIdentifier | undefined;
    if (element !== undefined) {
      declared = identifierOf(element);
      if (tensorElementSize(declared) === 0)
        throw new RangeError(`${TruIdentifier[declared] ?? declared} is not a tensor element type.`);
    }

    if (typeof value === "object" && value !== null && !Array.isArray(value))
      return tensorFromJsonObject(value as { readonly [member: string]: unknown }, declared);

    if (declared === undefined)
      throw new TypeError(
        "Nested arrays do not state their element type: pass the declared element to read them, " +
          'or use the object form { "dtype", "shape", "data" }.',
      );
    return tensorFromNested(value, declared);
  }

  /**
   * A rank-1 tensor of `element` from a list of numbers: what the casting
   * rules of docs/tensor-type.md accept where a rank-1 tensor is declared.
   *
   * A plain array is read under the per-element rules of the nested-array
   * form of {@link fromJSON}; an array inside it is an error, since nothing is
   * flattened. A typed array of the element type is wrapped as it is, without
   * a copy, and a typed array of another type is refused: the element type is
   * never converted.
   */
  static fromArray(element: TruIdentifier | Tru, values: readonly unknown[] | TensorData): Tensor {
    const identifier = identifierOf(element);
    if (tensorElementSize(identifier) === 0)
      throw new RangeError(`${TruIdentifier[identifier] ?? identifier} is not a tensor element type.`);

    if (isTypedArray(values)) {
      if (!holdsElement(values, identifier))
        throw new TypeError(
          `a ${(values as { constructor: { name: string } }).constructor.name} is not the array of ` +
            `${TruIdentifier[identifier]} elements; element types are never converted`,
        );
      return new Tensor(identifier, [values.length], values);
    }

    const writer = elementWriter(identifier, values.length);
    for (let i = 0; i < values.length; i++) {
      try {
        writer.set(i, values[i]);
      } catch (error) {
        const Kind = error instanceof RangeError ? RangeError : TypeError;
        throw new Kind(`element ${i}: ${(error as Error).message}`);
      }
    }
    return new Tensor(identifier, [values.length], writer.data);
  }

  /** A tensor of `shape` whose elements are all zero. */
  static zeros(element: TruIdentifier | Tru, shape: readonly number[]): Tensor {
    const identifier = identifierOf(element);
    if (tensorElementSize(identifier) === 0)
      throw new RangeError(`${TruIdentifier[identifier] ?? identifier} is not a tensor element type.`);
    let length = 1;
    for (const size of shape) length *= size;
    return new Tensor(identifier, shape, new (dataConstructor(identifier))(new ArrayBuffer(length * tensorElementSize(identifier))));
  }

  /**
   * Build a tensor from wire bytes. The bytes are copied into a fresh buffer,
   * so the typed array is aligned and does not keep the source alive.
   * `bytes.length` must be `product(shape) * elementSize`.
   */
  static fromBytes(
    element: TruIdentifier | Tru,
    shape: readonly number[],
    bytes: Uint8Array,
  ): Tensor {
    const identifier = typeof element === "number" ? element : element.identifier;
    const width = tensorElementSize(identifier);
    if (width === 0)
      throw new RangeError(`${TruIdentifier[identifier] ?? identifier} is not a tensor element type.`);
    if (bytes.length % width !== 0)
      throw new RangeError(
        `${bytes.length} bytes is not a whole number of ${TruIdentifier[identifier]} elements.`,
      );

    const buffer = new ArrayBuffer(bytes.length);
    const copy = new Uint8Array(buffer);
    copy.set(bytes);

    if (identifier === TruIdentifier.Bool) {
      // Zero is false and any other value is true.
      for (let i = 0; i < copy.length; i++) if (copy[i] !== 0) copy[i] = 1;
    } else if (!littleEndianHost) {
      swapElementBytes(copy, width);
    }

    return new Tensor(identifier, shape, new (dataConstructor(identifier))(buffer));
  }
}
