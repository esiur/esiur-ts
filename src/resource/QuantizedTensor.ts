import { Record } from "./records.js";
import {
  Tensor,
  float8E4M3ToNumber,
  float8E5M2ToNumber,
  fromBFloat16Bits,
} from "../data/Tensor.js";
import { TensorHead } from "../data/TensorHead.js";
import { RaggedTensor } from "../data/RaggedTensor.js";
import { TensorDeclarationError } from "../data/TensorCast.js";
import { TruTensor } from "../data/Tru.js";
import { TruIdentifier } from "../data/TruIdentifier.js";
import { Int128 } from "../data/Int128.js";
import { UInt128 } from "../data/UInt128.js";
import { QUANTIZED_TENSOR_TYPEDEF_ID, registerWellKnownClass } from "../data/wellKnown.js";
import type { LeaseRef } from "../data/LeaseRef.js";
import type { TensorLease } from "../protocol/EpConnectionLeases.js";

/**
 * The codes of `QuantizedTensor.Packing` (docs/tensor-quantized.md, "Packing"). Codes 4 to 255 are
 * reserved; a record with one still decodes and validates by the reduced rules, and only
 * {@link QuantizedTensor.dequantize} refuses it.
 */
export const QuantizedPacking = {
  /** `Values` holds one element per element. */
  None: 0,
  /** 4 bits, two's complement, -8 to 7; the first element in the low nibble. */
  Int4: 1,
  /** 4 bits, 0 to 15; the first element in the low nibble. */
  UInt4: 2,
  /** OCP MX FP4: 1 sign, 2 exponent bits with bias 1, 1 fraction bit; ±0.5 to ±6, no NaN or infinity. */
  Float4E2M1: 3,
} as const;

const PACKING_NAMES: readonly string[] = ["none", "Int4", "UInt4", "Float4E2M1"];

/** The element types `Values` may have (rule 1 of "Validation"). */
const QUANTIZED_ELEMENTS: ReadonlySet<TruIdentifier> = new Set([
  TruIdentifier.Int8,
  TruIdentifier.UInt8,
  TruIdentifier.Int16,
  TruIdentifier.UInt16,
  TruIdentifier.Int32,
  TruIdentifier.Float8E4M3,
  TruIdentifier.Float8E5M2,
]);

/**
 * What a tensor field of a {@link QuantizedTensor} holds: a tensor, or, under the handle API, a
 * `TensorLease` handle of the tensor (docs/tensor-arguments.md, caller step 5), whose element and
 * shape are those of its head. A reader of the lease sections can also leave a {@link LeaseRef}.
 */
export type QuantizedTensorField = Tensor | TensorLease | LeaseRef | null;

/** The fields of a {@link QuantizedTensor}, for its constructor. */
export interface QuantizedTensorInit {
  Axis?: number | null;
  BlockSize?: number;
  Packing?: number;
  Scale?: QuantizedTensorField;
  Values?: QuantizedTensorField;
  Width?: number;
  ZeroPoint?: QuantizedTensorField;
}

/** The element type and the shape of a tensor field, from the tensor or from a head. */
interface FieldShape {
  readonly element: TruIdentifier;
  readonly shape: readonly number[];
  /** The tensor named by its descriptor, `Tensor<Int8>[3]`. */
  readonly text: string;
}

function headOf(field: unknown): TensorHead | null {
  if (field instanceof TensorHead) return field;
  if (field !== null && typeof field === "object" && "head" in field) {
    const head = (field as { head: unknown }).head;
    if (head instanceof TensorHead) return head;
  }
  return null;
}

/**
 * The element and shape of a field: `null` for a `Null` field, a string naming anything else
 * that is not a tensor.
 */
function shapeOf(field: unknown): FieldShape | null | string {
  if (field === null || field === undefined) return null;
  // A ragged value arrives from the wire in a `Dynamic` field, and is named by its descriptor,
  // the same in every library (docs/tensor-ragged.md, "Inside other values").
  if (field instanceof RaggedTensor) return field.toString();
  let element: TruIdentifier;
  let shape: readonly number[];
  if (field instanceof Tensor) {
    element = field.element;
    shape = field.shape;
  } else {
    const head = headOf(field);
    // A ragged head is named as the ragged value it stands for, not by its values tensor.
    if (head?.ragged) return head.toString();
    if (!head) {
      if (typeof field !== "object") return typeof field;
      const name = (field as { constructor?: { name?: string } }).constructor?.name;
      return name && name !== "Object" ? name : typeof field;
    }
    element = head.element;
    shape = head.shape;
  }
  return { element, shape, text: new TruTensor(element, false, shape).toString() };
}

const sameShape = (a: readonly number[], b: readonly number[]): boolean =>
  a.length === b.length && a.every((size, i) => size === b[i]);

/**
 * A {@link QuantizedTensor} that breaks a rule of "Validation" (docs/tensor-quantized.md). The
 * message is the rule's, the same in every library, so it is sent as it is: at the member
 * boundary a refusal on receipt is answered, or fails the request, with Execution
 * `RuntimeException` and this message. It is a `TensorDeclarationError`, as the other refusals
 * of a value by the member it meets are.
 */
export class QuantizedTensorError extends TensorDeclarationError {
  constructor(message: string) {
    super(message);
    this.name = "QuantizedTensorError";
  }
}

function fail(message: string): never {
  throw new QuantizedTensorError(`QuantizedTensor ${message}`);
}

/** The integer fields of a record after rule 0, as plain numbers. */
interface IntegerFields {
  readonly axis: number | null;
  readonly blockSize: number;
  readonly packing: number;
  readonly width: number;
}

/** A value that is not an integer, named by its text (rule 0 pins no text for it). */
function describeValue(value: unknown): string {
  try {
    return String(value);
  } catch {
    return typeof value;
  }
}

/**
 * Rule 0 for one field: the value, whatever type it was decoded as, is an integer from 0 to
 * `maximum` (`Null` too where `nullable`). A `number`, a `bigint`, and an `Int128` or `UInt128`
 * pass by value; the result is a plain number.
 */
function integerField(name: string, value: unknown, maximum: number, nullable: boolean): number | null {
  const range = `${nullable ? "null or " : ""}an integer from 0 to ${maximum}`;
  if (value === null || value === undefined) {
    if (nullable) return null;
    fail(`\`${name}\` must be ${range}, not Null.`);
  }
  let integer: bigint | null = null;
  if (typeof value === "number") {
    if (Number.isInteger(value)) integer = BigInt(value);
  } else if (typeof value === "bigint") {
    integer = value;
  } else if (value instanceof Int128 || value instanceof UInt128) {
    integer = value.value;
  }
  if (integer !== null && integer >= 0n && integer <= BigInt(maximum)) return Number(integer);
  fail(`\`${name}\` must be ${range}, not ${integer !== null ? integer.toString() : describeValue(value)}.`);
}

/**
 * Rule 0 of "Validation": `Axis`, `BlockSize`, `Packing` and `Width` in that order, by value, so a
 * field a peer sent as another integer type passes when its value is in range.
 */
function integerFields(record: QuantizedTensor): IntegerFields {
  const fields = record as unknown as { [name: string]: unknown };
  const axis = integerField("Axis", fields.Axis, 255, true);
  const blockSize = integerField("BlockSize", fields.BlockSize, 4294967295, false)!;
  const packing = integerField("Packing", fields.Packing, 255, false)!;
  const width = integerField("Width", fields.Width, 4294967295, false)!;
  return { axis, blockSize, packing, width };
}

/** A reader of a tensor's elements as numbers, every element type widened exactly. */
function numbersOf(tensor: Tensor): (index: number) => number {
  const data = tensor.data as ArrayLike<number | bigint>;
  switch (tensor.element) {
    case TruIdentifier.Float8E4M3:
      return (i) => float8E4M3ToNumber(data[i] as number);
    case TruIdentifier.Float8E5M2:
      return (i) => float8E5M2ToNumber(data[i] as number);
    case TruIdentifier.BFloat16:
      return (i) => fromBFloat16Bits(data[i] as number);
    case TruIdentifier.Float16:
      if (tensor.data instanceof Uint16Array) return (i) => float16FromBits(data[i] as number);
      return (i) => data[i] as number;
    default:
      return (i) => Number(data[i]);
  }
}

function float16FromBits(bits: number): number {
  const sign = bits & 0x8000 ? -1 : 1;
  const exponent = (bits >> 10) & 0x1f;
  const fraction = bits & 0x3ff;
  if (exponent === 0x1f) return fraction === 0 ? sign * Infinity : NaN;
  if (exponent === 0) return sign * fraction * 2 ** -24;
  return sign * (1 + fraction / 1024) * 2 ** (exponent - 15);
}

/** OCP MX FP4 (E2M1): 1 sign bit, 2 exponent bits with bias 1, 1 fraction bit. */
function float4E2M1ToNumber(code: number): number {
  const sign = code & 0x8 ? -1 : 1;
  const exponent = (code >> 1) & 0x3;
  const fraction = code & 0x1;
  return exponent === 0 ? sign * fraction * 0.5 : sign * (1 + fraction / 2) * 2 ** (exponent - 1);
}

/**
 * `Esiur.QuantizedTensor` (docs/tensor-quantized.md): quantized values and the parameters that
 * give them meaning, `real[i] = (Values[i] - ZeroPoint[j]) × Scale[j]`. A well-known record: every
 * library has its definition built in (TypeDef `0xFFFFFFFFFFFFFF01`), so it travels without a
 * definition fetch, and a client without a warehouse composes and decodes it.
 *
 * The fields are named as on the wire and declared in the order of the definition, which is
 * frozen at 4.0: a later form is a new definition with a new id, never a change to this one. The
 * class has no other own property, so `JSON.stringify` writes exactly the seven keys.
 *
 * A record is checked by {@link validate} where a value meets a member, never by the parser, and
 * it is not copied when it is set: it must not be changed in place afterwards.
 *
 * A decoded record keeps its fields as the wire gave them: a peer may send `BlockSize` as a
 * `UInt64` (a `bigint` here), `Packing` as an `Int16`, or `Null` in a field the definition does
 * not make nullable. Rule 0 of {@link validate} checks them by value, and the helpers read them
 * as plain numbers only after it.
 */
export class QuantizedTensor extends Record {
  /** The dimension of the logical shape the scale runs along; `null` when the scale is per tensor. */
  Axis: number | null = null;
  /** Elements per block along `Axis` for blocked quantization; 0 when not blocked. */
  BlockSize = 0;
  /** How `Values` is packed ({@link QuantizedPacking}); 0 when it is not. */
  Packing = 0;
  /** The scale: a `Float32` tensor of rank 0 (per tensor), 1 (per axis) or the logical rank (blocked). */
  Scale: QuantizedTensorField = null;
  /** The quantized values: a tensor of `Int8`, `UInt8`, `Int16`, `UInt16`, `Int32` or an FP8 type. */
  Values: QuantizedTensorField = null;
  /** The logical size of the last dimension when `Packing` is not 0; 0 otherwise. */
  Width = 0;
  /** A tensor of the shape of `Scale`, or `null` for zero. */
  ZeroPoint: QuantizedTensorField = null;

  constructor(init: QuantizedTensorInit = {}) {
    super();
    if (init.Axis !== undefined) this.Axis = init.Axis;
    if (init.BlockSize !== undefined) this.BlockSize = init.BlockSize;
    if (init.Packing !== undefined) this.Packing = init.Packing;
    if (init.Scale !== undefined) this.Scale = init.Scale;
    if (init.Values !== undefined) this.Values = init.Values;
    if (init.Width !== undefined) this.Width = init.Width;
    if (init.ZeroPoint !== undefined) this.ZeroPoint = init.ZeroPoint;
  }

  /**
   * Checks the record by the rules of "Validation", in their order, from the element types and
   * shapes alone: no element is read. Rule 0 comes first: `Axis` (`null` or 0 to 255),
   * `BlockSize` (0 to 4294967295), `Packing` (0 to 255) and `Width` (0 to 4294967295) hold
   * integers in range, of whatever integer type they were decoded as. A field that is a
   * `TensorLease` or a `LeaseRef` is checked by the element and shape of its head. For a packing code this library does not know, the
   * check is reduced to rule 1, `Values` of `UInt8` with rank 1 or more, `Width` 0 only for an
   * empty last dimension, and rule 3.
   *
   * @throws QuantizedTensorError with the message of the first rule that fails
   */
  validate(): void {
    // Rule 0: the integer fields, whatever integer type they were decoded as.
    const { axis, blockSize, packing, width } = integerFields(this);

    // Rule 1: the element of Values.
    const values = shapeOf(this.Values);
    if (values === null) fail("`Values` must be a tensor of a quantized element type, not Null.");
    if (typeof values === "string") fail(`\`Values\` must be a tensor of a quantized element type, not ${values}.`);
    if (!QUANTIZED_ELEMENTS.has(values.element))
      fail(`\`Values\` must be a tensor of a quantized element type, not ${TruIdentifier[values.element]}.`);

    // Rule 2: the packing and the width.
    const known = packing < PACKING_NAMES.length;
    const named = known ? `packing ${PACKING_NAMES[packing]}` : `packing ${packing}`;
    let logical: readonly number[] = values.shape;
    if (packing !== 0) {
      if (values.element !== TruIdentifier.UInt8 || values.shape.length === 0)
        fail(`\`Values\` with ${named} must be a tensor of UInt8 of rank 1 or more, not ${values.text}.`);
      const last = values.shape[values.shape.length - 1];
      if (known) {
        const bytes = Math.ceil(width / 2);
        if (last !== bytes)
          fail(`\`Values\` with ${named} and width ${width} must have ${bytes} in its last dimension, not ${last}.`);
      } else if (width === 0 && last !== 0) {
        fail(`\`Width\` 0 with ${named} needs 0 in the last dimension of \`Values\`, not ${last}.`);
      }
      logical = [...values.shape.slice(0, -1), width];
    } else if (width !== 0) {
      fail(`\`Width\` must be 0 without a packing, not ${width}.`);
    }

    // Rule 3: a scale, and an axis inside the values.
    const scale = shapeOf(this.Scale);
    if (scale === null) fail("`Scale` must not be null.");
    if (typeof scale === "string") fail(`\`Scale\` must be a tensor of Float32, not ${scale}.`);
    // The field is declared Tensor<Float32>; a scale of another element, which only a record built
    // in code can hold, is refused with the same message rather than widened unrounded.
    if (scale.element !== TruIdentifier.Float32) fail(`\`Scale\` must be a tensor of Float32, not ${scale.text}.`);
    if (axis !== null && axis >= logical.length)
      fail(`\`Axis\` ${axis} is outside values of rank ${logical.length}.`);

    if (!known) return;

    // Rule 4: the scale has one of the three forms, chosen by its rank and the block size.
    if (scale.shape.length === 0) {
      if (axis !== null || blockSize !== 0)
        fail("`Scale` of rank 0 must have a null `Axis` and block size 0.");
    } else if (axis === null) {
      fail(`\`Scale\` of rank ${scale.shape.length} needs an \`Axis\`.`);
    } else if (blockSize === 0) {
      if (scale.shape.length !== 1 || scale.shape[0] !== logical[axis])
        fail(`\`Scale\` is ${scale.text} and the values have ${logical[axis]} along axis ${axis}.`);
    } else {
      const needed = logical.map((size, i) => (i === axis ? Math.ceil(size / blockSize) : size));
      if (!sameShape(scale.shape, needed))
        fail(
          `\`Scale\` is ${scale.text}; block size ${blockSize} on axis ${axis} of [${logical.join(",")}] ` +
            `needs [${needed.join(",")}].`,
        );
    }

    // Rule 5: the zero point.
    const zeroPoint = shapeOf(this.ZeroPoint);
    if (packing === QuantizedPacking.Float4E2M1) {
      if (zeroPoint !== null) fail("`ZeroPoint` must be null with packing Float4E2M1.");
      return;
    }
    const element =
      packing === QuantizedPacking.Int4
        ? TruIdentifier.Int8
        : packing === QuantizedPacking.UInt4
          ? TruIdentifier.UInt8
          : values.element;
    if (
      zeroPoint !== null &&
      (typeof zeroPoint === "string" || zeroPoint.element !== element || !sameShape(zeroPoint.shape, scale.shape))
    )
      fail(
        `\`ZeroPoint\` must be null or a tensor of ${TruIdentifier[element]} with shape [${scale.shape.join(",")}].`,
      );
  }

  /**
   * The real values, `(Values[i] - ZeroPoint[j]) × Scale[j]`, as a `Float32` tensor of the
   * logical shape (docs/tensor-quantized.md, "Dequantization"). Evaluated in one order, so the
   * bits are those of every library: value and zero point widened to binary64 and subtracted
   * (exact), multiplied by the scale widened to binary64 (one rounding), and the product rounded
   * once to `Float32`, nearest even. Packed 4-bit values are unpacked first.
   *
   * @throws Error the message of {@link validate}, or `Packing 9 is not known here.`
   */
  dequantize(): Tensor {
    this.validate();
    const { axis, blockSize, packing, width } = integerFields(this);
    if (packing >= PACKING_NAMES.length) throw new Error(`Packing ${packing} is not known here.`);

    const values = loaded(this.Values, "Values")!;
    const scale = loaded(this.Scale, "Scale")!;
    const zeroPoint = loaded(this.ZeroPoint, "ZeroPoint");

    const logical = packing === 0 ? [...values.shape] : [...values.shape.slice(0, -1), width];
    let count = 1;
    for (const size of logical) count *= size;

    // The value at a flat index of the logical shape.
    let valueAt: (index: number) => number;
    if (packing === 0) {
      valueAt = numbersOf(values);
    } else {
      const bytes = values.data as Uint8Array;
      const rowBytes = Math.ceil(width / 2);
      const decode =
        packing === QuantizedPacking.Int4
          ? (code: number) => (code >= 8 ? code - 16 : code)
          : packing === QuantizedPacking.UInt4
            ? (code: number) => code
            : float4E2M1ToNumber;
      valueAt = (index) => {
        const row = Math.floor(index / width);
        const column = index - row * width;
        const byte = bytes[row * rowBytes + (column >> 1)];
        return decode(column & 1 ? byte >> 4 : byte & 0x0f);
      };
    }

    const scaleAt = numbersOf(scale);
    const zeroAt = zeroPoint ? numbersOf(zeroPoint) : () => 0;

    // Strides of the logical shape and of the scale, for j from i.
    const rank = logical.length;
    const strides = new Array<number>(rank);
    for (let d = rank - 1, stride = 1; d >= 0; d--) {
      strides[d] = stride;
      stride *= logical[d];
    }
    const scaleShape = scale.shape;
    const scaleStrides = new Array<number>(scaleShape.length);
    for (let d = scaleShape.length - 1, stride = 1; d >= 0; d--) {
      scaleStrides[d] = stride;
      stride *= scaleShape[d];
    }

    const scaleIndex = (index: number): number => {
      if (scaleShape.length === 0) return 0; // per tensor
      const along = Math.floor(index / strides[axis!]) % logical[axis!];
      if (blockSize === 0) return along; // per axis
      let j = 0; // blocked: i with i[Axis] replaced by floor(i[Axis] / BlockSize)
      for (let d = 0; d < rank; d++) {
        const at = Math.floor(index / strides[d]) % logical[d];
        j += (d === axis ? Math.floor(at / blockSize) : at) * scaleStrides[d];
      }
      return j;
    };

    const out = new Float32Array(count);
    for (let i = 0; i < count; i++) {
      const j = scaleIndex(i);
      // Float32Array assignment rounds the binary64 product once, to nearest even.
      out[i] = (valueAt(i) - zeroAt(j)) * scaleAt(j);
    }
    return new Tensor(TruIdentifier.Float32, logical, out);
  }

  /**
   * A record received under the handle API (`staticCallLeased`, `invokeLeased`: caller step 5 of
   * docs/tensor-arguments.md), with a `TensorLease` handle in each field that was a head, made
   * whole: it is validated against the heads first, so a record that fails loads nothing, then
   * each leased field is loaded. The result is a new record with no handle left in it; the
   * handles stay the caller's to release.
   *
   * @throws Error the message of {@link validate}, or the error of a load
   */
  static async fromLeased(record: QuantizedTensor): Promise<QuantizedTensor> {
    record.validate();
    const load = async (field: QuantizedTensorField, name: string): Promise<Tensor | null> => {
      if (field === null || field === undefined || field instanceof Tensor) return field ?? null;
      const handle = field as { load?: () => PromiseLike<Tensor> };
      if (typeof handle.load !== "function")
        throw new Error(`QuantizedTensor \`${name}\` is a lease reference with no handle to load it from.`);
      return await handle.load();
    };
    const [Scale, Values, ZeroPoint] = await Promise.all([
      load(record.Scale, "Scale"),
      load(record.Values, "Values"),
      load(record.ZeroPoint, "ZeroPoint"),
    ]);
    return new QuantizedTensor({
      Axis: record.Axis,
      BlockSize: record.BlockSize,
      Packing: record.Packing,
      Scale,
      Values,
      Width: record.Width,
      ZeroPoint,
    });
  }
}

/** A field whose elements are here; a handle has to go through {@link QuantizedTensor.fromLeased}. */
function loaded(field: QuantizedTensorField, name: string): Tensor | null {
  if (field === null || field === undefined) return null;
  if (field instanceof Tensor) return field;
  throw new Error(`QuantizedTensor \`${name}\` is a lease; load the record with fromLeased first.`);
}

/**
 * The check of "Validation" at the member boundary, for a value that meets a member at the top
 * level: a property value, an argument, a return value, a value written to a property or an
 * event argument. A {@link QuantizedTensor} is validated, whatever the member declares; any
 * other value, and a record nested inside one, is not checked here (docs/tensor-quantized.md,
 * "Validation").
 *
 * @throws QuantizedTensorError when the value is a record that breaks a rule
 */
export function validateQuantizedValue(value: unknown): void {
  if (value instanceof QuantizedTensor) value.validate();
}

/**
 * {@link validateQuantizedValue} for each argument of a call, in any of the forms a call takes:
 * an array in declaration order, a map by argument index, or a single first argument.
 */
export function validateQuantizedArguments(args: unknown): void {
  if (Array.isArray(args)) for (const value of args) validateQuantizedValue(value);
  else if (args instanceof Map) for (const value of args.values()) validateQuantizedValue(value);
  else validateQuantizedValue(args);
}

registerWellKnownClass(QUANTIZED_TENSOR_TYPEDEF_ID, QuantizedTensor);
