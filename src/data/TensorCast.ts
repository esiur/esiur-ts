import { TensorSource } from "./TensorSource.js";
import { Tensor, type TensorData } from "./Tensor.js";
import { RaggedTensor } from "./RaggedTensor.js";
import { TruComposite, TruPrimitive, TruRagged, TruTensor, isTensorOnly, type Tru } from "./Tru.js";
import { TruIdentifier } from "./TruIdentifier.js";
import { TypedList, type TypedListValues } from "./descriptors.js";

/**
 * Raised when a value meets a declared type that the tensor casting rules of
 * docs/tensor-type.md ("Tooling", "Shape validation") refuse: a tensor of
 * another element type or of a shape the declaration does not accept, or a
 * list that is not one of the declared elements. The message names the member,
 * the declared type and the value:
 *
 * ```
 * Argument `input` of `Scale` is declared Tensor<Float32>[*,4] and cannot hold Tensor<Float32>[2,3].
 * ```
 */
export class TensorDeclarationError extends TypeError {
  constructor(message: string) {
    super(message);
    this.name = "TensorDeclarationError";
  }
}

/** The start of the sentence a {@link TensorDeclarationError} says, per kind of member. */
export const declaredMember = {
  argument: (argument: string, fn: string): string => `Argument \`${argument}\` of \`${fn}\``,
  property: (name: string): string => `Property \`${name}\``,
  event: (name: string): string => `Event \`${name}\``,
  returnValue: (fn: string): string => `Return value of \`${fn}\``,
} as const;

/** The declaration as an error names it: its `toString()` without the `?` of a nullable one. */
function declaredText(declared: TruTensor | TruRagged): string {
  const text = declared.toString();
  return declared.nullable ? text.slice(0, -1) : text;
}

/**
 * Says why a declared type does not accept a tensor, as the end of a sentence
 * that starts with the member: `is declared Tensor<Float32>[*,4] and cannot
 * hold Tensor<Float32>[2,3].` Returns `null` when the tensor is accepted, and
 * when the declaration or the value is not a tensor: those cases are not this
 * rule's to judge.
 */
export function describeTensorMismatch(declared: Tru | null | undefined, value: unknown): string | null {
  // A ragged declaration accepts no tensor and a tensor declaration no ragged value
  // (docs/tensor-ragged.md, "Type descriptor").
  if (!(declared instanceof TruTensor || declared instanceof TruRagged)) return null;
  if (!(value instanceof Tensor || value instanceof RaggedTensor)) return null;
  if (declared.accepts(value.descriptor)) return null;
  return `is declared ${declaredText(declared)} and cannot hold ${value.toString()}.`;
}

function isTypedArray(value: unknown): value is TensorData {
  return ArrayBuffer.isView(value) && !(value instanceof DataView);
}

/** The elements of a rank-1 tensor as the values of a list of the same element type. */
function listValues(tensor: Tensor, element: Tru, receive: boolean): TypedListValues {
  const data = tensor.data;
  if (tensor.element === TruIdentifier.Bool) return Array.from(data as Uint8Array, (byte) => byte !== 0);
  // A packed float list is copied as one block from the typed array, which
  // keeps every bit pattern. A received list is the number[] a parser returns.
  if (!receive && !element.nullable && (data instanceof Float32Array || data instanceof Float64Array))
    return data;
  return Array.from(data as ArrayLike<number | bigint>);
}

function cast(
  declared: Tru | null | undefined,
  value: unknown,
  member: () => string,
  receive: boolean,
  checkShape: boolean,
): unknown {
  if (declared == null || value == null) return value;

  if (declared instanceof TruRagged) return castRagged(declared, value, member, checkShape);

  if (declared instanceof TruTensor) {
    let tensor: Tensor;
    let given = false;
    if (value instanceof Tensor) {
      tensor = value;
      given = true;
    } else if (Array.isArray(value) || isTypedArray(value)) {
      // Rule 2: a list of numbers stands for a rank-1 tensor of the declared element.
      try {
        tensor = Tensor.fromArray(declared.element.identifier, value);
      } catch (error) {
        throw new TensorDeclarationError(
          `${member()} is declared ${declaredText(declared)} and cannot hold this ` +
            `${Array.isArray(value) ? "array" : value.constructor.name}: ${(error as Error).message}.`,
        );
      }
    } else if (value instanceof TensorSource || (typeof Blob === "function" && value instanceof Blob)) {
      // A source, or a Blob, which becomes the rank-1 UInt8 source over it (docs/file-transfer.md):
      // checked as the tensor it stands for, never read here.
      const source = value instanceof TensorSource ? value : TensorSource.fromBlob(value as Blob);
      const fits = checkShape
        ? declared.accepts(source.descriptor)
        : source.element === declared.element.identifier;
      if (!fits)
        throw new TensorDeclarationError(
          `${member()} is declared ${declaredText(declared)} and cannot hold ${source.toString()}.`,
        );
      return source;
    } else if (value instanceof RaggedTensor) {
      // Rule 4: a ragged value is not a tensor (docs/tensor-ragged.md, "Casting").
      throw new TensorDeclarationError(
        `${member()} is declared ${declaredText(declared)} and cannot hold ${value.toString()}.`,
      );
    } else {
      // Rule 4: nothing else converts. What is not a tensor is not judged here.
      return value;
    }

    // Rule 1 (the element type is never converted) and the shape the
    // declaration states. Inside another value the codec does not validate
    // the shape of a tensor it was given; a list still never changes rank.
    let accepted: boolean;
    if (checkShape) accepted = declared.accepts(tensor.descriptor);
    else if (given) accepted = tensor.element === declared.element.identifier;
    else accepted = declared.rank === null || declared.rank === 1;
    if (!accepted)
      throw new TensorDeclarationError(
        `${member()} is declared ${declaredText(declared)} and cannot hold ${tensor.toString()}.`,
      );
    return tensor;
  }

  // Rule 3: a rank-1 tensor where a list of the same element type is declared. Any other
  // tensor at a declared list is refused (rules 1 and 4), as every node refuses it: a tensor
  // is never flattened, and its elements are never converted, a nullable element included.
  if (
    value instanceof Tensor &&
    declared instanceof TruComposite &&
    declared.identifier === TruIdentifier.TypedList
  ) {
    const element = declared.subTypes[0];
    const text = declared.toString();
    const refuse = (reason: string): never => {
      throw new TensorDeclarationError(
        `${member()} is declared ${declared.nullable ? text.slice(0, -1) : text} and cannot hold ` +
          `${value.toString()}: ${reason}.`,
      );
    };
    if (
      !(element instanceof TruPrimitive) ||
      element.nullable ||
      element.identifier !== value.element ||
      // There is no list of Float16, BFloat16 or an FP8 type: they are element types of tensors only.
      isTensorOnly(element.identifier)
    )
      return refuse("the element type of a tensor is never converted");
    if (value.rank !== 1) return refuse("only a tensor of rank 1 converts to a list");
    const values = listValues(value, element, receive);
    return receive ? values : new TypedList(element, values);
  }

  // A ragged value converts to no list (docs/tensor-ragged.md, "Casting", decision 8).
  if (
    value instanceof RaggedTensor &&
    declared instanceof TruComposite &&
    declared.identifier === TruIdentifier.TypedList
  ) {
    const text = declared.toString();
    throw new TensorDeclarationError(
      `${member()} is declared ${declared.nullable ? text.slice(0, -1) : text} and cannot hold ` +
        `${value.toString()}: a ragged value converts to no list.`,
    );
  }

  return value;
}

/**
 * The casting rules where a ragged tensor is declared (docs/tensor-ragged.md, "Casting"): a
 * ragged value is checked; a list becomes the ragged value of the declared element (rule 2r); a
 * dense tensor is refused (rule 4). Anything else is not judged here.
 */
function castRagged(declared: TruRagged, value: unknown, member: () => string, checkShape: boolean): unknown {
  let ragged: RaggedTensor;
  if (value instanceof RaggedTensor) ragged = value;
  else if (value instanceof Tensor)
    throw new TensorDeclarationError(
      `${member()} is declared ${declaredText(declared)} and cannot hold ${value.toString()}.`,
    );
  else if (Array.isArray(value) || isTypedArray(value)) {
    try {
      ragged = RaggedTensor.fromList(declared, value);
    } catch (error) {
      throw new TensorDeclarationError(
        `${member()} is declared ${declaredText(declared)} and cannot hold this ` +
          `${Array.isArray(value) ? "array" : value.constructor.name}: ${(error as Error).message}.`,
      );
    }
  } else return value;

  // The shape check treats a list as the value it becomes. Inside another value only the element
  // type is checked, as for a tensor.
  const accepted = checkShape
    ? declared.accepts(ragged.descriptor)
    : ragged.element === declared.element.identifier;
  if (!accepted)
    throw new TensorDeclarationError(
      `${member()} is declared ${declaredText(declared)} and cannot hold ${ragged.toString()}.`,
    );
  return ragged;
}

/**
 * Apply the tensor casting rules where a value meets the declared type of a
 * member: a function argument, a property, an event argument or a return value
 * (docs/tensor-type.md, "Casting" and "Shape validation").
 *
 * 1. The element type is never converted. A tensor of another element where a
 *    tensor is declared is an error naming both.
 * 2. A plain array of numbers, or the typed array of the declared element, is
 *    accepted where a rank-1 tensor is declared (rank 1 or any rank) and
 *    becomes that tensor.
 * 3. A rank-1 tensor is accepted where a list of the same element type is
 *    declared. Sent, it becomes that typed list; received, the plain array a
 *    parsed list is.
 * 4. Nothing else converts: no change of rank, no flattening.
 *
 * A tensor the declaration does not accept is refused with a
 * {@link TensorDeclarationError}; so is a tensor where a list is declared that
 * rule 3 does not cover. Every other value, `null` included, is returned as it
 * is: only tensors are judged here.
 *
 * @param member the start of the error's sentence, see {@link declaredMember}
 * @param receive true for a value that arrived from the peer, false for one about to be sent
 */
export function castToDeclared(
  declared: Tru | null | undefined,
  value: unknown,
  member: () => string,
  receive = false,
): unknown {
  return cast(declared, value, member, receive, true);
}

/**
 * The casting rules for a value composed inside another one: an element of a
 * typed list, map or tuple, or a record field. As {@link castToDeclared} for a
 * value about to be sent, except that the shape of a tensor is not validated:
 * the codec writes a tensor of another shape complete, with its own descriptor
 * (docs/tensor-type.md, "Inside other values").
 */
export function castContained(declared: Tru | null | undefined, value: unknown, member: () => string): unknown {
  return cast(declared, value, member, false, false);
}

/** True when a value declared as `declared` can need {@link castToDeclared} at all. */
export function isCastDeclaration(declared: Tru | null | undefined): boolean {
  return (
    declared instanceof TruTensor ||
    declared instanceof TruRagged ||
    (declared instanceof TruComposite && declared.identifier === TruIdentifier.TypedList)
  );
}
