import { ParserLimitException } from "./ParserGuard.js";
import type { ParsedTdu } from "./ParsedTdu.js";
import { Tdu } from "./Tdu.js";
import { TduIdentifier } from "./TduIdentifier.js";
import type { Tensor } from "./Tensor.js";
import { Tru, TruTensor } from "./Tru.js";
import { TruIdentifier } from "./TruIdentifier.js";

/**
 * A tensor without its elements: the element type and the shape (docs/tensor-large.md). A node
 * sends it in place of a tensor that does not fit the limits of its peer, and the peer reads
 * the elements it wants with `GetPropertyRegion`. On the wire it is a tensor whose content is
 * empty although its shape is not, and it is valid only as the state of a property.
 */
export class TensorHead {
  /** The element type of the tensor. */
  readonly element: TruIdentifier;
  /** The shape of the tensor, one size per dimension. */
  readonly shape: readonly number[];
  /** Number of elements. */
  readonly length: number;

  /**
   * @param element the element type, as an identifier or a descriptor such as `t.f32`
   * @param shape 0 to 8 sizes; a tensor without elements has no head
   */
  constructor(element: TruIdentifier | Tru, shape: readonly number[]) {
    // TruTensor validates the element type and the shape (rank and size range).
    const descriptor = new TruTensor(element, false, shape);
    if (!descriptor.isFixed) throw new RangeError("The shape of a tensor head cannot have a free size.");

    let length = 1;
    for (const size of shape) length *= size;
    if (length === 0) throw new RangeError("A tensor without elements has no head.");
    // The byte length has to be a number too.
    if (!Number.isSafeInteger(length * descriptor.elementSize))
      throw new RangeError(`${descriptor.toString()} is larger than this library can address.`);

    this.element = descriptor.element.identifier;
    this.shape = [...shape];
    this.length = length;
  }

  /** Number of dimensions. */
  get rank(): number {
    return this.shape.length;
  }

  /** Bytes of the elements. */
  get byteLength(): number {
    return this.length * this.descriptor.elementSize;
  }

  /** The descriptor of the tensor: its element type and its shape, every size fixed. */
  get descriptor(): TruTensor {
    return new TruTensor(this.element, false, this.shape);
  }

  /** The head of a tensor. */
  static of(tensor: Tensor): TensorHead {
    return new TensorHead(tensor.element, tensor.shape);
  }

  /**
   * Reads a head from a parsed TDU: a tensor with every size fixed and at least one element,
   * and no content. The caller decides whether the position allows one; anywhere else the
   * same bytes are the parse error of a tensor whose content disagrees with its shape.
   *
   * @returns the head, or `null` when the TDU is not one
   * @internal
   */
  static tryRead(tdu: ParsedTdu): TensorHead | null {
    const tru = tdu.metadata;
    if (
      tdu.payloadLength !== 0 ||
      tdu.identifier !== TduIdentifier.Typed ||
      !(tru instanceof TruTensor) ||
      !tru.isFixed ||
      tru.contentLength === 0
    )
      return null;

    try {
      return new TensorHead(tru.element.identifier, tru.sizes as number[]);
    } catch {
      throw new ParserLimitException(`${tru.toString()} is larger than this library can address.`);
    }
  }

  /** The head as it travels: the descriptor of the tensor and no elements. */
  compose(connection: unknown = null): Uint8Array {
    return new Tdu(TduIdentifier.Typed, new Uint8Array(0), 0, this.descriptor, connection).composed;
  }

  /** `Tensor<Float32>[2,3]`: the element type and the shape, as the tensor prints them. */
  toString(): string {
    return this.descriptor.toString();
  }
}
