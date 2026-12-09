import { ensureAllocation, ParserLimitException } from "./ParserGuard.js";
import type { ParsedTdu } from "./ParsedTdu.js";
import { Tdu } from "./Tdu.js";
import { TduIdentifier } from "./TduIdentifier.js";
import type { Tensor } from "./Tensor.js";
import { RaggedTensor, readRaggedHead } from "./RaggedTensor.js";
import { Tru, TruRagged, TruTensor } from "./Tru.js";
import { TruIdentifier } from "./TruIdentifier.js";

/**
 * What a head of a ragged value carries besides its values tensor (docs/tensor-ragged.md,
 * "Heads"): the ragged descriptor, every size fixed or ragged, and the offsets, which travel with
 * the head. The elements are read as regions of the values tensor.
 */
export class RaggedHead {
  /** The descriptor of the ragged value: its element type and its shape, every size fixed or ragged. */
  readonly descriptor: TruRagged;
  /** One offset list per ragged dimension, outermost first. */
  readonly offsets: readonly Uint32Array[];

  /** @internal Made by {@link TensorHead.of} and the head reader, which have checked the parts. */
  constructor(descriptor: TruRagged, offsets: readonly Uint32Array[]) {
    this.descriptor = descriptor;
    this.offsets = offsets;
  }

  /** The content length of the head as it travels: the bytes of its offsets. */
  get contentLength(): number {
    let entries = 0;
    for (const list of this.offsets) entries += list.length;
    return entries * 4;
  }

  /** The offsets as they travel: every list, outermost first, little-endian. */
  contentBytes(): Uint8Array {
    const out = new Uint8Array(this.contentLength);
    const view = new DataView(out.buffer);
    let at = 0;
    for (const list of this.offsets)
      for (let i = 0; i < list.length; i++, at += 4) view.setUint32(at, list[i], true);
    return out;
  }
}

/**
 * A tensor without its elements: the element type and the shape (docs/tensor-large.md). A node
 * sends it in place of a tensor that does not fit the limits of its peer, and the peer reads
 * the elements it wants with `GetPropertyRegion`. On the wire it is a tensor whose content is
 * empty although its shape is not, and it is valid only as the state of a property.
 *
 * The head of a ragged value (docs/tensor-ragged.md, "Heads") is the head of its **values
 * tensor**, whose {@link ragged} holds the ragged descriptor and the offsets. Everything that
 * plans, loads, bounds or reads a head works on the values tensor: {@link element},
 * {@link shape}, {@link byteLength} and {@link descriptor} describe it. {@link toString} and
 * {@link compose} write the ragged descriptor and the offsets.
 */
export class TensorHead {
  /** The element type of the tensor. */
  readonly element: TruIdentifier;
  /** The shape of the tensor, one size per dimension; of the values tensor for a ragged head. */
  readonly shape: readonly number[];
  /** Number of elements. */
  readonly length: number;
  /** The ragged descriptor and the offsets of a ragged head; `null` for the head of a tensor. */
  readonly ragged: RaggedHead | null;

  /**
   * @param element the element type, as an identifier or a descriptor such as `t.f32`
   * @param shape 0 to 8 sizes; a tensor without elements has no head
   * @param ragged for the head of a ragged value, its descriptor and offsets; `shape` is then
   *   the shape of its values tensor
   */
  constructor(element: TruIdentifier | Tru, shape: readonly number[], ragged: RaggedHead | null = null) {
    // TruTensor validates the element type and the shape (rank and size range).
    const descriptor = new TruTensor(element, false, shape);
    if (!descriptor.isFixed) throw new RangeError("The shape of a tensor head cannot have a free size.");

    let length = 1;
    for (const size of shape) length *= size;
    if (length === 0) throw new RangeError("A tensor without elements has no head.");
    // The byte length has to be a number too.
    if (!Number.isSafeInteger(length * descriptor.elementSize))
      throw new RangeError(`${descriptor.toString()} is larger than this library can address.`);
    if (ragged !== null && ragged.descriptor.element.identifier !== descriptor.element.identifier)
      throw new RangeError(`${ragged.descriptor.toString()} has no values ${descriptor.toString()}.`);

    this.element = descriptor.element.identifier;
    this.shape = [...shape];
    this.length = length;
    this.ragged = ragged;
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

  /**
   * The descriptor of the value the head stands for: the ragged descriptor of a ragged head, the
   * tensor's otherwise. What a declaration is checked against.
   */
  get valueDescriptor(): TruTensor | TruRagged {
    return this.ragged?.descriptor ?? this.descriptor;
  }

  /**
   * How a region message names the value: `Tensor<Float32>[2,3]`, or for a ragged head
   * `Ragged<Float32>[2,~,1024] with values Tensor<Float32>[4000,1024]`.
   */
  describeWithValues(): string {
    return this.ragged ? `${this.toString()} with values ${this.descriptor.toString()}` : this.toString();
  }

  /**
   * The head of a tensor, or of a ragged value: the head of its values tensor with its offsets.
   *
   * @throws RangeError for a value without elements, which has no head
   */
  static of(value: Tensor | RaggedTensor): TensorHead {
    if (value instanceof RaggedTensor)
      return new TensorHead(value.element, value.values.shape, new RaggedHead(value.descriptor, value.offsets));
    return new TensorHead(value.element, value.shape);
  }

  /**
   * Reads a head from a parsed TDU: a tensor with every size fixed and at least one element,
   * and no content; or, where `allowRagged` is true, a ragged value with a fixed descriptor
   * whose content is its offsets and nothing else, and at least one element. The caller decides
   * whether the position allows one; anywhere else the same bytes are the parse error of a
   * value whose content disagrees with its shape.
   *
   * @param allowRagged whether a ragged head is valid here: true in the seven positions of
   *   docs/tensor-ragged.md ("Heads"), false for the `Value` of a region notification and of a
   *   region reply
   * @param warehouse whose parser limits apply: a ragged content is checked against its
   *   `maximumAllocationSize` (rule 2 of "Validation of a value") before its offsets are read
   * @returns the head, or `null` when the TDU is not one
   * @throws ParserLimitException for a ragged content above the allocation limit, head or not
   * @internal
   */
  static tryRead(tdu: ParsedTdu, allowRagged = false, warehouse: unknown = null): TensorHead | null {
    const tru = tdu.metadata;
    if (tdu.identifier !== TduIdentifier.Typed) return null;

    if (tru instanceof TruRagged) {
      // 1. A fixed rank and every size fixed or ragged; the value parser refuses anything else.
      if (!allowRagged || tdu.payloadLength === 0 || !tru.isFixed) return null;
      // 2. The content length, before an offset is read or copied (docs/tensor-ragged.md, "Heads").
      ensureAllocation(warehouse, tdu.payloadLength, "ragged tensor head");
      const read = readRaggedHead(tru, tdu.data, tdu.payloadOffset, tdu.payloadLength);
      if (read === null) return null;
      try {
        return new TensorHead(tru.element.identifier, read.valuesShape, new RaggedHead(tru, read.offsets));
      } catch {
        throw new ParserLimitException(`${tru.toString()} is larger than this library can address.`);
      }
    }

    if (tdu.payloadLength !== 0 || !(tru instanceof TruTensor) || !tru.isFixed || tru.contentLength === 0)
      return null;

    try {
      return new TensorHead(tru.element.identifier, tru.sizes as number[]);
    } catch {
      throw new ParserLimitException(`${tru.toString()} is larger than this library can address.`);
    }
  }

  /** The head as it travels: the descriptor and no elements; for a ragged head, its offsets. */
  compose(connection: unknown = null): Uint8Array {
    if (this.ragged) {
      const content = this.ragged.contentBytes();
      return new Tdu(TduIdentifier.Typed, content, content.length, this.ragged.descriptor, connection).composed;
    }
    return new Tdu(TduIdentifier.Typed, new Uint8Array(0), 0, this.descriptor, connection).composed;
  }

  /** `Tensor<Float32>[2,3]`, or `Ragged<Float32>[2,~,1024]`: the descriptor of the value. */
  toString(): string {
    return this.valueDescriptor.toString();
  }
}
