import { Tensor } from "./Tensor.js";
import { TensorHead } from "./TensorHead.js";
import { regionFits } from "./TensorRegion.js";
import { Tru, TruTensor } from "./Tru.js";
import { TruIdentifier } from "./TruIdentifier.js";

/**
 * The elements of a tensor that are not in memory: a file, a `Blob`, anything that can read a
 * region when asked (docs/file-transfer.md). It is sent only where a tensor may travel as a head,
 * as a call argument or a result (or a field of a record or element of a tuple that is one), and
 * always as a head, whatever its size: composing a message cannot wait for a read. The holder
 * reads it through the lease with `GetLeaseRegion`, and each read is answered by {@link read}.
 *
 * A source must give the same elements for as long as it is leased (the snapshot rule of
 * docs/tensor-arguments.md): it is never copied. A `Blob` cannot change, which is why
 * {@link TensorSource.fromBlob} is the one source this library makes. A source counts 0 bytes
 * against `maximumLeasedBytes`, since it holds none, and one lease against `maximumLeases` as a
 * result.
 *
 * Anywhere a head is not valid (an event, a stream item, a list item, a property write) a source
 * is refused before anything is sent, as a tensor above the limits is.
 */
export abstract class TensorSource {
  /** The element type. */
  readonly element: TruIdentifier;
  /** The shape, every size fixed. */
  readonly shape: readonly number[];
  /** Number of elements. */
  readonly length: number;

  /**
   * @param element the element type, as an identifier or a descriptor such as `t.u8`
   * @param shape 0 to 8 sizes, each 0 to 0xFFFFFFFE
   */
  constructor(element: TruIdentifier | Tru, shape: readonly number[]) {
    // TruTensor validates the element type and the shape (rank and size range).
    const descriptor = new TruTensor(element, false, shape);
    if (!descriptor.isFixed) throw new RangeError("The shape of a tensor source cannot have a free size.");
    let length = 1;
    for (const size of shape) length *= size;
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

  /** The descriptor of the tensor: its element type and its shape. */
  get descriptor(): TruTensor {
    return new TruTensor(this.element, false, this.shape);
  }

  /**
   * The head it is sent as.
   *
   * @throws RangeError for a source without elements, which is sent as an empty tensor instead
   */
  get head(): TensorHead {
    return new TensorHead(this.element, this.shape);
  }

  /**
   * Reads a region: `size` elements in each dimension from `offset`, as a tensor of shape
   * `size`. The library calls it only with a region that fits the shape, and only one the read
   * guard admits; several reads may run at once. A read that rejects fails the lease: the holder
   * is answered `TransferFailed`, and the error's text is not sent.
   */
  abstract read(offset: readonly number[], size: readonly number[]): Promise<Tensor>;

  /**
   * A rank-1 `UInt8` source over a `Blob` (or a `File`), read with `blob.slice(a, b)`. An empty
   * `Blob` is sent as an empty tensor. In Node, `fs.openAsBlob(path)` gives a `Blob` backed by
   * the file, which is read the same way.
   *
   * @throws RangeError for a `Blob` above 4,294,967,294 bytes, the largest size of one dimension
   */
  static fromBlob(blob: Blob): BlobTensorSource {
    return new BlobTensorSource(blob);
  }

  /** `TensorSource<UInt8>[52428800]`. */
  toString(): string {
    return `TensorSource<${TruIdentifier[this.element]}>[${this.shape.join(",")}]`;
  }
}

/** A rank-1 `UInt8` {@link TensorSource} over a `Blob`. */
export class BlobTensorSource extends TensorSource {
  constructor(readonly blob: Blob) {
    if (blob.size > 0xffff_fffe)
      throw new RangeError(
        `A Blob of ${blob.size} bytes is above 4294967294, the largest size of one dimension of a tensor.`,
      );
    super(TruIdentifier.UInt8, [blob.size]);
  }

  async read(offset: readonly number[], size: readonly number[]): Promise<Tensor> {
    if (!regionFits(this.shape, offset, size))
      throw new RangeError(`${this.toString()} has no region of size [${size.join(",")}] at offset [${offset.join(",")}].`);
    const start = offset[0];
    const end = start + size[0];
    const buffer = await this.blob.slice(start, end).arrayBuffer();
    if (buffer.byteLength !== end - start)
      throw new RangeError(`The Blob gave ${buffer.byteLength} bytes for a region of ${end - start}.`);
    return new Tensor(TruIdentifier.UInt8, [end - start], new Uint8Array(buffer));
  }
}

/** The message a source is refused with where a head is not valid. */
export function misplacedSource(source: TensorSource): string {
  return (
    `${source.toString()} is read on demand and is sent only as a call argument or a result, ` +
    "where a tensor may travel as a head; it cannot be an event argument, a stream item, a list " +
    "item or a property value."
  );
}
