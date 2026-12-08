/** A box of a tensor: where it starts and its extent, one entry per dimension. */
export interface TensorBox {
  offset: number[];
  size: number[];
}

/**
 * What bounds the size of a chunk on a connection (docs/tensor-large.md, "Chunks";
 * docs/tensor-arguments.md, "Holder: loading a lease"). A limit of 0 is no limit.
 */
export interface ChunkLimits {
  /** The target size of a chunk, the connection's `tensorChunkSize`. */
  chunkSize: number;
  /** The `MaximumAllocationSize` of this side and of the peer. */
  localAllocation: number;
  remoteAllocation: number;
  /** The `MaximumPacketSize` of this side and of the peer. */
  localPacket: number;
  remotePacket: number;
  /** Whether the session is encrypted: only then do the record limits bound a chunk. */
  encrypted?: boolean;
  /** The `MaximumEncryptedRecordSize` of this side and of the peer. */
  localEncryptedRecord?: number;
  remoteEncryptedRecord?: number;
}

/**
 * Cuts a box of a tensor into the chunks a proxy asks for while it loads the tensor
 * (docs/tensor-large.md, "Chunks"). Every library produces the same chunks for the same box.
 */
export const TensorChunks = {
  /**
   * The size of a chunk on a connection with these limits: the target size, and never more
   * than either side's allocation limit, half of either side's packet limit or, on an
   * encrypted session, half of either side's encrypted record limit, since a packet above the
   * record limit fails after it is composed. At least one byte. The same bound serves property
   * loads and lease loads.
   */
  chunkBytes(limits: ChunkLimits): number {
    let bytes = Math.max(Math.trunc(limits.chunkSize), 1);
    const bound = (limit: number | undefined, divisor: number): void => {
      if (limit !== undefined && limit > 0 && Math.floor(limit / divisor) < bytes) bytes = Math.floor(limit / divisor);
    };
    bound(limits.localAllocation, 1);
    bound(limits.localPacket, 2);
    bound(limits.remoteAllocation, 1);
    bound(limits.remotePacket, 2);
    if (limits.encrypted) {
      bound(limits.localEncryptedRecord, 2);
      bound(limits.remoteEncryptedRecord, 2);
    }
    return Math.max(bytes, 1);
  },

  /**
   * The chunks of a whole tensor of `shape`, in row-major order, each of at most
   * `maximumBytes` (and of one element when an element is larger).
   */
  plan(shape: readonly number[], elementSize: number, maximumBytes: number): TensorBox[] {
    return TensorChunks.planBox(new Array<number>(shape.length).fill(0), shape, elementSize, maximumBytes);
  },

  /** The chunks of the box of `size` at `offset`: {@link TensorChunks.enumerate}, collected. */
  planBox(
    offset: readonly number[],
    size: readonly number[],
    elementSize: number,
    maximumBytes: number,
  ): TensorBox[] {
    return [...TensorChunks.enumerate(offset, size, elementSize, maximumBytes)];
  },

  /**
   * The chunks {@link TensorChunks.planBox} gives, in the same order, made one at a time as
   * they are asked for: a load that may run to millions of chunks keeps only the next one
   * (docs/tensor-arguments.md, "Holder: loading a lease"). The arguments are checked when this
   * is called, not when the first chunk is asked for.
   */
  enumerate(
    offset: readonly number[],
    size: readonly number[],
    elementSize: number,
    maximumBytes: number,
  ): IterableIterator<TensorBox> {
    if (!Array.isArray(offset)) throw new TypeError("The offset of a box is an array, one entry per dimension.");
    if (!Array.isArray(size)) throw new TypeError("The size of a box is an array, one entry per dimension.");
    if (offset.length !== size.length) throw new RangeError("Offset and size differ in rank.");
    if (!(elementSize > 0)) throw new RangeError("An element has at least one byte.");

    for (const extent of size) if (extent <= 0) return [][Symbol.iterator]();

    const maximumElements = Math.max(1, Math.floor(maximumBytes / elementSize));
    return split([...offset], [...size], 0, maximumElements);
  },
};

// The box is cut along its first dimension into slabs of whole rows. A single row that is
// still too large is cut along the next dimension, and so on.
function* split(
  offset: number[],
  size: number[],
  dimension: number,
  maximumElements: number,
): Generator<TensorBox, void, undefined> {
  let elements = 1;
  for (const extent of size) elements *= extent;

  if (elements <= maximumElements || dimension === size.length) {
    yield { offset: [...offset], size: [...size] };
    return;
  }

  let row = 1;
  for (let i = dimension + 1; i < size.length; i++) row *= size[i];

  const start = offset[dimension];
  const extentHere = size[dimension];

  try {
    if (row <= maximumElements) {
      const rows = Math.min(Math.floor(maximumElements / row), extentHere);
      for (let done = 0; done < extentHere; done += rows) {
        offset[dimension] = start + done;
        size[dimension] = Math.min(rows, extentHere - done);
        yield { offset: [...offset], size: [...size] };
      }
    } else {
      for (let i = 0; i < extentHere; i++) {
        offset[dimension] = start + i;
        size[dimension] = 1;
        yield* split(offset, size, dimension + 1, maximumElements);
      }
    }
  } finally {
    offset[dimension] = start;
    size[dimension] = extentHere;
  }
}
