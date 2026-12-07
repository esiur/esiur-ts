/** A box of a tensor: where it starts and its extent, one entry per dimension. */
export interface TensorBox {
  offset: number[];
  size: number[];
}

/**
 * Cuts a box of a tensor into the chunks a proxy asks for while it loads the tensor
 * (docs/tensor-large.md, "Chunks"). Every library produces the same chunks for the same box.
 */
export const TensorChunks = {
  /**
   * The chunks of a whole tensor of `shape`, in row-major order, each of at most
   * `maximumBytes` (and of one element when an element is larger).
   */
  plan(shape: readonly number[], elementSize: number, maximumBytes: number): TensorBox[] {
    return TensorChunks.planBox(new Array<number>(shape.length).fill(0), shape, elementSize, maximumBytes);
  },

  /** The chunks of the box of `size` at `offset`. */
  planBox(
    offset: readonly number[],
    size: readonly number[],
    elementSize: number,
    maximumBytes: number,
  ): TensorBox[] {
    if (!Array.isArray(offset)) throw new TypeError("The offset of a box is an array, one entry per dimension.");
    if (!Array.isArray(size)) throw new TypeError("The size of a box is an array, one entry per dimension.");
    if (offset.length !== size.length) throw new RangeError("Offset and size differ in rank.");
    if (!(elementSize > 0)) throw new RangeError("An element has at least one byte.");

    const chunks: TensorBox[] = [];
    for (const extent of size) if (extent <= 0) return chunks;

    const maximumElements = Math.max(1, Math.floor(maximumBytes / elementSize));
    split([...offset], [...size], 0, maximumElements, chunks);
    return chunks;
  },
};

// The box is cut along its first dimension into slabs of whole rows. A single row that is
// still too large is cut along the next dimension, and so on.
function split(
  offset: number[],
  size: number[],
  dimension: number,
  maximumElements: number,
  chunks: TensorBox[],
): void {
  let elements = 1;
  for (const extent of size) elements *= extent;

  if (elements <= maximumElements || dimension === size.length) {
    chunks.push({ offset: [...offset], size: [...size] });
    return;
  }

  let row = 1;
  for (let i = dimension + 1; i < size.length; i++) row *= size[i];

  const start = offset[dimension];
  const extentHere = size[dimension];

  if (row <= maximumElements) {
    const rows = Math.min(Math.floor(maximumElements / row), extentHere);
    for (let done = 0; done < extentHere; done += rows) {
      offset[dimension] = start + done;
      size[dimension] = Math.min(rows, extentHere - done);
      chunks.push({ offset: [...offset], size: [...size] });
    }
  } else {
    size[dimension] = 1;
    for (let i = 0; i < extentHere; i++) {
      offset[dimension] = start + i;
      split(offset, size, dimension + 1, maximumElements, chunks);
    }
  }

  offset[dimension] = start;
  size[dimension] = extentHere;
}
