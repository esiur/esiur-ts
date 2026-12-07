import type { Tensor } from "./Tensor.js";

/** How an offset or a size reads in an error message: as it was given. */
function formatExtents(values: unknown): string {
  return Array.isArray(values) ? `[${values.map((value) => String(value)).join(",")}]` : "(none)";
}

/**
 * Whether a region of `size` at `offset` lies inside `shape` in every
 * dimension. A region has the rank of its tensor, and every entry is a
 * non-negative integer.
 *
 * @internal
 */
export function regionFits(shape: readonly number[], offset: unknown, size: unknown): boolean {
  if (!Array.isArray(offset) || !Array.isArray(size)) return false;
  if (offset.length !== shape.length || size.length !== shape.length) return false;

  for (let i = 0; i < shape.length; i++) {
    const start: unknown = offset[i];
    const extent: unknown = size[i];
    if (!Number.isInteger(start) || !Number.isInteger(extent)) return false;
    // Written without a sum, as every Esiur library writes it.
    if (
      (start as number) < 0 ||
      (extent as number) < 0 ||
      (extent as number) > shape[i] ||
      (start as number) > shape[i] - (extent as number)
    )
      return false;
  }
  return true;
}

/**
 * The second half of the sentence that says a region does not exist in a
 * tensor: `has no region of size [1,4] at offset [1,0]`.
 *
 * @internal
 */
export function describeMissingRegion(offset: unknown, size: unknown): string {
  return `has no region of size ${formatExtents(size)} at offset ${formatExtents(offset)}`;
}

/**
 * The offset of a region as the receiver uses it, or `null` when it is not a list of numbers
 * an index can hold. The update is then discarded and the resource resynchronized, like any
 * other region that does not fit.
 *
 * @internal
 */
export function readRegionOffset(value: unknown): number[] | null {
  if (!Array.isArray(value) && !ArrayBuffer.isView(value)) return null;
  const offset: number[] = [];
  for (const item of value as ArrayLike<unknown> & Iterable<unknown>) {
    const start =
      typeof item === "bigint"
        ? Number(item)
        : item != null && typeof item === "object" && "value" in item
          ? Number((item as { value: unknown }).value)
          : item;
    if (typeof start !== "number" || !Number.isInteger(start) || start < 0 || start > 0x7fffffff)
      return null;
    offset.push(start);
  }
  return offset;
}

/**
 * Walk a region as contiguous runs of the row-major element order, so that a
 * copy between a tensor and a region of it is a few block copies and not one
 * per element. Dimensions the region covers whole are merged into the run: a
 * row of a matrix is one run, and so is a block of whole rows.
 *
 * `run` receives where the run starts in the whole tensor, where it starts in
 * the region, and its number of elements. The region must already be known to
 * fit the shape.
 *
 * @internal
 */
export function forEachRegionRun(
  shape: readonly number[],
  offset: readonly number[],
  size: readonly number[],
  run: (wholeStart: number, regionStart: number, count: number) => void,
): void {
  const rank = shape.length;
  for (const extent of size) if (extent === 0) return;

  if (rank === 0) {
    run(0, 0, 1);
    return;
  }

  // The run starts at the last dimension the region does not cover whole.
  let runDimension = rank - 1;
  while (runDimension > 0 && offset[runDimension] === 0 && size[runDimension] === shape[runDimension])
    runDimension--;

  let inner = 1;
  for (let i = runDimension + 1; i < rank; i++) inner *= shape[i];

  const count = size[runDimension] * inner;
  const index = new Array<number>(runDimension).fill(0);
  let regionStart = 0;

  for (;;) {
    let start = 0;
    for (let i = 0; i < runDimension; i++) start = start * shape[i] + offset[i] + index[i];
    start = (start * shape[runDimension] + offset[runDimension]) * inner;

    run(start, regionStart, count);
    regionStart += count;

    // Advance the position inside the region, last dimension first.
    let dimension = runDimension - 1;
    while (dimension >= 0 && ++index[dimension] === size[dimension]) index[dimension--] = 0;
    if (dimension < 0) return;
  }
}

/**
 * A rectangular part of a tensor: where it starts, one entry per dimension,
 * and its elements, whose shape is the size of the region (docs/tensor-type.md,
 * "Region updates"). It is what a `PropertyRegionModified` notification carries.
 */
export class TensorRegion {
  /** Where the region starts in the whole tensor, one entry per dimension. */
  readonly offset: readonly number[];
  /** The elements of the region. Its shape is the size of the region. */
  readonly value: Tensor;

  constructor(offset: readonly number[], value: Tensor) {
    if (!Array.isArray(offset)) throw new TypeError("The offset of a region is an array, one entry per dimension.");
    if (value == null) throw new TypeError("A region needs the tensor of its elements.");
    if (offset.length !== value.rank)
      throw new RangeError(`An offset of ${offset.length} dimensions does not place ${value.toString()}.`);
    for (const start of offset as readonly unknown[]) {
      if (!Number.isInteger(start)) throw new RangeError("An offset is a list of integers.");
      if ((start as number) < 0) throw new RangeError("An offset cannot be negative.");
    }
    this.offset = [...offset];
    this.value = value;
  }

  /** The extent of the region in each dimension: the shape of {@link value}. */
  get size(): readonly number[] {
    return this.value.shape;
  }

  /** Whether this region lies inside a tensor and has its element type. */
  fitsInto(whole: Tensor): boolean {
    return (
      whole != null &&
      whole.element === this.value.element &&
      regionFits(whole.shape, this.offset, this.value.shape)
    );
  }

  /** `Tensor<Float32>[1,3] at [1,0]`. */
  toString(): string {
    return `${this.value.toString()} at ${formatExtents(this.offset)}`;
  }
}
