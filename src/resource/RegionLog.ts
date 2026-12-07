import type { TensorBox } from "../data/TensorChunks.js";

/** One box of a {@link RegionLog}: where a region update changed the tensor, and when. */
export interface RegionLogEntry {
  readonly revision: number;
  readonly offset: readonly number[];
  readonly size: readonly number[];
}

/**
 * Where a tensor property changed since its last whole-value modification
 * (docs/tensor-reattach.md, "The change log"): boxes and the revision of each, and no elements.
 * A reattach uses it to answer a proxy with the elements that changed since the age of its copy.
 * The log may be coarse: a box that is too large or too new only makes a proxy receive
 * elements it already holds.
 */
export class RegionLog {
  private readonly list: RegionLogEntry[] = [];

  /** The revision from which the log is complete. */
  readonly floor: number;

  constructor(floor: number) {
    this.floor = floor;
  }

  /** The boxes, oldest first. */
  get entries(): readonly RegionLogEntry[] {
    return this.list;
  }

  /**
   * Records a region update. A box inside the new one is dropped; a box that contains the
   * new one is kept in its place with the new revision. Above `maximum` boxes the two oldest
   * become their bounding box.
   */
  add(revision: number, offset: readonly number[], size: readonly number[], maximum: number): void {
    const entries = this.list;
    let boxOffset: readonly number[] = [...offset];
    let boxSize: readonly number[] = [...size];

    for (let i = entries.length - 1; i >= 0; i--) {
      const entry = entries[i];

      if (contains(boxOffset, boxSize, entry.offset, entry.size)) {
        entries.splice(i, 1);
      } else if (contains(entry.offset, entry.size, boxOffset, boxSize)) {
        // No box contains another, so this is the only one that can.
        boxOffset = entry.offset;
        boxSize = entry.size;
        entries.splice(i, 1);
        break;
      }
    }

    entries.push({ revision, offset: boxOffset, size: boxSize });

    while (entries.length > Math.max(maximum, 1)) {
      const [first, second] = entries.splice(0, 2);
      const merged = bound(first.offset, first.size, second.offset, second.size);
      let mergedRevision = second.revision;

      for (let i = entries.length - 1; i >= 0; i--) {
        if (!contains(merged.offset, merged.size, entries[i].offset, entries[i].size)) continue;
        if (entries[i].revision > mergedRevision) mergedRevision = entries[i].revision;
        entries.splice(i, 1);
      }

      let at = 0;
      while (at < entries.length && entries[at].revision < mergedRevision) at++;
      entries.splice(at, 0, { revision: mergedRevision, offset: merged.offset, size: merged.size });
    }
  }

  /**
   * The boxes a copy at `age` is missing, at most `maximumBoxes` of them. `null` when the copy
   * has to be sent whole: it is older than the floor, or the boxes cover more than half of the
   * tensor.
   */
  since(age: number, shape: readonly number[], maximumBoxes: number): TensorBox[] | null {
    if (age < this.floor) return null;

    const boxes: TensorBox[] = [];
    for (const entry of this.list)
      if (entry.revision > age) boxes.push({ offset: [...entry.offset], size: [...entry.size] });

    if (boxes.length === 0) return null;

    const maximum = Math.max(maximumBoxes, 1);

    // Nearest first: the pair whose bounding box is the smallest.
    while (boxes.length > maximum) {
      let bestI = 0;
      let bestJ = 1;
      let bestVolume = Infinity;

      for (let i = 0; i < boxes.length; i++) {
        for (let j = i + 1; j < boxes.length; j++) {
          const size = bound(boxes[i].offset, boxes[i].size, boxes[j].offset, boxes[j].size).size;
          const boxVolume = volume(size);
          if (boxVolume < bestVolume) {
            bestVolume = boxVolume;
            bestI = i;
            bestJ = j;
          }
        }
      }

      const merged = bound(boxes[bestI].offset, boxes[bestI].size, boxes[bestJ].offset, boxes[bestJ].size);
      boxes.splice(bestJ, 1);
      boxes[bestI] = merged;

      for (let i = boxes.length - 1; i >= 0; i--)
        if (i !== bestI && contains(merged.offset, merged.size, boxes[i].offset, boxes[i].size)) {
          boxes.splice(i, 1);
          if (i < bestI) bestI--;
        }
    }

    let covered = 0;
    for (const box of boxes) covered += volume(box.size);

    // A delta is never larger than the value it replaces.
    if (covered * 2 > volume(shape)) return null;

    return boxes;
  }
}

function volume(size: readonly number[]): number {
  let total = 1;
  for (const extent of size) total *= extent;
  return total;
}

function contains(
  outerOffset: readonly number[],
  outerSize: readonly number[],
  innerOffset: readonly number[],
  innerSize: readonly number[],
): boolean {
  if (outerOffset.length !== innerOffset.length) return false;
  for (let i = 0; i < outerOffset.length; i++)
    if (innerOffset[i] < outerOffset[i] || innerOffset[i] + innerSize[i] > outerOffset[i] + outerSize[i])
      return false;
  return true;
}

function bound(
  aOffset: readonly number[],
  aSize: readonly number[],
  bOffset: readonly number[],
  bSize: readonly number[],
): TensorBox {
  const offset = new Array<number>(aOffset.length);
  const size = new Array<number>(aOffset.length);
  for (let i = 0; i < offset.length; i++) {
    const start = Math.min(aOffset[i], bOffset[i]);
    const end = Math.max(aOffset[i] + aSize[i], bOffset[i] + bSize[i]);
    offset[i] = start;
    size[i] = end - start;
  }
  return { offset, size };
}
