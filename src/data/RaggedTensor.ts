import { ParsedTdu } from "./ParsedTdu.js";
import { Tdu } from "./Tdu.js";
import { TduClass } from "./TduClass.js";
import { TduIdentifier } from "./TduIdentifier.js";
import {
  Tensor,
  elementWriter,
  holdsElement,
  tensorDtypeName,
  tensorElementOfDtype,
  tensorOverWireElements,
  type TensorData,
} from "./Tensor.js";
import { RAGGED, Tru, TruRagged, tensorElementSize } from "./Tru.js";
import { TruIdentifier } from "./TruIdentifier.js";
import { fromBase64, toBase64 } from "./base64.js";
import { describeMissingRegion, regionFits, type TensorRegion } from "./TensorRegion.js";

/** A size of a ragged value's shape: a fixed size, or {@link RAGGED} for a ragged dimension. */
export type RaggedDimension = number | typeof RAGGED;

/** The JSON form of a ragged tensor (docs/tensor-ragged.md, "JSON"): what {@link RaggedTensor.toJSON} returns. */
export interface RaggedTensorJson {
  /** The element type: one of the names `tensorDtypeName` gives. */
  dtype: string;
  /** The sizes, `null` for a ragged dimension. */
  shape: Array<number | null>;
  /** One list of offsets per ragged dimension, outermost first. */
  offsets: number[][];
  /** Standard base64, with padding, of the little-endian row-major elements. */
  data: string;
}

/** The largest value an unsigned 64-bit count can hold; every count here saturates at it. */
const SATURATED = 2n ** 64n - 1n;
const saturate = (value: bigint): bigint => (value > SATURATED ? SATURATED : value);

/** The largest offset: `0xFFFFFFFF` would be the free size as the first size of the values tensor. */
const LARGEST_OFFSET = 0xffff_fffe;

const littleEndianHost = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;

/** The first multiple of 8 at or after `value`: where the elements start in the aligned buffer. */
const alignTo8 = (value: number): number => Math.ceil(value / 8) * 8;

/**
 * Checks one offset list by rule 3 of docs/tensor-ragged.md ("Validation of a value"), after its
 * count: it starts at 0, never decreases and stays at or below `0xFFFFFFFE`, entry by entry.
 * Returns the last offset.
 */
function checkOffsets(dimension: number, read: (entry: number) => number, entries: number): number {
  const first = read(0);
  if (first !== 0) throw new Error(`Offsets of dimension ${dimension} start at ${first}, not 0.`);
  let previous = 0;
  for (let entry = 1; entry < entries; entry++) {
    const offset = read(entry);
    if (offset < previous)
      throw new Error(`Offsets of dimension ${dimension} decrease at entry ${entry}: ${offset} after ${previous}.`);
    if (offset > LARGEST_OFFSET)
      throw new Error(
        `Offsets of dimension ${dimension} reach ${offset} at entry ${entry}; an offset is at most ${LARGEST_OFFSET}.`,
      );
    previous = offset;
  }
  return previous;
}

/** Where each offset list and the elements lie in the content of a ragged value. */
interface RaggedLayout {
  /** The byte position of each offset list in the content, and its number of entries. */
  readonly lists: ReadonlyArray<{ readonly at: number; readonly entries: number }>;
  /** The bytes of the offsets, all lists together. */
  readonly offsetBytes: number;
  /** The shape of the values tensor. */
  readonly valuesShape: number[];
  /** The number of elements. */
  readonly elements: number;
}

/**
 * Reads and checks the content of a ragged value by rules 1 and 3 to 5 of docs/tensor-ragged.md
 * ("Validation of a value"); `allocation` is rule 2, called with the content length before
 * anything is read. Every count is computed in unsigned 64 bits and saturates, so a hostile shape
 * cannot overflow it and a message prints the saturated value.
 */
function readLayout(
  descriptor: TruRagged,
  data: Uint8Array,
  start: number,
  length: number,
  allocation?: (size: number) => void,
): RaggedLayout {
  // 1. A fixed rank and every size fixed or ragged.
  if (!descriptor.isFixed)
    throw new Error(
      `A ragged tensor value needs a descriptor with a fixed rank and fixed sizes; received ${descriptor.toString()}.`,
    );
  // 2. The content length, before anything is read or allocated.
  allocation?.(length);

  const { lists, position, elements, valuesShape } = readOffsetLists(descriptor, data, start, length);
  // 4. The offsets and nothing else, with elements to come: a head outside a head position.
  if (position === length && elements > 0n)
    throw new Error(
      `${descriptor.toString()} has ${elements} elements; only its offsets follow the descriptor.`,
    );
  // 5. The rest is the elements, exactly.
  const required = saturate(BigInt(position) + saturate(elements * BigInt(descriptor.elementSize)));
  if (BigInt(length) !== required)
    throw new Error(
      `${descriptor.toString()} with these offsets requires ${required} content bytes; ${length} follow the descriptor.`,
    );

  return { lists, offsetBytes: position, valuesShape, elements: Number(elements) };
}

/**
 * Reads the offsets of a ragged content by rule 3 of "Validation of a value" (their count, then
 * entry by entry), from a fixed descriptor. Returns where each list lies, the bytes they take, the
 * element count (saturated) and the shape of the values tensor.
 */
function readOffsetLists(
  descriptor: TruRagged,
  data: Uint8Array,
  start: number,
  length: number,
): { lists: Array<{ at: number; entries: number }>; position: number; elements: bigint; valuesShape: number[] } {
  const view = new DataView(data.buffer, data.byteOffset + start, length);
  const lists: Array<{ at: number; entries: number }> = [];
  let position = 0;
  let count = 1n;
  let valuesFirst = 0;
  let lastRagged = -1;
  descriptor.sizes.forEach((size, dimension) => {
    if (size !== RAGGED) {
      count = saturate(count * BigInt(size as number));
      return;
    }
    // 3. The offsets of this dimension: their count, then entry by entry.
    const needed = saturate(count + 1n);
    const fit = BigInt(Math.floor((length - position) / 4));
    if (needed > fit)
      throw new Error(
        `${descriptor.toString()} needs ${needed} offsets for dimension ${dimension}; ${fit} fit in the rest of the content.`,
      );
    const entries = Number(needed);
    const at = position;
    const last = checkOffsets(dimension, (entry) => view.getUint32(at + entry * 4, true), entries);
    lists.push({ at, entries });
    position += entries * 4;
    count = BigInt(last);
    valuesFirst = last;
    lastRagged = dimension;
  });

  return {
    lists,
    position,
    elements: count,
    valuesShape: [valuesFirst, ...(descriptor.sizes.slice(lastRagged + 1) as number[])],
  };
}

/**
 * Reads the content of a TDU as a ragged head (docs/tensor-ragged.md, "Heads"): a fixed ragged
 * descriptor whose content is its offsets and nothing else, valid by rules 1 to 3, and whose
 * element count is above 0. Returns the offsets, copied, and the shape of the values tensor; or
 * `null` when the content is not a head, which the value parser then reads or refuses.
 *
 * @internal
 */
export function readRaggedHead(
  descriptor: TruRagged,
  data: Uint8Array,
  start: number,
  length: number,
): { offsets: Uint32Array[]; valuesShape: number[] } | null {
  if (!descriptor.isFixed) return null;
  let read: ReturnType<typeof readOffsetLists>;
  try {
    read = readOffsetLists(descriptor, data, start, length);
  } catch {
    return null;
  }
  if (read.position !== length || read.elements === 0n) return null;
  const view = new DataView(data.buffer, data.byteOffset + start, length);
  const offsets = read.lists.map(({ at, entries }) =>
    Uint32Array.from({ length: entries }, (_, entry) => view.getUint32(at + entry * 4, true)),
  );
  return { offsets, valuesShape: read.valuesShape };
}

/**
 * Builds a ragged value from content laid out as it travels (offsets, then elements), copying it
 * once into a buffer laid out for alignment: the offsets at byte 0 and the elements at the first
 * multiple of 8 at or after them, so a `Float64Array` or `BigInt64Array` can view them whatever
 * the number of offsets. The padding exists only in memory.
 */
function fromContent(
  descriptor: TruRagged,
  data: Uint8Array,
  start: number,
  length: number,
  allocation?: (size: number) => void,
): RaggedTensor {
  const layout = readLayout(descriptor, data, start, length, allocation);
  const elementsAt = alignTo8(layout.offsetBytes);
  const elementBytes = length - layout.offsetBytes;
  const buffer = new ArrayBuffer(elementsAt + elementBytes);
  const bytes = new Uint8Array(buffer);
  bytes.set(data.subarray(start, start + layout.offsetBytes), 0);
  bytes.set(data.subarray(start + layout.offsetBytes, start + length), elementsAt);
  if (!littleEndianHost)
    for (let at = 0; at < layout.offsetBytes; at += 4) bytes.subarray(at, at + 4).reverse();

  const offsets = layout.lists.map((list) => new Uint32Array(buffer, list.at, list.entries));
  const values = tensorOverWireElements(
    descriptor.element.identifier,
    layout.valuesShape,
    buffer,
    elementsAt,
    layout.elements,
  );
  return RaggedTensor[trusted](descriptor, offsets, values);
}

/**
 * Decodes the content of a ragged TDU (`DataDeserializer`'s ragged parser): the checks of
 * "Validation of a value" in their order, `allocation` being rule 2.
 *
 * @internal
 */
export function parseRaggedContent(
  descriptor: TruRagged,
  data: Uint8Array,
  start: number,
  length: number,
  allocation: (size: number) => void,
): RaggedTensor {
  return fromContent(descriptor, data, start, length, allocation);
}

/**
 * Checks offset lists against a fixed descriptor by the counting rule of "Value" and rule 3 of
 * "Validation of a value": one list per ragged dimension, each of the count before it plus one
 * entries, starting at 0, never decreasing, at most `0xFFFFFFFE`. Returns the lists as
 * `Uint32Array`s and the shape of the values tensor.
 */
function checkParts(
  descriptor: TruRagged,
  offsets: ReadonlyArray<Uint32Array | readonly number[]>,
): { lists: Uint32Array[]; valuesShape: number[] } {
  const raggedDimensions = descriptor.raggedDimensions;
  if (offsets.length !== raggedDimensions.length)
    throw new RangeError(
      `${descriptor.toString()} has ${raggedDimensions.length} ragged dimensions; ${offsets.length} offset lists are given.`,
    );
  const lists = offsets.map((list) => {
    if (list instanceof Uint32Array) return list;
    for (const entry of list)
      if (!Number.isInteger(entry) || entry < 0 || entry > 0xffff_ffff)
        throw new RangeError(`The offset ${String(entry)} is not an unsigned 32-bit integer.`);
    return Uint32Array.from(list);
  });

  let count = 1;
  let next = 0;
  let lastRagged = 0;
  descriptor.sizes.forEach((size, dimension) => {
    if (size !== RAGGED) {
      count *= size as number;
      return;
    }
    const list = lists[next++];
    if (list.length !== count + 1)
      throw new RangeError(
        `${descriptor.toString()} needs ${count + 1} offsets for dimension ${dimension}; ${list.length} are given.`,
      );
    try {
      count = checkOffsets(dimension, (entry) => list[entry], list.length);
    } catch (error) {
      throw new RangeError((error as Error).message);
    }
    lastRagged = dimension;
  });

  const last = lists[lists.length - 1];
  return { lists, valuesShape: [last[last.length - 1], ...(descriptor.sizes.slice(lastRagged + 1) as number[])] };
}

/**
 * The run of the values tensor's first dimension that rows `first` to `first + count` of
 * dimension 0 take, whatever the nesting (docs/tensor-ragged.md, "Region updates and region
 * writes"), and the offsets of those rows rebased to 0. The rows must exist.
 *
 * @internal
 */
export function raggedRowRun(
  shape: readonly RaggedDimension[],
  offsets: readonly Uint32Array[],
  first: number,
  count: number,
): { start: number; end: number; offsets: Uint32Array[] } {
  let start = first;
  let end = first + count;
  const rebased: Uint32Array[] = [];
  let next = 0;
  for (let dimension = 1; dimension < shape.length; dimension++) {
    const size = shape[dimension];
    if (size === RAGGED) {
      const list = offsets[next++];
      const base = list[start];
      rebased.push(Uint32Array.from(list.subarray(start, end + 1), (offset) => offset - base));
      start = list[start];
      end = list[end];
      if (next === offsets.length) break;
    } else {
      start *= size;
      end *= size;
    }
  }
  return { start, end, offsets: rebased };
}

/**
 * The refusal of a ragged value as the `Value` of a region (`PropertyRegionModified`,
 * `SetPropertyRegion`, the reply to `GetPropertyRegion` or `GetLeaseRegion`), pinned by
 * docs/tensor-ragged.md ("Heads"): ``The value of a region is a tensor, not Ragged<Int32>[2,~].``
 */
export function raggedRegionValueMessage(value: RaggedTensor): string {
  return `The value of a region is a tensor, not ${value.toString()}.`;
}

/**
 * The ragged value of a head whose values tensor has been read: the head's descriptor and
 * offsets over `values`, which has the values tensor's shape (a load made it from the head).
 *
 * @throws RangeError when `values` is not the values tensor the offsets give
 * @internal
 */
export function raggedOfHead(descriptor: TruRagged, offsets: readonly Uint32Array[], values: Tensor): RaggedTensor {
  const valuesShape = raggedRowRun(descriptor.sizes as RaggedDimension[], offsets, 0, descriptor.sizes[0] as number);
  const expected = [valuesShape.end, ...valuesTail(descriptor)];
  if (
    values.element !== descriptor.element.identifier ||
    values.shape.length !== expected.length ||
    values.shape.some((size, i) => size !== expected[i])
  )
    throw new RangeError(`${descriptor.toString()} with these offsets has no values ${values.toString()}.`);
  return RaggedTensor[trusted](descriptor, offsets as Uint32Array[], values);
}

/** The sizes of the values tensor after its first: those after the last ragged dimension. */
function valuesTail(descriptor: TruRagged): number[] {
  const sizes = descriptor.sizes as RaggedDimension[];
  return sizes.slice(sizes.lastIndexOf(RAGGED) + 1) as number[];
}

/**
 * The region of the values tensor that rows `first` to `first + count` of dimension 0 take
 * (docs/tensor-ragged.md, "Region updates and region writes"): `offset` and `size` have the
 * rank of the values tensor, whose sizes after the first are those after the last ragged
 * dimension. The rows must exist.
 *
 * @internal
 */
export function raggedRowsRegion(
  shape: readonly RaggedDimension[],
  offsets: readonly Uint32Array[],
  first: number,
  count: number,
): { offset: number[]; size: number[]; offsets: Uint32Array[] } {
  const run = raggedRowRun(shape, offsets, first, count);
  const tail = shape.slice(shape.lastIndexOf(RAGGED) + 1) as number[];
  return {
    offset: [run.start, ...tail.map(() => 0)],
    size: [run.end - run.start, ...tail],
    offsets: run.offsets,
  };
}

/**
 * The first list of `given` whose length differs from `held`, outermost ragged dimension first
 * and in row-major order (docs/tensor-ragged.md, `SetRows`): the position of the item as rule
 * 2r writes it, index 0 being the first row given, and the two lengths; `null` when every
 * length is the same. Both have the shape `shape` and offsets rebased to 0.
 *
 * @internal
 */
export function raggedLengthMismatch(
  shape: readonly RaggedDimension[],
  held: readonly Uint32Array[],
  given: readonly Uint32Array[],
): { path: number[]; given: number; held: number } | null {
  // The positions of the items at the depth reached, in row-major order.
  let paths: number[][] = Array.from({ length: shape[0] as number }, (_, row) => [row]);
  let next = 0;
  for (let dimension = 1; dimension < shape.length && next < held.length; dimension++) {
    const size = shape[dimension];
    if (size !== RAGGED) {
      paths = paths.flatMap((path) => Array.from({ length: size }, (_, i) => [...path, i]));
      continue;
    }
    const mine = held[next];
    const theirs = given[next++];
    const inner: number[][] = [];
    for (let item = 0; item < paths.length; item++) {
      const want = mine[item + 1] - mine[item];
      const have = theirs[item + 1] - theirs[item];
      if (want !== have) return { path: paths[item], given: have, held: want };
      for (let i = 0; i < want; i++) inner.push([...paths[item], i]);
    }
    paths = inner;
  }
  return null;
}

/** Marks the internal factory that skips the checks a parser has already made. */
const trusted: unique symbol = Symbol("trusted");

const NOT_A_STORED_RAGGED_TENSOR = "The bytes are not a stored ragged tensor.";

/** How a value that is not what was expected reads in an error message. */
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

function isList(value: unknown): value is ArrayLike<unknown> {
  return Array.isArray(value) || (ArrayBuffer.isView(value) && !(value instanceof DataView));
}

/**
 * A list refused by rule 2r of docs/tensor-ragged.md ("Casting"). The message is the reason
 * alone, the same in every library: ``item [1] is not a list``. The start of the sentence is the
 * caller's, as `castToDeclared` writes it.
 */
export class RaggedListError extends TypeError {
  constructor(reason: string) {
    super(reason);
    this.name = "RaggedListError";
  }
}

/** The position of an item as rule 2r writes it: its indices, outermost first, `[1,0]`. */
const position = (path: readonly number[]): string => `[${path.join(",")}]`;

/**
 * Builds the ragged value of `declared` from a list (rule 2r, docs/tensor-ragged.md "Casting"):
 * the list nests to the declared rank; at each depth an item is a list, or a tensor that holds
 * the remaining dimensions when none of them after its first is ragged. A dimension the
 * declaration marks ragged may vary, any other is the same for every item; a free uniform size
 * comes from the first item, in row-major order, that has an entry at that depth.
 */
function raggedFromList(declared: TruRagged, list: unknown): RaggedTensor {
  if (declared.rank === null)
    throw new RaggedListError(`${declared.toString()} has no declared rank for a list to nest to`);
  const rank = declared.rank;
  const element = declared.element.identifier;
  const elementName = TruIdentifier[element];
  const sizes = declared.sizes;
  // The size of each uniform dimension: declared, or taken from the first item; dimension 0 is the list's.
  const resolved: Array<number | null> = sizes.map((size) => (typeof size === "number" ? size : null));
  const offsets: number[][] = sizes.map(() => [0]);
  const scratch = elementWriter(element, 1);
  // The elements in row-major order: numbers one by one, tensors as blocks.
  const parts: Array<{ readonly number: unknown } | { readonly tensor: Tensor }> = [];
  let count = 0;

  /** Records that the item at `path` has `length` entries of `dimension`. */
  const entriesOf = (path: readonly number[], dimension: number, length: number): void => {
    if (dimension === 0) resolved[0] = length;
    else if (sizes[dimension] === RAGGED) {
      const list = offsets[dimension];
      list.push(list[list.length - 1] + length);
    } else if (resolved[dimension] === null) resolved[dimension] = length;
    else if (resolved[dimension] !== length)
      throw new RaggedListError(
        `item ${position(path)} has ${length} entries where dimension ${dimension} is ${resolved[dimension]}`,
      );
  };

  /** The remaining dimensions from `dimension` as a tensor, `*` for the first and for a free one. */
  const needed = (dimension: number): string =>
    `Tensor<${elementName}>[${["*", ...sizes.slice(dimension + 1).map((size) => (size === null ? "*" : String(size)))].join(",")}]`;

  const tensorItem = (tensor: Tensor, path: readonly number[], dimension: number): void => {
    const rest = sizes.slice(dimension + 1);
    if (rest.includes(RAGGED)) throw new RaggedListError(`item ${position(path)} is not a list`);
    if (
      tensor.element !== element ||
      tensor.rank !== rank - dimension ||
      rest.some((size, i) => typeof size === "number" && tensor.shape[i + 1] !== size)
    )
      throw new RaggedListError(`item ${position(path)} is ${tensor.toString()} where ${needed(dimension)} is needed`);
    entriesOf(path, dimension, tensor.shape[0]);
    // A free size after the first is given by the tensor when it has an entry at that depth.
    let before = tensor.shape[0];
    for (let j = dimension + 1; j < rank; j++) {
      const size = tensor.shape[j - dimension];
      if (before > 0 && sizes[j] === null) {
        const inner = [...path, ...new Array<number>(j - dimension).fill(0)];
        if (resolved[j] === null) resolved[j] = size;
        else if (resolved[j] !== size)
          throw new RaggedListError(
            `item ${position(inner)} has ${size} entries where dimension ${j} is ${resolved[j]}`,
          );
      }
      before *= size;
    }
    parts.push({ tensor });
    count += tensor.data.length;
  };

  const visit = (node: unknown, path: number[], dimension: number): void => {
    if (node === null || node === undefined) throw new RaggedListError(`item ${position(path)} is null`);
    if (dimension === rank) {
      try {
        if (isList(node)) throw new TypeError("a list");
        scratch.set(0, node);
      } catch {
        throw new RaggedListError(`item ${position(path)} does not convert to ${elementName}`);
      }
      parts.push({ number: node });
      count++;
      return;
    }
    if (node instanceof Tensor && dimension > 0) {
      tensorItem(node, path, dimension);
      return;
    }
    // A typed array is a list of numbers only when it holds the element type, as rule 2 of
    // docs/tensor-type.md takes one: raw data and the arrays of other types are never converted.
    // Its elements are taken as they are, as the elements of a rank-1 tensor.
    if (ArrayBuffer.isView(node) && !(node instanceof DataView)) {
      if (!holdsElement(node, element))
        throw new RaggedListError(`item ${position(path)} does not convert to ${elementName}`);
      if (dimension === rank - 1) {
        let row: Tensor;
        try {
          row = new Tensor(element, [(node as TensorData).length], node as TensorData);
        } catch {
          throw new RaggedListError(`item ${position(path)} does not convert to ${elementName}`);
        }
        tensorItem(row, path, dimension);
        return;
      }
    }
    if (!isList(node)) throw new RaggedListError(`item ${position(path)} is not a list`);
    entriesOf(path, dimension, node.length);
    for (let i = 0; i < node.length; i++) visit(node[i], [...path, i], dimension + 1);
  };
  visit(list, [], 0);

  for (let dimension = 1; dimension < rank; dimension++)
    if (sizes[dimension] === null && resolved[dimension] === null)
      throw new RaggedListError(`dimension ${dimension} has no item to take its size from`);

  const writer = elementWriter(element, count);
  const target = new Uint8Array(writer.data.buffer, writer.data.byteOffset, writer.data.byteLength);
  const width = tensorElementSize(element);
  let at = 0;
  for (const part of parts) {
    if ("number" in part) writer.set(at++, part.number);
    else {
      const from =
        element === TruIdentifier.Bool
          ? part.tensor.toBytes()
          : new Uint8Array(part.tensor.data.buffer, part.tensor.data.byteOffset, part.tensor.data.byteLength);
      target.set(from, at * width);
      at += part.tensor.data.length;
    }
  }

  const shape: RaggedDimension[] = sizes.map((size, dimension) =>
    size === RAGGED ? RAGGED : (resolved[dimension] as number),
  );
  const raggedDimensions = declared.raggedDimensions;
  const last = raggedDimensions[raggedDimensions.length - 1];
  const lastOffsets = offsets[last];
  const valuesShape = [lastOffsets[lastOffsets.length - 1], ...(shape.slice(last + 1) as number[])];
  for (const dimension of raggedDimensions)
    for (const offset of offsets[dimension])
      if (offset > LARGEST_OFFSET)
        throw new RaggedListError(`dimension ${dimension} has more than ${LARGEST_OFFSET} entries`);
  return new RaggedTensor(
    element,
    shape,
    raggedDimensions.map((dimension) => Uint32Array.from(offsets[dimension])),
    new Tensor(element, valuesShape, writer.data),
  );
}

/** Reads the object form of the JSON: `{ dtype, shape, offsets, data }`. */
function raggedFromJsonObject(json: { readonly [member: string]: unknown }, declared: TruRagged | undefined): RaggedTensor {
  for (const member of ["dtype", "shape", "offsets", "data"])
    if (json[member] === undefined)
      throw new TypeError(
        member === "offsets"
          ? 'Ragged tensor JSON has no "offsets" member; an object without offsets is a tensor.'
          : `Ragged tensor JSON has no "${member}" member.`,
      );
  const { dtype, shape, offsets, data } = json;

  if (typeof dtype !== "string")
    throw new TypeError(`Ragged tensor JSON "dtype" must be a string; received ${describeJson(dtype)}.`);
  const element = tensorElementOfDtype(dtype);
  if (element === undefined) throw new RangeError(`Ragged tensor JSON has the unknown dtype ${JSON.stringify(dtype)}.`);
  if (declared !== undefined && declared.element.identifier !== element)
    throw new TypeError(
      `Ragged tensor JSON has dtype "${dtype}" where "${tensorDtypeName(declared.element)}" is declared; ` +
        "element types are never converted.",
    );

  if (!Array.isArray(shape))
    throw new TypeError(`Ragged tensor JSON "shape" must be an array of sizes; received ${describeJson(shape)}.`);
  const sizes: RaggedDimension[] = [];
  for (const size of shape as unknown[]) {
    if (size === null) sizes.push(RAGGED);
    else if (typeof size === "number" && Number.isInteger(size) && size >= 0 && size < TruRagged.raggedSize)
      sizes.push(size);
    else
      throw new RangeError(
        `Ragged tensor JSON "shape" has the size ${describeJson(size)}; a size is null for a ragged dimension ` +
          `or an integer from 0 to ${TruRagged.raggedSize - 1}.`,
      );
  }
  // The rank and the structure, with the messages of the descriptor.
  const descriptor = new TruRagged(element, false, sizes);

  if (!Array.isArray(offsets) || offsets.some((list) => !Array.isArray(list)))
    throw new TypeError(`Ragged tensor JSON "offsets" must be an array of arrays of integers.`);
  const raggedCount = descriptor.raggedDimensions.length;
  if (offsets.length !== raggedCount)
    throw new RangeError(
      `Ragged tensor JSON has ${offsets.length} offset lists; ${descriptor.toString()} has ${raggedCount} ragged dimensions.`,
    );
  const lists = (offsets as unknown[][]).map((list, index) =>
    Uint32Array.from(list, (entry, at) => {
      if (typeof entry !== "number" || !Number.isInteger(entry) || entry < 0 || entry > LARGEST_OFFSET)
        throw new RangeError(
          `Ragged tensor JSON offset ${at} of list ${index} is ${describeJson(entry)}; an offset is an integer from 0 to ${LARGEST_OFFSET}.`,
        );
      return entry;
    }),
  );

  if (typeof data !== "string")
    throw new TypeError(`Ragged tensor JSON "data" must be a base64 string; received ${describeJson(data)}.`);
  let bytes: Uint8Array;
  try {
    bytes = fromBase64(data);
  } catch (error) {
    throw new RangeError(`Ragged tensor JSON "data": ${(error as Error).message}`);
  }
  return RaggedTensor.fromBytes(element, sizes, lists, bytes);
}

/**
 * A ragged tensor (docs/tensor-ragged.md): a batch of rows of different length as one value. Its
 * shape has a size for each uniform dimension and {@link RAGGED} (`"~"`) for each ragged one;
 * dimension 0, the row count, is never ragged. The elements of all rows are concatenated in
 * row-major order in {@link values}, the **values tensor**, whose first size is the number of
 * items at the last ragged dimension and whose other sizes are the dimensions after it. Each
 * ragged dimension `d` has an offset list: item `i` of the dimension before it holds the entries
 * `offsets[i]` to `offsets[i + 1]` of `d`. This is the layout of Arrow's list arrays,
 * TensorFlow's `RaggedTensor` and `torch.nested` (jagged).
 *
 * On the wire it is a `Typed` TDU whose descriptor is its {@link TruRagged}, followed by the
 * offsets of each ragged dimension, outermost first, and then the elements, little-endian with no
 * padding. A received value holds its offsets and elements in one buffer, the elements at a
 * multiple of 8.
 */
export class RaggedTensor {
  /** Element type: one of the tensor element types. */
  readonly element: TruIdentifier;
  /** The shape: a size per uniform dimension, {@link RAGGED} per ragged one. */
  readonly shape: readonly RaggedDimension[];
  /** One offset list per ragged dimension, outermost first. Not copied by the constructor. */
  readonly offsets: readonly Uint32Array[];
  /** The elements as a tensor: its first size is the item count at the last ragged dimension. */
  readonly values: Tensor;

  /**
   * @param element the element type, as an identifier or a descriptor such as `t.i32`
   * @param shape 2 to 8 sizes, {@link RAGGED} for a ragged dimension, never at dimension 0
   * @param offsets one list per ragged dimension, outermost first, each starting at 0 and never
   *   decreasing; a `number[]` is copied into a `Uint32Array`
   * @param values the elements, of the shape the offsets give
   * @throws RangeError when the parts do not make a ragged tensor
   */
  constructor(
    element: TruIdentifier | Tru,
    shape: readonly RaggedDimension[],
    offsets: ReadonlyArray<Uint32Array | readonly number[]>,
    values: Tensor,
  ) {
    const descriptor = new TruRagged(element, false, shape);
    if (!descriptor.isFixed) throw new RangeError("The shape of a ragged tensor value cannot have a free size.");
    const { lists, valuesShape } = checkParts(descriptor, offsets);
    if (!(values instanceof Tensor))
      throw new TypeError("The values of a ragged tensor are a tensor.");
    const expected = `Tensor<${TruIdentifier[descriptor.element.identifier]}>[${valuesShape.join(",")}]`;
    if (values.toString() !== expected)
      throw new RangeError(
        `${descriptor.toString()} with these offsets has the values ${expected}; received ${values.toString()}.`,
      );

    this.element = descriptor.element.identifier;
    this.shape = [...shape];
    this.offsets = lists;
    this.values = values;
  }

  /** @internal A value whose parts a parser has checked already. */
  static [trusted](descriptor: TruRagged, offsets: Uint32Array[], values: Tensor): RaggedTensor {
    const value = Object.create(RaggedTensor.prototype) as {
      element: TruIdentifier;
      shape: readonly RaggedDimension[];
      offsets: readonly Uint32Array[];
      values: Tensor;
    };
    value.element = descriptor.element.identifier;
    value.shape = descriptor.sizes as RaggedDimension[];
    value.offsets = offsets;
    value.values = values;
    return value as unknown as RaggedTensor;
  }

  /** Number of dimensions. */
  get rank(): number {
    return this.shape.length;
  }

  /** Number of rows: the size of dimension 0. */
  get rowCount(): number {
    return this.shape[0] as number;
  }

  /** Bytes per element. */
  get elementSize(): number {
    return tensorElementSize(this.element);
  }

  /** The descriptor of this value: its element type and its shape, every size fixed or ragged. */
  get descriptor(): TruRagged {
    return new TruRagged(this.element, false, this.shape);
  }

  /** Bytes of the offsets as they travel: 4 per entry, every list together. */
  get offsetBytes(): number {
    let entries = 0;
    for (const list of this.offsets) entries += list.length;
    return entries * 4;
  }

  /** The content length of the value as it travels: its offset bytes and its element bytes. */
  get contentLength(): number {
    return this.offsetBytes + this.values.data.byteLength;
  }

  /**
   * The content as it travels (docs/tensor-ragged.md, "Value"): every offset list, outermost
   * first, then the elements, little-endian with no padding.
   */
  contentBytes(): Uint8Array {
    const offsetBytes = this.offsetBytes;
    const elements = this.values.toBytes();
    const out = new Uint8Array(offsetBytes + elements.length);
    const view = new DataView(out.buffer);
    let at = 0;
    for (const list of this.offsets)
      for (let i = 0; i < list.length; i++, at += 4) view.setUint32(at, list[i], true);
    out.set(elements, offsetBytes);
    return out;
  }

  /** `Ragged<Int32>[2,~]`: the element type and the shape, as the descriptor prints them. */
  toString(): string {
    return this.descriptor.toString();
  }

  /**
   * How a region message names the value: `Ragged<Int32>[2,~] with values Tensor<Int32>[4]`
   * (docs/tensor-ragged.md, "Region requests and notifications").
   */
  describeWithValues(): string {
    return `${this.toString()} with values ${this.values.toString()}`;
  }

  /**
   * The same rows over other elements: a value with these offsets whose values tensor is
   * `values`, which has the shape and the element type of {@link values}. Nothing is copied; a
   * region update makes a new object this way, so that code comparing references sees a change.
   *
   * @throws RangeError when `values` is not of the values tensor's element type and shape
   */
  withValues(values: Tensor): RaggedTensor {
    if (!(values instanceof Tensor) || values.toString() !== this.values.toString())
      throw new RangeError(`${this.describeWithValues()} cannot take the values ${String(values)}.`);
    return RaggedTensor[trusted](this.descriptor, this.offsets as Uint32Array[], values);
  }

  /** A copy of the whole value, offsets and elements, that shares nothing with this one. */
  copy(): RaggedTensor {
    const values = this.values.copyRegion(new Array<number>(this.values.rank).fill(0), this.values.shape);
    return RaggedTensor[trusted](
      this.descriptor,
      this.offsets.map((list) => list.slice()),
      values,
    );
  }

  /** The values tensor's range of rows `first` to `first + count` of dimension 0, and the offsets they have. */
  private runOf(first: number, count: number): { start: number; end: number; offsets: Uint32Array[] } {
    const rows = this.rowCount;
    if (!Number.isInteger(first) || !Number.isInteger(count) || first < 0 || count < 0 || first + count > rows)
      throw new RangeError(`${this.toString()} has ${rows} rows; there are no ${count} rows from row ${first}.`);
    return raggedRowRun(this.shape, this.offsets, first, count);
  }

  /**
   * The rows `first` to `first + count` as a ragged value of their own, with the offsets rebased
   * to 0 and the elements copied. The rows of dimension 0 are one contiguous run of the values
   * tensor, whatever the nesting.
   *
   * @throws RangeError when the value has no such rows
   */
  rows(first: number, count: number): RaggedTensor {
    const run = this.runOf(first, count);
    const valuesShape = this.values.shape;
    const offset = valuesShape.map((_, i) => (i === 0 ? run.start : 0));
    const size = valuesShape.map((extent, i) => (i === 0 ? run.end - run.start : extent));
    return new RaggedTensor(
      this.element,
      [count, ...this.shape.slice(1)],
      run.offsets,
      this.values.copyRegion(offset, size),
    );
  }

  /**
   * Copy a region of the values tensor (docs/tensor-ragged.md, "Region requests and
   * notifications"): `offset` and `size` have the rank of the values tensor. A region never
   * changes the offsets.
   *
   * @throws RangeError when the values tensor has no such region
   */
  copyRegion(offset: readonly number[], size: readonly number[]): Tensor {
    if (!regionFits(this.values.shape, offset, size))
      throw new RangeError(`${this.toString()} with values ${this.values.toString()} ${describeMissingRegion(offset, size)}.`);
    return this.values.copyRegion(offset, size);
  }

  /**
   * Assign a region of the values tensor in place. The region has the element type and the rank
   * of the values tensor and lies inside it; the offsets never change.
   *
   * @throws TypeError when the element types differ
   * @throws RangeError when the values tensor has no such region
   */
  assignRegion(region: TensorRegion): void {
    const elements = region?.value;
    if (!(elements instanceof Tensor)) throw new TypeError("A region needs the tensor of its elements.");
    if (elements.element !== this.element)
      throw new TypeError(
        `${this.toString()} with values ${this.values.toString()} cannot take a region of ${TruIdentifier[elements.element]}: ` +
          "the element type of a tensor is never converted.",
      );
    if (!regionFits(this.values.shape, region.offset, elements.shape))
      throw new RangeError(
        `${this.toString()} with values ${this.values.toString()} ${describeMissingRegion(region.offset, elements.shape)}.`,
      );
    this.values.assignRegion(region);
  }

  /**
   * The value as one binary value: its descriptor, its offsets and its elements, the bytes a
   * connection sends for it (docs/tensor-ragged.md, "Stored form"). {@link RaggedTensor.parse}
   * reads it back.
   */
  compose(): Uint8Array {
    const content = this.contentBytes();
    return new Tdu(TduIdentifier.Typed, content, content.length, this.descriptor).composed;
  }

  /**
   * Read a ragged tensor from the bytes {@link compose} gives: exactly one ragged value with a
   * fixed descriptor that fills the array. Anything else is refused.
   *
   * @throws Error `The bytes are not a stored ragged tensor.`
   */
  static parse(bytes: Uint8Array): RaggedTensor {
    try {
      if (bytes.length > 0) {
        // A limit of 0 is no limit on the length the bytes declare.
        const tdu = ParsedTdu.parseSync(bytes, 0, bytes.length, null, 0);
        const descriptor = tdu.metadata;
        if (
          tdu.tduClass === TduClass.Typed &&
          tdu.identifier === TduIdentifier.Typed &&
          descriptor instanceof TruRagged &&
          descriptor.isFixed &&
          tdu.totalLength === bytes.length
        )
          return fromContent(descriptor, bytes, tdu.payloadOffset, tdu.payloadLength);
      }
    } catch (cause) {
      throw new Error(NOT_A_STORED_RAGGED_TENSOR, { cause });
    }
    throw new Error(NOT_A_STORED_RAGGED_TENSOR);
  }

  /**
   * A ragged tensor from its offsets and its elements as they travel (little-endian, row-major).
   * The elements are copied once, into a buffer of their own that the values tensor views.
   *
   * @throws RangeError when the parts do not make a ragged tensor
   */
  static fromBytes(
    element: TruIdentifier | Tru,
    shape: readonly RaggedDimension[],
    offsets: ReadonlyArray<Uint32Array | readonly number[]>,
    elements: Uint8Array,
  ): RaggedTensor {
    const descriptor = new TruRagged(element, false, shape);
    if (!descriptor.isFixed) throw new RangeError("The shape of a ragged tensor value cannot have a free size.");
    const { lists, valuesShape } = checkParts(descriptor, offsets);
    const count = valuesShape.reduce((product, size) => product * size, 1);
    const width = tensorElementSize(descriptor.element.identifier);
    if (elements.length !== count * width)
      throw new RangeError(
        `${descriptor.toString()} with these offsets has ${count} elements, ${count * width} bytes; ${elements.length} are given.`,
      );
    // The content as it travels, copied once into the aligned layout of a received value.
    let entries = 0;
    for (const list of lists) entries += list.length;
    const content = new Uint8Array(entries * 4 + elements.length);
    const view = new DataView(content.buffer);
    let at = 0;
    for (const list of lists)
      for (let i = 0; i < list.length; i++, at += 4) view.setUint32(at, list[i], true);
    content.set(elements, at);
    return fromContent(descriptor, content, 0, content.length);
  }

  /**
   * The ragged value of `declared` that a list stands for (rule 2r of docs/tensor-ragged.md,
   * "Casting"): nested lists of numbers, or lists whose items are tensors of the remaining
   * dimensions, to the declared rank. `[[101, 7592, 102], [101, 102]]` for `Ragged<Int32>[*,~]`
   * is `Ragged<Int32>[2,~]` with the offsets `0 3 5`. Numbers convert by the scalar rules of the
   * element type. Dimension 0 is the length of the list; whether the declaration accepts the
   * result is the caller's check.
   *
   * @throws RaggedListError whose message is the reason of rule 2r: ``item [1] is not a list``
   */
  static fromList(declared: TruRagged, list: unknown): RaggedTensor {
    return raggedFromList(declared, list);
  }

  /**
   * The JSON form (docs/tensor-ragged.md, "JSON"), with the members in the order `dtype`,
   * `shape`, `offsets`, `data`, so `JSON.stringify(ragged)` is the canonical string:
   *
   * ```json
   * {"dtype":"int32","shape":[2,null],"offsets":[[0,3,4]],"data":"AQAAAAIAAAADAAAABAAAAA=="}
   * ```
   */
  toJSON(): RaggedTensorJson {
    return {
      dtype: tensorDtypeName(this.element),
      shape: this.shape.map((size) => (size === RAGGED ? null : size)),
      offsets: this.offsets.map((list) => Array.from(list)),
      data: toBase64(this.values.toBytes()),
    };
  }

  /**
   * Read a ragged tensor from parsed JSON, in either of two forms:
   *
   * - the object {@link toJSON} writes, its members in any order and others ignored. It is
   *   refused for what the binary form refuses (a rank outside 2 to 8, dimension 0 ragged, no
   *   ragged dimension, offsets that do not start at 0, decrease or have the wrong count, data of
   *   the wrong length), a missing member (an object without `offsets` is a tensor), a `dtype`
   *   other than the declared element, and an offset that is not an integer from 0 to
   *   4294967294;
   * - nested arrays, read against `declared`, which must have a known rank: the structure of
   *   rule 2r, a dimension marked ragged varying in length and every other rectangular.
   *
   * With `declared`, the value read must be one the declaration accepts.
   *
   * @throws TypeError or RangeError saying why the JSON is not a ragged tensor
   */
  static fromJSON(value: unknown, declared?: TruRagged): RaggedTensor {
    if (declared !== undefined && !(declared instanceof TruRagged))
      throw new TypeError(`${String(declared)} is not a ragged tensor type.`);
    let ragged: RaggedTensor;
    if (typeof value === "object" && value !== null && !Array.isArray(value))
      ragged = raggedFromJsonObject(value as { readonly [member: string]: unknown }, declared);
    else {
      if (declared === undefined || declared.rank === null)
        throw new TypeError(
          "Nested arrays are read as a ragged tensor only against a declared ragged type with a known rank, " +
            'which says which dimensions are ragged; or use the object form { "dtype", "shape", "offsets", "data" }.',
        );
      try {
        ragged = raggedFromList(declared, value);
      } catch (error) {
        throw new TypeError(`The nested arrays are not ${declared.toString()}: ${(error as Error).message}.`);
      }
    }
    if (declared !== undefined && !declared.accepts(ragged.descriptor)) {
      const text = declared.toString();
      throw new TypeError(
        `${ragged.toString()} is not ${declared.nullable ? text.slice(0, -1) : text}.`,
      );
    }
    return ragged;
  }
}
