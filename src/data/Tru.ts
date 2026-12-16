import { TruIdentifier } from "./TruIdentifier.js";
import { isComputingTypeDefSignature, name64 } from "./typeDefSignature.js";
import { merge } from "./DC.js";
import * as DC from "./DC.js";
import { registerTruParser, registerTruParserAsync } from "./ParsedTdu.js";
import type { ComposableTru } from "./Tdu.js";
import type { ITypeDef } from "./types/ITypeDef.js";
import { ensureTypeMetadataDepth } from "./ParserGuard.js";
import { LocalTypeDef } from "../resource/typedef.js";
import {
  isWellKnownTypeDefId,
  resolveWellKnownTypeDef,
  wellKnownRemoteReferenceError,
} from "./wellKnown.js";

export interface RemoteTypeDefResolver {
  (
  id: bigint,
  requestSequence: readonly bigint[] | null,
  ): ITypeDef | PromiseLike<ITypeDef>;

  /** Resolve a peer-owned resource reference while decoding an async value. */
  resolveRemoteResource?: (
    id: number,
    requestSequence: readonly bigint[] | null,
  ) => unknown | PromiseLike<unknown>;

  /** Resolve a resource owned by the local Warehouse. */
  resolveLocalResource?: (id: number) => unknown | PromiseLike<unknown>;

  /** Resolve a resource link through the active connection/Warehouse. */
  resolveResourceLink?: (link: string) => unknown | PromiseLike<unknown>;
}

/**
 * Type-Representation Unit (port of C# `Tru`). Describes how a value's type maps
 * onto the wire. Because TypeScript has no runtime reflection, Trus are built
 * explicitly via the `t.*` descriptors (see `descriptors.ts`) rather than from a
 * CLR `Type`.
 *
 * Wire encoding (one header byte): `(nullable ? 0x80 : 0) | identifier`. For
 * composites the identifier's bits 3-5 imply the sub-type count, whose Trus
 * follow inline.
 */
export abstract class Tru implements ComposableTru {
  identifier: TruIdentifier;
  nullable: boolean;

  protected constructor(identifier: TruIdentifier, nullable: boolean) {
    this.identifier = identifier;
    this.nullable = nullable;
  }

  abstract compose(connection?: unknown): Uint8Array;
  abstract match(other: Tru): boolean;
  abstract toNullable(): Tru;

  protected get headerByte(): number {
    return ((this.nullable ? 0x80 : 0) | this.identifier) & 0xff;
  }

  /** Parse a Tru at `offset`; returns the Tru and the number of bytes consumed. */
  static parseSync(
    data: Uint8Array,
    offset: number,
    warehouse: unknown = null,
    depth = 1,
  ): { value: Tru; size: number } {
    ensureTypeMetadataDepth(warehouse, depth);
    const start = offset;
    const header = data[offset++];
    const nullable = (header & 0x80) > 0;
    const identifier = (header & 0x7f) as TruIdentifier;

    if ((header & 0x40) > 0) {
      const subsCount = (header >> 3) & 0x7;
      if (subsCount === 0) {
        // TypeDef reference (record/enum/resource): id follows, width by identifier.
        const ref = readTypeDefId(data, offset, identifier);
        // A well-known definition is built in: resolved before the warehouse, never fetched.
        if (!isWellKnownTypeDefId(ref.id) && ref.remote)
          throw new Error("Remote type definitions require a connection (Phase 5).");
        const typeDef = isWellKnownTypeDefId(ref.id)
          ? wellKnownTypeDef(ref)
          : typeDefResolver(warehouse, ref.id);
        return { value: new TruTypeDef(nullable, typeDef), size: 1 + ref.size };
      }

      if (identifier === TruIdentifier.Tensor)
        return parseTensor(data, start, nullable, warehouse, depth);
      if (identifier === TruIdentifier.Ragged)
        return parseRagged(data, start, nullable, warehouse, depth);

      const subTypes: Tru[] = [];
      for (let i = 0; i < subsCount; i++) {
        const pr = Tru.parseSync(data, offset, warehouse, depth + 1);
        subTypes.push(pr.value);
        offset += pr.size;
      }
      return { value: new TruComposite(identifier, nullable, subTypes), size: offset - start };
    }

    rejectTensorOnlyOutsideTensor(identifier);
    return { value: new TruPrimitive(identifier, nullable), size: 1 };
  }

  /** Async parser variant used when remote TypeDef references may need fetching. */
  static async parseAsync(
    data: Uint8Array,
    offset: number,
    warehouse: unknown = null,
    remoteResolver?: RemoteTypeDefResolver,
    requestSequence: readonly bigint[] | null = null,
    depth = 1,
  ): Promise<{ value: Tru; size: number }> {
    ensureTypeMetadataDepth(warehouse, depth);
    const start = offset;
    const header = data[offset++];
    const nullable = (header & 0x80) > 0;
    const identifier = (header & 0x7f) as TruIdentifier;

    if ((header & 0x40) > 0) {
      const subsCount = (header >> 3) & 0x7;
      if (subsCount === 0) {
        const ref = readTypeDefId(data, offset, identifier);
        // A well-known definition is built in: resolved before the warehouse and before any fetch.
        const typeDef = isWellKnownTypeDefId(ref.id)
          ? wellKnownTypeDef(ref)
          : ref.remote
            ? await resolveRemoteTypeDef(remoteResolver, ref.id, requestSequence)
            : typeDefResolver(warehouse, ref.id);
        return { value: new TruTypeDef(nullable, typeDef), size: 1 + ref.size };
      }

      if (identifier === TruIdentifier.Tensor)
        return parseTensor(data, start, nullable, warehouse, depth);
      if (identifier === TruIdentifier.Ragged)
        return parseRagged(data, start, nullable, warehouse, depth);

      const subTypes: Tru[] = [];
      for (let i = 0; i < subsCount; i++) {
        const pr = await Tru.parseAsync(
          data,
          offset,
          warehouse,
          remoteResolver,
          requestSequence,
          depth + 1,
        );
        subTypes.push(pr.value);
        offset += pr.size;
      }
      return { value: new TruComposite(identifier, nullable, subTypes), size: offset - start };
    }

    rejectTensorOnlyOutsideTensor(identifier);
    return { value: new TruPrimitive(identifier, nullable), size: 1 };
  }
}

/** A primitive Tru (single header byte, no sub-types). */
export class TruPrimitive extends Tru {
  constructor(identifier: TruIdentifier, nullable = false) {
    super(identifier, nullable);
  }

  override compose(): Uint8Array {
    // A tensor writes its element byte itself, so this is only reached for a
    // tensor-only element type used as a type of its own, which no parser accepts.
    rejectTensorOnlyOutsideTensor(this.identifier);
    return Uint8Array.of(this.headerByte);
  }

  override match(other: Tru): boolean {
    return other instanceof TruPrimitive && other.identifier === this.identifier;
  }

  override toNullable(): TruPrimitive {
    return new TruPrimitive(this.identifier, true);
  }

  override toString(): string {
    return TruIdentifier[this.identifier] + (this.nullable ? "?" : "");
  }
}

/** A composite Tru (typed list/map/tuple) carrying inline sub-type Trus. */
export class TruComposite extends Tru {
  readonly subTypes: Tru[];

  constructor(identifier: TruIdentifier, nullable: boolean, subTypes: Tru[]) {
    super(identifier, nullable);
    this.subTypes = subTypes;
  }

  override compose(connection?: unknown): Uint8Array {
    return merge(
      Uint8Array.of(this.headerByte),
      ...this.subTypes.map((s) => s.compose(connection)),
    );
  }

  override match(other: Tru): boolean {
    if (!(other instanceof TruComposite)) return false;
    if (other.identifier !== this.identifier) return false;
    if (other.subTypes.length !== this.subTypes.length) return false;
    for (let i = 0; i < this.subTypes.length; i++)
      if (!this.subTypes[i].match(other.subTypes[i])) return false;
    return true;
  }

  override toNullable(): TruComposite {
    return new TruComposite(this.identifier, true, this.subTypes);
  }

  override toString(): string {
    return `${TruIdentifier[this.identifier]}<${this.subTypes.map((s) => s.toString()).join(",")}>${this.nullable ? "?" : ""}`;
  }
}

/** Width in bytes of a tensor element type, or 0 when `identifier` is not one. */
export function tensorElementSize(identifier: TruIdentifier): number {
  switch (identifier) {
    case TruIdentifier.Bool:
    case TruIdentifier.UInt8:
    case TruIdentifier.Int8:
    case TruIdentifier.Float8E4M3:
    case TruIdentifier.Float8E5M2:
      return 1;
    case TruIdentifier.UInt16:
    case TruIdentifier.Int16:
    case TruIdentifier.Float16:
    case TruIdentifier.BFloat16:
      return 2;
    case TruIdentifier.UInt32:
    case TruIdentifier.Int32:
    case TruIdentifier.Float32:
      return 4;
    case TruIdentifier.UInt64:
    case TruIdentifier.Int64:
    case TruIdentifier.Float64:
      return 8;
    default:
      return 0;
  }
}

/** The element types that exist only as the element of a tensor: no value, list, map or tuple of them. */
const TENSOR_ONLY: ReadonlySet<TruIdentifier> = new Set([
  TruIdentifier.Float16,
  TruIdentifier.BFloat16,
  TruIdentifier.Float8E4M3,
  TruIdentifier.Float8E5M2,
]);

/** True for an element type that is valid only as the element of a tensor (`Float16`, `BFloat16` and the FP8 types). */
export function isTensorOnly(identifier: TruIdentifier): boolean {
  return TENSOR_ONLY.has(identifier);
}

function rejectTensorOnlyOutsideTensor(identifier: TruIdentifier): void {
  if (TENSOR_ONLY.has(identifier))
    throw new Error(`${TruIdentifier[identifier]} is valid only as the element type of a tensor.`);
}

/** A declared tensor size: a fixed number of elements, or `null` for a free (`*`) size. */
export type TensorSize = number | null;

/**
 * The Tru of a tensor: an element type and a shape (docs/tensor-type.md).
 *
 * Wire encoding: `header | element | rank | size[rank]`. The header is `0x49`
 * (`0xC9` when nullable), the element is one byte and never nullable, the rank
 * is 0 to 8 or `0xFF` for "any rank" with no sizes after it, and each size is
 * a little-endian UInt32 where `0xFFFFFFFF` means free.
 *
 * A free size and a free rank belong to a declaration. The descriptor of a
 * value always has a known rank and fixed sizes ({@link isFixed}).
 */
export class TruTensor extends Tru {
  /** Highest rank a tensor can have. */
  static readonly maximumRank = 8;
  /** Rank byte of a declaration that accepts any rank. */
  static readonly anyRank = 0xff;
  /** Wire value of a free size. Sizes therefore go up to `0xFFFFFFFE`. */
  static readonly freeSize = 0xffff_ffff;

  readonly element: TruPrimitive;
  /** Number of dimensions, or `null` when the declaration accepts any rank. */
  readonly rank: number | null;
  /** One entry per dimension, `null` for a free size. Empty when {@link rank} is `null`. */
  readonly sizes: readonly TensorSize[];

  /**
   * @param element one of the element types in docs/tensor-type.md, not nullable
   * @param sizes the shape with `null` for a free size, or `null` for any rank
   */
  constructor(
    element: Tru | TruIdentifier,
    nullable = false,
    sizes: readonly TensorSize[] | null = null,
  ) {
    super(TruIdentifier.Tensor, nullable);

    if (typeof element !== "number" && !(element instanceof TruPrimitive))
      throw new RangeError(`${element.toString()} is not a tensor element type.`);
    const identifier = typeof element === "number" ? element : element.identifier;
    if (tensorElementSize(identifier) === 0)
      throw new RangeError(
        `${TruIdentifier[identifier] ?? "0x" + identifier.toString(16)} is not a tensor element type.`,
      );
    if (typeof element !== "number" && element.nullable)
      throw new RangeError("A tensor element type cannot be nullable.");

    if (sizes !== null) {
      if (sizes.length > TruTensor.maximumRank)
        throw new RangeError(
          `A tensor has at most ${TruTensor.maximumRank} dimensions; received ${sizes.length}.`,
        );
      for (const size of sizes)
        if (size !== null && !(Number.isInteger(size) && size >= 0 && size < TruTensor.freeSize))
          throw new RangeError(`Invalid tensor size ${String(size)}.`);
    }

    this.element = new TruPrimitive(identifier);
    this.rank = sizes === null ? null : sizes.length;
    this.sizes = sizes === null ? [] : [...sizes];
  }

  /** The element type as the single sub-type, as the identifier's bits 3-5 state. */
  get subTypes(): Tru[] {
    return [this.element];
  }

  /** Bytes per element. */
  get elementSize(): number {
    return tensorElementSize(this.element.identifier);
  }

  /** True when the rank is known and no size is free, as in the descriptor of a value. */
  get isFixed(): boolean {
    return this.rank !== null && this.sizes.every((size) => size !== null);
  }

  /**
   * Byte length of the elements of a value with this descriptor: the product
   * of the sizes times the element width. Computed without overflow and
   * saturated at `Number.MAX_SAFE_INTEGER`, so a hostile shape yields a number
   * no real content length can equal. Only a fixed descriptor has one.
   */
  get contentLength(): number {
    if (!this.isFixed)
      throw new Error(`${this.toString()} has a free size or rank and no content length.`);
    let total = BigInt(this.elementSize);
    for (const size of this.sizes) total *= BigInt(size as number);
    return total > BigInt(Number.MAX_SAFE_INTEGER) ? Number.MAX_SAFE_INTEGER : Number(total);
  }

  override compose(): Uint8Array {
    const out = new Uint8Array(3 + this.sizes.length * 4);
    out[0] = this.headerByte;
    out[1] = this.element.identifier;
    out[2] = this.rank === null ? TruTensor.anyRank : this.rank;
    const view = new DataView(out.buffer);
    for (let i = 0; i < this.sizes.length; i++)
      view.setUint32(3 + i * 4, this.sizes[i] ?? TruTensor.freeSize, true);
    return out;
  }

  /**
   * Exact structural comparison: same element, same rank, same sizes, a free
   * size equal only to a free size. Like every other `match` it ignores
   * nullability. Whether a declaration admits a value is {@link accepts}.
   */
  override match(other: Tru): boolean {
    if (!(other instanceof TruTensor)) return false;
    if (other.element.identifier !== this.element.identifier) return false;
    if (other.rank !== this.rank) return false;
    for (let i = 0; i < this.sizes.length; i++)
      if (other.sizes[i] !== this.sizes[i]) return false;
    return true;
  }

  /**
   * Whether this declaration accepts a value with the descriptor `value`: the
   * element types are equal, the rank is equal or this rank is free, and every
   * size of this declaration is equal to the value's or free.
   */
  accepts(value: Tru): boolean {
    if (!(value instanceof TruTensor)) return false;
    if (value.element.identifier !== this.element.identifier) return false;
    if (this.rank === null) return true;
    if (value.rank !== this.rank) return false;
    for (let i = 0; i < this.sizes.length; i++)
      if (this.sizes[i] !== null && this.sizes[i] !== value.sizes[i]) return false;
    return true;
  }

  override toNullable(): TruTensor {
    return new TruTensor(this.element, true, this.rank === null ? null : this.sizes);
  }

  /** `Tensor<Float32>[*,768]`; no brackets for any rank; `?` when nullable. */
  override toString(): string {
    const shape =
      this.rank === null
        ? ""
        : `[${this.sizes.map((size) => (size === null ? "*" : String(size))).join(",")}]`;
    return `Tensor<${TruIdentifier[this.element.identifier]}>${shape}${this.nullable ? "?" : ""}`;
  }
}

/** Parse a tensor Tru whose header byte is at `start`. */
function parseTensor(
  data: Uint8Array,
  start: number,
  nullable: boolean,
  warehouse: unknown,
  depth: number,
): { value: TruTensor; size: number } {
  // The element is a sub-type, one level below the tensor.
  ensureTypeMetadataDepth(warehouse, depth + 1);
  if (data.length - start < 3) throw new Error("Truncated tensor type descriptor.");

  const element = data[start + 1];
  if ((element & 0x80) > 0) throw new Error("A tensor element type cannot be nullable.");
  if (tensorElementSize(element as TruIdentifier) === 0)
    throw new Error(`TRU 0x${element.toString(16)} is not a tensor element type.`);

  const rank = data[start + 2];
  if (rank === TruTensor.anyRank)
    return { value: new TruTensor(element as TruIdentifier, nullable, null), size: 3 };
  if (rank > TruTensor.maximumRank)
    throw new Error(`Tensor rank ${rank} exceeds the maximum of ${TruTensor.maximumRank}.`);
  if (data.length - (start + 3) < rank * 4) throw new Error("Truncated tensor type descriptor.");

  const sizes: TensorSize[] = [];
  for (let i = 0; i < rank; i++) {
    const size = DC.getUint32(data, start + 3 + i * 4);
    sizes.push(size === TruTensor.freeSize ? null : size);
  }
  return { value: new TruTensor(element as TruIdentifier, nullable, sizes), size: 3 + rank * 4 };
}

/** The marker of a ragged dimension, `~`, in a declaration and in a value alike (docs/tensor-ragged.md). */
export const RAGGED = "~" as const;

/**
 * A size of a ragged descriptor: a fixed number of items, {@link RAGGED} for a ragged dimension,
 * or `null` for a free (`*`) size, which belongs to a declaration only.
 */
export type RaggedSize = number | null | typeof RAGGED;

/**
 * The Tru of a ragged tensor: an element type and a shape whose ragged dimensions have no size
 * (docs/tensor-ragged.md, "Type descriptor").
 *
 * Wire encoding: `header | element | rank | size[rank]`. The header is `0x4A` (`0xCA` when
 * nullable), the element is one byte and never nullable, the rank is 2 to 8 or `0xFF` for "any
 * rank" with no sizes after it, and each size is a little-endian UInt32: `0` to `0xFFFFFFFD` a
 * size, `0xFFFFFFFE` ragged (`~`), `0xFFFFFFFF` free (`*`). Dimension 0 is never ragged, and at
 * least one dimension is.
 *
 * A free size and a free rank belong to a declaration. The descriptor of a value has a known rank
 * and every size fixed or ragged ({@link isFixed}).
 */
export class TruRagged extends Tru {
  /** Lowest rank a ragged tensor can have: the rows and one ragged dimension. */
  static readonly minimumRank = 2;
  /** Highest rank a ragged tensor can have. */
  static readonly maximumRank = 8;
  /** Rank byte of a declaration that accepts any rank. */
  static readonly anyRank = 0xff;
  /** Wire value of a ragged dimension. */
  static readonly raggedSize = 0xffff_fffe;
  /** Wire value of a free size. Fixed sizes therefore go up to `0xFFFFFFFD`. */
  static readonly freeSize = 0xffff_ffff;

  readonly element: TruPrimitive;
  /** Number of dimensions, or `null` when the declaration accepts any rank. */
  readonly rank: number | null;
  /** One entry per dimension: a size, {@link RAGGED}, or `null` for a free size. Empty for any rank. */
  readonly sizes: readonly RaggedSize[];

  /**
   * @param element one of the tensor element types, not nullable
   * @param sizes the shape with {@link RAGGED} for a ragged dimension and `null` for a free size,
   *   or `null` for any rank: `t.ragged(t.i32, [null, RAGGED, 768])` is `Ragged<Int32>[*,~,768]`
   */
  constructor(
    element: Tru | TruIdentifier,
    nullable = false,
    sizes: readonly RaggedSize[] | null = null,
  ) {
    super(TruIdentifier.Ragged, nullable);

    if (typeof element !== "number" && !(element instanceof TruPrimitive))
      throw new RangeError(`${element.toString()} is not a tensor element type.`);
    const identifier = typeof element === "number" ? element : element.identifier;
    if (tensorElementSize(identifier) === 0)
      throw new RangeError(
        `${TruIdentifier[identifier] ?? "0x" + identifier.toString(16)} is not a tensor element type.`,
      );
    if (typeof element !== "number" && element.nullable)
      throw new RangeError("A tensor element type cannot be nullable.");

    if (sizes !== null) {
      if (sizes.length < TruRagged.minimumRank || sizes.length > TruRagged.maximumRank)
        throw new RangeError(`Ragged tensor rank ${sizes.length} is outside 2 to 8.`);
      for (const size of sizes)
        if (
          size !== null &&
          size !== RAGGED &&
          !(Number.isInteger(size) && size >= 0 && size < TruRagged.raggedSize)
        )
          throw new RangeError(`Invalid ragged tensor size ${String(size)}.`);
      if (sizes[0] === RAGGED) throw new RangeError("Dimension 0 of a ragged tensor cannot be ragged.");
      if (!sizes.includes(RAGGED)) throw new RangeError("A ragged tensor has at least one ragged dimension.");
    }

    this.element = new TruPrimitive(identifier);
    this.rank = sizes === null ? null : sizes.length;
    this.sizes = sizes === null ? [] : [...sizes];
  }

  /** The element type as the single sub-type, as the identifier's bits 3-5 state. */
  get subTypes(): Tru[] {
    return [this.element];
  }

  /** Bytes per element. */
  get elementSize(): number {
    return tensorElementSize(this.element.identifier);
  }

  /** True when the rank is known and no size is free, as in the descriptor of a value. */
  get isFixed(): boolean {
    return this.rank !== null && this.sizes.every((size) => size !== null);
  }

  /** The ragged dimensions, in order. */
  get raggedDimensions(): number[] {
    const dimensions: number[] = [];
    this.sizes.forEach((size, dimension) => {
      if (size === RAGGED) dimensions.push(dimension);
    });
    return dimensions;
  }

  override compose(): Uint8Array {
    const out = new Uint8Array(3 + this.sizes.length * 4);
    out[0] = this.headerByte;
    out[1] = this.element.identifier;
    out[2] = this.rank === null ? TruRagged.anyRank : this.rank;
    const view = new DataView(out.buffer);
    for (let i = 0; i < this.sizes.length; i++) {
      const size = this.sizes[i];
      view.setUint32(
        3 + i * 4,
        size === null ? TruRagged.freeSize : size === RAGGED ? TruRagged.raggedSize : size,
        true,
      );
    }
    return out;
  }

  /**
   * Exact structural comparison: same element, same rank, same sizes, a ragged dimension equal
   * only to a ragged one and a free size only to a free one. It ignores nullability. Whether a
   * declaration admits a value is {@link accepts}.
   */
  override match(other: Tru): boolean {
    if (!(other instanceof TruRagged)) return false;
    if (other.element.identifier !== this.element.identifier) return false;
    if (other.rank !== this.rank) return false;
    for (let i = 0; i < this.sizes.length; i++) if (other.sizes[i] !== this.sizes[i]) return false;
    return true;
  }

  /**
   * Whether this declaration accepts a value with the descriptor `value`: the element types are
   * equal, this rank is free or equal to the value's, every dimension is ragged in both or in
   * neither, and every size of this declaration is free or equal to the value's. A ragged
   * declaration accepts no tensor.
   */
  accepts(value: Tru): boolean {
    if (!(value instanceof TruRagged)) return false;
    if (value.element.identifier !== this.element.identifier) return false;
    if (this.rank === null) return true;
    if (value.rank !== this.rank) return false;
    for (let i = 0; i < this.sizes.length; i++) {
      const declared = this.sizes[i];
      const given = value.sizes[i];
      if ((declared === RAGGED) !== (given === RAGGED)) return false;
      if (declared !== null && declared !== given) return false;
    }
    return true;
  }

  override toNullable(): TruRagged {
    return new TruRagged(this.element, true, this.rank === null ? null : this.sizes);
  }

  /** `Ragged<Int32>[*,~,768]`; no brackets for any rank; `?` when nullable. */
  override toString(): string {
    const shape =
      this.rank === null
        ? ""
        : `[${this.sizes.map((size) => (size === null ? "*" : String(size))).join(",")}]`;
    return `Ragged<${TruIdentifier[this.element.identifier]}>${shape}${this.nullable ? "?" : ""}`;
  }
}

/**
 * Parse a ragged tensor Tru whose header byte is at `start`, with the checks of
 * docs/tensor-ragged.md ("Type descriptor") in their order.
 */
function parseRagged(
  data: Uint8Array,
  start: number,
  nullable: boolean,
  warehouse: unknown,
  depth: number,
): { value: TruRagged; size: number } {
  // The element is a sub-type, one level below the ragged tensor.
  ensureTypeMetadataDepth(warehouse, depth + 1);
  // 1. The header, the element and the rank.
  if (data.length - start < 3) throw new Error("Truncated ragged tensor type descriptor.");

  // 2 and 3: the checks of the tensor parser, with its messages.
  const element = data[start + 1];
  if ((element & 0x80) > 0) throw new Error("A tensor element type cannot be nullable.");
  if (tensorElementSize(element as TruIdentifier) === 0)
    throw new Error(`TRU 0x${element.toString(16)} is not a tensor element type.`);

  // 4. Any rank: complete, no size follows.
  const rank = data[start + 2];
  if (rank === TruRagged.anyRank)
    return { value: new TruRagged(element as TruIdentifier, nullable, null), size: 3 };
  // 5. A rank outside 2 to 8.
  if (rank < TruRagged.minimumRank || rank > TruRagged.maximumRank)
    throw new Error(`Ragged tensor rank ${rank} is outside 2 to 8.`);
  // 6. The sizes.
  if (data.length - (start + 3) < rank * 4) throw new Error("Truncated ragged tensor type descriptor.");

  const sizes: RaggedSize[] = [];
  for (let i = 0; i < rank; i++) {
    const size = DC.getUint32(data, start + 3 + i * 4);
    sizes.push(size === TruRagged.freeSize ? null : size === TruRagged.raggedSize ? RAGGED : size);
  }
  // 7 and 8: the structure.
  if (sizes[0] === RAGGED) throw new Error("Dimension 0 of a ragged tensor cannot be ragged.");
  if (!sizes.includes(RAGGED)) throw new Error("A ragged tensor has at least one ragged dimension.");
  return { value: new TruRagged(element as TruIdentifier, nullable, sizes), size: 3 + rank * 4 };
}

/**
 * Whether a container may leave out a value's descriptor and write the value
 * as `TypeOfTarget`, given the descriptor the container declares for it.
 *
 * For every type but a tensor the declared descriptor is the whole type. A
 * tensor's shape lives in the value's descriptor, so the declaration can stand
 * in for it only when it has every size fixed and equals the value's. The same
 * holds for a ragged tensor, whose ragged dimensions are ragged in both.
 */
export function canUseTypeOfTarget(declared: Tru, value: Tru): boolean {
  if (declared instanceof TruTensor || value instanceof TruTensor)
    return (
      declared instanceof TruTensor &&
      value instanceof TruTensor &&
      declared.isFixed &&
      declared.match(value)
    );
  // A ragged value likewise, when the declaration fixes every size that is not ragged: its
  // offsets are in its content, so nothing is lost (docs/tensor-ragged.md, "Inside other values").
  if (declared instanceof TruRagged || value instanceof TruRagged)
    return (
      declared instanceof TruRagged &&
      value instanceof TruRagged &&
      declared.isFixed &&
      declared.match(value)
    );
  return declared.match(value);
}

/** Smallest local-typedef identifier that can carry `id`. */
function localTypeIdentifier(id: bigint): TruIdentifier {
  if (id <= 0xffn) return TruIdentifier.LocalType8;
  if (id <= 0xffffn) return TruIdentifier.LocalType16;
  if (id <= 0xffff_ffffn) return TruIdentifier.LocalType32;
  return TruIdentifier.LocalType64;
}

/** Read a typedef id (little-endian) whose width is implied by the identifier. */
function readTypeDefId(
  data: Uint8Array,
  offset: number,
  identifier: TruIdentifier,
): { id: bigint; remote: boolean; size: number } {
  switch (identifier) {
    case TruIdentifier.LocalType8:
      return { id: BigInt(DC.getUint8(data, offset)), remote: false, size: 1 };
    case TruIdentifier.RemoteType8:
      return { id: BigInt(DC.getUint8(data, offset)), remote: true, size: 1 };
    case TruIdentifier.LocalType16:
      return { id: BigInt(DC.getUint16(data, offset)), remote: false, size: 2 };
    case TruIdentifier.RemoteType16:
      return { id: BigInt(DC.getUint16(data, offset)), remote: true, size: 2 };
    case TruIdentifier.LocalType32:
      return { id: BigInt(DC.getUint32(data, offset)), remote: false, size: 4 };
    case TruIdentifier.RemoteType32:
      return { id: BigInt(DC.getUint32(data, offset)), remote: true, size: 4 };
    case TruIdentifier.LocalType64:
      return { id: DC.getUint64(data, offset), remote: false, size: 8 };
    case TruIdentifier.RemoteType64:
      return { id: DC.getUint64(data, offset), remote: true, size: 8 };
    default:
      throw new Error("Invalid Tru typedef identifier.");
  }
}

/**
 * The built-in definition of an id in the reserved range (docs/tensor-quantized.md, "Well-known
 * definitions"). `RemoteType64` is refused: no conforming writer produces it for such an id.
 */
function wellKnownTypeDef(ref: { id: bigint; remote: boolean }): ITypeDef {
  if (ref.remote) throw wellKnownRemoteReferenceError(ref.id);
  return resolveWellKnownTypeDef(ref.id);
}

async function resolveRemoteTypeDef(
  resolver: RemoteTypeDefResolver | undefined,
  id: bigint,
  requestSequence: readonly bigint[] | null,
): Promise<ITypeDef> {
  if (!resolver)
    throw new Error("Remote type definitions require a connection.");
  return await resolver(id, requestSequence);
}

/** A Tru referencing a registered type definition (record/enum/resource). */
/**
 * @internal What a connection says of a definition another node sent: whether it is one of this
 * node's to the peer (a relayed type, `remote`) or the peer's own, and the id the peer knows it by.
 */
export interface TypeDefReferences {
  typeDefReference(typeDef: ITypeDef): { id: bigint; remote: boolean };
}

function hasTypeDefReferences(connection: unknown): connection is TypeDefReferences {
  return typeof (connection as Partial<TypeDefReferences> | null | undefined)?.typeDefReference === "function";
}

export class TruTypeDef extends Tru {
  readonly typeDef: ITypeDef;

  constructor(nullable: boolean, typeDef: ITypeDef) {
    super(localTypeIdentifier(typeDef.id), nullable);
    this.typeDef = typeDef;
  }

  override compose(connection?: unknown): Uint8Array {
    if (isComputingTypeDefSignature()) {
      // Signature mode: a reference is the hash of the referenced name, written with the widest
      // identifier, so the result never depends on a TypeDef id or its width.
      return merge(
        Uint8Array.of((this.nullable ? 0x80 : 0) | TruIdentifier.LocalType64),
        DC.uint64ToBytes(name64(this.typeDef.name)),
      );
    }

    let id = this.typeDef.id;
    // The receiver reads LocalType as one of its own definitions and RemoteType as one of the
    // sender's, which it fetches (as esiur-dotnet does). So a definition of this node, sent
    // over a connection, is remote to the receiver. A definition received from the peer keeps
    // LocalType with the peer's id. One received from another node is sent on as this node's,
    // under the id this node gave it. A well-known definition means the same to every receiver
    // and is always LocalType64.
    let remote = false;
    if (connection != null && !isWellKnownTypeDefId(id)) {
      if (this.typeDef instanceof LocalTypeDef) remote = true;
      else if (hasTypeDefReferences(connection)) ({ id, remote } = connection.typeDefReference(this.typeDef));
    }
    const identifier = localTypeIdentifier(id);
    const header = ((this.nullable ? 0x80 : 0) | identifier) + (remote ? 1 : 0);
    let idBytes: Uint8Array;
    switch (identifier) {
      case TruIdentifier.LocalType8:
        idBytes = Uint8Array.of(Number(id & 0xffn));
        break;
      case TruIdentifier.LocalType16:
        idBytes = DC.uint16ToBytes(Number(id));
        break;
      case TruIdentifier.LocalType32:
        idBytes = DC.uint32ToBytes(Number(id));
        break;
      default:
        idBytes = DC.uint64ToBytes(id);
        break;
    }
    return merge(Uint8Array.of(header), idBytes);
  }

  override match(other: Tru): boolean {
    if (!(other instanceof TruTypeDef)) return false;
    // Ids of different nodes collide, so the id alone does not say that two are one type.
    return (
      other.typeDef === this.typeDef ||
      (other.typeDef.id === this.typeDef.id &&
        other.typeDef.name === this.typeDef.name &&
        other.typeDef instanceof LocalTypeDef === this.typeDef instanceof LocalTypeDef)
    );
  }

  override toNullable(): TruTypeDef {
    return new TruTypeDef(true, this.typeDef);
  }

  override toString(): string {
    return this.typeDef.name + (this.nullable ? "?" : "");
  }
}

/** Resolves a typedef id to its definition (registered by the resource layer). */
let typeDefResolver: (warehouse: unknown, id: bigint) => ITypeDef = () => {
  throw new Error("No TypeDef resolver registered (import the resource layer).");
};

/** Register the typedef resolver used when decoding TypeDef-referencing Trus. */
export function registerTypeDefResolver(
  fn: (warehouse: unknown, id: bigint) => ITypeDef,
): void {
  typeDefResolver = fn;
}

// Make typed TDUs decodable by wiring Tru parsing into ParsedTdu.
registerTruParser((data, offset, warehouse) => Tru.parseSync(data, offset, warehouse));
registerTruParserAsync((data, offset, warehouse, remoteResolver, requestSequence) =>
  Tru.parseAsync(
    data,
    offset,
    warehouse,
    remoteResolver as RemoteTypeDefResolver | undefined,
    requestSequence,
  ),
);
