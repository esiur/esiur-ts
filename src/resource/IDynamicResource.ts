import type { Tensor } from "../data/Tensor.js";
import type { TensorRegion } from "../data/TensorRegion.js";
import type { TypeDef } from "./template.js";

/**
 * A resource whose properties aren't backed by real class fields — e.g. a
 * remote {@link EpResource} proxy, whose values live in a wire-driven cache
 * indexed by property number rather than named class members. Implementing
 * this lets {@link Instance} read/write/serialize it the same way it does a
 * locally-defined resource (port of C# `IDynamicResource`).
 */
export interface IDynamicResource {
  /** The TypeDef describing this resource's shape (bypasses constructor-based lookup). */
  readonly resourceDefinition: TypeDef;
  getResourceProperty(index: number): unknown;
  setResourceProperty(index: number, value: unknown): void;
  getResourcePropertyAge(index: number): number;
  getResourcePropertyDate(index: number): Date | undefined;
}

/** The answer to a region read: the elements, and the age the property had when they were read. */
export interface TensorRegionRead {
  age: number | bigint;
  value: Tensor;
}

/**
 * A dynamic resource that takes region writes and answers region reads of a tensor it holds
 * only the head of (port of C# `IDynamicRegionResource`). A relaying proxy is one: it forwards
 * both to the node it is attached to (docs/tensor-region-writes.md and docs/tensor-large.md,
 * "Relays"). Region writes to a dynamic resource without these are refused.
 */
export interface IDynamicRegionResource extends IDynamicResource {
  /** Writes a region; answers with the revision the write was given. */
  setResourcePropertyRegion(
    index: number,
    region: TensorRegion,
    baseAge?: number | bigint,
  ): PromiseLike<number | bigint>;
  /** Reads a region the resource does not hold itself. */
  getResourcePropertyRegion(
    index: number,
    offset: readonly number[],
    size: readonly number[],
  ): PromiseLike<TensorRegionRead>;
}

export function isDynamicRegionResource(value: unknown): value is IDynamicRegionResource {
  return (
    isDynamicResource(value) &&
    typeof (value as IDynamicRegionResource).setResourcePropertyRegion === "function" &&
    typeof (value as IDynamicRegionResource).getResourcePropertyRegion === "function"
  );
}

export function isDynamicResource(value: unknown): value is IDynamicResource {
  return !!value && typeof (value as IDynamicResource).getResourceProperty === "function";
}
