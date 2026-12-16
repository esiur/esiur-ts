import type { ITypeDef } from "./types/ITypeDef.js";

/**
 * The definition each record of another node was decoded by. Such a record is a plain object with
 * no class here, so this is what lets a relay write it again as the type it arrived as.
 */
const definitions = new WeakMap<object, ITypeDef>();

/** @internal Note that `record` was decoded by `typeDef`. */
export function noteReceivedRecord(record: object, typeDef: ITypeDef): void {
  definitions.set(record, typeDef);
}

/** @internal The definition `value` was decoded by, if it is a record of another node. */
export function receivedRecordType(value: unknown): ITypeDef | undefined {
  return value !== null && typeof value === "object" ? definitions.get(value) : undefined;
}
