import { PlainTdu } from "./PlainTdu.js";
import { Tdu } from "./Tdu.js";
import { TduClass } from "./TduClass.js";
import { TduIdentifier } from "./TduIdentifier.js";
import { composeInternal, joinItems, parse } from "./Codec.js";
import { CallValueError } from "./Leases.js";
import { ensureRemotePacketSize } from "./ParserGuard.js";
import { u32 } from "./widths.js";

// The values of the two messages of a stream that are lists of one item (docs/stream-items.md):
// `Chunk`, `[Value]`, and `PullStream`, `[Execution]`. Items after those are a later version's,
// and are never read.

/** The texts of the errors of this module, the same in every library. */
export const StreamErrors = {
  item: "A stream item must be a list that starts with its value.",
  pull: "PullStream must be a list that starts with the callback id of the stream.",
} as const;

/**
 * A `List` of one item. The list is made here and not by `compose([value])`, which writes an
 * array of resources as a `ResourceList`.
 */
function composeListOfOne(value: unknown, warehouse: unknown, connection: unknown): Uint8Array {
  const content = joinItems([composeInternal(value, warehouse, connection)], null);
  const composed = new Tdu(TduIdentifier.List, content, content.length).composed;
  ensureRemotePacketSize(connection, composed.length);
  return composed;
}

/** Composes the value of a `Chunk`: `[Value]`. */
export function composeStreamItem(value: unknown, warehouse: unknown = null, connection: unknown = null): Uint8Array {
  return composeListOfOne(value, warehouse, connection);
}

/** Composes the value of a `PullStream`: `[Execution]`, unsigned in the fewest bytes. */
export function composePullStream(execution: number, connection: unknown = null): Uint8Array {
  return composeListOfOne(u32(execution), null, connection);
}

/** The first item of a list, measured and not decoded; `null` for anything else and an empty list. */
function firstItem(tdu: PlainTdu | null | undefined): PlainTdu | null {
  if (!tdu || tdu.identifier !== TduIdentifier.List || tdu.payloadLength === 0) return null;
  // No limit but the list: the packet around it was measured against the configured one.
  const item = PlainTdu.parse(tdu.data, tdu.payloadOffset, tdu.payloadOffset + tdu.payloadLength, 0);
  if (item.tduClass === TduClass.Invalid) throw new CallValueError("The first item of the list is cut short.");
  return item;
}

/**
 * The `Value` of a `Chunk`, to be decoded as the outermost value.
 *
 * @throws CallValueError when there is none (a `ParseError`)
 */
export function readStreamItem(tdu: PlainTdu | null | undefined): PlainTdu {
  const item = firstItem(tdu);
  if (!item) throw new CallValueError(StreamErrors.item);
  return item;
}

const INTEGERS: ReadonlySet<TduIdentifier> = new Set([
  TduIdentifier.UInt8,
  TduIdentifier.UInt16,
  TduIdentifier.UInt32,
  TduIdentifier.UInt64,
  TduIdentifier.Int8,
  TduIdentifier.Int16,
  TduIdentifier.Int32,
  TduIdentifier.Int64,
]);

/**
 * The `Execution` of a `PullStream`: an integer that is a callback id, read at any width.
 *
 * @throws CallValueError for anything else (a `ParseError`)
 */
export function readPullStream(tdu: PlainTdu | null | undefined): number {
  const item = firstItem(tdu);
  if (!item || !INTEGERS.has(item.identifier)) throw new CallValueError(StreamErrors.pull);
  const execution = Number(parse(item.data, item.tduOffset));
  if (execution < 0 || execution > 0xffffffff) throw new CallValueError(StreamErrors.pull);
  return execution;
}
