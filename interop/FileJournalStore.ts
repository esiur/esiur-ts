import { existsSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import type { IResource } from "../src/resource/IResource.js";
import { ResourceCursor } from "../src/resource/ResourceCursor.js";
import {
  type IResourceJournalStore,
  type ResourceJournalEntry,
  ResourceJournalEntryKind,
  type ResourceJournalPage,
  type ResourceJournalQuery,
  ensureValidJournalQuery,
} from "../src/resource/ResourceJournal.js";
import { Tensor } from "../src/data/Tensor.js";
import { Uuid } from "../src/data/Uuid.js";
import * as DC from "../src/data/DC.js";

/**
 * A journal store that survives a process restart: the prototype of the phone
 * tracker's SQLite store. It keeps the stream generation, so a reader's saved
 * cursor stays valid after a restart. Entries are deleted when the reader
 * acknowledges them, or when the retention cap is exceeded (the reader then
 * sees CursorExpired).
 *
 * It keeps no regions (docs/tensor-type.md, "Journaling region updates"): a
 * region entry is recorded as the whole value that comes with it, which a store
 * may do at any time. So every property entry it holds is a whole value, and
 * the state of a property as of a revision is the last of them up to there.
 * The last whole value it removed of each property stays as the state the
 * oldest entries start from; before the last revision it removed, discarded or
 * acknowledged, a state query is answered CursorExpired.
 */
export class FileJournalStore implements IResourceJournalStore {
  private readonly keys = new Map<IResource, string>();
  private readonly states = new Map<string, StoredJournal>();

  constructor(
    private readonly path: string,
    private readonly restoreValue: (value: unknown) => unknown,
    private readonly maximumEntries = 100_000,
  ) {
    if (existsSync(path)) {
      const saved = JSON.parse(readFileSync(path, "utf8")) as Record<string, SavedJournal>;
      for (const [key, journal] of Object.entries(saved)) this.states.set(key, load(journal, restoreValue));
    }
  }

  openJournal(resource: IResource, resourceKey: string, proposedCursor: ResourceCursor): ResourceCursor {
    this.keys.set(resource, resourceKey);
    const existing = this.states.get(resourceKey);
    if (existing) return existing.head;
    const head = proposedCursor.generation.data.every((value) => value === 0)
      ? ResourceCursor.create(proposedCursor.revision)
      : proposedCursor;
    this.states.set(resourceKey, {
      head,
      discardedThroughRevision: 0n,
      removedThroughRevision: 0n,
      bases: new Map(),
      entries: [],
    });
    this.save();
    return head;
  }

  appendJournalEntry(resource: IResource, entry: ResourceJournalEntry, retain: boolean): boolean {
    const state = this.state(resource);
    if (!state.head.generation.equals(entry.cursor.generation) || entry.cursor.revision <= state.head.revision)
      return false;
    // Before the head moves: an entry that cannot be kept leaves the journal as it was.
    const kept = retain ? stored(entry) : undefined;
    state.head = entry.cursor;
    if (kept) state.entries.push(kept);
    while (state.entries.length > this.maximumEntries) this.discard(state, state.entries.shift()!);
    this.save();
    return true;
  }

  queryJournal(resource: IResource, query: ResourceJournalQuery = {}): ResourceJournalPage {
    ensureValidJournalQuery(query);
    const state = this.state(resource);
    if (query.state) return queryState(state, query);
    // Only whole values and events are held, so `PropertyModified` selects every change of
    // a property as it is.
    const requestedAfter = query.after ?? ResourceCursor.empty();
    const generationMismatch =
      !requestedAfter.isEmpty && !requestedAfter.generation.equals(state.head.generation);
    const after = generationMismatch ? new ResourceCursor(state.head.generation, 0n) : requestedAfter;
    const cursorExpired = generationMismatch || after.revision < state.discardedThroughRevision;
    const limit = Math.max(1, Math.min(query.limit ?? 1_000, 10_000));
    const filtered = state.entries.filter((entry) =>
      entry.cursor.revision > after.revision &&
      (query.throughRevision == null || entry.cursor.revision <= query.throughRevision) &&
      (!query.fromTime || entry.recordedAt >= query.fromTime) &&
      (!query.toTime || entry.recordedAt <= query.toTime) &&
      (query.kind == null || entry.kind === query.kind) &&
      (query.memberIndex == null || entry.memberIndex === query.memberIndex));
    const entries = filtered.slice(0, limit);
    return {
      oldestAvailable: state.entries[0]?.cursor ?? state.head,
      highWatermark: state.head,
      next: entries.at(-1)?.cursor ?? after,
      cursorExpired,
      hasMore: filtered.length > limit,
      entries,
    };
  }

  removeJournal(resource: IResource): void {
    const key = this.keys.get(resource);
    if (key) this.states.delete(key);
    this.save();
  }

  /** The reader has stored everything up to this cursor; delete it here. */
  acknowledge(resource: IResource, generation: Uuid, revision: bigint): number {
    const state = this.state(resource);
    if (!state.head.generation.equals(generation) || revision > state.head.revision) return 0;
    let removed = 0;
    while (state.entries.length > 0 && state.entries[0].cursor.revision <= revision) {
      remove(state, state.entries.shift()!);
      removed++;
    }
    // Acknowledged entries are not lost, so this does not move discardedThroughRevision.
    this.save();
    return removed;
  }

  pending(resource: IResource): number {
    return this.state(resource).entries.length;
  }

  private discard(state: StoredJournal, entry: ResourceJournalEntry): void {
    if (entry.cursor.revision > state.discardedThroughRevision)
      state.discardedThroughRevision = entry.cursor.revision;
    remove(state, entry);
  }

  private state(resource: IResource): StoredJournal {
    const key = this.keys.get(resource);
    const state = key ? this.states.get(key) : undefined;
    if (!state) throw new Error("The resource journal was not opened.");
    return state;
  }

  private save(): void {
    const saved: Record<string, SavedJournal> = {};
    for (const [key, state] of this.states) {
      saved[key] = {
        generation: DC.toHex(state.head.generation.data, 0, 16),
        head: state.head.revision.toString(),
        discardedThroughRevision: state.discardedThroughRevision.toString(),
        removedThroughRevision: state.removedThroughRevision.toString(),
        bases: [...state.bases.values()].map(savedEntry),
        entries: state.entries.map(savedEntry),
      };
    }
    // Write then rename, so a crash never leaves half a journal behind.
    writeFileSync(`${this.path}.tmp`, JSON.stringify(saved));
    renameSync(`${this.path}.tmp`, this.path);
  }
}

interface StoredJournal {
  head: ResourceCursor;
  discardedThroughRevision: bigint;
  /** The last revision removed, discarded or acknowledged: no state before it can be given. */
  removedThroughRevision: bigint;
  /** The last whole value removed of each property, by its index. */
  bases: Map<number, ResourceJournalEntry>;
  entries: ResourceJournalEntry[];
}

interface SavedEntry {
  revision: string;
  recordedAt: string;
  kind: ResourceJournalEntryKind;
  memberIndex: number;
  value: unknown;
}

interface SavedJournal {
  generation: string;
  head: string;
  discardedThroughRevision: string;
  /** Absent in a file written before state queries: nothing is known to have been acknowledged. */
  removedThroughRevision?: string;
  bases?: SavedEntry[];
  entries: SavedEntry[];
}

function copyOf(tensor: Tensor): Tensor {
  return tensor.copyRegion(new Array<number>(tensor.rank).fill(0), tensor.shape);
}

/**
 * The entry as this store keeps it. A region is recorded as the whole value that comes
 * with it; a tensor is copied, since the live one is changed in place afterwards.
 */
function stored(entry: ResourceJournalEntry): ResourceJournalEntry {
  const { cursor, recordedAt, memberIndex } = entry;
  if (entry.kind === ResourceJournalEntryKind.PropertyRegionModified) {
    if (!(entry.wholeValue instanceof Tensor))
      throw new TypeError(
        "A region entry is appended with the whole value of the property, which this store records.",
      );
    return {
      cursor,
      recordedAt,
      kind: ResourceJournalEntryKind.PropertyModified,
      memberIndex,
      value: copyOf(entry.wholeValue),
    };
  }
  return entry.value instanceof Tensor
    ? { cursor, recordedAt, kind: entry.kind, memberIndex, value: copyOf(entry.value) }
    : entry;
}

/** An entry leaves the journal: its whole value is what the state of its property starts from. */
function remove(state: StoredJournal, entry: ResourceJournalEntry): void {
  if (entry.cursor.revision > state.removedThroughRevision) state.removedThroughRevision = entry.cursor.revision;
  if (entry.kind !== ResourceJournalEntryKind.EventOccurred) state.bases.set(entry.memberIndex, entry);
}

/** The whole value of one property as of a revision: the last one recorded up to there. */
function queryState(state: StoredJournal, query: ResourceJournalQuery): ResourceJournalPage {
  const head = state.head.revision;
  const through = query.throughRevision != null && query.throughRevision < head ? query.throughRevision : head;
  const page = (cursorExpired: boolean, entries: ResourceJournalEntry[]): ResourceJournalPage => ({
    oldestAvailable: state.entries[0]?.cursor ?? state.head,
    highWatermark: state.head,
    next: new ResourceCursor(state.head.generation, through),
    cursorExpired,
    hasMore: false,
    entries,
  });
  if (through < state.removedThroughRevision) return page(true, []);

  let last = state.bases.get(query.memberIndex!);
  for (const entry of state.entries) {
    if (entry.cursor.revision > through) break;
    if (entry.memberIndex === query.memberIndex && entry.kind !== ResourceJournalEntryKind.EventOccurred)
      last = entry;
  }
  // No entry and not expired: no change of the property is recorded up to there.
  return page(false, last ? [last] : []);
}

function savedEntry(entry: ResourceJournalEntry): SavedEntry {
  return {
    revision: entry.cursor.revision.toString(),
    recordedAt: entry.recordedAt.toISOString(),
    kind: entry.kind,
    memberIndex: entry.memberIndex,
    value: plain(entry.value),
  };
}

function load(saved: SavedJournal, restoreValue: (value: unknown) => unknown): StoredJournal {
  const generation = new Uuid(Uint8Array.from(Buffer.from(saved.generation.replace(/[^0-9a-f]/gi, ""), "hex")));
  const entry = (item: SavedEntry): ResourceJournalEntry => ({
    cursor: new ResourceCursor(generation, BigInt(item.revision)),
    recordedAt: new Date(item.recordedAt),
    kind: item.kind,
    memberIndex: item.memberIndex,
    value: isSavedTensor(item.value) ? Tensor.fromJSON(item.value.$tensor) : restoreValue(item.value),
  });
  return {
    head: new ResourceCursor(generation, BigInt(saved.head)),
    discardedThroughRevision: BigInt(saved.discardedThroughRevision),
    removedThroughRevision: BigInt(saved.removedThroughRevision ?? saved.discardedThroughRevision),
    bases: new Map((saved.bases ?? []).map((item) => [item.memberIndex, entry(item)])),
    entries: saved.entries.map(entry),
  };
}

function isSavedTensor(value: unknown): value is { $tensor: unknown } {
  return value != null && typeof value === "object" && "$tensor" in value;
}

function plain(value: unknown): unknown {
  if (value == null || typeof value !== "object") return value;
  // The JSON form of a tensor, which `Tensor.fromJSON` reads back.
  if (value instanceof Tensor) return { $tensor: value.toJSON() };
  const result: Record<string, unknown> = {};
  let prototype = Object.getPrototypeOf(value) as object | null;
  // Exported record properties are accessors on the class prototype.
  const names = new Set<string>(Object.keys(value));
  while (prototype && prototype !== Object.prototype) {
    for (const [name, descriptor] of Object.entries(Object.getOwnPropertyDescriptors(prototype)))
      if (descriptor.get && name !== "constructor") names.add(name);
    prototype = Object.getPrototypeOf(prototype) as object | null;
  }
  for (const name of names) {
    const field = (value as Record<string, unknown>)[name];
    result[name] = field instanceof Date ? { $date: field.toISOString() } : field;
  }
  return result;
}
