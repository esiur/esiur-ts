import { existsSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import type { IResource } from "../src/resource/IResource.js";
import { ResourceCursor } from "../src/resource/ResourceCursor.js";
import {
  type IResourceJournalStore,
  type ResourceJournalEntry,
  ResourceJournalEntryKind,
  type ResourceJournalPage,
  type ResourceJournalQuery,
} from "../src/resource/ResourceJournal.js";
import { Uuid } from "../src/data/Uuid.js";
import * as DC from "../src/data/DC.js";

/**
 * A journal store that survives a process restart: the prototype of the phone
 * tracker's SQLite store. It keeps the stream generation, so a reader's saved
 * cursor stays valid after a restart. Entries are deleted when the reader
 * acknowledges them, or when the retention cap is exceeded (the reader then
 * sees CursorExpired).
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
    this.states.set(resourceKey, { head, discardedThroughRevision: 0n, entries: [] });
    this.save();
    return head;
  }

  appendJournalEntry(resource: IResource, entry: ResourceJournalEntry, retain: boolean): boolean {
    const state = this.state(resource);
    if (!state.head.generation.equals(entry.cursor.generation) || entry.cursor.revision <= state.head.revision)
      return false;
    state.head = entry.cursor;
    if (retain) state.entries.push(entry);
    while (state.entries.length > this.maximumEntries) this.discard(state, state.entries.shift()!);
    this.save();
    return true;
  }

  queryJournal(resource: IResource, query: ResourceJournalQuery = {}): ResourceJournalPage {
    const state = this.state(resource);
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
      state.entries.shift();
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
        entries: state.entries.map((entry) => ({
          revision: entry.cursor.revision.toString(),
          recordedAt: entry.recordedAt.toISOString(),
          kind: entry.kind,
          memberIndex: entry.memberIndex,
          value: plain(entry.value),
        })),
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
  entries: ResourceJournalEntry[];
}

interface SavedJournal {
  generation: string;
  head: string;
  discardedThroughRevision: string;
  entries: {
    revision: string;
    recordedAt: string;
    kind: ResourceJournalEntryKind;
    memberIndex: number;
    value: unknown;
  }[];
}

function load(saved: SavedJournal, restoreValue: (value: unknown) => unknown): StoredJournal {
  const generation = new Uuid(Uint8Array.from(Buffer.from(saved.generation.replace(/[^0-9a-f]/gi, ""), "hex")));
  return {
    head: new ResourceCursor(generation, BigInt(saved.head)),
    discardedThroughRevision: BigInt(saved.discardedThroughRevision),
    entries: saved.entries.map((entry) => ({
      cursor: new ResourceCursor(generation, BigInt(entry.revision)),
      recordedAt: new Date(entry.recordedAt),
      kind: entry.kind,
      memberIndex: entry.memberIndex,
      value: restoreValue(entry.value),
    })),
  };
}

function plain(value: unknown): unknown {
  if (value == null || typeof value !== "object") return value;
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
