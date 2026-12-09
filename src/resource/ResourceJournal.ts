import type { IResource } from "./IResource.js";
import { ResourceCursor } from "./ResourceCursor.js";
import { RaggedTensor } from "../data/RaggedTensor.js";
import { Tensor } from "../data/Tensor.js";
import { TensorRegion, regionFits } from "../data/TensorRegion.js";
import { QuantizedTensor } from "./QuantizedTensor.js";
import type { TruIdentifier } from "../data/TruIdentifier.js";

export enum ResourceJournalEntryKind {
  PropertyModified = 0,
  EventOccurred = 1,
  /**
   * A change to part of a tensor property. The value of the entry is a
   * {@link TensorRegion} (docs/tensor-type.md, "Journaling region updates").
   */
  PropertyRegionModified = 2,
}

export interface ResourceJournalEntry {
  cursor: ResourceCursor;
  recordedAt: Date;
  kind: ResourceJournalEntryKind;
  memberIndex: number;
  value: unknown;
  /**
   * On a region entry that is being appended: the whole value of the property
   * after the change. It is the live value and is valid only during the
   * append; a store that cannot retain the region records a copy of it as a
   * whole-value entry instead. Absent on every entry read from a journal.
   */
  wholeValue?: unknown;
}

export interface ResourceJournalQuery {
  after?: ResourceCursor;
  throughRevision?: bigint;
  fromTime?: Date;
  toTime?: Date;
  /**
   * {@link ResourceJournalEntryKind.PropertyModified} selects whole values and
   * regions: a reader that follows a property must see both.
   * {@link ResourceJournalEntryKind.PropertyRegionModified} is not a filter.
   */
  kind?: ResourceJournalEntryKind;
  memberIndex?: number;
  limit?: number;
  /**
   * Asks for the whole value of the property `memberIndex` as of
   * `throughRevision`, or as of the high watermark when that is absent,
   * instead of the entries. The page then holds at most one entry, of kind
   * {@link ResourceJournalEntryKind.PropertyModified}, with the cursor and
   * time of the change that produced the value; `after`, the time bounds,
   * `kind` and `limit` are ignored.
   */
  state?: boolean;
}

export interface ResourceJournalPage {
  oldestAvailable: ResourceCursor;
  highWatermark: ResourceCursor;
  next: ResourceCursor;
  cursorExpired: boolean;
  hasMore: boolean;
  entries: ResourceJournalEntry[];
}

/**
 * Optional store capability for retaining resource changes.
 *
 * A store that retains region entries keeps them readable: for every
 * historical property it can produce the whole value as of any revision a
 * reader can still reach, from the state just before the oldest retained entry
 * up to the high watermark, and answers a {@link ResourceJournalQuery.state}
 * query with it. It may record a whole value in place of a region at any time.
 * It copies every tensor it retains: the live one is changed in place
 * afterwards.
 */
export interface IResourceJournalStore {
  openJournal(
    resource: IResource,
    resourceKey: string,
    proposedCursor: ResourceCursor,
  ): ResourceCursor;
  appendJournalEntry(resource: IResource, entry: ResourceJournalEntry, retain: boolean): boolean;
  queryJournal(resource: IResource, query?: ResourceJournalQuery): ResourceJournalPage;
  removeJournal(resource: IResource): void;
}

export function isResourceJournalStore(value: unknown): value is IResourceJournalStore {
  const candidate = value as Partial<IResourceJournalStore> | null;
  return (
    candidate != null &&
    typeof candidate.openJournal === "function" &&
    typeof candidate.appendJournalEntry === "function" &&
    typeof candidate.queryJournal === "function" &&
    typeof candidate.removeJournal === "function"
  );
}

/**
 * Refuse a query that asks for something a journal does not answer. A journal
 * store calls it before anything else, so every store refuses the same queries
 * with the same words.
 *
 * @throws RangeError for a state query that names no property, and for
 *   `PropertyRegionModified` as a filter
 */
export function ensureValidJournalQuery(query: ResourceJournalQuery): void {
  if (query.state) {
    if (query.memberIndex == null)
      throw new RangeError("A state query names one property with `MemberIndex`.");
  } else if (query.kind === ResourceJournalEntryKind.PropertyRegionModified) {
    throw new RangeError(
      "`PropertyRegionModified` is not a journal filter; `PropertyModified` selects whole values and regions.",
    );
  }
}

/** What the journal holds about one property beside its retained entries. */
interface JournalMember {
  /** The whole value as of the last discarded entry of the property. */
  hasBase: boolean;
  base: unknown;
  baseCursor?: ResourceCursor;
  baseRecordedAt?: Date;
  /**
   * Whether `base` is a copy that only the buffer holds. A discarded whole
   * value becomes the base as it is, and it may have been handed to a reader,
   * so it is copied before the first region is written into it.
   */
  baseOwned: boolean;
  /**
   * Whether a whole value was retained for the property, as an entry or as the
   * base, and what tensor it is. A region is retained as a region only when it
   * fits that tensor. `shape` is null when the whole value is not a tensor.
   */
  hasWhole: boolean;
  element?: TruIdentifier;
  shape: readonly number[] | null;
}

interface JournalState {
  head: ResourceCursor;
  discardedThroughRevision: bigint;
  tensorBytes: number;
  entries: ResourceJournalEntry[];
  members: Map<number, JournalMember>;
}

function newState(head: ResourceCursor): JournalState {
  return { head, discardedThroughRevision: 0n, tensorBytes: 0, entries: [], members: new Map() };
}

function memberOf(state: JournalState, index: number): JournalMember {
  let member = state.members.get(index);
  if (!member) {
    member = { hasBase: false, base: undefined, baseOwned: false, hasWhole: false, shape: null };
    state.members.set(index, member);
  }
  return member;
}

function describe(member: JournalMember, whole: unknown): void {
  // A region of a ragged value is one of its values tensor (docs/tensor-ragged.md, "The journal").
  const tensor = whole instanceof Tensor ? whole : whole instanceof RaggedTensor ? whole.values : undefined;
  member.hasWhole = true;
  member.element = tensor?.element;
  member.shape = tensor ? [...tensor.shape] : null;
}

function copyOf<T extends Tensor | RaggedTensor>(tensor: T): T {
  // A ragged value is copied whole, offsets and elements.
  if (tensor instanceof RaggedTensor) return tensor.copy() as T;
  const values = tensor as Tensor;
  return values.copyRegion(new Array<number>(values.rank).fill(0), values.shape) as T;
}

/**
 * A tensor is changed in place after it is published, so the journal keeps its
 * own copy. Any other value is kept by reference, as it always was.
 */
function ownCopy(value: unknown): unknown {
  return value instanceof Tensor || value instanceof RaggedTensor ? copyOf(value) : value;
}

function tensorBytesOf(entry: ResourceJournalEntry): number {
  if (entry.value instanceof Tensor) return entry.value.data.byteLength;
  // A ragged value counts its content bytes, offsets and elements; a region its element bytes.
  if (entry.value instanceof RaggedTensor) return entry.value.contentLength;
  if (entry.value instanceof TensorRegion) return entry.value.value.data.byteLength;
  // The tensors of a QuantizedTensor count too (docs/tensor-quantized.md, "Properties, regions,
  // the journal and storage"), so a record property that changes per batch is bounded by bytes.
  if (entry.value instanceof QuantizedTensor)
    return [entry.value.Scale, entry.value.Values, entry.value.ZeroPoint].reduce(
      (sum: number, field) => sum + (field instanceof Tensor ? field.data.byteLength : 0),
      0,
    );
  return 0;
}

/**
 * The entry as the journal keeps it: with its own copy of a tensor, and with a
 * whole value in place of a region that has nothing retained to apply to.
 */
function retained(state: JournalState, entry: ResourceJournalEntry): ResourceJournalEntry {
  if (entry.kind === ResourceJournalEntryKind.EventOccurred) return entry;

  if (entry.kind === ResourceJournalEntryKind.PropertyModified) {
    const value = ownCopy(entry.value);
    describe(memberOf(state, entry.memberIndex), value);
    return value === entry.value && entry.wholeValue == null
      ? entry
      : {
          cursor: entry.cursor,
          recordedAt: entry.recordedAt,
          kind: ResourceJournalEntryKind.PropertyModified,
          memberIndex: entry.memberIndex,
          value,
        };
  }

  const region = entry.value;
  if (!(region instanceof TensorRegion))
    throw new TypeError("The value of a region entry is a TensorRegion.");

  const member = memberOf(state, entry.memberIndex);

  if (
    member.hasWhole &&
    member.shape !== null &&
    member.element === region.value.element &&
    regionFits(member.shape, region.offset, region.value.shape)
  ) {
    // The elements of a region are a copy made for it; nothing changes them afterwards.
    return entry.wholeValue == null
      ? entry
      : {
          cursor: entry.cursor,
          recordedAt: entry.recordedAt,
          kind: ResourceJournalEntryKind.PropertyRegionModified,
          memberIndex: entry.memberIndex,
          value: region,
        };
  }

  // Nothing retained that the region applies to: the property was never
  // journaled whole, or not as a tensor this region is part of. The tensor
  // before the change is gone, since the change is made in place before it is
  // published, so the whole value after it is recorded instead.
  if (!(entry.wholeValue instanceof Tensor) && !(entry.wholeValue instanceof RaggedTensor))
    throw new TypeError(
      "A region entry is appended with the whole value of the property, which is recorded " +
        "when the journal holds no whole value for the region to apply to.",
    );

  const whole = copyOf(entry.wholeValue);
  describe(member, whole);

  return {
    cursor: entry.cursor,
    recordedAt: entry.recordedAt,
    kind: ResourceJournalEntryKind.PropertyModified,
    memberIndex: entry.memberIndex,
    value: whole,
  };
}

/**
 * Discards the oldest entry. What it says about its property goes into the
 * base, so the regions that stay retained still have a whole value to apply to.
 */
function discard(state: JournalState): void {
  const entry = state.entries.shift()!;

  state.tensorBytes -= tensorBytesOf(entry);
  if (entry.cursor.revision > state.discardedThroughRevision)
    state.discardedThroughRevision = entry.cursor.revision;

  if (entry.kind === ResourceJournalEntryKind.EventOccurred) return;

  const member = memberOf(state, entry.memberIndex);

  if (entry.kind === ResourceJournalEntryKind.PropertyModified) {
    member.base = entry.value;
    member.baseOwned = false;
  } else {
    // A base exists: a region is retained only after a whole value of its property.
    let whole = member.base as Tensor | RaggedTensor;

    if (!member.baseOwned) {
      whole = copyOf(whole);
      member.base = whole;
      member.baseOwned = true;
    }

    whole.assignRegion(entry.value as TensorRegion);
  }

  member.hasBase = true;
  member.baseCursor = entry.cursor;
  member.baseRecordedAt = entry.recordedAt;
}

function oldestOf(state: JournalState): ResourceCursor {
  return state.entries[0]?.cursor ?? state.head;
}

/**
 * The whole value of one property as of a revision: the base, then the
 * retained entries of the property up to that revision. `next` is the cursor
 * to follow the changes from.
 */
function queryState(state: JournalState, query: ResourceJournalQuery): ResourceJournalPage {
  const index = query.memberIndex!;
  const head = state.head.revision;
  const through =
    query.throughRevision != null && query.throughRevision < head ? query.throughRevision : head;
  const page = (cursorExpired: boolean, entries: ResourceJournalEntry[]): ResourceJournalPage => ({
    oldestAvailable: oldestOf(state),
    highWatermark: state.head,
    next: new ResourceCursor(state.head.generation, through),
    cursorExpired,
    hasMore: false,
    entries,
  });

  // Before the state the journal can still build.
  if (through < state.discardedThroughRevision) return page(true, []);

  let found = false;
  let value: unknown;
  let cursor: ResourceCursor | undefined;
  let recordedAt: Date | undefined;

  // Whether `value` is a tensor made for this reply, which regions can be written into.
  let own = false;
  let shared = false;

  const member = state.members.get(index);
  if (member?.hasBase) {
    found = true;
    value = member.base;
    cursor = member.baseCursor;
    recordedAt = member.baseRecordedAt;
    shared = member.baseOwned;
  }

  for (const entry of state.entries) {
    if (entry.cursor.revision > through) break;

    if (entry.memberIndex !== index || entry.kind === ResourceJournalEntryKind.EventOccurred)
      continue;

    if (entry.kind === ResourceJournalEntryKind.PropertyModified) {
      value = entry.value;
      own = false;
      shared = false;
    } else {
      if (!own) {
        value = copyOf(value as Tensor | RaggedTensor);
        own = true;
        shared = false;
      }

      (value as Tensor | RaggedTensor).assignRegion(entry.value as TensorRegion);
    }

    found = true;
    cursor = entry.cursor;
    recordedAt = entry.recordedAt;
  }

  // The base the buffer writes later regions into is never handed out.
  if (shared) value = copyOf(value as Tensor | RaggedTensor);

  // No entry and not expired: the journal holds no change of the property up to there.
  return page(
    false,
    found
      ? [
          {
            cursor: cursor!,
            recordedAt: recordedAt!,
            kind: ResourceJournalEntryKind.PropertyModified,
            memberIndex: index,
            value,
          },
        ]
      : [],
  );
}

/**
 * Bounded process-local journal used by volatile stores and tests.
 *
 * Region entries stay readable through a base per property: the whole value as
 * of the last discarded entry of that property (docs/tensor-type.md, "Readable
 * regions").
 */
export class ResourceJournalBuffer implements IResourceJournalStore {
  /** The default bound on the tensor bytes of the retained entries of a resource. */
  static readonly DefaultMaximumBytesPerResource = 64 * 1024 * 1024;

  private readonly states = new Map<IResource, JournalState>();

  /**
   * @param maximumEntriesPerResource retained entries of one resource
   * @param maximumBytesPerResource tensor bytes of the retained entries of one
   *   resource, whole values and regions; the bases are not counted. The
   *   oldest entries are discarded when either bound is exceeded.
   */
  constructor(
    readonly maximumEntriesPerResource = 10_000,
    readonly maximumBytesPerResource = ResourceJournalBuffer.DefaultMaximumBytesPerResource,
  ) {
    if (!Number.isInteger(maximumEntriesPerResource) || maximumEntriesPerResource < 1)
      throw new RangeError("maximumEntriesPerResource must be a positive integer.");
    if (!Number.isInteger(maximumBytesPerResource) || maximumBytesPerResource < 1)
      throw new RangeError("maximumBytesPerResource must be a positive integer.");
  }

  openJournal(
    resource: IResource,
    _resourceKey: string,
    proposedCursor: ResourceCursor,
  ): ResourceCursor {
    const existing = this.states.get(resource);
    if (existing) return existing.head;
    const head = proposedCursor.generation.data.every((value) => value === 0)
      ? ResourceCursor.create(proposedCursor.revision)
      : proposedCursor;
    this.states.set(resource, newState(head));
    return head;
  }

  appendJournalEntry(resource: IResource, entry: ResourceJournalEntry, retain: boolean): boolean {
    let state = this.states.get(resource);
    if (!state) {
      state = newState(new ResourceCursor(entry.cursor.generation, 0n));
      this.states.set(resource, state);
    }
    if (
      !state.head.generation.equals(entry.cursor.generation) ||
      entry.cursor.revision <= state.head.revision
    )
      return false;

    // Before the head moves: an entry that cannot be retained leaves the journal as it was.
    const kept = retain ? retained(state, entry) : undefined;

    state.head = entry.cursor;

    if (kept) {
      state.entries.push(kept);
      state.tensorBytes += tensorBytesOf(kept);
    }

    while (
      state.entries.length > this.maximumEntriesPerResource ||
      state.tensorBytes > this.maximumBytesPerResource
    )
      discard(state);

    return true;
  }

  queryJournal(resource: IResource, query: ResourceJournalQuery = {}): ResourceJournalPage {
    ensureValidJournalQuery(query);

    let state = this.states.get(resource);
    if (!state) {
      state = newState(ResourceCursor.create());
      this.states.set(resource, state);
    }

    if (query.state) return queryState(state, query);

    const requestedAfter = query.after ?? ResourceCursor.empty();
    const generationMismatch =
      !requestedAfter.isEmpty && !requestedAfter.generation.equals(state.head.generation);
    const after = generationMismatch
      ? new ResourceCursor(state.head.generation, 0n)
      : requestedAfter;
    const cursorExpired =
      generationMismatch || after.revision < state.discardedThroughRevision;
    const limit = Math.max(1, Math.min(query.limit ?? 1_000, 10_000));
    const filtered = state.entries.filter((entry) => {
      if (entry.cursor.revision <= after.revision) return false;
      if (query.throughRevision != null && entry.cursor.revision > query.throughRevision)
        return false;
      if (query.fromTime && entry.recordedAt < query.fromTime) return false;
      if (query.toTime && entry.recordedAt > query.toTime) return false;
      // A property is followed through its whole values and its regions alike.
      if (query.kind === ResourceJournalEntryKind.PropertyModified) {
        if (entry.kind === ResourceJournalEntryKind.EventOccurred) return false;
      } else if (query.kind != null && entry.kind !== query.kind) return false;
      if (query.memberIndex != null && entry.memberIndex !== query.memberIndex) return false;
      return true;
    });
    const hasMore = filtered.length > limit;
    const entries = filtered.slice(0, limit);
    const next = entries.at(-1)?.cursor ?? after;
    return {
      oldestAvailable: oldestOf(state),
      highWatermark: state.head,
      next,
      cursorExpired,
      hasMore,
      entries,
    };
  }

  removeJournal(resource: IResource): void {
    this.states.delete(resource);
  }
}
