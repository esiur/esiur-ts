import { describe, expect, it } from "vitest";
import { t } from "../../src/data/descriptors.js";
import { Tensor } from "../../src/data/Tensor.js";
import { TensorRegion } from "../../src/data/TensorRegion.js";
import { Uuid } from "../../src/data/Uuid.js";
import { Resource } from "../../src/resource/Resource.js";
import { Export, Historical, event, type EventSource } from "../../src/resource/decorators.js";
import type { IResource } from "../../src/resource/IResource.js";
import { ResourceCursor } from "../../src/resource/ResourceCursor.js";
import {
  ResourceJournalBuffer,
  ResourceJournalEntryKind,
  type ResourceJournalEntry,
  type ResourceJournalPage,
} from "../../src/resource/ResourceJournal.js";
import { Warehouse } from "../../src/resource/Warehouse.js";
import { MemoryStore } from "../../src/stores/MemoryStore.js";

/**
 * Region entries in a journal (docs/tensor-type.md, "Journaling region updates"): what the
 * bounded journal keeps of a tensor it is given, that nothing it hands out changes afterwards,
 * and what a resource puts into the journal of its store. The sequences of appends shared
 * with the other libraries are in test/conformance/tensor-fixtures.test.ts.
 */

const { PropertyModified, EventOccurred, PropertyRegionModified } = ResourceJournalEntryKind;

const NO_WHOLE_VALUE =
  "A region entry is appended with the whole value of the property, which is recorded " +
  "when the journal holds no whole value for the region to apply to.";

/** A Float32 tensor whose element `i` is `start + i`. */
function f32(shape: number[], start = 0): Tensor {
  const data = new Float32Array(shape.reduce((a, b) => a * b, 1));
  for (let i = 0; i < data.length; i++) data[i] = start + i;
  return new Tensor(t.f32, shape, data);
}

const floats = (value: unknown): number[] => Array.from((value as Tensor).data as Float32Array);

/** A journal of one resource whose property 0 is the tensor `live`, changed in place. */
function journalOf(live: Tensor, maximumEntries?: number, maximumBytes?: number) {
  const journal = new ResourceJournalBuffer(maximumEntries, maximumBytes);
  const resource = {} as IResource;
  const generation = Uuid.newUuid();
  const at = (revision: number): ResourceCursor => new ResourceCursor(generation, BigInt(revision));
  const entry = (revision: number, kind: ResourceJournalEntryKind, value: unknown, memberIndex = 0): ResourceJournalEntry => ({
    cursor: at(revision),
    recordedAt: new Date(Date.UTC(2026, 0, 1) + revision * 1000),
    kind,
    memberIndex,
    value,
  });
  return {
    journal,
    resource,
    at,
    entry,
    append: (item: ResourceJournalEntry, retain = true): boolean => journal.appendJournalEntry(resource, item, retain),
    /** Publishes the whole of `live`. */
    whole: (revision: number): boolean => journal.appendJournalEntry(resource, entry(revision, PropertyModified, live), true),
    /** Changes a region of `live` in place and publishes it, as a node does. */
    change(revision: number, offset: number[], patch: Tensor): boolean {
      const region = new TensorRegion(offset, patch);
      live.assignRegion(region);
      return journal.appendJournalEntry(
        resource,
        { ...entry(revision, PropertyRegionModified, region), wholeValue: live },
        true,
      );
    },
    page: (): ResourceJournalPage => journal.queryJournal(resource),
    state: (throughRevision?: number, memberIndex = 0): ResourceJournalPage =>
      journal.queryJournal(resource, {
        state: true,
        memberIndex,
        throughRevision: throughRevision === undefined ? undefined : BigInt(throughRevision),
      }),
  };
}

describe("a bounded journal given tensors", () => {
  it("takes at least one entry and one byte", () => {
    for (const bound of [0, -1, 1.5, Number.NaN]) {
      expect(() => new ResourceJournalBuffer(bound)).toThrow(RangeError);
      expect(() => new ResourceJournalBuffer(10, bound)).toThrow(RangeError);
    }
    const journal = new ResourceJournalBuffer();
    expect(journal.maximumEntriesPerResource).toBe(10_000);
    expect(journal.maximumBytesPerResource).toBe(64 * 1024 * 1024);
    expect(ResourceJournalBuffer.DefaultMaximumBytesPerResource).toBe(64 * 1024 * 1024);
  });

  it("keeps its own copy of a whole tensor, and any other value as it is", () => {
    const live = f32([2, 2]);
    const j = journalOf(live);
    j.whole(1);
    const list = [1, 2];
    j.append(j.entry(2, PropertyModified, list, 1));

    // The node goes on changing the tensor in place.
    (live.data as Float32Array).fill(9);

    const [tensor, other] = j.page().entries;
    expect(tensor.value).toBeInstanceOf(Tensor);
    expect(tensor.value).not.toBe(live);
    expect((tensor.value as Tensor).data.buffer).not.toBe(live.data.buffer);
    expect(floats(tensor.value)).toEqual([0, 1, 2, 3]);
    expect(other.value).toBe(list);
  });

  it("keeps a region as a region once it holds the whole value, without the whole value that came with it", () => {
    const live = f32([2, 2]);
    const j = journalOf(live);
    j.whole(1);
    j.change(2, [1, 0], f32([1, 2], 10));
    (live.data as Float32Array).fill(9);

    const [, entry] = j.page().entries;
    expect(entry.kind).toBe(PropertyRegionModified);
    expect(entry.value).toBeInstanceOf(TensorRegion);
    expect((entry.value as TensorRegion).offset).toEqual([1, 0]);
    expect(floats((entry.value as TensorRegion).value)).toEqual([10, 11]);
    expect(entry.wholeValue).toBeUndefined();
    expect("wholeValue" in entry).toBe(false);
    expect(floats(j.state().entries[0].value)).toEqual([0, 1, 10, 11]);
  });

  it("records a copy of the whole value for a region of a property it holds no whole value of", () => {
    const live = f32([2, 2]);
    const j = journalOf(live);
    // Never published whole: the journal has nothing the region is part of.
    j.change(1, [0, 0], f32([1, 2], 10));
    j.change(2, [1, 1], f32([1, 1], 20));
    (live.data as Float32Array).fill(9);

    const [first, second] = j.page().entries;
    expect(first.kind).toBe(PropertyModified);
    expect(first.value).not.toBe(live);
    expect(floats(first.value)).toEqual([10, 11, 2, 3]);
    expect(first.wholeValue).toBeUndefined();
    // And from then on it has one.
    expect(second.kind).toBe(PropertyRegionModified);
    expect(floats(j.state(1).entries[0].value)).toEqual([10, 11, 2, 3]);
    expect(floats(j.state(2).entries[0].value)).toEqual([10, 11, 2, 20]);
  });

  it("refuses a region it cannot keep readable, and stays as it was", () => {
    const live = f32([2, 2]);
    const j = journalOf(live);
    j.whole(1);
    j.append(j.entry(2, PropertyModified, "text", 1));

    const before = j.page();
    const refused: ResourceJournalEntry[] = [
      // Outside the whole value held, and no whole value comes with it.
      j.entry(3, PropertyRegionModified, new TensorRegion([2, 0], f32([1, 2]))),
      // After a whole value that is not a tensor.
      j.entry(3, PropertyRegionModified, new TensorRegion([0], f32([1])), 1),
      // Of a property never seen.
      j.entry(3, PropertyRegionModified, new TensorRegion([0], f32([1])), 2),
      // With a whole value that is not a tensor.
      { ...j.entry(3, PropertyRegionModified, new TensorRegion([0], f32([1])), 2), wholeValue: [1, 2, 3] },
    ];
    for (const entry of refused) {
      expect(() => j.append(entry)).toThrow(NO_WHOLE_VALUE);
      expect(() => j.append(entry)).toThrow(TypeError);
    }
    expect(() => j.append(j.entry(3, PropertyRegionModified, f32([1, 2])))).toThrow(
      "The value of a region entry is a TensorRegion.",
    );

    // The head has not moved and nothing was added.
    const after = j.page();
    expect(after.highWatermark.equals(j.at(2))).toBe(true);
    expect(after.entries).toEqual(before.entries);
    expect(j.state(undefined, 2).entries).toHaveLength(0);
    expect(j.state(undefined, 1).entries[0].value).toBe("text");

    // So the revision is still free, and what the journal knew of the property is unchanged:
    // a region of the tensor it holds is kept as a region.
    expect(j.change(3, [1, 0], f32([1, 2], 10))).toBe(true);
    expect(j.page().entries.map((entry) => entry.kind)).toEqual([PropertyModified, PropertyModified, PropertyRegionModified]);
    // The same revision twice is not an error: it is refused, as it always was.
    expect(j.change(3, [1, 0], f32([1, 2], 10))).toBe(false);
  });

  it("only moves the head for an entry that is not retained", () => {
    const j = journalOf(f32([2, 2]));
    // Not looked at: a region of a property that keeps no history comes with whatever it has.
    expect(j.append(j.entry(1, PropertyRegionModified, new TensorRegion([0], f32([1]))), false)).toBe(true);
    expect(j.append(j.entry(2, PropertyModified, f32([3])), false)).toBe(true);
    const page = j.page();
    expect(page.entries).toHaveLength(0);
    expect(page.highWatermark.equals(j.at(2))).toBe(true);
    expect(page.cursorExpired).toBe(false);
    // Nothing was remembered of the property either.
    expect(j.state().entries).toHaveLength(0);
    expect(() => j.append(j.entry(3, PropertyRegionModified, new TensorRegion([0], f32([1]))))).toThrow(NO_WHOLE_VALUE);
  });

  it("never changes an entry it has handed out, whatever is appended or discarded afterwards", () => {
    const live = f32([2, 2]);
    const j = journalOf(live, 2);
    j.whole(1);
    j.change(2, [0, 0], f32([1, 2], 10));

    const [whole, region] = j.page().entries;
    const state = j.state().entries[0].value as Tensor;
    expect(floats(whole.value)).toEqual([0, 1, 2, 3]);
    expect(floats(state)).toEqual([10, 11, 2, 3]);
    expect(state).not.toBe(whole.value);

    // The whole value is discarded and becomes what the regions apply to; then the regions
    // after it are discarded one by one and written into it.
    j.change(3, [1, 0], f32([1, 2], 20));
    j.change(4, [0, 1], f32([2, 1], 30));
    j.change(5, [0, 0], f32([1, 1], 40));
    expect(j.page().oldestAvailable.equals(j.at(4))).toBe(true);
    expect(floats(live)).toEqual([40, 30, 20, 31]);

    expect(floats(whole.value)).toEqual([0, 1, 2, 3]);
    expect(floats((region.value as TensorRegion).value)).toEqual([10, 11]);
    expect((region.value as TensorRegion).offset).toEqual([0, 0]);
    expect(floats(state)).toEqual([10, 11, 2, 3]);
  });

  it("never changes a state it has handed out, and never hands out the tensor it writes into", () => {
    const live = f32([2, 2]);
    const j = journalOf(live, 2);
    j.whole(1);
    j.change(2, [0, 0], f32([1, 2], 10));
    j.change(3, [1, 0], f32([1, 2], 20));
    j.change(4, [0, 1], f32([2, 1], 30));
    j.change(5, [0, 0], f32([1, 1], 40));

    // Revisions 1 to 3 are discarded. The state through 3 is all of them together, which
    // is the tensor the journal keeps and writes the next discarded region into.
    expect(j.state(2).cursorExpired).toBe(true);
    const through3 = j.state(3);
    const through4 = j.state(4);
    const atHead = j.state();
    expect(through3.cursorExpired).toBe(false);
    expect(through3.entries[0].cursor.equals(j.at(3))).toBe(true);
    expect(floats(through3.entries[0].value)).toEqual([10, 11, 20, 21]);
    expect(floats(through4.entries[0].value)).toEqual([10, 30, 20, 31]);
    expect(floats(atHead.entries[0].value)).toEqual([40, 30, 20, 31]);
    expect(atHead.entries[0].cursor.equals(j.at(5))).toBe(true);
    // Each answer is its own tensor.
    expect(j.state(3).entries[0].value).not.toBe(through3.entries[0].value);
    expect(j.state().entries[0].value).not.toBe(atHead.entries[0].value);

    // Two more regions: revisions 4 and 5 are written into the kept tensor.
    j.change(6, [1, 0], f32([1, 1], 50));
    j.change(7, [1, 1], f32([1, 1], 60));
    expect(floats(live)).toEqual([40, 30, 50, 60]);
    expect(j.state(4).cursorExpired).toBe(true);
    expect(floats(j.state(5).entries[0].value)).toEqual([40, 30, 20, 31]);
    expect(floats(j.state().entries[0].value)).toEqual([40, 30, 50, 60]);

    expect(floats(through3.entries[0].value)).toEqual([10, 11, 20, 21]);
    expect(floats(through4.entries[0].value)).toEqual([10, 30, 20, 31]);
    expect(floats(atHead.entries[0].value)).toEqual([40, 30, 20, 31]);

    // A whole value that is discarded replaces the kept tensor as it is; it was handed out
    // before, so the region discarded after it is written into a copy.
    j.whole(8);
    const handed = j.page().entries.find((entry) => entry.cursor.equals(j.at(8)))!.value;
    j.change(9, [0, 0], f32([2, 2], 70));
    j.change(10, [0, 0], f32([1, 1], 80));
    j.change(11, [0, 1], f32([1, 1], 90));
    expect(j.page().oldestAvailable.equals(j.at(10))).toBe(true);
    expect(floats(handed)).toEqual([40, 30, 50, 60]);
    expect(floats(j.state(9).entries[0].value)).toEqual([70, 71, 72, 73]);
    expect(floats(j.state().entries[0].value)).toEqual([80, 90, 72, 73]);
  });

  it("counts the bytes of whole values and regions, and keeps an entry larger than the bound as the state", () => {
    const live = f32([4, 4]);
    // 64 bytes: the tensor alone.
    const j = journalOf(live, 100, 64);
    j.whole(1);
    expect(j.page().entries).toHaveLength(1);
    // One more row is 16 bytes too many: the whole value goes.
    j.change(2, [0, 0], f32([1, 4], 10));
    expect(j.page().entries.map((entry) => entry.cursor.revision)).toEqual([2n]);
    // An event has no tensor bytes.
    j.append(j.entry(3, EventOccurred, "tick"));
    expect(j.page().entries.map((entry) => entry.cursor.revision)).toEqual([2n, 3n]);

    // 144 bytes at once: it is discarded as it is appended, with everything before it.
    const larger = f32([6, 6], 100);
    j.append(j.entry(4, PropertyModified, larger));
    const page = j.page();
    expect(page.entries).toHaveLength(0);
    expect(page.cursorExpired).toBe(true);
    expect(page.oldestAvailable.equals(j.at(4))).toBe(true);
    expect(j.journal.queryJournal(j.resource, { after: j.at(4) }).cursorExpired).toBe(false);
    expect(j.state(3).cursorExpired).toBe(true);
    // And it lives on as the state, which later regions apply to.
    (larger.data as Float32Array).fill(0);
    expect(floats(j.state().entries[0].value)).toEqual(floats(f32([6, 6], 100)));
    expect(
      j.append({
        ...j.entry(5, PropertyRegionModified, new TensorRegion([5, 0], f32([1, 6], -6))),
        wholeValue: larger,
      }),
    ).toBe(true);
    expect(j.page().entries.map((entry) => entry.kind)).toEqual([PropertyRegionModified]);
    expect(floats(j.state().entries[0].value).slice(28)).toEqual([128, 129, -6, -5, -4, -3, -2, -1]);
  });

  it("selects whole values and regions with `PropertyModified`, and keeps properties and events apart", () => {
    const live = f32([2, 2]);
    const j = journalOf(live);
    j.whole(1);
    j.append(j.entry(2, EventOccurred, "started"));
    j.change(3, [0, 0], f32([1, 2], 10));
    j.append(j.entry(4, PropertyModified, "label", 1));
    j.append(j.entry(5, EventOccurred, "moved", 1));

    const revisions = (query: Parameters<ResourceJournalBuffer["queryJournal"]>[1]): bigint[] =>
      j.journal.queryJournal(j.resource, query).entries.map((entry) => entry.cursor.revision);
    expect(revisions({ kind: PropertyModified })).toEqual([1n, 3n, 4n]);
    expect(revisions({ kind: PropertyModified, memberIndex: 0 })).toEqual([1n, 3n]);
    expect(revisions({ kind: EventOccurred })).toEqual([2n, 5n]);
    expect(revisions({ kind: EventOccurred, memberIndex: 0 })).toEqual([2n]);
    expect(revisions({ memberIndex: 0 })).toEqual([1n, 2n, 3n]);
    // The state of property 0 does not see the event 0, and the state of property 1 is a text.
    expect(floats(j.state(2).entries[0].value)).toEqual([0, 1, 2, 3]);
    expect(j.state(2).entries[0].cursor.equals(j.at(1))).toBe(true);
    expect(j.state(undefined, 1).entries[0].value).toBe("label");
    expect(j.state(3, 1).entries).toHaveLength(0);
    expect(j.state(3, 1).cursorExpired).toBe(false);

    expect(() => j.journal.queryJournal(j.resource, { kind: PropertyRegionModified })).toThrow(
      "`PropertyRegionModified` is not a journal filter; `PropertyModified` selects whole values and regions.",
    );
    expect(() => j.journal.queryJournal(j.resource, { state: true })).toThrow(
      "A state query names one property with `MemberIndex`.",
    );
    // A state query ignores the kind, so that one is not refused.
    expect(
      j.journal.queryJournal(j.resource, { state: true, memberIndex: 0, kind: PropertyRegionModified }).entries,
    ).toHaveLength(1);
  });
});

class Field extends Resource {
  @Export(t.tensor(t.f32, [null, 2])) @Historical() accessor trail: Tensor | null = null;
  @Export(t.tensor(t.f32)) accessor scratch: Tensor | null = null;
  @Export(t.string) @Historical() accessor label = "";
  @Export(t.i32) @Historical() moved: EventSource<number> = event<number>();

  /** Change one row of `trail` in place and publish it as a region. */
  setRow(row: number, value: number): void {
    (this.trail!.data as Float32Array).fill(value, row * 2, row * 2 + 2);
    this.instance!.modifiedRegion("trail", [row, 0], [1, 2]);
  }
}

async function field(journal?: ResourceJournalBuffer): Promise<Field> {
  const warehouse = new Warehouse();
  await warehouse.put("sys", new MemoryStore(journal));
  const resource = await warehouse.put("sys/field", new Field());
  await warehouse.open();
  return resource;
}

describe("a resource with a historical tensor property", () => {
  it("journals a region as a region, and the journal gives the state at every revision", async () => {
    const resource = await field();
    const instance = resource.instance!;
    const index = (name: string): number => instance.definition.getPropertyByName(name)!.index;
    const trail = index("trail");
    // Properties and events are numbered separately.
    expect(instance.definition.getEventByName("moved")!.index).toBe(trail);

    resource.trail = f32([3, 2]); // 1
    resource.moved.emit(1); // 2
    resource.setRow(1, 10); // 3
    resource.scratch = f32([2]); // 4, not historical
    (resource.scratch!.data as Float32Array)[0] = 5;
    instance.modifiedRegion("scratch", [0], [1]); // 5, not historical
    resource.label = "x"; // 6
    resource.setRow(2, 20); // 7
    expect(instance.cursor.revision).toBe(7n);

    // Changed in place without a word: the journal must not follow.
    const live = resource.trail!;
    (live.data as Float32Array).fill(-1);

    const page = instance.queryJournal();
    expect(page.entries.map((entry) => [entry.cursor.revision, entry.kind, entry.memberIndex])).toEqual([
      [1n, PropertyModified, trail],
      [2n, EventOccurred, trail],
      [3n, PropertyRegionModified, trail],
      [6n, PropertyModified, index("label")],
      [7n, PropertyRegionModified, trail],
    ]);
    expect(page.entries.every((entry) => entry.wholeValue === undefined)).toBe(true);
    expect(page.entries[0].value).not.toBe(live);
    const region = page.entries[2].value as TensorRegion;
    expect(region).toBeInstanceOf(TensorRegion);
    expect(region.offset).toEqual([1, 0]);
    expect(region.value.shape).toEqual([1, 2]);
    expect(floats(region.value)).toEqual([10, 10]);
    expect(
      instance
        .queryJournal({ kind: PropertyModified, memberIndex: trail })
        .entries.map((entry) => entry.cursor.revision),
    ).toEqual([1n, 3n, 7n]);

    const state = (throughRevision?: bigint, memberIndex = trail): ResourceJournalPage =>
      instance.queryJournal({ state: true, memberIndex, throughRevision });
    const expected: Array<[bigint | undefined, bigint, number[]]> = [
      [1n, 1n, [0, 1, 2, 3, 4, 5]],
      [2n, 1n, [0, 1, 2, 3, 4, 5]],
      [3n, 3n, [0, 1, 10, 10, 4, 5]],
      [6n, 3n, [0, 1, 10, 10, 4, 5]],
      [7n, 7n, [0, 1, 10, 10, 20, 20]],
      [8n, 7n, [0, 1, 10, 10, 20, 20]],
      [undefined, 7n, [0, 1, 10, 10, 20, 20]],
    ];
    for (const [through, revision, elements] of expected) {
      const answer = state(through);
      expect(answer.cursorExpired).toBe(false);
      expect(answer.hasMore).toBe(false);
      expect(answer.next.revision).toBe(through === undefined || through > 7n ? 7n : through);
      expect(answer.entries).toHaveLength(1);
      expect(answer.entries[0].kind).toBe(PropertyModified);
      expect(answer.entries[0].memberIndex).toBe(trail);
      expect(answer.entries[0].cursor.revision).toBe(revision);
      expect(answer.entries[0].recordedAt).toBe(
        page.entries.find((entry) => entry.cursor.revision === revision)!.recordedAt,
      );
      expect((answer.entries[0].value as Tensor).shape).toEqual([3, 2]);
      expect(floats(answer.entries[0].value)).toEqual(elements);
    }
    // No change of the property up to there: no entry, and not expired.
    expect(state(0n).entries).toHaveLength(0);
    expect(state(0n).cursorExpired).toBe(false);
    expect(state(5n, index("label")).entries).toHaveLength(0);
    expect(state(6n, index("label")).entries[0].value).toBe("x");
  });

  it("records the whole value for the first region of a tensor that was never published whole", async () => {
    const resource = await field();
    const instance = resource.instance!;
    // Set without a notification, as the initial value of a property is.
    const tensor = f32([2, 2]);
    resource.instance = undefined;
    resource.trail = tensor;
    resource.instance = instance;

    resource.setRow(0, 7);
    resource.setRow(1, 8);
    (tensor.data as Float32Array).fill(-1);

    const page = instance.queryJournal();
    expect(page.entries.map((entry) => entry.kind)).toEqual([PropertyModified, PropertyRegionModified]);
    expect(page.entries[0].value).not.toBe(tensor);
    expect(floats(page.entries[0].value)).toEqual([7, 7, 2, 3]);
    expect(floats((page.entries[1].value as TensorRegion).value)).toEqual([8, 8]);
    expect(floats(instance.queryJournal({ state: true, memberIndex: 0 }).entries[0].value)).toEqual([7, 7, 8, 8]);
  });

  it("reports a state before the reachable range as expired", async () => {
    const resource = await field(new ResourceJournalBuffer(2));
    const instance = resource.instance!;
    resource.trail = f32([2, 2]); // 1
    resource.setRow(0, 10); // 2
    resource.setRow(1, 20); // 3
    resource.setRow(0, 30); // 4

    const state = (throughRevision?: bigint): ResourceJournalPage =>
      instance.queryJournal({ state: true, memberIndex: 0, throughRevision });
    expect(state(1n).cursorExpired).toBe(true);
    expect(state(1n).entries).toHaveLength(0);
    expect(state(1n).next.revision).toBe(1n);
    expect(state(2n).cursorExpired).toBe(false);
    expect(floats(state(2n).entries[0].value)).toEqual([10, 10, 2, 3]);
    expect(state(2n).entries[0].cursor.revision).toBe(2n);
    expect(floats(state(3n).entries[0].value)).toEqual([10, 10, 20, 20]);
    expect(floats(state().entries[0].value)).toEqual([30, 30, 20, 20]);
    expect(state().oldestAvailable.revision).toBe(3n);
  });

  it("refuses the queries a journal does not answer, in the words every store uses", async () => {
    const resource = await field();
    const instance = resource.instance!;
    resource.trail = f32([2, 2]);

    const refusal = (query: Parameters<typeof instance.queryJournal>[0]): Error => {
      try {
        instance.queryJournal(query);
      } catch (error) {
        return error as Error;
      }
      throw new Error("The query was answered.");
    };

    expect(refusal({ state: true }).message).toBe("A state query names one property with `MemberIndex`.");
    expect(refusal({ state: true })).toBeInstanceOf(RangeError);
    expect(refusal({ kind: PropertyRegionModified }).message).toBe(
      "`PropertyRegionModified` is not a journal filter; `PropertyModified` selects whole values and regions.",
    );
    expect(refusal({ kind: PropertyRegionModified, memberIndex: 0 })).toBeInstanceOf(RangeError);

    // A state is the state of a historical property.
    expect(refusal({ state: true, memberIndex: 9 }).message).toBe(
      `\`${instance.definition.className}\` has no property with index 9.`,
    );
    expect(refusal({ state: true, memberIndex: 9 })).toBeInstanceOf(RangeError);
    expect(refusal({ state: true, memberIndex: 1 }).message).toBe(
      "Property `scratch` is not historical, so the journal holds no state of it.",
    );
    // The check of the query comes first.
    expect(refusal({ state: true, kind: PropertyRegionModified }).message).toBe(
      "A state query names one property with `MemberIndex`.",
    );
    // A following query of a property that is not historical is answered: with nothing.
    expect(instance.queryJournal({ memberIndex: 1 }).entries).toHaveLength(0);
    expect(instance.definition.className).toBe("Field");
  });
});
