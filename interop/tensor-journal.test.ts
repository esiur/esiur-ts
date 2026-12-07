import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import type { AsyncException } from "../src/core/AsyncException.js";
import { ErrorType } from "../src/core/ErrorType.js";
import { ExceptionCode } from "../src/core/ExceptionCode.js";
import { t } from "../src/data/descriptors.js";
import { Tensor } from "../src/data/Tensor.js";
import { TensorRegion } from "../src/data/TensorRegion.js";
import { u8, u64 } from "../src/data/widths.js";
import { EpPacketRequest } from "../src/net/packets/EpPacketRequest.js";
import { EpConnection } from "../src/protocol/EpConnection.js";
import type { EpResource } from "../src/protocol/EpResource.js";
import type { IResource } from "../src/resource/IResource.js";
import { ResourceCursor } from "../src/resource/ResourceCursor.js";
import {
  ResourceJournalEntryKind,
  type ResourceJournalEntry,
  type ResourceJournalPage,
  type ResourceJournalQuery,
} from "../src/resource/ResourceJournal.js";
import { FileJournalStore } from "./FileJournalStore.js";

const { PropertyModified, EventOccurred, PropertyRegionModified } = ResourceJournalEntryKind;

const NOT_A_FILTER =
  "`PropertyRegionModified` is not a journal filter; `PropertyModified` selects whole values and regions.";
const NO_MEMBER = "A state query names one property with `MemberIndex`.";

const floats = (value: unknown): number[] => Array.from((value as Tensor).data as Float32Array);

/** Why a request failed. */
async function failure(reply: PromiseLike<unknown>): Promise<AsyncException> {
  try {
    await reply;
  } catch (error) {
    return error as AsyncException;
  }
  throw new Error("The request was answered.");
}

/**
 * The journal of a tensor property between the TypeScript client and the real C# node
 * (docs/tensor-type.md, "Journaling region updates"). The node is interop/JournalProbe.cs, in a
 * store that keeps four journal entries of a resource. The shared vectors pin the bytes of a
 * reply and what a bounded journal retains; this pins that a C# node answers a TypeScript
 * reader with them over a connection.
 */
describe("cross-language tensor journal: TS client ↔ C# Esiur server", () => {
  const configuredPort = process.env.ESIUR_INTEROP_PORT;
  const endpoint = configuredPort == null ? "ws://127.0.0.1" : `ws://127.0.0.1:${configuredPort}`;

  it("reads whole values and regions, the state at every revision, and what the C# journal refuses", async () => {
    const client = await EpConnection.connect(endpoint);
    // No stub: the definition is the one the C# node gives, with its names and its indexes.
    const attached = (await client.get("hist/journal")) as unknown as EpResource;
    const probe = client.getAttachedResource(attached.instanceId)!;
    const definition = probe.template;
    const named = <T extends { name: string; index: number }>(members: T[], name: string): T => {
      const member = members.find((candidate) => candidate.name.toLowerCase() === name.toLowerCase());
      if (!member) throw new Error(`The C# node has no member ${name}.`);
      return member;
    };
    const trail = named(definition.properties, "trail");
    const scratch = named(definition.properties, "scratch");
    const marked = named(definition.events, "marked");
    expect(trail.historical).toBe(true);
    expect(scratch.historical).toBe(false);
    const call = (name: string, ...args: unknown[]): PromiseLike<unknown> =>
      probe.invoke(named(definition.functions, name).index, args);
    const query = (journalQuery: ResourceJournalQuery): PromiseLike<ResourceJournalPage> =>
      probe.queryJournal(journalQuery);
    const state = (throughRevision?: bigint): PromiseLike<ResourceJournalPage> =>
      query({ state: true, memberIndex: trail.index, throughRevision });
    const age = (): bigint => BigInt(probe.getAge(trail.index));

    // A whole value, an event, a region, a region of the property that keeps no history, a region.
    await call("ResetTrail", 2);
    await waitFor(() => (probe.getResourceProperty<Tensor>(trail.index)?.shape[0] ?? 0) === 2 && age() > 0n);
    const a = age();
    const generation = probe.cursor.generation;
    const before = new ResourceCursor(generation, a - 1n);
    await call("Mark", "one"); // a + 1
    await call("SetTrailRow", 0, 7); // a + 2
    await call("FillScratch", 5); // a + 3: takes a revision and leaves nothing
    await call("SetTrailRow", 1, 8); // a + 4
    await waitFor(() => age() === a + 4n);
    expect(floats(probe.getResourceProperty(trail.index))).toEqual([7, 7, 8, 8]);

    // ---- the entries ----
    const page = await query({ after: before });
    expect(page.hasMore).toBe(false);
    expect(page.highWatermark.revision).toBe(a + 4n);
    expect(page.highWatermark.generation.equals(generation)).toBe(true);
    expect(page.entries.map((entry) => [entry.cursor.revision - a, entry.kind, entry.memberIndex])).toEqual([
      [0n, PropertyModified, trail.index],
      [1n, EventOccurred, marked.index],
      [2n, PropertyRegionModified, trail.index],
      [4n, PropertyRegionModified, trail.index],
    ]);
    const [whole, event, first, second] = page.entries;
    expect(whole.value).toBeInstanceOf(Tensor);
    expect((whole.value as Tensor).element).toBe(t.f32.identifier);
    expect((whole.value as Tensor).shape).toEqual([2, 2]);
    expect(floats(whole.value)).toEqual([0, 1, 2, 3]);
    expect(event.value).toBe("one");
    for (const entry of [first, second]) {
      expect(entry.value).toBeInstanceOf(TensorRegion);
      const region = entry.value as TensorRegion;
      expect(region.value.element).toBe(t.f32.identifier);
      expect(region.value.shape).toEqual([1, 2]);
      expect(region.value.data).toBeInstanceOf(Float32Array);
    }
    expect((first.value as TensorRegion).offset).toEqual([0, 0]);
    expect(floats((first.value as TensorRegion).value)).toEqual([7, 7]);
    expect((second.value as TensorRegion).offset).toEqual([1, 0]);
    expect(floats((second.value as TensorRegion).value)).toEqual([8, 8]);
    expect(page.entries.every((entry) => entry.cursor.generation.equals(generation))).toBe(true);
    expect(page.entries.every((entry) => entry.recordedAt.getTime() > Date.now() - 60_000)).toBe(true);

    // `PropertyModified` selects the whole values and the regions of a property, not the event
    // that has the same index.
    const followed = await query({ after: before, kind: PropertyModified, memberIndex: trail.index });
    expect(followed.entries.map((entry) => [entry.cursor.revision - a, entry.kind])).toEqual([
      [0n, PropertyModified],
      [2n, PropertyRegionModified],
      [4n, PropertyRegionModified],
    ]);
    const events = await query({ after: before, kind: EventOccurred });
    expect(events.entries.map((entry) => entry.value)).toEqual(["one"]);

    // ---- the state at every revision ----
    const states: Array<[bigint | undefined, bigint, number[]]> = [
      [a, 0n, [0, 1, 2, 3]],
      [a + 1n, 0n, [0, 1, 2, 3]],
      [a + 2n, 2n, [7, 7, 2, 3]],
      [a + 3n, 2n, [7, 7, 2, 3]],
      [a + 4n, 4n, [7, 7, 8, 8]],
      [a + 100n, 4n, [7, 7, 8, 8]],
      [undefined, 4n, [7, 7, 8, 8]],
    ];
    for (const [through, revision, elements] of states) {
      const answer = await state(through);
      expect(answer.cursorExpired).toBe(false);
      expect(answer.hasMore).toBe(false);
      expect(answer.highWatermark.revision).toBe(a + 4n);
      expect(answer.next.revision).toBe(through === undefined || through > a + 4n ? a + 4n : through);
      expect(answer.next.generation.equals(generation)).toBe(true);
      expect(answer.entries).toHaveLength(1);
      const [entry] = answer.entries;
      expect(entry.kind).toBe(PropertyModified);
      expect(entry.memberIndex).toBe(trail.index);
      expect(entry.cursor.revision).toBe(a + revision);
      // The time of the change that produced the value.
      expect(entry.recordedAt).toEqual(page.entries.find((item) => item.cursor.revision === a + revision)!.recordedAt);
      expect(entry.value).toBeInstanceOf(Tensor);
      expect((entry.value as Tensor).shape).toEqual([2, 2]);
      expect(floats(entry.value)).toEqual(elements);
    }

    // ---- a request without the tenth argument asks for the entries ----
    // Those of the property: the eighth argument names it.
    const raw = async (...tenth: unknown[]): Promise<unknown[][]> => {
      const reply = (await client.sendRequest(
        EpPacketRequest.QueryResourceJournal,
        probe.instanceId,
        generation.data,
        u64(a - 1n),
        null,
        null,
        null,
        null,
        u8(trail.index),
        1000,
        ...tenth,
      )) as unknown[];
      expect(reply).toHaveLength(9);
      return reply[8] as unknown[][];
    };
    for (const tenth of [[], [false]]) {
      const entries = await raw(...tenth);
      expect(entries.map((entry) => Number(entry[3]))).toEqual([
        PropertyModified,
        PropertyRegionModified,
        PropertyRegionModified,
      ]);
      // A region is the list of the offset and the tensor.
      const region = entries[1][5] as unknown[];
      expect(region).toHaveLength(2);
      expect(Array.from(region[0] as ArrayLike<number>, Number)).toEqual([0, 0]);
      expect(floats(region[1])).toEqual([7, 7]);
    }
    const asked = await raw(true);
    expect(asked).toHaveLength(1);
    expect(Number(asked[0][3])).toBe(PropertyModified);
    expect(floats(asked[0][5])).toEqual([7, 7, 8, 8]);

    // ---- before the reachable range ----
    // Three more regions. The node keeps four entries: a + 4 to a + 7. The whole value, the event
    // and the first region are discarded, and the state through a + 2 is what the rest applies to.
    await call("SetTrailRow", 0, 9); // a + 5
    await call("SetTrailRow", 1, 10); // a + 6
    await call("SetTrailRow", 0, 11); // a + 7
    await waitFor(() => age() === a + 7n);

    for (const through of [a - 1n, a, a + 1n]) {
      const expired = await state(through);
      expect(expired.cursorExpired).toBe(true);
      expect(expired.entries).toHaveLength(0);
      expect(expired.next.revision).toBe(through);
      expect(expired.oldestAvailable.revision).toBe(a + 4n);
      expect(expired.highWatermark.revision).toBe(a + 7n);
    }
    const reachable: Array<[bigint | undefined, bigint, number[]]> = [
      [a + 2n, 2n, [7, 7, 2, 3]],
      [a + 3n, 2n, [7, 7, 2, 3]],
      [a + 4n, 4n, [7, 7, 8, 8]],
      [a + 5n, 5n, [9, 9, 8, 8]],
      [a + 6n, 6n, [9, 9, 10, 10]],
      [a + 7n, 7n, [11, 11, 10, 10]],
      [undefined, 7n, [11, 11, 10, 10]],
    ];
    for (const [through, revision, elements] of reachable) {
      const answer = await state(through);
      expect(answer.cursorExpired).toBe(false);
      expect(answer.entries).toHaveLength(1);
      expect(answer.entries[0].cursor.revision).toBe(a + revision);
      expect(floats(answer.entries[0].value)).toEqual(elements);
    }
    // The state through a + 2 keeps the time of the region that was discarded.
    expect((await state(a + 2n)).entries[0].recordedAt).toEqual(first.recordedAt);

    // The entries from a cursor that was discarded: expired, and only regions are left.
    const late = await query({ after: before });
    expect(late.cursorExpired).toBe(true);
    expect(late.oldestAvailable.revision).toBe(a + 4n);
    expect(late.entries.map((entry) => [entry.cursor.revision - a, entry.kind])).toEqual([
      [4n, PropertyRegionModified],
      [5n, PropertyRegionModified],
      [6n, PropertyRegionModified],
      [7n, PropertyRegionModified],
    ]);
    expect((await query({ after: new ResourceCursor(generation, a + 2n) })).cursorExpired).toBe(false);

    // ---- what the journal refuses ----
    const refusals: Array<[ResourceJournalQuery, string | RegExp]> = [
      // The state of a property that keeps no history. The name is the node's.
      [{ state: true, memberIndex: scratch.index }, `Property \`${scratch.name}\` is not historical, so the journal holds no state of it.`],
      [{ state: true, memberIndex: 200 }, /^`[\w.]*JournalProbe` has no property with index 200\.$/],
      [{ state: true }, NO_MEMBER],
      [{ state: true, kind: PropertyRegionModified }, NO_MEMBER],
      [{ kind: PropertyRegionModified }, NOT_A_FILTER],
      [{ kind: PropertyRegionModified, memberIndex: trail.index }, NOT_A_FILTER],
    ];
    for (const [journalQuery, message] of refusals) {
      const refused = await failure(query(journalQuery));
      if (typeof message === "string") expect(refused.message).toBe(message);
      else expect(refused.message).toMatch(message);
      expect(refused.type).toBe(ErrorType.Exception);
      expect(refused.code).toBe(ExceptionCode.GeneralFailure);
    }
    expect(scratch.name.toLowerCase()).toBe("scratch");
    // And it goes on answering: a state query ignores the kind.
    expect(
      (await query({ state: true, memberIndex: trail.index, kind: PropertyRegionModified })).entries,
    ).toHaveLength(1);

    client.close();
  });
});

/**
 * The file store of the phone tracker (interop/FileJournalStore.ts) keeps no regions: it records
 * a region as the whole value that comes with it. No C# node takes part here.
 */
describe("the file journal store given tensors", () => {
  const directories: string[] = [];
  afterEach(() => {
    for (const directory of directories.splice(0)) rmSync(directory, { recursive: true, force: true });
  });

  function setUp(maximumEntries?: number) {
    const directory = mkdtempSync(join(tmpdir(), "esiur-tensor-journal-"));
    directories.push(directory);
    const file = join(directory, "journal.json");
    const resource = {} as IResource;
    const journal = new FileJournalStore(file, (value) => value, maximumEntries);
    const head = journal.openJournal(resource, "sys/field", ResourceCursor.empty());
    const at = (revision: number): ResourceCursor => new ResourceCursor(head.generation, BigInt(revision));
    const entry = (revision: number, kind: ResourceJournalEntryKind, value: unknown, memberIndex = 0): ResourceJournalEntry => ({
      cursor: at(revision),
      recordedAt: new Date(Date.UTC(2026, 0, 1) + revision * 1000),
      kind,
      memberIndex,
      value,
    });
    const live = new Tensor(t.f32, [2, 2], Float32Array.of(0, 1, 2, 3));
    return {
      file,
      journal,
      resource,
      at,
      entry,
      live,
      /** Changes a row of `live` in place and appends the region with the whole value. */
      setRow(revision: number, row: number, value: number): boolean {
        const region = new TensorRegion([row, 0], new Tensor(t.f32, [1, 2], Float32Array.of(value, value)));
        live.assignRegion(region);
        return journal.appendJournalEntry(resource, { ...entry(revision, PropertyRegionModified, region), wholeValue: live }, true);
      },
      state: (store: FileJournalStore, target: IResource, throughRevision?: number): ResourceJournalPage =>
        store.queryJournal(target, {
          state: true,
          memberIndex: 0,
          throughRevision: throughRevision === undefined ? undefined : BigInt(throughRevision),
        }),
    };
  }

  it("records a region as a copy of the whole value, and gives the state at every revision", () => {
    const s = setUp();
    expect(s.journal.appendJournalEntry(s.resource, s.entry(1, PropertyModified, s.live), true)).toBe(true);
    expect(s.journal.appendJournalEntry(s.resource, s.entry(2, EventOccurred, "tick"), true)).toBe(true);
    expect(s.setRow(3, 0, 7)).toBe(true);
    expect(s.setRow(4, 1, 8)).toBe(true);
    (s.live.data as Float32Array).fill(-1);

    const check = (store: FileJournalStore, resource: IResource): void => {
      const page = store.queryJournal(resource);
      expect(page.entries.map((entry) => [entry.cursor.revision, entry.kind])).toEqual([
        [1n, PropertyModified],
        [2n, EventOccurred],
        [3n, PropertyModified],
        [4n, PropertyModified],
      ]);
      expect(page.entries.every((entry) => entry.wholeValue === undefined)).toBe(true);
      expect(page.entries.every((entry) => entry.value !== s.live)).toBe(true);
      expect(floats(page.entries[0].value)).toEqual([0, 1, 2, 3]);
      expect(floats(page.entries[2].value)).toEqual([7, 7, 2, 3]);
      expect(floats(page.entries[3].value)).toEqual([7, 7, 8, 8]);
      // `PropertyModified` selects every change of the property.
      expect(
        store
          .queryJournal(resource, { kind: PropertyModified, memberIndex: 0 })
          .entries.map((entry) => entry.cursor.revision),
      ).toEqual([1n, 3n, 4n]);

      const expected: Array<[number | undefined, bigint, number[]]> = [
        [1, 1n, [0, 1, 2, 3]],
        [2, 1n, [0, 1, 2, 3]],
        [3, 3n, [7, 7, 2, 3]],
        [4, 4n, [7, 7, 8, 8]],
        [9, 4n, [7, 7, 8, 8]],
        [undefined, 4n, [7, 7, 8, 8]],
      ];
      for (const [through, revision, elements] of expected) {
        const answer = s.state(store, resource, through);
        expect(answer.cursorExpired).toBe(false);
        expect(answer.hasMore).toBe(false);
        expect(answer.next.revision).toBe(BigInt(Math.min(through ?? 4, 4)));
        expect(answer.entries).toHaveLength(1);
        expect(answer.entries[0].kind).toBe(PropertyModified);
        expect(answer.entries[0].cursor.revision).toBe(revision);
        expect(answer.entries[0].value).toBeInstanceOf(Tensor);
        expect((answer.entries[0].value as Tensor).shape).toEqual([2, 2]);
        expect(floats(answer.entries[0].value)).toEqual(elements);
      }
      expect(s.state(store, resource, 0).entries).toHaveLength(0);
      expect(s.state(store, resource, 0).cursorExpired).toBe(false);

      expect(() => store.queryJournal(resource, { kind: PropertyRegionModified })).toThrow(NOT_A_FILTER);
      expect(() => store.queryJournal(resource, { state: true })).toThrow(NO_MEMBER);
    };
    check(s.journal, s.resource);

    // And after a restart: the tensors come back from the file.
    const restarted = new FileJournalStore(s.file, (value) => value);
    const resource = {} as IResource;
    expect(restarted.openJournal(resource, "sys/field", ResourceCursor.empty()).equals(s.at(4))).toBe(true);
    check(restarted, resource);
  });

  it("refuses a region that comes without the whole value, and stays as it was", () => {
    const s = setUp();
    s.journal.appendJournalEntry(s.resource, s.entry(1, PropertyModified, s.live), true);
    const region = new TensorRegion([0, 0], new Tensor(t.f32, [1, 2], Float32Array.of(7, 7)));
    expect(() => s.journal.appendJournalEntry(s.resource, s.entry(2, PropertyRegionModified, region), true)).toThrow(TypeError);
    expect(s.journal.queryJournal(s.resource).highWatermark.equals(s.at(1))).toBe(true);
    expect(s.journal.pending(s.resource)).toBe(1);
    // Not retained: only the head moves.
    expect(s.journal.appendJournalEntry(s.resource, s.entry(2, PropertyRegionModified, region), false)).toBe(true);
    expect(s.journal.pending(s.resource)).toBe(1);
  });

  it("answers the state from what it removed last, and expires the states before it", () => {
    const s = setUp(2);
    s.journal.appendJournalEntry(s.resource, s.entry(1, PropertyModified, s.live), true);
    s.setRow(2, 0, 7);
    s.setRow(3, 1, 8); // revision 1 is discarded
    s.journal.appendJournalEntry(s.resource, s.entry(4, EventOccurred, "tick"), true); // revision 2 is discarded

    expect(s.state(s.journal, s.resource, 1).cursorExpired).toBe(true);
    expect(s.state(s.journal, s.resource, 1).entries).toHaveLength(0);
    const oldest = s.state(s.journal, s.resource, 2);
    expect(oldest.cursorExpired).toBe(false);
    expect(oldest.entries[0].cursor.revision).toBe(2n);
    expect(floats(oldest.entries[0].value)).toEqual([7, 7, 2, 3]);
    expect(floats(s.state(s.journal, s.resource).entries[0].value)).toEqual([7, 7, 8, 8]);

    // The reader acknowledges everything: nothing is lost for a reader that follows, and the
    // state is still the last value, with the cursor of its change.
    expect(s.journal.acknowledge(s.resource, s.at(4).generation, 4n)).toBe(2);
    expect(s.journal.queryJournal(s.resource, { after: s.at(4) }).cursorExpired).toBe(false);
    expect(s.state(s.journal, s.resource, 3).cursorExpired).toBe(true);
    const last = s.state(s.journal, s.resource);
    expect(last.cursorExpired).toBe(false);
    expect(last.entries[0].cursor.revision).toBe(3n);
    expect(floats(last.entries[0].value)).toEqual([7, 7, 8, 8]);

    // The same after a restart.
    const restarted = new FileJournalStore(s.file, (value) => value, 2);
    const resource = {} as IResource;
    restarted.openJournal(resource, "sys/field", ResourceCursor.empty());
    expect(s.state(restarted, resource, 3).cursorExpired).toBe(true);
    expect(floats(s.state(restarted, resource).entries[0].value)).toEqual([7, 7, 8, 8]);
    expect(s.state(restarted, resource).entries[0].cursor.equals(new ResourceCursor(s.at(3).generation, 3n))).toBe(true);
  });
});

async function waitFor(predicate: () => boolean, timeoutMs = 2_000): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (predicate()) return;
    await new Promise((resolve) => setTimeout(resolve, 10));
  }
  expect(predicate()).toBe(true);
}
