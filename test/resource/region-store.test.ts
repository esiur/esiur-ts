import { describe, expect, it } from "vitest";
import { t } from "../../src/data/descriptors.js";
import { Tensor } from "../../src/data/Tensor.js";
import { TensorRegion } from "../../src/data/TensorRegion.js";
import * as api from "../../src/index.js";
import { Resource } from "../../src/resource/Resource.js";
import { Export, Historical } from "../../src/resource/decorators.js";
import { isRegionStore, type IRegionStore, type IResource } from "../../src/resource/IResource.js";
import type { PropertyTemplate } from "../../src/resource/template.js";
import { Warehouse } from "../../src/resource/Warehouse.js";
import { MemoryStore } from "../../src/stores/MemoryStore.js";

/**
 * What a store is given for a change to a tensor property (docs/tensor-type.md, "Stores"): a
 * store that takes regions gets the region, and any other gets the whole tensor, once per
 * update. The relayed case is in test/protocol/tensor-regions.test.ts.
 */

interface Call {
  kind: "modify" | "modifyRegion";
  resource: IResource;
  property: string;
  /** The whole value, as the object that was passed. */
  whole: unknown;
  /** The elements of the whole value during the call. */
  elements: number[] | null;
  region?: TensorRegion;
  age: number | undefined;
  date: Date | undefined;
}

const floats = (value: unknown): number[] => Array.from((value as Tensor).data as Float32Array);

/** A store that writes whole values, and records what it is asked to write. */
class WholeStore extends MemoryStore {
  readonly calls: Call[] = [];

  override modify(...args: unknown[]): boolean {
    const [resource, property, value, age, date] = args as [IResource, PropertyTemplate, unknown, number, Date];
    this.calls.push({
      kind: "modify",
      resource,
      property: property.name,
      whole: value,
      elements: value instanceof Tensor ? floats(value) : null,
      age,
      date,
    });
    return true;
  }
}

/** A store that takes regions as well. */
class RegionStore extends WholeStore implements IRegionStore {
  modifyRegion(
    resource: IResource,
    property: PropertyTemplate,
    region: TensorRegion,
    whole: unknown,
    age: number | undefined,
    date: Date | undefined,
  ): boolean {
    this.calls.push({
      kind: "modifyRegion",
      resource,
      property: property.name,
      whole,
      elements: whole instanceof Tensor ? floats(whole) : null,
      region,
      age,
      date,
    });
    return true;
  }
}

function f32(shape: number[], start = 0): Tensor {
  const data = new Float32Array(shape.reduce((a, b) => a * b, 1));
  for (let i = 0; i < data.length; i++) data[i] = start + i;
  return new Tensor(t.f32, shape, data);
}

class Field extends Resource {
  @Export(t.tensor(t.f32, [null, 2])) @Historical() accessor trail: Tensor | null = null;
  @Export(t.tensor(t.f32)) accessor scratch: Tensor | null = null;
  @Export(t.string) accessor label = "";

  setRow(row: number, value: number): void {
    (this.trail!.data as Float32Array).fill(value, row * 2, row * 2 + 2);
    this.instance!.modifiedRegion("trail", [row, 0], [1, 2]);
  }
}

async function field<S extends WholeStore>(store: S): Promise<{ resource: Field; store: S }> {
  const warehouse = new Warehouse();
  await warehouse.put("sys", store);
  const resource = await warehouse.put("sys/field", new Field());
  await warehouse.open();
  store.calls.length = 0;
  return { resource, store };
}

describe("a store given a region update", () => {
  it("tells a region store from any other by the method", () => {
    expect(isRegionStore(new RegionStore())).toBe(true);
    expect(isRegionStore(new WholeStore())).toBe(false);
    // The store that keeps everything in memory writes nothing, regions included.
    expect(isRegionStore(new MemoryStore())).toBe(false);
    expect(isRegionStore({ modifyRegion: () => true })).toBe(true);
    for (const value of [null, undefined, 1, "store", {}, { modifyRegion: true }]) expect(isRegionStore(value)).toBe(false);
    // Part of the package, next to the store interface.
    expect(api.isRegionStore).toBe(isRegionStore);
  });

  it("receives the region, the live tensor, the new age and the date, and no whole-value write", async () => {
    const { resource, store } = await field(new RegionStore());
    const instance = resource.instance!;
    const index = instance.definition.getPropertyByName("trail")!.index;

    // A whole value goes to `modify`, on a region store too.
    const tensor = f32([3, 2]);
    resource.trail = tensor;
    expect(store.calls.map((call) => call.kind)).toEqual(["modify"]);
    expect(store.calls[0].whole).toBe(tensor);
    expect(store.calls[0].property).toBe("trail");
    expect(store.calls[0].age).toBe(Number(instance.cursor.revision));

    resource.setRow(1, 10);
    expect(store.calls.map((call) => call.kind)).toEqual(["modify", "modifyRegion"]);
    const call = store.calls[1];
    expect(call.resource).toBe(resource);
    expect(call.property).toBe("trail");
    // The region is a copy of the part that changed.
    expect(call.region).toBeInstanceOf(TensorRegion);
    expect(call.region!.offset).toEqual([1, 0]);
    expect(call.region!.value.shape).toEqual([1, 2]);
    expect(floats(call.region!.value)).toEqual([10, 10]);
    expect(call.region!.value.data.buffer).not.toBe(tensor.data.buffer);
    // The whole value is the live tensor, after the change.
    expect(call.whole).toBe(tensor);
    expect(call.elements).toEqual([0, 1, 10, 10, 4, 5]);
    // The revision the update took, and its time.
    expect(call.age).toBe(Number(instance.cursor.revision));
    expect(call.age).toBe(instance.getAge(index));
    expect(call.age).toBe(store.calls[0].age! + 1);
    expect(call.date).toBeInstanceOf(Date);
    expect(call.date).toBe(instance.getModificationDate(index));
    // The same region and time the journal has.
    const entry = instance.queryJournal().entries.at(-1)!;
    expect(entry.value).toBe(call.region);
    expect(entry.recordedAt).toBe(call.date);

    // Once per update, also for a property that keeps no history, and for a region without elements.
    resource.setRow(0, 20);
    resource.scratch = f32([4]);
    (resource.scratch!.data as Float32Array)[3] = 9;
    instance.modifiedRegion("scratch", [3], [1]);
    instance.modifiedRegion("scratch", [0], [0]);
    resource.label = "x";
    expect(store.calls.map((item) => [item.kind, item.property])).toEqual([
      ["modify", "trail"],
      ["modifyRegion", "trail"],
      ["modifyRegion", "trail"],
      ["modify", "scratch"],
      ["modifyRegion", "scratch"],
      ["modifyRegion", "scratch"],
      ["modify", "label"],
    ]);
    expect(store.calls[4].region!.offset).toEqual([3]);
    expect(floats(store.calls[4].region!.value)).toEqual([9]);
    expect(store.calls[5].region!.value.shape).toEqual([0]);
    expect(store.calls.map((item) => item.age)).toEqual([1, 2, 3, 4, 5, 6, 7]);
    expect(store.calls[6].whole).toBe("x");
  });

  it("is not called for a region the property does not have", async () => {
    const { resource, store } = await field(new RegionStore());
    resource.trail = f32([2, 2]);
    store.calls.length = 0;
    const revision = resource.instance!.cursor.revision;

    expect(() => resource.instance!.modifiedRegion("trail", [2, 0], [1, 2])).toThrow(RangeError);
    expect(() => resource.instance!.modifiedRegion("label", [0], [1])).toThrow(TypeError);
    expect(store.calls).toHaveLength(0);
    expect(resource.instance!.cursor.revision).toBe(revision);
  });

  it("gives a store without the capability the whole tensor, as before", async () => {
    const { resource, store } = await field(new WholeStore());
    const instance = resource.instance!;
    const tensor = f32([3, 2]);
    resource.trail = tensor;
    resource.setRow(1, 10);
    resource.setRow(2, 20);

    expect(store.calls.map((call) => call.kind)).toEqual(["modify", "modify", "modify"]);
    expect(store.calls.every((call) => call.whole === tensor && call.region === undefined)).toBe(true);
    expect(store.calls.map((call) => call.elements)).toEqual([
      [0, 1, 2, 3, 4, 5],
      [0, 1, 10, 10, 4, 5],
      [0, 1, 10, 10, 20, 20],
    ]);
    expect(store.calls.map((call) => call.age)).toEqual([1, 2, 3]);
    expect(store.calls[2].date).toBe(instance.getModificationDate(0));
    // The journal is the same with either store.
    expect(instance.queryJournal().entries.map((entry) => entry.kind)).toEqual([0, 2, 2]);
  });
});
