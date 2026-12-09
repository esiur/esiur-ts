import { EventHandler } from "../core/EventHandler.js";
import { isRegionStore, type IResource, type IStore } from "./IResource.js";
import type { Warehouse } from "./Warehouse.js";
import type { TypeDef, PropertyTemplate, EventTemplate } from "./template.js";
import { EventSource } from "./decorators.js";
import { isDynamicResource } from "./IDynamicResource.js";
import { ResourceCursor } from "./ResourceCursor.js";
import { castEventValue, castPropertyValue } from "./declaredValues.js";
import { validateQuantizedValue } from "./QuantizedTensor.js";
import {
  ResourceJournalEntryKind,
  ensureValidJournalQuery,
  isResourceJournalStore,
  type ResourceJournalEntry,
  type ResourceJournalPage,
  type ResourceJournalQuery,
} from "./ResourceJournal.js";
import type { Uuid } from "../data/Uuid.js";
import { AsyncException } from "../core/AsyncException.js";
import { ErrorType } from "../core/ErrorType.js";
import { ExceptionCode } from "../core/ExceptionCode.js";
import { RaggedTensor } from "../data/RaggedTensor.js";
import { Tensor } from "../data/Tensor.js";
import type { TensorHead } from "../data/TensorHead.js";
import { TensorRegion, describeMissingRegion, regionFits } from "../data/TensorRegion.js";
import { TruIdentifier } from "../data/TruIdentifier.js";
import { RegionLog } from "./RegionLog.js";

/** Payload for {@link Instance.propertyModified}. */
export interface PropertyModificationInfo {
  resource: IResource;
  property: PropertyTemplate;
  value: unknown;
  age: number;
  cursor: ResourceCursor;
  recordedAt: Date;
  /**
   * The part of the tensor that changed, when the modification is a region
   * update (docs/tensor-type.md, "Region updates"); absent for a whole-value
   * modification. `value` is the whole value in both cases, so a consumer that
   * does not know regions stays correct.
   */
  region?: TensorRegion;
  /**
   * The boxes a reattach wrote into the tensor at once (docs/tensor-reattach.md), for a
   * consumer that redraws only what changed; absent otherwise. `region` is the single box
   * when there is exactly one.
   */
  regions?: readonly TensorRegion[];
  /** Where the region is, also when its elements were not sent; absent for a whole value. */
  regionOffset?: readonly number[];
  /**
   * Set on a proxy when the node sent the tensor, or the region, without its elements
   * (docs/tensor-large.md): the shape of what changed. The elements are read with
   * `getRegion` or `loadTensor`.
   */
  head?: TensorHead;
  /**
   * For a region update, the age the property had immediately before it: the
   * revision the region builds on, 0 when the property was never modified. A
   * receiver whose copy is at another revision has missed something and asks
   * for the whole value. 0 for a whole-value modification.
   */
  baseAge: number;
}

/** What {@link Instance.applyRemotePropertyModification} is told beyond the value. */
export interface RemoteModificationDetail {
  /** The region that was applied, with its elements. */
  region?: TensorRegion;
  /** The boxes of a reattach delta, applied together. */
  regions?: readonly TensorRegion[];
  /** Where a region is whose elements the node did not send; `head` is its size. */
  regionOffset?: readonly number[];
  /** The tensor, or the region, the node sent without its elements. */
  head?: TensorHead;
  /** The proxy does not hold the tensor at this revision: `value` is not the state. */
  unloaded?: boolean;
}

/** One property of the answer to a reattach, sent whole. */
export interface PropertyState {
  index: number;
  age: number;
  date: Date | undefined;
  value: unknown;
}

/** The boxes of one property of the answer to a reattach (docs/tensor-reattach.md, "Reply"). */
export interface RegionDelta {
  /** The age the property has. */
  age: number;
  date: Date | undefined;
  /** The age the delta builds on: the one the proxy named. */
  base: bigint;
  boxes: TensorRegion[];
}

/**
 * Implemented by a resource that wants a say in the region writes of its clients
 * (docs/tensor-region-writes.md, "What a property has to say"; port of C#
 * `IRegionWriteHandler`). The method is optional on any resource.
 */
export interface IRegionWriteHandler {
  /**
   * Runs before the elements are written; an exception refuses the write and nothing has
   * changed. It sees the tensor as it is before the write and must not keep the region.
   *
   * @param name the property
   * @param sender the connection of the writer
   */
  onRegionWriting(name: string, region: TensorRegion, sender: unknown): void;
}

/** Payload for {@link Instance.eventOccurred}. */
export interface EventOccurredInfo {
  resource: IResource;
  event: EventTemplate;
  value: unknown;
  cursor: ResourceCursor;
  recordedAt: Date;
}

/**
 * Manages a resource's identity and state (port of C# `Instance`): id, name,
 * owning store, TypeDef, per-property age/modification date, and the
 * property-change / event notification channels.
 */
/** The tensor a region of a value addresses: the value, or the values tensor of a ragged value. */
function valuesOf(value: Tensor | RaggedTensor): Tensor {
  return value instanceof RaggedTensor ? value.values : value;
}

/**
 * How a region message names a value: `Tensor<Int32>[4]`, or
 * `Ragged<Int32>[2,~] with values Tensor<Int32>[4]` (docs/tensor-ragged.md, "Region requests and
 * notifications").
 */
function describeRegionSubject(value: Tensor | RaggedTensor): string {
  return value instanceof RaggedTensor ? value.describeWithValues() : value.toString();
}

export class Instance {
  readonly warehouse: Warehouse;
  readonly id: number;
  name: string;
  readonly definition: TypeDef;
  readonly variables = new Map<string, unknown>();

  readonly propertyModified = new EventHandler<PropertyModificationInfo>();
  readonly eventOccurred = new EventHandler<EventOccurredInfo>();
  readonly destroyed = new EventHandler<IResource>();

  isDestroyed = false;

  private readonly store_: IStore;
  private readonly resourceRef: WeakRef<IResource>;
  private readonly ages: number[] = [];
  private readonly modificationDates: Array<Date | undefined> = [];
  private streamCursor: ResourceCursor;
  private loading = false;
  /**
   * Properties of a relayed resource whose last value arrived at a revision the
   * stream had already passed, so the journal could not take it. Their next
   * change is journaled as a whole value: the journal holds nothing a region of
   * it could apply to.
   */
  private readonly unjournaled = new Set<number>();
  /**
   * Where each tensor property changed since its last whole-value modification
   * (docs/tensor-reattach.md). Nothing is kept for a property that never had a region update.
   */
  private readonly regionLogs = new Map<number, RegionLog>();

  /**
   * Boxes kept per tensor property for reattach deltas; 0 keeps none, and every reattach of a
   * modified tensor then transfers it whole.
   */
  maximumRegionLogEntries = 64;

  constructor(
    warehouse: Warehouse,
    id: number,
    name: string,
    resource: IResource,
    store: IStore,
    age = 0,
    resourceKey = name,
  ) {
    this.warehouse = warehouse;
    this.id = id;
    this.name = name ?? "";
    this.store_ = store;
    this.resourceRef = new WeakRef(resource);
    const dynamicCursor = (resource as IResource & { cursor?: ResourceCursor }).cursor;
    const proposedCursor = dynamicCursor ?? ResourceCursor.create(BigInt(age));
    this.streamCursor = isResourceJournalStore(store)
      ? store.openJournal(resource, resourceKey, proposedCursor)
      : proposedCursor;

    // A dynamic resource (e.g. a remote EpResource proxy relayed into this
    // warehouse) carries its own TypeDef and current property state directly
    // — there's no real constructor-per-remote-type to look TypeDef up from,
    // and unlike a freshly-`new`ed local resource it may already have live
    // data (fetched before being `put()`), so ages/dates must be seeded from
    // it rather than starting at zero.
    const dyn = isDynamicResource(resource) ? resource : undefined;
    this.definition = dyn ? dyn.resourceDefinition : warehouse.getTypeDef(resource.constructor);

    for (let i = 0; i < this.definition.properties.length; i++) {
      this.ages.push(dyn ? dyn.getResourcePropertyAge(i) : 0);
      this.modificationDates.push(dyn ? dyn.getResourcePropertyDate(i) : undefined);
    }

    // Forward exported events raised by the resource through this instance.
    for (const evt of this.definition.events) {
      const src = (resource as unknown as Record<string, unknown>)[evt.name];
      if (src instanceof EventSource)
        src.sink = (v: unknown) => this.emitEventByIndex(evt.index, v);
    }

    resource.addDestroyHandler((sender) => {
      this.isDestroyed = true;
      this.destroyed.emit(sender as IResource);
    });
  }

  get store(): IStore {
    return this.store_;
  }

  /** The managed resource, or `undefined` if it has been collected. */
  get resource(): IResource | undefined {
    return this.resourceRef.deref();
  }

  /** Instance age, incremented on each property modification. */
  get age(): number {
    return Number(this.streamCursor.revision);
  }

  get generation(): Uuid {
    return this.streamCursor.generation;
  }

  get cursor(): ResourceCursor {
    return this.streamCursor;
  }

  getAge(index: number): number | undefined {
    return index < this.ages.length ? this.ages[index] : 0;
  }

  setAge(index: number, value: number): void {
    if (index < this.ages.length) {
      this.ages[index] = value;
      if (BigInt(value) > this.streamCursor.revision)
        this.streamCursor = new ResourceCursor(this.streamCursor.generation, BigInt(value));
    }
  }

  getModificationDate(index: number): Date | undefined {
    return index < this.modificationDates.length ? this.modificationDates[index] : undefined;
  }

  setModificationDate(index: number, date: Date | undefined): void {
    if (index < this.modificationDates.length) this.modificationDates[index] = date;
  }

  /** The change log of a property, or `undefined` when it has none. For diagnostics and tests. */
  getRegionLog(index: number): RegionLog | undefined {
    return this.regionLogs.get(index);
  }

  /**
   * @internal Forget where a property changed: its value was replaced by one that no
   * modification of this instance describes, as the state a relay's reattach brings.
   */
  clearRegionLog(index: number): void {
    this.regionLogs.delete(index);
  }

  private logRegion(
    index: number,
    baseAge: number,
    revision: number,
    offset: readonly number[],
    size: readonly number[],
  ): void {
    if (this.maximumRegionLogEntries <= 0) {
      this.regionLogs.delete(index);
      return;
    }
    let log = this.regionLogs.get(index);
    if (!log) {
      // The floor is the age the property had before its first region.
      log = new RegionLog(baseAge);
      this.regionLogs.set(index, log);
    }
    log.add(revision, offset, size, this.maximumRegionLogEntries);
  }

  /** Notify that an exported property changed (called by the generated setter). */
  modified(name: string, value?: unknown): void {
    if (this.loading) return;
    const pt = this.definition.getPropertyByName(name);
    const res = this.resource;
    if (!pt || !res) return;
    const v =
      arguments.length > 1 ? value : (res as unknown as Record<string, unknown>)[name];
    this.emitModification(pt, v);
  }

  private emitModification(property: PropertyTemplate, value: unknown): void {
    const res = this.resource;
    if (!res) return;
    // A tensor that the declaration does not accept is refused before it is
    // stored, journaled or sent (docs/tensor-type.md, "Shape validation").
    // The value itself is passed on as it was given; a connection gives it
    // its wire form when it composes the notification. A QuantizedTensor is
    // checked by its own rules at the same point (docs/tensor-quantized.md,
    // "Validation").
    castPropertyValue(property, value);
    validateQuantizedValue(value);
    const cursor = this.nextCursor();
    const now = new Date();
    const age = Number(cursor.revision);
    this.ages[property.index] = age;
    this.modificationDates[property.index] = now;
    // A whole value: the log of its regions starts again, with this revision as its floor.
    this.regionLogs.delete(property.index);
    this.store_.modify(res, property, value, age, now);
    this.commitJournal(
      res,
      {
        cursor,
        recordedAt: now,
        kind: ResourceJournalEntryKind.PropertyModified,
        memberIndex: property.index,
        value,
      },
      property.historical,
    );
    this.propertyModified.emit({
      resource: res,
      property,
      value,
      age,
      cursor,
      recordedAt: now,
      baseAge: 0,
    });
  }

  /**
   * Notify that part of a tensor property was changed in place
   * (docs/tensor-type.md, "Region updates"). The attached peers receive only
   * the region: `offset` is where it starts and `size` its extent, one entry
   * per dimension.
   *
   * ```ts
   * weights.data.fill(0, row * cols, (row + 1) * cols); // change in place
   * this.instance!.modifiedRegion("weights", [row, 0], [1, cols]);
   * ```
   *
   * The region is copied out of the tensor once, here, and that copy is what
   * the peers receive; nothing downstream keeps a reference into the live
   * tensor. The modification takes the next revision exactly like a whole
   * value. The shape of the tensor must not have changed: a change of shape is
   * published with {@link modified}.
   *
   * @throws when the type has no such property, the property holds no tensor,
   *   or the tensor has no such region
   */
  modifiedRegion(name: string, offset: readonly number[], size: readonly number[]): void {
    if (this.loading) return;
    const property = this.definition.getPropertyByName(name);
    if (!property)
      throw new Error(`\`${this.definition.className}\` has no property \`${name}\`.`);
    const res = this.resource;
    if (!res) return;
    const value = isDynamicResource(res)
      ? res.getResourceProperty(property.index)
      : (res as unknown as Record<string, unknown>)[name];
    this.emitRegionModification(property, value, offset, size);
  }

  private emitRegionModification(
    property: PropertyTemplate,
    value: unknown,
    offset: readonly number[],
    size: readonly number[],
  ): void {
    const res = this.resource;
    if (!res) return;
    // As for a whole value: a tensor the declaration does not accept is refused.
    castPropertyValue(property, value);
    if (!(value instanceof Tensor) && !(value instanceof RaggedTensor))
      throw new TypeError(`Property \`${property.name}\` holds no tensor to take a region of.`);
    // A region of a ragged value is one of its values tensor (docs/tensor-ragged.md).
    const values = valuesOf(value);
    if (!regionFits(values.shape, offset, size))
      throw new RangeError(
        `Property \`${property.name}\` is ${describeRegionSubject(value)} and ${describeMissingRegion(offset, size)}.`,
      );

    // Everything from here to the end of the emit is synchronous, which is what
    // orders two region updates of the same elements for every receiver.
    this.commitRegion(res, property, value, new TensorRegion(offset, values.copyRegion(offset, size)));
  }

  /**
   * The tail of a region modification, in one turn: the next revision, the change log, the
   * store, the journal and the notification. The region is already separate from the tensor.
   *
   * @returns the revision the modification was given
   */
  private commitRegion(
    res: IResource,
    property: PropertyTemplate,
    value: Tensor | RaggedTensor,
    region: TensorRegion,
  ): number {
    // The revision this region builds on, read before the new one replaces it.
    const baseAge = this.ages[property.index] ?? 0;
    const cursor = this.nextCursor();
    const now = new Date();
    const age = Number(cursor.revision);
    this.ages[property.index] = age;
    this.modificationDates[property.index] = now;
    this.logRegion(property.index, baseAge, age, region.offset, region.value.shape);
    // A store that can use the region is given it; any other writes the whole value.
    if (isRegionStore(this.store_)) this.store_.modifyRegion(res, property, region, value, age, now);
    else this.store_.modify(res, property, value, age, now);
    // The journal keeps the region. The whole value goes with it for a journal
    // that holds nothing the region applies to, and is valid only during the call.
    this.commitJournal(
      res,
      {
        cursor,
        recordedAt: now,
        kind: ResourceJournalEntryKind.PropertyRegionModified,
        memberIndex: property.index,
        value: region,
        wholeValue: value,
      },
      property.historical,
    );
    this.propertyModified.emit({
      resource: res,
      property,
      value,
      age,
      cursor,
      recordedAt: now,
      region,
      regionOffset: region.offset,
      baseAge,
    });
    return age;
  }

  /** The tensor or ragged value a property holds, or the error of a property that holds none. */
  private tensorOf(res: IResource, property: PropertyTemplate): Tensor | RaggedTensor {
    const value = isDynamicResource(res)
      ? res.getResourceProperty(property.index)
      : (res as unknown as Record<string, unknown>)[property.name];
    if (!(value instanceof Tensor) && !(value instanceof RaggedTensor))
      throw new TypeError(`Property \`${property.name}\` holds no tensor to take a region of.`);
    return value;
  }

  /**
   * Applies a region write of a client (docs/tensor-region-writes.md, "Node"): the checks, the
   * resource's own say, the elements and the modification are one unit, in one turn. The
   * notification of the write is raised before this returns.
   *
   * @param baseAge the age of the property the write depends on, when it is conditional
   * @param sender the connection of the writer, passed to `onRegionWriting`
   * @returns the revision the write was given
   * @throws an `AsyncException` with the code `RevisionConflict` when `baseAge` is not the age
   *   of the property, and an `Error` with the node's message for every other refusal
   * @internal
   */
  writeRegion(
    property: PropertyTemplate,
    offset: unknown,
    elements: Tensor,
    baseAge: number | bigint | undefined,
    sender: unknown,
  ): number {
    const res = this.resource;
    if (!res) throw new Error("Resource no longer available.");

    if (!property.regionWritable)
      throw new Error(`Property \`${property.name}\` does not accept region writes.`);

    const tensor = this.tensorOf(res, property);
    const values = valuesOf(tensor);

    if (tensor.element !== elements.element)
      throw new TypeError(
        `Property \`${property.name}\` is ${describeRegionSubject(tensor)} and cannot take a region of ` +
          `Tensor<${TruIdentifier[elements.element]}>.`,
      );

    if (!regionFits(values.shape, offset, elements.shape))
      throw new RangeError(
        `Property \`${property.name}\` is ${describeRegionSubject(tensor)} and ` +
          `${describeMissingRegion(offset, elements.shape)}.`,
      );

    const current = this.ages[property.index] ?? 0;
    if (baseAge !== undefined && BigInt(baseAge) !== BigInt(current))
      throw new AsyncException(
        ErrorType.Exception,
        ExceptionCode.RevisionConflict,
        `Property \`${property.name}\` is at revision ${current} and the write builds on revision ${baseAge}.`,
      );

    const region = new TensorRegion(offset as number[], elements);

    // The resource sees the write before anything has changed.
    const handler = res as IResource & Partial<IRegionWriteHandler>;
    if (typeof handler.onRegionWriting === "function")
      handler.onRegionWriting(property.name, region, sender);

    values.assignRegion(region);
    return this.commitRegion(res, property, tensor, region);
  }

  /**
   * Copies a region out of a tensor property together with the age the property has
   * (docs/tensor-large.md, "Node: reading a region"). A caller that queues the answer in the
   * turn in which it calls this has it in order with the notifications of the property.
   *
   * @throws when the property holds no tensor, or the tensor has no such region
   * @internal
   */
  readRegion(property: PropertyTemplate, offset: unknown, size: unknown): { age: number; value: Tensor } {
    const res = this.resource;
    if (!res) throw new Error("Resource no longer available.");

    const tensor = this.tensorOf(res, property);
    const values = valuesOf(tensor);
    if (!regionFits(values.shape, offset, size))
      throw new RangeError(
        `Property \`${property.name}\` is ${describeRegionSubject(tensor)} and ${describeMissingRegion(offset, size)}.`,
      );

    return {
      age: this.ages[property.index] ?? 0,
      value: values.copyRegion(offset as number[], size as number[]),
    };
  }

  /**
   * The answer to a reattach (docs/tensor-reattach.md, "Node"). A property the proxy named in
   * `proxyAges` is compared by its own age: nothing when the proxy is current, the boxes that
   * changed when the change log reaches back to the proxy's age, and the whole value
   * otherwise. Any other property is sent whole when it was modified after `since` or is in
   * `always`. Without `since` every property is sent whole, as a new generation needs.
   *
   * The elements of the boxes are copied here, so a caller that subscribes and queues the
   * reply in the same turn has the delta, the ages and the subscription of one moment.
   *
   * @param boxFits whether a box may travel; a delta with a box that may not is replaced by
   *   the whole value
   * @internal
   */
  serializeDelta(
    since: bigint | undefined,
    always: ReadonlySet<number> | undefined,
    proxyAges: ReadonlyMap<number, bigint> | undefined,
    maximumBoxes: number,
    boxFits?: (box: Tensor) => boolean,
  ): { properties: PropertyState[]; regions: Map<number, RegionDelta> | undefined } {
    const properties: PropertyState[] = [];
    let regions: Map<number, RegionDelta> | undefined;
    const res = this.resource;
    if (!res) return { properties, regions };

    const dyn = isDynamicResource(res) ? res : undefined;
    const bag = res as unknown as Record<string, unknown>;

    for (const property of this.definition.properties) {
      const index = property.index;
      const current = this.ages[index] ?? 0;
      const state = (): PropertyState => ({
        index,
        age: current,
        date: this.modificationDates[index],
        value: dyn ? dyn.getResourceProperty(index) : bag[property.name],
      });

      if (since === undefined) {
        properties.push(state());
        continue;
      }

      const proxyAge = proxyAges?.get(index);
      if (proxyAge === undefined) {
        if (BigInt(Math.trunc(current)) > since || always?.has(index)) properties.push(state());
        continue;
      }

      // The proxy has shown that its copy is current, whatever this connection skipped.
      if (proxyAge === BigInt(Math.trunc(current))) continue;

      const whole = state();
      const log = this.regionLogs.get(index);

      if (
        log &&
        proxyAge < BigInt(Math.trunc(current)) &&
        (whole.value instanceof Tensor || whole.value instanceof RaggedTensor)
      ) {
        // The boxes of a ragged value are regions of its values tensor (docs/tensor-ragged.md, "Reattach").
        const tensor = valuesOf(whole.value);
        const boxes = log.since(Number(proxyAge), tensor.shape, maximumBoxes);

        if (boxes) {
          const copies: TensorRegion[] = [];
          let fits = true;

          for (const box of boxes) {
            const elements = tensor.copyRegion(box.offset, box.size);
            fits = !boxFits || boxFits(elements);
            if (!fits) break;
            copies.push(new TensorRegion(box.offset, elements));
          }

          if (fits) {
            (regions ??= new Map()).set(index, {
              age: current,
              date: whole.date,
              base: proxyAge,
              boxes: copies,
            });
            continue;
          }
        }
      }

      properties.push(whole);
    }

    return { properties, regions };
  }

  /** Raise an exported event by its TypeDef index. */
  emitEventByIndex(index: number, value: unknown): void {
    const res = this.resource;
    if (!res) return;
    const def = this.definition.getEventByIndex(index);
    if (!def) return;
    // As for a property: refused before it is journaled or sent.
    castEventValue(def, value);
    validateQuantizedValue(value);
    const cursor = this.nextCursor();
    const recordedAt = new Date();
    this.commitJournal(
      res,
      {
        cursor,
        recordedAt,
        kind: ResourceJournalEntryKind.EventOccurred,
        memberIndex: def.index,
        value,
      },
      def.historical,
    );
    this.eventOccurred.emit({ resource: res, event: def, value, cursor, recordedAt });
  }

  /**
   * Read retained changes from this resource's owning store.
   *
   * @throws for a query a journal does not answer (see {@link ensureValidJournalQuery}), and
   *   for the state of a member that is not a historical property
   */
  queryJournal(query: ResourceJournalQuery = {}): ResourceJournalPage {
    ensureValidJournalQuery(query);

    if (query.state) {
      // Only a historical property has a retained history to build a state
      // from; for any other the answer would be an empty page that reads as
      // "never modified".
      const property = this.definition.getPropertyByIndex(query.memberIndex!);
      if (!property)
        throw new RangeError(
          `\`${this.definition.className}\` has no property with index ${query.memberIndex}.`,
        );
      if (!property.historical)
        throw new Error(
          `Property \`${property.name}\` is not historical, so the journal holds no state of it.`,
        );
    }

    const res = this.resource;
    if (res && isResourceJournalStore(this.store_))
      return this.store_.queryJournal(res, query);
    return {
      oldestAvailable: this.cursor,
      highWatermark: this.cursor,
      next: query.after ?? this.cursor,
      cursorExpired: false,
      hasMore: false,
      entries: [],
    };
  }

  applyRemotePropertyModification(
    property: PropertyTemplate,
    value: unknown,
    cursor: ResourceCursor,
    recordedAt: Date,
    region?: TensorRegion,
    detail?: RemoteModificationDetail,
  ): void {
    const res = this.resource;
    if (!res) return;
    region ??= detail?.region;
    const regions = detail?.regions;
    const head = detail?.head;
    const regionOffset = region ? region.offset : head ? detail?.regionOffset : undefined;
    // The proxy holds no tensor at this revision, or one that is behind where the node
    // changed it: there is nothing to store or to journal (docs/tensor-large.md).
    const unloaded = detail?.unloaded === true || head !== undefined;
    // A journal takes revisions in order. A value merged at a revision the
    // stream has passed (the answer to a resynchronization) is not one of them.
    const inOrder =
      !this.streamCursor.generation.equals(cursor.generation) ||
      cursor.revision > this.streamCursor.revision;
    this.observeRemoteCursor(cursor);
    const age = Number(cursor.revision);
    // What a relayed region builds on is the age this copy had: the region was
    // applied only because that is the age the node named.
    const previousAge = this.ages[property.index] ?? 0;
    const baseAge = regionOffset ? previousAge : 0;
    this.ages[property.index] = age;
    this.modificationDates[property.index] = recordedAt;
    // A relay answers the reattach of its own subscribers from the same kind of log.
    if (regions) for (const box of regions) this.logRegion(property.index, previousAge, age, box.offset, box.value.shape);
    else if (region) this.logRegion(property.index, previousAge, age, region.offset, region.value.shape);
    else if (regionOffset && head) this.logRegion(property.index, previousAge, age, regionOffset, head.shape);
    else this.regionLogs.delete(property.index);
    // As for a region published here: a store that can use it is given it.
    if (unloaded) {
      // Nothing the store or the journal could take.
    } else if (region && !regions && isRegionStore(this.store_))
      this.store_.modifyRegion(res, property, region, value, age, recordedAt);
    else this.store_.modify(res, property, value, age, recordedAt);
    if (!inOrder || unloaded) this.unjournaled.add(property.index);
    else if (region && !regions && !this.unjournaled.has(property.index))
      // A relayed region is journaled as the region it is, with the proxy's
      // whole tensor for a journal that holds nothing the region applies to.
      this.commitJournal(
        res,
        {
          cursor,
          recordedAt,
          kind: ResourceJournalEntryKind.PropertyRegionModified,
          memberIndex: property.index,
          value: region,
          wholeValue: value,
        },
        property.historical,
      );
    else {
      this.unjournaled.delete(property.index);
      this.commitJournal(
        res,
        {
          cursor,
          recordedAt,
          kind: ResourceJournalEntryKind.PropertyModified,
          memberIndex: property.index,
          value,
        },
        property.historical,
      );
    }
    this.propertyModified.emit({
      resource: res,
      property,
      value,
      age,
      cursor,
      recordedAt,
      region,
      regions,
      regionOffset,
      head,
      baseAge,
    });
  }

  applyRemoteEvent(
    event: EventTemplate,
    value: unknown,
    cursor: ResourceCursor,
    recordedAt: Date,
  ): void {
    const res = this.resource;
    if (!res) return;
    this.observeRemoteCursor(cursor);
    this.commitJournal(
      res,
      {
        cursor,
        recordedAt,
        kind: ResourceJournalEntryKind.EventOccurred,
        memberIndex: event.index,
        value,
      },
      event.historical,
    );
    this.eventOccurred.emit({ resource: res, event, value, cursor, recordedAt });
  }

  private nextCursor(): ResourceCursor {
    this.streamCursor = new ResourceCursor(
      this.streamCursor.generation,
      this.streamCursor.revision + 1n,
    );
    return this.streamCursor;
  }

  private observeRemoteCursor(cursor: ResourceCursor): void {
    const res = this.resource;
    if (!this.streamCursor.generation.equals(cursor.generation)) {
      if (res && isResourceJournalStore(this.store_)) {
        this.store_.removeJournal(res);
        this.store_.openJournal(
          res,
          this.link ?? this.name,
          new ResourceCursor(cursor.generation, 0n),
        );
        this.streamCursor = cursor;
      } else this.streamCursor = cursor;
    } else if (cursor.revision > this.streamCursor.revision) this.streamCursor = cursor;
  }

  private commitJournal(
    resource: IResource,
    entry: ResourceJournalEntry,
    retain: boolean,
  ): void {
    if (
      isResourceJournalStore(this.store_) &&
      !this.store_.appendJournalEntry(resource, entry, retain)
    )
      throw new Error(`The store rejected resource journal revision ${entry.cursor}.`);
  }

  /** The permanent path link to the resource. */
  get link(): string | undefined {
    const res = this.resource;
    if (!res) return undefined;
    if ((res as IResource) === (this.store_ as IResource)) return this.name; // root store
    return `${this.store_.instance?.name}/${this.store_.link(res)}`;
  }
}
