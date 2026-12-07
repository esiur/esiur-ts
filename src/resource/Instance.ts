import { EventHandler } from "../core/EventHandler.js";
import { isRegionStore, type IResource, type IStore } from "./IResource.js";
import type { Warehouse } from "./Warehouse.js";
import type { TypeDef, PropertyTemplate, EventTemplate } from "./template.js";
import { EventSource } from "./decorators.js";
import { isDynamicResource } from "./IDynamicResource.js";
import { ResourceCursor } from "./ResourceCursor.js";
import { castEventValue, castPropertyValue } from "./declaredValues.js";
import {
  ResourceJournalEntryKind,
  ensureValidJournalQuery,
  isResourceJournalStore,
  type ResourceJournalEntry,
  type ResourceJournalPage,
  type ResourceJournalQuery,
} from "./ResourceJournal.js";
import type { Uuid } from "../data/Uuid.js";
import { Tensor } from "../data/Tensor.js";
import { TensorRegion, describeMissingRegion, regionFits } from "../data/TensorRegion.js";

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
   * For a region update, the age the property had immediately before it: the
   * revision the region builds on, 0 when the property was never modified. A
   * receiver whose copy is at another revision has missed something and asks
   * for the whole value. 0 for a whole-value modification.
   */
  baseAge: number;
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
    // its wire form when it composes the notification.
    castPropertyValue(property, value);
    const cursor = this.nextCursor();
    const now = new Date();
    const age = Number(cursor.revision);
    this.ages[property.index] = age;
    this.modificationDates[property.index] = now;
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
    if (!(value instanceof Tensor))
      throw new TypeError(`Property \`${property.name}\` holds no tensor to take a region of.`);
    if (!regionFits(value.shape, offset, size))
      throw new RangeError(
        `Property \`${property.name}\` is ${value.toString()} and ${describeMissingRegion(offset, size)}.`,
      );

    // Everything from here to the end of the emit is synchronous, which is what
    // orders two region updates of the same elements for every receiver.
    const region = new TensorRegion(offset, value.copyRegion(offset, size));
    // The revision this region builds on, read before the new one replaces it.
    const baseAge = this.ages[property.index] ?? 0;
    const cursor = this.nextCursor();
    const now = new Date();
    const age = Number(cursor.revision);
    this.ages[property.index] = age;
    this.modificationDates[property.index] = now;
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
      baseAge,
    });
  }

  /** Raise an exported event by its TypeDef index. */
  emitEventByIndex(index: number, value: unknown): void {
    const res = this.resource;
    if (!res) return;
    const def = this.definition.getEventByIndex(index);
    if (!def) return;
    // As for a property: refused before it is journaled or sent.
    castEventValue(def, value);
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
  ): void {
    const res = this.resource;
    if (!res) return;
    // A journal takes revisions in order. A value merged at a revision the
    // stream has passed (the answer to a resynchronization) is not one of them.
    const inOrder =
      !this.streamCursor.generation.equals(cursor.generation) ||
      cursor.revision > this.streamCursor.revision;
    this.observeRemoteCursor(cursor);
    const age = Number(cursor.revision);
    // What a relayed region builds on is the age this copy had: the region was
    // applied only because that is the age the node named.
    const baseAge = region ? (this.ages[property.index] ?? 0) : 0;
    this.ages[property.index] = age;
    this.modificationDates[property.index] = recordedAt;
    // As for a region published here: a store that can use it is given it.
    if (region && isRegionStore(this.store_))
      this.store_.modifyRegion(res, property, region, value, age, recordedAt);
    else this.store_.modify(res, property, value, age, recordedAt);
    if (!inOrder) this.unjournaled.add(property.index);
    else if (region && !this.unjournaled.has(property.index))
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
