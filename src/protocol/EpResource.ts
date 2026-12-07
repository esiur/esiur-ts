import { EventHandler } from "../core/EventHandler.js";
import { AsyncReply } from "../core/AsyncReply.js";
import { AsyncException } from "../core/AsyncException.js";
import { ExceptionCode } from "../core/ExceptionCode.js";
import type { DestroyedEvent } from "../core/IDestructible.js";
import { TypeDef } from "../resource/template.js";
import type { Instance } from "../resource/Instance.js";
import type { IResource, IResourceContext } from "../resource/IResource.js";
import type { IDynamicResource } from "../resource/IDynamicResource.js";
import { ResourceOperation } from "../resource/ResourceOperation.js";
import { ResourceCursor } from "../resource/ResourceCursor.js";
import type { TypeDefLayout } from "./TypeDefSync.js";
import { EpMemberUnavailableError } from "./EpMemberUnavailableError.js";
import { adaptContract } from "./contractBinding.js";
import { castArguments, castPropertyValue } from "../resource/declaredValues.js";
import type { ResourceJournalPage, ResourceJournalQuery } from "../resource/ResourceJournal.js";
import type { EpConnection } from "./EpConnection.js";
import { Tensor } from "../data/Tensor.js";
import { describeTensorMismatch } from "../data/TensorCast.js";
import { TensorRegion, readRegionOffset, regionFits } from "../data/TensorRegion.js";

/** Notification payload for a remote property change. */
export interface RemotePropertyChange {
  name: string;
  index: number;
  value: unknown;
  age?: number;
  cursor?: ResourceCursor;
  date?: Date;
  recordedAt?: Date;
  /**
   * The part of the tensor that changed, when the node published a region update
   * (docs/tensor-type.md, "Region updates"). `value` is the whole tensor either way: a new
   * tensor object over the buffer the proxy already held.
   */
  region?: TensorRegion;
}

/** Snapshot metadata for one remote property value. */
export interface RemotePropertyValue {
  index: number;
  age: number;
  date?: Date;
  value: unknown;
}

export interface EpResourceOptions {
  typeDefId?: bigint;
  age?: number;
  cursor?: ResourceCursor;
  link?: string;
  hops?: number;
}

/** Constructor shape emitted by generated TypeScript remote resource stubs. */
export type EpResourceConstructor<T extends EpResource = EpResource> = new (
  connection: EpConnection,
  instanceId: number,
  age: number,
  link: string,
) => T;

/**
 * A remote resource proxy (port of C# `EpResource`). Wraps a connection +
 * instance id + TypeDef; exported functions invoke remotely, exported
 * properties read from a locally-cached value (kept fresh by PropertyModified
 * notifications), and exported events surface via {@link eventOccurred}.
 *
 * Use {@link createProxy} to get an ergonomic object where `res.sayHi(x)` and
 * `res.counts` work directly.
 *
 * Implements {@link IResource}/{@link IDynamicResource} so it can be
 * `warehouse.put()` into this node's own warehouse — every proxy is itself a
 * resource with a life cycle, and once put, a third node connecting to this
 * one can attach to it too, relaying reads/writes/invokes/events through to
 * the original connection transparently.
 */
export class EpResource implements IResource, IDynamicResource {
  /** Assigned by the {@link Warehouse} on `put()` — absent until relayed. */
  instance?: Instance;

  private readonly destroyHandlers: DestroyedEvent[] = [];

  /** Property index to last known value. */
  readonly cache = new Map<number, unknown>();
  /** Property index to last known property age. */
  readonly propertyAges = new Map<number, number>();
  /** Property index to last known modification date. */
  readonly propertyModificationDates = new Map<number, Date | undefined>();
  /** Per-property revision cursors used to reject duplicate/out-of-order notifications. */
  readonly propertyCursors = new Map<number, ResourceCursor>();
  /** Per-event replay cursors retained across reconnects. */
  readonly eventCursors = new Map<number, ResourceCursor>();
  /** Fires when a property is updated by a notification. */
  readonly propertyModified = new EventHandler<RemotePropertyChange>();
  /** Fires when a remote event occurs. */
  readonly eventOccurred = new EventHandler<RemotePropertyChange>();

  /** `.on(":name", cb)` listeners, keyed by property index. */
  private readonly propertyListeners = new Map<number, Set<(value: unknown) => void>>();
  /** `.on("name", cb)` listeners, keyed by event index. */
  private readonly eventListeners = new Map<number, Set<(value: unknown) => void>>();
  /** Events we believe the server currently has us subscribed to — checked
   * before sending a Subscribe/Unsubscribe request, since the server errors
   * (`AlreadyListened`/`AlreadyUnsubscribed`) on a redundant one. */
  private readonly subscribedEvents = new Set<number>();
  /** Event indices with a subscription-reconciliation loop currently running. */
  private readonly reconciling = new Set<number>();
  private readonly subscriptionWaiters = new Map<number, AsyncReply<this>[]>();
  /**
   * Counts the times the node replaced this attachment in answer to a resynchronization. A
   * subscription request that was in flight across one may or may not have survived it.
   */
  private subscriptionEpoch = 0;
  /** Event indices whose subscription request was in flight across a resynchronization. */
  private readonly subscriptionRaced = new Set<number>();

  /**
   * Properties whose value here cannot be trusted until the node sends it whole: a region
   * could not be applied to it, or a value arrived that its declaration does not accept. The
   * number is the newest revision discarded for the property.
   */
  private readonly unsynchronized = new Map<number, bigint>();
  /** A request for the whole state is in flight. */
  private resynchronizing = false;

  /**
   * The contract compiled client code was built against (a generated stub's definition, or the
   * template the application attached with). `typeDef` is what the node serves now; a member the
   * contract names that `typeDef` lacks fails with {@link EpMemberUnavailableError}.
   */
  expectedTypeDef?: TypeDef;

  /**
   * @internal The definition the node serves, which the stored values and event/listener
   * indexes are keyed by. It is `typeDef` itself unless the application attached with a
   * contract, in which case `typeDef` is that contract with the node's indexes.
   */
  remoteTemplate?: TypeDef;

  /** @internal Set when the node no longer serves this resource's type (docs/typedef-sync.md). */
  definitionRemoved = false;

  /**
   * Set when the definition changed in place: the next reattach must transfer every property,
   * because the cursor this resource holds describes the old member layout.
   */
  needsFullReattach = false;

  typeDefId?: bigint;
  age = 0;
  cursor = ResourceCursor.empty();
  link = "";
  hops = 0;

  connection!: EpConnection;
  instanceId = 0;
  typeDef: TypeDef = new TypeDef("", []);

  /** Array alias used by generated stubs (`this.properties[index]`). */
  protected readonly properties: unknown[] = [];
  /** .NET-name alias used by generated stubs (`this._properties[index]`). */
  protected readonly _properties = this.properties;

  constructor();
  constructor(
    connection: EpConnection,
    instanceId: number,
    typeDef: TypeDef,
    options?: EpResourceOptions,
  );
  constructor(connection: EpConnection, instanceId: number, age: number, link?: string);
  constructor(
    connection?: EpConnection,
    instanceId = 0,
    typeDefOrAge?: TypeDef | number,
    optionsOrLink: EpResourceOptions | string = {},
  ) {
    if (connection) this.connection = connection;
    this.instanceId = instanceId;

    if (isTypeDef(typeDefOrAge)) {
      this.typeDef = typeDefOrAge;
      const options =
        typeof optionsOrLink === "string" ? { link: optionsOrLink } : optionsOrLink;
      this.setRemoteIdentity(options);
    } else {
      this.age = typeDefOrAge ?? 0;
      this.link =
        typeof optionsOrLink === "string" ? optionsOrLink : (optionsOrLink.link ?? "");
      if (typeof optionsOrLink !== "string") this.setRemoteIdentity(optionsOrLink);
    }

    this.propertyModified.add((change) => {
      for (const cb of this.propertyListeners.get(change.index) ?? []) cb(change.value);
    });
    this.eventOccurred.add((change) => {
      for (const cb of this.eventListeners.get(change.index) ?? []) cb(change.value);
    });
  }

  /**
   * Listen for a property change (`.on(":propName", cb)`) or an exported
   * event (`.on("eventName", cb)`). For events where the TypeDef marks
   * `subscribable` (i.e. not `autoDelivered`), the first listener triggers a
   * `Subscribe` request and the last {@link off} triggers `Unsubscribe` —
   * ref-counted by listener count, so redundant wire requests aren't sent
   * for a second/third listener on the same already-subscribed event.
   */
  on(name: string, callback: (value: unknown) => void): this {
    if (name.startsWith(":")) {
      const propertyName = name.slice(1);
      const property = this.typeDef.getPropertyByName(propertyName);
      if (!property) throw this.missingMember(propertyName, "property", `Unknown property "${propertyName}".`);
      getOrCreate(this.propertyListeners, property.index).add(callback);
      return this;
    }
    const event = this.typeDef.getEventByName(name);
    if (!event) throw this.missingMember(name, "event", `Unknown event "${name}".`);
    getOrCreate(this.eventListeners, event.index).add(callback);
    if (event.subscribable || event.historical) this.reconcileSubscription(event.index);
    return this;
  }

  /** Register a listener and resolve once any required wire subscription is active. */
  onAsync(name: string, callback: (value: unknown) => void): AsyncReply<this> {
    const reply = new AsyncReply<this>();
    if (name.startsWith(":")) {
      this.on(name, callback);
      reply.trigger(this);
      return reply;
    }
    const event = this.typeDef.getEventByName(name);
    if (!event) throw this.missingMember(name, "event", `Unknown event "${name}".`);
    getOrCreate(this.eventListeners, event.index).add(callback);
    if (event.subscribable || event.historical)
      this.reconcileSubscription(event.index, reply);
    else reply.trigger(this);
    return reply;
  }

  /** Replay retained occurrences after a cursor, then continue with live delivery. */
  onFromAsync(
    name: string,
    after: ResourceCursor,
    callback: (value: unknown) => void,
  ): AsyncReply<this> {
    const event = this.typeDef.getEventByName(name);
    if (!event) throw this.missingMember(name, "event", `Unknown event "${name}".`);
    if (!event.historical) throw new Error(`Event "${name}" is not historical.`);
    this.eventCursors.set(event.index, after);
    const reply = new AsyncReply<this>();
    getOrCreate(this.eventListeners, event.index).add(callback);
    this.reconcileSubscription(event.index, reply);
    return reply;
  }

  /** Remove a listener registered with {@link on}. */
  off(name: string, callback: (value: unknown) => void): this {
    if (name.startsWith(":")) {
      const property = this.typeDef.getPropertyByName(name.slice(1));
      if (property) this.propertyListeners.get(property.index)?.delete(callback);
      return this;
    }
    const event = this.typeDef.getEventByName(name);
    if (!event) return this;
    this.eventListeners.get(event.index)?.delete(callback);
    if (event.subscribable || event.historical) this.reconcileSubscription(event.index);
    return this;
  }

  /**
   * Settle the wire subscription state for event `index` toward whatever the
   * current listener count implies, retrying against the *current* desired
   * state on each step — so a burst of `on()`/`off()` calls while a request
   * is in flight is coalesced into whatever the state actually is once the
   * in-flight request settles, rather than replaying every transition.
   */
  private reconcileSubscription(index: number, waiter?: AsyncReply<this>): void {
    if (waiter) {
      const waiters = this.subscriptionWaiters.get(index) ?? [];
      waiters.push(waiter);
      this.subscriptionWaiters.set(index, waiters);
    }
    if (this.reconciling.has(index)) return;
    this.reconciling.add(index);
    (async () => {
      for (;;) {
        const desired = (this.eventListeners.get(index)?.size ?? 0) > 0;
        const actual = this.subscribedEvents.has(index);
        if (desired === actual) {
          this.completeSubscriptionReconciliation(index);
          return;
        }
        const epoch = this.subscriptionEpoch;
        try {
          if (desired) {
            await this.connection.subscribe(
              this.instanceId,
              index,
              this.eventCursors.get(index) ?? this.cursor,
            );
            if (epoch !== this.subscriptionEpoch) {
              // The node replaced the attachment while the request was on its way, and the
              // subscription may have gone with it: ask again.
              this.subscriptionRaced.add(index);
              continue;
            }
            this.subscriptionRaced.delete(index);
            this.subscribedEvents.add(index);
          } else {
            await this.connection.unsubscribe(this.instanceId, index);
            if (epoch !== this.subscriptionEpoch) continue;
            this.subscribedEvents.delete(index);
          }
        } catch (error) {
          // Settled against the attachment the node has now.
          if (epoch !== this.subscriptionEpoch) continue;
          if (
            desired &&
            this.subscriptionRaced.delete(index) &&
            AsyncException.from(error).code === ExceptionCode.AlreadyListened
          ) {
            // The request that was in flight reached the node after the new attachment.
            this.subscribedEvents.add(index);
            continue;
          }
          // Leave `subscribedEvents` as-is; the next on()/off() call that
          // changes the listener count re-triggers reconciliation, so a
          // transient failure here just needs another transition to retry.
          this.completeSubscriptionReconciliation(index, error);
          return;
        }
      }
    })();
  }

  private completeSubscriptionReconciliation(index: number, error?: unknown): void {
    this.reconciling.delete(index);
    const waiters = this.subscriptionWaiters.get(index);
    this.subscriptionWaiters.delete(index);
    for (const waiter of waiters ?? []) {
      if (error == null) waiter.trigger(this);
      else waiter.triggerError(AsyncException.from(error));
    }
  }

  /**
   * @internal After a reattach on a fresh connection (post-reconnect), our
   * belief about server-side subscription state is stale — a brand-new
   * connection starts with no subscriptions of its own, even for events we
   * were subscribed to before the disconnect. Clear that belief and re-run
   * reconciliation for every event that still has active listeners (from
   * `.on()` or, on the .NET side's equivalent, `+=`), so subscriptions
   * survive a reconnect transparently.
   */
  resubscribeAfterReconnect(): void {
    this.subscribedEvents.clear();
    this.reconciling.clear();
    for (const index of this.eventListeners.keys()) {
      if ((this.eventListeners.get(index)?.size ?? 0) === 0) continue;
      const event = this.typeDef.getEventByIndex(index);
      if (event?.subscribable || event?.historical) this.reconcileSubscription(index);
    }
  }

  /**
   * After a resynchronization the node has replaced the attachment on this same connection,
   * which dropped its event subscriptions. Clear that belief and settle every event that
   * still has listeners again. A loop that is already running for an event notices the
   * change when its request returns.
   */
  private reconcileSubscriptionsAfterResynchronization(): void {
    this.subscriptionEpoch++;
    this.subscribedEvents.clear();
    for (const index of this.eventListeners.keys()) {
      if ((this.eventListeners.get(index)?.size ?? 0) === 0) continue;
      const event = this.typeDef.getEventByIndex(index);
      if (event?.subscribable || event?.historical) this.reconcileSubscription(index);
    }
  }

  /** @deprecated Use {@link typeDef}. */
  get template(): TypeDef {
    return this.typeDef;
  }

  /** .NET-compatible alias for {@link connection}. */
  get ResourceConnection(): EpConnection {
    return this.connection;
  }

  /** .NET-compatible alias for {@link link}. */
  get ResourceLink(): string {
    return this.link;
  }

  /** .NET-compatible alias for {@link instanceId}. */
  get ResourceInstanceId(): number {
    return this.instanceId;
  }

  set ResourceInstanceId(value: number) {
    this.instanceId = value;
  }

  /** .NET-compatible alias for {@link typeDef}. */
  get ResourceDefinition(): TypeDef {
    return this.typeDef;
  }

  set ResourceDefinition(value: TypeDef) {
    this.typeDef = value;
  }

  /**
   * The cursor to reattach with. A cursor no node generation matches makes the node answer with
   * a full property snapshot, which a resource whose definition changed needs.
   */
  get reattachCursor(): ResourceCursor {
    return this.needsFullReattach ? ResourceCursor.empty() : this.cursor;
  }

  /**
   * @internal Re-keys everything this resource stores by member index after its definition
   * changed in place (docs/typedef-sync.md). Member names are the identity: values, listeners
   * and event cursors follow their member to its new index; members that no longer exist are
   * dropped.
   */
  rebindDefinition(previous: TypeDefLayout, template: TypeDef): void {
    const oldValues = this.properties.slice();
    const oldCache = new Map(this.cache);
    const oldAges = new Map(this.propertyAges);
    const oldDates = new Map(this.propertyModificationDates);
    const oldCursors = new Map(this.propertyCursors);

    // The `properties` array is aliased by generated stubs, so it is refilled in place.
    this.properties.length = 0;
    this.cache.clear();
    this.propertyAges.clear();
    this.propertyModificationDates.clear();
    this.propertyCursors.clear();
    // The full reattach that follows brings every value whole.
    this.unsynchronized.clear();

    for (const property of template.properties) {
      const oldIndex = previous.properties.get(property.name);
      if (oldIndex === undefined) continue;
      if (oldIndex < oldValues.length) this.properties[property.index] = oldValues[oldIndex];
      if (oldCache.has(oldIndex)) this.cache.set(property.index, oldCache.get(oldIndex));
      if (oldAges.has(oldIndex)) this.propertyAges.set(property.index, oldAges.get(oldIndex)!);
      if (oldDates.has(oldIndex))
        this.propertyModificationDates.set(property.index, oldDates.get(oldIndex));
      if (oldCursors.has(oldIndex))
        this.propertyCursors.set(property.index, oldCursors.get(oldIndex)!);
    }

    remapKeys(this.propertyListeners, previous.properties, (name) => template.getPropertyByName(name)?.index);
    remapKeys(this.eventListeners, previous.events, (name) => template.getEventByName(name)?.index);
    remapKeys(this.eventCursors, previous.events, (name) => template.getEventByName(name)?.index);
    // Rebuilt by the reattach that follows (`resubscribeAfterReconnect`).
    this.subscribedEvents.clear();
    this.reconciling.clear();

    this.remoteTemplate = template;
    this.typeDef = this.expectedTypeDef ? adaptContract(this.expectedTypeDef, template) : template;
    this.needsFullReattach = true;
  }

  /** @internal Initialize an instance created from a generated subclass. */
  initializeRemote(
    connection: EpConnection,
    instanceId: number,
    typeDef: TypeDef,
    options: EpResourceOptions = {},
  ): void {
    this.connection = connection;
    this.instanceId = instanceId;
    this.typeDef = typeDef;
    this.setRemoteIdentity(options);
  }

  /** @internal Update resource-level metadata returned by attach/reattach. */
  setRemoteIdentity(options: EpResourceOptions & { instanceId?: number }): void {
    if (options.instanceId != null) this.instanceId = options.instanceId;
    if (options.typeDefId != null) this.typeDefId = options.typeDefId;
    if (options.cursor) {
      const generationChanged = !this.cursor.isEmpty &&
        !this.cursor.generation.equals(options.cursor.generation);
      this.cursor = options.cursor;
      this.age = Number(options.cursor.revision);
      if (generationChanged) {
        this.propertyCursors.clear();
        this.eventCursors.clear();
        for (const event of this.typeDef.events)
          this.eventCursors.set(event.index, options.cursor);
      }
    } else if (options.age != null) this.age = options.age;
    if (options.link != null) this.link = options.link;
    if (options.hops != null) this.hops = options.hops;
  }

  /** @internal Seed or merge a property snapshot without implying a notification. */
  setPropertySnapshot(index: number, age: number, date: Date | undefined, value: unknown): void {
    this.properties[index] = value;
    this.cache.set(index, value);
    this.propertyAges.set(index, age);
    if (!this.cursor.isEmpty)
      this.propertyCursors.set(index, new ResourceCursor(this.cursor.generation, BigInt(age)));
    this.propertyModificationDates.set(index, date);
    if (age > this.age) this.age = age;
    // Mirror into `instance` (silently — no propertyModified emit) when this
    // proxy has been relayed into a warehouse: this is a merge/seed, not a
    // live change, matching how attach/reattach never fire a notification.
    if (this.instance) {
      this.instance.setAge(index, age);
      this.instance.setModificationDate(index, date);
    }
  }

  /** Last known age for a property index. */
  getAge(index: number): number {
    return this.propertyAges.get(index) ?? 0;
  }

  /** Last known modification date for a property index. */
  getModificationDate(index: number): Date | undefined {
    return this.propertyModificationDates.get(index);
  }

  /** @internal Merge a sparse reattach delta. */
  applyDelta(delta: readonly RemotePropertyValue[]): void {
    for (const pv of delta)
      this.setPropertySnapshot(pv.index, pv.age, pv.date, pv.value);
  }

  /** Query retained property changes and event occurrences without subscribing. */
  queryJournal(query: ResourceJournalQuery = {}): AsyncReply<ResourceJournalPage> {
    return this.requireConnection().queryResourceJournal(this.instanceId, query);
  }

  /** Whether a notification at `cursor` is one this proxy has not applied to property `index` yet. */
  private isNewerPropertyRevision(index: number, cursor: ResourceCursor | undefined): boolean {
    const previous = this.propertyCursors.get(index);
    return !(
      cursor && previous && previous.generation.equals(cursor.generation) &&
      previous.revision >= cursor.revision
    );
  }

  /** @internal Apply a property value pushed by the server. */
  updateProperty(index: number, value: unknown, cursor?: ResourceCursor, date?: Date): void {
    if (!this.isNewerPropertyRevision(index, cursor)) return;

    // The node validates before it sends, so this is a peer that broke its own declaration.
    // The update is dropped, the copy keeps its last valid value and revision, and the node
    // is asked for the whole state.
    const declared = this.declaredTypeDef.getPropertyByIndex(index);
    if (describeTensorMismatch(declared?.valueType, value) !== null) {
      this.requestResynchronization(index, cursor?.revision ?? 0n);
      return;
    }

    // A whole value is something later regions can build on again.
    this.unsynchronized.delete(index);
    this.applyPropertyValue(index, value, cursor, date ?? new Date());
  }

  /**
   * @internal Apply a region update pushed by the server: the elements are copied into the
   * buffer this proxy holds, and the tensor object is replaced with a new one over that
   * buffer, so that code comparing references sees a change and no element outside the region
   * is copied. An update that does not fit the value held is never guessed at: it is
   * discarded and the node is asked for the whole state.
   *
   * A region is a change to one revision of the tensor. A copy at another revision has
   * missed an update, whatever lost it, and the elements would land on old content; so an
   * update that builds on another revision than the one held is discarded too.
   *
   * @param baseAge the age the property had on the node before the update, as it was
   *   parsed: a number
   * @param offset where the region starts, as it was parsed: a list of numbers
   * @param value the elements of the region, as they were parsed: a tensor
   */
  updatePropertyRegion(
    index: number,
    baseAge: unknown,
    offset: unknown,
    value: unknown,
    cursor: ResourceCursor,
    date?: Date,
  ): void {
    if (!this.typeDef.getPropertyByIndex(index) || !this.isNewerPropertyRevision(index, cursor)) return;

    // The whole value is on its way; this region may or may not be in it.
    if (this.unsynchronized.has(index)) {
      this.requestResynchronization(index, cursor.revision);
      return;
    }

    const current = this.properties[index];
    const start = readRegionOffset(offset);
    if (
      // The update belongs to another generation than this copy.
      !this.cursor.generation.equals(cursor.generation) ||
      // This copy is at another revision than the one the update builds on.
      this.getAge(index) !== readRegionBase(baseAge) ||
      !(current instanceof Tensor) ||
      !(value instanceof Tensor) ||
      start === null ||
      value.element !== current.element ||
      !regionFits(current.shape, start, value.shape)
    ) {
      this.requestResynchronization(index, cursor.revision);
      return;
    }

    const region = new TensorRegion(start, value);
    current.assignRegion(region);
    this.applyPropertyValue(index, current.withSameBuffer(), cursor, date ?? new Date(), region);
  }

  /** Record a value of property `index` and tell everything that listens. */
  private applyPropertyValue(
    index: number,
    value: unknown,
    cursor: ResourceCursor | undefined,
    recordedAt: Date,
    region?: TensorRegion,
  ): void {
    if (cursor) {
      this.propertyCursors.set(index, cursor);
      this.observeCursor(cursor);
    }
    this.properties[index] = value;
    this.cache.set(index, value);
    if (cursor) {
      this.propertyAges.set(index, Number(cursor.revision));
    }
    this.propertyModificationDates.set(index, recordedAt);
    const pt = this.typeDef.getPropertyByIndex(index);
    if (pt) {
      const change: RemotePropertyChange = {
        name: pt.name,
        index,
        value,
        age: cursor ? Number(cursor.revision) : undefined,
        cursor,
        date: recordedAt,
        recordedAt,
      };
      if (region) change.region = region;
      this.propertyModified.emit(change);
      if (cursor)
        this.instance?.applyRemotePropertyModification(pt, value, cursor, recordedAt, region);
      else this.instance?.modified(pt.name, value);
    }
  }

  /**
   * Mark a property as not trustworthy and ask the node for the whole state, once for any
   * number of properties that fail while the request is in flight.
   */
  private requestResynchronization(index: number, discardedRevision: bigint): void {
    const newest = this.unsynchronized.get(index);
    if (newest === undefined || discardedRevision > newest)
      this.unsynchronized.set(index, discardedRevision);

    if (this.resynchronizing || !this.connection) return;
    this.resynchronizing = true;

    this.connection.resynchronize(this).error(() => {
      // The properties stay marked, so the next update that cannot be applied asks again.
      this.resynchronizing = false;
    });
  }

  /**
   * @internal Merge the whole state the node sent in answer to a resynchronization. A
   * property this proxy already holds at a newer revision is kept, and so is the last valid
   * value of a property whose new value breaks its declaration.
   */
  mergeResynchronization(state: readonly RemotePropertyValue[], cursor: ResourceCursor): void {
    const sameGeneration = !this.cursor.isEmpty && this.cursor.generation.equals(cursor.generation);
    // A new generation discards the cursors of the old one, so every property is taken.
    if (!sameGeneration) this.setRemoteIdentity({ cursor });
    else this.observeCursor(cursor);

    let again = false;

    for (const pv of state) {
      const index = pv.index;
      if (!this.typeDef.getPropertyByIndex(index)) continue;

      const age = BigInt(Math.trunc(pv.age));
      const discarded = this.unsynchronized.get(index);
      const marked = discarded !== undefined;

      // An update newer than this snapshot was discarded while it was on its way.
      if (marked && sameGeneration && discarded > age) {
        again = true;
        continue;
      }

      this.unsynchronized.delete(index);

      // Not applied, and not asked for again: the node would send the same value.
      const declared = this.declaredTypeDef.getPropertyByIndex(index);
      if (describeTensorMismatch(declared?.valueType, pv.value) !== null) continue;

      // A marked property takes the snapshot even at the revision already recorded: the
      // revision is right and the content is what could not be trusted.
      const propertyCursor = new ResourceCursor(cursor.generation, age);
      if (!marked && sameGeneration && !this.isNewerPropertyRevision(index, propertyCursor)) continue;

      this.applyPropertyValue(index, pv.value, propertyCursor, pv.date ?? new Date());
    }

    this.resynchronizing = false;

    // The node replaced the attachment, which dropped its event subscriptions.
    this.reconcileSubscriptionsAfterResynchronization();

    if (again) {
      for (const [index, revision] of this.unsynchronized) {
        this.requestResynchronization(index, revision);
        break;
      }
    }
  }

  /** @internal Apply an event occurrence pushed by the server. */
  applyEvent(index: number, value: unknown, cursor?: ResourceCursor, date?: Date): void {
    const previous = this.eventCursors.get(index);
    if (
      cursor && previous && previous.generation.equals(cursor.generation) &&
      previous.revision >= cursor.revision
    ) return;
    const recordedAt = date ?? new Date();
    if (cursor) {
      this.eventCursors.set(index, cursor);
      this.observeCursor(cursor);
    }
    const et = this.typeDef.getEventByIndex(index);
    if (et) {
      this.eventOccurred.emit({
        name: et.name,
        index,
        value,
        age: cursor ? Number(cursor.revision) : undefined,
        cursor,
        date: recordedAt,
        recordedAt,
      });
      if (cursor) this.instance?.applyRemoteEvent(et, value, cursor, recordedAt);
      else this.instance?.emitEventByIndex(index, value);
    }
    this._EmitEventByIndex(index, value);
  }

  // ---- name based member binding for compiled stubs -----------------------
  //
  // A stub is compiled against the member indexes of the definition it was generated from; the
  // node may have renumbered or extended its type since (docs/typedef-sync.md). Stubs pass their
  // generated index only as a fast path: when the current definition still has that name at that
  // index nothing is looked up. A member that no longer exists throws EpMemberUnavailableError.

  /** The current index of the function `name` (`generatedIndex` is the fast path). */
  protected _FunctionIndex(name: string, generatedIndex: number): number {
    if (this.definitionRemoved) throw this.missingMember(name, "function");
    const atIndex = this.typeDef.getFunctionByIndex(generatedIndex);
    if (atIndex?.name === name) return generatedIndex;
    const byName = this.typeDef.getFunctionByName(name);
    if (!byName) throw this.missingMember(name, "function");
    return byName.index;
  }

  /** The current index of the property `name` (`generatedIndex` is the fast path). */
  protected _PropertyIndex(name: string, generatedIndex: number): number {
    if (this.definitionRemoved) throw this.missingMember(name, "property");
    const atIndex = this.typeDef.getPropertyByIndex(generatedIndex);
    if (atIndex?.name === name) return generatedIndex;
    const byName = this.typeDef.getPropertyByName(name);
    if (!byName) throw this.missingMember(name, "property");
    return byName.index;
  }

  /** The current index of the event `name` (`generatedIndex` is the fast path). */
  protected _EventIndex(name: string, generatedIndex: number): number {
    if (this.definitionRemoved) throw this.missingMember(name, "event");
    const atIndex = this.typeDef.getEventByIndex(generatedIndex);
    if (atIndex?.name === name) return generatedIndex;
    const byName = this.typeDef.getEventByName(name);
    if (!byName) throw this.missingMember(name, "event");
    return byName.index;
  }

  /** The cached value of the property `name`, resolved by name. */
  protected _PropertyValue<T = unknown>(name: string, generatedIndex: number): T {
    return this.properties[this._PropertyIndex(name, generatedIndex)] as T;
  }

  /** @internal The error for a member the current definition lacks. */
  missingMember(name: string, kind: string, fallback?: string): Error {
    // Without a compiled contract an unknown name is just an unknown name.
    if (this.expectedTypeDef === undefined && !this.definitionRemoved && fallback !== undefined)
      return new Error(fallback);
    return new EpMemberUnavailableError(
      this.typeDef.className,
      name,
      kind,
      this.definitionRemoved ? "the type no longer exists" : undefined,
    );
  }

  /**
   * @internal Names the compiled contract expects that the current definition no longer has, by
   * kind. Used by the ergonomic proxy to fail with a clear error instead of `undefined`.
   */
  unavailableKind(name: string): "function" | "property" | undefined {
    const expected = this.expectedTypeDef;
    if (!expected) return undefined;
    if (expected.getFunctionByName(name) && !this.typeDef.getFunctionByName(name)) return "function";
    if (expected.getPropertyByName(name) && !this.typeDef.getPropertyByName(name)) return "property";
    return undefined;
  }

  /**
   * The definition whose declared types a value sent to the node is checked against: the node's
   * own, when this resource has it, since that is what the node enforces and names in its errors.
   */
  private get declaredTypeDef(): TypeDef {
    return this.remoteTemplate ?? this.typeDef;
  }

  /**
   * The arguments of a call to function `index` under the tensor casting rules
   * (docs/tensor-type.md, "Casting"). A tensor the declared argument does not accept is refused
   * here, before anything is sent, with a `TensorDeclarationError` naming the argument.
   */
  private castArguments(index: number, args: unknown): unknown {
    const fn = this.declaredTypeDef.getFunctionByIndex(index);
    return fn ? castArguments(fn, args) : args;
  }

  /** As {@link castArguments}, for a value written to property `index`. */
  private castPropertyValue(index: number, value: unknown): unknown {
    const property = this.declaredTypeDef.getPropertyByIndex(index);
    return property ? castPropertyValue(property, value) : value;
  }

  /** Invoke a remote function by index. Used by generated EpResource stubs. */
  protected _Invoke(index: number, args: unknown = []): AsyncReply {
    return this.requireConnection().invokeWithArguments(
      this.instanceId,
      index,
      this.castArguments(index, normalizeArguments(args)),
    );
  }

  /** Older generated-stub alias for invoking by positional argument array. */
  protected _InvokeByArrayArguments(index: number, args: readonly unknown[] = []): AsyncReply {
    return this._Invoke(index, args);
  }

  /** Read a cached remote property by index. Used by generated EpResource stubs. */
  protected GetResourceProperty<T = unknown>(index: number): T {
    return this.properties[index] as T;
  }

  /** Set a remote property asynchronously by index. */
  protected SetResourcePropertyAsync(index: number, value: unknown): AsyncReply<void> {
    const wire = this.castPropertyValue(index, value);
    return this.requireConnection().set(this.instanceId, index, wire).then(() => {
      this.setLocalProperty(index, value);
    }) as AsyncReply<void>;
  }

  /** camelCase alias for {@link SetResourcePropertyAsync}. */
  protected setResourcePropertyAsync(index: number, value: unknown): AsyncReply<void> {
    return this.SetResourcePropertyAsync(index, value);
  }

  /** Set a remote property by index and update the local cache optimistically. */
  protected SetResourceProperty(index: number, value: unknown): AsyncReply<void> {
    const wire = this.castPropertyValue(index, value);
    const reply = this.requireConnection().set(this.instanceId, index, wire).then(() => undefined);
    this.setLocalProperty(index, value);
    return reply as AsyncReply<void>;
  }

  /**
   * Override point for generated typed event dispatch. Stubs that dispatch by name override
   * {@link _EmitEventByName} instead, which survives a renumbered definition.
   */
  protected _EmitEventByIndex(index: number, value: unknown): void {
    const event = this.typeDef.getEventByIndex(index);
    if (event) this._EmitEventByName(event.name, value);
  }

  /** Override point for generated typed event dispatch by event name. */
  protected _EmitEventByName(_name: string, _value: unknown): void {
    /* generated subclasses may override */
  }

  private setLocalProperty(index: number, value: unknown): void {
    this.properties[index] = value;
    this.cache.set(index, value);
  }

  private observeCursor(cursor: ResourceCursor): void {
    if (
      this.cursor.isEmpty ||
      !this.cursor.generation.equals(cursor.generation) ||
      cursor.revision > this.cursor.revision
    ) {
      this.cursor = cursor;
      this.age = Number(cursor.revision);
    }
  }

  private requireConnection(): EpConnection {
    if (!this.connection) throw new Error("Remote resource is not attached to a connection.");
    return this.connection;
  }

  /** Wrap an {@link EpResource} in an ergonomic dynamic proxy. */
  static createProxy(resource: EpResource): EpResource & Record<string, any> {
    return new Proxy(resource, proxyHandler) as EpResource & Record<string, any>;
  }

  // ---- IResource / IDestructible -----------------------------------------

  handle(_operation: ResourceOperation, _context?: IResourceContext): AsyncReply<boolean> {
    return AsyncReply.fromResult(true);
  }

  addDestroyHandler(handler: DestroyedEvent): void {
    this.destroyHandlers.push(handler);
  }

  removeDestroyHandler(handler: DestroyedEvent): void {
    const i = this.destroyHandlers.indexOf(handler);
    if (i >= 0) this.destroyHandlers.splice(i, 1);
  }

  destroy(): void {
    for (const h of this.destroyHandlers.slice()) h(this);
  }

  // ---- IDynamicResource ---------------------------------------------------

  get resourceDefinition(): TypeDef {
    return this.typeDef;
  }

  getResourceProperty<T = unknown>(index: number): T {
    return this.cache.get(index) as T;
  }

  /** Forward a write to the upstream connection this proxy is relaying — the same path the ergonomic proxy's `set` trap uses. */
  setResourceProperty(index: number, value: unknown): AsyncReply<void> {
    return this.SetResourceProperty(index, value);
  }

  getResourcePropertyAge(index: number): number {
    return this.getAge(index);
  }

  getResourcePropertyDate(index: number): Date | undefined {
    return this.getModificationDate(index);
  }

  /** Invoke a remote function by index — the same path the ergonomic proxy's function-call trap uses. */
  invoke(index: number, args: unknown[]): AsyncReply {
    return this.connection.invoke(
      this.instanceId,
      index,
      ...(this.castArguments(index, args) as unknown[]),
    );
  }
}

function getOrCreate<K>(map: Map<K, Set<(value: unknown) => void>>, key: K): Set<(value: unknown) => void> {
  let set = map.get(key);
  if (!set) {
    set = new Set();
    map.set(key, set);
  }
  return set;
}

const proxyHandler: ProxyHandler<EpResource> = {
  get(target, prop, receiver) {
    if (typeof prop === "string" && !(prop in target)) {
      const fn = target.typeDef.getFunctionByName(prop);
      if (fn) {
        return (...args: unknown[]): AsyncReply => target.invoke(fn.index, args);
      }
      const pt = target.typeDef.getPropertyByName(prop);
      if (pt) return target.getResourceProperty(pt.index);

      const unavailable = target.unavailableKind(prop);
      if (unavailable === "function")
        return (): never => {
          throw target.missingMember(prop, "function");
        };
      if (unavailable === "property") throw target.missingMember(prop, "property");
    }
    return Reflect.get(target, prop, receiver);
  },

  set(target, prop, value, receiver) {
    if (typeof prop === "string") {
      const pt = target.typeDef.getPropertyByName(prop);
      if (pt) {
        target.setResourceProperty(pt.index, value);
        return true;
      }
      if (target.unavailableKind(prop) === "property") throw target.missingMember(prop, "property");
    }
    return Reflect.set(target, prop, value, receiver);
  },
};

/**
 * The age a region builds on, in the form ages are held in. A base that is not a number is
 * `null`, which is the age of no property, so the update is discarded like one that builds on
 * another revision.
 */
function readRegionBase(value: unknown): number | null {
  const base =
    value != null && typeof value === "object" && "value" in value
      ? (value as { value: unknown }).value
      : value;
  if (typeof base === "bigint") return base >= 0n ? Number(base) : null;
  return typeof base === "number" && Number.isInteger(base) && base >= 0 ? base : null;
}

function isTypeDef(value: unknown): value is TypeDef {
  return value instanceof TypeDef ||
    (
      value != null &&
      typeof value === "object" &&
      Array.isArray((value as { members?: unknown }).members) &&
      typeof (value as { getPropertyByIndex?: unknown }).getPropertyByIndex === "function"
    );
}

function normalizeArguments(args: unknown): unknown {
  return args == null ? [] : args;
}

/** Re-keys a member-index keyed map through the member names of the previous layout. */
function remapKeys<T>(
  map: Map<number, T>,
  previous: Map<string, number>,
  newIndexOf: (name: string) => number | undefined,
): void {
  if (map.size === 0) return;
  const oldNames = new Map([...previous].map(([name, index]) => [index, name]));
  const entries = [...map];
  map.clear();
  for (const [oldIndex, value] of entries) {
    const name = oldNames.get(oldIndex);
    const newIndex = name === undefined ? undefined : newIndexOf(name);
    if (newIndex !== undefined) map.set(newIndex, value);
  }
}
