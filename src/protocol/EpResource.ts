import { EventHandler } from "../core/EventHandler.js";
import { AsyncReply } from "../core/AsyncReply.js";
import type { AsyncStreamReply } from "../core/AsyncStreamReply.js";
import { StreamMode } from "../data/types/StreamMode.js";
import { AsyncException } from "../core/AsyncException.js";
import { ExceptionCode } from "../core/ExceptionCode.js";
import type { DestroyedEvent } from "../core/IDestructible.js";
import { TypeDef, type FunctionTemplate, type PropertyTemplate } from "../resource/template.js";
import type { Instance, RemoteModificationDetail } from "../resource/Instance.js";
import type { IResource, IResourceContext } from "../resource/IResource.js";
import type { IDynamicRegionResource, TensorRegionRead } from "../resource/IDynamicResource.js";
import { ResourceOperation } from "../resource/ResourceOperation.js";
import { ResourceCursor } from "../resource/ResourceCursor.js";
import type { TypeDefLayout } from "./TypeDefSync.js";
import { EpMemberUnavailableError } from "./EpMemberUnavailableError.js";
import { adaptContract, typeIdOfNextNode } from "./contractBinding.js";
import {
  castArguments,
  castPropertyValue,
  encodeArguments,
  encodePropertyValue,
} from "../resource/declaredValues.js";
import { validateQuantizedArguments, validateQuantizedValue } from "../resource/QuantizedTensor.js";
import type { ResourceJournalPage, ResourceJournalQuery } from "../resource/ResourceJournal.js";
import type { EpCallOptions, EpConnection } from "./EpConnection.js";
import { Tensor } from "../data/Tensor.js";
import {
  RaggedListError,
  RaggedTensor,
  raggedOfHead,
  raggedLengthMismatch,
  raggedRowsRegion,
  type RaggedDimension,
} from "../data/RaggedTensor.js";
import { describeTensorMismatch } from "../data/TensorCast.js";
import { TensorRegion, describeMissingRegion, readRegionOffset, regionFits } from "../data/TensorRegion.js";
import { TensorHead, type RaggedHead } from "../data/TensorHead.js";
import { TensorChunks, type TensorBox } from "../data/TensorChunks.js";
import { TruRagged, TruTensor } from "../data/Tru.js";
import { TruIdentifier } from "../data/TruIdentifier.js";

/** Notification payload for a remote property change. */
export interface RemotePropertyChange {
  name: string;
  index: number;
  value: unknown;
  /**
   * Set for a change made here rather than by a notification of the node: `"write"` for the
   * optimistic value of a property write this proxy sent, `"rollback"` for the value restored
   * when the node refused that write (docs/property-writes.md).
   */
  local?: "write" | "rollback";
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
  /**
   * The boxes a reattach brought for the tensor, applied together (docs/tensor-reattach.md):
   * the parts that changed while the proxy was away. `region` is the single box when there is
   * exactly one.
   */
  regions?: readonly TensorRegion[];
  /** Where the region is, also when its elements were not sent; absent for a whole value. */
  regionOffset?: readonly number[];
  /**
   * Set when the node sent the tensor, or the region, without its elements
   * (docs/tensor-large.md): the element type and the shape of what changed.
   */
  head?: TensorHead;
}

/** What {@link EpResource.propertyWriteFailed} reports. */
export interface PropertyWriteFailure {
  readonly name: string;
  readonly index: number;
  /** The value that was written. */
  readonly value: unknown;
  /** The value the property had before the write, which it was rolled back to. */
  readonly previous: unknown;
  /** False when a newer value had arrived or been written since, which was kept. */
  readonly rolledBack: boolean;
  readonly error: AsyncException;
}

/** Options of {@link EpResource.loadTensor}. */
export interface LoadTensorOptions {
  /** Called after every chunk with the bytes received and the bytes in total. */
  onProgress?: (doneBytes: number, totalBytes: number) => void;
}

/** Options of {@link EpResource.setRegion}. */
export interface SetRegionOptions {
  /**
   * The revision the write builds on. The node applies the write only if the property is
   * still at it, and refuses it with `ExceptionCode.RevisionConflict` otherwise.
   */
  baseAge?: number | bigint;
}

/** A tensor that is being filled, or a box of a loaded tensor that is being fetched again. */
interface TensorLoad {
  index: number;
  buffer: Tensor;
  /**
   * False when the buffer is the tensor the property already holds and only boxes of it are
   * fetched, after a region that was too large to send.
   */
  whole: boolean;
  /**
   * For a whole load of a ragged head, its descriptor and offsets: the buffer is its values
   * tensor, and the completed load is the ragged value (docs/tensor-ragged.md, "Properties,
   * heads and loading").
   */
  ragged?: RaggedHead | null;
  pending: TensorBox[];
  outstanding: number;
  totalBytes: number;
  doneBytes: number;
}

interface LoadWaiter {
  reply: AsyncReply<Tensor | RaggedTensor>;
  onProgress?: (doneBytes: number, totalBytes: number) => void;
}

/**
 * How many reads {@link EpResource.getRows} makes at most: it fails when the offsets change under
 * the third, as under the first two.
 */
const RowsRetries = 3;

/** The tensor a region of a held value addresses: a tensor, or the values tensor of a ragged value. */
function valuesOfHeld(value: unknown): Tensor | undefined {
  return value instanceof Tensor ? value : value instanceof RaggedTensor ? value.values : undefined;
}

/**
 * A held value over a new object of its elements, so that code comparing references sees a
 * change: a tensor, or a ragged value with the same offsets.
 */
function overValues(held: unknown, values: Tensor): Tensor | RaggedTensor {
  return held instanceof RaggedTensor ? held.withValues(values) : values;
}

/** The most elements a tensor that is loaded here may have; a larger one is read by region. */
const MaximumLoadedElements = 0x7fff_ffff;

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
export class EpResource implements IResource, IDynamicRegionResource {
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
  /**
   * Fires when the node refused or failed a property write this proxy sent, after the optimistic
   * value was rolled back (docs/property-writes.md).
   */
  readonly propertyWriteFailed = new EventHandler<PropertyWriteFailure>();

  /** The optimistic writes not answered yet, per property: what to restore if one fails. */
  private readonly pendingWrites = new Map<number, { token: number; previous: unknown }>();
  private writeTokens = 0;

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
  /** The request for the whole state in flight, while {@link resynchronizing} is true. */
  private resynchronization: AsyncReply<void> | null = null;

  // The tensor state of the proxy (docs/tensor-large.md, "Proxy"). A property is unloaded
  // (a head and no load), loading (a head and a load) or loaded (neither, or a load that
  // only fetches boxes of the tensor held).

  /** Properties whose tensor the node holds and this proxy does not, or not yet. */
  private readonly heads = new Map<number, TensorHead>();
  private readonly loads = new Map<number, TensorLoad>();
  private readonly loadWaiters = new Map<number, LoadWaiter[]>();
  /** Properties {@link loadTensor} was called for: later heads for them load too. */
  private readonly keepLoaded = new Set<number>();
  /**
   * The offsets counter of each property (docs/tensor-ragged.md, "Properties, heads and
   * loading"): incremented on every whole value and every head received, whatever the state.
   * Local, never sent; {@link getRows} keys on it.
   */
  private readonly offsetsCounters = new Map<number, number>();
  /**
   * Counts the changes of definition (docs/typedef-sync.md): a property may have another index
   * after one, so {@link getRows} reads again across it.
   */
  private definitionChanges = 0;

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

  /**
   * The node notifies this proxy, or will once the connection is restored. False before the
   * attach and after a detach, and when the node gave up the attachment and refused a new one
   * ({@link EpConnection.onResourceLost}). A resource the node no longer has when the connection
   * is restored is not noticed here.
   */
  attached = false;

  typeDefId?: bigint;
  /** @internal See {@link typeIdOfNextNode}. */
  [typeIdOfNextNode] = false;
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
    const oldHeads = new Map(this.heads);
    const oldKept = new Set(this.keepLoaded);
    const oldCounters = new Map(this.offsetsCounters);
    this.heads.clear();
    this.keepLoaded.clear();
    this.offsetsCounters.clear();
    // A read of rows in flight was computed for the old layout.
    this.definitionChanges++;
    // A load is of the member layout it was started for.
    for (const index of [...this.loads.keys()]) this.loads.delete(index);
    const waiting = [...this.loadWaiters.values()].flat();
    this.loadWaiters.clear();
    for (const waiter of waiting)
      waiter.reply.triggerError(new Error("The definition of the resource changed."));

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
      if (oldHeads.has(oldIndex)) this.heads.set(property.index, oldHeads.get(oldIndex)!);
      if (oldKept.has(oldIndex)) this.keepLoaded.add(property.index);
      if (oldCounters.has(oldIndex)) this.offsetsCounters.set(property.index, oldCounters.get(oldIndex)!);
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
    this.pendingWrites.delete(index);
    this.offsetsChanged(index);
    if (value instanceof TensorHead && !this.cache.has(index)) {
      // A tensor the node sent without its elements reads as null until it is loaded
      // (docs/tensor-large.md); the attach loads the ones that are wanted.
      this.heads.set(index, value);
      this.setVisible(index, null);
    } else {
      // A head ends a load in flight and begins a new one when the tensor is wanted; it is
      // started by `restartLoads`.
      this.takeState(index, value);
    }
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
      // The boxes logged for the subscribers of a relay do not lead to this value.
      this.instance.clearRegionLog(index);
    }
  }

  /**
   * The revision at which a property was last modified, as this proxy holds it.
   *
   * @param property the index of the property, or its name
   */
  getAge(property: number | string): number {
    const index = typeof property === "string" ? this.requireProperty(property).index : property;
    return this.propertyAges.get(index) ?? 0;
  }

  /** Last known modification date for a property index. */
  getModificationDate(index: number): Date | undefined {
    return this.propertyModificationDates.get(index);
  }

  /**
   * @internal Merge the answer to a reattach: the properties the node sent whole, and then
   * the boxes of the tensors that changed in part (docs/tensor-reattach.md).
   *
   * @param regions the ninth item of the reply as it was parsed; `undefined` when the node
   *   sent none or is of another generation than this copy
   */
  applyDelta(delta: readonly RemotePropertyValue[], regions?: unknown): void {
    for (const pv of delta) {
      this.setPropertySnapshot(pv.index, pv.age, pv.date, pv.value);
      // A whole value is something later regions can build on again.
      this.unsynchronized.delete(pv.index);
    }
    if (regions != null) this.applyRegionDeltas(regions);
    this.restartLoads();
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
    // A notification for an index the type does not have is dropped.
    if (!this.typeDef.getPropertyByIndex(index)) return;
    if (!this.isNewerPropertyRevision(index, cursor)) return;

    // The node validates before it sends, so this is a peer that broke its own declaration.
    // The update is dropped, the copy keeps its last valid value and revision, and the node
    // is asked for the whole state.
    const declared = this.declaredTypeDef.getPropertyByIndex(index);
    if (describeStateMismatch(declared?.valueType, value) !== null) {
      this.requestResynchronization(index, cursor?.revision ?? 0n);
      return;
    }

    // A whole value is something later regions can build on again.
    this.unsynchronized.delete(index);

    // A head ends a load in flight and starts a new one when the tensor is wanted.
    const { visible, head, started } = this.takeState(index, value);
    this.applyPropertyValue(index, visible, cursor, date ?? new Date(), head ? { head } : undefined);
    if (started) this.pump(started);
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

    // Three states (docs/tensor-large.md): loaded, where the tensor is the property's value;
    // loading, where a buffer is being filled; and unloaded, where only the head is held.
    // A ragged value as the Value of a region is refused before the region is looked at, and
    // the copy, which has missed a revision, is taken whole (docs/tensor-ragged.md, "Heads").
    if (value instanceof RaggedTensor) {
      this.requestResynchronization(index, cursor.revision);
      return;
    }

    const head = this.heads.get(index);
    let load = this.loads.get(index);
    const held = this.properties[index];
    // A region of a ragged property is one of its values tensor.
    const current = load?.buffer ?? (head === undefined ? valuesOfHeld(held) : undefined);
    const elements = value instanceof Tensor ? value : undefined;
    // A region that was too large to send: its shape, and no elements.
    const regionHead = value instanceof TensorHead ? value : undefined;
    const part = elements ?? regionHead;
    const shape = current?.shape ?? head?.shape;
    const element = current?.element ?? head?.element;
    const start = readRegionOffset(offset);

    // The region is a change to one revision of the tensor. A copy at another revision has
    // missed an update, whatever lost it, and the elements would land on old content. The
    // check compares ages and not elements, so it is the same in all three states.
    if (
      // The update belongs to another generation than this copy.
      !this.cursor.generation.equals(cursor.generation) ||
      // This copy is at another revision than the one the update builds on.
      this.getAge(index) !== readRegionBase(baseAge) ||
      shape === undefined ||
      part === undefined ||
      start === null ||
      part.element !== element ||
      !regionFits(shape, start, part.shape)
    ) {
      this.requestResynchronization(index, cursor.revision);
      return;
    }

    const region = elements ? new TensorRegion(start, elements) : undefined;
    let fetch: TensorLoad | undefined;

    if (current && region) {
      current.assignRegion(region);
    } else if (current && regionHead) {
      // The elements are fetched in chunks into the tensor held. Until they arrive the copy
      // is behind in that box.
      if (!load) {
        load = { index, buffer: current, whole: false, pending: [], outstanding: 0, totalBytes: 0, doneBytes: 0 };
        this.loads.set(index, load);
      }
      load.pending.push(
        ...TensorChunks.planBox(start, regionHead.shape, current.elementSize, this.connection.chunkBytes),
      );
      load.totalBytes += regionHead.byteLength;
      fetch = load;
    }

    // A new object over the same buffer, so that code comparing references sees a change.
    // While a tensor is loading, or boxes of it are fetched, the property reads as it did.
    const loaded = current !== undefined && load === undefined;
    const visible = loaded ? overValues(held, current.withSameBuffer()) : this.properties[index];

    this.applyPropertyValue(index, visible, cursor, date ?? new Date(), {
      region,
      regionOffset: start,
      head: regionHead,
      unloaded: !loaded,
    });

    if (fetch) this.pump(fetch);
  }

  /** Record a value of property `index` and tell everything that listens. */
  private applyPropertyValue(
    index: number,
    value: unknown,
    cursor: ResourceCursor | undefined,
    recordedAt: Date,
    detail?: RemoteModificationDetail,
  ): void {
    const region = detail?.region;
    // The node's value replaces an optimistic one: a failure of that write restores nothing.
    this.pendingWrites.delete(index);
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
      else if (detail?.regions?.length === 1) change.region = detail.regions[0];
      if (detail?.regions) change.regions = detail.regions;
      if (detail?.regionOffset) change.regionOffset = detail.regionOffset;
      if (detail?.head) change.head = detail.head;
      this.propertyModified.emit(change);
      // The subscribers of a relay are sent a whole value for the boxes of a reattach. A
      // relay that does not hold the tensor at this revision has only its head to send.
      const held = detail?.regions && detail.unloaded ? this.heads.get(index) : undefined;
      if (cursor)
        this.instance?.applyRemotePropertyModification(
          pt,
          value,
          cursor,
          recordedAt,
          region,
          held ? { ...detail, head: held } : detail,
        );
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

    const request = this.connection.resynchronize(this);
    this.resynchronization = request;
    request.error(() => {
      // The properties stay marked, so the next update that cannot be applied asks again.
      this.resynchronizing = false;
      if (this.resynchronization === request) this.resynchronization = null;
    });
  }

  /**
   * Asks the node for the whole state, as for a property that cannot be trusted, and resolves
   * when the request in flight has been answered: `true` when the state was merged, `false`
   * when the node did not send it (a value the limits of this side refuse, for one).
   */
  private resynchronizeProperty(index: number, revision: bigint): Promise<boolean> {
    this.requestResynchronization(index, revision);
    const request = this.resynchronizing ? this.resynchronization : null;
    return new Promise((resolve) => {
      if (!request) resolve(false);
      else request.then(() => resolve(true), () => resolve(false));
    });
  }

  /**
   * @internal A notification of property `index` arrived and its value could not be read. The
   * copy keeps its last value and revision, is no longer trusted, and the node is asked for the
   * whole state (docs/protocol-compatibility.md).
   *
   * @param discardedRevision the revision the notification that was dropped gave the property
   */
  distrustProperty(index: number, discardedRevision: bigint): void {
    if (!this.typeDef.getPropertyByIndex(index)) return;
    this.requestResynchronization(index, discardedRevision);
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
      if (describeStateMismatch(declared?.valueType, pv.value) !== null) continue;

      // A marked property takes the snapshot even at the revision already recorded: the
      // revision is right and the content is what could not be trusted.
      const propertyCursor = new ResourceCursor(cursor.generation, age);
      if (!marked && sameGeneration && !this.isNewerPropertyRevision(index, propertyCursor)) continue;

      const { visible, head, started } = this.takeState(index, pv.value);
      this.applyPropertyValue(index, visible, propertyCursor, pv.date ?? new Date(), head ? { head } : undefined);
      if (started) this.pump(started);
    }

    this.resynchronizing = false;
    this.resynchronization = null;

    // The node replaced the attachment, which dropped its event subscriptions.
    this.reconcileSubscriptionsAfterResynchronization();

    if (again) {
      for (const [index, revision] of this.unsynchronized) {
        this.requestResynchronization(index, revision);
        break;
      }
    }
  }

  // ---- tensors beyond one packet, region reads and writes ---------------------
  //
  // docs/tensor-large.md, docs/tensor-region-writes.md, docs/tensor-reattach.md. Nothing here
  // awaits between reading the state of a property and changing it, so each method is one
  // step in the order of the notifications of the connection.

  private requireProperty(name: string): PropertyTemplate {
    const property = this.typeDef.getPropertyByName(name);
    if (!property)
      throw this.missingMember(name, "property", `\`${this.typeDef.className}\` has no property \`${name}\`.`);
    return property;
  }

  /**
   * The element type and the shape of a tensor property whose elements this proxy does not
   * hold; `null` when the property is loaded or holds no tensor.
   */
  getTensorHead(name: string): TensorHead | null {
    const property = this.typeDef.getPropertyByName(name);
    return (property && this.heads.get(property.index)) ?? null;
  }

  private wanted(index: number, head: TensorHead): boolean {
    if (head.length > MaximumLoadedElements) return false;
    if (this.keepLoaded.has(index) || this.loadWaiters.has(index)) return true;
    const bound = this.connection?.maximumTensorSize ?? 0;
    return bound > 0 && head.byteLength <= bound;
  }

  /** Replaces whatever load the property had. */
  private beginLoad(index: number, head: TensorHead): TensorLoad {
    if (head.length > MaximumLoadedElements)
      throw new RangeError(
        `${head.toString()} has more elements than a tensor can hold here; read it with getRegion.`,
      );

    // A ragged head loads its values tensor; its offsets came with it.
    const buffer = Tensor.zeros(head.element, head.shape);
    const load: TensorLoad = {
      index,
      buffer,
      whole: true,
      ragged: head.ragged,
      pending: TensorChunks.plan(head.shape, buffer.elementSize, this.requireConnection().chunkBytes),
      outstanding: 0,
      totalBytes: head.byteLength,
      doneBytes: 0,
    };
    this.loads.set(index, load);
    return load;
  }

  private isCurrent(load: TensorLoad): boolean {
    return this.loads.get(load.index) === load;
  }

  private pump(load: TensorLoad): void {
    const connection = this.connection;
    const window = Math.max(Math.trunc(connection.tensorFetchWindow), 1);
    while (this.isCurrent(load) && load.pending.length > 0 && load.outstanding < window) {
      const chunk = load.pending.shift()!;
      load.outstanding++;
      connection.sendGetPropertyRegion(this.instanceId, load.index, chunk.offset, chunk.size).then(
        (read) => this.onChunk(load, chunk.offset, Number(read.age), read.value),
        (error) => this.onChunkFailed(load, error),
      );
    }
  }

  /**
   * Runs in the order of the notifications of the connection. By that order the chunk holds
   * every modification up to its age, and every later one arrives after it and is written
   * over it, so the proxy only has to write what arrives.
   */
  private onChunk(load: TensorLoad, offset: readonly number[], age: number, region: Tensor): void {
    if (!this.isCurrent(load)) return;

    const index = load.index;
    const held = this.getAge(index);

    if (
      age !== held ||
      region.element !== load.buffer.element ||
      !regionFits(load.buffer.shape, offset, region.shape)
    ) {
      // A notification was lost, or the node answered something else. The load is abandoned;
      // the whole state brings a head, which starts it again if it is wanted.
      this.loads.delete(index);
      this.requestResynchronization(index, BigInt(Math.max(age, held)));
      return;
    }

    load.buffer.assignRegion(new TensorRegion(offset, region));
    load.outstanding--;
    load.doneBytes += region.data.byteLength;
    const done = load.pending.length === 0 && load.outstanding === 0;

    for (const waiter of this.loadWaiters.get(index)?.slice() ?? [])
      waiter.onProgress?.(load.doneBytes, load.totalBytes);

    if (done) this.completeLoad(load);
    else this.pump(load);
  }

  /**
   * @internal The node gave up the attachment of this proxy and refused a new one. The values
   * stay as they are; what waits for elements fails.
   */
  attachmentLost(error: AsyncException): void {
    this.attached = false;
    // Should the application reattach this proxy, it asks for every property.
    this.needsFullReattach = true;
    this.keepLoaded.clear();
    for (const load of [...this.loads.values()]) this.onChunkFailed(load, error);
    const waiting = [...this.loadWaiters.values()].flat();
    this.loadWaiters.clear();
    for (const waiter of waiting) waiter.reply.triggerError(error);
  }

  private onChunkFailed(load: TensorLoad, error: unknown): void {
    if (!this.isCurrent(load)) return;
    const index = load.index;

    this.loads.delete(index);
    const waiters = this.loadWaiters.get(index);
    this.loadWaiters.delete(index);

    // The tensor of an earlier revision must not read as the current one.
    if (load.whole && this.heads.has(index)) this.setVisible(index, null);

    const exception = AsyncException.from(error);
    for (const waiter of waiters ?? []) waiter.reply.triggerError(exception);

    // A box that could not be fetched leaves the copy behind in that box.
    if (!load.whole) this.requestResynchronization(index, BigInt(this.getAge(index)));
  }

  private completeLoad(load: TensorLoad): void {
    if (!this.isCurrent(load)) return;
    const index = load.index;

    this.loads.delete(index);
    if (load.whole) this.heads.delete(index);

    // A new object over the same buffer, so that code comparing references sees a change. A
    // ragged head's load is the ragged value of its offsets over the buffer.
    const value = load.whole
      ? load.ragged
        ? raggedOfHead(load.ragged.descriptor, load.ragged.offsets, load.buffer)
        : load.buffer
      : overValues(this.properties[index], load.buffer.withSameBuffer());
    const waiters = this.loadWaiters.get(index);
    this.loadWaiters.delete(index);

    const generation = this.propertyCursors.get(index)?.generation ?? this.cursor.generation;
    this.applyPropertyValue(
      index,
      value,
      new ResourceCursor(generation, BigInt(this.getAge(index))),
      this.getModificationDate(index) ?? new Date(),
    );

    for (const waiter of waiters ?? []) waiter.reply.trigger(value);
  }

  /**
   * Takes a whole value, or a head, as the state of a property. It ends a load that is in
   * flight: an inline value makes the property loaded, a head makes it unloaded and begins a
   * new load when the tensor is wanted. `visible` is what the property reads as; a load that
   * was begun is in `started` and has to be pumped by the caller.
   */
  private takeState(
    index: number,
    value: unknown,
  ): { visible: unknown; head: TensorHead | undefined; started: TensorLoad | undefined } {
    this.loads.delete(index);
    // A whole value or a head: the only way the offsets of a ragged property change.
    this.offsetsChanged(index);

    if (!(value instanceof TensorHead)) {
      this.heads.delete(index);
      this.setVisible(index, value);

      const waiters = this.loadWaiters.get(index);
      this.loadWaiters.delete(index);
      for (const waiter of waiters ?? []) {
        if (value instanceof Tensor || value instanceof RaggedTensor) waiter.reply.trigger(value);
        else waiter.reply.triggerError(new Error("The property no longer holds a tensor."));
      }
      return { visible: value, head: undefined, started: undefined };
    }

    this.heads.set(index, value);
    let started: TensorLoad | undefined;
    // The previous tensor stays readable until the new one is complete.
    if (this.wanted(index, value) && this.connection) started = this.beginLoad(index, value);
    else this.setVisible(index, null);

    return { visible: this.properties[index] ?? null, head: value, started };
  }

  /**
   * @internal Loads the tensors the connection's `maximumTensorSize` covers. An attach
   * completes when they are loaded, so typed code finds the tensor.
   */
  loadWanted(): AsyncReply<boolean> {
    const reply = new AsyncReply<boolean>();
    const started: TensorLoad[] = [];
    const waiting: AsyncReply<Tensor | RaggedTensor>[] = [];

    for (const [index, head] of this.heads) {
      if (this.loads.has(index) || !this.wanted(index, head)) continue;
      const waiter: LoadWaiter = { reply: new AsyncReply<Tensor | RaggedTensor>() };
      const list = this.loadWaiters.get(index) ?? [];
      list.push(waiter);
      this.loadWaiters.set(index, list);
      waiting.push(waiter.reply);
      started.push(this.beginLoad(index, head));
    }

    if (waiting.length === 0) {
      reply.trigger(true);
      return reply;
    }

    let remaining = waiting.length;
    for (const waiter of waiting)
      waiter
        .onReady(() => {
          if (--remaining === 0) reply.trigger(true);
        })
        .error((exception) => reply.triggerError(exception));

    for (const load of started) this.pump(load);
    return reply;
  }

  /**
   * Loads a tensor property the node sent without its elements, in chunks, and keeps it
   * loaded: a later head for it loads too. The copy equals the node's tensor at the revision
   * the proxy holds, also while the node keeps changing it (docs/tensor-large.md, "Loading").
   * A ragged property loads its values tensor and gives the ragged value
   * (docs/tensor-ragged.md); the type parameter names what the caller expects.
   */
  loadTensor<T extends Tensor | RaggedTensor = Tensor>(name: string, options: LoadTensorOptions = {}): AsyncReply<T> {
    const property = this.requireProperty(name);
    const index = property.index;
    const reply = new AsyncReply<T>();

    this.keepLoaded.add(index);

    const head = this.heads.get(index);
    if (!head) {
      const held = this.properties[index];
      if (held instanceof Tensor || held instanceof RaggedTensor) reply.trigger(held as T);
      else reply.triggerError(new Error(`Property \`${property.name}\` holds no tensor to load.`));
      return reply;
    }

    if (head.length > MaximumLoadedElements) {
      this.keepLoaded.delete(index);
      reply.triggerError(
        new RangeError(
          `Property \`${property.name}\` is ${head.toString()}, which has more elements than a tensor ` +
            "can hold here; read it with getRegion.",
        ),
      );
      return reply;
    }

    let started: TensorLoad | undefined;
    try {
      if (!this.loads.get(index)?.whole) started = this.beginLoad(index, head);
    } catch (error) {
      reply.triggerError(AsyncException.from(error));
      return reply;
    }

    const list = this.loadWaiters.get(index) ?? [];
    list.push({ reply: reply as unknown as AsyncReply<Tensor | RaggedTensor>, onProgress: options.onProgress });
    this.loadWaiters.set(index, list);

    if (started) this.pump(started);
    return reply;
  }

  /**
   * Drops the elements of a tensor property and stops keeping it loaded. The property reads
   * as `null` and {@link getTensorHead} gives its shape.
   */
  unloadTensor(name: string): void {
    const property = this.requireProperty(name);
    const index = property.index;

    this.keepLoaded.delete(index);
    this.loads.delete(index);

    const held = this.properties[index];
    if (!this.heads.has(index) && held instanceof Tensor && held.data.length > 0)
      this.heads.set(index, TensorHead.of(held));
    // A ragged value keeps its offsets in its head; one without elements has no head.
    if (!this.heads.has(index) && held instanceof RaggedTensor && held.values.data.length > 0)
      this.heads.set(index, TensorHead.of(held));

    const changed = this.heads.has(index) && this.properties[index] != null;
    if (changed) this.setVisible(index, null);

    const waiters = this.loadWaiters.get(index);
    this.loadWaiters.delete(index);
    for (const waiter of waiters ?? [])
      waiter.reply.triggerError(new Error(`Property \`${property.name}\` was unloaded.`));

    if (changed) for (const callback of this.propertyListeners.get(index) ?? []) callback(null);
  }

  /**
   * Reads a part of a tensor property without holding the rest. A loaded property is answered
   * from the copy; otherwise the node is asked. The result is the caller's own.
   */
  getRegion(name: string, offset: readonly number[], size: readonly number[]): AsyncReply<Tensor> {
    const property = this.requireProperty(name);
    const index = property.index;
    const reply = new AsyncReply<Tensor>();

    const head = this.heads.get(index);
    const value = this.properties[index];
    // A region of a ragged property is one of its values tensor (docs/tensor-ragged.md).
    const held = !head && !this.loads.has(index) ? valuesOfHeld(value) : undefined;
    const shape = held?.shape ?? head?.shape;
    const described = head ? head.describeWithValues() : describeHeld(value);

    if (!shape) {
      reply.triggerError(new Error(`Property \`${property.name}\` holds no tensor to take a region of.`));
      return reply;
    }

    if (!regionFits(shape, offset, size)) {
      reply.triggerError(
        new RangeError(
          `Property \`${property.name}\` is ${described} and ` +
            `${describeMissingRegion(offset, size)}.`,
        ),
      );
      return reply;
    }

    if (held) {
      reply.trigger(held.copyRegion(offset, size));
      return reply;
    }

    return this.requireConnection()
      .sendGetPropertyRegion(this.instanceId, index, offset, size)
      .then((read) => read.value);
  }

  /**
   * Changes a part of a tensor property by sending that part (docs/tensor-region-writes.md).
   * With `baseAge` the write is applied only if the property is still at that revision, and
   * refused with `ExceptionCode.RevisionConflict` otherwise. The reply is the revision the
   * write was given. This proxy's copy changes when the notification of the write arrives, as
   * it does for every other subscriber.
   *
   * @param property the name of the property, or its index
   * @throws what can be checked here, before anything is sent, with the node's messages
   */
  setRegion(
    property: string | number,
    offset: readonly number[],
    value: Tensor,
    options: SetRegionOptions = {},
  ): AsyncReply<number> {
    const pt =
      typeof property === "string" ? this.requireProperty(property) : this.typeDef.getPropertyByIndex(property);
    if (!pt) throw new Error("Property index not found.");
    if (!(value instanceof Tensor)) throw new TypeError("The elements of a region are a tensor.");
    const index = pt.index;

    const head = this.heads.get(index);
    const current = this.properties[index];
    // A ragged copy is checked on its values tensor, and named with it (docs/tensor-ragged.md,
    // "Region requests and notifications").
    const held = !head ? valuesOfHeld(current) : undefined;
    const declared = this.declaredTypeDef.getPropertyByIndex(index)?.valueType;
    const description = head
      ? head.describeWithValues()
      : held
        ? describeHeld(current)
        : (declared as { toString(): string } | undefined)?.toString();
    const element =
      held?.element ??
      head?.element ??
      (declared instanceof TruTensor || declared instanceof TruRagged ? declared.element.identifier : undefined);
    const shape = held?.shape ?? head?.shape;

    if (element !== undefined && element !== value.element)
      throw new TypeError(
        `Property \`${pt.name}\` is ${description} and cannot take a region of ` +
          `Tensor<${TruIdentifier[value.element]}>.`,
      );

    if (shape && !regionFits(shape, offset, value.shape))
      throw new RangeError(
        `Property \`${pt.name}\` is ${description} and ${describeMissingRegion(offset, value.shape)}.`,
      );

    return this.requireConnection().sendSetPropertyRegion(this.instanceId, index, options.baseAge, offset, value);
  }

  /** One more whole value or head of the property: its offsets may have changed. */
  private offsetsChanged(index: number): void {
    this.offsetsCounters.set(index, (this.offsetsCounters.get(index) ?? 0) + 1);
  }

  /**
   * The rows a ragged property has as this proxy holds it (docs/tensor-ragged.md, "Region
   * updates and region writes"): its shape and offsets, from the head of an unloaded or loading
   * property or from the loaded copy, which is `loaded` when it can answer a read itself.
   *
   * @throws a TypeError for a property that is not ragged, named as the region messages name it
   */
  private rowsOf(property: PropertyTemplate): {
    shape: readonly RaggedDimension[];
    offsets: readonly Uint32Array[];
    element: TruIdentifier;
    loaded: RaggedTensor | undefined;
  } {
    const index = property.index;
    const head = this.heads.get(index);
    const value = this.properties[index];
    if (head?.ragged)
      return {
        shape: head.ragged.descriptor.sizes as RaggedDimension[],
        offsets: head.ragged.offsets,
        element: head.element,
        loaded: undefined,
      };
    if (!head && value instanceof RaggedTensor)
      return {
        shape: value.shape,
        offsets: value.offsets,
        element: value.element,
        loaded: this.loads.has(index) ? undefined : value,
      };
    const declared = this.declaredTypeDef.getPropertyByIndex(index)?.valueType;
    const description = head
      ? head.toString()
      : value instanceof Tensor
        ? value.toString()
        : (declared as { toString(): string } | undefined)?.toString();
    if (description === undefined || (!head && !(value instanceof Tensor) && declared instanceof TruRagged))
      throw new TypeError(`Property \`${property.name}\` holds no ragged value to take rows of.`);
    throw new TypeError(`Property \`${property.name}\` is ${description} and has no rows.`);
  }

  /**
   * Reads rows `first` to `first + count` of a ragged property, as a ragged value of those rows
   * with its offsets rebased to 0 (docs/tensor-ragged.md, "Region updates and region writes").
   * The rows are one run of the values tensor, computed from the offsets the proxy holds and read
   * with {@link getRegion}; a loaded copy answers itself. When a whole value, a head or a change
   * of definition arrives while the run is read, whether the read succeeds or fails, the offsets
   * may have changed and the run is computed and read again. When the reply's age is not the age
   * the proxy holds, or the property cannot be trusted, the proxy has missed a value (one the
   * limits of this side refuse, for one): the whole state is asked for and the run read again.
   * At most three reads are made: the read fails when the offsets change under the third, and
   * when the node's value does not arrive.
   *
   * @throws what can be checked here, before anything is sent: a property that is not ragged,
   *   rows that do not exist
   */
  getRows(name: string, first: number, count: number): AsyncReply<RaggedTensor> {
    this.requireProperty(name);
    const reply = new AsyncReply<RaggedTensor>();

    const attempt = (changes: number): void => {
      let property: PropertyTemplate;
      let rows: ReturnType<EpResource["rowsOf"]>;
      try {
        // A change of definition may have given the property another index.
        property = this.requireProperty(name);
        rows = this.rowsOf(property);
        checkRows(property.name, rows.shape[0] as number, first, count, "GetRows cannot read");
      } catch (error) {
        reply.triggerError(error instanceof Error ? error : new Error(String(error)));
        return;
      }
      if (rows.loaded) {
        reply.trigger(rows.loaded.rows(first, count));
        return;
      }

      const region = raggedRowsRegion(rows.shape, rows.offsets, first, count);
      const shape = [count, ...rows.shape.slice(1)];
      // Nothing to read: no rows, or rows without elements.
      if (count === 0 || region.size[0] === 0) {
        reply.trigger(new RaggedTensor(rows.element, shape, region.offsets, Tensor.zeros(rows.element, region.size)));
        return;
      }

      const index = property.index;
      const counter = this.offsetsCounters.get(index) ?? 0;
      const definition = this.definitionChanges;
      // Every notification up to the reply's age has arrived before it: a whole value or a head
      // among them, or a change of definition, may have changed the offsets the run came from.
      const moved = (): boolean =>
        this.definitionChanges !== definition || (this.offsetsCounters.get(index) ?? 0) !== counter;
      const changed = (): void => {
        if (changes + 1 >= RowsRetries)
          reply.triggerError(
            new Error(`The rows of \`${property.name}\` changed ${RowsRetries} times while they were read.`),
          );
        else attempt(changes + 1);
      };
      const missed = (age: number): Error =>
        new Error(
          `The rows of \`${property.name}\` cannot be read: the node has revision ${age} of the property ` +
            `and this proxy holds revision ${this.getAge(index)}.`,
        );

      this.requireConnection()
        .sendGetPropertyRegion(this.instanceId, index, region.offset, region.size)
        .then(
          (read) => {
            if (moved()) return changed();
            // The proxy holds another revision than the one read, with every notification up to
            // it arrived: it has missed a value, which may have had other offsets.
            const age = Number(read.age);
            if (this.unsynchronized.has(index) || age !== this.getAge(index)) {
              if (changes + 1 >= RowsRetries) {
                reply.triggerError(missed(age));
                return;
              }
              void this.resynchronizeProperty(index, BigInt(age)).then((merged) => {
                if (merged) attempt(changes + 1);
                else reply.triggerError(missed(age));
              });
              return;
            }
            try {
              reply.trigger(new RaggedTensor(rows.element, shape, region.offsets, read.value));
            } catch (error) {
              reply.triggerError(AsyncException.from(error));
            }
          },
          (error) => {
            // A run of offsets that changed may be outside the values tensor the node now has.
            if (moved()) changed();
            else reply.triggerError(AsyncException.from(error));
          },
        );
    };

    attempt(0);
    return reply;
  }

  /**
   * Writes rows from row `first` of a ragged property whose lengths equal the ones it has
   * (docs/tensor-ragged.md, "Region updates and region writes"): the rows are converted by
   * rule 2r against the declaration, with the first size the number of rows given, compared
   * with the offsets the proxy holds, and sent as one region of the values tensor with `Base`
   * the age the proxy holds, so a change it has not seen yet makes the write fail with
   * `RevisionConflict` instead of landing in other rows. The reply is the revision the write was
   * given.
   *
   * @param rows a list of rows as rule 2r takes it, or a ragged value
   * @throws what can be checked here, before anything is sent: a property that is not ragged,
   *   rows that do not exist, rows that rule 2r refuses or whose lengths differ
   */
  setRows(name: string, first: number, rows: unknown): AsyncReply<number> {
    const property = this.requireProperty(name);
    const index = property.index;
    const held = this.rowsOf(property);
    const count = rows instanceof RaggedTensor ? rows.rowCount : Array.isArray(rows) ? rows.length : NaN;
    if (Number.isNaN(count))
      throw new TypeError(`SetRows writes a list of rows or a ragged value; it was given ${typeof rows}.`);
    checkRows(property.name, held.shape[0] as number, first, count, "SetRows cannot write");

    // Rule 2r against the declaration, the first size the number of rows given.
    const sizes = [count, ...held.shape.slice(1)];
    let given: RaggedTensor;
    if (rows instanceof RaggedTensor) given = rows;
    else
      try {
        given = RaggedTensor.fromList(new TruRagged(held.element, false, sizes), rows);
      } catch (error) {
        if (error instanceof RaggedListError)
          throw new TypeError(`The rows of \`${property.name}\` cannot be written: ${error.message}.`);
        throw error;
      }

    const expected = new TruRagged(held.element, false, sizes);
    if (given.element !== held.element || given.shape.some((size, i) => size !== sizes[i]))
      throw new TypeError(
        `The rows of \`${property.name}\` from row ${first} are ${expected.toString()}; SetRows was given ${given.toString()}.`,
      );

    const run = raggedRowsRegion(held.shape, held.offsets, first, count);
    const mismatch = raggedLengthMismatch(sizes, run.offsets, given.offsets);
    if (mismatch)
      throw new RangeError(
        `Item [${mismatch.path.join(",")}] has ${mismatch.given} entries where the offsets of ` +
          `\`${property.name}\` give ${mismatch.held}; SetRows keeps the row lengths.`,
      );

    return this.setRegion(index, run.offset, given.values, { baseAge: this.getAge(index) });
  }

  /**
   * @internal The ages a reattach names (docs/tensor-reattach.md, "Request"): every property
   * whose copy is a tensor or a head, and every property when the connection asks for it. A
   * property whose content cannot be trusted is given an age no node has, so that it is sent
   * whole.
   */
  reattachAges(every: boolean): Map<number, bigint> | null {
    if (this.needsFullReattach) return null;

    const ages = new Map<number, bigint>();
    for (const property of (this.remoteTemplate ?? this.typeDef).properties) {
      const index = property.index;
      if (!this.cache.has(index)) continue;
      const value = this.properties[index];
      if (!every && !(value instanceof Tensor) && !(value instanceof RaggedTensor) && !this.heads.has(index)) continue;
      ages.set(index, this.unsynchronized.has(index) ? 0xffff_ffff_ffff_ffffn : BigInt(this.getAge(index)));
    }
    return ages.size === 0 ? null : ages;
  }

  /**
   * Applies the region deltas of a reattach reply: for each property the boxes that changed
   * since the age this proxy named. A delta that does not build on the age held, or does not
   * fit the copy, is never guessed at: the property is taken whole.
   */
  private applyRegionDeltas(regions: unknown): void {
    if (!(regions instanceof Map)) return;

    for (const [key, entry] of regions as Map<unknown, unknown>) {
      const index = readIndex(key);
      const pt = index === null ? undefined : this.typeDef.getPropertyByIndex(index);
      if (index === null || !pt) continue;

      const held = this.getAge(index);
      const head = this.heads.get(index);
      const load = this.loads.get(index);
      const value = this.properties[index];
      // The boxes of a ragged property are regions of its values tensor.
      const target = load?.buffer ?? (!head ? valuesOfHeld(value) : undefined);
      const shape = target?.shape ?? head?.shape;
      const element = target?.element ?? head?.element;

      let age = 0;
      let date = new Date();
      const boxes: TensorRegion[] = [];
      let valid = Array.isArray(entry) && Array.isArray(entry[3]) && shape !== undefined;

      if (valid) {
        const delta = entry as unknown[];
        age = readRegionBase(delta[0]) ?? 0;
        if (delta[1] instanceof Date) date = delta[1];
        // This copy is at another revision than the one the delta builds on.
        valid = readRegionBase(delta[0]) !== null && readRegionBase(delta[2]) === held;

        for (const item of delta[3] as unknown[]) {
          if (!valid) break;
          const offset = Array.isArray(item) ? readRegionOffset(item[0]) : null;
          const elements: unknown = Array.isArray(item) ? item[1] : undefined;
          if (
            offset === null ||
            !(elements instanceof Tensor) ||
            elements.element !== element ||
            !regionFits(shape!, offset, elements.shape)
          )
            valid = false;
          else boxes.push(new TensorRegion(offset, elements));
        }
      }

      if (!valid) {
        this.requestResynchronization(index, BigInt(Math.max(age, held)));
        continue;
      }

      // Together, before any consumer is told: the boxes hold the elements of one moment.
      if (target) for (const box of boxes) target.assignRegion(box);

      const loaded = target !== undefined && load === undefined;
      this.applyPropertyValue(
        index,
        loaded ? overValues(value, target.withSameBuffer()) : this.properties[index],
        new ResourceCursor(this.cursor.generation, BigInt(age)),
        date,
        { regions: boxes, unloaded: !loaded },
      );
    }
  }

  /**
   * Loads that were in flight on a connection that is gone are started again from the state
   * the reattach left: their requests were lost with the connection. So is the load of every
   * tensor that is to be kept loaded.
   */
  private restartLoads(): void {
    const restarted: TensorLoad[] = [];
    const behind: number[] = [];

    for (const load of [...this.loads.values()]) {
      const head = load.whole ? this.heads.get(load.index) : undefined;
      if (head) {
        if (load.outstanding > 0 || load.pending.length > 0) restarted.push(this.beginLoad(load.index, head));
      } else {
        this.loads.delete(load.index);
        behind.push(load.index);
      }
    }

    for (const [index, head] of this.heads)
      if (!this.loads.has(index) && this.wanted(index, head)) restarted.push(this.beginLoad(index, head));

    for (const load of restarted) this.pump(load);
    for (const index of behind) this.requestResynchronization(index, BigInt(this.getAge(index)));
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
   * here, before anything is sent, with a `TensorDeclarationError` naming the argument; so is
   * a `QuantizedTensor` argument that breaks a rule of its own (docs/tensor-quantized.md,
   * "Validation"), with a `QuantizedTensorError`. A relay forwards the arguments it was given
   * (`forward`) unchecked: the node that binds them checks them.
   */
  private castArguments(index: number, args: unknown, forward = false): unknown {
    if (!forward) validateQuantizedArguments(args);
    const fn = this.declaredTypeDef.getFunctionByIndex(index);
    if (!fn) return args;
    const cast = castArguments(fn, args);
    // Encoded by the declared types (docs/declared-types.md); a relay forwards what it was given.
    return forward ? cast : encodeArguments(fn, cast);
  }

  /**
   * As {@link castArguments}, for a value written to property `index`: a proxy checks it before
   * it sends `SetProperty`.
   */
  private castPropertyValue(index: number, value: unknown): unknown {
    validateQuantizedValue(value);
    const property = this.declaredTypeDef.getPropertyByIndex(index);
    return property ? encodePropertyValue(property, castPropertyValue(property, value)) : value;
  }

  /** Invoke a remote function by index. Used by generated EpResource stubs. */
  protected _Invoke(index: number, args: unknown = []): AsyncReply {
    return this.requireConnection().invokeWith(
      this.instanceId,
      index,
      this.castArguments(index, normalizeArguments(args)),
      this.callOptions(index, {}),
    );
  }

  /**
   * The options of a call to function `index`: its declared return type and name, which the
   * heads of a leased result are checked against before any read (docs/tensor-arguments.md,
   * "Caller", step 4).
   */
  private callOptions(index: number, options: EpCallOptions): EpCallOptions {
    const fn = this.declaredTypeDef.getFunctionByIndex(index);
    return fn ? { returnType: fn.returnType, functionName: fn.name, ...options } : options;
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

  /**
   * Set a remote property by index and update the local cache optimistically. The reply settles
   * with the node's answer. When the node refuses or fails the write, the value the property had
   * before is restored (unless a newer value arrived or was written since), `propertyModified`
   * and {@link propertyWriteFailed} fire, and the reply fails with the node's error
   * (docs/property-writes.md).
   */
  protected SetResourceProperty(index: number, value: unknown): AsyncReply<void> {
    const wire = this.castPropertyValue(index, value);
    const sent = this.requireConnection().set(this.instanceId, index, wire);
    const previous = this.cache.get(index);
    const token = ++this.writeTokens;
    this.pendingWrites.set(index, { token, previous });
    this.setLocalProperty(index, value);
    this.emitLocalChange(index, value, "write");
    return sent.then(
      () => {
        if (this.pendingWrites.get(index)?.token === token) this.pendingWrites.delete(index);
      },
      (error: AsyncException) => {
        const rolledBack = this.pendingWrites.get(index)?.token === token;
        if (rolledBack) {
          this.pendingWrites.delete(index);
          this.setLocalProperty(index, previous);
          this.emitLocalChange(index, previous, "rollback");
        }
        const property = this.typeDef.getPropertyByIndex(index);
        this.propertyWriteFailed.emit({
          name: property?.name ?? String(index),
          index,
          value,
          previous,
          rolledBack,
          error: AsyncException.from(error),
        });
        throw error;
      },
    ) as AsyncReply<void>;
  }

  /** Tell the listeners of property `index` about a value set here, not by the node. */
  private emitLocalChange(index: number, value: unknown, local: "write" | "rollback"): void {
    const pt = this.typeDef.getPropertyByIndex(index);
    if (pt) this.propertyModified.emit({ name: pt.name, index, value, local });
  }

  /**
   * Write property `name` and resolve once the node accepted the write; reject with the node's
   * error when it refused it (a denied permission, a setter that threw, a value of the wrong
   * type). By default the local value changes at once and is rolled back on failure, as with
   * `proxy.Name = value`; with `optimistic: false` it changes only once the node accepted it.
   * A value the declared type refuses throws a `DeclaredTypeError` before anything is sent.
   *
   * Also the way to write a property whose name an `EpResource` member shadows on the proxy.
   */
  setProperty(name: string, value: unknown, options: { optimistic?: boolean } = {}): AsyncReply<void> {
    const property = this.requireProperty(name);
    return options.optimistic === false
      ? this.SetResourcePropertyAsync(property.index, value)
      : this.SetResourceProperty(property.index, value);
  }

  /**
   * The value of property `name`, as `proxy.Name` reads it: the way to read a property whose name
   * an `EpResource` member (`on`, `get`, `attached`, `link`, ...) shadows on the proxy.
   */
  getProperty<T = unknown>(name: string): T {
    return this.getVisibleProperty(this.requireProperty(name).index) as T;
  }

  /**
   * Call the exported function `name` with `args`, as `proxy.Name(...args)` does: the way to
   * call a function whose name an `EpResource` member shadows on the proxy.
   *
   * A function that streams returns an {@link AsyncStreamReply}, which the declared type cannot
   * say for a name: `call<number>("Numbers", 4) as AsyncStreamReply<number>`.
   */
  call<T = unknown>(name: string, ...args: unknown[]): AsyncReply<T> {
    const fn = this.typeDef.getFunctionByName(name);
    if (!fn) {
      if (this.unavailableKind(name) === "function") throw this.missingMember(name, "function");
      throw this.missingMember(name, "function", `\`${this.typeDef.className}\` has no function \`${name}\`.`);
    }
    return invokeFunction<T>(this, fn, args);
  }

  /**
   * Call the exported function `name` with `args` and call options: a `signal` to cancel it,
   * `onLeaseProgress` to follow its leased arguments, `leased` for the handle API
   * (docs/file-transfer.md), a `deadline`. A function that streams returns an
   * {@link AsyncStreamReply}, as for {@link call}.
   */
  callWith<T = unknown>(name: string, args: unknown[], options: EpCallOptions = {}): AsyncReply<T> {
    const fn = this.typeDef.getFunctionByName(name);
    if (!fn) {
      if (this.unavailableKind(name) === "function") throw this.missingMember(name, "function");
      throw this.missingMember(name, "function", `\`${this.typeDef.className}\` has no function \`${name}\`.`);
    }
    return invokeFunction<T>(this, fn, args, options);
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
    // Not while the node's tensor is not held: the notification of the write brings a head.
    if (this.heads.has(index) || this.loads.has(index)) return;
    this.setVisible(index, value);
  }

  /** What the property reads as. */
  private setVisible(index: number, value: unknown): void {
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

  /**
   * The state of a property as a relay passes it on: its value, or the head of a tensor whose
   * elements this proxy does not hold at the age it holds.
   */
  getResourceProperty<T = unknown>(index: number): T {
    return (this.heads.get(index) ?? this.cache.get(index)) as T;
  }

  /** @internal What property `index` reads as: `null` for a tensor that is not loaded. */
  getVisibleProperty(index: number): unknown {
    return this.cache.get(index);
  }

  /** A relay forwards a region write to the node it is attached to and applies nothing itself. */
  setResourcePropertyRegion(index: number, region: TensorRegion, baseAge?: number | bigint): AsyncReply<number> {
    try {
      return this.setRegion(index, region.offset, region.value, { baseAge });
    } catch (error) {
      const failed = new AsyncReply<number>();
      failed.triggerError(AsyncException.from(error));
      return failed;
    }
  }

  /**
   * And a region read of a tensor it holds only the head of. The reply is triggered in the
   * order of the notifications, which is the order in which the relay passes both on.
   */
  getResourcePropertyRegion(
    index: number,
    offset: readonly number[],
    size: readonly number[],
  ): AsyncReply<TensorRegionRead> {
    return this.requireConnection().sendGetPropertyRegion(this.instanceId, index, offset, size);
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

  /**
   * Invoke a remote function by index. For one that streams use {@link invokeStream}; a call by
   * name (`proxy.Name(...)`, {@link call}, {@link callWith}) chooses between the two.
   */
  invoke(index: number, args: unknown[], options: EpCallOptions = {}): AsyncReply {
    return this.connection.invokeWith(
      this.instanceId,
      index,
      this.castArguments(index, args, options.forward === true) as unknown[],
      this.callOptions(index, options),
    );
  }

  /** As {@link invoke}, for a function that streams. */
  invokeStream<T = unknown>(
    index: number,
    args: unknown[],
    streamMode: StreamMode,
    options: EpCallOptions = {},
  ): AsyncStreamReply<T> {
    return this.connection.invokeStreamWith<T>(
      streamMode,
      this.instanceId,
      index,
      this.castArguments(index, args, options.forward === true),
      this.callOptions(index, options),
    );
  }

  /**
   * Invoke a remote function by index with the handle API (docs/tensor-arguments.md, "Caller",
   * step 5): a leased result resolves with a `TensorLease` in place of each leased tensor, and
   * nothing is read. Releasing the handles is the caller's job.
   */
  invokeLeased(index: number, args: unknown[], options: EpCallOptions = {}): AsyncReply {
    return this.invoke(index, args, { ...options, leased: true });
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

/**
 * A call by name: the stream form for a function that streams, and a `StaticCall` by the type id
 * for a static one, as the .NET proxy sends. An older TypeScript relay gets the static call through
 * the resource (see `typeIdOfNextNode`). Not a member of `EpResource`, where its name would shadow
 * a remote member on the proxy.
 */
function invokeFunction<T>(
  resource: EpResource,
  fn: FunctionTemplate,
  args: unknown[],
  options?: EpCallOptions,
): AsyncReply<T> {
  // As the node has it: a compiled contract may not say.
  const { isStatic } = resource.remoteTemplate?.getFunctionByIndex(fn.index) ?? fn;
  const typeId = isStatic && !resource[typeIdOfNextNode] ? resource.typeDefId : undefined;
  if (typeId) {
    // Checked and encoded like any call of the resource, with its declared return type.
    const sent = resource["castArguments"](fn.index, args);
    const given = resource["callOptions"](fn.index, options ?? {});
    return fn.streamMode === StreamMode.None
      ? (resource.connection.staticCallWith(typeId, fn.index, sent, given) as AsyncReply<T>)
      : resource.connection.staticStreamCallWith<T>(fn.streamMode, typeId, fn.index, sent, given);
  }
  return fn.streamMode === StreamMode.None
    ? (resource.invoke(fn.index, args, options) as AsyncReply<T>)
    : resource.invokeStream<T>(fn.index, args, fn.streamMode, options);
}

const proxyHandler: ProxyHandler<EpResource> = {
  get(target, prop, receiver) {
    if (typeof prop === "string" && !(prop in target)) {
      const fn = target.typeDef.getFunctionByName(prop);
      if (fn) {
        return (...args: unknown[]): AsyncReply => invokeFunction(target, fn, args);
      }
      const pt = target.typeDef.getPropertyByName(prop);
      if (pt) return target.getVisibleProperty(pt.index);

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

/**
 * As `describeTensorMismatch`, for the state of a property: a head has to match the
 * declaration of its property like the tensor it stands for.
 */
function describeStateMismatch(declared: unknown, value: unknown): string | null {
  if (value instanceof TensorHead) {
    // A ragged head is checked as the ragged value it stands for (docs/tensor-ragged.md, "Heads").
    if ((declared instanceof TruTensor || declared instanceof TruRagged) && !declared.accepts(value.valueDescriptor))
      return `is declared ${declared.toString()} and cannot hold ${value.toString()}`;
    return null;
  }
  return describeTensorMismatch(declared as Parameters<typeof describeTensorMismatch>[0], value);
}

/**
 * How a region message names a held value: `Tensor<Int32>[4]`, or
 * `Ragged<Int32>[2,~] with values Tensor<Int32>[4]` (docs/tensor-ragged.md).
 */
function describeHeld(value: unknown): string {
  return value instanceof RaggedTensor ? value.describeWithValues() : String(value);
}

/**
 * Refuses rows that do not exist (docs/tensor-ragged.md, `GetRows` and `SetRows`): a negative
 * or fractional `first` or `count`, or `first + count` above the row count.
 */
function checkRows(name: string, rowCount: number, first: number, count: number, doing: string): void {
  if (!Number.isInteger(first) || !Number.isInteger(count) || first < 0 || count < 0 || first > rowCount - count)
    throw new RangeError(
      `Property \`${name}\` has ${rowCount} rows; ${doing} ${count} rows from row ${first}.`,
    );
}

/** A property index as a map of a reply has it, or `null` when the key is none. */
function readIndex(value: unknown): number | null {
  const index = readRegionBase(value);
  return index !== null && index <= 0xffff ? index : null;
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
