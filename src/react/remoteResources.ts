import { AsyncException } from "../core/AsyncException.js";
import { ErrorType } from "../core/ErrorType.js";
import { ExceptionCode } from "../core/ExceptionCode.js";
import type { EpConnection } from "../protocol/EpConnection.js";
import type { EpResource } from "../protocol/EpResource.js";
import { ResourceId } from "../data/ResourceId.js";

/** What {@link useRemoteResource} returns. */
export interface RemoteResourceState<T> {
  /** The attached resource proxy, once resolved. */
  readonly resource: T | undefined;
  /** True while the path is resolved and attached, the first time or after a failure. */
  readonly loading: boolean;
  /** Why the last resolution failed. */
  readonly error: AsyncException | undefined;
}

export const NO_RESOURCE: RemoteResourceState<never> = { resource: undefined, loading: false, error: undefined };
export const LOADING: RemoteResourceState<never> = { resource: undefined, loading: true, error: undefined };

interface Entry {
  readonly path: string;
  users: number;
  state: RemoteResourceState<unknown>;
  readonly listeners: Set<() => void>;
  /** The reconnect count the resource was last resolved at; -1 before any resolution. */
  resolvedAt: number;
  /** Counts resolutions, so a late reply of an earlier one is ignored. */
  generation: number;
  /** A resolution is in progress. */
  inFlight: boolean;
  releaseTimer?: ReturnType<typeof setTimeout>;
}

/**
 * The paths components use through `useRemoteResource` on one connection, reference counted:
 * a path is resolved and attached once for every component that uses it, resolved again after
 * a reconnect, and detached when the last of them unmounts. A release is deferred to the next
 * task, so the unmount and mount of React StrictMode's double effects keep the attachment.
 *
 * A resource is detached only if this registry attached it: one the application attached
 * itself, or that a call result brought, stays attached.
 */
export class RemoteResourceRegistry {
  private readonly entries = new Map<string, Entry>();
  /** Entries per attached instance id, and whether this registry attached it. */
  private readonly instances = new Map<number, { entries: Set<Entry>; owned: boolean }>();

  constructor(private readonly connection: EpConnection) {
    connection.onReady.add(() => {
      for (const entry of this.entries.values())
        if (entry.users > 0 && (entry.resolvedAt < connection.reconnectCount || entry.state.error)) this.resolve(entry);
    });
    // A connection that will not be ready by itself fails what is still waiting for it.
    connection.onStateChange.add((change) => {
      if (change.state !== "closed" && change.state !== "authFailed") return;
      const error =
        change.error ?? new AsyncException(ErrorType.Management, ExceptionCode.HostNotReachable, "Connection closed.");
      for (const entry of this.entries.values())
        if (entry.state.loading) {
          entry.generation++;
          entry.inFlight = false;
          this.set(entry, { resource: undefined, loading: false, error });
        }
    });
  }

  /** The state of `path`, or `undefined` when no component uses it. */
  peek(path: string): RemoteResourceState<unknown> | undefined {
    return this.entries.get(path)?.state;
  }

  /** A component starts using `path`; returns the function that stops. */
  acquire(path: string, listener: () => void): () => void {
    let entry = this.entries.get(path);
    if (!entry) {
      entry = { path, users: 0, state: LOADING, listeners: new Set(), resolvedAt: -1, generation: 0, inFlight: false };
      this.entries.set(path, entry);
    }
    if (entry.releaseTimer !== undefined) {
      clearTimeout(entry.releaseTimer);
      entry.releaseTimer = undefined;
    }
    entry.users++;
    entry.listeners.add(listener);
    if (entry.resolvedAt < 0 && !entry.inFlight) this.resolve(entry);

    const used = entry;
    let released = false;
    return () => {
      if (released) return;
      released = true;
      used.listeners.delete(listener);
      if (--used.users > 0) return;
      used.releaseTimer = setTimeout(() => {
        used.releaseTimer = undefined;
        if (used.users === 0) this.drop(used);
      }, 0);
    };
  }

  private set(entry: Entry, state: RemoteResourceState<unknown>): void {
    entry.state = state;
    for (const listener of [...entry.listeners]) listener();
  }

  /** Resolve and attach `entry.path`, now if the connection is ready, else once it is. */
  private resolve(entry: Entry): void {
    if (this.connection.state !== "ready") {
      // onReady resolves it; until then it is loading, unless it has a resource to show.
      if (!entry.state.resource && !entry.state.loading) this.set(entry, LOADING);
      return;
    }
    const generation = ++entry.generation;
    entry.inFlight = true;
    if (!entry.state.resource && !entry.state.loading) this.set(entry, LOADING);
    const reconnects = this.connection.reconnectCount;
    void this.attach(entry.path).then(
      ({ resource, owned }) => {
        if (generation !== entry.generation || this.entries.get(entry.path) !== entry) {
          this.forget(resource, owned);
          return;
        }
        entry.inFlight = false;
        entry.resolvedAt = reconnects;
        const previous = entry.state.resource as EpResource | undefined;
        if (previous !== resource) {
          this.hold(entry, resource, owned);
          if (previous) this.let(entry, previous);
        }
        this.set(entry, { resource, loading: false, error: undefined });
      },
      (error: unknown) => {
        if (generation !== entry.generation || this.entries.get(entry.path) !== entry) return;
        entry.inFlight = false;
        entry.resolvedAt = reconnects;
        const previous = entry.state.resource as EpResource | undefined;
        if (previous) this.let(entry, previous);
        this.set(entry, { resource: undefined, loading: false, error: AsyncException.from(error) });
      },
    );
  }

  private async attach(path: string): Promise<{ resource: EpResource; owned: boolean }> {
    const reference = await this.connection.getResourceIdByLink(path);
    const instanceId = reference instanceof ResourceId ? reference.id : Number(reference);
    if (!(instanceId >= 0))
      throw new AsyncException(ErrorType.Management, ExceptionCode.ResourceNotFound, `Remote resource '${path}' was not found.`);
    const owned = !this.connection.getAttachedResource(instanceId) && !this.instances.has(instanceId);
    const resource = (await this.connection.attach(instanceId)) as EpResource;
    return { resource, owned: owned || (this.instances.get(instanceId)?.owned ?? false) };
  }

  private hold(entry: Entry, resource: EpResource, owned: boolean): void {
    let instance = this.instances.get(resource.instanceId);
    if (!instance) {
      instance = { entries: new Set(), owned };
      this.instances.set(resource.instanceId, instance);
    }
    instance.entries.add(entry);
  }

  private let(entry: Entry, resource: EpResource): void {
    const instance = this.instances.get(resource.instanceId);
    if (!instance) return;
    instance.entries.delete(entry);
    if (instance.entries.size > 0) return;
    this.instances.delete(resource.instanceId);
    this.forget(resource, instance.owned);
  }

  /** Detach a resource no entry holds, if this registry attached it. */
  private forget(resource: EpResource, owned: boolean): void {
    if (!owned || this.instances.has(resource.instanceId)) return;
    void Promise.resolve(this.connection.detach(resource.instanceId)).catch(() => undefined);
  }

  private drop(entry: Entry): void {
    this.entries.delete(entry.path);
    entry.generation++;
    const resource = entry.state.resource as EpResource | undefined;
    if (resource) this.let(entry, resource);
  }
}

const registries = new WeakMap<EpConnection, RemoteResourceRegistry>();

/** The registry of `connection`, made on first use. */
export function remoteResources(connection: EpConnection): RemoteResourceRegistry {
  let registry = registries.get(connection);
  if (!registry) {
    registry = new RemoteResourceRegistry(connection);
    registries.set(connection, registry);
  }
  return registry;
}
