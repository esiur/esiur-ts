import type { EpResource } from "./EpResource.js";

interface Merging {
  resource: EpResource;
  merged: Promise<void>;
  settle: () => void;
}

/** Reattach requests that wait for their answer at once while a reconnect restores resources. */
export const RestoreWindow = 64;

/**
 * The resources a reconnect restores, between the request and the merge
 * (docs/connection-state.md, "Restoring"). The node answers for them with the ids it has now, and
 * a value in one answer can refer to a resource whose answer is still to come. Attaching that one
 * by its id would make a second proxy of it, or be refused as a duplicate. So an id waits until
 * the id of every resource is known, and one that is being restored is the proxy the application
 * holds.
 */
export class ResourceRestore {
  /** Not answered yet. */
  private readonly unanswered: Set<EpResource>;
  /** Answered and not merged yet, by the id of the answer. */
  private readonly merging = new Map<number, Merging>();
  private readonly slotWaiters: Array<() => void> = [];
  private readonly idleWaiters: Array<() => void> = [];
  private refusedResources: EpResource[] = [];
  private requests = 0;
  private openBarrier!: () => void;
  private everyIdKnown = false;

  /** Resolves when no answer is expected any more. Never rejects. */
  readonly identities: Promise<void>;

  constructor(
    resources: Iterable<EpResource>,
    private readonly window: number,
  ) {
    this.unanswered = new Set(resources);
    this.identities = new Promise((resolve) => (this.openBarrier = resolve));
    this.checkBarrier();
  }

  /** Waits for room for one more request, and takes it. */
  async takeSlot(): Promise<void> {
    while (this.requests >= this.window)
      await new Promise<void>((resolve) => this.slotWaiters.push(resolve));
    this.requests++;
  }

  /** Resolves when every request so far is answered. */
  async allAnswered(): Promise<void> {
    while (this.requests > 0) await new Promise<void>((resolve) => this.idleWaiters.push(resolve));
  }

  /** The node answered for `resource`, which has this id now. */
  identified(resource: EpResource, id: number): void {
    if (!this.unanswered.delete(resource)) return;
    let settle!: () => void;
    const merged = new Promise<void>((resolve) => (settle = resolve));
    this.merging.set(id, { resource, merged, settle });
    this.freeSlot();
    this.checkBarrier();
  }

  /** `resource` is restored, or will not be. */
  settled(resource: EpResource): void {
    if (this.unanswered.delete(resource)) this.freeSlot();
    for (const [id, entry] of this.merging)
      if (entry.resource === resource) {
        this.merging.delete(id);
        entry.settle();
      }
    this.checkBarrier();
  }

  /** The node has too many attaches in progress: asked again later, and expected until then. */
  refused(resource: EpResource): void {
    this.refusedResources.push(resource);
    this.freeSlot();
  }

  takeRefused(): EpResource[] {
    return this.refusedResources.splice(0);
  }

  /** No further answer comes. */
  stopExpecting(): void {
    this.unanswered.clear();
    this.checkBarrier();
  }

  /** Whether what `id` refers to is not settled yet. */
  concerns(id: number): boolean {
    return !this.everyIdKnown || this.merging.has(id);
  }

  /** The proxy that is being restored under `id`, once every id is known. */
  async proxyOf(id: number): Promise<EpResource | undefined> {
    const known = this.merging.get(id);
    if (known) return known.resource;
    await this.identities;
    return this.merging.get(id)?.resource;
  }

  /** Waits until the resource with `id`, if it is one of these, is restored or has failed. */
  async ready(id: number): Promise<void> {
    if (!this.merging.has(id)) await this.identities;
    await this.merging.get(id)?.merged;
  }

  private freeSlot(): void {
    this.requests--;
    this.slotWaiters.shift()?.();
    if (this.requests === 0) for (const resolve of this.idleWaiters.splice(0)) resolve();
  }

  private checkBarrier(): void {
    if (this.everyIdKnown || this.unanswered.size > 0) return;
    this.everyIdKnown = true;
    this.openBarrier();
  }
}
