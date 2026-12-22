import type { EpConnection } from "../../protocol/EpConnection.js";
import { Ruling } from "../permissions/Ruling.js";
import { RateControlContext, RatePolicy } from "./RatePolicy.js";

interface Bucket {
  tokens: number;
  lastTimestamp: number;
  queued: number;
}

/**
 * Whose requests a {@link BurstRatePolicy} counts together.
 *
 * - `"peer"`: the account a session authenticated as, on however many connections; the address
 *   of a peer that did not authenticate. Opening another connection does not start a new count.
 * - `"address"`: the peer's address, whatever account it uses.
 * - `"connection"`: each connection on its own. A peer multiplies its allowance by the
 *   connections it opens, and starts again by reconnecting: for limits that only smooth a
 *   well-behaved client.
 */
export type RatePartition = "peer" | "address" | "connection";

/**
 * Per-peer, per-member token-bucket policy with bounded delayed
 * reservations (port of C# `BurstRatePolicy`).
 *
 * A connection with no account and no address is counted on its own, in a `WeakMap`.
 * Timestamps use `performance.now()` (monotonic,
 * sub-millisecond, available in both Node and browsers) in place of
 * `Stopwatch.GetTimestamp()`; all durations are in milliseconds rather than
 * `TimeSpan`. JS's single-threaded event loop makes C#'s per-bucket `lock`
 * unnecessary — nothing here awaits mid-mutation.
 */
export class BurstRatePolicy extends RatePolicy {
  /** Number of permits replenished during each {@link period}. */
  permitLimit = 100;
  /** Replenishment period, in milliseconds. */
  period = 1000;
  /** Additional permits available for an immediate burst. */
  burstLimit = 0;
  /**
   * Maximum number of delayed reservations per peer and member.
   * Further requests are denied until queue positions become available.
   */
  queueLimit = 0;

  /** Whose requests are counted together. `"peer"` by default. */
  partition: RatePartition = "peer";
  /**
   * How many accounts and addresses are counted apart. Those that have their whole allowance
   * back are forgotten first; past the limit the rest share one count, so that peers with many
   * addresses cannot grow the table without bound. 65536 by default.
   */
  maximumPartitions = 65536;

  private readonly connections = new WeakMap<EpConnection, Map<string, Bucket>>();
  private readonly partitions = new Map<string, Map<string, Bucket>>();
  /** What every peer past {@link maximumPartitions} shares. */
  private readonly overflow = new Map<string, Bucket>();

  constructor(name: string = "") {
    super(name);
  }

  override applicable(context?: RateControlContext): Ruling {
    if (!context) return Ruling.DontCare;
    this.validate();

    const capacity = this.permitLimit + this.burstLimit;
    const now = performance.now();
    const key = `${context.action}:${memberKey(context)}`;

    const buckets = this.bucketsOf(context, now, capacity);
    let bucket = buckets.get(key);
    if (!bucket) {
      bucket = { tokens: capacity, lastTimestamp: now, queued: 0 };
      buckets.set(key, bucket);
    }

    this.replenish(bucket, now, capacity);

    if (bucket.tokens >= 1) {
      bucket.tokens -= 1;
      return Ruling.Allowed;
    }

    if (this.queueLimit === 0 || bucket.queued >= this.queueLimit) return Ruling.Denied;

    bucket.tokens -= 1;
    bucket.queued++;

    const seconds = (-bucket.tokens * (this.period / 1000)) / this.permitLimit;
    const delayMs = Math.max(0, seconds * 1000);
    context.delay = delayMs;

    void this.releaseQueuePosition(bucket, delayMs);
    return Ruling.Allowed;
  }

  private bucketsOf(context: RateControlContext, now: number, capacity: number): Map<string, Bucket> {
    const partition = this.partitionKey(context);
    if (partition === null) {
      let own = this.connections.get(context.connection);
      if (!own) this.connections.set(context.connection, (own = new Map()));
      return own;
    }
    let buckets = this.partitions.get(partition);
    if (buckets) return buckets;
    if (this.maximumPartitions > 0 && this.partitions.size >= this.maximumPartitions) {
      this.prune(now, capacity);
      if (this.partitions.size >= this.maximumPartitions) return this.overflow;
    }
    this.partitions.set(partition, (buckets = new Map()));
    return buckets;
  }

  private partitionKey(context: RateControlContext): string | null {
    if (this.partition === "connection") return null;
    const identity = context.session?.remoteIdentity;
    if (this.partition === "peer" && identity) return `id:${identity}`;
    const address = context.connection?.peerAddress;
    return address ? `ip:${address}` : null;
  }

  /** A bucket that has its whole allowance back and nothing queued is what a new one would be. */
  private prune(now: number, capacity: number): void {
    for (const [key, buckets] of this.partitions) {
      let idle = true;
      for (const bucket of buckets.values()) {
        this.replenish(bucket, now, capacity);
        if (bucket.queued > 0 || bucket.tokens < capacity) {
          idle = false;
          break;
        }
      }
      if (idle) this.partitions.delete(key);
    }
  }

  private validate(): void {
    if (this.permitLimit <= 0) throw new Error("permitLimit must be greater than zero.");
    if (this.period <= 0) throw new Error("period must be greater than zero.");
    if (this.burstLimit < 0) throw new Error("burstLimit cannot be negative.");
    if (this.queueLimit < 0) throw new Error("queueLimit cannot be negative.");
    if (this.maximumPartitions < 0) throw new Error("maximumPartitions cannot be negative.");
  }

  private replenish(bucket: Bucket, now: number, capacity: number): void {
    const elapsedMs = now - bucket.lastTimestamp;
    if (elapsedMs <= 0) return;
    const replenished = (elapsedMs / this.period) * this.permitLimit;
    bucket.tokens = Math.min(capacity, bucket.tokens + replenished);
    bucket.lastTimestamp = now;
  }

  private async releaseQueuePosition(bucket: Bucket, delayMs: number): Promise<void> {
    if (delayMs > 0) await new Promise<void>((resolve) => setTimeout(resolve, delayMs));
    if (bucket.queued > 0) bucket.queued--;
  }
}

function memberKey(context: RateControlContext): string {
  const typeName = (context.resource?.constructor as { name?: string } | undefined)?.name ?? "";
  return `${typeName}.${context.member.name}`;
}
