import type { AsyncException } from "../core/AsyncException.js";

/**
 * Where a client connection is (docs/connection-state.md):
 *
 * - `idle`: made, never opened.
 * - `connecting`: opening its transport and authenticating, the first time or after a manual
 *   {@link EpConnection.reconnect} from `closed` or `authFailed`.
 * - `ready`: authenticated; after a reconnect, also every attached resource restored.
 * - `offline`: the transport was lost and the connection is retrying; an attempt may be in
 *   progress. Calls fail while offline.
 * - `closed`: closed by the application, or lost without automatic reconnect, or out of attempts.
 * - `authFailed`: the peer refused the credentials or the session (a provider's `Login`
 *   included). No retry follows; a manual `reconnect()` tries again.
 */
export type EpConnectionState = "idle" | "connecting" | "ready" | "offline" | "closed" | "authFailed";

/** What {@link EpConnection.onStateChange} reports. */
export interface EpConnectionStateChange {
  readonly state: EpConnectionState;
  readonly previous: EpConnectionState;
  /** Why the connection left `ready` or failed to reach it, when it did. */
  readonly error?: AsyncException;
  /** Failed reconnect attempts since the connection was lost; 0 otherwise. */
  readonly attempt: number;
  /** When the next automatic attempt starts (`Date.now()` time), while `offline`. */
  readonly nextAttemptAt?: number;
  /** Reconnects that completed since the connection was made. */
  readonly reconnectCount: number;
}

/** What {@link EpConnection.onReconnectFailed} reports. */
export interface EpReconnectFailure {
  readonly error: AsyncException;
  /** Failed attempts since the connection was lost, this one included. */
  readonly attempt: number;
  /** The delay before the next attempt, or `undefined` when none follows. */
  readonly nextDelay?: number;
}

/**
 * How long a connection waits between automatic reconnect attempts: exponential backoff with
 * jitter and a cap (docs/connection-state.md, "Reconnecting").
 */
export interface EpReconnectBackoff {
  /** The delay before the first attempt, in milliseconds. Default 1000. */
  initialDelay?: number;
  /** The largest delay, in milliseconds. Default 30000. */
  maximumDelay?: number;
  /** What each failed attempt multiplies the delay by. Default 2. */
  multiplier?: number;
  /**
   * The share of each delay that is random, from 0 to 1: a delay `d` becomes a value from
   * `d * (1 - jitter)` to `d`. Default 0.5, so clients that lost the same node do not all return
   * at once.
   */
  jitter?: number;
  /** Failed attempts after which the connection gives up and closes. Default: no limit. */
  maximumAttempts?: number;
  /** The random source, from 0 inclusive to 1 exclusive. Default `Math.random`; for tests. */
  random?: () => number;
}

/** The defaults of {@link EpReconnectBackoff}. */
export const DEFAULT_RECONNECT_BACKOFF: Readonly<Required<Omit<EpReconnectBackoff, "random">>> = {
  initialDelay: 1000,
  maximumDelay: 30_000,
  multiplier: 2,
  jitter: 0.5,
  maximumAttempts: Number.POSITIVE_INFINITY,
};

function nonNegative(name: string, value: number): number {
  if (!(value >= 0)) throw new RangeError(`${name} must be zero or more.`);
  return value;
}

/** Check a backoff policy, filling in the defaults. */
export function resolveBackoff(policy: EpReconnectBackoff): Required<EpReconnectBackoff> {
  const resolved = { ...DEFAULT_RECONNECT_BACKOFF, random: Math.random, ...policy };
  nonNegative("initialDelay", resolved.initialDelay);
  nonNegative("maximumDelay", resolved.maximumDelay);
  nonNegative("maximumAttempts", resolved.maximumAttempts);
  if (!(resolved.multiplier >= 1)) throw new RangeError("multiplier must be 1 or more.");
  if (!(resolved.jitter >= 0 && resolved.jitter <= 1)) throw new RangeError("jitter must be from 0 to 1.");
  return resolved;
}

/**
 * The delay before attempt `attempt` (0 for the first after the connection was lost), from
 * `initialDelay * multiplier^attempt` capped at `maximumDelay`, less the random share.
 */
export function backoffDelay(policy: Required<EpReconnectBackoff>, attempt: number): number {
  const base = Math.min(policy.maximumDelay, policy.initialDelay * Math.pow(policy.multiplier, attempt));
  return Math.round(base * (1 - policy.jitter * policy.random()));
}
