import { useContext, useMemo, useSyncExternalStore } from "react";
import type { AsyncException } from "../core/AsyncException.js";
import type { EpConnection } from "../protocol/EpConnection.js";
import type { EpConnectionState } from "../protocol/EpConnectionState.js";
import { EsiurContext } from "./EsiurProvider.js";

/** What {@link useConnectionState} returns. */
export interface ConnectionStatus {
  /** `idle`, `connecting`, `ready`, `offline` (retrying), `closed` or `authFailed`. */
  readonly state: EpConnectionState;
  /** `state === "ready"`. */
  readonly ready: boolean;
  /** Why the connection last failed or left `ready`. */
  readonly error: AsyncException | undefined;
  /**
   * Reconnects that completed. Put it in the dependencies of an effect that re-syncs what a
   * subscription could have missed while offline.
   */
  readonly reconnectCount: number;
  /** Failed attempts since the connection was lost. */
  readonly attempt: number;
  /** When the next automatic attempt starts (`Date.now()` time), while `offline`. */
  readonly nextAttemptAt: number | undefined;
}

class StatusStore {
  private snapshot: ConnectionStatus;
  private nextAttemptAt: number | undefined;

  constructor(private readonly connection: EpConnection) {
    this.snapshot = this.build();
  }

  private build(): ConnectionStatus {
    const c = this.connection;
    return {
      state: c.state,
      ready: c.state === "ready",
      error: c.lastError,
      reconnectCount: c.reconnectCount,
      attempt: c.reconnectAttempt,
      nextAttemptAt: c.state === "offline" ? this.nextAttemptAt : undefined,
    };
  }

  subscribe = (onChange: () => void): (() => void) => {
    const handler = (change: { nextAttemptAt?: number }): void => {
      this.nextAttemptAt = change.nextAttemptAt;
      this.snapshot = this.build();
      onChange();
    };
    this.connection.onStateChange.add(handler);
    return () => this.connection.onStateChange.remove(handler);
  };

  getSnapshot = (): ConnectionStatus => {
    const c = this.connection;
    const s = this.snapshot;
    // A change made before the subscription existed: rebuild, once.
    if (
      s.state !== c.state ||
      s.error !== c.lastError ||
      s.reconnectCount !== c.reconnectCount ||
      s.attempt !== c.reconnectAttempt
    )
      this.snapshot = this.build();
    return this.snapshot;
  };
}

const IDLE: ConnectionStatus = {
  state: "idle",
  ready: false,
  error: undefined,
  reconnectCount: 0,
  attempt: 0,
  nextAttemptAt: undefined,
};
const noSubscription = (): (() => void) => () => {};
const idle = (): ConnectionStatus => IDLE;

/**
 * The state of a connection (docs/connection-state.md), re-rendering on every change: the
 * connection of the nearest {@link EsiurProvider}, or `connection` when given.
 *
 * @example
 * ```tsx
 * function Banner() {
 *   const { state, attempt } = useConnectionState();
 *   if (state === "offline") return <p>Offline, retrying (attempt {attempt})…</p>;
 *   if (state === "authFailed") return <p>Please sign in again.</p>;
 *   return null;
 * }
 * ```
 */
export function useConnectionState(connection?: EpConnection | null): ConnectionStatus {
  const fromContext = useContext(EsiurContext);
  const target = connection ?? fromContext;
  const store = useMemo(() => (target ? new StatusStore(target) : null), [target]);
  return useSyncExternalStore(
    store?.subscribe ?? noSubscription,
    store?.getSnapshot ?? idle,
    store?.getSnapshot ?? idle,
  );
}
