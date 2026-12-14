import { createContext, createElement, useContext, useEffect, useRef, useState, type ReactElement, type ReactNode } from "react";
import { EpConnection, type EpConnectionOptions } from "../protocol/EpConnection.js";
import type { Warehouse } from "../resource/Warehouse.js";

/** The connection an {@link EsiurProvider} gives the components below it. */
export const EsiurContext = createContext<EpConnection | null>(null);

export interface EsiurProviderProps {
  /**
   * A connection the application made and owns. The provider shares it and never closes it.
   * Give either this or {@link url}.
   */
  connection?: EpConnection;
  /**
   * The node to connect to, e.g. `wss://mail.example.com/esiur`. The provider opens one
   * connection when it mounts and closes it when it unmounts. With `options.webSocketUri` the URL
   * is only a name and the socket goes to `webSocketUri`. To change the URL, remount the
   * provider (`key={url}`): the connection is made once.
   */
  url?: string;
  /**
   * Options of the connection the provider opens. `autoReconnect` defaults to `true` here, with
   * the default backoff (docs/connection-state.md).
   */
  options?: EpConnectionOptions;
  /** The warehouse of the connection the provider opens, for authentication providers and records. */
  warehouse?: Warehouse;
  children?: ReactNode;
}

/**
 * Owns or shares one {@link EpConnection} for the components below it, which read it with
 * {@link useConnection} and the hooks built on it ({@link useConnectionState},
 * {@link useRemoteResource}).
 *
 * A connection it opens is made during the first render, opened in an effect and closed when the
 * provider unmounts. Under React StrictMode the effect runs twice; the close of the first run is
 * deferred and cancelled by the second, so one connection is opened, once.
 *
 * @example
 * ```tsx
 * <EsiurProvider url="wss://mail.example.com/esiur">
 *   <Inbox />
 * </EsiurProvider>
 * ```
 */
export function EsiurProvider(props: EsiurProviderProps): ReactElement {
  const shared = props.connection;
  if (!shared && !props.url) throw new Error("EsiurProvider needs a connection or a url.");
  // A connection made here does nothing until the effect starts it, so a render React throws
  // away (StrictMode renders twice) leaves nothing behind.
  const [owned] = useState<EpConnection | null>(() => (shared ? null : new EpConnection()));
  const holder = useRef<OwnedConnection | null>(null);
  if (owned && !holder.current) holder.current = { connection: owned, closing: undefined };
  const settings = useRef(props);
  settings.current = props;

  useEffect(() => (holder.current ? ownConnection(holder.current, settings.current) : undefined), [owned]);

  return createElement(EsiurContext.Provider, { value: shared ?? owned }, props.children);
}

/** @internal A connection an {@link EsiurProvider} owns, and its deferred close. */
export interface OwnedConnection {
  readonly connection: EpConnection;
  closing: ReturnType<typeof setTimeout> | undefined;
}

/**
 * @internal The effect of an {@link EsiurProvider} that owns its connection: start it once,
 * and close it in a deferred task that a following run of the effect cancels. React StrictMode
 * runs the effect, its cleanup and the effect again in one task; the connection survives that.
 */
export function ownConnection(
  owned: OwnedConnection,
  settings: Pick<EsiurProviderProps, "url" | "options" | "warehouse">,
): () => void {
  if (owned.closing !== undefined) {
    clearTimeout(owned.closing);
    owned.closing = undefined;
  }
  const connection = owned.connection;
  if (connection.state === "idle") {
    if (settings.warehouse) connection.warehouse = settings.warehouse;
    connection.start(settings.url!, { autoReconnect: true, ...settings.options });
  }
  return () => {
    owned.closing = setTimeout(() => {
      owned.closing = undefined;
      connection.close();
    }, 0);
  };
}

/**
 * The connection of the nearest {@link EsiurProvider}. Throws when there is none, so a missing
 * provider is found at once instead of as a resource that never loads.
 */
export function useConnection(): EpConnection {
  const connection = useContext(EsiurContext);
  if (!connection) throw new Error("useConnection: no EsiurProvider above this component.");
  return connection;
}

/**
 * The WebSocket URL of `path` on the page's own origin: `wss://` on an `https:` page, `ws://`
 * otherwise. For a node hosted by the same server as the app, such as ASP.NET Core with Esiur at
 * `/esiur`:
 *
 * ```ts
 * <EsiurProvider url="ep://mail" options={{ webSocketUri: sameOriginWebSocketUrl("/esiur") }}>
 * ```
 */
export function sameOriginWebSocketUrl(path = "/esiur", location: { protocol: string; host: string } = globalThis.location): string {
  if (!location) throw new Error("sameOriginWebSocketUrl needs a location: there is no window.location here.");
  const scheme = location.protocol === "https:" ? "wss:" : "ws:";
  return `${scheme}//${location.host}${path.startsWith("/") ? path : `/${path}`}`;
}
