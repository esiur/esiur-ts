import { useCallback, useContext, useSyncExternalStore } from "react";
import type { EpConnection } from "../protocol/EpConnection.js";
import type { EpResource } from "../protocol/EpResource.js";
import { EsiurContext } from "./EsiurProvider.js";
import { LOADING, NO_RESOURCE, remoteResources, type RemoteResourceState } from "./remoteResources.js";

export type { RemoteResourceState } from "./remoteResources.js";

/** A remote resource proxy: its exported members by name, plus the {@link EpResource} API. */
export type RemoteProxy = EpResource & Record<string, any>;

/**
 * Resolve `path` on the connection of the nearest {@link EsiurProvider} (or `connection`), attach
 * the resource, and return `{ resource, loading, error }`.
 *
 * - Components that use the same path share one attachment; it is detached when the last of
 *   them unmounts (and only if it was attached for them). React StrictMode's double effects keep
 *   it attached.
 * - The path is resolved once the connection is ready, and again after each reconnect, so a
 *   resource that moved or failed to be restored is found again; the previous resource is shown
 *   meanwhile.
 * - A failed resolution sets `error` and is retried after the next reconnect. When the
 *   connection closes or its authentication fails, `error` is the connection's error.
 * - `path` `null` or `undefined` resolves nothing and returns no resource, not loading.
 *
 * @example
 * ```tsx
 * function Folder({ id }: { id: number }) {
 *   const { resource, loading, error } = useRemoteResource(`mail/folders/${id}`);
 *   const name = useProperty<string>(resource, "Name");
 *   if (error) return <p>{error.message}</p>;
 *   return <h2>{loading ? "…" : name}</h2>;
 * }
 * ```
 */
export function useRemoteResource<T = RemoteProxy>(
  path: string | null | undefined,
  connection?: EpConnection | null,
): RemoteResourceState<T> {
  const fromContext = useContext(EsiurContext);
  const target = connection ?? fromContext;
  if (!target && path != null) throw new Error("useRemoteResource: no EsiurProvider above this component and no connection given.");

  const subscribe = useCallback(
    (onChange: () => void) => (target && path != null ? remoteResources(target).acquire(path, onChange) : () => {}),
    [target, path],
  );
  const getSnapshot = useCallback(
    (): RemoteResourceState<T> =>
      (target && path != null
        ? (remoteResources(target).peek(path) ?? LOADING)
        : NO_RESOURCE) as RemoteResourceState<T>,
    [target, path],
  );
  return useSyncExternalStore(subscribe, getSnapshot, getSnapshot);
}
