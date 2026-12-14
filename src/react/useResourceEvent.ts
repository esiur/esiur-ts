import { useEffect, useRef } from "react";
import { subscribeToResourceEvent } from "../resource/reactive.js";

/**
 * Run `handler` whenever a named exported event occurs on a local or remote
 * resource — e.g. a server-pushed toast/log line rather than a stored
 * property. Unlike {@link useProperty}/{@link useResource} this doesn't
 * cause a re-render by itself; call `setState` (or similar) inside
 * `handler` if the event should update the UI.
 *
 * On a remote proxy the hook listens with `resource.on(eventName)`, which sends the `Subscribe`
 * request a subscribable or historical event needs, and `Unsubscribe` when the last listener goes;
 * the subscription is restored after a reconnect. The latest `handler` is always called, and a
 * new `handler` on each render (an inline arrow) does not subscribe again: only a change of
 * `resource` or `eventName` does.
 *
 * @example
 * ```tsx
 * function Log({ device }: { device: unknown }) {
 *   const [lines, setLines] = useState<string[]>([]);
 *   useResourceEvent<string>(device, "message", (line) =>
 *     setLines((prev) => [...prev, line]),
 *   );
 *   return <ul>{lines.map((l, i) => <li key={i}>{l}</li>)}</ul>;
 * }
 * ```
 */
export function useResourceEvent<T = unknown>(
  resource: unknown,
  eventName: string,
  handler: (value: T) => void,
): void {
  const latest = useRef(handler);
  useEffect(() => {
    latest.current = handler;
  });
  useEffect(
    () => subscribeToResourceEvent(resource, eventName, (value) => latest.current(value as T)),
    [resource, eventName],
  );
}
