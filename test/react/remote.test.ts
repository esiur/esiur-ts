import { afterEach, describe, expect, it } from "vitest";
import React from "react";
import TestRenderer, { act, type ReactTestRenderer } from "react-test-renderer";
import {
  EsiurProvider,
  sameOriginWebSocketUrl,
  useConnection,
  useConnectionState,
  useRemoteResource,
  useResourceEvent,
  useProperty,
  type ConnectionStatus,
  type RemoteResourceState,
} from "../../src/react/index.js";
import { EpConnection } from "../../src/protocol/EpConnection.js";
import { ownConnection, type OwnedConnection } from "../../src/react/EsiurProvider.js";
import { remoteResources } from "../../src/react/remoteResources.js";
import { EpServer } from "../../src/protocol/EpServer.js";
import type { EpResource } from "../../src/protocol/EpResource.js";
import { Resource } from "../../src/resource/Resource.js";
import { Export, Historical, event, type EventSource } from "../../src/resource/decorators.js";
import { Warehouse } from "../../src/resource/Warehouse.js";
import { MemoryStore } from "../../src/stores/MemoryStore.js";
import { t } from "../../src/data/descriptors.js";
import { ExceptionCode } from "../../src/core/ExceptionCode.js";

class Mailbox extends Resource {
  @Export(t.string) accessor name = "Inbox";
  @Export(t.i32) accessor unread = 0;
  // Subscribable (the default): nothing arrives without a Subscribe request.
  @Export(t.string) @Historical() arrived: EventSource<string> = event<string>();
}

const cleanups: Array<() => unknown> = [];
afterEach(async () => {
  while (cleanups.length) await cleanups.pop()!();
});

async function startNode(port = 0, warehouse?: Warehouse) {
  const wh = warehouse ?? new Warehouse();
  if (!warehouse) {
    await wh.put("mail", new MemoryStore());
    await wh.put("mail/inbox", new Mailbox());
    await wh.put("mail/sent", new Mailbox());
    await wh.open();
  }
  const server = await EpServer.listen({ allowUnauthorized: true, port, warehouse: wh });
  const stop = async () => {
    const closing = server.close();
    for (const connection of [...server.connections]) connection.close();
    await closing;
  };
  cleanups.push(stop);
  return { warehouse: wh, server, stop, url: `ws://127.0.0.1:${server.port}` };
}

async function waitFor(predicate: () => boolean, timeoutMs = 3000): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (predicate()) return;
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 5));
    });
  }
  expect(predicate()).toBe(true);
}

/**
 * Render under StrictMode. react-test-renderer 18 renders twice there but does not run effects
 * twice (react-dom does); the double effects are driven directly in the StrictMode cases below.
 */
function renderStrict(element: React.ReactElement): ReactTestRenderer {
  let renderer!: ReactTestRenderer;
  act(() => {
    renderer = TestRenderer.create(React.createElement(React.StrictMode, null, element));
  });
  cleanups.push(() => act(() => renderer.unmount()));
  return renderer;
}

function inbox(warehouse: Warehouse, path = "mail/inbox"): Promise<Mailbox> {
  return warehouse.get(path) as unknown as Promise<Mailbox>;
}

describe("EsiurProvider", () => {
  it("opens one connection and closes it on unmount", async () => {
    const node = await startNode();
    const seen: EpConnection[] = [];
    function Probe(): React.ReactElement {
      const connection = useConnection();
      React.useEffect(() => {
        seen.push(connection);
      }, [connection]);
      return React.createElement("span");
    }
    const renderer = renderStrict(React.createElement(EsiurProvider, { url: node.url }, React.createElement(Probe)));
    const connection = seen[0];
    await waitFor(() => connection.state === "ready");
    expect(node.server.connections.size).toBe(1);
    expect(connection.autoReconnect).toBe(true);

    act(() => renderer.unmount());
    await waitFor(() => connection.state === "closed");
  });

  it("keeps its connection through StrictMode's effect, cleanup and effect again", async () => {
    // What React StrictMode does to the provider's effect on mount, in one task.
    const node = await startNode();
    const owned: OwnedConnection = { connection: new EpConnection(), closing: undefined };
    const settings = { url: node.url };
    const cleanup = ownConnection(owned, settings);
    expect(owned.connection.state).toBe("connecting");
    cleanup();
    const second = ownConnection(owned, settings);
    await waitFor(() => owned.connection.state === "ready");
    expect(node.server.connections.size).toBe(1);
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(owned.connection.state).toBe("ready"); // the first cleanup's close was cancelled
    // A real unmount closes it.
    second();
    await waitFor(() => owned.connection.state === "closed");
  });

  it("shares a connection it was given and does not close it", async () => {
    const node = await startNode();
    const connection = await EpConnection.connect(node.url);
    cleanups.push(() => connection.close());
    let used: EpConnection | undefined;
    function Probe(): React.ReactElement {
      used = useConnection();
      return React.createElement("span");
    }
    const renderer = renderStrict(React.createElement(EsiurProvider, { connection }, React.createElement(Probe)));
    expect(used).toBe(connection);
    act(() => renderer.unmount());
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(connection.state).toBe("ready");
  });

  it("makes a same-origin WebSocket URL", () => {
    expect(sameOriginWebSocketUrl("/esiur", { protocol: "https:", host: "mail.example.com" })).toBe(
      "wss://mail.example.com/esiur",
    );
    expect(sameOriginWebSocketUrl("esiur", { protocol: "http:", host: "localhost:5173" })).toBe("ws://localhost:5173/esiur");
  });

  it("throws in useConnection without a provider", () => {
    function Probe(): React.ReactElement {
      useConnection();
      return React.createElement("span");
    }
    const original = console.error;
    console.error = () => undefined;
    try {
      expect(() => act(() => void TestRenderer.create(React.createElement(Probe)))).toThrow(/no EsiurProvider/);
    } finally {
      console.error = original;
    }
  });
});

describe("useConnectionState", () => {
  it("follows connecting, ready, offline and ready again, counting the reconnect", async () => {
    const node = await startNode();
    const port = node.server.port;
    const states: ConnectionStatus[] = [];
    function Probe(): React.ReactElement {
      const status = useConnectionState();
      states.push(status);
      return React.createElement("span", null, status.state);
    }
    const renderer = renderStrict(
      React.createElement(
        EsiurProvider,
        { url: node.url, options: { reconnectBackoff: { initialDelay: 20, maximumDelay: 40, jitter: 0 } } },
        React.createElement(Probe),
      ),
    );
    await waitFor(() => states.at(-1)?.state === "ready");
    expect(states.map((s) => s.state)).toContain("connecting");
    expect(states.at(-1)?.reconnectCount).toBe(0);

    await node.stop();
    await waitFor(() => states.at(-1)?.state === "offline");
    expect(states.at(-1)?.error?.message).toBe("Connection closed.");

    await startNode(port, node.warehouse);
    await waitFor(() => states.at(-1)?.state === "ready");
    expect(states.at(-1)).toMatchObject({ ready: true, reconnectCount: 1, attempt: 0, error: undefined });
    expect(renderer.toJSON()).toMatchObject({ children: ["ready"] });
  });

  it("returns a stable snapshot between changes", async () => {
    const node = await startNode();
    const connection = await EpConnection.connect(node.url);
    cleanups.push(() => connection.close());
    const seen: ConnectionStatus[] = [];
    function Probe({ tick }: { tick: number }): React.ReactElement {
      seen.push(useConnectionState(connection));
      return React.createElement("span", null, String(tick));
    }
    let renderer!: ReactTestRenderer;
    act(() => {
      renderer = TestRenderer.create(React.createElement(Probe, { tick: 1 }));
    });
    act(() => renderer.update(React.createElement(Probe, { tick: 2 })));
    expect(seen.at(-1)).toBe(seen.at(-2));
    expect(seen.at(-1)?.state).toBe("ready");
    act(() => renderer.unmount());
  });
});

describe("useRemoteResource", () => {
  function ResourceProbe({ path, log }: { path: string | null; log: RemoteResourceState<EpResource>[] }) {
    const state = useRemoteResource<EpResource>(path);
    log.push(state);
    const name = useProperty<string>(state.resource, "name");
    return React.createElement("span", null, state.loading ? "loading" : state.error ? state.error.message : name);
  }

  it("resolves and attaches a path once for every user, and detaches after the last unmount", async () => {
    const node = await startNode();
    const connection = await EpConnection.connect(node.url);
    cleanups.push(() => connection.close());
    const a: RemoteResourceState<EpResource>[] = [];
    const b: RemoteResourceState<EpResource>[] = [];
    let lookups = 0;
    const original = connection.getResourceIdByLink.bind(connection);
    connection.getResourceIdByLink = (link: string) => {
      lookups++;
      return original(link);
    };

    function Pair({ both }: { both: boolean }): React.ReactElement {
      return React.createElement(
        EsiurProvider,
        { connection },
        React.createElement(ResourceProbe, { path: "mail/inbox", log: a }),
        both ? React.createElement(ResourceProbe, { path: "mail/inbox", log: b }) : null,
      );
    }
    let renderer!: ReactTestRenderer;
    act(() => {
      renderer = TestRenderer.create(React.createElement(React.StrictMode, null, React.createElement(Pair, { both: true })));
    });
    expect(a[0]).toMatchObject({ loading: true, resource: undefined });
    await waitFor(() => a.at(-1)?.resource !== undefined && b.at(-1)?.resource !== undefined);
    expect(a.at(-1)!.resource).toBe(b.at(-1)!.resource);
    expect(lookups).toBe(1); // StrictMode's double effects and the second user share one resolution
    const id = a.at(-1)!.resource!.instanceId;
    expect(connection.getAttachedResource(id)).toBeDefined();
    expect(renderer.toJSON()).toEqual([
      { type: "span", props: {}, children: ["Inbox"] },
      { type: "span", props: {}, children: ["Inbox"] },
    ]);

    // One user goes: still attached.
    act(() => renderer.update(React.createElement(React.StrictMode, null, React.createElement(Pair, { both: false }))));
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(connection.getAttachedResource(id)).toBeDefined();

    // The last one goes: detached.
    act(() => renderer.unmount());
    await waitFor(() => connection.getAttachedResource(id) === undefined);
  });

  it("keeps one attachment through StrictMode's subscribe, unsubscribe and subscribe again", async () => {
    // useSyncExternalStore under StrictMode subscribes, unsubscribes and subscribes in one task.
    const node = await startNode();
    const connection = await EpConnection.connect(node.url);
    cleanups.push(() => connection.close());
    let lookups = 0;
    const original = connection.getResourceIdByLink.bind(connection);
    connection.getResourceIdByLink = (link: string) => {
      lookups++;
      return original(link);
    };
    const registry = remoteResources(connection);
    const first = registry.acquire("mail/sent", () => undefined);
    first();
    const second = registry.acquire("mail/sent", () => undefined);
    await waitFor(() => registry.peek("mail/sent")?.resource !== undefined);
    await new Promise((resolve) => setTimeout(resolve, 20));
    const resource = registry.peek("mail/sent")!.resource as EpResource;
    expect(lookups).toBe(1);
    expect(connection.getAttachedResource(resource.instanceId)).toBeDefined();
    second();
    await waitFor(() => connection.getAttachedResource(resource.instanceId) === undefined);
    expect(registry.peek("mail/sent")).toBeUndefined();
  });

  it("does not detach a resource the application attached itself", async () => {
    const node = await startNode();
    const connection = await EpConnection.connect(node.url);
    cleanups.push(() => connection.close());
    const own = (await connection.get("mail/inbox")) as EpResource;
    const log: RemoteResourceState<EpResource>[] = [];
    const renderer = renderStrict(
      React.createElement(EsiurProvider, { connection }, React.createElement(ResourceProbe, { path: "mail/inbox", log })),
    );
    await waitFor(() => log.at(-1)?.resource !== undefined);
    act(() => renderer.unmount());
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(connection.getAttachedResource(own.instanceId)).toBeDefined();
  });

  it("reports a path that does not resolve as an error", async () => {
    const node = await startNode();
    const log: RemoteResourceState<EpResource>[] = [];
    renderStrict(
      React.createElement(EsiurProvider, { url: node.url }, React.createElement(ResourceProbe, { path: "mail/nothing", log })),
    );
    await waitFor(() => log.at(-1)?.error !== undefined);
    expect(log.at(-1)).toMatchObject({ loading: false, resource: undefined });
    expect(log.at(-1)!.error!.code).toBe(ExceptionCode.ResourceNotFound);
  });

  it("returns no resource for a null path", () => {
    const log: RemoteResourceState<EpResource>[] = [];
    act(() => void TestRenderer.create(React.createElement(ResourceProbe, { path: null, log })));
    expect(log.at(-1)).toEqual({ resource: undefined, loading: false, error: undefined });
  });

  it("re-resolves after a reconnect and keeps rendering the live value", async () => {
    const node = await startNode();
    const port = node.server.port;
    const connection = EpConnection.open(node.url, {
      autoReconnect: true,
      reconnectBackoff: { initialDelay: 20, maximumDelay: 40, jitter: 0 },
    });
    cleanups.push(() => connection.close());
    let lookups = 0;
    const original = connection.getResourceIdByLink.bind(connection);
    connection.getResourceIdByLink = (link: string) => {
      lookups++;
      return original(link);
    };
    const log: RemoteResourceState<EpResource>[] = [];
    const renderer = renderStrict(
      React.createElement(EsiurProvider, { connection }, React.createElement(ResourceProbe, { path: "mail/inbox", log })),
    );
    await waitFor(() => log.at(-1)?.resource !== undefined);
    expect(lookups).toBe(1);

    await node.stop();
    await waitFor(() => connection.state === "offline");
    // While offline the resource stays shown.
    expect(log.at(-1)?.resource).toBeDefined();
    const local = await inbox(node.warehouse);
    local.name = "Inbox (3)";
    await startNode(port, node.warehouse);
    await waitFor(() => connection.reconnectCount === 1 && lookups === 2);
    await waitFor(() => JSON.stringify(renderer.toJSON()).includes("Inbox (3)"));
    expect(log.at(-1)).toMatchObject({ loading: false, error: undefined });
  });

  it("fails a resource still loading when the connection closes instead of becoming ready", async () => {
    const node = await startNode();
    const port = node.server.port;
    await node.stop();
    const connection = new EpConnection();
    const log: RemoteResourceState<EpResource>[] = [];
    renderStrict(
      React.createElement(EsiurProvider, { connection }, React.createElement(ResourceProbe, { path: "mail/inbox", log })),
    );
    expect(log.at(-1)?.loading).toBe(true);
    // Nothing listens there, and without autoReconnect the connection closes.
    connection.start(`ws://127.0.0.1:${port}`, { autoReconnect: false });
    await waitFor(() => log.at(-1)?.error !== undefined);
    expect(connection.state).toBe("closed");
    expect(log.at(-1)).toMatchObject({ loading: false, resource: undefined });
  });
});

describe("useResourceEvent on a remote proxy", () => {
  it("subscribes to a subscribable event once, whatever the handler identity", async () => {
    const node = await startNode();
    const connection = await EpConnection.connect(node.url);
    cleanups.push(() => connection.close());
    const proxy = (await connection.get("mail/inbox")) as EpResource;
    let subscribes = 0;
    let unsubscribes = 0;
    const subscribe = connection.subscribe.bind(connection);
    const unsubscribe = connection.unsubscribe.bind(connection);
    connection.subscribe = ((...args: Parameters<typeof subscribe>) => {
      subscribes++;
      return subscribe(...args);
    }) as typeof subscribe;
    connection.unsubscribe = ((...args: Parameters<typeof unsubscribe>) => {
      unsubscribes++;
      return unsubscribe(...args);
    }) as typeof unsubscribe;

    const received: string[] = [];
    function Probe({ tick }: { tick: number }): React.ReactElement {
      // An inline arrow: a new handler on every render.
      useResourceEvent<string>(proxy, "arrived", (value) => received.push(`${tick}:${value}`));
      return React.createElement("span", null, String(tick));
    }
    let renderer!: ReactTestRenderer;
    act(() => {
      renderer = TestRenderer.create(React.createElement(Probe, { tick: 1 }));
    });
    await waitFor(() => subscribes === 1);
    // Wait until the node has the subscription before emitting.
    await new Promise((resolve) => setTimeout(resolve, 30));
    act(() => renderer.update(React.createElement(Probe, { tick: 2 })));
    act(() => renderer.update(React.createElement(Probe, { tick: 3 })));

    const local = await inbox(node.warehouse);
    local.arrived.emit("hello");
    await waitFor(() => received.length === 1);
    expect(received).toEqual(["3:hello"]); // the latest handler
    expect(subscribes).toBe(1);

    act(() => renderer.unmount());
    await waitFor(() => unsubscribes === 1);
  });
});
