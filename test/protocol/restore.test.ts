import { afterEach, describe, expect, it, vi } from "vitest";
import type { AsyncReply } from "../../src/core/AsyncReply.js";
import { t } from "../../src/data/descriptors.js";
import { EpAuthPacketHeader } from "../../src/net/packets/EpAuthPacketHeader.js";
import { EpPacketRequest } from "../../src/net/packets/EpPacketRequest.js";
import { EpConnection } from "../../src/protocol/EpConnection.js";
import type { EpResource } from "../../src/protocol/EpResource.js";
import { EpServer } from "../../src/protocol/EpServer.js";
import { Export } from "../../src/resource/decorators.js";
import type { IResource } from "../../src/resource/IResource.js";
import { Resource } from "../../src/resource/Resource.js";
import { Warehouse } from "../../src/resource/Warehouse.js";
import { ActionType } from "../../src/security/permissions/ActionType.js";
import type { IPermissionsManager } from "../../src/security/permissions/IPermissionsManager.js";
import { Ruling } from "../../src/security/permissions/Ruling.js";
import { MemoryStore } from "../../src/stores/MemoryStore.js";

/** The most requests that wait for their answer at once (`RestoreWindow`). */
const WINDOW = 64;

class Node extends Resource {
  @Export(t.i32) accessor index = 0;
  @Export(t.resource) accessor next: unknown = null;
  @Export(t.resource) accessor previous: unknown = null;
}

class Gate implements IPermissionsManager {
  readonly managerCategory = "permissions" as const;
  readonly settings = undefined;
  denied?: IResource;
  onAttach?: () => void;
  applicable(resource: IResource | null, _: unknown, action: ActionType): Ruling {
    if (action !== ActionType.Attach) return Ruling.Allowed;
    this.onAttach?.();
    return resource != null && resource === this.denied ? Ruling.Denied : Ruling.Allowed;
  }
  initialize(): boolean {
    return true;
  }
}

const cleanup: Array<() => unknown> = [];
afterEach(async () => {
  for (const fn of cleanup.splice(0).reverse()) await fn();
  vi.restoreAllMocks();
});

/** A node with resources `sys/n0` to `sys/nN`, and a client that has attached them. */
async function setup(count: number) {
  const wh = new Warehouse();
  const gate = new Gate();
  wh.registerManager(gate, true);
  await wh.put("sys", new MemoryStore());
  const nodes: Node[] = [];
  for (let i = 0; i < count; i++) {
    const node = (await wh.put(`sys/n${i}`, new Node())) as Node;
    node.index = i;
    nodes.push(node);
  }
  await wh.open();

  const server = await EpServer.listen({ allowUnauthorized: true, port: 0, warehouse: wh });
  const client = await EpConnection.connect(`ws://127.0.0.1:${server.port}`, {
    autoReconnect: true,
    reconnectInterval: 20,
  });
  cleanup.push(async () => {
    client.close();
    await server.close();
  });
  const proxies = (await Promise.all(
    nodes.map((node) => client.attach(node.instance!.id)),
  )) as Array<Record<string, any>>;

  // Counts the requests, and how many reattaches wait for their answer at once.
  const sent = new Map<EpPacketRequest, number>();
  const waiting = { now: 0, most: 0 };
  const sendRequest = client.sendRequest.bind(client);
  client.sendRequest = ((action: EpPacketRequest, ...args: unknown[]): AsyncReply => {
    sent.set(action, (sent.get(action) ?? 0) + 1);
    const reply = sendRequest(action, ...args);
    if (action === EpPacketRequest.ReattachResource) {
      waiting.most = Math.max(waiting.most, ++waiting.now);
      reply.then(
        () => void waiting.now--,
        () => void waiting.now--,
      );
    }
    return reply;
  }) as EpConnection["sendRequest"];

  /** Drops the connection, runs `away` before it returns, and waits until it is restored. */
  async function reconnect(away: () => unknown): Promise<void> {
    sent.clear();
    const reconnected = new Promise<void>((resolve) => client.onReconnected.add(() => resolve()));
    for (const connection of [...server.connections]) connection.close();
    await waitFor(() => !client.isConnected && server.connections.size === 0);
    await away();
    await reconnected;
  }

  return { wh, gate, nodes, server, client, proxies, sent, waiting, reconnect };
}

/** A ring, so that each refers to one restored before it and one after it. */
function link(nodes: Node[]): void {
  nodes.forEach((node, i) => {
    node.next = nodes[(i + 1) % nodes.length];
    node.previous = nodes[(i + nodes.length - 1) % nodes.length];
  });
}

describe("restoring resources after a reconnect", () => {
  it("asks for many at once, and for no more than the window", async () => {
    const { nodes, proxies, sent, waiting, client, reconnect } = await setup(150);
    await reconnect(() => nodes.forEach((node, i) => (node.index = 1000 + i)));
    expect(waiting.most).toBe(WINDOW);
    expect(sent.get(EpPacketRequest.ReattachResource)).toBe(150);
    expect(proxies.map((proxy) => proxy.index)).toEqual(nodes.map((node) => node.index));
    expect(client.lastReconnectMetrics).toMatchObject({ restoredResources: 150, failedResources: 0 });
  });

  it("restores the others when one is refused, and asks for that one again next time", async () => {
    const { gate, nodes, proxies, client, reconnect } = await setup(5);
    gate.denied = nodes[0] as unknown as IResource;
    await reconnect(() => nodes.forEach((node) => (node.index += 100)));
    expect(proxies.map((proxy) => proxy.index)).toEqual([0, 101, 102, 103, 104]);
    expect(client.lastReconnectMetrics).toMatchObject({ restoredResources: 4, failedResources: 1 });
    expect(client.getAttachedResource(nodes[0]!.instance!.id)!.attached).toBe(false);

    gate.denied = undefined;
    await reconnect(() => undefined);
    expect(proxies.map((proxy) => proxy.index)).toEqual([100, 101, 102, 103, 104]);
    expect(client.lastReconnectMetrics).toMatchObject({ restoredResources: 5, failedResources: 0 });
  });

  it.each([
    { newIds: false, reattach: true },
    { newIds: true, reattach: true },
    { newIds: false, reattach: false },
    { newIds: true, reattach: false },
  ])("resolves references to the proxies it restores ($newIds, $reattach)", async ({ newIds, reattach }) => {
    const { wh, nodes, proxies, client, sent, reconnect } = await setup(100);
    if (!reattach) nodeListsNoFeatures();

    await reconnect(async () => {
      // As a restart of the node does: the same links, other ids, some of which were another's.
      if (newIds) {
        for (const node of nodes) wh.remove(node as unknown as IResource);
        for (let i = nodes.length - 1; i >= 0; i--) {
          nodes[i] = (await wh.put(`sys/n${i}`, new Node())) as Node;
          nodes[i]!.index = i;
        }
      }
      link(nodes);
    });

    expect(client.lastReconnectMetrics).toMatchObject({ restoredResources: 100, failedResources: 0 });
    expect(sent.get(EpPacketRequest.AttachResource) ?? 0).toBe(reattach ? 0 : 100);

    // The proxy a reference leads to is the one that gets the changes.
    nodes.forEach((node, i) => (node.index = 500 + i));
    await waitFor(() => proxies.every((proxy, i) => proxy.index === 500 + i));
    proxies.forEach((proxy, i) => {
      expect(proxy.next.index).toBe(500 + ((i + 1) % 100));
      expect(proxy.previous.index).toBe(500 + ((i + 99) % 100));
    });
  });

  it("resolves references when the ids of the resources changed places", async () => {
    const { nodes, proxies, client, reconnect } = await setup(20);
    const ids = nodes.map((node) => node.instance!.id);
    // The client's map from the last session then leads every id to another resource.
    const attached = (client as unknown as { attachedResources: Map<number, EpResource> }).attachedResources;
    const raw = ids.map((id) => attached.get(id)!);
    await reconnect(() => {
      raw.forEach((resource, i) => {
        const id = ids[(i + 1) % ids.length]!;
        resource.instanceId = id;
        attached.set(id, resource);
      });
      link(nodes);
    });
    proxies.forEach((proxy, i) => {
      expect(proxy.next.index).toBe((i + 1) % 20);
      expect(proxy.instanceId).toBe(ids[i]);
    });
  });

  it("attaches what a restored resource refers to and the client does not have", async () => {
    const { wh, nodes, proxies, sent, reconnect } = await setup(10);
    await reconnect(async () => {
      const added = (await wh.put("sys/added", new Node())) as Node;
      added.index = 77;
      added.next = nodes[9];
      for (const node of nodes) node.next = added;
    });
    for (const proxy of proxies) {
      expect(proxy.next.index).toBe(77);
      expect(proxy.next.next.index).toBe(9);
    }
    expect(sent.get(EpPacketRequest.AttachResource)).toBe(1);
  });

  it("keeps the changes that arrive while resources are restored", async () => {
    const { nodes, proxies, reconnect } = await setup(150);
    let round = 1000;
    const timer = setInterval(() => {
      round++;
      for (const node of nodes) node.index = round;
    }, 1);
    try {
      await reconnect(() => link(nodes));
    } finally {
      clearInterval(timer);
    }
    await waitFor(() => proxies.every((proxy) => proxy.index === round));
  });

  it("asks one at a time again for what a node with a lower limit refused", async () => {
    const { wh, nodes, proxies, client, sent, reconnect } = await setup(40);
    wh.configuration.resourceAttachments.maximumPendingAttachmentsPerConnection = 1;
    // The node holds a place while it looks at an attach.
    const internals = EpConnection.prototype as unknown as {
      tryApplyManagers(...args: unknown[]): Promise<boolean>;
    };
    const original = internals.tryApplyManagers;
    vi.spyOn(internals, "tryApplyManagers").mockImplementation(async function (this: unknown, ...args) {
      await new Promise((resolve) => setTimeout(resolve, 5));
      return original.apply(this, args);
    });

    await reconnect(() => {
      nodes.forEach((node, i) => (node.index = 1000 + i));
      link(nodes);
    });
    expect(sent.get(EpPacketRequest.ReattachResource)).toBeGreaterThan(40);
    expect(client.lastReconnectMetrics).toMatchObject({ restoredResources: 40, failedResources: 0 });
    proxies.forEach((proxy, i) => {
      expect(proxy.index).toBe(1000 + i);
      expect(proxy.next.index).toBe(1000 + ((i + 1) % 40));
    });
  });

  it("restores all of them when the session is lost on the way", async () => {
    const { gate, nodes, proxies, server, reconnect } = await setup(200);
    let answered = 0;
    await reconnect(() => {
      nodes.forEach((node, i) => (node.index = 1000 + i));
      link(nodes);
      gate.onAttach = () => {
        if (++answered === 80) for (const connection of [...server.connections]) connection.close();
      };
    });
    expect(answered).toBeGreaterThan(200);
    expect(proxies.map((proxy) => proxy.index)).toEqual(nodes.map((node) => node.index));
  });
});

/** Makes every node of this process one that does not answer `ReattachResource`. */
function nodeListsNoFeatures(): void {
  interface Internals {
    direction: string;
    localHeaders: Map<EpAuthPacketHeader, unknown>;
    populateLocalLimitHeaders(): void;
  }
  const prototype = EpConnection.prototype as unknown as Internals;
  const original = prototype.populateLocalLimitHeaders;
  vi.spyOn(prototype, "populateLocalLimitHeaders").mockImplementation(function (this: Internals) {
    original.call(this);
    if (this.direction === "responder") this.localHeaders.delete(EpAuthPacketHeader.Features);
  });
}

async function waitFor(predicate: () => boolean, timeoutMs = 5000): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (predicate()) return;
    await new Promise((resolve) => setTimeout(resolve, 5));
  }
  expect(predicate()).toBe(true);
}
