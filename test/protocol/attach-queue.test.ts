import { afterEach, describe, expect, it } from "vitest";
import { ExceptionCode } from "../../src/core/ExceptionCode.js";
import { t } from "../../src/data/descriptors.js";
import { EpConnection } from "../../src/protocol/EpConnection.js";
import { EpServer } from "../../src/protocol/EpServer.js";
import { Export } from "../../src/resource/decorators.js";
import { Resource } from "../../src/resource/Resource.js";
import { Warehouse } from "../../src/resource/Warehouse.js";
import type { IPermissionsManager } from "../../src/security/permissions/IPermissionsManager.js";
import { Ruling } from "../../src/security/permissions/Ruling.js";
import { MemoryStore } from "../../src/stores/MemoryStore.js";

class AllowAll implements IPermissionsManager {
  readonly managerCategory = "permissions" as const;
  readonly settings = undefined;
  applicable(): Ruling {
    return Ruling.Allowed;
  }
  initialize(): boolean {
    return true;
  }
}

class Node extends Resource {
  @Export(t.i32) accessor index = 0;
  @Export(t.resource) accessor next: unknown = null;
}

class Parent extends Resource {
  nodes: Node[] = [];

  @Export(t.dynamic)
  children(): unknown {
    return this.nodes;
  }
}

const cleanup: Array<() => unknown> = [];
afterEach(async () => {
  for (const fn of cleanup.splice(0).reverse()) await fn();
});

async function setup(count: number, pendingLimit: number) {
  const wh = new Warehouse();
  wh.registerManager(new AllowAll(), true);
  await wh.put("sys", new MemoryStore());
  const parent = (await wh.put("sys/parent", new Parent())) as Parent;
  for (let i = 0; i < count; i++) {
    const node = (await wh.put(`sys/parent/n${i}`, new Node())) as Node;
    node.index = i;
    parent.nodes.push(node);
  }
  // Every even node refers to the next one, so some attaches happen inside a chain.
  for (let i = 0; i + 1 < count; i += 2) parent.nodes[i]!.next = parent.nodes[i + 1];
  await wh.open();
  const server = await EpServer.listen({ allowUnauthorized: true, port: 0, warehouse: wh });
  const clientWarehouse = new Warehouse();
  clientWarehouse.configuration.resourceAttachments.maximumPendingAttachmentsPerConnection =
    pendingLimit;
  const client = await EpConnection.connect(`ws://127.0.0.1:${server.port}`, clientWarehouse);
  cleanup.push(async () => {
    const done = server.close();
    client.close();
    await done;
  });
  const proxy = (await client.get("sys/parent")) as Record<string, any>;
  return { client, proxy, parent, wh };
}

describe("attaches beyond the pending limit", () => {
  it("queue in order instead of failing", async () => {
    const { client, parent } = await setup(20, 2);
    const proxies = (await Promise.all(
      parent.nodes.map((node) => client.attach(node.instance!.id)),
    )) as Array<Record<string, any>>;
    expect(proxies.map((proxy) => proxy.index)).toEqual([...Array(20).keys()]);
    expect(proxies[0]!.next.index).toBe(1);
  });

  it("leave a call returning more resources than the limit working", async () => {
    const { proxy } = await setup(20, 2);
    const children = (await proxy.children()) as Array<Record<string, any>>;
    expect(children).toHaveLength(20);
    expect(children.map((child) => child.index)).toEqual([...Array(20).keys()]);
    expect(children[0]!.next.index).toBe(1);
    expect(children[1]!.next).toBeNull();
  });

  it("fail with the connection when it closes while they wait", async () => {
    const { client, parent } = await setup(6, 1);
    const ids = parent.nodes.map((node) => node.instance!.id);
    const attaches = ids.map((id) => client.attach(id));
    const settled = Promise.allSettled(attaches.map((reply) => Promise.resolve(reply)));
    client.close();
    const results = await settled;
    const rejected = results.filter((result) => result.status === "rejected");
    // One attach was in flight; the five queued behind it fail with the connection.
    expect(rejected.length).toBeGreaterThanOrEqual(5);
    for (const result of rejected)
      expect((result as PromiseRejectedResult).reason).toMatchObject({
        code: ExceptionCode.HostNotReachable,
      });
  });
});
