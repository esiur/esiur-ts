import { afterEach, describe, expect, it } from "vitest";
import type { AsyncStreamReply } from "../src/core/AsyncStreamReply.js";
import { ErrorType } from "../src/core/ErrorType.js";
import { ExceptionCode } from "../src/core/ExceptionCode.js";
import { StreamMode } from "../src/data/types/StreamMode.js";
import { EpConnection } from "../src/protocol/EpConnection.js";
import type { EpResource } from "../src/protocol/EpResource.js";
import { EpServer } from "../src/protocol/EpServer.js";
import { Warehouse } from "../src/resource/Warehouse.js";
import type { IPermissionsManager } from "../src/security/permissions/IPermissionsManager.js";
import { Ruling } from "../src/security/permissions/Ruling.js";
import { MemoryStore } from "../src/stores/MemoryStore.js";

/**
 * A TypeScript relay of a resource of the real C# node (docs/call-deadline.md, "Relay" and
 * "Streams through a relay"): a TypeScript client calls `DeadlineProbe` (interop/DeadlineProbe.cs)
 * through a TypeScript node that holds it.
 */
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

describe("a TypeScript relay of a C# node", () => {
  const configuredPort = process.env.ESIUR_INTEROP_PORT;
  const endpoint = configuredPort == null ? "ws://127.0.0.1" : `ws://127.0.0.1:${configuredPort}`;
  const cleanup: (() => unknown)[] = [];
  afterEach(async () => {
    for (const end of cleanup.splice(0).reverse()) await end();
  });

  async function start() {
    const warehouse = new Warehouse();
    warehouse.registerManager(new AllowAll(), true);
    await warehouse.put("sys", new MemoryStore());
    await warehouse.open();
    const upstream = await EpConnection.connect(endpoint);
    cleanup.push(() => upstream.close());
    upstream.warehouse = warehouse;
    const held = (await upstream.get("sys/relayed-deadline")) as EpResource;
    const raw = upstream.getAttachedResource(held.instanceId)!;
    await warehouse.put("sys/relay", raw);
    const server = await EpServer.listen({ allowUnauthorized: true, port: 0, warehouse });
    cleanup.push(() => server.close());

    const client = await EpConnection.connect(`ws://127.0.0.1:${server.port}`, new Warehouse());
    cleanup.push(() => client.close());
    const probe = (await client.get("sys/relay")) as EpResource;
    const index = (name: string): number => probe.typeDef.getFunctionByName(name)!.index;
    return {
      call: async (name: string, args: unknown[] = []): Promise<number> =>
        Number(await probe.invoke(index(name), args)),
      ticksByName: () => probe.call<number>("Ticks") as AsyncStreamReply<number>,
      ticks: (options = {}) =>
        client.invokeStreamWith<number>(StreamMode.Pull, probe.instanceId, index("Ticks"), [], options),
    };
  }

  it("passes the items on, and the end the caller asks for", async () => {
    const { call, ticks } = await start();
    const ended = await call("Ended");
    const items: number[] = [];
    for await (const item of ticks()) {
      items.push(Number(item));
      if (items.length === 5) break;
    }
    expect(items).toEqual([1, 2, 3, 4, 5]);
    await expect.poll(() => call("Ended"), { timeout: 5000 }).toBe(ended + 1);
  });

  it("passes a stream called by name on", async () => {
    const { call, ticksByName } = await start();
    const ended = await call("Ended");
    const items: number[] = [];
    for await (const item of ticksByName()) {
      items.push(Number(item));
      if (items.length === 3) break;
    }
    expect(items).toEqual([1, 2, 3]);
    await expect.poll(() => call("Ended"), { timeout: 5000 }).toBe(ended + 1);
  });

  it("ends the stream at its deadline on both nodes", async () => {
    const { call, ticks } = await start();
    const ended = await call("Ended");
    const items: number[] = [];
    const reading = (async () => {
      for await (const item of ticks({ deadline: 1000 })) items.push(Number(item));
    })();
    await expect(reading).rejects.toMatchObject({
      type: ErrorType.Management,
      code: ExceptionCode.DeadlineExceeded,
    });
    expect(items.length).toBeGreaterThan(0);
    expect(items).toEqual(items.map((_, i) => i + 1));
    await expect.poll(() => call("Ended"), { timeout: 5000 }).toBe(ended + 1);
  });
});
