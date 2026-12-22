import { afterEach, describe, expect, it } from "vitest";
import { AsyncException } from "../../src/core/AsyncException.js";
import { ExceptionCode } from "../../src/core/ExceptionCode.js";
import { t } from "../../src/data/descriptors.js";
import { EpConnection } from "../../src/protocol/EpConnection.js";
import { EpServer } from "../../src/protocol/EpServer.js";
import { Export, RateControl } from "../../src/resource/decorators.js";
import { Resource } from "../../src/resource/Resource.js";
import { Warehouse } from "../../src/resource/Warehouse.js";
import { ActionType } from "../../src/security/permissions/ActionType.js";
import type { IPermissionsManager } from "../../src/security/permissions/IPermissionsManager.js";
import { Ruling } from "../../src/security/permissions/Ruling.js";
import { BurstRatePolicy } from "../../src/security/ratelimiting/BurstRatePolicy.js";
import { MemoryStore } from "../../src/stores/MemoryStore.js";

// The same cases as RateControlIntegrationTests of esiur-dotnet.

class Limited extends Resource {
  calls = 0;
  @Export(t.i32) @RateControl("set") accessor value = 0;

  @Export(t.i32)
  @RateControl("call")
  call(): number {
    return ++this.calls;
  }

  @Export(t.i32)
  free(): number {
    return 1;
  }
}

/** Allows property writes, and denies calls once `denyCalls` is set. */
class Permissions implements IPermissionsManager {
  readonly managerCategory = "permissions" as const;
  readonly settings = undefined;
  denyCalls = false;
  applicable(_resource: unknown, _session: unknown, action: ActionType): Ruling {
    if (action === ActionType.Execute && this.denyCalls) return Ruling.Denied;
    return action === ActionType.SetProperty ? Ruling.Allowed : Ruling.DontCare;
  }
  initialize(): boolean {
    return true;
  }
}

interface Remote {
  call(name: string): PromiseLike<unknown>;
  setProperty(name: string, value: unknown): PromiseLike<unknown>;
}

const cleanup: (() => unknown)[] = [];
afterEach(async () => {
  for (const end of cleanup.splice(0).reverse()) await end();
});

async function start(options: { block?: number; queueLimit?: number; period?: number; windowMs?: number } = {}) {
  const warehouse = new Warehouse();
  warehouse.configuration.rateControl.denialsBeforeConnectionBlock = options.block ?? 10;
  if (options.windowMs) warehouse.configuration.rateControl.denialWindowMs = options.windowMs;
  for (const name of ["call", "set"]) {
    const policy = new BurstRatePolicy(name);
    policy.permitLimit = 1;
    policy.period = options.period ?? 60_000;
    policy.queueLimit = options.queueLimit ?? 0;
    warehouse.addRatePolicy(policy);
  }
  const permissions = new Permissions();
  warehouse.registerManager(permissions, true);
  await warehouse.put("sys", new MemoryStore());
  const resource = await warehouse.put("sys/limited", new Limited());
  await warehouse.open();
  const server = await EpServer.listen({ allowUnauthorized: true, port: 0, warehouse });
  cleanup.push(() => server.close());
  const connection = await EpConnection.connect(`ws://127.0.0.1:${server.port}`);
  cleanup.push(() => connection.close());
  const remote = (await connection.get("sys/limited")) as unknown as Remote;
  return { server, connection, remote, resource, permissions };
}

async function failure(request: PromiseLike<unknown>): Promise<AsyncException> {
  try {
    await request;
  } catch (error) {
    return error as AsyncException;
  }
  throw new Error("The request was not refused.");
}

const closed = (connection: EpConnection): Promise<void> =>
  new Promise((resolve) => connection.onClose.add(() => resolve()));

describe("rate control of a connection", () => {
  it("answers a call past the policy RateLimitExceeded", async () => {
    const { remote } = await start();
    expect(await remote.call("call")).toBe(1);
    const error = await failure(remote.call("call"));
    expect(error.code).toBe(ExceptionCode.RateLimitExceeded);
    expect(error.message).toContain("Rate policy `call` denied");
  });

  it("answers a property write past the policy RateLimitExceeded", async () => {
    const { remote } = await start();
    await remote.setProperty("value", 10);
    expect((await failure(remote.setProperty("value", 20))).code).toBe(ExceptionCode.RateLimitExceeded);
  });

  it("closes the connection after repeated denials, once the last is answered", async () => {
    const { remote, connection } = await start({ block: 2 });
    const end = closed(connection);
    await remote.call("call");
    expect((await failure(remote.call("call"))).code).toBe(ExceptionCode.RateLimitExceeded);
    expect(await remote.call("free")).toBe(1);
    expect((await failure(remote.call("call"))).code).toBe(ExceptionCode.RateLimitExceeded);
    // Blocked: what is asked before the close is not served.
    const unanswered = failure(remote.call("free"));
    await end;
    expect((await unanswered).code).not.toBe(ExceptionCode.RateLimitExceeded);
  });

  it("never closes it when the block is off", async () => {
    const { remote } = await start({ block: 0 });
    await remote.call("call");
    for (let i = 0; i < 8; i++) await failure(remote.call("call"));
    expect(await remote.call("free")).toBe(1);
  });

  it("counts denials within the window only", async () => {
    const { remote } = await start({ block: 2, windowMs: 40 });
    await remote.call("call");
    for (let i = 0; i < 3; i++) {
      await failure(remote.call("call"));
      await new Promise((resolve) => setTimeout(resolve, 80));
    }
    await new Promise((resolve) => setTimeout(resolve, 150));
    expect(await remote.call("free")).toBe(1);
  });

  it("delays a queued call, and refuses one beyond the queue", async () => {
    const { remote } = await start({ queueLimit: 1, period: 250 });
    await remote.call("call");
    const started = performance.now();
    const queued = Promise.resolve(remote.call("call"));
    expect((await failure(remote.call("call"))).code).toBe(ExceptionCode.RateLimitExceeded);
    expect(await queued).toBe(2);
    expect(performance.now() - started).toBeGreaterThanOrEqual(150);
  });

  it("answers a call that permissions deny too InvokeDenied, and still counts it", async () => {
    const { remote, permissions, connection } = await start({ block: 1 });
    await remote.call("call");
    permissions.denyCalls = true;
    const end = closed(connection);
    expect((await failure(remote.call("call"))).code).toBe(ExceptionCode.InvokeDenied);
    await end;
  });
});
