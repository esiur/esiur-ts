import { afterEach, describe, expect, it } from "vitest";
import type { AsyncException } from "../../src/core/AsyncException.js";
import { ErrorType } from "../../src/core/ErrorType.js";
import { ExceptionCode } from "../../src/core/ExceptionCode.js";
import { t } from "../../src/data/descriptors.js";
import { Tensor } from "../../src/data/Tensor.js";
import { EpConnection } from "../../src/protocol/EpConnection.js";
import type { EpResource } from "../../src/protocol/EpResource.js";
import { EpServer } from "../../src/protocol/EpServer.js";
import { Export, getTypeDef, RegionWritable } from "../../src/resource/decorators.js";
import { Resource } from "../../src/resource/Resource.js";
import { Warehouse } from "../../src/resource/Warehouse.js";
import { ActionType } from "../../src/security/permissions/ActionType.js";
import type { IPermissionsManager } from "../../src/security/permissions/IPermissionsManager.js";
import { Ruling } from "../../src/security/permissions/Ruling.js";
import { MemoryStore } from "../../src/stores/MemoryStore.js";

/**
 * A peer cannot write a property whose definition is read-only, whole or by a region. No
 * decorator declares one: a definition is read-only by its template, or because the resource is
 * the proxy of a node that declares it, which a relay serves.
 */

class Permissions implements IPermissionsManager {
  readonly managerCategory = "permissions" as const;
  readonly settings = undefined;
  constructor(private readonly set: Ruling = Ruling.Allowed) {}
  applicable(_resource: unknown, _session: unknown, action: ActionType): Ruling {
    return action === ActionType.SetProperty ? this.set : Ruling.Allowed;
  }
  initialize(): boolean {
    return true;
  }
}

const zeros = (): Tensor => new Tensor(t.f32, [2, 2], new Float32Array(4));
const cell = (): Tensor => new Tensor(t.f32, [1, 1], Float32Array.of(9));

class Node extends Resource {
  @Export(t.i32) accessor writable = 1;
  @Export(t.i32) accessor fixed = 1;
  @Export(t.tensor(t.f32, [null, 2])) @RegionWritable() accessor regions: Tensor = zeros();
  @Export(t.tensor(t.f32, [null, 2])) @RegionWritable() accessor fixedRegions: Tensor = zeros();
}
for (const name of ["fixed", "fixedRegions"]) getTypeDef(Node).getPropertyByName(name)!.readOnly = true;

const open: (() => Promise<void>)[] = [];
afterEach(async () => {
  for (const close of open.splice(0)) await close();
});

async function warehouse(permissions = new Permissions()): Promise<Warehouse> {
  const wh = new Warehouse();
  wh.registerManager(permissions, true);
  await wh.put("sys", new MemoryStore());
  return wh;
}

async function serve(wh: Warehouse): Promise<string> {
  await wh.open();
  const server = await EpServer.listen({ port: 0, warehouse: wh, allowUnauthorized: true });
  open.push(() => server.close());
  return `ws://127.0.0.1:${server.port}`;
}

async function attach(url: string, path: string, wh = new Warehouse()): Promise<EpResource> {
  const client = await EpConnection.connect(url, wh);
  open.unshift(async () => client.close());
  const proxy = (await client.get(path)) as unknown as EpResource;
  return client.getAttachedResource(proxy.instanceId)!;
}

const write = (remote: EpResource, name: string, value: unknown): PromiseLike<unknown> =>
  remote.setResourceProperty(remote.template.getPropertyByName(name)!.index, value);

async function failure(reply: PromiseLike<unknown>): Promise<AsyncException> {
  try {
    await reply;
  } catch (error) {
    return error as AsyncException;
  }
  throw new Error("The request did not fail.");
}

async function expectReadOnly(reply: PromiseLike<unknown>): Promise<void> {
  const error = await failure(reply);
  expect(error.type).toBe(ErrorType.Management);
  expect(error.code).toBe(ExceptionCode.ReadOnlyProperty);
}

describe("a read-only property", () => {
  it("is not written by a peer", async () => {
    const wh = await warehouse();
    const node = await wh.put("sys/node", new Node());
    const remote = await attach(await serve(wh), "sys/node");
    expect(remote.template.getPropertyByName("fixed")!.readOnly).toBe(true);

    await expectReadOnly(write(remote, "fixed", 9));
    expect(node.fixed).toBe(1);

    const tensor = node.fixedRegions;
    await expectReadOnly(write(remote, "fixedRegions", zeros()));
    await expectReadOnly(remote.setRegion("fixedRegions", [0, 0], cell()));
    expect(node.fixedRegions).toBe(tensor);
    expect(Array.from(tensor.data as Float32Array)).toEqual([0, 0, 0, 0]);

    // A writable one is, and local code sets both.
    await write(remote, "writable", 9);
    expect(node.writable).toBe(9);
    await remote.setRegion("regions", [0, 0], cell());
    expect((node.regions.data as Float32Array)[0]).toBe(9);
    node.fixed = 5;
    expect(node.fixed).toBe(5);
  });

  it("is refused by the permission first", async () => {
    const wh = await warehouse(new Permissions(Ruling.Denied));
    await wh.put("sys/node", new Node());
    const remote = await attach(await serve(wh), "sys/node");

    expect((await failure(write(remote, "fixed", 9))).code).toBe(ExceptionCode.SetPropertyDenied);
    expect((await failure(remote.setRegion("fixedRegions", [0, 0], cell()))).code).toBe(
      ExceptionCode.SetPropertyDenied,
    );
  });

  it("is refused by a relay, which forwards the others", async () => {
    const origin = await warehouse();
    const node = await origin.put("sys/node", new Node());
    const between = await warehouse();
    const atRelay = await attach(await serve(origin), "sys/node", between);
    await between.put("sys/relay", atRelay);
    const remote = await attach(await serve(between), "sys/relay");

    await expectReadOnly(write(remote, "fixed", 9));
    await expectReadOnly(remote.setRegion("fixedRegions", [0, 0], cell()));
    expect(node.fixed).toBe(1);
    expect((node.fixedRegions.data as Float32Array)[0]).toBe(0);

    await remote.setRegion("regions", [0, 0], cell());
    expect((node.regions.data as Float32Array)[0]).toBe(9);
    await write(remote, "writable", 9);
    await expect.poll(() => node.writable).toBe(9);
  });
});
