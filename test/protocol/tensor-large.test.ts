import { afterEach, describe, expect, it, vi } from "vitest";
import type { AsyncException } from "../../src/core/AsyncException.js";
import { ErrorType } from "../../src/core/ErrorType.js";
import { ExceptionCode } from "../../src/core/ExceptionCode.js";
import { t, typedList } from "../../src/data/descriptors.js";
import { Tensor } from "../../src/data/Tensor.js";
import type { TensorRegion } from "../../src/data/TensorRegion.js";
import { TruIdentifier } from "../../src/data/TruIdentifier.js";
import { u16 } from "../../src/data/widths.js";
import { EpPacketNotification } from "../../src/net/packets/EpPacketNotification.js";
import { EpPacketRequest } from "../../src/net/packets/EpPacketRequest.js";
import { EpConnection, type EpConnectionOptions } from "../../src/protocol/EpConnection.js";
import type { EpResource, RemotePropertyChange } from "../../src/protocol/EpResource.js";
import { EpServer } from "../../src/protocol/EpServer.js";
import { Export, RegionWritable } from "../../src/resource/decorators.js";
import type { IRegionWriteHandler } from "../../src/resource/Instance.js";
import { Resource } from "../../src/resource/Resource.js";
import { Warehouse } from "../../src/resource/Warehouse.js";
import type { IPermissionsManager } from "../../src/security/permissions/IPermissionsManager.js";
import { Ruling } from "../../src/security/permissions/Ruling.js";
import { MemoryStore } from "../../src/stores/MemoryStore.js";

/**
 * Tensors beyond one packet, region writes and regions on reattach between two esiur-ts peers
 * (docs/tensor-large.md, docs/tensor-region-writes.md, docs/tensor-reattach.md). Mirror of
 * esiur-dotnet `Tests/Unit/Integration/TensorLargeIntegrationTests.cs`.
 */

const Rows = 64;
const Columns = 256;
const ClientAllocationLimit = 16 * 1024;

class AllowAllPermissionsManager implements IPermissionsManager {
  readonly managerCategory = "permissions" as const;
  readonly settings = undefined;
  applicable(): Ruling {
    return Ruling.Allowed;
  }
  initialize(): boolean {
    return true;
  }
}

class Large extends Resource implements IRegionWriteHandler {
  // 65536 bytes: above the allocation limit the tests give the client.
  @Export(t.tensor(t.f32)) @RegionWritable() accessor weights: Tensor | null = Tensor.zeros(t.f32, [Rows, Columns]);
  // Writable as a whole, and not by regions.
  @Export(t.tensor(t.f32)) accessor plain: Tensor | null = Tensor.zeros(t.f32, [2, 3]);
  @Export(t.i32) accessor counter = 0;

  /** When set, the resource refuses region writes with this message. */
  refusal: string | undefined;
  regionWrites = 0;
  readonly senders: unknown[] = [];

  onRegionWriting(_name: string, _region: TensorRegion, sender: unknown): void {
    if (this.refusal !== undefined) throw new Error(this.refusal);
    this.regionWrites++;
    this.senders.push(sender);
  }

  fillRows(row: number, count: number, value: number): void {
    (this.weights!.data as Float32Array).fill(value, row * Columns, (row + count) * Columns);
    this.instance!.modifiedRegion("weights", [row, 0], [count, Columns]);
  }

  snapshot(): number[] {
    return Array.from(this.weights!.data as Float32Array);
  }

  at(row: number, column: number): number {
    return (this.weights!.data as Float32Array)[row * Columns + column];
  }
}

type LargeProxy = EpResource & {
  weights: Tensor | null;
  plain: Tensor | null;
  counter: number;
};

const floats = (value: unknown): number[] => Array.from((value as Tensor).data as Float32Array);
const element = (tensor: Tensor, row: number, column: number): number =>
  (tensor.data as Float32Array)[row * tensor.shape[1] + column];

function row(value: number): Tensor {
  return new Tensor(t.f32, [1, Columns], new Float32Array(Columns).fill(value));
}

const open: (() => Promise<void>)[] = [];

afterEach(async () => {
  for (const close of open.splice(0)) await close();
});

interface Cluster {
  warehouse: Warehouse;
  node: Large;
  id: number;
  listener: EpServer;
  client: EpConnection;
  index(name: string): number;
  attach(): Promise<LargeProxy>;
  /** The node's end of the client's connection. */
  server(): EpConnection;
}

async function startCluster(
  settings: { clientAllocationLimit?: number; inlineTensorLimit?: number; options?: EpConnectionOptions } = {},
): Promise<Cluster> {
  const warehouse = new Warehouse();
  warehouse.registerManager(new AllowAllPermissionsManager(), true);
  await warehouse.put("sys", new MemoryStore());
  const node = await warehouse.put("sys/large", new Large());
  await warehouse.open();
  const typeDef = warehouse.getTypeDef(Large);
  const id = node.instance!.id;

  const listener = await EpServer.listen({
    port: 0,
    warehouse,
    allowUnauthorized: true,
    inlineTensorLimit: settings.inlineTensorLimit,
  });

  const clientWarehouse = new Warehouse();
  const limit = settings.clientAllocationLimit ?? ClientAllocationLimit;
  if (limit > 0) clientWarehouse.configuration.parser.maximumAllocationSize = limit;
  const client = await EpConnection.connect(
    `ws://127.0.0.1:${listener.port}`,
    clientWarehouse,
    settings.options,
  );
  open.unshift(async () => {
    client.close();
    await listener.close();
  });

  return {
    warehouse,
    node,
    id,
    listener,
    client,
    index: (name) => typeDef.getPropertyByName(name)!.index,
    attach: async () => (await client.attach(id, typeDef)) as LargeProxy,
    server: () => [...listener.connections][0],
  };
}

async function start(
  settings: Parameters<typeof startCluster>[0] = {},
): Promise<Cluster & { remote: LargeProxy; inStep(name: string): boolean }> {
  const cluster = await startCluster(settings);
  const remote = await cluster.attach();
  return {
    ...cluster,
    remote,
    inStep: (name) =>
      remote.getAge(cluster.index(name)) === cluster.node.instance!.getAge(cluster.index(name)),
  };
}

function waitFor(predicate: () => boolean, what = "the condition", timeoutMs = 5000): Promise<void> {
  return new Promise((resolve, reject) => {
    const started = Date.now();
    const tick = (): void => {
      if (predicate()) return resolve();
      if (Date.now() - started > timeoutMs) return reject(new Error(`Timed out waiting for ${what}.`));
      setTimeout(tick, 5);
    };
    tick();
  });
}

const sleep = (ms: number): Promise<void> => new Promise((resolve) => setTimeout(resolve, ms));

/** Why a request failed. */
async function failure(reply: PromiseLike<unknown>): Promise<AsyncException> {
  try {
    await reply;
  } catch (error) {
    return error as AsyncException;
  }
  throw new Error("The request did not fail.");
}

/** A small deterministic generator, so a failure can be reproduced. */
function random(seed: number): (limit: number) => number {
  let state = seed >>> 0;
  return (limit) => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return Math.floor((state / 0x100000000) * limit);
  };
}

describe("a tensor above the peer's limit", () => {
  it("attaches as a head, and the rest is there", async () => {
    const { node, remote } = await start();

    expect(remote.weights).toBeNull();

    const head = remote.getTensorHead("weights");
    expect(head).not.toBeNull();
    expect(head!.element).toBe(TruIdentifier.Float32);
    expect(head!.shape).toEqual([Rows, Columns]);
    expect(head!.byteLength).toBe(Rows * Columns * 4);

    // The small tensor and the counter came with their values.
    expect(remote.plain).toBeInstanceOf(Tensor);
    expect(remote.getTensorHead("plain")).toBeNull();

    node.counter = 3;
    await waitFor(() => remote.counter === 3, "the counter");
  });

  it("gives a region of an unloaded tensor without the rest", async () => {
    const { node, remote, inStep } = await start();

    node.fillRows(5, 2, 4.5);
    await waitFor(() => inStep("weights"), "the region notification");

    // Unloaded: the age advanced and the property still reads as null.
    expect(remote.weights).toBeNull();

    const rows = await remote.getRegion("weights", [4, 0], [4, Columns]);
    expect(rows.shape).toEqual([4, Columns]);
    expect(element(rows, 0, 0)).toBe(0);
    expect(element(rows, 1, 10)).toBe(4.5);
    expect(element(rows, 2, 255)).toBe(4.5);
    expect(element(rows, 3, 0)).toBe(0);

    const missing = await failure(remote.getRegion("weights", [63, 0], [2, 4]));
    expect(missing.message).toContain(
      "Property `weights` is Tensor<Float32>[64,256] and has no region of size [2,4] at offset [63,0].",
    );

    const none = await failure(remote.getRegion("counter", [0], [1]));
    expect(none.message).toContain("Property `counter` holds no tensor to take a region of.");
  });

  it("answers an empty region with the age and a tensor of no elements", async () => {
    const { node, client, id, index, remote } = await start();
    const weights = index("weights");

    for (const [offset, size] of [
      [[4, 0], [0, Columns]],
      [[4, 8], [2, 0]],
      [[Rows, Columns], [0, 0]],
    ]) {
      const read = await client.sendGetPropertyRegion(id, weights, offset, size);
      expect(read.age).toBe(node.instance!.getAge(weights));
      expect(read.value.shape).toEqual(size);
      expect(read.value.data).toHaveLength(0);
    }
    expect((await remote.getRegion("weights", [Rows, 0], [0, Columns])).shape).toEqual([0, Columns]);

    const past = await failure(client.sendGetPropertyRegion(id, weights, [Rows + 1, 0], [0, Columns]));
    expect(past.message).toContain("has no region of size [0,256] at offset [65,0].");
  });

  it("refuses a region too large for the reply, and not a smaller one", async () => {
    const { remote } = await start();

    // 32 rows are 32 KiB, twice what the client accepts in one value.
    const refused = await failure(remote.getRegion("weights", [0, 0], [32, Columns]));
    expect(refused.code).toBe(ExceptionCode.ParserLimitExceeded);

    const rows = await remote.getRegion("weights", [0, 0], [16, Columns]);
    expect(rows.data.length).toBe(16 * Columns);
  });

  it("answers the node itself when the region does not exist there", async () => {
    const { client, id, index, remote } = await start();

    // Past the proxy's own check: what the node says about a region it does not have.
    const outside = await failure(client.sendGetPropertyRegion(id, index("weights"), [63, 0], [2, 4]));
    expect(outside.type).toBe(ErrorType.Exception);
    expect(outside.message).toBe(
      "Property `weights` is Tensor<Float32>[64,256] and has no region of size [2,4] at offset [63,0].",
    );

    const none = await failure(client.sendGetPropertyRegion(id, index("counter"), [0], [1]));
    expect(none.message).toBe("Property `counter` holds no tensor to take a region of.");

    const unknown = await failure(client.sendGetPropertyRegion(id, 99, [0], [1]));
    expect(unknown.code).toBe(ExceptionCode.PropertyNotFound);

    // The order of a reply and the notifications exists only for an attached resource.
    await client.sendRequest(EpPacketRequest.DetachResource, id);
    const detached = await failure(client.sendGetPropertyRegion(id, index("weights"), [0, 0], [1, 1]));
    expect(detached.type).toBe(ErrorType.Management);
    expect(detached.code).toBe(ExceptionCode.NotAttached);
    expect(remote.weights).toBeNull();
  });
});

describe("loading a tensor", () => {
  it("fetches the chunks and keeps the copy live", async () => {
    const { node, remote, inStep } = await start();

    node.fillRows(0, 64, 1);
    node.fillRows(10, 3, 2);
    // The first is a region too large to send. A load that is under way when its
    // notification arrives fetches that box as well, which the counts below would show.
    await waitFor(() => inStep("weights"), "the regions");

    let last = 0;
    let total = 0;
    let calls = 0;

    const loaded = await remote.loadTensor("weights", {
      onProgress: (done, all) => {
        last = done;
        total = all;
        calls++;
      },
    });

    await waitFor(() => inStep("weights"), "the copy to be current");

    expect(floats(loaded)).toEqual(node.snapshot());
    expect(remote.weights).toBe(loaded);
    expect(remote.getTensorHead("weights")).toBeNull();

    // 64 KiB in chunks of 16 KiB.
    expect(calls).toBe(4);
    expect(total).toBe(65536);
    expect(last).toBe(total);

    // From here a region is applied to the copy like to any loaded tensor.
    node.fillRows(20, 1, 9);
    await waitFor(() => inStep("weights"), "a region after the load");

    const current = remote.weights!;
    expect(current).toBeInstanceOf(Tensor);
    expect(floats(current)).toEqual(node.snapshot());
    expect(current.data).toBe(loaded.data);

    // A loaded property answers a region from the copy.
    expect(floats(await remote.getRegion("weights", [20, 0], [1, 2]))).toEqual([9, 9]);
  });

  it.each([1, 2, 3, 4, 5, 6])("while the node writes ends with the node's tensor (seed %i)", async (seed) => {
    const { client, node, remote, inStep } = await start();
    const resynchronize = vi.spyOn(client, "resynchronize");

    const next = random(seed);
    let stop = false;
    let writes = 0;

    const writer = (async (): Promise<void> => {
      let value = 1;
      while (!stop) {
        const at = next(Rows);
        const count = 1 + next(Math.min(4, Rows - at));
        node.fillRows(at, count, value++);
        writes++;
        // Paced, so that the proxy is given regions and not the whole value of a property
        // that went stale under a flood. Some writes share a turn of the loop.
        if (next(3) > 0) await sleep(next(3));
      }
    })();

    let loaded: Tensor;
    try {
      await sleep(5);
      loaded = await remote.loadTensor("weights");
      await sleep(10);
    } finally {
      stop = true;
      await writer;
    }

    await waitFor(() => inStep("weights"), "the copy to be current");

    expect(writes).toBeGreaterThan(1);
    expect(remote.weights).toBeInstanceOf(Tensor);
    expect(floats(remote.weights)).toEqual(node.snapshot());
    // Every chunk was written where it arrived: nothing was thrown away and fetched again.
    expect(remote.weights!.data).toBe(loaded.data);
    expect(resynchronize).not.toHaveBeenCalled();
  });

  it("hands a chunk over behind the notification that precedes it, also while that one is still being read", async () => {
    const { client, id, index, node, remote } = await start();
    const weights = index("weights");

    // The next notification takes its time to be read, as one that has to fetch a type or
    // attach a resource does.
    let release!: () => void;
    const gate = new Promise<void>((resolve) => (release = resolve));
    const internals = client as unknown as {
      decodeNotificationAsync(tdu: unknown, stateIndex: number): Promise<unknown>;
    };
    const decode = internals.decodeNotificationAsync.bind(client);
    let held = 0;
    internals.decodeNotificationAsync = async (tdu, stateIndex) => {
      if (held++ === 0) await gate;
      return decode(tdu, stateIndex);
    };

    // The node changes a row and then answers a read of it: the notification is first on
    // the wire, and the answer has its age.
    node.fillRows(3, 1, 7);
    const seen: Array<{ age: number; held: number; value: number }> = [];
    client
      .sendGetPropertyRegion(id, weights, [3, 0], [1, 1])
      .then((read) =>
        seen.push({
          age: Number(read.age),
          held: remote.getAge(weights),
          value: (read.value.data as Float32Array)[0],
        }),
      );

    await sleep(50);
    expect(held).toBe(1);
    expect(seen).toEqual([]);
    expect(remote.getAge(weights)).toBe(0);

    release();
    await waitFor(() => seen.length === 1, "the answer");

    const age = node.instance!.getAge(weights);
    expect(seen).toEqual([{ age, held: age, value: 7 }]);
  });

  it("is done before the attach completes when the tensor is within the bound", async () => {
    const cluster = await startCluster();
    const { client, node } = cluster;

    node.fillRows(3, 1, 6);
    client.maximumTensorSize = 1024 * 1024;

    const remote = await cluster.attach();

    expect(remote.weights).toBeInstanceOf(Tensor);
    expect(floats(remote.weights)).toEqual(node.snapshot());
    expect(remote.getTensorHead("weights")).toBeNull();
  });

  it("loads a new tensor for a loaded property again", async () => {
    const { node, remote, inStep } = await start();

    const first = await remote.loadTensor("weights");

    node.weights = new Tensor(t.f32, [Rows, Columns], new Float32Array(Rows * Columns).fill(3));

    await waitFor(
      () =>
        inStep("weights") &&
        remote.weights instanceof Tensor &&
        remote.weights !== first &&
        remote.getTensorHead("weights") === null,
      "the new tensor",
    );

    expect(floats(remote.weights)).toEqual(node.snapshot());
    expect(remote.weights!.data).not.toBe(first.data);
  });

  it("ends with the new tensor when a whole value arrives during the load", async () => {
    const { node, remote, inStep } = await start();

    const loading = remote.loadTensor("weights");
    // A new tensor, which this client is sent as a head: the chunks in flight are of the old
    // one. And a region of the new one, behind it.
    node.weights = new Tensor(t.f32, [Rows, Columns], new Float32Array(Rows * Columns).fill(3));
    node.fillRows(9, 1, 4);

    const loaded = await loading;
    await waitFor(() => inStep("weights") && remote.weights instanceof Tensor, "the new tensor");

    expect(loaded).toBeInstanceOf(Tensor);
    expect(remote.getTensorHead("weights")).toBeNull();
    expect(floats(remote.weights)).toEqual(node.snapshot());
    expect(element(remote.weights!, 9, 0)).toBe(4);
    expect(element(remote.weights!, 10, 0)).toBe(3);
    // What the load gave is the tensor the property holds.
    expect(loaded.data).toBe(remote.weights!.data);
  });

  it("abandons a load whose chunks have another age than the copy, and resynchronizes", async () => {
    const { client, node, remote, inStep } = await start();
    const resynchronize = vi.spyOn(client, "resynchronize");

    // One region is lost on the way: the node sent it and this proxy never saw it.
    const internals = client as unknown as { enqueueNotification(action: number, tdu: unknown): void };
    const enqueue = internals.enqueueNotification.bind(client);
    let lost = 0;
    internals.enqueueNotification = (action, tdu) => {
      if (action === EpPacketNotification.PropertyRegionModified && lost === 0) lost++;
      else enqueue(action, tdu);
    };

    // The node changes a row before it reads the first chunk, so every chunk has the age
    // after that row, and the copy the age before it.
    const loading = remote.loadTensor("weights");
    node.fillRows(2, 1, 3);

    const loaded = await loading;
    expect(lost).toBe(1);
    expect(resynchronize).toHaveBeenCalledTimes(1);

    await waitFor(() => inStep("weights"), "the state of the node");
    expect(floats(loaded)).toEqual(node.snapshot());
    expect(element(loaded, 2, 0)).toBe(3);
    expect(remote.weights!.data).toBe(loaded.data);
    expect(remote.getTensorHead("weights")).toBeNull();

    // And the copy is live.
    node.fillRows(5, 1, 6);
    await waitFor(() => inStep("weights"), "a region after the load");
    expect(floats(remote.weights)).toEqual(node.snapshot());
  });

  it("fetches a region that is too large to send into the loaded tensor", async () => {
    const { node, remote, inStep } = await start();

    const loaded = await remote.loadTensor("weights");
    const changes: RemotePropertyChange[] = [];
    remote.propertyModified.add((change) => changes.push(change));

    // 40 rows are 40 KiB: the notification carries a head, and the proxy reads the box.
    node.fillRows(8, 40, 7);

    await waitFor(
      () => inStep("weights") && remote.weights instanceof Tensor && element(remote.weights, 47, 255) === 7,
      "the box",
    );

    const current = remote.weights!;
    expect(floats(current)).toEqual(node.snapshot());
    expect(current.data).toBe(loaded.data);

    // The notification named the box and its shape, and carried no elements.
    expect(changes[0].region).toBeUndefined();
    expect(changes[0].regionOffset).toEqual([8, 0]);
    expect(changes[0].head!.shape).toEqual([40, Columns]);
  });

  it("returns a property to its head when it is unloaded", async () => {
    const { node, remote, inStep } = await start();

    await remote.loadTensor("weights");
    remote.unloadTensor("weights");

    expect(remote.weights).toBeNull();
    expect(remote.getTensorHead("weights")).not.toBeNull();

    node.fillRows(1, 1, 2);
    await waitFor(() => inStep("weights"), "a region while unloaded");
    expect(remote.weights).toBeNull();

    const again = await remote.loadTensor("weights");
    expect(floats(again)).toEqual(node.snapshot());
  });

  it("fails the callers of a load that is unloaded, or whose property holds no tensor", async () => {
    const { remote } = await start();

    const pending = remote.loadTensor("weights");
    remote.unloadTensor("weights");
    expect((await failure(pending)).message).toBe("Property `weights` was unloaded.");

    expect((await failure(remote.loadTensor("counter"))).message).toBe(
      "Property `counter` holds no tensor to load.",
    );
    expect(() => remote.loadTensor("nothing")).toThrow("nothing");
  });

  it("makes a small tensor a head when the node's inline limit says so", async () => {
    const cluster = await startCluster({ clientAllocationLimit: 0, inlineTensorLimit: 16 });
    const remote = await cluster.attach();

    // 24 bytes, above the node's 16.
    expect(remote.plain).toBeNull();
    expect(remote.getTensorHead("plain")!.shape).toEqual([2, 3]);

    const plain = await remote.loadTensor("plain");
    expect(floats(plain)).toEqual([0, 0, 0, 0, 0, 0]);
  });
});

describe("a region write", () => {
  it("changes the node and comes back as a notification", async () => {
    const { node, remote, index, server } = await start();

    await remote.loadTensor("weights");
    const weights = index("weights");

    const revision = await remote.setRegion("weights", [7, 0], row(5));

    expect(revision).toBe(node.instance!.getAge(weights));
    expect(node.at(7, 100)).toBe(5);
    expect(node.at(8, 0)).toBe(0);
    expect(node.regionWrites).toBe(1);
    expect(node.senders).toEqual([server()]);

    // The writer's copy changes by the notification, like every other subscriber's.
    await waitFor(() => remote.getAge(weights) === revision, "the notification of the write");
    expect(floats(remote.weights)).toEqual(node.snapshot());
    expect(remote.getAge("weights")).toBe(revision);
  });

  it("of an empty region is a write: it takes a revision and comes back as a notification", async () => {
    const { node, remote, index } = await start();

    await remote.loadTensor("weights");
    const weights = index("weights");
    const before = node.snapshot();
    const age = node.instance!.getAge(weights) ?? 0;

    // No row of row 7 on, and at the end of the tensor: both fit (docs/tensor-region-writes.md).
    const revision = await remote.setRegion("weights", [7, 0], Tensor.zeros(t.f32, [0, Columns]));
    expect(revision).toBeGreaterThan(age);
    expect(revision).toBe(node.instance!.getAge(weights));
    expect(node.regionWrites).toBe(1);
    expect(node.snapshot()).toEqual(before);
    await waitFor(() => remote.getAge(weights) === revision, "the notification of the empty write");
    expect(floats(remote.weights)).toEqual(before);

    const atTheEnd = await remote.setRegion("weights", [Rows, 0], Tensor.zeros(t.f32, [0, Columns]));
    expect(atTheEnd).toBeGreaterThan(revision);
    await waitFor(() => remote.getAge(weights) === atTheEnd, "the notification of the second empty write");

    // A conditional one is conditional, and one past the end does not fit.
    const conflict = await failure(
      remote.setRegion("weights", [0, 0], Tensor.zeros(t.f32, [0, Columns]), { baseAge: revision }),
    );
    expect(conflict.code).toBe(ExceptionCode.RevisionConflict);
    expect(() => remote.setRegion("weights", [Rows + 1, 0], Tensor.zeros(t.f32, [0, Columns]))).toThrow(
      /has no region of size \[0,256\] at offset \[65,0\]/,
    );
    expect(node.instance!.getAge(weights)).toBe(atTheEnd);
  });

  it("does not change the writer's copy before its notification", async () => {
    const { remote } = await start({ clientAllocationLimit: 0 });

    const before = floats(remote.weights);
    const reply = remote.setRegion("weights", [7, 0], row(5));
    expect(floats(remote.weights)).toEqual(before);

    const revision = await reply;
    await waitFor(() => remote.getAge("weights") === revision, "the notification of the write");
    expect(element(remote.weights!, 7, 100)).toBe(5);
  });

  it("that is conditional loses against another modification and succeeds on retry", async () => {
    const { node, remote, index, inStep } = await start();

    const weights = index("weights");
    const seen = remote.getAge("weights");

    // Somebody else changes the property after the copy the writer looked at.
    node.fillRows(0, 1, 1);

    const conflict = await failure(remote.setRegion("weights", [2, 0], row(8), { baseAge: seen }));

    expect(conflict.type).toBe(ErrorType.Exception);
    expect(conflict.code).toBe(ExceptionCode.RevisionConflict);
    expect(conflict.message).toBe(
      `Property \`weights\` is at revision ${node.instance!.getAge(weights)} and the write builds on revision ${seen}.`,
    );
    expect(node.at(2, 0)).toBe(0);

    await waitFor(() => inStep("weights"), "the other modification");

    const revision = await remote.setRegion("weights", [2, 0], row(8), { baseAge: remote.getAge("weights") });

    expect(revision).toBe(node.instance!.getAge(weights));
    expect(node.at(2, 255)).toBe(8);
  });

  it("is refused where the property or the resource says so", async () => {
    const { client, id, index, node, remote } = await start();

    const cell = new Tensor(t.f32, [1, 1], new Float32Array([1]));

    const notWritable = await failure(remote.setRegion("plain", [0, 0], cell));
    expect(notWritable.message).toBe("Property `plain` does not accept region writes.");
    expect(floats(node.plain)[0]).toBe(0);

    node.refusal = "Rows are frozen.";
    const refused = await failure(remote.setRegion("weights", [0, 0], row(1)));
    expect(refused.message).toBe("Rows are frozen.");
    expect(node.at(0, 0)).toBe(0);
    node.refusal = undefined;

    // Checked by the proxy before anything is sent, with the node's messages.
    expect(() => remote.setRegion("weights", [64, 0], row(1))).toThrow(
      "Property `weights` is Tensor<Float32>[64,256] and has no region of size [1,256] at offset [64,0].",
    );
    expect(() => remote.setRegion("weights", [0, 0], Tensor.zeros(t.f64, [1, 1]))).toThrow(
      "Property `weights` is Tensor<Float32>[64,256] and cannot take a region of Tensor<Float64>.",
    );

    // And by the node, for a client that does not check.
    const weights = index("weights");
    const outside = await failure(client.sendSetPropertyRegion(id, weights, null, [64, 0], row(1)));
    expect(outside.message).toBe(
      "Property `weights` is Tensor<Float32>[64,256] and has no region of size [1,256] at offset [64,0].",
    );
    const wrongType = await failure(
      client.sendSetPropertyRegion(id, weights, null, [0, 0], Tensor.zeros(t.f64, [1, 1])),
    );
    expect(wrongType.message).toBe(
      "Property `weights` is Tensor<Float32>[64,256] and cannot take a region of Tensor<Float64>.",
    );
    const noTensor = await failure(
      client.sendRequest(EpPacketRequest.SetPropertyRegion, id, u16(weights), null, typedList(t.u32, [0, 0]), 5),
    );
    expect(noTensor.message).toBe("Property `weights` cannot take a region that is no tensor.");
    const counter = await failure(
      client.sendSetPropertyRegion(id, index("counter"), null, [0], Tensor.zeros(t.f32, [1])),
    );
    expect(counter.message).toBe("Property `counter` does not accept region writes.");

    expect(node.regionWrites).toBe(0);
    expect(node.snapshot().every((value) => value === 0)).toBe(true);
  });
});

describe("a request this library does not know", () => {
  it("is answered, so that the peer does not wait", async () => {
    const { client } = await start();

    const error = await failure(client.sendRequest(0x16 as EpPacketRequest, 1, 2));
    expect(error.type).toBe(ErrorType.Management);
    expect(error.code).toBe(ExceptionCode.NotSupported);
    expect(error.message).toBe("Request 0x16 is not supported.");
  });
});

describe("a reattach", () => {
  const reconnecting = { autoReconnect: true, reconnectInterval: 20 };

  async function reconnect(cluster: Cluster): Promise<void> {
    for (const connection of [...cluster.listener.connections]) connection.close();
    await waitFor(() => !cluster.client.isConnected, "the connection to drop");
  }

  it("brings the rows that changed and not the tensor", async () => {
    // No allocation limit on the client: the tensor is inline, and so are the boxes.
    const cluster = await start({ clientAllocationLimit: 0, options: reconnecting });
    const { client, node, remote, index, inStep } = cluster;

    const weights = index("weights");
    const before = remote.weights!;
    expect(before).toBeInstanceOf(Tensor);

    node.fillRows(1, 1, 1);
    await waitFor(() => inStep("weights"), "the first region");

    const changes: RemotePropertyChange[] = [];
    remote.propertyModified.add((change) => {
      if (change.name === "weights") changes.push(change);
    });

    await reconnect(cluster);

    // Two rows change while the proxy is away.
    node.fillRows(30, 1, 2);
    node.fillRows(50, 2, 3);

    await waitFor(() => client.isConnected, "the connection to return");
    await waitFor(() => inStep("weights"), "the delta");

    const after = remote.weights!;
    expect(floats(after)).toEqual(node.snapshot());

    // The boxes were written into the buffer the proxy held: the tensor did not travel.
    expect(after).not.toBe(before);
    expect(after.data).toBe(before.data);

    expect(changes).toHaveLength(1);
    expect(changes[0].regions).toHaveLength(2);
    expect(changes[0].regions!.map((box) => [box.offset, box.size])).toEqual([
      [[30, 0], [1, Columns]],
      [[50, 0], [2, Columns]],
    ]);
    expect(changes[0].region).toBeUndefined();
    expect(changes[0].value).toBe(after);

    // And the copy is live again.
    node.fillRows(0, 1, 4);
    await waitFor(() => inStep("weights"), "a region after the reattach");
    expect(floats(remote.weights)).toEqual(node.snapshot());
    expect(node.instance!.getRegionLog(weights)).toBeDefined();
  });

  it("repairs a copy that a lost update left behind", async () => {
    const cluster = await start({ clientAllocationLimit: 0, options: reconnecting });
    const { client, node, remote, index, inStep } = cluster;
    const resynchronize = vi.spyOn(client, "resynchronize");
    const weights = index("weights");

    node.fillRows(0, 1, 1);
    await waitFor(() => inStep("weights"), "the first region");

    // One region is lost on the way: the node sent it and this proxy never saw it.
    const internals = client as unknown as { enqueueNotification(action: number, tdu: unknown): void };
    const enqueue = internals.enqueueNotification.bind(client);
    let lost = 0;
    internals.enqueueNotification = (action, tdu) => {
      if (action === EpPacketNotification.PropertyRegionModified && lost === 0) lost++;
      else enqueue(action, tdu);
    };
    node.fillRows(2, 1, 3);

    // A later modification of another property arrives. The client has seen a revision
    // after the one it missed, so its cursor says nothing is missing.
    node.counter = 5;
    await waitFor(() => remote.counter === 5, "the counter");
    expect(lost).toBe(1);
    expect(remote.age).toBe(node.instance!.age);
    expect(remote.getAge(weights)).toBeLessThan(node.instance!.getAge(weights)!);
    const before = remote.weights!;
    expect(element(before, 2, 0)).toBe(0);

    // The reattach names the age of the tensor itself, and the node answers with the row
    // that changed since (docs/tensor-reattach.md, "A copy that is behind").
    await reconnect(cluster);
    await waitFor(() => client.isConnected, "the connection to return");

    node.counter = 6;
    await waitFor(() => remote.counter === 6, "the attachment to be live again");

    expect(floats(remote.weights)).toEqual(node.snapshot());
    expect(remote.getAge(weights)).toBe(node.instance!.getAge(weights));

    // The row was written into the buffer the proxy already held: no whole value came.
    expect(remote.weights!.data).toBe(before.data);

    // The next region builds on the revision the copy is now at.
    node.fillRows(0, 1, 9);
    await waitFor(() => inStep("weights"), "the next region");
    expect(floats(remote.weights)).toEqual(node.snapshot());
    expect(remote.weights!.data).toBe(before.data);
    expect(resynchronize).not.toHaveBeenCalled();
  });

  it("sends a tensor whole when the log does not reach back to the proxy's age", async () => {
    const cluster = await start({ clientAllocationLimit: 0, options: reconnecting });
    const { client, node, remote, inStep } = cluster;
    const before = remote.weights!;

    await reconnect(cluster);

    // A whole value ends the log: nothing says what changed before it.
    node.weights = new Tensor(t.f32, [Rows, Columns], new Float32Array(Rows * Columns).fill(2));
    node.fillRows(4, 1, 3);

    await waitFor(() => client.isConnected, "the connection to return");
    await waitFor(() => inStep("weights"), "the tensor");

    expect(floats(remote.weights)).toEqual(node.snapshot());
    expect(remote.weights!.data).not.toBe(before.data);
  });

  it("names the age of every property when the connection asks for it", async () => {
    const cluster = await start({
      clientAllocationLimit: 0,
      options: { ...reconnecting, reattachWithAges: true },
    });
    const { client, node, remote, index } = cluster;
    const counter = index("counter");

    // The update of the counter is lost, and the cursor moves past it.
    const internals = client as unknown as { enqueueNotification(action: number, tdu: unknown): void };
    const enqueue = internals.enqueueNotification.bind(client);
    let lost = 0;
    internals.enqueueNotification = (action, tdu) => {
      if (action === EpPacketNotification.PropertyModified && lost === 0) lost++;
      else enqueue(action, tdu);
    };
    node.counter = 5;
    node.fillRows(0, 1, 1);
    await waitFor(() => remote.age === node.instance!.age, "the region");
    expect(remote.counter).toBe(0);

    await reconnect(cluster);
    await waitFor(() => client.isConnected && remote.counter === 5, "the counter");
    expect(remote.getAge(counter)).toBe(node.instance!.getAge(counter));
  });

  it("starts the load of a tensor that is kept loaded again", async () => {
    const cluster = await start({ options: reconnecting });
    const { client, node, remote, inStep } = cluster;

    const first = await remote.loadTensor("weights");
    await reconnect(cluster);

    // More than half of the tensor: it is sent whole, which for this client is a head.
    node.fillRows(0, 40, 6);

    await waitFor(() => client.isConnected, "the connection to return");
    await waitFor(
      () => inStep("weights") && remote.getTensorHead("weights") === null && remote.weights !== first,
      "the tensor to be loaded again",
    );
    expect(floats(remote.weights)).toEqual(node.snapshot());
  });
});

describe("a node between", () => {
  it("passes on heads, region reads and region writes", async () => {
    const warehouse = async (limit: number): Promise<Warehouse> => {
      const wh = new Warehouse();
      wh.registerManager(new AllowAllPermissionsManager(), true);
      await wh.put("sys", new MemoryStore());
      if (limit > 0) wh.configuration.parser.maximumAllocationSize = limit;
      return wh;
    };

    // A hosts the resource.
    const whA = await warehouse(0);
    const node = await whA.put("sys/large", new Large());
    await whA.open();
    const weights = node.instance!.definition.getPropertyByName("weights")!.index;
    const serverA = await EpServer.listen({ port: 0, warehouse: whA, allowUnauthorized: true });
    open.push(() => serverA.close());

    // B attaches to A, holds only the head, and puts the proxy into its own warehouse.
    const whB = await warehouse(ClientAllocationLimit);
    await whB.open();
    const toA = await EpConnection.connect(`ws://127.0.0.1:${serverA.port}`, whB);
    open.unshift(async () => toA.close());
    const viaB = (await toA.get("sys/large")) as unknown as LargeProxy;
    const atB = toA.getAttachedResource(viaB.instanceId)!;
    await whB.put("sys/relay", atB);
    expect(atB.getTensorHead("weights")).not.toBeNull();
    const serverB = await EpServer.listen({ port: 0, warehouse: whB, allowUnauthorized: true });
    open.push(() => serverB.close());

    // C attaches to B only, and is given the head B holds.
    const toB = await EpConnection.connect(`ws://127.0.0.1:${serverB.port}`, await warehouse(ClientAllocationLimit));
    open.unshift(async () => toB.close());
    const viaC = (await toB.get("sys/relay")) as unknown as LargeProxy;
    const atC = toB.getAttachedResource(viaC.instanceId)!;
    const resynchronize = vi.spyOn(toB, "resynchronize");
    const inStep = (): boolean => atC.getAge(weights) === node.instance!.getAge(weights);

    expect(viaC.weights).toBeNull();
    expect(atC.getTensorHead("weights")!.shape).toEqual([Rows, Columns]);

    // A region travels through B, which applies it to nothing.
    node.fillRows(5, 1, 4);
    await waitFor(inStep, "the region");
    expect(viaB.weights).toBeNull();

    // B has no elements to answer with: it asks A.
    const rows = await atC.getRegion("weights", [4, 0], [2, Columns]);
    expect(element(rows, 0, 0)).toBe(0);
    expect(element(rows, 1, 255)).toBe(4);

    // A load through B, while A keeps writing.
    node.fillRows(9, 2, 5);
    const loaded = await atC.loadTensor("weights");
    node.fillRows(11, 1, 6);
    await waitFor(inStep, "the copy to be current");
    expect(floats(viaC.weights)).toEqual(node.snapshot());
    expect(viaC.weights!.data).toBe(loaded.data);

    // A write through B is applied by A, and comes back to C as a notification.
    const revision = await atC.setRegion("weights", [20, 0], row(8));
    expect(revision).toBe(node.instance!.getAge(weights));
    expect(node.at(20, 7)).toBe(8);
    expect(node.regionWrites).toBe(1);
    await waitFor(inStep, "the notification of the write");
    expect(floats(viaC.weights)).toEqual(node.snapshot());

    // And a refusal is A's.
    const conflict = await failure(atC.setRegion("weights", [21, 0], row(9), { baseAge: revision - 1 }));
    expect(conflict.code).toBe(ExceptionCode.RevisionConflict);
    expect(conflict.message).toBe(
      `Property \`weights\` is at revision ${revision} and the write builds on revision ${revision - 1}.`,
    );
    expect(viaB.weights).toBeNull();
    expect(resynchronize).not.toHaveBeenCalled();
  });
});
