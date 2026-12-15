import { execFile } from "node:child_process";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";
import { describe, expect, it } from "vitest";
import type { AsyncException } from "../src/core/AsyncException.js";
import { ErrorType } from "../src/core/ErrorType.js";
import { ExceptionCode } from "../src/core/ExceptionCode.js";
import { t } from "../src/data/descriptors.js";
import type { ResourceId } from "../src/data/ResourceId.js";
import { Tensor } from "../src/data/Tensor.js";
import type { TensorRegion } from "../src/data/TensorRegion.js";
import { TruIdentifier } from "../src/data/TruIdentifier.js";
import { EpConnection, type EpConnectionOptions } from "../src/protocol/EpConnection.js";
import type { EpResource, RemotePropertyChange } from "../src/protocol/EpResource.js";
import { EpServer } from "../src/protocol/EpServer.js";
import { Export, RegionWritable, getTemplate } from "../src/resource/decorators.js";
import type { IRegionWriteHandler } from "../src/resource/Instance.js";
import { Resource } from "../src/resource/Resource.js";
import { Warehouse } from "../src/resource/Warehouse.js";
import type { IPermissionsManager } from "../src/security/permissions/IPermissionsManager.js";
import { Ruling } from "../src/security/permissions/Ruling.js";
import { MemoryStore } from "../src/stores/MemoryStore.js";

const Rows = 64;
const Columns = 256;
/** What the client of these tests allocates for one value: a quarter of the tensor. */
const AllocationLimit = 16 * 1024;

// Client-side stub of the C# `LargeTensorProbe` resource (interop/LargeTensorProbe.cs).
class LargeTensorProbeStub extends Resource {
  @Export(t.tensor(t.f32)) @RegionWritable() accessor weights: Tensor | null = null;
  @Export(t.tensor(t.f32)) accessor plain: Tensor | null = null;
  @Export(t.f64) checksum(): number {
    return 0;
  }
  @Export(t.void, [t.i32, t.i32, t.f32]) fillRows(_row: number, _count: number, _value: number): void {}
  @Export(t.void) reset(): void {}
  @Export(t.list(t.f32), [t.i32]) row(_row: number): number[] {
    return [];
  }
}

type Probe = EpResource & {
  weights: Tensor | null;
  plain: Tensor | null;
  checksum: () => PromiseLike<number>;
  fillRows: (row: number, count: number, value: number) => PromiseLike<void>;
  reset: () => PromiseLike<void>;
  row: (row: number) => PromiseLike<number[]>;
};

const floats = (tensor: Tensor | null): Float32Array => tensor!.data as Float32Array;

/** The sum the node computes of its tensor, of a copy. */
function checksum(tensor: Tensor | null): number {
  const data = floats(tensor);
  let sum = 0;
  for (let i = 0; i < data.length; i++) sum += data[i] * (Math.floor(i / Columns) + 1);
  return sum;
}

function row(value: number): Tensor {
  return new Tensor(t.f32, [1, Columns], new Float32Array(Columns).fill(value));
}

function waitFor(predicate: () => boolean, what: string, timeoutMs = 8000): Promise<void> {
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

async function failure(reply: PromiseLike<unknown>): Promise<AsyncException> {
  try {
    await reply;
  } catch (error) {
    return error as AsyncException;
  }
  throw new Error("The request did not fail.");
}

/**
 * Tensors beyond one packet and region writes between the TypeScript client and the real C#
 * node (docs/tensor-large.md, docs/tensor-region-writes.md, docs/tensor-reattach.md). The
 * tests share one resource of the node, so each starts by resetting its tensor: element i
 * is then i / 2.
 */
describe("cross-language large tensors: TS client ↔ C# Esiur server", () => {
  const configuredPort = process.env.ESIUR_INTEROP_PORT;
  const endpoint = configuredPort == null ? "ws://127.0.0.1" : `ws://127.0.0.1:${configuredPort}`;

  /** A client that allocates `limit` bytes for one value; 0 keeps the default, which holds the tensor. */
  async function attach(
    limit = AllocationLimit,
    options?: EpConnectionOptions,
  ): Promise<{ client: EpConnection; probe: Probe }> {
    const warehouse = new Warehouse();
    if (limit > 0) warehouse.configuration.parser.maximumAllocationSize = limit;
    const client = await EpConnection.connect(endpoint, warehouse, options);
    const rid = (await client.getResourceIdByLink("sys/large")) as ResourceId;
    const probe = (await client.attach(rid.id, getTemplate(LargeTensorProbeStub))) as unknown as Probe;
    return { client, probe };
  }

  it("attaches a tensor above its allocation limit as a head", async () => {
    const { client, probe } = await attach();
    try {
      expect(probe.weights).toBeNull();
      const head = probe.getTensorHead("weights");
      expect(head).not.toBeNull();
      expect(head!.element).toBe(TruIdentifier.Float32);
      expect([...head!.shape]).toEqual([Rows, Columns]);
      expect(head!.byteLength).toBe(Rows * Columns * 4);

      // The small tensor came with its elements.
      expect(probe.plain).toBeInstanceOf(Tensor);
      expect([...probe.plain!.shape]).toEqual([2, 3]);
      expect(probe.getTensorHead("plain")).toBeNull();
    } finally {
      client.close();
    }
  });

  it("reads a region of the unloaded tensor, and is refused one that does not exist", async () => {
    const { client, probe } = await attach();
    try {
      await probe.reset();
      await probe.fillRows(5, 2, 4.5);

      const rows = await probe.getRegion("weights", [4, 0], [4, Columns]);
      expect([...rows.shape]).toEqual([4, Columns]);
      const data = floats(rows);
      expect(data[0]).toBe(4 * Columns * 0.5);
      expect(data[Columns + 10]).toBe(4.5);
      expect(data[2 * Columns + 255]).toBe(4.5);
      expect(data[3 * Columns]).toBe(7 * Columns * 0.5);
      // Still unloaded.
      expect(probe.weights).toBeNull();

      const missing = await failure(probe.getRegion("weights", [63, 0], [2, 4]));
      expect(missing.message).toContain("has no region of size [2,4] at offset [63,0]");
    } finally {
      client.close();
    }
  });

  it("loads the tensor in chunks, equal to the node's, while the node writes rows", async () => {
    const { client, probe } = await attach();
    try {
      await probe.reset();

      const progress: Array<[number, number]> = [];
      const loading = probe.loadTensor("weights", { onProgress: (done, total) => progress.push([done, total]) });
      // Rows change on the node while the chunks travel.
      const writes = [probe.fillRows(3, 1, 1.5), probe.fillRows(40, 3, 2.5), probe.fillRows(63, 1, 3.5)];
      const loaded = await loading;
      await Promise.all(writes);

      expect(loaded).toBeInstanceOf(Tensor);
      expect([...loaded.shape]).toEqual([Rows, Columns]);
      expect(progress.length).toBeGreaterThanOrEqual(4);
      expect(progress[progress.length - 1]).toEqual([Rows * Columns * 4, Rows * Columns * 4]);

      // The reply to a function is not ordered with the notifications: wait for the last of them.
      const sum = await probe.checksum();
      await waitFor(() => checksum(probe.weights) === sum, "the copy to equal the node's tensor");

      const copy = floats(probe.weights);
      expect(copy[0]).toBe(0);
      expect(copy[2 * Columns + 7]).toBe((2 * Columns + 7) * 0.5);
      expect(copy[3 * Columns + 7]).toBe(1.5);
      expect(copy[42 * Columns + 255]).toBe(2.5);
      expect(copy[63 * Columns]).toBe(3.5);
      for (const index of [0, 3, 40, 41, 42, 43, 63])
        expect(Array.from(copy.subarray(index * Columns, (index + 1) * Columns))).toEqual(await probe.row(index));
    } finally {
      client.close();
    }
  });

  it("writes a region, which the node applies and tells both clients", async () => {
    const writer = await attach();
    // A second client, whose limits hold the tensor: it has the elements from the attach.
    const reader = await attach(0);
    try {
      await writer.probe.reset();
      await writer.probe.loadTensor("weights");

      const revision = await writer.probe.setRegion("weights", [7, 0], row(5));
      await waitFor(() => writer.probe.getAge("weights") === revision, "the writer's notification");
      await waitFor(() => reader.probe.getAge("weights") === revision, "the reader's notification");

      expect(await writer.probe.row(7)).toEqual(new Array(Columns).fill(5));
      const sum = await writer.probe.checksum();
      for (const { probe } of [writer, reader]) {
        expect(floats(probe.weights)[7 * Columns + 100]).toBe(5);
        expect(floats(probe.weights)[8 * Columns]).toBe(8 * Columns * 0.5);
        expect(checksum(probe.weights)).toBe(sum);
      }
    } finally {
      writer.client.close();
      reader.client.close();
    }
  });

  it("writes an empty region, which the node gives a revision and tells both clients", async () => {
    const writer = await attach();
    const reader = await attach(0);
    try {
      await writer.probe.reset();
      await writer.probe.loadTensor("weights");
      const sum = await writer.probe.checksum();
      await waitFor(() => checksum(writer.probe.weights) === sum, "the writer's copy after the reset");
      const age = writer.probe.getAge("weights");

      const revision = await writer.probe.setRegion("weights", [7, 0], Tensor.zeros(t.f32, [0, Columns]));
      expect(revision).toBeGreaterThan(age);
      await waitFor(() => writer.probe.getAge("weights") === revision, "the writer's notification");
      await waitFor(() => reader.probe.getAge("weights") === revision, "the reader's notification");
      for (const { probe } of [writer, reader]) expect(checksum(probe.weights)).toBe(sum);
      expect(await writer.probe.checksum()).toBe(sum);
    } finally {
      writer.client.close();
      reader.client.close();
    }
  });

  it("loses a conditional write against another modification, and succeeds on retry", async () => {
    const { client, probe } = await attach();
    try {
      await probe.reset();
      // The answer to a region read is handed over behind every notification that precedes
      // it, so the copy is then at the age the node gave the reset.
      const settled = await client.sendGetPropertyRegion(
        probe.instanceId,
        probe.typeDef.getPropertyByName("weights")!.index,
        [0, 0],
        [1, 1],
      );
      const seen = probe.getAge("weights");
      expect(seen).toBe(settled.age);

      // Somebody else changes the property after the copy the writer looked at.
      await probe.fillRows(0, 1, 1);

      const conflict = await failure(probe.setRegion("weights", [2, 0], row(8), { baseAge: seen }));
      expect(conflict.type).toBe(ErrorType.Exception);
      expect(conflict.code).toBe(ExceptionCode.RevisionConflict);
      expect(conflict.message).toMatch(
        new RegExp(`^Property \`weights\` is at revision \\d+ and the write builds on revision ${seen}\\.$`, "i"),
      );
      expect((await probe.row(2))[0]).toBe(2 * Columns * 0.5);

      await waitFor(() => probe.getAge("weights") > seen, "the other modification");
      const revision = await probe.setRegion("weights", [2, 0], row(8), { baseAge: probe.getAge("weights") });
      expect(revision).toBeGreaterThan(seen);
      expect(await probe.row(2)).toEqual(new Array(Columns).fill(8));
    } finally {
      client.close();
    }
  });

  it("is refused a region write to a property that is not region writable", async () => {
    const { client, probe } = await attach();
    try {
      const before = Array.from(floats(probe.plain));
      const index = probe.typeDef.getPropertyByName("plain")!.index;
      const refused = await failure(
        client.sendSetPropertyRegion(probe.instanceId, index, null, [0, 0], Tensor.zeros(t.f32, [1, 1])),
      );
      expect(refused.message).toMatch(/^Property `plain` does not accept region writes\.$/i);

      // And through the proxy, which says the same.
      let thrown: unknown;
      try {
        await probe.setRegion("plain", [0, 0], new Tensor(t.f32, [1, 1], new Float32Array([9])));
      } catch (error) {
        thrown = error;
      }
      expect((thrown as Error).message).toMatch(/Property `plain` does not accept region writes\./i);

      const again = await attach();
      try {
        expect(Array.from(floats(again.probe.plain))).toEqual(before);
      } finally {
        again.client.close();
      }
    } finally {
      client.close();
    }
  });

  it("is sent the row that changed while it was away, and not the tensor", async () => {
    // No allocation limit: the tensor is inline, and so is the box.
    const away = await attach(0, { autoReconnect: true, reconnectInterval: 400 });
    const other = await attach(0);
    try {
      // Earlier tests leave both clients at one age above 0: wait for the reset to pass it, or
      // the reset arrives later and replaces the buffer that `before` holds.
      const ageBefore = Math.max(away.probe.getAge("weights"), other.probe.getAge("weights"));
      await other.probe.reset();
      await waitFor(
        () => away.probe.getAge("weights") > ageBefore && other.probe.getAge("weights") > ageBefore,
        "the reset on both clients",
      );
      const before = away.probe.weights!;

      const changes: RemotePropertyChange[] = [];
      away.probe.propertyModified.add((change) => {
        if (change.name === "weights") changes.push(change);
      });

      // The transport goes, and the connection reconnects on its own.
      (away.client as unknown as { socket?: { close(): void } }).socket?.close();
      await waitFor(() => !away.client.isConnected, "the connection to drop");

      await other.probe.fillRows(30, 1, 2);
      await waitFor(() => floats(other.probe.weights)[30 * Columns] === 2, "the row on the other client");
      expect(away.client.isConnected).toBe(false);

      await waitFor(() => away.client.isConnected, "the connection to return");
      await waitFor(
        () => away.probe.getAge("weights") === other.probe.getAge("weights"),
        "the delta of the reattach",
      );

      const after = away.probe.weights!;
      expect(Array.from(floats(after))).toEqual(Array.from(floats(other.probe.weights)));
      expect(checksum(after)).toBe(await other.probe.checksum());
      // One box, written into the buffer the proxy held.
      expect(after.data).toBe(before.data);
      expect(changes).toHaveLength(1);
      expect(changes[0].regions).toHaveLength(1);
      expect([changes[0].regions![0].offset, changes[0].regions![0].size]).toEqual([
        [30, 0],
        [1, Columns],
      ]);
    } finally {
      away.client.close();
      other.client.close();
    }
  });
});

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

/** The node of the other direction: element i of its tensor is i / 2. */
class Large extends Resource implements IRegionWriteHandler {
  @Export(t.tensor(t.f32)) @RegionWritable() accessor weights: Tensor | null = new Tensor(
    t.f32,
    [Rows, Columns],
    Float32Array.from({ length: Rows * Columns }, (_, i) => i * 0.5),
  );
  @Export(t.tensor(t.f32)) accessor plain: Tensor | null = Tensor.zeros(t.f32, [2, 3]);

  regionWrites = 0;

  onRegionWriting(_name: string, _region: TensorRegion, _sender: unknown): void {
    this.regionWrites++;
  }
}

const execFileAsync = promisify(execFile);

describe("cross-language large tensors: C# Esiur client ↔ TS server", () => {
  it("serves a head, regions, chunks and region writes to a C# client with small limits", async () => {
    const warehouse = new Warehouse();
    warehouse.registerManager(new AllowAllPermissionsManager(), true);
    await warehouse.put("sys", new MemoryStore());
    const node = await warehouse.put("sys/large", new Large());
    await warehouse.open();
    const server = await EpServer.listen({ port: 0, warehouse, allowUnauthorized: true });

    try {
      const assembly = fileURLToPath(new URL("./bin/Release/net10.0/InteropServer.dll", import.meta.url));
      let stdout: string;
      try {
        ({ stdout } = await execFileAsync("dotnet", [assembly], {
          env: {
            ...process.env,
            ESIUR_INTEROP_CLIENT_ENDPOINT: `ws://127.0.0.1:${server.port}`,
            ESIUR_INTEROP_CLIENT_MODE: "large",
          },
          timeout: 25_000,
        }));
      } catch (error) {
        const details = error as Error & { stdout?: string; stderr?: string };
        throw new Error(`${details.message}\nstdout:\n${details.stdout ?? ""}\nstderr:\n${details.stderr ?? ""}`);
      }

      expect(stdout).toContain(`ESIUR-DOTNET-LARGE-HEAD ${Rows}x${Columns} ${Rows * Columns * 4}`);
      expect(stdout).toContain("ESIUR-DOTNET-LARGE-REGION-OK");
      expect(stdout).toContain(`ESIUR-DOTNET-LARGE-LOADED ${Rows * Columns}`);
      expect(stdout).toMatch(/ESIUR-DOTNET-LARGE-WROTE 1\r?\n/);
      expect(stdout).toMatch(
        /ESIUR-DOTNET-LARGE-CONFLICT .*Property `weights` is at revision 1 and the write builds on revision 0\./,
      );
      expect(stdout).toMatch(/ESIUR-DOTNET-LARGE-CONDITIONAL 2\r?\n/);
      expect(stdout).toMatch(/ESIUR-DOTNET-LARGE-REFUSED .*Property `plain` does not accept region writes\./);

      // What the client wrote is in the node's tensor, and nothing else changed.
      const data = floats(node.weights);
      expect(node.regionWrites).toBe(2);
      for (let i = 0; i < data.length; i++) {
        const at = Math.floor(i / Columns);
        expect(data[i]).toBe(at === 7 ? 5 : at === 2 ? 8 : i * 0.5);
      }
      expect(Array.from(floats(node.plain))).toEqual([0, 0, 0, 0, 0, 0]);
    } finally {
      await server.close();
      await warehouse.close();
    }
  }, 30_000);
});
