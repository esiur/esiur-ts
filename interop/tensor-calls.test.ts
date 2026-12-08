import { describe, expect, it } from "vitest";
import type { AsyncException } from "../src/core/AsyncException.js";
import { ErrorType } from "../src/core/ErrorType.js";
import { ExceptionCode } from "../src/core/ExceptionCode.js";
import { t } from "../src/data/descriptors.js";
import { Tensor } from "../src/data/Tensor.js";
import { EpPacketRequest } from "../src/net/packets/EpPacketRequest.js";
import { EpConnection, type EpConnectionOptions } from "../src/protocol/EpConnection.js";
import type { LeaseHost } from "../src/protocol/EpConnectionLeases.js";
import type { EpResource } from "../src/protocol/EpResource.js";
import { TensorLease } from "../src/protocol/index.js";
import { Warehouse } from "../src/resource/Warehouse.js";

/** A float tensor of `shape` whose element i is i. */
function counting(shape: number[]): Tensor {
  let length = 1;
  for (const size of shape) length *= size;
  return new Tensor(t.f32, shape, Float32Array.from({ length }, (_, i) => i));
}

/** The sum of 0 .. n-1. */
const triangle = (n: number): number => (n * (n - 1)) / 2;

function sum(tensor: Tensor): number {
  let total = 0;
  for (const value of tensor.data as Float32Array) total += value;
  return total;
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

/** Counts the lease reads a connection sends. */
function countReads(connection: EpConnection): { reads: number } {
  const host = (connection.leases as unknown as { host: LeaseHost }).host;
  const sendRequest = host.sendRequest.bind(host);
  const counter = { reads: 0 };
  (host as { sendRequest: LeaseHost["sendRequest"] }).sendRequest = (action, value) => {
    if (action === EpPacketRequest.GetLeaseRegion) counter.reads++;
    return sendRequest(action, value);
  };
  return counter;
}

/**
 * Tensors above the limits as arguments and return values between the TypeScript client and the
 * real C# node (docs/tensor-arguments.md). The node's `LeaseProbe` (interop/LeaseProbe.cs) keeps
 * the default limits; the client lowers its own to lease what it sends, or its allocation limit to
 * have the node lease what it returns.
 */
describe("cross-language leased calls: TS client ↔ C# Esiur server", () => {
  const configuredPort = process.env.ESIUR_INTEROP_PORT;
  const endpoint = configuredPort == null ? "ws://127.0.0.1" : `ws://127.0.0.1:${configuredPort}`;

  async function attach(
    settings: { allocation?: number; options?: EpConnectionOptions } = {},
  ): Promise<{ client: EpConnection; probe: EpResource; index: (name: string) => number }> {
    const warehouse = new Warehouse();
    if (settings.allocation) warehouse.configuration.parser.maximumAllocationSize = settings.allocation;
    const client = await EpConnection.connect(endpoint, warehouse, settings.options);
    const probe = await client.get("sys/lease");
    const index = (name: string): number => {
      const fn = probe.typeDef.getFunctionByName(name);
      if (!fn) throw new Error(`The C# node has no function ${name}.`);
      return fn.index;
    };
    return { client, probe, index };
  }

  it("leases an 8 MiB argument to the C# node at the default limits, which reads it", async () => {
    const { client, probe, index } = await attach();
    try {
      const x = counting([2048, 1024]);
      expect(await probe.invoke(index("Total"), [x])).toBe(triangle(2048 * 1024));
      expect(client.leases.ownedCount).toBe(0);
    } finally {
      client.close();
    }
  }, 30_000);

  it("loads a 16 MiB result the C# node leases at the default limits", async () => {
    const { client, probe, index } = await attach();
    try {
      const reads = countReads(client);
      const result = (await probe.invoke(index("Ramp"), [4096, 1024])) as Tensor;
      expect([...result.shape]).toEqual([4096, 1024]);
      expect(sum(result)).toBe(triangle(4096 * 1024));
      expect(reads.reads).toBeGreaterThanOrEqual(4);
      expect(client.leases.heldCount).toBe(0);
    } finally {
      client.close();
    }
  }, 30_000);

  it("gives a TensorLease parameter of the C# node a handle, which reads one region", async () => {
    const { client, probe, index } = await attach({ options: { inlineTensorLimit: 1024 } });
    try {
      // Rows 1, columns 1 and 2 of a 64 x 64 count: 65 + 66.
      expect(await probe.invoke(index("Corner"), [counting([64, 64])])).toBe(131);
      await waitFor(() => client.leases.ownedCount === 0, "the node to end its handle");
    } finally {
      client.close();
    }
  });

  it("gives a TensorLease parameter of the C# node an inline argument, which it reads as one", async () => {
    const { client, probe, index } = await attach();
    try {
      // 16 KiB, below every limit: sent inline, though the parameter is a lease.
      expect(await probe.invoke(index("Corner"), [counting([64, 64])])).toBe(131);
      expect(client.leases.ownedCount).toBe(0);
    } finally {
      client.close();
    }
  });

  it("has the C# node read three arguments of one type in a row, inline, leased and as arrays", async () => {
    for (const inlineTensorLimit of [0, 1024]) {
      const { client, probe, index } = await attach({ options: { inlineTensorLimit } });
      try {
        const a = counting([32, 64]);
        expect(await probe.invoke(index("Three"), [a, a, a])).toBe(1_001_001 * triangle(32 * 64));
        await waitFor(() => client.leases.ownedCount === 0, "the node to end its handles");
      } finally {
        client.close();
      }
    }

    const { client, probe, index } = await attach();
    try {
      expect(await probe.invoke(index("Lengths"), [[1, 2], [3], [4, 5, 6]])).toBe(2 + 10 + 300);
    } finally {
      client.close();
    }
  });

  it("takes a leased result as a handle and returns it to the C# node, which reads nothing", async () => {
    const { client, probe, index } = await attach({ allocation: 8 * 1024 });
    try {
      const handle = (await probe.invokeLeased(index("Ramp"), [64, 64])) as TensorLease;
      expect(handle).toBeInstanceOf(TensorLease);
      const corner = await handle.getRegion([1, 1], [1, 2]);
      expect(Array.from(corner.data as Float32Array)).toEqual([65, 66]);

      const reads = countReads(client);
      expect(await probe.invoke(index("Total"), [handle])).toBe(triangle(64 * 64));
      expect(reads.reads).toBe(0);
      expect(handle.isLoaded).toBe(false);
      handle.release();
    } finally {
      client.close();
    }
  });

  it("is refused an argument above the declared maximum before the C# node reads it", async () => {
    const { client, probe, index } = await attach({ options: { inlineTensorLimit: 1024 } });
    try {
      const calls = (await probe.invoke(index("Calls"), [])) as number;
      const refused = await failure(probe.invoke(index("Bounded"), [counting([32, 32])]));
      expect(refused).toMatchObject({ type: ErrorType.Management, code: ExceptionCode.ParserLimitExceeded });
      expect(refused.message).toContain("is declared at most 1024 bytes and cannot hold Tensor<Float32>[32,32] (4096 bytes).");
      expect(await probe.invoke(index("Calls"), [])).toBe(calls);
      await waitFor(() => client.leases.ownedCount === 0, "the refused lease to end");
    } finally {
      client.close();
    }
  });
});
