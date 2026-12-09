import { describe, expect, it } from "vitest";
import { AsyncException } from "../src/core/AsyncException.js";
import { ErrorType } from "../src/core/ErrorType.js";
import { ExceptionCode } from "../src/core/ExceptionCode.js";
import { StreamMode } from "../src/data/types/StreamMode.js";
import { EpConnection } from "../src/protocol/EpConnection.js";
import type { EpResource } from "../src/protocol/EpResource.js";
import { Warehouse } from "../src/resource/Warehouse.js";

/**
 * Call deadlines between the TypeScript client and the real C# node (docs/call-deadline.md). The
 * node's `DeadlineProbe` (interop/DeadlineProbe.cs, which says what its functions do) counts the
 * calls that ran, those that were cancelled and the streams that ended.
 */
describe("cross-language call deadlines: TS client ↔ C# Esiur server", () => {
  const configuredPort = process.env.ESIUR_INTEROP_PORT;
  const endpoint = configuredPort == null ? "ws://127.0.0.1" : `ws://127.0.0.1:${configuredPort}`;

  async function attach() {
    const client = await EpConnection.connect(endpoint, new Warehouse());
    const probe = (await client.get("sys/deadline")) as EpResource;
    const index = (name: string): number => {
      const fn = probe.typeDef.getFunctionByName(name);
      if (!fn) throw new Error(`The C# node has no function ${name}.`);
      return fn.index;
    };
    const call = async (name: string, args: unknown[] = [], deadline?: number): Promise<number> =>
      Number(await probe.invoke(index(name), args, deadline === undefined ? {} : { deadline }));
    const count = async (name: string, expected: number): Promise<void> => {
      await expect.poll(() => call(name), { timeout: 5000 }).toBe(expected);
    };
    return { client, probe, index, call, count };
  }

  const exceeded = (milliseconds: number): object => ({
    type: ErrorType.Management,
    code: ExceptionCode.DeadlineExceeded,
    message: `The deadline of ${milliseconds} ms passed.`,
  });

  const failure = async (promise: Promise<unknown>): Promise<AsyncException> => {
    try {
      await promise;
    } catch (error) {
      return error as AsyncException;
    }
    throw new Error("Expected a failure.");
  };

  it("cancels a slow function at its deadline", async () => {
    const { client, call, count } = await attach();
    try {
      const [started, cancelled] = [await call("Started"), await call("Cancelled")];
      const since = performance.now();
      expect(await failure(call("Slow", [30_000], 600))).toMatchObject(exceeded(600));
      expect(performance.now() - since).toBeGreaterThanOrEqual(599);
      await count("Started", started + 1);
      await count("Cancelled", cancelled + 1);
    } finally {
      client.close();
    }
  });

  it("answers a call in time, and tells the function what is left", async () => {
    const { client, call } = await attach();
    try {
      const cancelled = await call("Cancelled");
      expect(await call("Slow", [50], 20_000)).toBe(50);
      const left = await call("TimeLeft", [], 60_000);
      expect(left).toBeGreaterThan(0);
      expect(left).toBeLessThanOrEqual(60_000);
      expect(await call("TimeLeft")).toBe(-1);
      expect(await call("Cancelled")).toBe(cancelled);
    } finally {
      client.close();
    }
  });

  it("ends a stream at its deadline", async () => {
    const { client, probe, index, call, count } = await attach();
    try {
      const ended = await call("Ended");
      const stream = client.invokeStreamWith<number>(StreamMode.Pull, probe.instanceId, index("Ticks"), [], {
        deadline: 1000,
      });
      const items: number[] = [];
      const reading = (async () => {
        for await (const item of stream) items.push(Number(item));
      })();
      expect(await failure(reading)).toMatchObject(exceeded(1000));
      expect(items.length).toBeGreaterThan(0);
      expect(items).toEqual(items.map((_, i) => i + 1));
      await count("Ended", ended + 1);
    } finally {
      client.close();
    }
  });
});
