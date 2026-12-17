import { describe, expect, it } from "vitest";
import { AsyncException } from "../src/core/AsyncException.js";
import type { AsyncStreamReply } from "../src/core/AsyncStreamReply.js";
import { ErrorType } from "../src/core/ErrorType.js";
import { ExceptionCode } from "../src/core/ExceptionCode.js";
import type { AsyncReply } from "../src/core/AsyncReply.js";
import { t } from "../src/data/descriptors.js";
import { Tensor } from "../src/data/Tensor.js";
import { StreamMode } from "../src/data/types/StreamMode.js";
import { EpPacketRequest } from "../src/net/packets/EpPacketRequest.js";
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

  it("streams when it is called by name", async () => {
    const { client, probe, call, count } = await attach();
    try {
      const ended = await call("Ended");
      const byName = [
        () => (probe as unknown as { Ticks(): AsyncStreamReply<number> }).Ticks(),
        () => probe.call<number>("Ticks") as AsyncStreamReply<number>,
        () => probe.callWith<number>("Ticks", []) as AsyncStreamReply<number>,
      ];
      for (const ticks of byName) {
        const items: number[] = [];
        for await (const item of ticks()) {
          items.push(Number(item));
          if (items.length === 3) break;
        }
        expect(items).toEqual([1, 2, 3]);
      }
      await count("Ended", ended + byName.length);

      const items: number[] = [];
      const reading = (async () => {
        const stream = probe.callWith<number>("Ticks", [], { deadline: 1000 }) as AsyncStreamReply<number>;
        for await (const item of stream) items.push(Number(item));
      })();
      expect(await failure(reading)).toMatchObject(exceeded(1000));
      expect(items.length).toBeGreaterThan(0);
      expect(items).toEqual(items.map((_, i) => i + 1));
      await count("Ended", ended + byName.length + 1);
    } finally {
      client.close();
    }
  });

  // docs/call-deadline.md, "Cancel": whatever the node answers, the call's reply or the
  // TerminateExecution's (NotAllowed from a node that cancels only streams), the caller has given
  // up and ignores both.
  it("cancels a call at the caller against a node that may not cancel it, harmlessly", async () => {
    const { client, probe, index, call, count } = await attach();
    try {
      const started = await call("Started");
      const controller = new AbortController();
      const reply = probe.invoke(index("Slow"), [1500], { signal: controller.signal });
      await count("Started", started + 1);
      const since = performance.now();
      controller.abort();
      expect(await failure(reply)).toMatchObject({
        type: ErrorType.Management,
        code: ExceptionCode.Cancelled,
        message: "The call was cancelled.",
      });
      expect(performance.now() - since).toBeLessThan(100);
      // The late reply, and the answer to the TerminateExecution, change nothing.
      await new Promise((resolve) => setTimeout(resolve, 1800));
      expect(client.isConnected).toBe(true);
      expect(await call("Slow", [10])).toBe(10);
    } finally {
      client.close();
    }
  });

  const cancelled = {
    type: ErrorType.Management,
    code: ExceptionCode.Cancelled,
    message: "The call was cancelled.",
  };

  /** The answers to the `TerminateExecution` requests a client sends. */
  function watchTerminations(client: EpConnection): AsyncReply[] {
    const answers: AsyncReply[] = [];
    const sendRequest = client.sendRequest.bind(client);
    client.sendRequest = ((action: EpPacketRequest, ...args: unknown[]) => {
      const reply = sendRequest(action, ...args);
      if (action === EpPacketRequest.TerminateExecution) answers.push(reply);
      return reply;
    }) as typeof client.sendRequest;
    return answers;
  }

  /** Makes a client hold back its answers to lease reads, until `unsent` is 0. */
  function holdReads(connection: EpConnection): { unsent: number } {
    EpConnection.StaleFlushPollMs = 10;
    connection.stateDeliveryBound = 1024;
    const state = { unsent: 10_000 };
    const socket = (connection as unknown as { socket: object }).socket;
    Object.defineProperty(socket, "bufferedAmount", { get: () => state.unsent, configurable: true });
    return state;
  }

  // docs/call-deadline.md, "Cancel": the C# node ends the call it is sent TerminateExecution for,
  // with no deadline, as at a deadline: the function is told, and the request is answered.
  it("is cancelled by the C# node, which tells the running function", async () => {
    const { client, probe, index, call, count } = await attach();
    try {
      const terminations = watchTerminations(client);
      const [started, before] = [await call("Started"), await call("Cancelled")];
      const controller = new AbortController();
      const reply = probe.invoke(index("Slow"), [30_000], { signal: controller.signal });
      await count("Started", started + 1);
      const since = performance.now();
      controller.abort();
      expect(await failure(reply)).toMatchObject(cancelled);
      expect(performance.now() - since).toBeLessThan(100);
      expect(terminations).toHaveLength(1);
      // The node accepts the request, and tells the function long before its 30 s.
      expect(await terminations[0]).toBeUndefined();
      await count("Cancelled", before + 1);
      expect(performance.now() - since).toBeLessThan(5000);
      expect(client.isConnected).toBe(true);
      expect(await call("Slow", [10])).toBe(10);
    } finally {
      client.close();
    }
  });

  it("is cancelled by the C# node while it loads leased arguments, which then never runs", async () => {
    const client = await EpConnection.connect(endpoint, new Warehouse(), { inlineTensorLimit: 1024 });
    const staleFlushPollMs = EpConnection.StaleFlushPollMs;
    try {
      const probe = (await client.get("sys/cancelled-lease")) as EpResource;
      const index = (name: string): number => probe.typeDef.getFunctionByName(name)!.index;
      const calls = async (): Promise<number> => Number(await probe.invoke(index("Calls"), []));
      const before = await calls();
      const terminations = watchTerminations(client);
      const held = holdReads(client);
      const controller = new AbortController();
      const reply = probe.invoke(index("Total"), [Tensor.zeros(t.f32, [64, 64])], { signal: controller.signal });
      await expect.poll(() => client.leases.waitingReads, { timeout: 5000 }).toBeGreaterThan(0);
      controller.abort();
      expect(await failure(reply)).toMatchObject(cancelled);
      expect(client.leases.ownedCount).toBe(0);
      // The caller ends its argument leases before it sends TerminateExecution, so the node may
      // have answered the call TransferFailed first, and the request NotAllowed: either way the
      // load stops, the caller ignores both answers, and the function never runs.
      expect(terminations).toHaveLength(1);
      const answer = await terminations[0].then(
        () => ExceptionCode.Cancelled,
        (error: AsyncException) => error.code,
      );
      expect([ExceptionCode.Cancelled, ExceptionCode.NotAllowed]).toContain(answer);
      held.unsent = 0;
      await new Promise((resolve) => setTimeout(resolve, 300));
      expect(client.isConnected).toBe(true);
      expect(await calls()).toBe(before);
    } finally {
      EpConnection.StaleFlushPollMs = staleFlushPollMs;
      client.close();
    }
  });
});
