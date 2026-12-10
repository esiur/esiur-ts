import { afterAll, describe, expect, it } from "vitest";
import type { AsyncException } from "../src/core/AsyncException.js";
import { ErrorType } from "../src/core/ErrorType.js";
import { ExceptionCode } from "../src/core/ExceptionCode.js";
import { t } from "../src/data/descriptors.js";
import { Tensor } from "../src/data/Tensor.js";
import { EpConnection, type EpCallOptions } from "../src/protocol/EpConnection.js";
import type { EpResource } from "../src/protocol/EpResource.js";
import { Warehouse } from "../src/resource/Warehouse.js";

/**
 * A model served behind a batcher on the real C# node (docs/serving.md), seen from a TypeScript
 * client: `sys/serving` (interop/ServingProbe.cs, which says what its functions do) and its
 * `ServingStatus` at `sys/serving/status`. The batcher takes 4 rows a batch and lets 2 calls wait,
 * runs one batch at a time and adds no delay. It lives as long as the node, so every test compares
 * counters before and after, and leaves the model released and the queue empty. The tests share
 * one connection: the node limits the connections a peer may open a minute, and the whole interop
 * run comes from one address.
 */
describe("cross-language serving: TS client ↔ C# Esiur server", () => {
  const configuredPort = process.env.ESIUR_INTEROP_PORT;
  const endpoint = configuredPort == null ? "ws://127.0.0.1" : `ws://127.0.0.1:${configuredPort}`;

  const statusMembers: [string, string][] = [
    ["queueDepth", "Int32"],
    ["queueLimit", "Int32"],
    ["running", "Int32"],
    ["completed", "UInt64"],
    ["failed", "UInt64"],
    ["refused", "UInt64"],
    ["cancelled", "UInt64"],
    ["latencyP50", "Float64"],
    ["latencyP95", "Float64"],
    ["latencyP99", "Float64"],
    ["batchSize", "Float64"],
  ];

  async function attach() {
    const client = await EpConnection.connect(endpoint, new Warehouse());
    const probe = (await client.get("sys/serving")) as EpResource;
    const status = (await client.get("sys/serving/status")) as EpResource;
    const index = (name: string): number => {
      const fn = probe.typeDef.getFunctionByName(name);
      if (!fn) throw new Error(`The C# node has no function ${name}.`);
      return fn.index;
    };
    const call = (name: string, args: unknown[] = [], options: EpCallOptions = {}): Promise<unknown> =>
      Promise.resolve(probe.invoke(index(name), args, options));
    const started = async (): Promise<number> => Number(await call("Started"));
    /** A status property, as this client's copy has it now. */
    const read = (name: string): number => {
      const property = status.typeDef.getPropertyByName(name);
      if (!property) throw new Error(`The status has no property ${name}.`);
      return Number(status.getVisibleProperty(property.index));
    };
    /** Resolves once the property passes `test`, told by its changes rather than by polling. */
    const until = (name: string, test: (value: number) => boolean, timeout = 5000): Promise<number> =>
      new Promise((resolve, reject) => {
        const listener = (): void => check();
        const timer = setTimeout(() => {
          status.off(`:${name}`, listener);
          reject(new Error(`The status' ${name} stayed ${read(name)}.`));
        }, timeout);
        function check(): void {
          const value = read(name);
          if (!test(value)) return;
          clearTimeout(timer);
          status.off(`:${name}`, listener);
          resolve(value);
        }
        status.on(`:${name}`, listener);
        check();
      });
    /** Lets the model go, and waits until nothing waits or runs. */
    const drain = async (): Promise<void> => {
      await call("Release");
      await until("queueDepth", (value) => value === 0);
      await until("running", (value) => value === 0);
    };
    return { client, probe, status, call, started, read, until, drain };
  }

  let shared: ReturnType<typeof attach> | undefined;
  /** The connection the tests share. */
  const attached = (): ReturnType<typeof attach> => (shared ??= attach());
  afterAll(async () => {
    if (shared) (await shared).client.close();
  });

  /** `count` rows of four, every element `value`: each row sums to `4 * value`. */
  const rows = (count: number, value: number): Tensor =>
    new Tensor(t.f32, [count, 4], new Float32Array(count * 4).fill(value));

  /** The rows of a result, `[sum, rows of the batch]` each. */
  const answer = (value: unknown): number[][] => {
    const tensor = value as Tensor;
    expect(tensor).toBeInstanceOf(Tensor);
    expect(tensor.shape[1]).toBe(2);
    return Array.from({ length: tensor.shape[0] }, (_, row) => [
      Number(tensor.data[row * 2]),
      Number(tensor.data[row * 2 + 1]),
    ]);
  };

  const failure = async (promise: Promise<unknown>): Promise<AsyncException> => {
    try {
      await promise;
    } catch (error) {
      return error as AsyncException;
    }
    throw new Error("Expected a failure.");
  };

  const busy = {
    type: ErrorType.Exception,
    code: ExceptionCode.Busy,
    message: "The queue is full: 2 calls are waiting.",
  };

  it("has the code Busy as 52", () => {
    expect(ExceptionCode.Busy).toBe(52);
    expect(ExceptionCode[52]).toBe("Busy");
  });

  it("attaches the status, whose properties are read-only", async () => {
    const { status, read } = await attached();
    expect(status.typeDef.className.split(".").pop()).toBe("ServingStatus");
    const properties = status.typeDef.properties.map((p) => [p.name, p.valueType?.toString(), p.readOnly]);
    expect(properties).toHaveLength(statusMembers.length);
    expect(properties).toEqual(expect.arrayContaining(statusMembers.map(([name, type]) => [name, type, true])));
    expect(read("queueLimit")).toBe(2);
    for (const [name] of statusMembers) expect(Number.isFinite(read(name))).toBe(true);
  });

  it("runs calls that wait together as one batch", async () => {
    const { call, started, read, until, drain } = await attached();
    try {
      const [before, completed] = [await started(), read("completed")];
      await call("Hold", [10_000]);
      const first = call("Classify", [rows(1, 1)]);
      // The model was free: the first call runs alone, and is held.
      await expect.poll(started, { timeout: 5000 }).toBe(before + 1);
      const second = call("Classify", [rows(1, 2)]);
      const third = call("Classify", [rows(2, 3)]);
      await until("queueDepth", (value) => value === 2);
      await call("Release");
      expect(answer(await first)).toEqual([[4, 1]]);
      // The two that waited ran together: three rows in one batch.
      expect(answer(await second)).toEqual([[8, 3]]);
      expect(answer(await third)).toEqual([
        [12, 3],
        [12, 3],
      ]);
      expect(await started()).toBe(before + 2);
      await until("completed", (value) => value >= completed + 3);
      await until("batchSize", (value) => value > 0);
    } finally {
      await drain();
    }
  });

  it("answers Busy when the queue is full", async () => {
    const { call, started, read, until, drain } = await attached();
    try {
      const [before, refused] = [await started(), read("refused")];
      await call("Hold", [10_000]);
      const running = call("Classify", [rows(1, 1)]);
      await expect.poll(started, { timeout: 5000 }).toBe(before + 1);
      const waiting = [call("Classify", [rows(1, 2)]), call("Classify", [rows(1, 3)])];
      await until("queueDepth", (value) => value === 2);
      expect(await failure(call("Classify", [rows(1, 4)]))).toMatchObject(busy);
      await until("refused", (value) => value === refused + 1);
      await call("Release");
      expect(answer(await running)).toEqual([[4, 1]]);
      expect(answer(await waiting[0])).toEqual([[8, 2]]);
      expect(answer(await waiting[1])).toEqual([[12, 2]]);
      expect(await started()).toBe(before + 2);
    } finally {
      await drain();
    }
  });

  it("lets a call of a higher priority take the place of the newest waiting one of a lower", async () => {
    const { call, started, read, until, drain } = await attached();
    try {
      const [before, refused] = [await started(), read("refused")];
      await call("Hold", [10_000]);
      const running = call("Classify", [rows(1, 1)]);
      await expect.poll(started, { timeout: 5000 }).toBe(before + 1);
      const older = call("ClassifyLow", [rows(1, 2)]);
      const newer = call("ClassifyLow", [rows(1, 3)]);
      await until("queueDepth", (value) => value === 2);
      // A call of the same priority as those waiting is refused itself.
      expect(await failure(call("ClassifyLow", [rows(1, 4)]))).toMatchObject(busy);
      // A call of a higher priority displaces the newest waiting Low one, which is refused.
      const high = call("ClassifyHigh", [rows(1, 5)]);
      expect(await failure(newer)).toMatchObject(busy);
      await until("refused", (value) => value === refused + 2);
      expect(read("queueDepth")).toBe(2);
      await call("Release");
      expect(answer(await running)).toEqual([[4, 1]]);
      expect(answer(await high)).toEqual([[20, 2]]);
      expect(answer(await older)).toEqual([[8, 2]]);
      expect(await started()).toBe(before + 2);
    } finally {
      await drain();
    }
  });

  it("takes a call out of the queue at its deadline, and the model never sees it", async () => {
    const { call, started, read, until, drain } = await attached();
    try {
      const [before, cancelled] = [await started(), read("cancelled")];
      await call("Hold", [10_000]);
      const running = call("Classify", [rows(1, 1)]);
      await expect.poll(started, { timeout: 5000 }).toBe(before + 1);
      const late = call("Classify", [rows(1, 2)], { deadline: 1000 });
      await until("queueDepth", (value) => value === 1);
      expect(await failure(late)).toMatchObject({
        type: ErrorType.Management,
        code: ExceptionCode.DeadlineExceeded,
        message: "The deadline of 1000 ms passed.",
      });
      await until("cancelled", (value) => value === cancelled + 1);
      await until("queueDepth", (value) => value === 0);
      await call("Release");
      expect(answer(await running)).toEqual([[4, 1]]);
      // Nothing was left to run after the first batch.
      expect(await started()).toBe(before + 1);
    } finally {
      await drain();
    }
  });

  it("takes a call out of the queue when its caller cancels it, and the model never sees it", async () => {
    const { call, started, read, until, drain } = await attached();
    try {
      const [before, cancelled] = [await started(), read("cancelled")];
      await call("Hold", [10_000]);
      const running = call("Classify", [rows(1, 1)]);
      await expect.poll(started, { timeout: 5000 }).toBe(before + 1);
      const controller = new AbortController();
      const given = call("Classify", [rows(1, 2)], { signal: controller.signal });
      const kept = call("Classify", [rows(1, 3)]);
      await until("queueDepth", (value) => value === 2);
      controller.abort();
      expect(await failure(given)).toMatchObject({
        type: ErrorType.Management,
        code: ExceptionCode.Cancelled,
        message: "The call was cancelled.",
      });
      await until("cancelled", (value) => value === cancelled + 1);
      await until("queueDepth", (value) => value === 1);
      await call("Release");
      expect(answer(await running)).toEqual([[4, 1]]);
      // The call that was kept ran alone: the cancelled one never reached the model.
      expect(answer(await kept)).toEqual([[12, 1]]);
      expect(await started()).toBe(before + 2);
    } finally {
      await drain();
    }
  });

  it("refuses a write to a status property", async () => {
    // A client's copy is set before the answer and kept after a refusal, so the write is sent by
    // a connection of its own, and the node's value read by the shared one.
    const writer = await attach();
    try {
      const index = writer.status.typeDef.getPropertyByName("queueLimit")!.index;
      const refusal = await failure(Promise.resolve(writer.status.setResourceProperty(index, 5)));
      // The C# node answers SetPropertyDenied (an Execution error with no message).
      expect(refusal.type).toBe(ErrorType.Exception);
      expect([ExceptionCode.SetPropertyDenied, ExceptionCode.ReadOnlyProperty]).toContain(refusal.code);
    } finally {
      writer.client.close();
    }
    const { call, read } = await attached();
    // A call answered after the write: the node had time to tell of a change, had there been one.
    await call("Started");
    expect(read("queueLimit")).toBe(2);
  });
});
