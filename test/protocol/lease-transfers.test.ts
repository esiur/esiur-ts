import { describe, expect, it } from "vitest";
import type { AsyncException } from "../../src/core/AsyncException.js";
import type { AsyncReply } from "../../src/core/AsyncReply.js";
import { ExceptionCode } from "../../src/core/ExceptionCode.js";
import type { RaggedTensor } from "../../src/data/RaggedTensor.js";
import { Tensor } from "../../src/data/Tensor.js";
import { TensorHead } from "../../src/data/TensorHead.js";
import { TruIdentifier } from "../../src/data/TruIdentifier.js";
import { leaseToBlob, leaseToStream, streamToBlob, type ReadableLease } from "../../src/protocol/LeaseTransfers.js";

/** Byte i is i & 0xff, so any chunk out of place shows. */
const bytesOf = (length: number, from = 0): Uint8Array => Uint8Array.from({ length }, (_, i) => (from + i) & 0xff);

/**
 * A lease whose reads finish in an order the test chooses: each read waits until it is let go.
 */
class FakeLease implements ReadableLease {
  readonly head: TensorHead;
  readonly connection: { chunkBytes: number; leaseReadWindow: number };
  isLoaded = false;
  released = 0;
  inFlight = 0;
  maximumInFlight = 0;
  readonly reads: Array<{ offset: number; size: number; resolve: () => void; reject: (error: unknown) => void; signal?: AbortSignal }> = [];

  constructor(length: number, chunkBytes: number, window: number) {
    this.head = new TensorHead(TruIdentifier.UInt8, [length]);
    this.connection = { chunkBytes, leaseReadWindow: window };
  }

  getRegion(offset: readonly number[], size: readonly number[], signal?: AbortSignal): AsyncReply<Tensor> {
    this.inFlight++;
    this.maximumInFlight = Math.max(this.maximumInFlight, this.inFlight);
    return new Promise<Tensor>((resolve, reject) => {
      const read = {
        offset: offset[0],
        size: size[0],
        signal,
        resolve: () => {
          this.inFlight--;
          resolve(new Tensor(TruIdentifier.UInt8, [size[0]], bytesOf(size[0], offset[0])));
        },
        reject: (error: unknown) => {
          this.inFlight--;
          reject(error);
        },
      };
      this.reads.push(read);
      signal?.addEventListener("abort", () => read.reject(new Error("aborted")), { once: true });
    }) as unknown as AsyncReply<Tensor>;
  }

  load(): AsyncReply<Tensor | RaggedTensor> {
    return Promise.resolve(new Tensor(TruIdentifier.UInt8, [this.head.length], bytesOf(this.head.length))) as unknown as AsyncReply<Tensor | RaggedTensor>;
  }

  release(): void {
    this.released++;
  }

  /** Lets the waiting reads go, last first. */
  finishBackwards(): void {
    for (const read of this.reads.splice(0).reverse()) read.resolve();
  }
}

const tick = (): Promise<void> => new Promise((resolve) => setTimeout(resolve, 0));

async function bytesOfBlob(blob: Blob): Promise<Uint8Array> {
  return new Uint8Array(await blob.arrayBuffer());
}

describe("toBlob", () => {
  it("reads within the window, puts chunks in order when they arrive backwards, and releases", async () => {
    const lease = new FakeLease(1000, 100, 4);
    const progress: number[] = [];
    const blob = leaseToBlob(lease, { type: "application/octet-stream", onProgress: (done) => progress.push(done) });
    for (let round = 0; round < 10 && lease.released === 0; round++) {
      await tick();
      expect(lease.reads.length).toBeLessThanOrEqual(4);
      lease.finishBackwards();
    }
    const result = await blob;
    expect(result.type).toBe("application/octet-stream");
    expect(await bytesOfBlob(result)).toEqual(bytesOf(1000));
    expect(lease.maximumInFlight).toBe(4);
    // Reported in order, a chunk at a time, only once the ones before it are in place.
    expect(progress).toEqual([100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]);
    expect(lease.released).toBe(1);
  });

  it("uses the loaded copy without reading", async () => {
    const lease = new FakeLease(300, 100, 4);
    lease.isLoaded = true;
    expect(await bytesOfBlob(await leaseToBlob(lease))).toEqual(bytesOf(300));
    expect(lease.reads).toHaveLength(0);
    expect(lease.released).toBe(1);
  });

  it("fails as a read fails, stops the others and releases", async () => {
    const lease = new FakeLease(1000, 100, 4);
    const blob = leaseToBlob(lease);
    await tick();
    lease.reads[1].reject(new Error("read failed"));
    await expect(blob).rejects.toThrow("read failed");
    expect(lease.reads.every((read) => read.signal?.aborted)).toBe(true);
    expect(lease.released).toBe(1);
  });

  it("is cancelled by its signal, at once or half way, and releases", async () => {
    const before = new FakeLease(1000, 100, 4);
    const early = new AbortController();
    early.abort();
    expect(((await leaseToBlob(before, { signal: early.signal }).catch((e: unknown) => e)) as AsyncException).code).toBe(
      ExceptionCode.Cancelled,
    );
    expect(before.reads).toHaveLength(0);
    expect(before.released).toBe(1);

    const lease = new FakeLease(1000, 100, 4);
    const abort = new AbortController();
    const blob = leaseToBlob(lease, { signal: abort.signal });
    await tick();
    lease.reads.shift()!.resolve();
    await tick();
    abort.abort();
    expect(((await blob.catch((e: unknown) => e)) as AsyncException).code).toBe(ExceptionCode.Cancelled);
    expect(lease.released).toBe(1);
  });

  it("can keep the lease", async () => {
    const lease = new FakeLease(100, 100, 4);
    lease.isLoaded = true;
    await leaseToBlob(lease, { release: false });
    expect(lease.released).toBe(0);
  });

  it("refuses a ragged lease", async () => {
    const lease = new FakeLease(100, 100, 4);
    Object.defineProperty(lease.head, "ragged", { value: {} });
    await expect(leaseToBlob(lease)).rejects.toThrow("ragged value");
    expect(lease.released).toBe(1);
  });
});

describe("toStream", () => {
  it("reads only as the consumer pulls, at most the window ahead, and releases at the end", async () => {
    const lease = new FakeLease(1000, 100, 3);
    const reader = leaseToStream(lease).getReader();
    await tick();
    expect(lease.reads).toHaveLength(0); // nothing is read before the first pull

    const first = reader.read();
    await tick();
    expect(lease.reads).toHaveLength(3);
    lease.reads.shift()!.resolve();
    expect((await first).value).toEqual(bytesOf(100));
    await tick();
    // The consumer has not pulled again: three reads ahead at most, no more.
    expect(lease.inFlight).toBeLessThanOrEqual(3);
    expect(lease.reads.length + 1).toBeLessThanOrEqual(4);

    const received: Uint8Array[] = [];
    for (;;) {
      const next = reader.read();
      await tick();
      for (const read of lease.reads.splice(0)) read.resolve();
      const { value, done } = await next;
      if (done) break;
      received.push(value);
    }
    expect(received.reduce((total, part) => total + part.length, 0)).toBe(900);
    expect(received[0]).toEqual(bytesOf(100, 100));
    expect(lease.maximumInFlight).toBeLessThanOrEqual(3);
    expect(lease.released).toBe(1);
  });

  it("stops reading and releases when cancelled", async () => {
    const lease = new FakeLease(1000, 100, 2);
    const reader = leaseToStream(lease).getReader();
    const first = reader.read();
    await tick();
    lease.reads.shift()!.resolve();
    await first;
    await reader.cancel();
    expect(lease.released).toBe(1);
    expect(lease.reads.every((read) => read.signal?.aborted)).toBe(true);
  });

  it("errors when a read fails, and releases", async () => {
    const lease = new FakeLease(1000, 100, 2);
    const reader = leaseToStream(lease).getReader();
    const first = reader.read();
    await tick();
    lease.reads[0].reject(new Error("read failed"));
    await expect(first).rejects.toThrow("read failed");
    expect(lease.released).toBe(1);
  });
});

describe("streamToBlob", () => {
  async function* chunks(count: number, log: string[]): AsyncGenerator<unknown> {
    try {
      for (let i = 0; i < count; i++) {
        log.push(`item ${i}`);
        yield i % 2 === 0 ? bytesOf(10, i * 10) : new Tensor(TruIdentifier.UInt8, [10], bytesOf(10, i * 10));
      }
    } finally {
      log.push("ended");
    }
  }

  it("collects byte items in order with progress", async () => {
    const log: string[] = [];
    const progress: Array<[number, number | null]> = [];
    const blob = await streamToBlob(chunks(5, log), { totalBytes: 50, type: "text/plain", onProgress: (d, t) => progress.push([d, t]) });
    expect(await bytesOfBlob(blob)).toEqual(bytesOf(50));
    expect(blob.type).toBe("text/plain");
    expect(progress.map(([done]) => done)).toEqual([10, 20, 30, 40, 50]);
    expect(progress[0][1]).toBe(50);
  });

  it("ends the stream when it is aborted", async () => {
    const log: string[] = [];
    const abort = new AbortController();
    const result = streamToBlob(chunks(100, log), {
      signal: abort.signal,
      onProgress: (done) => {
        if (done === 30) abort.abort();
      },
    });
    expect(((await result.catch((e: unknown) => e)) as AsyncException).code).toBe(ExceptionCode.Cancelled);
    expect(log).toContain("ended");
    expect(log.filter((line) => line.startsWith("item")).length).toBeLessThan(10);
  });

  it("refuses an item that is not bytes, and ends the stream", async () => {
    const log: string[] = [];
    async function* bad(): AsyncGenerator<unknown> {
      try {
        yield "text";
      } finally {
        log.push("ended");
      }
    }
    await expect(streamToBlob(bad())).rejects.toThrow("gives bytes");
    expect(log).toEqual(["ended"]);
  });
});
