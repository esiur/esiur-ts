import { createHash } from "node:crypto";
import { appendFileSync, createWriteStream, openAsBlob, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import type { AsyncException } from "../src/core/AsyncException.js";
import { ExceptionCode } from "../src/core/ExceptionCode.js";
import { RaggedTensor } from "../src/data/RaggedTensor.js";
import { Tensor } from "../src/data/Tensor.js";
import { TensorSource } from "../src/data/TensorSource.js";
import { TruIdentifier } from "../src/data/TruIdentifier.js";
import { EpPacketReply } from "../src/net/packets/EpPacketReply.js";
import { EpConnection } from "../src/protocol/EpConnection.js";
import type { EpResource } from "../src/protocol/EpResource.js";
import { TensorLease } from "../src/protocol/index.js";
import { Warehouse } from "../src/resource/Warehouse.js";

const MiB = 1024 * 1024;
/** The node's `[MaximumBytes]` on `Upload` (interop/FileProbe.cs). */
const MAXIMUM_UPLOAD = 50 * MiB;

/** Byte i of the node's `Bytes(length)`. */
const patternByte = (i: number): number => (i ^ (i >> 8) ^ (i >> 16)) & 0xff;

function pattern(length: number, from = 0): Uint8Array {
  const bytes = new Uint8Array(length);
  for (let i = 0; i < length; i++) bytes[i] = patternByte(from + i);
  return bytes;
}

/** Pseudo-random bytes, so a shifted or repeated region changes the hash. */
function noise(length: number, seed = 1): Uint8Array<ArrayBuffer> {
  const bytes = new Uint8Array(length);
  let x = seed >>> 0 || 1;
  for (let i = 0; i < length; i++) {
    x ^= x << 13;
    x ^= x >>> 17;
    x ^= x << 5;
    bytes[i] = x & 0xff;
  }
  return bytes;
}

/** Timings go to the file ESIUR_FILE_TIMINGS names, when set: vitest keeps the console quiet here. */
function report(line: string): void {
  const file = process.env.ESIUR_FILE_TIMINGS;
  if (file) appendFileSync(file, `${line}\n`);
}

const sha256 = (...parts: Uint8Array[]): string => {
  const hash = createHash("sha256");
  for (const part of parts) hash.update(part);
  return hash.digest("hex");
};

async function failure(reply: PromiseLike<unknown>): Promise<AsyncException> {
  try {
    await reply;
  } catch (error) {
    return error as AsyncException;
  }
  throw new Error("The request did not fail.");
}

function waitFor(predicate: () => boolean | Promise<boolean>, what: string, timeoutMs = 10_000): Promise<void> {
  return new Promise((resolve, reject) => {
    const started = Date.now();
    const tick = async (): Promise<void> => {
      if (await predicate()) return resolve();
      if (Date.now() - started > timeoutMs) return reject(new Error(`Timed out waiting for ${what}.`));
      setTimeout(() => void tick(), 10);
    };
    void tick();
  });
}

/** Counts the lease reads this side answers, as an owner. */
function countServed(connection: EpConnection): { served: number; onServed?: () => void } {
  const counter: { served: number; onServed?: () => void } = { served: 0 };
  const sendReply = connection.sendReply.bind(connection);
  connection.sendReply = ((action: EpPacketReply, callbackId: number, ...values: unknown[]) => {
    if (action === EpPacketReply.Completed && values[1] instanceof Tensor) {
      counter.served++;
      counter.onServed?.();
    }
    return sendReply(action, callbackId, ...values);
  }) as typeof connection.sendReply;
  return counter;
}

/** What the connection registers as its own leases: the sources, as they are leased. */
function watchLeased(connection: EpConnection): Array<Tensor | RaggedTensor | TensorLease> {
  const sources: Array<Tensor | RaggedTensor | TensorLease> = [];
  const leases = connection.leases;
  const register = leases.registerOwnedLeases.bind(leases);
  leases.registerOwnedLeases = (given, ownership, options) => {
    sources.push(...given);
    return register(given, ownership, options);
  };
  return sources;
}

/**
 * Files as leased `UInt8` tensors against the C# node (esiur-dotnet docs/file-transfer.md), with
 * what both libraries have today: an argument read by a `TensorLease<byte>` parameter, and a
 * leased result. The node's `FileProbe` (interop/FileProbe.cs) writes uploads to temp files and
 * removes them.
 */
describe("files: TS client ↔ C# Esiur server", () => {
  const configuredPort = process.env.ESIUR_INTEROP_PORT;
  const endpoint = configuredPort == null ? "ws://127.0.0.1" : `ws://127.0.0.1:${configuredPort}`;

  const cleanup: Array<() => unknown> = [];
  afterEach(async () => {
    for (const fn of cleanup.splice(0).reverse()) await fn();
  });

  async function attach(): Promise<{ client: EpConnection; probe: EpResource; call: (name: string, ...args: unknown[]) => Promise<unknown> }> {
    const client = await EpConnection.connect(endpoint, new Warehouse());
    cleanup.push(() => client.close());
    const probe = await client.get("sys/file");
    const call = async (name: string, ...args: unknown[]): Promise<unknown> => {
      const fn = probe.typeDef.getFunctionByName(name);
      if (!fn) throw new Error(`The C# node has no function ${name}.`);
      return await probe.invoke(fn.index, args);
    };
    return { client, probe, call };
  }

  const indexOf = (probe: EpResource, name: string): number => probe.typeDef.getFunctionByName(name)!.index;
  const call = async (probe: EpResource, name: string, ...args: unknown[]): Promise<unknown> =>
    await probe.invoke(indexOf(probe, name), args);

  describe("today's path: an in-memory argument and result", () => {
    it("sends a 50 MiB Uint8Array to a TensorLease<byte> parameter, which arrives intact", async () => {
      const { client, call } = await attach();
      const served = countServed(client);
      const leased = watchLeased(client);
      const bytes = noise(MAXIMUM_UPLOAD, 7);

      const started = Date.now();
      expect(await call("Upload", "array.bin", bytes)).toBe(`${bytes.length}:${sha256(bytes)}`);
      const seconds = (Date.now() - started) / 1000;
      report(`50 MiB Uint8Array upload: ${seconds.toFixed(2)} s, ${(50 / seconds).toFixed(1)} MiB/s`);

      // The Uint8Array became a rank-1 UInt8 tensor, wrapped without a copy, and was leased.
      expect(leased).toHaveLength(1);
      const tensor = leased[0] as Tensor;
      expect(tensor).toBeInstanceOf(Tensor);
      expect(tensor.element).toBe(TruIdentifier.UInt8);
      expect([...tensor.shape]).toEqual([MAXIMUM_UPLOAD]);
      expect(tensor.data).toBe(bytes);
      expect(served.served).toBe(50);
      expect(client.leases.ownedCount).toBe(0);
      expect(await call("FilesLeft")).toBe(0);
    }, 60_000);

    it("sends a 50 MiB UInt8 tensor the same way", async () => {
      const { client, call } = await attach();
      const leased = watchLeased(client);
      const bytes = noise(MAXIMUM_UPLOAD, 9);
      const tensor = new Tensor(TruIdentifier.UInt8, [bytes.length], bytes);
      expect(await call("Upload", "tensor.bin", tensor)).toBe(`${bytes.length}:${sha256(bytes)}`);
      expect(leased).toEqual([tensor]);
      expect(client.leases.ownedCount).toBe(0);
    }, 60_000);

    it("turns a plain array of numbers into a UInt8 tensor head, not a list", async () => {
      const { client, call } = await attach();
      const leased = watchLeased(client);
      const bytes = noise(5 * MiB, 11); // above the node's 4 MiB allocation limit
      expect(await call("Upload", "numbers.bin", Array.from(bytes))).toBe(`${bytes.length}:${sha256(bytes)}`);
      expect(leased).toHaveLength(1);
      const tensor = leased[0] as Tensor;
      expect(tensor.element).toBe(TruIdentifier.UInt8);
      expect([...tensor.shape]).toEqual([bytes.length]);
      expect(client.leases.ownedCount).toBe(0);
    }, 60_000);

    it("sends a small array inline as a UInt8 tensor, which the handle reads as one", async () => {
      const { client, call } = await attach();
      const leased = watchLeased(client);
      const bytes = noise(1000, 13);
      expect(await call("Upload", "small.bin", bytes)).toBe(`1000:${sha256(bytes)}`);
      expect(await call("Upload", "small.bin", Array.from(bytes))).toBe(`1000:${sha256(bytes)}`);
      expect(leased).toHaveLength(0);
    });

    it("is refused one byte over the node's maximum before any region is served", async () => {
      const { client, call } = await attach();
      const served = countServed(client);
      const before = (await call("Started")) as number;
      const error = await failure(call("Upload", "large.bin", new Uint8Array(MAXIMUM_UPLOAD + 1)));
      expect(error.code).toBe(ExceptionCode.ParserLimitExceeded);
      expect(served.served).toBe(0);
      expect(await call("Started")).toBe(before);
      expect(client.leases.ownedCount).toBe(0);
    }, 30_000);

    it("gives up half way: the node's reads fail, it removes its file, and no lease is left", async () => {
      const { client, probe, call } = await attach();
      const served = countServed(client);
      const abort = new AbortController();
      served.onServed = () => {
        if (served.served === 25) abort.abort();
      };
      const upload = probe.invoke(indexOf(probe, "Upload"), ["half.bin", noise(MAXIMUM_UPLOAD, 3)], { signal: abort.signal });
      expect((await failure(upload)).code).toBe(ExceptionCode.Cancelled);
      expect(client.leases.ownedCount).toBe(0);
      await waitFor(async () => String(await call("LastOutcome")).startsWith("failed:"), "the node to give up");
      expect(await call("LastOutcome")).toBe(`failed:${ExceptionCode[ExceptionCode.TransferFailed]}`);
      expect(await call("FilesLeft")).toBe(0);
      expect(served.served).toBeLessThan(50);
    }, 60_000);

    it("reads a 50 MiB leased result through invokeLeased, whole and in part", async () => {
      const { client, probe } = await attach();
      const handle = (await probe.invokeLeased(indexOf(probe, "Bytes"), [MAXIMUM_UPLOAD])) as TensorLease;
      expect(handle).toBeInstanceOf(TensorLease);
      expect(handle.head.toString()).toBe(`Tensor<UInt8>[${MAXIMUM_UPLOAD}]`);
      expect(client.leases.heldCount).toBe(1);

      const part = await handle.getRegion([30 * MiB + 5], [1000]);
      expect(part.data).toEqual(pattern(1000, 30 * MiB + 5));

      let last = 0;
      const started = Date.now();
      const whole = await handle.load({ onProgress: (done) => (last = done) });
      const seconds = (Date.now() - started) / 1000;
      report(`50 MiB leased result load: ${seconds.toFixed(2)} s, ${(50 / seconds).toFixed(1)} MiB/s`);
      expect(last).toBe(MAXIMUM_UPLOAD);
      expect(sha256(whole.data as Uint8Array)).toBe(sha256(pattern(MAXIMUM_UPLOAD)));
      handle.release();
      expect(client.leases.heldCount).toBe(0);
    }, 60_000);
  });

  describe("Blob sources: read on demand", () => {
    /** Writes `length` bytes of noise to a temp file, 1 MiB at a time, and gives its path and hash. */
    async function noiseFile(length: number, seed: number): Promise<{ path: string; hash: string }> {
      const path = join(tmpdir(), `esiur-file-transfer-${process.pid}-${seed}.bin`);
      cleanup.push(() => rmSync(path, { force: true }));
      const hash = createHash("sha256");
      const out = createWriteStream(path);
      const all = noise(length, seed);
      for (let offset = 0; offset < length; offset += MiB) {
        const part = all.subarray(offset, Math.min(length, offset + MiB));
        hash.update(part);
        if (!out.write(part)) await new Promise((resolve) => out.once("drain", resolve));
      }
      await new Promise<void>((resolve, reject) => out.end((error?: Error | null) => (error ? reject(error) : resolve())));
      return { path, hash: hash.digest("hex") };
    }

    it("uploads a 50 MiB file-backed Blob without the page holding the file", async () => {
      const { client, probe } = await attach();
      const { path, hash } = await noiseFile(MAXIMUM_UPLOAD, 21);
      const blob = await openAsBlob(path);

      const base = process.memoryUsage();
      let peakBuffers = 0;
      let peakRss = 0;
      const sampler = setInterval(() => {
        const now = process.memoryUsage();
        peakBuffers = Math.max(peakBuffers, now.arrayBuffers - base.arrayBuffers);
        peakRss = Math.max(peakRss, now.rss - base.rss);
      }, 5);
      const progress: Array<[number, number]> = [];
      const started = Date.now();
      try {
        const result = await probe.invoke(indexOf(probe, "Upload"), ["file.bin", blob], {
          onLeaseProgress: (done, total) => progress.push([done, total]),
        });
        expect(result).toBe(`${MAXIMUM_UPLOAD}:${hash}`);
      } finally {
        clearInterval(sampler);
      }
      const seconds = (Date.now() - started) / 1000;
      report(
        `50 MiB file-backed Blob upload: ${seconds.toFixed(2)} s, ${(50 / seconds).toFixed(1)} MiB/s; ` +
          `peak arrayBuffers +${(peakBuffers / MiB).toFixed(1)} MiB, peak rss +${(peakRss / MiB).toFixed(1)} MiB`,
      );
      // At most a few chunks are in memory at once, never the file.
      expect(peakBuffers).toBeLessThan(16 * MiB);
      expect(progress.at(-1)).toEqual([MAXIMUM_UPLOAD, MAXIMUM_UPLOAD]);
      expect(client.leases.ownedCount).toBe(0);
      expect(await call(probe, "FilesLeft")).toBe(0);
    }, 120_000);

    it("refuses a Blob one byte over the node's maximum before any region is served", async () => {
      const { client, probe } = await attach();
      const served = countServed(client);
      const error = await failure(
        probe.invoke(indexOf(probe, "Upload"), ["large.bin", TensorSource.fromBlob(new Blob([new Uint8Array(MAXIMUM_UPLOAD + 1)]))]),
      );
      expect(error.code).toBe(ExceptionCode.ParserLimitExceeded);
      expect(served.served).toBe(0);
      expect(client.leases.ownedCount).toBe(0);
    }, 30_000);

    it("runs two uploads at once, each with its own progress, and answers a small call meanwhile", async () => {
      const { client, probe } = await attach();
      const a = noise(20 * MiB, 31);
      const b = noise(12 * MiB, 32);
      const seen = { a: [] as number[], b: [] as number[] };
      const upload = (name: "a" | "b", bytes: Uint8Array) =>
        probe.invoke(indexOf(probe, "Upload"), [name, new Blob([bytes])], {
          onLeaseProgress: (done, total) => seen[name].push(total === bytes.length ? done : -1),
        });
      const both = Promise.all([upload("a", a), upload("b", b)]);
      await waitFor(() => seen.a.length > 0, "the first region");
      const asked = Date.now();
      await call(probe, "Started");
      const smallCallMs = Date.now() - asked;
      report(`a small call during two uploads was answered in ${smallCallMs} ms`);
      expect(await both).toEqual([`${a.length}:${sha256(a)}`, `${b.length}:${sha256(b)}`]);
      expect(seen.a.at(-1)).toBe(a.length);
      expect(seen.b.at(-1)).toBe(b.length);
      expect([...seen.a, ...seen.b]).not.toContain(-1);
      expect(smallCallMs).toBeLessThan(5_000);
      expect(client.leases.ownedCount).toBe(0);
    }, 60_000);

    it("gives up a Blob upload half way and leaves no lease and no file", async () => {
      const { client, probe } = await attach();
      const served = countServed(client);
      const abort = new AbortController();
      served.onServed = () => {
        if (served.served === 10) abort.abort();
      };
      const reply = probe.invoke(indexOf(probe, "Upload"), ["half.bin", new Blob([noise(20 * MiB, 41)])], { signal: abort.signal });
      expect((await failure(reply)).code).toBe(ExceptionCode.Cancelled);
      expect(client.leases.ownedCount).toBe(0);
      await waitFor(async () => String(await call(probe, "LastOutcome")).startsWith("failed:"), "the node to give up");
      expect(await call(probe, "FilesLeft")).toBe(0);
    }, 60_000);
  });

  describe("downloads into a Blob (in-memory result lease until the node serves files)", () => {
    it("copies a 50 MiB leased result into a Blob and as a stream, releasing the lease", async () => {
      const { client, probe } = await attach();
      const expected = sha256(pattern(MAXIMUM_UPLOAD));

      const handle = (await probe.invokeLeased(indexOf(probe, "Bytes"), [MAXIMUM_UPLOAD])) as TensorLease;
      let last = 0;
      const started = Date.now();
      const blob = await handle.toBlob({ type: "application/octet-stream", onProgress: (done) => (last = done) });
      const seconds = (Date.now() - started) / 1000;
      report(`50 MiB leased result to Blob: ${seconds.toFixed(2)} s, ${(50 / seconds).toFixed(1)} MiB/s`);
      expect(last).toBe(MAXIMUM_UPLOAD);
      expect(blob.size).toBe(MAXIMUM_UPLOAD);
      expect(sha256(new Uint8Array(await blob.arrayBuffer()))).toBe(expected);
      expect(handle.isReleased).toBe(true);
      expect(client.leases.heldCount).toBe(0);

      const again = (await probe.invokeLeased(indexOf(probe, "Bytes"), [MAXIMUM_UPLOAD])) as TensorLease;
      const hash = createHash("sha256");
      let length = 0;
      for await (const part of again.toStream() as unknown as AsyncIterable<Uint8Array>) {
        hash.update(part);
        length += part.length;
      }
      expect(length).toBe(MAXIMUM_UPLOAD);
      expect(hash.digest("hex")).toBe(expected);
      expect(client.leases.heldCount).toBe(0);
    }, 120_000);

    it("leaves no lease when toBlob is aborted half way", async () => {
      const { client, probe } = await attach();
      const handle = (await probe.invokeLeased(indexOf(probe, "Bytes"), [20 * MiB])) as TensorLease;
      const abort = new AbortController();
      const blob = handle.toBlob({ signal: abort.signal, onProgress: (done) => done >= 10 * MiB && abort.abort() });
      expect((await failure(blob)).code).toBe(ExceptionCode.Cancelled);
      expect(client.leases.heldCount).toBe(0);
    }, 60_000);
  });
});
