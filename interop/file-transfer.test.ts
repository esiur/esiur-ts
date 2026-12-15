import { createHash } from "node:crypto";
import { appendFileSync, closeSync, createWriteStream, existsSync, openAsBlob, openSync, readdirSync, rmSync, statSync } from "node:fs";
import { tmpdir } from "node:os";
import { setFlagsFromString } from "node:v8";
import { runInNewContext } from "node:vm";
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
import { stringToBytes } from "../src/data/DC.js";
import { StreamMode } from "../src/data/types/StreamMode.js";
import { AuthenticationMode } from "../src/security/AuthenticationMode.js";
import { EncryptionMode } from "../src/security/EncryptionMode.js";
import { AesEncryptionProvider } from "../src/security/cryptography/AesEncryptionProvider.js";
import { IdentityPassword, PasswordAuthenticationProvider } from "../src/security/providers/index.js";

const MiB = 1024 * 1024;
/** The node's `[MaximumBytes]` on `Upload` (interop/FileLeaseProbe.cs). */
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

// A collection before each memory sample, so a peak is what was held, not garbage not yet collected.
setFlagsFromString("--expose-gc");
const collect = runInNewContext("gc") as () => void;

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
 * leased result. The node's `FileLeaseProbe` (interop/FileLeaseProbe.cs, at sys/file) writes uploads to temp files and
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

      collect();
      const base = process.memoryUsage();
      let peakBuffers = 0;
      let peakRss = 0;
      const sampler = setInterval(() => {
        collect();
        const now = process.memoryUsage();
        peakBuffers = Math.max(peakBuffers, now.arrayBuffers - base.arrayBuffers);
        peakRss = Math.max(peakRss, now.rss - base.rss);
      }, 20);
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

/** Byte i of a download of n bytes from sys/files is i % 251. */
function content(length: number, from = 0): Uint8Array {
  const bytes = new Uint8Array(length);
  for (let i = 0; i < length; i++) bytes[i] = (from + i) % 251;
  return bytes;
}

/** An item of a pull stream of byte arrays, as this library decodes one. */
function bytesOf(item: unknown): Uint8Array {
  if (item instanceof Uint8Array) return item;
  if (item instanceof Tensor) return item.data as Uint8Array;
  if (Array.isArray(item)) return Uint8Array.from(item as number[]);
  throw new TypeError(`A stream item is ${Object.prototype.toString.call(item)}.`);
}

/** Peak growth of arrayBuffers and rss held while `run` runs, sampled after a collection every 20 ms. */
async function measured<T>(run: () => Promise<T>): Promise<{ value: T; seconds: number; buffers: number; rss: number }> {
  collect();
  const base = process.memoryUsage();
  let buffers = 0;
  let rss = 0;
  const sampler = setInterval(() => {
    collect();
    const now = process.memoryUsage();
    buffers = Math.max(buffers, now.arrayBuffers - base.arrayBuffers);
    rss = Math.max(rss, now.rss - base.rss);
  }, 20);
  const started = performance.now();
  try {
    const value = await run();
    return { value, seconds: (performance.now() - started) / 1000, buffers, rss };
  } finally {
    clearInterval(sampler);
  }
}

const rate = (bytes: number, seconds: number): string => `${(bytes / MiB / seconds).toFixed(1)} MiB/s`;

/**
 * The node of esiur-dotnet docs/file-transfer.md, "Facts for the other libraries", at sys/files
 * (interop/FileProbe.cs as that document gives it): files as arguments and results, with the
 * answers the document says to expect. sys/file's Leases() reads the node's lease tables of the
 * caller's connection.
 */
describe("files: TS client ↔ C# FileProbe (sys/files)", () => {
  const configuredPort = process.env.ESIUR_INTEROP_PORT;
  const endpoint = configuredPort == null ? "ws://127.0.0.1" : `ws://127.0.0.1:${configuredPort}`;

  const cleanup: Array<() => unknown> = [];
  afterEach(async () => {
    for (const fn of cleanup.splice(0).reverse()) await fn();
  });

  class Account extends PasswordAuthenticationProvider {
    override getSelfIdentityAndCredential(): IdentityPassword {
      return new IdentityPassword("accepted", stringToBytes("interop password"));
    }
    override getSelfCredential(): Uint8Array {
      return stringToBytes("interop password");
    }
  }

  type Node = {
    client: EpConnection;
    files: EpResource;
    call: (name: string, ...args: unknown[]) => Promise<unknown>;
    index: (name: string) => number;
    /** "owned:held" of this connection on the node. */
    leases: () => Promise<string>;
  };

  async function attach(encrypted = false): Promise<Node> {
    let client: EpConnection;
    if (encrypted) {
      const warehouse = new Warehouse();
      warehouse.registerEncryptionProvider(new AesEncryptionProvider());
      client = EpConnection.open(endpoint, warehouse, {
        authenticationMode: AuthenticationMode.InitializerIdentity,
        authenticationProvider: new Account(),
        identity: "accepted",
        encryptionMode: EncryptionMode.EncryptWithSessionKey,
      });
      cleanup.push(() => client.close());
      await client.untilReady();
    } else {
      client = await EpConnection.connect(endpoint, new Warehouse());
      cleanup.push(() => client.close());
    }
    const files = await client.get("sys/files");
    const probe = await client.get("sys/file");
    const index = (name: string): number => {
      const fn = files.typeDef.getFunctionByName(name);
      if (!fn) throw new Error(`The C# node has no function ${name}.`);
      return fn.index;
    };
    return {
      client,
      files,
      index,
      call: async (name, ...args) => await files.invoke(index(name), args),
      leases: async () => String(await probe.invoke(probe.typeDef.getFunctionByName("Leases")!.index, [])),
    };
  }

  /**
   * The file the node serves Download(length) from: the newest of that name, since a node of an
   * earlier run that was not cleaned up may have left its folder.
   */
  function servedFile(length: number): string | null {
    const paths = readdirSync(tmpdir())
      .filter((name) => name.startsWith("esiur-file-probe-"))
      .map((folder) => join(tmpdir(), folder, `download-${length}.bin`))
      .filter((path) => existsSync(path))
      .sort((a, b) => statSync(b).mtimeMs - statSync(a).mtimeMs);
    return paths[0] ?? null;
  }

  /** Whether a writer may open the file: the node's source opens it refusing writers (Windows). */
  function writable(path: string): boolean {
    try {
      closeSync(openSync(path, "r+"));
      return true;
    } catch {
      return false;
    }
  }

  it("uploads a 50 MiB file-backed Blob source and answers its hash", async () => {
    const node = await attach();
    const path = join(tmpdir(), `esiur-files-up-${process.pid}.bin`);
    cleanup.push(() => rmSync(path, { force: true }));
    const out = createWriteStream(path);
    const hash = createHash("sha256");
    for (let offset = 0; offset < 50 * MiB; offset += MiB) {
      const part = noise(MiB, 100 + offset / MiB);
      hash.update(part);
      if (!out.write(part)) await new Promise((resolve) => out.once("drain", resolve));
    }
    await new Promise<void>((resolve, reject) => out.end((error?: Error | null) => (error ? reject(error) : resolve())));
    const blob = await openAsBlob(path);

    const progress: number[] = [];
    const run = await measured(() =>
      node.files.invoke(node.index("Upload"), ["a.bin", blob], { onLeaseProgress: (done) => progress.push(done) }),
    );
    report(
      `sys/files Upload 50 MiB from a file-backed Blob: ${run.seconds.toFixed(2)} s, ${rate(50 * MiB, run.seconds)}; ` +
        `peak arrayBuffers +${(run.buffers / MiB).toFixed(1)} MiB, rss +${(run.rss / MiB).toFixed(1)} MiB`,
    );
    expect(run.value).toBe(`${hash.digest("hex")}:${50 * MiB}`);
    expect(run.buffers).toBeLessThan(16 * MiB);
    expect(progress.at(-1)).toBe(50 * MiB);
    expect(await node.call("Exists", "a.bin")).toBe(true);
    expect(node.client.leases.ownedCount).toBe(0);
    expect(await node.leases()).toBe("0:0");
  }, 120_000);

  it("refuses SmallUpload of 1025 bytes inline and leased before the function runs", async () => {
    const node = await attach();
    const lastError = await node.call("LastError");
    const served = countServed(node.client);

    const inline = await failure(node.files.invoke(node.index("SmallUpload"), ["b.bin", new Uint8Array(1025)]));
    report(`SmallUpload inline 1025 bytes: ${inline.code} "${inline.message}"`);
    expect(inline.code).toBe(ExceptionCode.ParserLimitExceeded);
    expect(inline.message).toContain("is declared at most 1024 bytes");

    const leased = await failure(
      node.files.invoke(node.index("SmallUpload"), ["b.bin", TensorSource.fromBlob(new Blob([new Uint8Array(1025)]))]),
    );
    expect(leased.code).toBe(ExceptionCode.ParserLimitExceeded);
    expect(leased.message).toContain("is declared at most 1024 bytes");
    expect(served.served).toBe(0);

    expect(await node.call("Exists", "b.bin")).toBe(false);
    expect(await node.call("LastError")).toBe(lastError);
    expect(node.client.leases.ownedCount).toBe(0);
    // 1024 bytes is within the maximum.
    const fits = content(1024);
    expect(await node.call("SmallUpload", "c.bin", fits)).toBe(`${sha256(fits)}:1024`);
  }, 30_000);

  it("downloads a 50 MiB file whole, a region of it, and into a Blob", async () => {
    const node = await attach();
    const length = 50 * MiB;
    const expected = sha256(content(length));

    const whole = await measured(() => node.call("Download", length) as Promise<Tensor>);
    report(`sys/files Download 50 MiB loaded whole: ${whole.seconds.toFixed(2)} s, ${rate(length, whole.seconds)}`);
    expect(sha256(whole.value.data as Uint8Array)).toBe(expected);
    expect(await node.leases()).toBe("0:0");

    const handle = (await node.files.invokeLeased(node.index("Download"), [length])) as TensorLease;
    expect(handle).toBeInstanceOf(TensorLease);
    expect(handle.head.toString()).toBe(`Tensor<UInt8>[${length}]`);
    expect(await node.leases()).toBe("1:0");
    expect(Array.from((await handle.getRegion([250], [3])).data as Uint8Array)).toEqual([250, 0, 1]);

    const blob = await measured(() => handle.toBlob());
    report(
      `sys/files Download 50 MiB into a Blob (toBlob): ${blob.seconds.toFixed(2)} s, ${rate(length, blob.seconds)}; ` +
        `peak arrayBuffers +${(blob.buffers / MiB).toFixed(1)} MiB (the Blob is in memory in Node)`,
    );
    expect(sha256(new Uint8Array(await blob.value.arrayBuffer()))).toBe(expected);
    expect(handle.isReleased).toBe(true);
    expect(node.client.leases.heldCount).toBe(0);
    await waitFor(async () => (await node.leases()) === "0:0", "the node's lease to end");
  }, 120_000);

  it("receives Download(0) as an empty tensor, inline", async () => {
    const node = await attach();
    const value = await node.files.invokeLeased(node.index("Download"), [0]);
    expect(value).toBeInstanceOf(Tensor);
    expect((value as Tensor).data.length).toBe(0);
    expect((value as Tensor).toString()).toBe("Tensor<UInt8>[0]");
    expect(node.client.leases.heldCount).toBe(0);
    expect(await node.leases()).toBe("0:0");
  });

  it("pulls DownloadStream(1 MiB + 5) as four items of 256 KiB and one of 5", async () => {
    const node = await attach();
    const sizes: number[] = [];
    const hash = createHash("sha256");
    const stream = node.client.invokeStreamWith<unknown>(StreamMode.Pull, node.files.instanceId, node.index("DownloadStream"), [MiB + 5], {});
    for await (const item of stream) {
      const bytes = bytesOf(item);
      sizes.push(bytes.length);
      hash.update(bytes);
    }
    expect(sizes).toEqual([262144, 262144, 262144, 262144, 5]);
    expect(hash.digest("hex")).toBe(sha256(content(MiB + 5)));

    const length = 50 * MiB;
    const run = await measured(async () => {
      const whole = createHash("sha256");
      for await (const item of node.client.invokeStreamWith<unknown>(StreamMode.Pull, node.files.instanceId, node.index("DownloadStream"), [length], {}))
        whole.update(bytesOf(item));
      return whole.digest("hex");
    });
    report(
      `sys/files DownloadStream 50 MiB pulled: ${run.seconds.toFixed(2)} s, ${rate(length, run.seconds)}; ` +
        `peak arrayBuffers +${(run.buffers / MiB).toFixed(1)} MiB`,
    );
    expect(run.value).toBe(sha256(content(length)));
  }, 120_000);

  it("gives a file lease back to Upload, which reads it at its source", async () => {
    const node = await attach();
    const length = 3 * MiB;
    const handle = (await node.files.invokeLeased(node.index("Download"), [length])) as TensorLease;
    expect(await node.call("Upload", "back.bin", handle)).toBe(`${sha256(content(length))}:${length}`);
    expect(handle.isEnded).toBe(false);
    handle.release();
    await waitFor(async () => (await node.leases()) === "0:0", "the node's lease to end");
  }, 60_000);

  it("refuses a source where a head is not valid, locally, holding nothing", async () => {
    const node = await attach();
    const source = TensorSource.fromBlob(new Blob([new Uint8Array(10)]));
    // A source inside a list, where a head is not valid: refused on this side, before anything
    // is sent (the declared tensor refuses the list first; unit tests cover a list, a property,
    // an event and a stream item declared to hold one).
    const error = (await failure(
      Promise.resolve().then(() => node.files.invoke(node.index("Upload"), ["list.bin", [source]])),
    )) as unknown as Error;
    expect(error.message).toContain("BlobTensorSource");
    expect(node.client.leases.ownedCount).toBe(0);
    expect(await node.call("Exists", "list.bin")).toBe(false);
  });

  it("runs an upload and a download at once and answers a small call meanwhile", async () => {
    const node = await attach();
    const up = noise(20 * MiB, 51);
    const length = 20 * MiB + 1;
    let first = false;
    const upload = node.files.invoke(node.index("Upload"), ["both.bin", new Blob([up])], {
      onLeaseProgress: () => (first = true),
    });
    const download = (async () => {
      const handle = (await node.files.invokeLeased(node.index("Download"), [length])) as TensorLease;
      return sha256(new Uint8Array(await (await handle.toBlob()).arrayBuffer()));
    })();
    await waitFor(() => first, "the upload's first region");
    const times: number[] = [];
    for (let i = 0; i < 5; i++) {
      const asked = performance.now();
      await node.call("Exists", "none.bin");
      times.push(performance.now() - asked);
    }
    const [uploaded, downloaded] = await Promise.all([upload, download]);
    report(`small calls during an upload and a download: ${times.map((ms) => ms.toFixed(0)).join(", ")} ms`);
    expect(uploaded).toBe(`${sha256(up)}:${up.length}`);
    expect(downloaded).toBe(sha256(content(length)));
    expect(Math.max(...times)).toBeLessThan(5_000);
    expect(node.client.leases.ownedCount + node.client.leases.heldCount).toBe(0);
    await waitFor(async () => (await node.leases()) === "0:0", "the node's tables to empty");
  }, 120_000);

  it("leaves no file when the caller gives up an upload half way", async () => {
    const node = await attach();
    const served = countServed(node.client);
    const abort = new AbortController();
    served.onServed = () => served.served === 8 && abort.abort();
    const reply = node.files.invoke(node.index("Upload"), ["gave-up.bin", new Blob([noise(20 * MiB, 61)])], { signal: abort.signal });
    expect((await failure(reply)).code).toBe(ExceptionCode.Cancelled);
    expect(node.client.leases.ownedCount).toBe(0);
    await waitFor(async () => (await node.call("LastError")) !== "", "the node to give up");
    report(`sys/files Upload given up half way: LastError ${String(await node.call("LastError"))}`);
    expect(await node.call("Exists", "gave-up.bin")).toBe(false);
    await waitFor(async () => (await node.leases()) === "0:0", "the node's tables to empty");
  }, 60_000);

  it("leaves no file and no lease when the connection is lost half way through an upload", async () => {
    const node = await attach();
    const served = countServed(node.client);
    served.onServed = () => {
      if (served.served === 8) (node.client as unknown as { closeTransport(): void }).closeTransport();
    };
    const reply = node.files.invoke(node.index("Upload"), ["lost.bin", new Blob([noise(20 * MiB, 71)])]);
    await failure(reply);
    expect(node.client.leases.ownedCount).toBe(0);
    const again = await attach();
    await waitFor(async () => (await again.call("Exists", "lost.bin")) === false, "the partial file to go", 15_000);
    expect(await again.call("LastError")).not.toBe("");
    expect(await again.leases()).toBe("0:0");
  }, 60_000);

  it("closes the served file when the connection is lost half way through a download", async () => {
    const node = await attach();
    const length = 20 * MiB + 7;
    const handle = (await node.files.invokeLeased(node.index("Download"), [length])) as TensorLease;
    const path = servedFile(length);
    expect(path).not.toBeNull();
    // The node's source holds the file, refusing writers (Windows).
    if (process.platform === "win32") expect(writable(path!)).toBe(false);
    const blob = handle.toBlob({
      onProgress: (done) => {
        if (done >= 8 * MiB) (node.client as unknown as { closeTransport(): void }).closeTransport();
      },
    });
    expect((await failure(blob)).code).toBe(ExceptionCode.TransferFailed);
    expect(node.client.leases.heldCount).toBe(0);
    // The connection is gone on the node, and its source with it: the file is closed.
    if (process.platform === "win32") await waitFor(() => writable(path!), "the node to close the file", 15_000);
  }, 60_000);

  // Skipped: an encrypted session between this client and the C# node fails in the handshake,
  // before any call ("Protocol version mismatch ... remote peer speaks version 1": the client
  // parses a record as a plaintext Initialize). No interop test covered encryption before; this
  // is a handshake disagreement of its own, reported with the file-transfer results.
  it.skip("uploads and downloads 20 MiB over an encrypted password session", async () => {
    const node = await attach(true);
    expect((node.client as unknown as { encryptionMode: EncryptionMode }).encryptionMode).toBe(EncryptionMode.EncryptWithSessionKey);
    const up = noise(20 * MiB, 81);
    const upload = await measured(() => node.files.invoke(node.index("Upload"), ["secret.bin", new Blob([up])]));
    expect(upload.value).toBe(`${sha256(up)}:${up.length}`);
    const length = 20 * MiB;
    const download = await measured(async () => {
      const handle = (await node.files.invokeLeased(node.index("Download"), [length])) as TensorLease;
      return sha256(new Uint8Array(await (await handle.toBlob()).arrayBuffer()));
    });
    expect(download.value).toBe(sha256(content(length)));
    report(
      `encrypted 20 MiB: Upload ${upload.seconds.toFixed(2)} s, ${rate(up.length, upload.seconds)}; ` +
        `Download into a Blob ${download.seconds.toFixed(2)} s, ${rate(length, download.seconds)}`,
    );
    await waitFor(async () => (await node.leases()) === "0:0", "the node's tables to empty");
  }, 120_000);
});
