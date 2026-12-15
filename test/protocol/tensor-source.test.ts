import { createHash } from "node:crypto";
import { afterEach, describe, expect, it } from "vitest";
import type { AsyncException } from "../../src/core/AsyncException.js";
import type { AsyncReply } from "../../src/core/AsyncReply.js";
import { ErrorType } from "../../src/core/ErrorType.js";
import { ExceptionCode } from "../../src/core/ExceptionCode.js";
import { t } from "../../src/data/descriptors.js";
import { Tensor } from "../../src/data/Tensor.js";
import { BlobTensorSource, TensorSource } from "../../src/data/TensorSource.js";
import { TruIdentifier } from "../../src/data/TruIdentifier.js";
import { StreamMode } from "../../src/data/types/StreamMode.js";
import { EpPacketNotification } from "../../src/net/packets/EpPacketNotification.js";
import { EpPacketReply } from "../../src/net/packets/EpPacketReply.js";
import { EpConnection } from "../../src/protocol/EpConnection.js";
import type { EpResource } from "../../src/protocol/EpResource.js";
import { EpServer } from "../../src/protocol/EpServer.js";
import { TensorLease, streamToBlob } from "../../src/protocol/index.js";
import { Export, event, type EventSource } from "../../src/resource/decorators.js";
import { Resource } from "../../src/resource/Resource.js";
import { Warehouse } from "../../src/resource/Warehouse.js";
import type { IPermissionsManager } from "../../src/security/permissions/IPermissionsManager.js";
import { Ruling } from "../../src/security/permissions/Ruling.js";
import { MemoryStore } from "../../src/stores/MemoryStore.js";

/**
 * Tensors read on demand (docs/file-transfer.md): a `TensorSource` over a `Blob` as a call
 * argument and as a result, between esiur-ts peers over a WebSocket.
 */

class AllowAll implements IPermissionsManager {
  readonly managerCategory = "permissions" as const;
  readonly settings = undefined;
  applicable(): Ruling {
    return Ruling.Allowed;
  }
  initialize(): boolean {
    return true;
  }
}

const KiB = 1024;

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

const sha256 = (bytes: Uint8Array): string => createHash("sha256").update(bytes).digest("hex");

/** Reads a rank-1 handle from the start, `chunk` bytes at a time. */
async function readAll(x: TensorLease, chunk: number): Promise<Uint8Array> {
  const length = x.head.shape[0];
  const bytes = new Uint8Array(length);
  for (let offset = 0; offset < length; offset += chunk) {
    const size = Math.min(chunk, length - offset);
    bytes.set((await x.getRegion([offset], [size])).data as Uint8Array, offset);
  }
  return bytes;
}

class Files extends Resource {
  calls = 0;
  /** Settles `upload` when given. */
  gate: Promise<void> | null = null;
  /** What `upload` read, or why it failed. */
  outcomes: Array<string | AsyncException> = [];

  @Export(t.tensor(t.u8)) accessor content: unknown = null;
  @Export(t.tensor(t.u8)) ticks: EventSource<unknown> = event<unknown>();

  @Export(t.string, [t.string, t.tensor(t.u8)], { arguments: [{}, { lease: true, maximumBytes: 512 * KiB }] })
  async upload(name: string, x: TensorLease | Tensor): Promise<string> {
    this.calls++;
    if (this.gate) await this.gate;
    try {
      const bytes = x instanceof TensorLease ? await readAll(x, 16 * KiB) : (x.data as Uint8Array);
      const result = `${name}:${bytes.length}:${sha256(bytes)}`;
      this.outcomes.push(result);
      return result;
    } catch (error) {
      this.outcomes.push(error as AsyncException);
      throw error;
    }
  }

  /** The same with a maximum of 1 KiB, which a tensor that small reaches inline. */
  @Export(t.string, [t.string, t.tensor(t.u8)], { arguments: [{}, { lease: true, maximumBytes: KiB }] })
  smallUpload(name: string, x: TensorLease | Tensor | TensorSource): Promise<string> {
    return this.upload(name, x as TensorLease | Tensor);
  }

  /** A loaded tensor, never a handle. */
  @Export(t.string, [t.tensor(t.u8)])
  digest(x: unknown): string {
    if (!(x instanceof Tensor)) throw new TypeError(`digest got ${Object.prototype.toString.call(x)}`);
    return `${(x.data as Uint8Array).length}:${sha256(x.data as Uint8Array)}`;
  }

  /** Reads the last region, then the whole, then the first again. */
  @Export(t.i32, [t.tensor(t.u8)], { arguments: [{ lease: true }] })
  async scatter(x: TensorLease): Promise<number> {
    const length = x.head.shape[0];
    await x.getRegion([length - 10], [10]);
    await readAll(x, 16 * KiB);
    await x.getRegion([0], [10]);
    return length;
  }

  @Export(t.tensor(t.u8), [t.tensor(t.u8)], { arguments: [{ lease: true }] })
  passBack(x: TensorLease): TensorLease {
    return x;
  }

  /** A file the node serves from a Blob, never in its memory as one array. */
  @Export(t.tensor(t.u8), [t.i32, t.i32])
  serve(length: number, seed: number): Blob {
    return new Blob([noise(length, seed)]);
  }

  @Export(t.tensor(t.u8), [t.i32], { streamMode: StreamMode.Push })
  async *stream(length: number): AsyncGenerator<unknown> {
    yield TensorSource.fromBlob(new Blob([noise(length)]));
  }

  /** A file as a pull stream of byte chunks, the form every node has today. */
  @Export(t.rawData, [t.i32, t.i32], { streamMode: StreamMode.Pull })
  async *chunks(length: number, chunk: number): AsyncGenerator<Uint8Array> {
    const bytes = noise(length, 8);
    for (let offset = 0; offset < length; offset += chunk) {
      this.pulled++;
      yield bytes.slice(offset, Math.min(length, offset + chunk));
    }
  }

  pulled = 0;

  @Export(t.i32, [t.list(t.tensor(t.u8))])
  count(items: unknown[]): number {
    return items.length;
  }
}

type FilesProxy = EpResource & {
  upload(name: string, x: unknown): AsyncReply<string>;
  scatter(x: unknown): AsyncReply<number>;
  passBack(x: unknown): AsyncReply<unknown>;
  smallUpload(name: string, x: unknown): AsyncReply<string>;
  digest(x: unknown): AsyncReply<string>;
  serve(length: number, seed: number): AsyncReply<Tensor>;
  count(items: unknown[]): AsyncReply<number>;
};

const open: (() => Promise<void>)[] = [];
afterEach(async () => {
  for (const close of open.splice(0)) await close();
});

function waitFor(predicate: () => boolean, what = "the condition", timeoutMs = 10_000): Promise<void> {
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

function failure<T>(reply: PromiseLike<T>): Promise<AsyncException> {
  return new Promise((resolve, reject) => {
    reply.then(
      (value) => reject(new Error(`Expected a failure, got ${String(value)}.`)),
      (error: AsyncException) => resolve(error),
    );
  });
}

async function startNode() {
  const warehouse = new Warehouse();
  warehouse.registerManager(new AllowAll(), true);
  await warehouse.put("sys", new MemoryStore());
  const files = await warehouse.put("sys/files", new Files());
  await warehouse.open();
  const typeDef = warehouse.getTypeDef(Files);
  const listener = await EpServer.listen({ port: 0, warehouse, allowUnauthorized: true });
  const client = await EpConnection.connect(`ws://127.0.0.1:${listener.port}`, new Warehouse());
  open.unshift(async () => {
    client.close();
    await listener.close();
  });
  await waitFor(() => listener.connections.size === 1 && [...listener.connections][0].isAuthenticated, "the node's end");
  const remote = (await client.attach(files.instance!.id, typeDef)) as FilesProxy;
  return {
    files,
    client,
    remote,
    server: [...listener.connections][0],
    index: (name: string) => typeDef.getFunctionByName(name)!.index,
  };
}

/** The notifications a side sends, by code. */
function watchNotifications(connection: EpConnection): Array<{ code: EpPacketNotification }> {
  const seen: Array<{ code: EpPacketNotification }> = [];
  const sendNotification = (connection.leases as unknown as { host: { sendNotification: (a: EpPacketNotification, v: Uint8Array) => void } }).host;
  const original = sendNotification.sendNotification.bind(sendNotification);
  sendNotification.sendNotification = (action, value) => {
    seen.push({ code: action });
    original(action, value);
  };
  return seen;
}

/** Counts the lease reads a side answers with elements. */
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

/** A source whose reads fail with a message that must not reach the peer. */
class FailingSource extends TensorSource {
  reads = 0;
  constructor(length: number, private readonly failAt: number) {
    super(TruIdentifier.UInt8, [length]);
  }
  read(offset: readonly number[], size: readonly number[]): Promise<Tensor> {
    if (this.reads++ >= this.failAt) return Promise.reject(new Error("secret path C:/private/file.bin"));
    return Promise.resolve(new Tensor(TruIdentifier.UInt8, [size[0]], noise(size[0], offset[0] + 1)));
  }
}

describe("BlobTensorSource", () => {
  const blob = new Blob([noise(100, 5)]);
  const bytes = noise(100, 5);

  it("is a rank-1 UInt8 source of the Blob's size", () => {
    const source = TensorSource.fromBlob(blob);
    expect(source).toBeInstanceOf(BlobTensorSource);
    expect(source.element).toBe(TruIdentifier.UInt8);
    expect(source.shape).toEqual([100]);
    expect(source.byteLength).toBe(100);
    expect(source.head.toString()).toBe("Tensor<UInt8>[100]");
    expect(source.toString()).toBe("TensorSource<UInt8>[100]");
  });

  it("reads a region from its offset, at the start, the end and empty", async () => {
    const source = TensorSource.fromBlob(blob);
    expect((await source.read([0], [10])).data).toEqual(bytes.subarray(0, 10));
    expect((await source.read([37], [21])).data).toEqual(bytes.subarray(37, 58));
    expect((await source.read([90], [10])).data).toEqual(bytes.subarray(90, 100));
    const empty = await source.read([100], [0]);
    expect(empty.shape).toEqual([0]);
  });

  it("refuses a region outside the Blob", async () => {
    const source = TensorSource.fromBlob(blob);
    await expect(source.read([95], [10])).rejects.toThrow("has no region of size [10] at offset [95]");
    await expect(source.read([0, 0], [1, 1])).rejects.toThrow(RangeError);
  });

  it("has no head when the Blob is empty", () => {
    const source = TensorSource.fromBlob(new Blob([]));
    expect(source.length).toBe(0);
    expect(() => source.head).toThrow("A tensor without elements has no head.");
  });
});

describe("a TensorSource argument", () => {
  it("is sent as a head and read on demand, from a Blob given where a UInt8 tensor is declared", async () => {
    const node = await startNode();
    const bytes = noise(300 * KiB, 2);
    const served = countServed(node.client);
    const progress: Array<[number, number]> = [];
    const reply = node.remote.invoke(node.index("upload"), ["a.bin", new Blob([bytes])], {
      onLeaseProgress: (done, total) => progress.push([done, total]),
    });
    expect(await reply).toBe(`a.bin:${bytes.length}:${sha256(bytes)}`);
    expect(served.served).toBe(Math.ceil(bytes.length / (16 * KiB)));
    expect(progress.at(-1)).toEqual([bytes.length, bytes.length]);
    for (let i = 1; i < progress.length; i++) expect(progress[i][0]).toBeGreaterThan(progress[i - 1][0]);
    expect(node.client.leases.ownedCount).toBe(0);
    expect(node.server.leases.heldCount).toBe(0);
  });

  it("is uploaded by name with call options through callWith", async () => {
    const node = await startNode();
    const bytes = noise(40 * KiB, 12);
    let last = 0;
    const result = await node.remote.callWith<string>("upload", ["c.bin", new Blob([bytes])], { onLeaseProgress: (done) => (last = done) });
    expect(result).toBe(`c.bin:${bytes.length}:${sha256(bytes)}`);
    expect(last).toBe(bytes.length);
    expect(() => node.remote.callWith("nothing", [])).toThrow("nothing");
  });

  it("is a head however small, and counts no leased bytes", async () => {
    const node = await startNode();
    const bytes = noise(10, 3);
    const served = countServed(node.client);
    let during = -1;
    node.files.gate = (async () => {
      await waitFor(() => node.client.leases.ownedCount === 1);
      during = node.client.leases.ownedResultBytes;
    })();
    expect(await node.remote.upload("small.bin", TensorSource.fromBlob(new Blob([bytes])))).toBe(`small.bin:10:${sha256(bytes)}`);
    expect(served.served).toBe(1);
    expect(during).toBe(0);
  });

  it("is an empty inline tensor when the Blob is empty", async () => {
    const node = await startNode();
    const served = countServed(node.client);
    expect(await node.remote.upload("empty.bin", new Blob([]))).toBe(`empty.bin:0:${sha256(new Uint8Array(0))}`);
    expect(served.served).toBe(0);
    expect(node.client.leases.ownedCount).toBe(0);
  });

  it("is refused above the parameter's maximum before any region is served", async () => {
    const node = await startNode();
    const served = countServed(node.client);
    const error = await failure(node.remote.upload("large.bin", new Blob([new Uint8Array(512 * KiB + 1)])));
    expect(error.code).toBe(ExceptionCode.ParserLimitExceeded);
    expect(served.served).toBe(0);
    expect(node.files.calls).toBe(0);
    expect(node.client.leases.ownedCount).toBe(0);
  });

  it("is refused above a small maximum when it travels inline, before the function runs", async () => {
    const node = await startNode();
    const served = countServed(node.client);
    const error = await failure(node.remote.smallUpload("b.bin", new Uint8Array(KiB + 1)));
    expect(error.type).toBe(ErrorType.Management);
    expect(error.code).toBe(ExceptionCode.ParserLimitExceeded);
    expect(error.message).toBe(
      "Argument `arg1` of `smallUpload` is declared at most 1024 bytes and cannot hold Tensor<UInt8>[1025] (1025 bytes).",
    );
    expect(served.served).toBe(0);
    expect(node.files.calls).toBe(0);
    expect(await node.remote.smallUpload("c.bin", noise(KiB))).toBe(`c.bin:${KiB}:${sha256(noise(KiB))}`);
  });

  it("answers a read that fails TransferFailed, ends the lease and does not send the error", async () => {
    const node = await startNode();
    const ended = watchNotifications(node.client);
    const source = new FailingSource(100 * KiB, 2);
    const error = await failure(node.remote.upload("broken.bin", source));
    // The function rethrew what its read failed with; the node answers that as any throw.
    expect(error.message).toContain("could not be read");
    expect(error.message).not.toContain("secret");
    const outcome = node.files.outcomes.at(-1) as AsyncException;
    expect(outcome.code).toBe(ExceptionCode.TransferFailed);
    expect(outcome.message).not.toContain("secret");
    expect(ended.map(({ code }) => code)).toContain(EpPacketNotification.LeaseEnded);
    expect(node.client.leases.ownedCount).toBe(0);
    await waitFor(() => node.server.leases.heldCount === 0, "the node's handle to end");
  });

  it("reports the highest offset served, which never goes back when a region is read twice", async () => {
    const node = await startNode();
    const progress: number[] = [];
    const reply = node.remote.invoke(node.index("scatter"), [new Blob([noise(100 * KiB)])], {
      onLeaseProgress: (done) => progress.push(done),
    });
    expect(await reply).toBe(100 * KiB);
    // The last region first takes it to the end at once; nothing after it reports.
    expect(progress).toEqual([100 * KiB]);
  });

  it("reports the progress of each call when two run at once", async () => {
    const node = await startNode();
    const a = noise(200 * KiB, 4);
    const b = noise(100 * KiB, 5);
    const seenA: number[] = [];
    const seenB: number[] = [];
    const [ra, rb] = await Promise.all([
      node.remote.invoke(node.index("upload"), ["a", new Blob([a])], { onLeaseProgress: (done, total) => seenA.push(total === a.length ? done : -1) }),
      node.remote.invoke(node.index("upload"), ["b", new Blob([b])], { onLeaseProgress: (done, total) => seenB.push(total === b.length ? done : -1) }),
    ]);
    expect(ra).toBe(`a:${a.length}:${sha256(a)}`);
    expect(rb).toBe(`b:${b.length}:${sha256(b)}`);
    expect(seenA.at(-1)).toBe(a.length);
    expect(seenB.at(-1)).toBe(b.length);
    expect(seenA).not.toContain(-1);
    expect(seenB).not.toContain(-1);
  });

  it("comes back as the source itself when the node returns the handle", async () => {
    const node = await startNode();
    const source = TensorSource.fromBlob(new Blob([noise(64)]));
    expect(await node.remote.passBack(source)).toBe(source);
  });

  describe("leaves no lease on either side when the caller gives up", () => {
    it("before it is sent", async () => {
      const node = await startNode();
      const abort = new AbortController();
      abort.abort();
      const error = await failure(node.remote.invoke(node.index("upload"), ["x", new Blob([noise(100 * KiB)])], { signal: abort.signal }));
      expect(error.code).toBe(ExceptionCode.Cancelled);
      expect(node.client.leases.ownedCount).toBe(0);
      expect(node.files.calls).toBe(0);
    });

    it("before any read", async () => {
      const node = await startNode();
      let release!: () => void;
      node.files.gate = new Promise((resolve) => (release = resolve));
      const abort = new AbortController();
      const reply = node.remote.invoke(node.index("upload"), ["x", new Blob([noise(100 * KiB)])], { signal: abort.signal });
      await waitFor(() => node.files.calls === 1, "the function to run");
      abort.abort();
      expect((await failure(reply)).code).toBe(ExceptionCode.Cancelled);
      expect(node.client.leases.ownedCount).toBe(0);
      release();
      await waitFor(() => node.files.outcomes.length === 1, "the function to end");
      expect((node.files.outcomes[0] as AsyncException).code).toBe(ExceptionCode.TransferFailed);
      await waitFor(() => node.server.leases.heldCount === 0, "the node's handle to end");
    });

    it("half way through the reads", async () => {
      const node = await startNode();
      const served = countServed(node.client);
      const abort = new AbortController();
      served.onServed = () => {
        if (served.served === 3) abort.abort();
      };
      const reply = node.remote.invoke(node.index("upload"), ["x", new Blob([noise(200 * KiB)])], { signal: abort.signal });
      expect((await failure(reply)).code).toBe(ExceptionCode.Cancelled);
      expect(node.client.leases.ownedCount).toBe(0);
      await waitFor(() => node.files.outcomes.length === 1, "the function to end");
      expect((node.files.outcomes[0] as AsyncException).code).toBe(ExceptionCode.TransferFailed);
      await waitFor(() => node.server.leases.heldCount === 0, "the node's handle to end");
      expect(served.served).toBeLessThan(13);
    });

    it("after the reply", async () => {
      const node = await startNode();
      const abort = new AbortController();
      await node.remote.invoke(node.index("upload"), ["x", new Blob([noise(50 * KiB)])], { signal: abort.signal });
      abort.abort();
      expect(node.client.leases.ownedCount).toBe(0);
      expect(node.server.leases.heldCount).toBe(0);
    });
  });
});

describe("a TensorSource result", () => {
  it("is leased from a Blob returned where a UInt8 tensor is declared, holding no bytes", async () => {
    const node = await startNode();
    const handle = (await node.remote.invokeLeased(node.index("serve"), [100 * KiB, 9])) as TensorLease;
    expect(handle).toBeInstanceOf(TensorLease);
    expect(handle.head.toString()).toBe(`Tensor<UInt8>[${100 * KiB}]`);
    expect(node.server.leases.ownedCount).toBe(1);
    expect(node.server.leases.ownedResultBytes).toBe(0);
    const whole = await handle.load();
    expect(whole.data).toEqual(noise(100 * KiB, 9));
    handle.release();
    await waitFor(() => node.server.leases.ownedCount === 0, "the node's lease to end");
  });

  it("is read whole from its Blob when given back where a tensor is declared", async () => {
    const node = await startNode();
    const handle = (await node.remote.invokeLeased(node.index("serve"), [100 * KiB, 9])) as TensorLease;
    const served = countServed(node.server);
    expect(await node.remote.digest(handle)).toBe(`${100 * KiB}:${sha256(noise(100 * KiB, 9))}`);
    // Read at its source on the node, not over the connection.
    expect(served.served).toBe(0);
    handle.release();
    await waitFor(() => node.server.leases.ownedCount === 0, "the node's lease to end");
  });

  it("is held to a parameter's maximum when given back", async () => {
    const node = await startNode();
    const handle = (await node.remote.invokeLeased(node.index("serve"), [2 * KiB, 3])) as TensorLease;
    const error = await failure(node.remote.smallUpload("d.bin", handle));
    expect(error.code).toBe(ExceptionCode.ParserLimitExceeded);
    expect(error.message).toContain("cannot hold Tensor<UInt8>[2048] (2048 bytes)");
    expect(node.files.calls).toBe(0);
    handle.release();
    await waitFor(() => node.server.leases.ownedCount === 0, "the node's lease to end");
  });

  it("is loaded whole by a plain call", async () => {
    const node = await startNode();
    const tensor = await node.remote.serve(5 * KiB, 2);
    expect(tensor.data).toEqual(noise(5 * KiB, 2));
    await waitFor(() => node.server.leases.ownedCount === 0, "the node's lease to end");
  });
});

describe("a TensorSource where a head is not valid", () => {
  const misplaced = "is read on demand and is sent only as a call argument or a result";

  it("is refused as a property value before anything is sent", async () => {
    const node = await startNode();
    const error = await failure(node.remote.setResourceProperty(node.remote.typeDef.getPropertyByName("content")!.index, new Blob([noise(10)])));
    expect(error.message).toContain(misplaced);
    expect(node.files.content).toBeNull();
  });

  it("is refused as a list item", async () => {
    const node = await startNode();
    const error = await failure(node.remote.count([TensorSource.fromBlob(new Blob([noise(10)]))]));
    expect(error.message).toContain(misplaced);
  });

  it("is refused as an event argument, per connection", async () => {
    const node = await startNode();
    const refusals: Array<{ reason: string }> = [];
    node.server.onEventRefused = (refused) => refusals.push(refused);
    const received: unknown[] = [];
    await node.remote.onAsync("ticks", (value) => received.push(value));
    expect(() => node.files.ticks.emit(TensorSource.fromBlob(new Blob([noise(10)])))).not.toThrow();
    await waitFor(() => refusals.length === 1, "the refusal");
    expect(refusals[0].reason).toContain(misplaced);
    expect(received).toHaveLength(0);
  });

  it("ends a stream at an item that is one", async () => {
    const node = await startNode();
    const reply = node.client.invokeStream(StreamMode.Push, node.files.instance!.id, node.index("stream"), 10);
    const error = await failure(reply);
    expect(error).toMatchObject({ type: ErrorType.Exception, code: ExceptionCode.ParserLimitExceeded });
    expect(error.message).toContain(misplaced);
  });
});

describe("copying a leased result out", () => {
  it("as a Blob, in order, releasing the lease", async () => {
    const node = await startNode();
    const handle = (await node.remote.invokeLeased(node.index("serve"), [300 * KiB, 4])) as TensorLease;
    const progress: number[] = [];
    const blob = await handle.toBlob({ type: "application/pdf", onProgress: (done) => progress.push(done) });
    expect(blob.type).toBe("application/pdf");
    expect(new Uint8Array(await blob.arrayBuffer())).toEqual(noise(300 * KiB, 4));
    expect(progress.at(-1)).toBe(300 * KiB);
    expect(handle.isReleased).toBe(true);
    expect(node.client.leases.heldCount).toBe(0);
    await waitFor(() => node.server.leases.ownedCount === 0, "the node's lease to end");
  });

  it("as a ReadableStream, releasing the lease at its end", async () => {
    const node = await startNode();
    const handle = (await node.remote.invokeLeased(node.index("serve"), [300 * KiB, 6])) as TensorLease;
    const parts: Uint8Array[] = [];
    for await (const part of handle.toStream() as unknown as AsyncIterable<Uint8Array>) parts.push(part);
    expect(new Uint8Array(await new Blob(parts as Uint8Array<ArrayBuffer>[]).arrayBuffer())).toEqual(noise(300 * KiB, 6));
    expect(handle.isReleased).toBe(true);
    await waitFor(() => node.server.leases.ownedCount === 0, "the node's lease to end");
  });

  it("leaves no lease on either side when toBlob is aborted or the stream cancelled", async () => {
    const node = await startNode();
    const handle = (await node.remote.invokeLeased(node.index("serve"), [500 * KiB, 1])) as TensorLease;
    const abort = new AbortController();
    const blob = handle.toBlob({ signal: abort.signal, onProgress: () => abort.abort() });
    expect((await failure(blob)).code).toBe(ExceptionCode.Cancelled);
    expect(node.client.leases.heldCount).toBe(0);
    await waitFor(() => node.server.leases.ownedCount === 0, "the node's lease to end");

    const other = (await node.remote.invokeLeased(node.index("serve"), [500 * KiB, 1])) as TensorLease;
    const reader = other.toStream().getReader();
    await reader.read();
    await reader.cancel();
    expect(node.client.leases.heldCount).toBe(0);
    await waitFor(() => node.server.leases.ownedCount === 0, "the node's lease to end");
  });

  it("collects a pull stream of byte chunks into a Blob, pulling one at a time", async () => {
    const node = await startNode();
    const stream = node.client.invokeStream<Uint8Array>(StreamMode.Pull, node.files.instance!.id, node.index("chunks"), 100 * KiB, 16 * KiB);
    const progress: number[] = [];
    const blob = await streamToBlob(stream, { totalBytes: 100 * KiB, onProgress: (done) => progress.push(done) });
    expect(new Uint8Array(await blob.arrayBuffer())).toEqual(noise(100 * KiB, 8));
    expect(progress).toHaveLength(7);
    expect(node.files.pulled).toBe(7);
  });

  it("terminates a pull stream when it is aborted", async () => {
    const node = await startNode();
    const stream = node.client.invokeStream<Uint8Array>(StreamMode.Pull, node.files.instance!.id, node.index("chunks"), 1000 * KiB, 16 * KiB);
    const abort = new AbortController();
    const blob = streamToBlob(stream, { signal: abort.signal, onProgress: (done) => done >= 32 * KiB && abort.abort() });
    expect((await failure(blob)).code).toBe(ExceptionCode.Cancelled);
    await new Promise((resolve) => setTimeout(resolve, 50));
    expect(node.files.pulled).toBeLessThan(6);
  });
});
