import { afterEach, describe, expect, it, vi } from "vitest";
import { AsyncException } from "../../src/core/AsyncException.js";
import type { AsyncReply } from "../../src/core/AsyncReply.js";
import { ErrorType } from "../../src/core/ErrorType.js";
import { ExceptionCode } from "../../src/core/ExceptionCode.js";
import { t } from "../../src/data/descriptors.js";
import { LeaseRef } from "../../src/data/LeaseRef.js";
import { composeLeaseEnded, regionRequestTail } from "../../src/data/Leases.js";
import { RemoteParserLimitException } from "../../src/data/ParserGuard.js";
import { Tensor } from "../../src/data/Tensor.js";
import { TensorChunks, type TensorBox } from "../../src/data/TensorChunks.js";
import { TensorHead } from "../../src/data/TensorHead.js";
import { TruIdentifier } from "../../src/data/TruIdentifier.js";
import { u32, u64 } from "../../src/data/widths.js";
import { EpAuthPacketHeader } from "../../src/net/packets/EpAuthPacketHeader.js";
import { EpPacket } from "../../src/net/packets/EpPacket.js";
import { EpPacketNotification } from "../../src/net/packets/EpPacketNotification.js";
import { EpPacketReply } from "../../src/net/packets/EpPacketReply.js";
import { EpPacketRequest } from "../../src/net/packets/EpPacketRequest.js";
import { EpConnection, type EpConnectionOptions } from "../../src/protocol/EpConnection.js";
import type { LeaseHost } from "../../src/protocol/EpConnectionLeases.js";
import { TensorLease } from "../../src/protocol/index.js";
import { EpServer } from "../../src/protocol/EpServer.js";
import { Warehouse } from "../../src/resource/Warehouse.js";
import { MemoryStore } from "../../src/stores/MemoryStore.js";

/**
 * Tensors above the limits as arguments and return values (docs/tensor-arguments.md), layer 2:
 * the lease tables of a connection, between two esiur-ts peers over a WebSocket. The client
 * opened the connection and allocates even ids; the node's end accepted it and allocates odd
 * ids. Leases are registered and handles made through the tables directly: the call flow that
 * does it for arguments and results is built on them.
 */

const open: (() => Promise<void>)[] = [];

afterEach(async () => {
  for (const close of open.splice(0)) await close();
  EpConnection.StaleFlushPollMs = 50;
});

interface Pair {
  warehouse: Warehouse;
  listener: EpServer;
  client: EpConnection;
  /** The node's end of the client's connection. */
  server: EpConnection;
}

async function startPair(
  settings: { clientAllocationLimit?: number; options?: EpConnectionOptions } = {},
): Promise<Pair> {
  const warehouse = new Warehouse();
  await warehouse.put("sys", new MemoryStore());
  await warehouse.open();
  const listener = await EpServer.listen({ port: 0, warehouse, allowUnauthorized: true });

  const clientWarehouse = new Warehouse();
  if (settings.clientAllocationLimit)
    clientWarehouse.configuration.parser.maximumAllocationSize = settings.clientAllocationLimit;
  const client = await EpConnection.connect(`ws://127.0.0.1:${listener.port}`, clientWarehouse, settings.options);
  open.unshift(async () => {
    client.close();
    await listener.close();
  });
  await waitFor(() => listener.connections.size === 1 && [...listener.connections][0].isAuthenticated, "the node's end");
  return { warehouse, listener, client, server: [...listener.connections][0] };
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

/** The error a reply fails with; a reply that succeeds fails the test. */
function failure<T>(reply: AsyncReply<T>): Promise<AsyncException> {
  return new Promise((resolve, reject) => {
    reply.then(
      (value) => reject(new Error(`Expected a failure, got ${String(value)}.`)),
      (error: AsyncException) => resolve(error),
    );
  });
}

/** Whether a reply has settled, either way. */
function watch<T>(reply: AsyncReply<T>): { settled: boolean } {
  const state = { settled: false };
  reply.then(
    () => (state.settled = true),
    () => (state.settled = true),
  );
  return state;
}

/** A float tensor of `shape` whose element i is i. */
function counting(shape: number[]): Tensor {
  let length = 1;
  for (const size of shape) length *= size;
  return new Tensor(t.f32, shape, Float32Array.from({ length }, (_, i) => i));
}

const floats = (tensor: Tensor): number[] => Array.from(tensor.data as Float32Array);

/** A handle on the client for a lease the node owns. */
function holdOnClient(pair: Pair, id: number, tensor: Tensor, kind: "argument" | "result" = "result"): TensorLease {
  return pair.client.leases.createHandle(new LeaseRef(id, TensorHead.of(tensor)), kind);
}

/** A raw `GetLeaseRegion` from the client. */
function readRaw(pair: Pair, leaseId: number, offset: number[], size: number[]): AsyncReply<unknown> {
  return pair.client.sendRequest(EpPacketRequest.GetLeaseRegion, u32(leaseId), ...regionRequestTail(offset, size));
}

/** Replaces what the node's socket reports as unsent. */
function fakeUnsent(connection: EpConnection): { unsent: number } {
  const state = { unsent: 0 };
  const socket = (connection as unknown as { socket: object }).socket;
  Object.defineProperty(socket, "bufferedAmount", { get: () => state.unsent, configurable: true });
  return state;
}

function hostOf(connection: EpConnection): LeaseHost {
  return (connection.leases as unknown as { host: LeaseHost }).host;
}

/** Counts the chunk objects the lazy plan of every transfer makes, until `restore`. */
function countChunks(): { made: number; restore: () => void } {
  const state = { made: 0, restore: () => {} };
  const enumerate = TensorChunks.enumerate;
  TensorChunks.enumerate = (...args: Parameters<typeof enumerate>): IterableIterator<TensorBox> => {
    const inner = enumerate(...args);
    const counted: IterableIterator<TensorBox> = {
      next: () => {
        const step = inner.next();
        if (!step.done) state.made++;
        return step;
      },
      [Symbol.iterator]: () => counted,
    };
    return counted;
  };
  state.restore = () => {
    TensorChunks.enumerate = enumerate;
  };
  return state;
}

describe("lease ids", () => {
  it("are allocated by the role on the connection: even for the side that opened it, odd for the other", async () => {
    const pair = await startPair();
    const tensor = counting([2, 3]);
    expect(pair.server.leases.registerOwnedLeases([tensor, tensor], { idle: true })).toEqual([1, 3]);
    expect(pair.client.leases.registerOwnedLeases([tensor, tensor], { call: {} })).toEqual([2, 4]);
  });

  it("count up by 2, wrap within their parity, skip live ids and never give 0", async () => {
    const pair = await startPair();
    const tensor = counting([1]);
    const server = pair.server.leases as unknown as { nextId: number };
    const client = pair.client.leases as unknown as { nextId: number };

    expect(pair.server.leases.registerOwnedLease(tensor, { idle: true })).toBe(1);
    server.nextId = 0xffff_ffff;
    // 0xFFFFFFFF, then the start of the parity again, where 1 is live.
    expect(pair.server.leases.registerOwnedLeases([tensor, tensor], { idle: true })).toEqual([0xffff_ffff, 3]);

    client.nextId = 0xffff_fffe;
    expect(pair.client.leases.registerOwnedLeases([tensor, tensor], { idle: true })).toEqual([0xffff_fffe, 2]);
  });

  it("start again in a new session, and the tables are empty after a close", async () => {
    const pair = await startPair();
    const tensor = counting([4]);
    pair.server.leases.registerOwnedLease(tensor, { idle: true });
    holdOnClient(pair, 1, tensor);
    expect(pair.server.leases.ownedCount).toBe(1);
    expect(pair.client.leases.heldCount).toBe(1);

    pair.client.close();
    await waitFor(() => pair.server.leases.ownedCount === 0, "the node to clear its table");
    expect(pair.client.leases.heldCount).toBe(0);
    expect(pair.server.leases.ownedResultBytes).toBe(0);
  });
});

describe("GetLeaseRegion", () => {
  it("reads a region, the whole tensor in chunks, and reports progress", async () => {
    const pair = await startPair();
    pair.client.tensorChunkSize = 32;
    const tensor = counting([8, 4]); // 128 bytes: four chunks of two rows
    const id = pair.server.leases.registerOwnedLease(tensor, { idle: true });
    const handle = holdOnClient(pair, id, tensor);

    expect(handle).toBeInstanceOf(TensorLease);
    expect(handle.leaseId).toBe(1);
    expect(handle.head.toString()).toBe("Tensor<Float32>[8,4]");
    expect(handle.connection).toBe(pair.client);

    const region = await handle.getRegion([1, 1], [2, 2]);
    expect(region.shape).toEqual([2, 2]);
    expect(floats(region)).toEqual([5, 6, 9, 10]);

    // A box that spans several chunks is read in pieces into one tensor.
    const box = await handle.getRegion([1, 0], [5, 4]);
    expect(floats(box)).toEqual(floats(tensor).slice(4, 24));

    const progress: Array<[number, number]> = [];
    const loaded = await handle.load({ onProgress: (done, total) => progress.push([done, total]) });
    expect(floats(loaded)).toEqual(floats(tensor));
    expect(progress).toEqual([
      [32, 128],
      [64, 128],
      [96, 128],
      [128, 128],
    ]);
    expect(handle.isLoaded).toBe(true);
    expect(await handle.load()).toBe(loaded);
    // Answered from the copy: no read leaves.
    expect(floats(await handle.getRegion([7, 3], [1, 1]))).toEqual([31]);
    expect(pair.client.leases.outstandingReads).toBe(0);
  });

  it("answers an empty region with [Age, Value] and a tensor of no elements", async () => {
    const pair = await startPair();
    const tensor = counting([8, 4]);
    const id = pair.server.leases.registerOwnedLease(tensor, { idle: true });

    // A size of 0 in a dimension fits at any offset up to the end of that dimension.
    for (const [offset, size] of [
      [[1, 1], [0, 2]],
      [[1, 1], [2, 0]],
      [[8, 4], [0, 0]],
    ]) {
      const [age, value] = (await readRaw(pair, id, offset, size)) as [unknown, Tensor];
      expect(Number(age)).toBe(0);
      expect(value).toBeInstanceOf(Tensor);
      expect(value.shape).toEqual(size);
      expect(value.data).toHaveLength(0);
    }
    expect(await failure(readRaw(pair, id, [9, 0], [0, 4]))).toMatchObject({
      type: ErrorType.Exception,
      code: ExceptionCode.RuntimeException,
      message: "Lease 1 is Tensor<Float32>[8,4] and has no region of size [0,4] at offset [9,0].",
    });
    // Through the handle, too.
    const handle = holdOnClient(pair, id, tensor);
    expect((await handle.getRegion([8, 0], [0, 4])).shape).toEqual([0, 4]);
  });

  it("refuses an id that is no live lease of the node: never held, of the other parity, 0, ended", async () => {
    const pair = await startPair();
    const id = pair.server.leases.registerOwnedLease(counting([2, 3]), { idle: true });

    for (const leaseId of [5, 2, 0]) {
      const error = await failure(readRaw(pair, leaseId, [0, 0], [1, 1]));
      expect(error).toMatchObject({
        type: ErrorType.Management,
        code: ExceptionCode.LeaseNotFound,
        message: `Lease ${leaseId} is not held on this connection.`,
      });
    }

    pair.server.leases.endOwnedLeases([id]);
    expect(await failure(readRaw(pair, id, [0, 0], [1, 1]))).toMatchObject({ code: ExceptionCode.LeaseNotFound });
  });

  it("refuses a region outside the shape with the message of the document", async () => {
    const pair = await startPair();
    const id = pair.server.leases.registerOwnedLease(counting([2, 3]), { idle: true });
    expect(await failure(readRaw(pair, id, [1, 0], [1, 4]))).toMatchObject({
      type: ErrorType.Exception,
      code: ExceptionCode.RuntimeException,
      message: "Lease 1 is Tensor<Float32>[2,3] and has no region of size [1,4] at offset [1,0].",
    });
  });

  it("refuses a region above the owner's own bound before copying", async () => {
    const pair = await startPair();
    const id = pair.server.leases.registerOwnedLease(counting([8, 8]), { idle: true }); // 256 bytes
    pair.warehouse.configuration.parser.maximumAllocationSize = 128;

    expect(await failure(readRaw(pair, id, [0, 0], [8, 8]))).toMatchObject({
      type: ErrorType.Exception,
      code: ExceptionCode.ParserLimitExceeded,
    });
    // Half of the packet limit bounds it too.
    pair.warehouse.configuration.parser.maximumAllocationSize = 0;
    pair.warehouse.configuration.parser.maximumPacketSize = 200;
    expect(await failure(readRaw(pair, id, [0, 0], [8, 8]))).toMatchObject({
      code: ExceptionCode.ParserLimitExceeded,
    });
    expect(floats((((await readRaw(pair, id, [0, 0], [3, 8])) as unknown[])[1]) as Tensor)).toHaveLength(24);
  });

  it("refuses a region the holder's limits refuse", async () => {
    const pair = await startPair({ clientAllocationLimit: 16 * 1024 });
    const id = pair.server.leases.registerOwnedLease(counting([64, 128]), { idle: true }); // 32 KiB
    expect(await failure(readRaw(pair, id, [0, 0], [64, 128]))).toMatchObject({
      type: ErrorType.Exception,
      code: ExceptionCode.ParserLimitExceeded,
    });
  });

  it("answers a request it cannot read with ParseError", async () => {
    const pair = await startPair();
    expect(await failure(pair.client.sendRequest(EpPacketRequest.GetLeaseRegion, "lease"))).toMatchObject({
      type: ErrorType.Management,
      code: ExceptionCode.ParseError,
    });
  });

  it("answers a reply the socket refuses with GeneralFailure, never dropping it", async () => {
    const pair = await startPair();
    const id = pair.server.leases.registerOwnedLease(counting([2, 3]), { idle: true });
    const sendReply = pair.server.sendReply.bind(pair.server);
    let refuse = true;
    pair.server.sendReply = ((action: EpPacketReply, callbackId: number, ...args: unknown[]) => {
      if (action === EpPacketReply.Completed && refuse) {
        refuse = false;
        throw new Error("The socket refused the packet.");
      }
      sendReply(action, callbackId, ...args);
    }) as typeof pair.server.sendReply;

    expect(await failure(readRaw(pair, id, [0, 0], [2, 3]))).toMatchObject({
      type: ErrorType.Exception,
      code: ExceptionCode.GeneralFailure,
      message: "The socket refused the packet.",
    });
    expect(await readRaw(pair, id, [0, 0], [1, 1])).toBeDefined();
  });

  it("is keyed by the wire callback id, past 2^32 requests", async () => {
    const pair = await startPair();
    const id = pair.server.leases.registerOwnedLease(counting([2, 3]), { idle: true });
    (pair.client as unknown as { callbackCounter: number }).callbackCounter = 0xffff_fffe;

    const last = (await readRaw(pair, id, [0, 0], [1, 1])) as unknown[];
    const wrapped = (await readRaw(pair, id, [1, 2], [1, 1])) as unknown[];
    expect(floats(last[1] as Tensor)).toEqual([0]);
    expect(floats(wrapped[1] as Tensor)).toEqual([5]);
    expect((pair.client as unknown as { callbackCounter: number }).callbackCounter).toBe(0);
  });

  it("is served at the connection level by a side without a warehouse", async () => {
    const warehouse = new Warehouse();
    await warehouse.put("sys", new MemoryStore());
    await warehouse.open();
    const listener = await EpServer.listen({ port: 0, warehouse, allowUnauthorized: true });
    const client = await EpConnection.connect(`ws://127.0.0.1:${listener.port}`);
    open.unshift(async () => {
      client.close();
      await listener.close();
    });
    await waitFor(() => listener.connections.size === 1);
    const server = [...listener.connections][0];

    const tensor = counting([3, 2]);
    const id = client.leases.registerOwnedLease(tensor, { call: {} });
    expect(id).toBe(2);
    const handle = server.leases.createHandle(new LeaseRef(id, TensorHead.of(tensor)), "argument");
    expect(floats(await handle.load())).toEqual(floats(tensor));
  });
});

describe("the sender guard", () => {
  it("holds a reply while the socket's unsent bytes and the reply pass half of its bound", async () => {
    const pair = await startPair();
    EpConnection.StaleFlushPollMs = 10;
    pair.server.stateDeliveryBound = 1024; // half of it: 512 bytes
    const fake = fakeUnsent(pair.server);
    const id = pair.server.leases.registerOwnedLease(counting([8, 8]), { idle: true });

    fake.unsent = 400; // 400 + 256 > 512
    const waiting = readRaw(pair, id, [0, 0], [8, 8]);
    const state = watch(waiting);
    await waitFor(() => pair.server.leases.waitingReads === 1, "the read to wait");

    // The packet reader is not blocked: a read that needs no copy is answered meanwhile.
    expect(await failure(readRaw(pair, 9, [0, 0], [1, 1]))).toMatchObject({ code: ExceptionCode.LeaseNotFound });
    await sleep(50);
    expect(state.settled).toBe(false);

    fake.unsent = 100; // 100 + 256 <= 512
    const reply = (await waiting) as unknown[];
    expect(floats(reply[1] as Tensor)).toEqual(floats(counting([8, 8])));
    expect(pair.server.leases.waitingReads).toBe(0);
  });

  it("queues one reply alone on a socket with nothing unsent, whatever its size", async () => {
    const pair = await startPair();
    pair.server.stateDeliveryBound = 64; // half of it is below the reply
    fakeUnsent(pair.server);
    const id = pair.server.leases.registerOwnedLease(counting([8, 8]), { idle: true });
    const reply = (await readRaw(pair, id, [0, 0], [8, 8])) as unknown[];
    expect((reply[1] as Tensor).shape).toEqual([8, 8]);
  });

  it("answers RateLimitExceeded past maximumPendingLeaseReads waiting reads, and serves waiting reads in order", async () => {
    const pair = await startPair();
    EpConnection.StaleFlushPollMs = 10;
    pair.server.maximumPendingLeaseReads = 2;
    pair.server.stateDeliveryBound = 1024;
    const fake = fakeUnsent(pair.server);
    const id = pair.server.leases.registerOwnedLease(counting([8, 8]), { idle: true });

    fake.unsent = 1000;
    const first = readRaw(pair, id, [0, 0], [1, 8]);
    const second = readRaw(pair, id, [1, 0], [1, 8]);
    await waitFor(() => pair.server.leases.waitingReads === 2, "two reads to wait");
    expect(await failure(readRaw(pair, id, [2, 0], [1, 8]))).toMatchObject({
      type: ErrorType.Management,
      code: ExceptionCode.RateLimitExceeded,
    });

    const order: number[] = [];
    first.then(() => order.push(1));
    second.then(() => order.push(2));
    fake.unsent = 0;
    await Promise.all([first, second]);
    expect(order).toEqual([1, 2]);
  });

  it("answers LeaseNotFound to a waiting read whose lease ended meanwhile", async () => {
    const pair = await startPair();
    EpConnection.StaleFlushPollMs = 10;
    pair.server.stateDeliveryBound = 1024;
    const fake = fakeUnsent(pair.server);
    const id = pair.server.leases.registerOwnedLease(counting([8, 8]), { idle: true });
    fake.unsent = 1000;
    const waiting = readRaw(pair, id, [0, 0], [8, 8]);
    await waitFor(() => pair.server.leases.waitingReads === 1, "the read to wait");
    pair.server.leases.endOwnedLeases([id]);
    fake.unsent = 0;
    expect(await failure(waiting)).toMatchObject({ code: ExceptionCode.LeaseNotFound });
  });
});

describe("loads", () => {
  it("share one read window per connection between every load and handle read", async () => {
    const pair = await startPair({ options: { leaseReadWindow: 2, tensorChunkSize: 64 } });
    expect(pair.client.leaseReadWindow).toBe(2);
    const a = counting([16, 16]);
    const b = counting([12, 16]);
    const [idA, idB] = pair.server.leases.registerOwnedLeases([a, b], { idle: true });
    const handleA = holdOnClient(pair, idA, a);
    const handleB = holdOnClient(pair, idB, b);

    const host = hostOf(pair.client);
    const send = host.sendRequest;
    let most = 0;
    let reads = 0;
    host.sendRequest = (action, value) => {
      reads++;
      most = Math.max(most, pair.client.leases.outstandingReads + 1);
      return send(action, value);
    };

    const [loadedA, loadedB, region] = await Promise.all([
      handleA.load(),
      handleB.load(),
      handleB.getRegion([2, 0], [4, 16]),
    ]);
    expect(floats(loadedA)).toEqual(floats(a));
    expect(floats(loadedB)).toEqual(floats(b));
    expect(floats(region)).toEqual(floats(b).slice(32, 96));
    expect(reads).toBe(16 + 12 + 4);
    expect(most).toBe(2);
  });

  it("cut a chunk only when a window slot frees: many tiny chunks make O(window) chunk objects at the start", async () => {
    const pair = await startPair({ options: { leaseReadWindow: 3, tensorChunkSize: 4 } });
    const tensor = counting([16, 32]); // 512 chunks of one float
    const id = pair.server.leases.registerOwnedLease(tensor, { idle: true });
    const handle = holdOnClient(pair, id, tensor);

    const chunks = countChunks();
    try {
      const load = handle.load();
      // The window's three reads, and the one planned ahead of them.
      expect(pair.client.leases.outstandingReads).toBe(3);
      expect(chunks.made).toBeLessThanOrEqual(3 + 1);
      expect(floats(await load)).toEqual(floats(tensor));
      expect(chunks.made).toBe(512);
    } finally {
      chunks.restore();
    }
  });

  it("do not stall the event loop planning chunks when a peer advertises a tiny MaximumAllocationSize", async () => {
    const pair = await startPair({ options: { leaseReadWindow: 2 } });
    // A hostile peer: 4 bytes in a value, so a load of 16 MiB is 4 Mi chunks, and even the
    // request for the first one is more than the peer takes.
    (pair.client as unknown as { remoteHeaders: Map<EpAuthPacketHeader, unknown> }).remoteHeaders.set(
      EpAuthPacketHeader.MaximumAllocationSize,
      4,
    );
    expect(pair.client.chunkBytes).toBe(4);
    const handle = pair.client.leases.createHandle(
      new LeaseRef(7, new TensorHead(TruIdentifier.UInt8, [4096, 4096])),
      "result",
    );

    const chunks = countChunks();
    try {
      const started = performance.now();
      const error = await failure(handle.load());
      // The first read was cut and refused at once; the 4 Mi chunks after it were never made.
      expect(performance.now() - started).toBeLessThan(250);
      expect(error).toMatchObject({ code: ExceptionCode.TransferFailed });
      expect(error.message).toMatch(/exceeding its advertised 4-byte limit/);
      expect(chunks.made).toBeLessThanOrEqual(2);
      expect(pair.client.leases.outstandingReads).toBe(0);
    } finally {
      chunks.restore();
    }
  });

  it("fail with Timeout when a read stalls, leave the pending table and free the window; late replies are ignored", async () => {
    const pair = await startPair();
    pair.client.leaseStallTimeout = 100;
    pair.client.tensorChunkSize = 64;
    const tensor = counting([8, 16]);
    const id = pair.server.leases.registerOwnedLease(tensor, { idle: true });
    const handle = holdOnClient(pair, id, tensor);

    // The node answers late: after the holder gave up.
    const leases = pair.server.leases as unknown as { serveRead: (callbackId: number, tdu: unknown) => Promise<void> };
    const serveRead = leases.serveRead.bind(pair.server.leases);
    leases.serveRead = async (callbackId, tdu) => {
      await sleep(250);
      await serveRead(callbackId, tdu);
    };

    const error = await failure(handle.load());
    expect(error).toMatchObject({ type: ErrorType.Management, code: ExceptionCode.Timeout });
    expect(pair.client.leases.outstandingReads).toBe(0);
    expect(pair.client.getRuntimeMetrics().pendingRequests).toBe(0);

    await sleep(300); // the late replies arrive and are ignored
    delete (leases as { serveRead?: unknown }).serveRead;
    expect(floats(await handle.load())).toEqual(floats(tensor));
  });

  it("fail with TransferFailed when a reply has an age other than 0", async () => {
    const pair = await startPair();
    const tensor = counting([2, 3]);
    const id = pair.server.leases.registerOwnedLease(tensor, { idle: true });
    const sendReply = pair.server.sendReply.bind(pair.server);
    pair.server.sendReply = ((action: EpPacketReply, callbackId: number, ...args: unknown[]) =>
      action === EpPacketReply.Completed
        ? sendReply(action, callbackId, u64(5n), ...args.slice(1))
        : sendReply(action, callbackId, ...args)) as typeof pair.server.sendReply;

    const error = await failure(holdOnClient(pair, id, tensor).load());
    expect(error).toMatchObject({ type: ErrorType.Management, code: ExceptionCode.TransferFailed });
    expect(error.message).toBe("Lease 1 was answered with age 5; a lease has one revision, 0.");
  });

  it("fail with TransferFailed when a read fails", async () => {
    const pair = await startPair();
    const tensor = counting([2, 3]);
    const handle = holdOnClient(pair, 7, tensor); // the node owns no lease 7
    const error = await failure(handle.load());
    expect(error).toMatchObject({ code: ExceptionCode.TransferFailed });
    expect(error.message).toBe("Lease 7 could not be read: Lease 7 is not held on this connection.");
  });

  it("refuse a region outside the head locally", async () => {
    const pair = await startPair();
    const handle = holdOnClient(pair, 1, counting([2, 3]));
    expect((await failure(handle.getRegion([0, 0], [3, 3]))).message).toBe(
      "Lease 1 is Tensor<Float32>[2,3] and has no region of size [3,3] at offset [0,0].",
    );
  });
});

describe("LeaseEnded", () => {
  it("from the owner fails a load in progress with TransferFailed", async () => {
    const pair = await startPair();
    EpConnection.StaleFlushPollMs = 10;
    pair.server.stateDeliveryBound = 1024;
    const fake = fakeUnsent(pair.server);
    const tensor = counting([8, 8]);
    const id = pair.server.leases.registerOwnedLease(tensor, { idle: true });
    const handle = holdOnClient(pair, id, tensor);

    fake.unsent = 1000;
    const load = handle.load();
    await waitFor(() => pair.server.leases.waitingReads > 0, "the reads to wait");
    pair.server.leases.endOwnedLeases([id], { notify: true });

    const error = await failure(load);
    expect(error).toMatchObject({ code: ExceptionCode.TransferFailed, message: "Lease 1 ended (released)." });
    expect(handle.isEnded).toBe(true);
    expect(pair.client.leases.outstandingReads).toBe(0);
    fake.unsent = 0;
    await sleep(50);
    expect(pair.client.getRuntimeMetrics().pendingRequests).toBe(0);
  });

  it("from the holder releases the owner's lease", async () => {
    const pair = await startPair();
    const tensor = counting([2, 3]);
    const id = pair.server.leases.registerOwnedLease(tensor, { idle: true });
    expect(pair.server.leases.ownedResultBytes).toBe(24);
    const handle = holdOnClient(pair, id, tensor);

    handle.release();
    expect(handle.isReleased).toBe(true);
    await waitFor(() => pair.server.leases.ownedCount === 0, "the release");
    expect(pair.server.leases.ownedResultBytes).toBe(0);
    handle.release(); // once
    expect(await failure(handle.load())).toMatchObject({
      code: ExceptionCode.TransferFailed,
      message: "Lease 1 was released.",
    });
  });

  it("from the holder ends an argument lease too: a read that waits and a later one are LeaseNotFound", async () => {
    const pair = await startPair();
    EpConnection.StaleFlushPollMs = 10;
    pair.server.stateDeliveryBound = 1024;
    const fake = fakeUnsent(pair.server);
    const call = {};
    const id = pair.server.leases.registerOwnedLease(counting([8, 8]), { call });

    // The holder is still reading the lease when it releases it.
    fake.unsent = 1000;
    const waiting = readRaw(pair, id, [0, 0], [8, 8]);
    await waitFor(() => pair.server.leases.waitingReads === 1, "the read to wait");
    pair.client.leases.sendLeaseEnded([id], null);
    await waitFor(() => !pair.server.leases.ownsLease(id), "the owner to end the lease");
    expect(pair.server.leases.ownedCount).toBe(0);

    fake.unsent = 0;
    expect(await failure(waiting)).toMatchObject({
      type: ErrorType.Management,
      code: ExceptionCode.LeaseNotFound,
      message: "Lease 1 is not held on this connection.",
    });
    expect(await failure(readRaw(pair, id, [0, 0], [1, 1]))).toMatchObject({
      type: ErrorType.Management,
      code: ExceptionCode.LeaseNotFound,
    });
    expect(pair.server.leases.waitingReads).toBe(0);
    // The call the lease belonged to goes on, and ends with nothing left to end.
    expect(pair.server.isConnected).toBe(true);
    expect(pair.server.leases.endCallLeases(call)).toEqual([]);
  });

  it("is not sent for an argument handle, which ends with its call", async () => {
    const pair = await startPair();
    const tensor = counting([2, 3]);
    const call = {};
    const id = pair.client.leases.registerOwnedLease(tensor, { call });
    const handle = pair.server.leases.createHandle(new LeaseRef(id, TensorHead.of(tensor)), "argument");

    handle.release();
    await sleep(100);
    expect(pair.client.leases.ownsLease(id)).toBe(true);

    expect(pair.client.leases.endCallLeases(call)).toEqual([id]);
    expect(pair.client.leases.ownsLease(id)).toBe(false);
  });

  it("is sent when the caller gives up, ending the node's handles", async () => {
    const pair = await startPair();
    const tensor = counting([2, 3]);
    const call = {};
    const id = pair.client.leases.registerOwnedLease(tensor, { call });
    const handle = pair.server.leases.createHandle(new LeaseRef(id, TensorHead.of(tensor)), "argument");

    pair.client.leases.endCallLeases(call, { giveUp: true });
    await waitFor(() => handle.isEnded, "the node to see the end");
    expect(handle.endCode).toBeNull();
    expect(await failure(handle.getRegion([0, 0], [1, 1]))).toMatchObject({ code: ExceptionCode.TransferFailed });
  });

  it("ignores ids it does not know, and a notification it cannot read", async () => {
    const pair = await startPair();
    const tensor = counting([2, 3]);
    const id = pair.server.leases.registerOwnedLease(tensor, { idle: true });
    const handle = holdOnClient(pair, id, tensor);

    const send = (value: Uint8Array): void =>
      pair.client.send(EpPacket.composeNotification(EpPacketNotification.LeaseEnded, value));
    send(composeLeaseEnded([99, 100], null)); // 99: the node's parity, not live; 100: the client's own
    send(composeLeaseEnded([5], 1234)); // an unknown code
    send(new Uint8Array([0x4a, 0x01, 0x00])); // not [Leases, Code]

    await sleep(100);
    expect(pair.client.isConnected).toBe(true);
    expect(pair.server.leases.ownedCount).toBe(1);
    expect(floats(await handle.load())).toEqual(floats(tensor));
  });
});

describe("idle deadlines", () => {
  it("end a result lease nobody reads with LeaseEnded Timeout", async () => {
    const pair = await startPair();
    pair.server.leaseIdleTimeout = 100;
    const tensor = counting([2, 3]);
    const id = pair.server.leases.registerOwnedLease(tensor, { idle: true });
    const handle = holdOnClient(pair, id, tensor);

    await waitFor(() => handle.isEnded, "the idle timeout");
    expect(handle.endCode).toBe(ExceptionCode.Timeout);
    expect(pair.server.leases.ownedCount).toBe(0);
    expect(await failure(handle.load())).toMatchObject({
      code: ExceptionCode.TransferFailed,
      message: "Lease 1 ended (Timeout).",
    });
  });

  it("start again with each read reply, and stop while a read waits or a call names the lease", async () => {
    const pair = await startPair();
    EpConnection.StaleFlushPollMs = 10;
    pair.server.leaseIdleTimeout = 150;
    pair.server.stateDeliveryBound = 1024;
    const fake = fakeUnsent(pair.server);
    const tensor = counting([8, 8]);
    const id = pair.server.leases.registerOwnedLease(tensor, { idle: true });

    for (let i = 0; i < 4; i++) {
      await sleep(75);
      await readRaw(pair, id, [i, 0], [1, 8]);
    }
    expect(pair.server.leases.ownsLease(id)).toBe(true);

    // A read waiting behind the guard keeps it.
    fake.unsent = 1000;
    const waiting = readRaw(pair, id, [0, 0], [8, 8]);
    await sleep(250);
    expect(pair.server.leases.ownsLease(id)).toBe(true);
    fake.unsent = 0;
    await waiting;

    // So does a call in progress that names it as a return to owner.
    const done = pair.server.leases.nameInCall([id]);
    expect(pair.server.leases.resolveReturned(id)).toStrictEqual(tensor);
    await sleep(250);
    expect(pair.server.leases.ownsLease(id)).toBe(true);
    done();
    await waitFor(() => !pair.server.leases.ownsLease(id), "the deadline after the call");
    expect(pair.server.leases.resolveReturned(id)).toBeNull();
  });

  it("do not apply to argument leases", async () => {
    const pair = await startPair();
    pair.client.leaseIdleTimeout = 50;
    const id = pair.client.leases.registerOwnedLease(counting([2]), { call: {} });
    await sleep(150);
    expect(pair.client.leases.ownsLease(id)).toBe(true);
  });
});

describe("owner bounds", () => {
  it("refuse result leases past maximumLeasedBytes, maximumLeases and the warehouse's bound", async () => {
    const pair = await startPair();
    const leases = pair.server.leases;
    pair.server.maximumLeasedBytes = 100;
    leases.registerOwnedLease(counting([16]), { idle: true }); // 64 bytes
    expect(() => leases.registerOwnedLeases([counting([4]), counting([8])], { idle: true })).toThrow(
      RemoteParserLimitException,
    );
    expect(leases.ownedCount).toBe(1); // none of the two

    pair.server.maximumLeasedBytes = 0;
    pair.server.maximumLeases = 2;
    leases.registerOwnedLease(counting([1]), { idle: true });
    expect(() => leases.registerOwnedLease(counting([1]), { idle: true })).toThrow(/maximumLeases \(2\)/);
    // An argument lease counts against neither.
    leases.registerOwnedLease(counting([1000]), { call: {} });

    pair.server.maximumLeases = 0;
    pair.warehouse.configuration.maximumLeasedBytes = 80;
    expect(() => leases.registerOwnedLease(counting([4]), { idle: true })).toThrow(/process past maximumLeasedBytes \(80\)/);
  });

  it("copy a result lease when it is registered, unless leaseCopies is none", async () => {
    const pair = await startPair();
    expect(pair.server.leaseCopies).toBe("results");
    const tensor = counting([2, 3]);
    const id = pair.server.leases.registerOwnedLease(tensor, { idle: true });
    (tensor.data as Float32Array).fill(-1);
    const read = (await readRaw(pair, id, [0, 0], [2, 3])) as unknown[];
    expect(floats(read[1] as Tensor)).toEqual([0, 1, 2, 3, 4, 5]);

    pair.server.leaseCopies = "none";
    const kept = counting([2, 3]);
    const byReference = pair.server.leases.registerOwnedLease(kept, { idle: true });
    (kept.data as Float32Array).fill(-1);
    const second = (await readRaw(pair, byReference, [0, 0], [2, 3])) as unknown[];
    expect(floats(second[1] as Tensor)).toEqual([-1, -1, -1, -1, -1, -1]);
  });

  it("copy an argument lease only when leaseCopies is all, and never a tensor already converted", async () => {
    const pair = await startPair();
    const copies = (tensor: Tensor, ownership: { call: object } | { idle: true }, converted = false): number => {
      const copyRegion = vi.spyOn(tensor, "copyRegion");
      const id = pair.server.leases.registerOwnedLease(tensor, ownership, converted ? { converted: new Set([tensor]) } : {});
      pair.server.leases.endOwnedLeases([id]);
      return copyRegion.mock.calls.length;
    };
    const call = {};
    expect(copies(counting([2, 3]), { call })).toBe(0);
    expect(copies(counting([2, 3]), { idle: true })).toBe(1);
    expect(copies(counting([2, 3]), { idle: true }, true)).toBe(0);
    pair.server.leaseCopies = "all";
    expect(copies(counting([2, 3]), { call })).toBe(1);
    expect(copies(counting([2, 3]), { call }, true)).toBe(0);
    pair.server.leaseCopies = "none";
    expect(copies(counting([2, 3]), { call })).toBe(0);
    expect(copies(counting([2, 3]), { idle: true })).toBe(0);
  });

  it("register all of a message's leases or none, when a copy or an id fails", async () => {
    const pair = await startPair();
    pair.server.leaseCopies = "all";
    const leases = pair.server.leases;
    const a = counting([4, 4]);
    const b = counting([8, 8]);
    b.copyRegion = () => {
      throw new RangeError("Array buffer allocation failed");
    };
    expect(() => leases.registerOwnedLeases([a, b], { idle: true })).toThrow("Array buffer allocation failed");
    expect(leases.ownedCount).toBe(0);
    expect(leases.ownedResultBytes).toBe(0);

    // An id that cannot be given after the first was: the first is taken back.
    pair.server.leaseCopies = "none";
    pair.warehouse.configuration.maximumLeasedBytes = 1024;
    const internals = leases as unknown as { allocateId(): number };
    const allocateId = internals.allocateId.bind(leases);
    let given = 0;
    internals.allocateId = () => {
      if (given++ === 1) throw new RangeError("Every lease id of this side is live.");
      return allocateId();
    };
    expect(() => leases.registerOwnedLeases([a, counting([8, 8])], { idle: true })).toThrow("Every lease id");
    expect(leases.ownedCount).toBe(0);
    expect(leases.ownedResultBytes).toBe(0);
    // Its bytes left the process bound too: 1024 bytes fit again.
    internals.allocateId = allocateId;
    expect(leases.registerOwnedLeases([counting([16, 16])], { idle: true })).toHaveLength(1);
  });

  it("refuse registration on a connection that has closed", async () => {
    const pair = await startPair();
    pair.client.close();
    await waitFor(() => !pair.server.isConnected, "the node's close");
    expect(() => pair.server.leases.registerOwnedLease(counting([2, 3]), { idle: true })).toThrow(
      expect.objectContaining({ code: ExceptionCode.TransferFailed, message: "The connection has closed." }),
    );
    expect(pair.server.leases.ownedCount).toBe(0);
  });
});

describe("loading the leased values of a call", () => {
  it("loads a result, releasing each lease, or refuses it above maximumResultLoad", async () => {
    const pair = await startPair();
    const a = counting([4, 4]);
    const b = counting([2, 2]);
    let ids = pair.server.leases.registerOwnedLeases([a, b], { idle: true });
    let handles = [holdOnClient(pair, ids[0], a), holdOnClient(pair, ids[1], b)];

    const tensors = await pair.client.leases.loadResult(handles);
    expect(tensors.map(floats)).toEqual([floats(a), floats(b)]);
    await waitFor(() => pair.server.leases.ownedCount === 0, "the releases");

    pair.client.maximumResultLoad = 64;
    ids = pair.server.leases.registerOwnedLeases([a, b], { idle: true });
    handles = [holdOnClient(pair, ids[0], a), holdOnClient(pair, ids[1], b)];
    expect(await failure(pair.client.leases.loadResult(handles))).toMatchObject({
      type: ErrorType.Management,
      code: ExceptionCode.ParserLimitExceeded,
    });
    await waitFor(() => pair.server.leases.ownedCount === 0, "the releases");
  });

  it("loads arguments after admitting them against maximumArgumentLoad", async () => {
    const pair = await startPair();
    const tensor = counting([4, 4]); // 64 bytes
    const call = {};
    const id = pair.client.leases.registerOwnedLease(tensor, { call });
    const handle = pair.server.leases.createHandle(new LeaseRef(id, TensorHead.of(tensor)), "argument");

    const { tensors, admission } = await pair.server.leases.loadArguments([handle]);
    expect(floats(tensors[0])).toEqual(floats(tensor));
    expect(admission.bytes).toBe(64);
    expect(pair.server.leases.admittedArgumentLoad).toBe(64);
    admission.release();
    pair.server.leases.endHandles([handle]);
    expect(pair.server.leases.admittedArgumentLoad).toBe(0);
    expect(handle.isReleased).toBe(true);
    await sleep(50);
    expect(pair.client.leases.ownsLease(id)).toBe(true); // nothing was sent
  });

  it("admits argument load first come first served, refusing more than the bound and timing out a wait", async () => {
    const pair = await startPair();
    pair.server.maximumArgumentLoad = 150;
    pair.server.leaseStallTimeout = 100;
    const leases = pair.server.leases;

    expect(await failure(leases.admitArguments(151))).toMatchObject({
      type: ErrorType.Management,
      code: ExceptionCode.ParserLimitExceeded,
    });

    const first = await leases.admitArguments(100);
    expect(await failure(leases.admitArguments(100))).toMatchObject({
      type: ErrorType.Management,
      code: ExceptionCode.Timeout,
    });

    const waiting = leases.admitArguments(100);
    const later = leases.admitArguments(10); // behind the one waiting, though it would fit
    const state = watch(later);
    await sleep(20);
    expect(state.settled).toBe(false);
    first.release();
    first.release(); // once
    expect((await waiting).bytes).toBe(100);
    expect((await later).bytes).toBe(10);
    expect(leases.admittedArgumentLoad).toBe(110);
  });

  it("admits argument load against the process bound too, across connections, first come first served", async () => {
    const pair = await startPair();
    const second = await EpConnection.connect(`ws://127.0.0.1:${pair.listener.port}`, new Warehouse());
    open.unshift(async () => second.close());
    await waitFor(
      () => pair.listener.connections.size === 2 && [...pair.listener.connections].every((end) => end.isAuthenticated),
      "the second connection",
    );
    const other = [...pair.listener.connections].find((end) => end !== pair.server)!;
    pair.warehouse.configuration.maximumArgumentLoad = 150;
    pair.server.leaseStallTimeout = 100;
    other.leaseStallTimeout = 100;
    const a = pair.server.leases;
    const b = other.leases;

    // Alone above the process bound: refused at once, on any connection.
    expect(await failure(b.admitArguments(151))).toMatchObject({
      type: ErrorType.Management,
      code: ExceptionCode.ParserLimitExceeded,
      message: "The leased arguments of the call are 151 bytes, above maximumArgumentLoad of this process (150).",
    });

    const first = await a.admitArguments(100);
    expect(a.processArgumentLoad).toBe(100);
    expect(b.processArgumentLoad).toBe(100);
    // It fits its own connection and not the process: it waits, and times out.
    expect(await failure(b.admitArguments(100))).toMatchObject({
      type: ErrorType.Management,
      code: ExceptionCode.Timeout,
      message: "The call waited 100 ms for 100 bytes of argument load.",
    });
    expect(b.admittedArgumentLoad).toBe(0);
    expect(a.processArgumentLoad).toBe(100);

    const waiting = b.admitArguments(100);
    const later = a.admitArguments(10); // behind the one waiting, though it would fit
    const state = watch(later);
    await sleep(20);
    expect(state.settled).toBe(false);
    first.release();
    first.release(); // once
    expect((await waiting).bytes).toBe(100);
    const small = await later;
    expect(small.bytes).toBe(10);
    expect(a.processArgumentLoad).toBe(110);
    expect(a.admittedArgumentLoad).toBe(10);
    expect(b.admittedArgumentLoad).toBe(100);

    // A connection that closes gives back what the process counted for it.
    const behind = a.admitArguments(60);
    const behindState = watch(behind);
    await sleep(20);
    expect(behindState.settled).toBe(false);
    second.close();
    expect((await behind).bytes).toBe(60);
    expect(a.processArgumentLoad).toBe(70);
    small.release();
    expect(a.processArgumentLoad).toBe(60);

    // 0 is no bound.
    pair.warehouse.configuration.maximumArgumentLoad = 0;
    expect((await a.admitArguments(100_000)).bytes).toBe(100_000);
  });
});

describe("sessions", () => {
  it("make every handle dead at the close, even after the same connection object reconnects", async () => {
    const pair = await startPair();
    const tensor = counting([2, 3]);
    const id = pair.server.leases.registerOwnedLease(tensor, { idle: true });
    const handle = holdOnClient(pair, id, tensor);
    await handle.load();
    expect(pair.client.leases.isSessionHandle(handle)).toBe(true);

    pair.server.close();
    await waitFor(() => !pair.client.isConnected, "the client to see the close");
    expect(handle.isDead).toBe(true);
    expect(pair.client.leases.isSessionHandle(handle)).toBe(false);
    expect(await failure(handle.load())).toMatchObject({
      code: ExceptionCode.TransferFailed,
      message: "Lease 1 belongs to a session that has closed.",
    });
    expect(await failure(handle.getRegion([0, 0], [1, 1]))).toMatchObject({ code: ExceptionCode.TransferFailed });

    await pair.client.reconnect();
    await waitFor(() => pair.listener.connections.size === 1, "the new session");
    const server = [...pair.listener.connections][0];
    await waitFor(() => server.isAuthenticated, "the new session's handshake");
    // The new session allocates from the start: lease 1 again, which the old handle must not end.
    expect(server.leases.registerOwnedLease(tensor, { idle: true })).toBe(1);
    handle.release();
    await sleep(100);
    expect(server.leases.ownsLease(1)).toBe(true);
    expect(() => pair.client.leases.ownedLeaseRef(1)).toThrow();
  });

  it("fail a load in flight with TransferFailed at the close", async () => {
    const pair = await startPair();
    EpConnection.StaleFlushPollMs = 10;
    pair.server.stateDeliveryBound = 1024;
    const fake = fakeUnsent(pair.server);
    const tensor = counting([8, 8]);
    const id = pair.server.leases.registerOwnedLease(tensor, { idle: true });
    const handle = holdOnClient(pair, id, tensor);
    fake.unsent = 1000;
    const load = handle.load();
    await waitFor(() => pair.server.leases.waitingReads > 0, "the reads to wait");
    pair.client.close();
    expect(await failure(load)).toMatchObject({ code: ExceptionCode.TransferFailed, message: "Connection closed." });
    expect(pair.client.leases.outstandingReads).toBe(0);
    await waitFor(() => pair.server.leases.ownedCount === 0 && pair.server.leases.waitingReads === 0, "the node");
  });
});

describe("forwarding leases", () => {
  it("serve reads from a handle on another connection, and pass its end on", async () => {
    // origin <- relay -> holder: the relay holds a lease of the origin and leases it on.
    const origin = await startPair();
    const holder = await startPair();
    const upstream = origin.client;
    const downstream = holder.client;

    const tensor = counting([4, 8]);
    const id = origin.server.leases.registerOwnedLease(tensor, { idle: true });
    const upstreamHandle = upstream.leases.createHandle(new LeaseRef(id, TensorHead.of(tensor)), "result");

    const forwarded = downstream.leases.registerOwnedLease(upstreamHandle, { idle: true });
    expect(forwarded).toBe(2);
    expect(downstream.leases.ownedResultBytes).toBe(0); // a forwarding lease holds no elements
    const handle = holder.server.leases.createHandle(downstream.leases.ownedLeaseRef(forwarded), "result");

    expect(floats(await handle.getRegion([1, 2], [2, 3]))).toEqual([10, 11, 12, 18, 19, 20]);
    expect(floats(await handle.load())).toEqual(floats(tensor));

    // The origin ends its lease: the relay's forwarding lease ends, and the holder is told.
    origin.server.leases.endOwnedLeases([id], { code: ExceptionCode.Timeout });
    await waitFor(() => handle.isEnded, "the end to reach the holder");
    expect(handle.endCode).toBe(ExceptionCode.Timeout);
    expect(downstream.leases.ownedCount).toBe(0);
  });

  it("release the handle they read when they end", async () => {
    const origin = await startPair();
    const holder = await startPair();
    const tensor = counting([2, 2]);
    const id = origin.server.leases.registerOwnedLease(tensor, { idle: true });
    const upstreamHandle = origin.client.leases.createHandle(new LeaseRef(id, TensorHead.of(tensor)), "result");
    const forwarded = holder.client.leases.registerOwnedLease(upstreamHandle, { idle: true });
    const handle = holder.server.leases.createHandle(holder.client.leases.ownedLeaseRef(forwarded), "result");

    handle.release();
    await waitFor(() => origin.server.leases.ownedCount === 0, "the release to reach the origin");
    expect(upstreamHandle.isReleased).toBe(true);
  });
});

describe("settings", () => {
  it("have the defaults of the document and are taken from the options", async () => {
    const connection = new EpConnection();
    expect(connection.maximumArgumentLoad).toBe(256 * 1024 * 1024);
    expect(connection.maximumResultLoad).toBe(256 * 1024 * 1024);
    expect(connection.maximumLeasedBytes).toBe(256 * 1024 * 1024);
    expect(connection.maximumLeases).toBe(1024);
    expect(connection.leaseIdleTimeout).toBe(60_000);
    expect(connection.maximumPendingLeaseReads).toBe(64);
    expect(connection.leaseCopies).toBe("results");
    expect(connection.leaseReadWindow).toBe(4);
    expect(connection.leaseStallTimeout).toBe(30_000);
    expect(connection.inlineTensorLimit).toBe(0);
    expect(new Warehouse().configuration.maximumLeasedBytes).toBe(1024 * 1024 * 1024);
    expect(new Warehouse().configuration.maximumArgumentLoad).toBe(1024 * 1024 * 1024);

    const pair = await startPair({
      options: { inlineTensorLimit: 1000, maximumLeases: 3, leaseIdleTimeout: 5, leaseStallTimeout: 7 },
    });
    expect(pair.client.inlineTensorLimit).toBe(1000);
    expect(pair.client.maximumLeases).toBe(3);
    expect(pair.client.leaseIdleTimeout).toBe(5);
    expect(pair.client.leaseStallTimeout).toBe(7);
  });
});
