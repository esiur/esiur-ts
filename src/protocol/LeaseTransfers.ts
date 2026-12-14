import type { AsyncReply } from "../core/AsyncReply.js";
import { AsyncException } from "../core/AsyncException.js";
import { ErrorType } from "../core/ErrorType.js";
import { ExceptionCode } from "../core/ExceptionCode.js";
import type { RaggedTensor } from "../data/RaggedTensor.js";
import { Tensor } from "../data/Tensor.js";
import { TensorChunks, type TensorBox } from "../data/TensorChunks.js";
import type { TensorHead } from "../data/TensorHead.js";
import { TruIdentifier } from "../data/TruIdentifier.js";

// Copying a leased tensor out as a Blob or a ReadableStream, and a pull stream of byte chunks
// into a Blob (docs/file-transfer.md, decision 6): the chunk loop every application would
// otherwise write.

/** What the helpers need of a handle. */
export interface ReadableLease {
  readonly head: TensorHead;
  readonly connection: { readonly chunkBytes: number; readonly leaseReadWindow: number };
  readonly isLoaded: boolean;
  getRegion(offset: readonly number[], size: readonly number[], signal?: AbortSignal): AsyncReply<Tensor>;
  load(): AsyncReply<Tensor | RaggedTensor>;
  release(): void;
}

/** Options of {@link TensorLease.toBlob} and {@link streamToBlob}. */
export interface BlobTransferOptions {
  /** The media type of the Blob. */
  type?: string;
  /**
   * Called after each chunk is in place, in order, with the bytes so far and the bytes in total:
   * `null` for a stream whose length was not given.
   */
  onProgress?: (doneBytes: number, totalBytes: number | null) => void;
  /** Stops the transfer: it fails with Management `Cancelled`, and no more is read. */
  signal?: AbortSignal;
}

/** Options of {@link TensorLease.toBlob}. */
export interface LeaseBlobOptions extends BlobTransferOptions {
  /** Releases the lease when the transfer ends, done, failed or aborted. Default `true`. */
  release?: boolean;
}

/** Options of {@link TensorLease.toStream}. */
export interface LeaseStreamOptions {
  /** Releases the lease when the stream ends, is cancelled or fails. Default `true`. */
  release?: boolean;
}

/** Options of {@link streamToBlob}. */
export interface StreamBlobOptions extends BlobTransferOptions {
  /** The length, when the application knows it, for `onProgress`. */
  totalBytes?: number;
}

function cancelled(): AsyncException {
  return new AsyncException(ErrorType.Management, ExceptionCode.Cancelled, "The transfer was cancelled.");
}

function chunksOf(lease: ReadableLease): Iterator<TensorBox> {
  const head = lease.head;
  if (head.ragged)
    throw new TypeError(`${head.toString()} is a ragged value; only the elements of a tensor are copied out as bytes.`);
  const elementSize = head.byteLength / head.length;
  return TensorChunks.enumerate(new Array<number>(head.rank).fill(0), head.shape, elementSize, lease.connection.chunkBytes);
}

/**
 * The elements of a leased tensor as a `Blob`, as they travel: little-endian, row-major. Chunks
 * are read within the connection's read window, several at a time, and put in order as `Blob`
 * parts, so the whole is never one contiguous buffer here. The lease is released at the end,
 * whatever the end, unless `release` is false.
 */
export async function leaseToBlob(lease: ReadableLease, options: LeaseBlobOptions = {}): Promise<Blob> {
  const { type = "", onProgress, signal, release = true } = options;
  const inner = new AbortController();
  const stop = (): void => inner.abort();
  signal?.addEventListener("abort", stop, { once: true });
  try {
    if (signal?.aborted) throw cancelled();
    const total = lease.head.byteLength;
    if (lease.isLoaded) {
      const loaded = await lease.load();
      const bytes = (loaded as Tensor).toBytes();
      onProgress?.(bytes.length, total);
      return new Blob([bytes as Uint8Array<ArrayBuffer>], { type });
    }
    const chunks = chunksOf(lease);
    const window = Math.max(1, lease.connection.leaseReadWindow);
    const parts: Blob[] = [];
    await new Promise<void>((resolve, reject) => {
      const ready = new Map<number, Uint8Array>();
      let issued = 0;
      let written = 0;
      let inFlight = 0;
      let exhausted = false;
      let doneBytes = 0;
      let settled = false;
      const fail = (error: unknown): void => {
        if (settled) return;
        settled = true;
        inner.abort();
        reject(error);
      };
      inner.signal.addEventListener("abort", () => fail(cancelled()), { once: true });
      const issue = (): void => {
        while (!settled && !exhausted && inFlight < window) {
          const next = chunks.next();
          if (next.done) {
            exhausted = true;
            break;
          }
          const index = issued++;
          inFlight++;
          lease.getRegion(next.value.offset, next.value.size, inner.signal).then(
            (region) => {
              inFlight--;
              if (settled) return;
              ready.set(index, region.toBytes());
              // Assembled in order: a chunk waits for the ones before it.
              while (ready.has(written)) {
                const bytes = ready.get(written)!;
                ready.delete(written);
                written++;
                parts.push(new Blob([bytes as Uint8Array<ArrayBuffer>]));
                doneBytes += bytes.length;
                try {
                  onProgress?.(doneBytes, total);
                } catch {
                  /* a callback that throws does not stop the transfer */
                }
              }
              issue();
            },
            (error: unknown) => {
              inFlight--;
              fail(error);
            },
          );
        }
        if (!settled && exhausted && inFlight === 0) {
          settled = true;
          resolve();
        }
      };
      issue();
    });
    return new Blob(parts, { type });
  } finally {
    signal?.removeEventListener("abort", stop);
    inner.abort();
    if (release) lease.release();
  }
}

/**
 * The elements of a leased tensor as a `ReadableStream` of byte chunks, in order, read as the
 * consumer pulls: at most the connection's read window of chunks is read ahead, so a slow
 * consumer does not make the whole tensor wait in memory. Cancelling the stream stops the
 * reads; the lease is released when the stream ends, is cancelled or fails, unless `release`
 * is false.
 */
export function leaseToStream(lease: ReadableLease, options: LeaseStreamOptions = {}): ReadableStream<Uint8Array> {
  const { release = true } = options;
  const inner = new AbortController();
  const ahead = Math.max(1, lease.connection.leaseReadWindow);
  let chunks: Iterator<TensorBox> | null = null;
  let exhausted = false;
  let finished = false;
  const pending: Array<Promise<Uint8Array>> = [];
  const finish = (): void => {
    if (finished) return;
    finished = true;
    inner.abort();
    if (release) lease.release();
  };
  const fill = (): void => {
    chunks ??= chunksOf(lease);
    while (!exhausted && pending.length < ahead) {
      const next = chunks.next();
      if (next.done) {
        exhausted = true;
        break;
      }
      const read = Promise.resolve(lease.getRegion(next.value.offset, next.value.size, inner.signal)).then((region) =>
        region.toBytes(),
      );
      // A read left behind by a cancel is not an unhandled rejection.
      read.catch(() => undefined);
      pending.push(read);
    }
  };
  return new ReadableStream<Uint8Array>(
    {
      pull: async (controller) => {
        try {
          if (lease.isLoaded && !chunks) {
            const loaded = (await lease.load()) as Tensor;
            controller.enqueue(loaded.toBytes());
            finish();
            controller.close();
            return;
          }
          fill();
          const read = pending.shift();
          if (!read) {
            finish();
            controller.close();
            return;
          }
          const bytes = await read;
          if (finished) return;
          controller.enqueue(bytes);
          fill();
        } catch (error) {
          finish();
          controller.error(error);
        }
      },
      cancel: () => finish(),
    },
    { highWaterMark: 0 },
  );
}

function itemBytes(item: unknown): Uint8Array {
  if (item instanceof Uint8Array) return item;
  if (item instanceof ArrayBuffer) return new Uint8Array(item);
  if (item instanceof Tensor && item.element === TruIdentifier.UInt8) return item.toBytes();
  if (Array.isArray(item)) return Uint8Array.from(item as number[]);
  throw new TypeError("A stream collected into a Blob gives bytes: a Uint8Array, a UInt8 tensor or an array of bytes.");
}

/**
 * Collects the items of a stream of byte chunks (a `[Stream]` function's `byte[]` items, in pull
 * or push mode) into a `Blob`, one part per item, in order. Aborting `signal` terminates the
 * stream and fails with Management `Cancelled`.
 */
export async function streamToBlob(stream: AsyncIterable<unknown>, options: StreamBlobOptions = {}): Promise<Blob> {
  const { type = "", onProgress, signal, totalBytes } = options;
  if (signal?.aborted) throw cancelled();
  const iterator = stream[Symbol.asyncIterator]();
  const stop = (): void => void iterator.return?.();
  signal?.addEventListener("abort", stop, { once: true });
  const parts: Blob[] = [];
  let doneBytes = 0;
  try {
    for (;;) {
      const next = await iterator.next();
      if (signal?.aborted) throw cancelled();
      if (next.done) break;
      const bytes = itemBytes(next.value);
      parts.push(new Blob([bytes as Uint8Array<ArrayBuffer>]));
      doneBytes += bytes.length;
      try {
        onProgress?.(doneBytes, totalBytes ?? null);
      } catch {
        /* a callback that throws does not stop the transfer */
      }
    }
  } catch (error) {
    await iterator.return?.();
    throw error;
  } finally {
    signal?.removeEventListener("abort", stop);
  }
  return new Blob(parts, { type });
}
