import { AsyncReply } from "../core/AsyncReply.js";
import { AsyncException } from "../core/AsyncException.js";
import { ErrorType } from "../core/ErrorType.js";
import { ExceptionCode } from "../core/ExceptionCode.js";
import { ProgressType } from "../core/ProgressType.js";
import { EpPacketRequest } from "../net/packets/EpPacketRequest.js";
import { EpPacketReply } from "../net/packets/EpPacketReply.js";
import { EpPacketNotification } from "../net/packets/EpPacketNotification.js";
import type { PlainTdu } from "../data/PlainTdu.js";
import { RaggedTensor, raggedOfHead } from "../data/RaggedTensor.js";
import { Tensor } from "../data/Tensor.js";
import { TensorHead } from "../data/TensorHead.js";
import { TensorSource } from "../data/TensorSource.js";
import { TensorChunks, type TensorBox } from "../data/TensorChunks.js";
import { TensorRegion, regionFits } from "../data/TensorRegion.js";
import { RemoteParserLimitException } from "../data/ParserGuard.js";
import { u64 } from "../data/widths.js";
import {
  LeaseErrors,
  LeaseRef,
  composeLeaseEnded,
  composeLeaseRegionRequest,
  parityOf,
  readLeaseEnded,
  readLeaseRegionRequest,
  readRegionReply,
  type LeaseParity,
  type LeaseRegionRequest,
} from "../data/Leases.js";
import type { EpConnection } from "./EpConnection.js";
import {
  leaseToBlob,
  leaseToStream,
  type LeaseBlobOptions,
  type LeaseStreamOptions,
} from "./LeaseTransfers.js";

// The lease tables of a connection (docs/tensor-arguments.md, "Owner: serving a lease",
// "Holder: loading a lease", "Implementation notes"): the leases this side owns, served with
// `GetLeaseRegion` behind the sender guard and ended by their call, their idle deadline or
// `LeaseEnded`; and the leases this side holds, read through handles in chunks within one
// read window per connection. Both belong to a session: a close clears them, and every handle
// of the closed session is dead from then on, even if the same connection object reconnects.
// The call flow (which tensors are leased, loading arguments and results, return to owner)
// uses the registration API at the end of `ConnectionLeases`.

/**
 * @internal What the lease tables need of their connection. The connection builds it with
 * closures over its private state.
 */
export interface LeaseHost {
  /** The connection the tables belong to. */
  readonly connection: EpConnection;
  /** The low bit of the ids this side allocates, from its role on the connection. */
  parity(): LeaseParity;
  /**
   * Whether the connection is open. Between its close and the next session nothing is
   * registered and nothing is sent (docs/tensor-arguments.md, "Failure, timeout and connection
   * loss").
   */
  isOpen(): boolean;
  /** Bytes handed to the socket and not written yet; 0 when the socket cannot tell. */
  unsentBytes(): number;
  /** Half of the socket's bound: the high mark of the slow-subscriber rule. */
  guardBound(): number;
  /** How often a guard with waiting reads looks at the socket again, in milliseconds. */
  drainPollMs(): number;
  /**
   * The owner's own bound on the bytes of one read: the smaller of this side's allocation
   * limit, half its packet limit and, encrypted, half its record limit. 0 is no bound.
   */
  ownReadBound(): number;
  /** The peer's `MaximumAllocationSize`; 0 is no limit. */
  remoteAllocation(): number;
  /**
   * Sends a request with a composed value and keeps it pending under its wire callback id.
   *
   * @throws when the connection cannot send
   */
  sendRequest(action: EpPacketRequest, value: Uint8Array): { callbackId: number; reply: AsyncReply };
  /** Forgets a pending request: a late reply to it is ignored as one to an unknown id is. */
  forgetRequest(callbackId: number): void;
  /** Sends a notification with a composed value. */
  sendNotification(action: EpPacketNotification, value: Uint8Array): void;
  /**
   * The warehouse configuration, which holds the process bounds: on result leases and on the
   * leased arguments of the calls in progress.
   */
  warehouseConfiguration(): { maximumLeasedBytes: number; maximumArgumentLoad: number } | undefined;
}

/**
 * Who a lease this side owns belongs to: a call (an argument lease, which ends with the call
 * and has no idle deadline), or nobody (a result lease, which ends when the holder releases
 * it, by its idle deadline or at the close).
 */
export type LeaseOwnership = { readonly call: object } | { readonly idle: true };

/**
 * Which tensors an owner copies when it leases them (docs/tensor-arguments.md, "LeaseCopies"). A
 * lease is a snapshot: every read of it gives the bytes the tensor had when it was registered.
 *
 * - `None`: every lease serves the owner's tensor by reference. A statement by the operator
 *   that no function of this node returns a tensor that anything else can change.
 * - `Results` (the default): a result lease is copied when it is registered; an argument lease
 *   serves the caller's own tensor by reference, and ends with the call.
 * - `All`: argument leases are copied too.
 */
export const LeaseCopies = {
  None: "none",
  Results: "results",
  All: "all",
} as const;
export type LeaseCopies = (typeof LeaseCopies)[keyof typeof LeaseCopies];

/**
 * The setting from what an option gives: one of the three values, or the boolean of the first
 * previews, where `true` is `All` and `false` is `None`.
 *
 * @throws RangeError for any other value
 */
export function leaseCopiesOf(value: LeaseCopies | boolean): LeaseCopies {
  if (value === true) return LeaseCopies.All;
  if (value === false) return LeaseCopies.None;
  if (value === LeaseCopies.None || value === LeaseCopies.Results || value === LeaseCopies.All) return value;
  throw new RangeError(`leaseCopies is "none", "results" or "all", not ${String(value)}.`);
}

/** Options of {@link ConnectionLeases.registerOwnedLeases}. */
export interface OwnedLeaseOptions {
  /**
   * Tensors among the sources that the library made itself while it converted the value to
   * send, such as the tensor of a list returned where a tensor is declared: the conversion is
   * the copy, and they are not copied again.
   */
  converted?: ReadonlySet<Tensor | RaggedTensor>;
  /**
   * The connection whose `maximumLeases` the leases count against, when it is not this one: a
   * relay's forwarding lease counts against the downstream connection that caused it.
   */
  countAgainst?: EpConnection;
  /**
   * Told the bytes served and the bytes of all the leases registered together, as reads of them
   * are answered (`EpCallOptions.onLeaseProgress`).
   */
  onProgress?: (servedBytes: number, totalBytes: number) => void;
}

/** Options of {@link TensorLease.load}. */
export interface LeaseLoadOptions {
  /** Called after every chunk with the bytes received and the bytes in total. */
  onProgress?: (doneBytes: number, totalBytes: number) => void;
}

/**
 * Argument bytes admitted against `maximumArgumentLoad` (docs/tensor-arguments.md, "Node",
 * step 4). They stay admitted until the call ends, when {@link release} is called.
 */
export interface LeaseAdmission {
  readonly bytes: number;
  release(): void;
}

/** Elements a tensor of this library holds at most, as for a property load. */
const MaximumLoadedElements = 0x7fff_ffff;
/** Bytes a region reply carries besides the elements: the list, the age and the descriptor. */
const RegionReplyOverhead = 64;
/** A lease id is a `UInt32`. */
const MaximumLeaseId = 0xffff_ffff;

function startTimer(callback: () => void, ms: number): ReturnType<typeof setTimeout> {
  const timer = setTimeout(callback, ms);
  (timer as { unref?: () => void }).unref?.();
  return timer;
}

function transferFailed(message: string): AsyncException {
  return new AsyncException(ErrorType.Management, ExceptionCode.TransferFailed, message);
}

/** The error of a read for a call that has ended at its deadline. */
function readStopped(record: HeldRecord): AsyncException {
  return transferFailed(`A read of lease ${record.id} was stopped: the call has ended.`);
}

function codeName(code: number | null): string {
  if (code === null) return "released";
  const name = (ExceptionCode as unknown as Record<number, string | undefined>)[code];
  return name ?? String(code);
}

function elementSizeOf(head: TensorHead): number {
  return head.descriptor.elementSize;
}

function elementsOf(size: readonly number[]): number {
  let count = 1;
  for (const extent of size) count *= extent;
  return count;
}

function sameExtents(a: readonly number[], b: readonly number[]): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

/** A call waiting for its argument load to be admitted, by its connection and then by the process. */
interface ArgumentWait {
  readonly bytes: number;
  readonly reply: AsyncReply<LeaseAdmission>;
  /** The tables of the connection the call arrived on, and its session then. */
  readonly tables: ConnectionLeases;
  readonly session: LeaseSession;
  timer?: ReturnType<typeof setTimeout>;
  /** Admitted by its connection, and counted there. */
  counted: boolean;
}

/** What a process counts: the bounds are per warehouse, which is what a process shares. */
interface ProcessAccount {
  /** Bytes of the result leases of every connection. */
  bytes: number;
  /** Leased arguments being loaded or held by the calls in progress of every connection. */
  argumentBytes: number;
  /** Calls their connection admitted that wait for the process, first come first served. */
  readonly waiting: ArgumentWait[];
}

const processAccounts = new WeakMap<object, ProcessAccount>();

function processAccount(configuration: object | undefined): ProcessAccount | undefined {
  if (!configuration) return undefined;
  let account = processAccounts.get(configuration);
  if (!account) processAccounts.set(configuration, (account = { bytes: 0, argumentBytes: 0, waiting: [] }));
  return account;
}

// ---- owner ------------------------------------------------------------------------

/** A session: one connection from its opening to its close. */
class LeaseSession {
  ended = false;
}

interface OwnedLease {
  readonly id: number;
  readonly head: TensorHead;
  /**
   * The leased tensor, or `null` for a forwarding lease; for a ragged value its values tensor,
   * which the reads are served from (docs/tensor-ragged.md, "Leases").
   */
  readonly tensor: Tensor | null;
  /** The leased ragged value, given back by a return to owner; `null` for a tensor. */
  readonly ragged: RaggedTensor | null;
  /** The handle a forwarding lease reads from. */
  readonly forward: TensorLease | null;
  /** The source a lease is read from on demand (docs/file-transfer.md); never copied. */
  readonly source: TensorSource | null;
  /** The progress the leases registered together report, if asked for. */
  readonly progress: LeaseProgress | null;
  /** Bytes up to the highest offset served, for {@link progress}. */
  servedEnd: number;
  /** The call an argument lease belongs to; `null` for a lease with an idle deadline. */
  readonly call: object | null;
  /** Bytes counted against `maximumLeasedBytes` and the process bound. */
  readonly bytes: number;
  /** The tables whose `maximumLeases` this lease counts against, if any. */
  readonly countedBy: ConnectionLeases | null;
  /** Reads waiting or being answered. */
  readsInFlight: number;
  /** Calls in progress that name the lease as a return to owner. */
  namedBy: number;
  timer?: ReturnType<typeof setTimeout>;
  ended: boolean;
  /** Stops listening to the end of the forwarded handle. */
  unlisten?: () => void;
}

/** The progress of the leases of one call (`EpCallOptions.onLeaseProgress`). */
interface LeaseProgress {
  readonly total: number;
  served: number;
  readonly report: (servedBytes: number, totalBytes: number) => void;
}

/**
 * The bytes from the start of a lease to the end of a region, in row-major order: what has
 * been served when the reads go from the start, as a load plans them.
 */
function regionEndBytes(head: TensorHead, offset: readonly number[], size: readonly number[]): number {
  let last = 0;
  for (let i = 0; i < head.shape.length; i++) {
    if (size[i] === 0) return 0;
    last = last * head.shape[i] + offset[i] + size[i] - 1;
  }
  return (last + 1) * elementSizeOf(head);
}

/** A read waiting behind the sender guard. */
interface WaitingRead {
  readonly callbackId: number;
  readonly lease: OwnedLease;
  readonly offset: number[];
  readonly size: number[];
  /** What the reply adds to the unsent bytes, about. */
  readonly replyBytes: number;
  /** The elements, already read for a forwarding lease; `null` until the guard admits a copy. */
  readonly region: Tensor | null;
}

// ---- holder -----------------------------------------------------------------------

type HeldKind = "argument" | "result";

interface HeldRecord {
  readonly id: number;
  readonly head: TensorHead;
  readonly kind: HeldKind;
  readonly session: LeaseSession;
  readonly owner: ConnectionLeases;
  state: "live" | "released" | "ended";
  endCode: number | null;
  /** The whole value once loaded: a ragged value for a ragged head. */
  loaded: Tensor | RaggedTensor | null;
  loading: LeaseTransfer | null;
  /** The deadline of the call the lease is an argument of passed: only what is loaded is readable. */
  readsStopped: boolean;
  pins: number;
  releasePending: boolean;
  readonly transfers: Set<LeaseTransfer>;
  readonly endListeners: Set<(code: number | null) => void>;
}

/** Reading one box of a lease into one buffer, in chunks. */
class LeaseTransfer {
  readonly reply = new AsyncReply<Tensor>();
  finished = false;
  /** Reads sent and not answered, by callback id, with their stall timer. */
  readonly outstanding = new Map<number, ReturnType<typeof setTimeout> | undefined>();
  /**
   * The chunks not sent yet, planned one at a time as the window has room: a load of many
   * chunks keeps only the next one, never the whole plan.
   */
  chunks: Iterator<TensorBox> | null = null;
  /** The next chunk to send, taken ahead from {@link chunks}; null when none is left. */
  nextChunk: TensorBox | null = null;
  doneBytes = 0;
  readonly progress: Array<(doneBytes: number, totalBytes: number) => void> = [];

  /**
   * The destination, allocated when the first read is sent, not when the transfer is asked
   * for: a forwarded read that waits for the upstream window holds no buffer
   * (docs/tensor-arguments.md, "Relay", sizes).
   */
  buffer: Tensor | null = null;

  constructor(
    readonly record: HeldRecord,
    /** Keeps the handle reachable while it reads, so its finalizer does not release it. */
    readonly handle: TensorLease,
    readonly box: TensorBox,
    readonly totalBytes: number,
  ) {}
}

const records = new WeakMap<TensorLease, HeldRecord>();

/**
 * Bytes a result lease counts against `maximumLeasedBytes` and the process bound: the element
 * bytes, and for a ragged value its offsets too, its content length (docs/tensor-ragged.md, "Leases").
 */
function leasedBytesOf(head: TensorHead): number {
  return head.byteLength + (head.ragged?.contentLength ?? 0);
}

/**
 * What a load gives: the loaded tensor, or for a ragged lease the ragged value the load made of
 * it, which every caller of the same load shares.
 */
function wholeOf(record: HeldRecord, values: AsyncReply<Tensor>): AsyncReply<Tensor | RaggedTensor> {
  if (!record.head.ragged) return values as unknown as AsyncReply<Tensor | RaggedTensor>;
  const whole = new AsyncReply<Tensor | RaggedTensor>();
  values.then(
    (tensor) => {
      const ragged = record.head.ragged!;
      whole.trigger(record.loaded ?? raggedOfHead(ragged.descriptor, ragged.offsets, tensor));
    },
    (error: AsyncException) => whole.triggerError(error),
  );
  return whole;
}

const finalizer: FinalizationRegistry<HeldRecord> | null =
  typeof FinalizationRegistry === "function"
    ? new FinalizationRegistry<HeldRecord>((record) => record.owner.finalized(record))
    : null;

function recordOf(handle: TensorLease): HeldRecord {
  const record = records.get(handle);
  if (!record) throw new TypeError("Not a lease handle of this library.");
  return record;
}

/**
 * A tensor this side holds a lease on (docs/tensor-arguments.md, "Concepts", handle): the
 * head, and the elements read from the owner on demand. A function that declares a
 * `TensorLease` parameter, or a caller that asks for handles, gets one in place of a loaded
 * tensor.
 *
 * A handle belongs to the session it was received on. Once that session has closed it is dead:
 * reading it fails with `TransferFailed` and releasing it sends nothing, even if the same
 * connection object has reconnected. A result handle that is collected without being released
 * is released by a finalizer; the owner's idle timeout remains the guarantee.
 */
export class TensorLease {
  /** @internal Handles are made by their connection. */
  constructor(record: unknown) {
    records.set(this, record as HeldRecord);
  }

  /** The lease id the owner gave the tensor on this connection. */
  get leaseId(): number {
    return recordOf(this).id;
  }

  /** The element type and the shape of the leased tensor. */
  get head(): TensorHead {
    return recordOf(this).head;
  }

  /** The connection the lease was received on. */
  get connection(): EpConnection {
    return recordOf(this).owner.connection;
  }

  /** Whether the session the lease was received on has closed. */
  get isDead(): boolean {
    return recordOf(this).session.ended;
  }

  /** Whether this side released the lease. */
  get isReleased(): boolean {
    return recordOf(this).state === "released";
  }

  /** Whether the owner ended the lease, or the session closed. */
  get isEnded(): boolean {
    const record = recordOf(this);
    return record.state === "ended" || record.session.ended;
  }

  /** The code the owner ended the lease with: `null` for none, or while it is live. */
  get endCode(): number | null {
    return recordOf(this).endCode;
  }

  /** Whether the whole tensor has been loaded; reads are then answered from the copy. */
  get isLoaded(): boolean {
    return recordOf(this).loaded !== null;
  }

  /**
   * Reads a region of the tensor: one read, or the chunks of one box. Once the handle is
   * loaded, the region is copied from the loaded tensor. The result is the caller's own.
   *
   * @param signal @internal stops the read when it is aborted
   */
  getRegion(offset: readonly number[], size: readonly number[], signal?: AbortSignal): AsyncReply<Tensor> {
    // For a ragged lease the region is one of its values tensor (docs/tensor-ragged.md, "Leases").
    const record = recordOf(this);
    return record.owner.readRegion(record, this, offset, size, signal);
  }

  /**
   * Loads the whole tensor, in chunks of the connection's `chunkBytes`, in row-major order,
   * within the connection's read window. A second call while loading shares the load; a call
   * after it gives the loaded tensor. A ragged lease loads its values tensor and gives the
   * ragged value, with the offsets of its head (docs/tensor-ragged.md, "Leases"); the type
   * parameter names what the caller expects.
   */
  load<T extends Tensor | RaggedTensor = Tensor>(options: LeaseLoadOptions = {}): AsyncReply<T> {
    const record = recordOf(this);
    return record.owner.loadWhole(record, this, options) as unknown as AsyncReply<T>;
  }

  /**
   * Ends the lease: the owner may free the tensor. Sends `LeaseEnded` for a result lease of a
   * live session; an argument lease ends with its call and sends nothing. A loaded copy stays
   * readable.
   */
  release(): void {
    const record = recordOf(this);
    record.owner.release(record);
  }

  /**
   * The elements as a `Blob` (docs/file-transfer.md): chunks read within the connection's read
   * window, several at a time, put in order as `Blob` parts, never one contiguous buffer. The
   * lease is released when it ends, done, failed or aborted, unless `release` is false. An
   * aborted `signal` fails it with Management `Cancelled`.
   */
  toBlob(options: LeaseBlobOptions = {}): Promise<Blob> {
    return leaseToBlob(this, options);
  }

  /**
   * The elements as a `ReadableStream` of byte chunks, read as the consumer pulls, at most the
   * read window ahead. Cancelling it stops the reads; the lease is released when the stream
   * ends, unless `release` is false.
   */
  toStream(options: LeaseStreamOptions = {}): ReadableStream<Uint8Array> {
    return leaseToStream(this, options);
  }

  /** `Lease 2: Tensor<Float32>[2048,1024]`. */
  toString(): string {
    const record = recordOf(this);
    return `Lease ${record.id}: ${record.head.toString()}`;
  }
}

/**
 * The two lease tables of one connection (docs/tensor-arguments.md, "Implementation notes"):
 * the leases it owns, with the sender guard's queue of waiting reads, and the leases it holds,
 * with the read window shared by every load and handle read of the connection.
 *
 * @internal The connection owns one, as `connection.leases`.
 */
export class ConnectionLeases {
  private session = new LeaseSession();

  // ---- owner state ----
  private readonly owned = new Map<number, OwnedLease>();
  /** The next id to try, 0 before the first of the session. */
  private nextId = 0;
  /** Bytes of the result leases of this connection. */
  private leasedBytes = 0;
  /** Leases counted against this connection's `maximumLeases`. */
  private countedLeases = 0;
  private readonly waiting: WaitingRead[] = [];
  /** Reads holding a place against `maximumPendingLeaseReads`. */
  private pendingReads = 0;
  private drainTimer?: ReturnType<typeof setTimeout>;

  // ---- holder state ----
  private readonly held = new Map<number, HeldRecord>();
  private windowOutstanding = 0;
  /**
   * The transfers with chunks to send, in the order they started: a transfer leaves it in O(1)
   * when it fails, however many chunks it had left.
   */
  private readonly windowQueue = new Set<LeaseTransfer>();
  private admittedArgumentBytes = 0;
  /** Calls waiting for this connection's bound, first come first served. */
  private readonly admissions: ArgumentWait[] = [];
  /** Argument bytes of this session that the process counts. */
  private processArgumentBytes = 0;

  constructor(private readonly host: LeaseHost) {}

  /** The connection the tables belong to. */
  get connection(): EpConnection {
    return this.host.connection;
  }

  // ---- what tests and diagnostics read ----

  /** Leases this side owns. */
  get ownedCount(): number {
    return this.owned.size;
  }

  /** Leases this side holds and has neither released nor seen end. */
  get heldCount(): number {
    return this.held.size;
  }

  /** Bytes of the result leases this side owns on the connection. */
  get ownedResultBytes(): number {
    return this.leasedBytes;
  }

  /** Reads this side sent and has no reply to. */
  get outstandingReads(): number {
    return this.windowOutstanding;
  }

  /** Reads waiting behind the sender guard, and forwarded reads in progress. */
  get waitingReads(): number {
    return this.pendingReads;
  }

  /** Argument bytes admitted for the calls in progress. */
  get admittedArgumentLoad(): number {
    return this.admittedArgumentBytes;
  }

  /** Argument bytes the process has admitted for the calls in progress, on every connection. */
  get processArgumentLoad(): number {
    return processAccount(this.host.warehouseConfiguration())?.argumentBytes ?? 0;
  }

  /** Whether `leaseId` is a live lease this side owns. */
  ownsLease(leaseId: number): boolean {
    return this.owned.has(leaseId >>> 0);
  }

  /**
   * The session in progress, as a token: a message is taken against the session it arrived
   * on, and nothing of it reaches the next one (docs/tensor-arguments.md, "Failure, timeout and
   * connection loss"). Compare it with {@link isSession}.
   */
  get sessionToken(): object {
    return this.session;
  }

  /** Whether `token` is the session in progress, and the connection is still open. */
  isSession(token: object): boolean {
    return token === this.session && !this.session.ended && this.host.isOpen();
  }

  // ---- owner: registration ----

  /**
   * Registers leases this side owns, before the message naming them is queued, since a read
   * can arrive as soon as the head has (docs/tensor-arguments.md, "Sender: head or inline"). A
   * source is a tensor, copied or kept by reference as `leaseCopies` says (a result lease is
   * copied by default, an argument lease is not), or a handle this side holds on another
   * connection (a relay's forwarding lease), which holds no elements. Either all are registered
   * or none.
   *
   * @returns the lease ids, in the order of `sources`
   * @throws RemoteParserLimitException when the leases would pass `maximumLeasedBytes`,
   *   `maximumLeases` or the warehouse's `maximumLeasedBytes`; a node answers that with
   *   Execution `ParserLimitExceeded`, a caller fails with Management `ParserLimitExceeded`
   * @throws AsyncException `TransferFailed` for a dead or ended handle, and when the connection
   *   is not open: a lease registered then would outlive the session it was made for
   */
  registerOwnedLeases(
    sources: ReadonlyArray<Tensor | RaggedTensor | TensorLease | TensorSource>,
    ownership: LeaseOwnership,
    options: OwnedLeaseOptions = {},
  ): number[] {
    const connection = this.host.connection;
    if (this.session.ended || !this.host.isOpen()) throw transferFailed("The connection has closed.");
    const idle = "idle" in ownership;
    const call = "call" in ownership ? ownership.call : null;
    const countedBy = options.countAgainst ? options.countAgainst.leases : this;

    let bytes = 0;
    let counted = 0;
    const heads: TensorHead[] = [];
    for (const source of sources) {
      if (source instanceof TensorLease) {
        const record = recordOf(source);
        if (record.session.ended || record.state !== "live")
          throw transferFailed(`${source.toString()} is no longer live; it cannot be forwarded.`);
        heads.push(record.head);
        counted++;
      } else if (source instanceof TensorSource) {
        // A source holds no bytes: it counts as a lease and never against the leased bytes.
        heads.push(source.head);
        if (idle) counted++;
      } else if (source instanceof Tensor || source instanceof RaggedTensor) {
        const head = TensorHead.of(source);
        heads.push(head);
        if (idle) {
          // A ragged value counts its content length: the owner holds its offsets too.
          bytes += leasedBytesOf(head);
          counted++;
        }
      } else {
        throw new TypeError("A lease serves a tensor, a tensor source or a lease handle.");
      }
    }

    const maximumBytes = connection.maximumLeasedBytes;
    if (maximumBytes > 0 && this.leasedBytes + bytes > maximumBytes)
      throw new RemoteParserLimitException(
        `Leasing ${bytes} more bytes would take the result leases of this connection past ` +
          `maximumLeasedBytes (${maximumBytes}).`,
      );
    const configuration = this.host.warehouseConfiguration();
    const account = processAccount(configuration);
    const processBound = configuration?.maximumLeasedBytes ?? 0;
    if (account && processBound > 0 && account.bytes + bytes > processBound)
      throw new RemoteParserLimitException(
        `Leasing ${bytes} more bytes would take the result leases of this process past ` +
          `maximumLeasedBytes (${processBound}).`,
      );
    const maximumLeases = countedBy.connection.maximumLeases;
    if (counted > 0 && maximumLeases > 0 && countedBy.countedLeases + counted > maximumLeases)
      throw new RemoteParserLimitException(
        `${counted} more ${counted === 1 ? "lease" : "leases"} would take the connection past ` +
          `maximumLeases (${maximumLeases}).`,
      );

    // A lease is a snapshot (docs/tensor-arguments.md, "LeaseCopies"): a result lease is copied
    // unless the setting is `none`, an argument lease only when it is `all`. The copy is made
    // once, when the lease is created, and every copy before any table changes: one that fails
    // leaves nothing registered. A ragged value is copied whole, offsets and elements. A tensor
    // the library made while converting the value is already a copy.
    const mode = leaseCopiesOf(connection.leaseCopies);
    const copied = mode === LeaseCopies.All || (mode === LeaseCopies.Results && idle);
    // A source is never copied: it gives the same elements for as long as it is leased.
    const copies = sources.map((source) =>
      source instanceof TensorLease || source instanceof TensorSource
        ? null
        : !copied || options.converted?.has(source)
          ? source
          : source instanceof RaggedTensor
            ? source.copy()
            : source.copyRegion(new Array<number>(source.rank).fill(0), source.shape),
    );
    const tensors = copies.map((copy) => (copy instanceof RaggedTensor ? copy.values : copy));

    const progress: LeaseProgress | null = options.onProgress
      ? { total: heads.reduce((total, head) => total + head.byteLength, 0), served: 0, report: options.onProgress }
      : null;
    const registered: OwnedLease[] = [];
    try {
      sources.forEach((source, i) => {
        const forward = source instanceof TensorLease ? source : null;
        const leasedSource = source instanceof TensorSource ? source : null;
        const tensor = tensors[i];
        const leaseBytes = tensor && idle ? leasedBytesOf(heads[i]) : 0;
        const copy = copies[i];
        const lease: OwnedLease = {
          id: this.allocateId(),
          head: heads[i],
          tensor,
          ragged: copy instanceof RaggedTensor ? copy : null,
          forward,
          source: leasedSource,
          progress,
          servedEnd: 0,
          call,
          bytes: leaseBytes,
          countedBy: forward || (idle && (tensor || leasedSource)) ? countedBy : null,
          readsInFlight: 0,
          namedBy: 0,
          ended: false,
        };
        this.owned.set(lease.id, lease);
        registered.push(lease);
        this.leasedBytes += leaseBytes;
        if (account) account.bytes += leaseBytes;
        if (lease.countedBy) lease.countedBy.countedLeases++;
        if (forward) {
          // The upstream lease ending ends this one, and the holder is told with its code.
          const listener = (code: number | null): void => {
            if (lease.ended) return;
            this.endOwned(lease);
            this.sendLeaseEnded([lease.id], code);
          };
          const record = recordOf(forward);
          record.endListeners.add(listener);
          lease.unlisten = () => record.endListeners.delete(listener);
        }
        this.touch(lease);
      });
    } catch (error) {
      for (const lease of registered) this.unregister(lease);
      throw error;
    }
    return registered.map((lease) => lease.id);
  }

  /**
   * Takes back a lease {@link registerOwnedLeases} had registered when a later one of the same
   * call failed: no holder ever saw it, so nothing is sent, and a forwarding lease leaves the
   * handle it reads as it was.
   */
  private unregister(lease: OwnedLease): void {
    lease.ended = true;
    if (lease.timer !== undefined) clearTimeout(lease.timer);
    lease.timer = undefined;
    if (this.owned.get(lease.id) === lease) this.owned.delete(lease.id);
    this.leasedBytes -= lease.bytes;
    const account = processAccount(this.host.warehouseConfiguration());
    if (account) account.bytes = Math.max(0, account.bytes - lease.bytes);
    if (lease.countedBy) lease.countedBy.countedLeases--;
    lease.unlisten?.();
  }

  /** {@link registerOwnedLeases} for one source. */
  registerOwnedLease(source: Tensor | RaggedTensor | TensorLease | TensorSource, ownership: LeaseOwnership, options: OwnedLeaseOptions = {}): number {
    return this.registerOwnedLeases([source], ownership, options)[0];
  }

  /** What a composer writes for a lease this side owns: its id and head. */
  ownedLeaseRef(leaseId: number): LeaseRef {
    const lease = this.owned.get(leaseId >>> 0);
    if (!lease) throw new RangeError(LeaseErrors.leaseNotFound(leaseId));
    return new LeaseRef(lease.id, lease.head);
  }

  /**
   * The source of a live lease this side owns, named by a message as a return to owner: the
   * tensor, or the handle a forwarding lease reads. Its idle deadline starts again. `null` when
   * the lease is not live, which fails the message with `TransferFailed`.
   */
  resolveReturned(leaseId: number): Tensor | RaggedTensor | TensorLease | TensorSource | null {
    const lease = this.owned.get(leaseId >>> 0);
    if (!lease) return null;
    this.touch(lease);
    // A ragged lease gives back the ragged value, not its values tensor.
    return lease.ragged ?? lease.tensor ?? lease.source ?? lease.forward;
  }

  /**
   * Marks leases this side owns as named by a call in progress: they are not idle until the
   * returned function is called, at the call's ending reply, which starts their deadline
   * again. Ids that are not live are skipped.
   */
  nameInCall(leaseIds: readonly number[]): () => void {
    const named: OwnedLease[] = [];
    for (const id of leaseIds) {
      const lease = this.owned.get(id >>> 0);
      if (!lease) continue;
      lease.namedBy++;
      this.touch(lease);
      named.push(lease);
    }
    let done = false;
    return () => {
      if (done) return;
      done = true;
      for (const lease of named) {
        lease.namedBy--;
        if (!lease.ended) this.touch(lease);
      }
    };
  }

  /**
   * Ends the argument leases of a call, at its ending reply or the close, with no packet; when
   * the caller gives up, `LeaseEnded` is sent for them so a node still loading stops.
   *
   * @returns the ids that ended
   */
  endCallLeases(call: object, options: { giveUp?: boolean } = {}): number[] {
    const ended: number[] = [];
    for (const lease of [...this.owned.values()]) {
      if (lease.call !== call) continue;
      this.endOwned(lease);
      ended.push(lease.id);
    }
    if (options.giveUp && ended.length > 0) this.sendLeaseEnded(ended, null);
    return ended;
  }

  /**
   * Ends leases this side owns, as their owner. With `code`, or `notify`, the holder is told
   * with `LeaseEnded`.
   */
  endOwnedLeases(leaseIds: readonly number[], options: { notify?: boolean; code?: number | null } = {}): void {
    const ended: number[] = [];
    for (const id of leaseIds) {
      const lease = this.owned.get(id >>> 0);
      if (!lease) continue;
      this.endOwned(lease);
      ended.push(lease.id);
    }
    if ((options.notify || options.code != null) && ended.length > 0) this.sendLeaseEnded(ended, options.code ?? null);
  }

  /**
   * Sends `LeaseEnded` (docs/tensor-arguments.md, "Notification: LeaseEnded"). A connection
   * that cannot send has ended its leases anyway, so a failure is not reported.
   */
  sendLeaseEnded(leaseIds: readonly number[], code: number | null): void {
    if (leaseIds.length === 0 || this.session.ended || !this.host.isOpen()) return;
    try {
      this.host.sendNotification(EpPacketNotification.LeaseEnded, composeLeaseEnded(leaseIds, code, this.host.connection));
    } catch {
      /* the connection is gone, and its leases with it */
    }
  }

  private allocateId(): number {
    const first = this.host.parity() === 0 ? 2 : 1;
    let id = this.nextId === 0 || parityOf(this.nextId) !== parityOf(first) ? first : this.nextId;
    // Counts up by 2, wraps within the parity, skips live ids and never gives 0.
    for (let tries = 0; tries <= 0x8000_0000; tries++) {
      const candidate = id;
      id += 2;
      if (id > MaximumLeaseId) id = first;
      if (!this.owned.has(candidate)) {
        this.nextId = id;
        return candidate;
      }
    }
    throw new RangeError("Every lease id of this side is live.");
  }

  /**
   * Starts the idle deadline of a result or forwarding lease again
   * (docs/tensor-arguments.md, "Owner: serving a lease"). A lease with a read in flight, or
   * named by a call in progress, is never idle; an argument lease has no deadline.
   */
  private touch(lease: OwnedLease): void {
    if (lease.call !== null || lease.ended) return;
    if (lease.timer !== undefined) clearTimeout(lease.timer);
    lease.timer = undefined;
    const timeout = this.host.connection.leaseIdleTimeout;
    if (lease.readsInFlight > 0 || lease.namedBy > 0 || !(timeout > 0)) return;
    lease.timer = startTimer(() => {
      lease.timer = undefined;
      if (lease.ended || lease.readsInFlight > 0 || lease.namedBy > 0) return;
      this.endOwned(lease);
      this.sendLeaseEnded([lease.id], ExceptionCode.Timeout);
    }, timeout);
  }

  private endOwned(lease: OwnedLease): void {
    if (lease.ended) return;
    lease.ended = true;
    if (lease.timer !== undefined) clearTimeout(lease.timer);
    lease.timer = undefined;
    if (this.owned.get(lease.id) === lease) this.owned.delete(lease.id);
    this.leasedBytes -= lease.bytes;
    const account = processAccount(this.host.warehouseConfiguration());
    if (account) account.bytes = Math.max(0, account.bytes - lease.bytes);
    if (lease.countedBy) lease.countedBy.countedLeases--;
    lease.unlisten?.();
    // The end of a forwarding lease releases the result handle it reads. An argument handle
    // ends with the call it came with, which may still return it to its owner
    // (docs/tensor-arguments.md, "Relay"): it is left to that call.
    if (lease.forward && recordOf(lease.forward).kind === "result") lease.forward.release();
  }

  // ---- owner: serving reads ----

  /**
   * Answers `GetLeaseRegion` (docs/tensor-arguments.md, "Request: GetLeaseRegion"), at the
   * connection level: no warehouse, no managers, no journal lock, no ordering against
   * notifications.
   */
  async serveRead(callbackId: number, tdu: PlainTdu | null): Promise<void> {
    const session = this.session;
    let request: LeaseRegionRequest;
    try {
      if (!tdu) throw new Error("GetLeaseRegion has three items: LeaseId, Offset and Size.");
      request = await readLeaseRegionRequest(tdu.data, tdu.tduOffset);
    } catch (error) {
      if (session !== this.session) return;
      this.answerError(callbackId, ErrorType.Management, ExceptionCode.ParseError, error);
      return;
    }
    if (session !== this.session) return;
    this.admitRead(callbackId, request);
  }

  private admitRead(callbackId: number, request: LeaseRegionRequest): void {
    const { leaseId, offset, size } = request;
    const lease = this.owned.get(leaseId);
    if (!lease) {
      this.answerError(callbackId, ErrorType.Management, ExceptionCode.LeaseNotFound, LeaseErrors.leaseNotFound(leaseId));
      return;
    }
    if (!regionFits(lease.head.shape, offset, size)) {
      this.answerError(
        callbackId,
        ErrorType.Exception,
        ExceptionCode.RuntimeException,
        LeaseErrors.leaseRegion(leaseId, lease.head, offset, size),
      );
      return;
    }

    // Before any copy: the owner's own bound, then what the holder accepts in one value.
    const bytes = elementsOf(size) * elementSizeOf(lease.head);
    const own = this.host.ownReadBound();
    if (own > 0 && bytes > own) {
      this.answerError(
        callbackId,
        ErrorType.Exception,
        ExceptionCode.ParserLimitExceeded,
        `A region of ${bytes} bytes is above the ${own} bytes this side sends in one read.`,
      );
      return;
    }
    const remote = this.host.remoteAllocation();
    if (remote > 0 && bytes > remote) {
      this.answerError(
        callbackId,
        ErrorType.Exception,
        ExceptionCode.ParserLimitExceeded,
        `A region of ${bytes} bytes is above the peer's allocation limit of ${remote} bytes.`,
      );
      return;
    }

    const maximum = this.host.connection.maximumPendingLeaseReads;
    const read: WaitingRead = { callbackId, lease, offset, size, replyBytes: bytes + RegionReplyOverhead, region: null };

    if (lease.forward) {
      // A forwarding read holds its place from its arrival until its reply.
      if (maximum > 0 && this.pendingReads >= maximum) {
        this.rateLimited(callbackId, maximum);
        return;
      }
      this.pendingReads++;
      lease.readsInFlight++;
      this.touch(lease);
      const session = this.session;
      lease.forward.getRegion(offset, size).then(
        (region) => {
          if (session !== this.session) return;
          this.queueOrAnswer({ ...read, region }, true);
        },
        (error: AsyncException) => {
          if (session !== this.session) return;
          this.pendingReads--;
          lease.readsInFlight--;
          this.answerError(callbackId, error.type, error.code, error.message);
          this.touch(lease);
        },
      );
      return;
    }

    if (this.waiting.length === 0 && this.admits(read.replyBytes)) {
      lease.readsInFlight++;
      this.answerRead(read, false);
      return;
    }
    if (maximum > 0 && this.pendingReads >= maximum) {
      this.rateLimited(callbackId, maximum);
      return;
    }
    this.pendingReads++;
    lease.readsInFlight++;
    this.touch(lease);
    this.waiting.push(read);
    this.scheduleDrain();
  }

  /** A forwarded read whose elements arrived: answered now, or after the reads ahead of it. */
  private queueOrAnswer(read: WaitingRead, counted: boolean): void {
    if (this.waiting.length === 0 && this.admits(read.replyBytes)) {
      this.answerRead(read, counted);
      return;
    }
    this.waiting.push(read);
    this.scheduleDrain();
  }

  private rateLimited(callbackId: number, maximum: number): void {
    this.answerError(
      callbackId,
      ErrorType.Management,
      ExceptionCode.RateLimitExceeded,
      `${maximum} lease reads of this connection are waiting already.`,
    );
  }

  /**
   * The sender guard (docs/tensor-arguments.md, "The sender guard"): a reply is queued while
   * the unsent bytes and the reply stay within half of the socket's bound, or when nothing is
   * unsent. A socket that reports no count is bounded by the holder's window alone.
   */
  private admits(replyBytes: number): boolean {
    const unsent = this.host.unsentBytes();
    return unsent === 0 || unsent + replyBytes <= this.host.guardBound();
  }

  private scheduleDrain(): void {
    if (this.drainTimer !== undefined) return;
    // A WebSocket reports no drain, so the guard looks again, as the slow-subscriber rule does.
    this.drainTimer = startTimer(() => {
      this.drainTimer = undefined;
      this.drain();
    }, Math.max(this.host.drainPollMs(), 1));
  }

  private drain(): void {
    while (this.waiting.length > 0 && this.admits(this.waiting[0].replyBytes)) {
      const read = this.waiting.shift()!;
      this.answerRead(read, true);
    }
    if (this.waiting.length > 0) this.scheduleDrain();
  }

  /** Copies the region, now that the guard admits it, and sends it. */
  private answerRead(read: WaitingRead, counted: boolean): void {
    const { callbackId, lease } = read;
    if (counted) this.pendingReads--;
    lease.readsInFlight--;
    if (lease.ended) {
      this.answerError(callbackId, ErrorType.Management, ExceptionCode.LeaseNotFound, LeaseErrors.leaseNotFound(lease.id));
      return;
    }

    if (!read.region && lease.source) {
      this.answerFromSource(read, lease.source);
      return;
    }

    let region: Tensor;
    try {
      region = read.region ?? lease.tensor!.copyRegion(read.offset, read.size);
    } catch (error) {
      this.answerError(callbackId, ErrorType.Exception, ExceptionCode.RuntimeException, error);
      this.touch(lease);
      return;
    }
    this.sendRegion(read, region);
  }

  /**
   * Reads the region from a source, now that the guard admits it, and sends it
   * (docs/file-transfer.md). The read stays in flight until then. A read that fails is answered
   * `TransferFailed` and ends the lease; the source's error is not sent.
   */
  private answerFromSource(read: WaitingRead, source: TensorSource): void {
    const { callbackId, lease } = read;
    const session = this.session;
    lease.readsInFlight++;
    let reading: Promise<Tensor>;
    try {
      reading = source.read(read.offset, read.size);
    } catch (error) {
      reading = Promise.reject(error);
    }
    reading.then(
      (region) => {
        lease.readsInFlight--;
        if (session !== this.session) return;
        if (lease.ended) {
          this.answerError(callbackId, ErrorType.Management, ExceptionCode.LeaseNotFound, LeaseErrors.leaseNotFound(lease.id));
          return;
        }
        if (!(region instanceof Tensor) || region.element !== lease.head.element || !sameExtents(region.shape, read.size)) {
          this.sourceFailed(callbackId, lease);
          return;
        }
        this.sendRegion(read, region);
      },
      () => {
        lease.readsInFlight--;
        if (session !== this.session) return;
        this.sourceFailed(callbackId, lease);
      },
    );
  }

  /** A source could not give a region: the read is answered `TransferFailed` and the lease ends. */
  private sourceFailed(callbackId: number, lease: OwnedLease): void {
    this.answerError(callbackId, ErrorType.Management, ExceptionCode.TransferFailed, `Lease ${lease.id} could not be read at its source.`);
    if (lease.ended) return;
    this.endOwned(lease);
    this.sendLeaseEnded([lease.id], ExceptionCode.TransferFailed);
  }

  private sendRegion(read: WaitingRead, region: Tensor): void {
    const { callbackId, lease } = read;
    const connection = this.host.connection;
    let sent = false;
    try {
      // The reply of GetPropertyRegion, `[Age, Value]`, with the age of a lease: 0. A value
      // the holder's limits refuse is answered ParserLimitExceeded by sendReply.
      sent = connection.sendReply(EpPacketReply.Completed, callbackId, u64(0n), region) !== false;
    } catch (error) {
      // The socket refused the reply: it is answered, never dropped.
      this.answerError(callbackId, ErrorType.Exception, ExceptionCode.GeneralFailure, error);
    }
    if (sent) this.reportServed(lease, read.offset, read.size);
    this.touch(lease);
  }

  /** Reports the bytes served, up to the highest offset read, which never goes back. */
  private reportServed(lease: OwnedLease, offset: readonly number[], size: readonly number[]): void {
    const progress = lease.progress;
    if (!progress) return;
    const end = regionEndBytes(lease.head, offset, size);
    if (end <= lease.servedEnd) return;
    progress.served += end - lease.servedEnd;
    lease.servedEnd = end;
    try {
      progress.report(progress.served, progress.total);
    } catch {
      /* a callback that throws does not stop the transfer */
    }
  }

  private answerError(callbackId: number, type: ErrorType, code: number, error: unknown): void {
    const message = typeof error === "string" ? error : error instanceof Error ? error.message : String(error);
    try {
      this.host.connection.sendError(type, callbackId, code, message);
    } catch {
      /* the connection is gone, and the request with it */
    }
  }

  // ---- LeaseEnded ----

  /**
   * Handles `LeaseEnded` at the connection level (docs/tensor-arguments.md, "Notification:
   * LeaseEnded"): an id of the sender's parity is a lease this side held, which ended; an id
   * of this side's parity is a lease the holder released. An id this side does not know is
   * ignored, and so is a notification that cannot be read.
   */
  async receiveLeaseEnded(tdu: PlainTdu | null): Promise<void> {
    if (!tdu) return;
    const session = this.session;
    let ended: { leases: number[]; code: number | null };
    try {
      ended = await readLeaseEnded(tdu.data, tdu.tduOffset);
    } catch {
      return;
    }
    if (session !== this.session) return;

    const own = this.host.parity();
    for (const id of ended.leases) {
      if (parityOf(id) === own) {
        const lease = this.owned.get(id);
        if (lease) this.endOwned(lease);
      } else {
        const record = this.held.get(id);
        if (record) this.endHeld(record, ended.code, `Lease ${id} ended (${codeName(ended.code)}).`);
      }
    }
  }

  // ---- holder: handles ----

  /**
   * The handle of a lease named by a message this side received. An id of this side's own
   * parity (a return to owner) is not held: it is resolved with {@link resolveReturned}.
   *
   * @param kind `"argument"` for a lease of a call this side runs, which ends with the call and
   *   whose release sends nothing; `"result"` for a lease the holder must release
   */
  createHandle(ref: LeaseRef, kind: HeldKind): TensorLease {
    if (!(ref instanceof LeaseRef)) throw new TypeError("A handle is made from the LeaseRef a reader gave.");
    if (ref.returned || parityOf(ref.leaseId) === this.host.parity())
      throw new RangeError(`Lease ${ref.leaseId} is this side's own; it is resolved, not held.`);
    if (this.session.ended) throw transferFailed("The connection has closed.");

    const previous = this.held.get(ref.leaseId);
    if (previous) this.endHeld(previous, null, `Lease ${ref.leaseId} was given again.`);

    const record: HeldRecord = {
      id: ref.leaseId,
      head: ref.head,
      kind,
      session: this.session,
      owner: this,
      state: "live",
      endCode: null,
      loaded: null,
      loading: null,
      readsStopped: false,
      pins: 0,
      releasePending: false,
      transfers: new Set(),
      endListeners: new Set(),
    };
    this.held.set(record.id, record);
    const handle = new TensorLease(record);
    if (kind === "result") finalizer?.register(handle, record, record);
    return handle;
  }

  /**
   * Whether `handle` was received on this connection in its current session: composed here, it
   * is a return to owner (docs/tensor-arguments.md, "Sender: head or inline", rule 4).
   */
  isSessionHandle(handle: TensorLease): boolean {
    const record = recordOf(handle);
    return record.owner === this && record.session === this.session && !record.session.ended;
  }

  /**
   * Keeps handles from being released while a request that carries them is in flight
   * (docs/tensor-arguments.md, "Caller", step 5); a release in the meantime happens at
   * {@link unpinHandles}.
   */
  pinHandles(handles: readonly TensorLease[]): void {
    for (const handle of handles) recordOf(handle).pins++;
  }

  /** Ends what {@link pinHandles} began, releasing what was released in the meantime. */
  unpinHandles(handles: readonly TensorLease[]): void {
    const due: HeldRecord[] = [];
    for (const handle of handles) {
      const record = recordOf(handle);
      if (record.pins > 0) record.pins--;
      if (record.pins === 0 && record.releasePending) {
        record.releasePending = false;
        due.push(record);
      }
    }
    for (const record of due) record.owner.releaseRecords([record]);
  }

  /** Releases handles of this connection, with one `LeaseEnded` for the result leases among them. */
  releaseHandles(handles: readonly TensorLease[]): void {
    const due: HeldRecord[] = [];
    for (const handle of handles) {
      const record = recordOf(handle);
      if (record.owner !== this) {
        record.owner.release(record);
        continue;
      }
      if (record.session.ended || record.state !== "live") continue;
      if (record.pins > 0) record.releasePending = true;
      else due.push(record);
    }
    this.releaseRecords(due);
  }

  /**
   * Forgets argument handles at the end of their call, with no packet: the owner ends them
   * with the call (docs/tensor-arguments.md, "Node"). A read of one fails from then on.
   */
  endHandles(handles: readonly TensorLease[]): void {
    for (const handle of handles) {
      const record = recordOf(handle);
      if (record.owner !== this) continue;
      if (record.state === "live" && !record.session.ended)
        this.endHeld(record, null, `Lease ${record.id} ended with its call.`, false);
    }
  }

  /** Releases ids this side was given and holds no handle for: a `Leased` reply to a call it gave up. */
  releaseIds(leaseIds: readonly number[]): void {
    const peer = this.host.parity() === 0 ? 1 : 0;
    const ids = leaseIds.filter((id) => parityOf(id) === peer);
    for (const id of ids) {
      const record = this.held.get(id);
      if (record) this.endHeld(record, null, `Lease ${id} was released.`, false);
    }
    this.sendLeaseEnded(ids, null);
  }

  /** @internal */
  release(record: HeldRecord): void {
    if (record.owner !== this) {
      record.owner.release(record);
      return;
    }
    if (record.session.ended || record.state !== "live") return;
    if (record.pins > 0) {
      record.releasePending = true;
      return;
    }
    this.releaseRecords([record]);
  }

  private releaseRecords(due: readonly HeldRecord[]): void {
    const notify: number[] = [];
    for (const record of due) {
      if (record.session.ended || record.state !== "live") continue;
      record.state = "released";
      finalizer?.unregister(record);
      if (this.held.get(record.id) === record) this.held.delete(record.id);
      this.failTransfers(record, transferFailed(`Lease ${record.id} was released.`));
      for (const listener of [...record.endListeners]) listener(null);
      if (record.kind === "result") notify.push(record.id);
    }
    this.sendLeaseEnded(notify, null);
  }

  /** @internal A result handle was collected without being released. */
  finalized(record: HeldRecord): void {
    if (record.session.ended || record.state !== "live" || record.pins > 0) return;
    this.releaseRecords([record]);
  }

  /** The lease ended at its owner, at the end of its call or at the close. */
  private endHeld(record: HeldRecord, code: number | null, message: string, ended = true): void {
    if (record.state !== "live") return;
    record.state = ended ? "ended" : "released";
    record.endCode = code;
    finalizer?.unregister(record);
    if (this.held.get(record.id) === record) this.held.delete(record.id);
    this.failTransfers(record, transferFailed(message));
    for (const listener of [...record.endListeners]) listener(code);
  }

  private failTransfers(record: HeldRecord, error: AsyncException): void {
    for (const transfer of [...record.transfers]) this.fail(transfer, error);
  }

  // ---- holder: reading ----

  /** @internal {@link TensorLease.load}. */
  loadWhole(record: HeldRecord, handle: TensorLease, options: LeaseLoadOptions): AsyncReply<Tensor | RaggedTensor> {
    // A dead handle fails, loaded or not (docs/tensor-arguments.md, "Sender: head or inline", rule 4).
    if (record.session.ended) return failed(this.refusal(record)!);
    if (record.loaded) return AsyncReply.fromResult(record.loaded);
    const refused = this.refusal(record);
    if (refused) return failed(refused);

    let transfer = record.loading;
    if (!transfer || transfer.finished) {
      const started = this.begin(record, handle, new Array<number>(record.head.rank).fill(0), record.head.shape);
      if (started instanceof AsyncException) return failed(started);
      transfer = started;
      record.loading = transfer;
      const loading = transfer;
      transfer.reply.then(
        (tensor) => {
          // A ragged lease loads its values tensor; the offsets came with the head.
          const ragged = record.head.ragged;
          record.loaded = ragged ? raggedOfHead(ragged.descriptor, ragged.offsets, tensor) : tensor;
          if (record.loading === loading) record.loading = null;
        },
        () => {
          if (record.loading === loading) record.loading = null;
        },
      );
      if (options.onProgress) transfer.progress.push(options.onProgress);
      this.start(transfer);
      return wholeOf(record, transfer.reply);
    }

    if (options.onProgress) transfer.progress.push(options.onProgress);
    return wholeOf(record, transfer.reply);
  }

  /** @internal {@link TensorLease.getRegion}. */
  readRegion(
    record: HeldRecord,
    handle: TensorLease,
    offset: readonly number[],
    size: readonly number[],
    signal?: AbortSignal,
  ): AsyncReply<Tensor> {
    if (record.session.ended) return failed(this.refusal(record)!);
    if (!regionFits(record.head.shape, offset, size))
      return failed(new RangeError(LeaseErrors.leaseRegion(record.id, record.head, offset, size)));
    if (record.loaded) {
      const loaded = record.loaded instanceof RaggedTensor ? record.loaded.values : record.loaded;
      return AsyncReply.fromResult(loaded.copyRegion(offset, size));
    }
    const refused = this.refusal(record);
    if (refused) return failed(refused);
    if (elementsOf(size) === 0) return AsyncReply.fromResult(Tensor.zeros(record.head.element, size));

    const transfer = this.begin(record, handle, offset, size);
    if (transfer instanceof AsyncException) return failed(transfer);
    if (signal) {
      const stop = (): void => this.fail(transfer, readStopped(record));
      signal.addEventListener("abort", stop, { once: true });
      const settled = (): void => signal.removeEventListener("abort", stop);
      transfer.reply.onReady(settled).error(settled);
    }
    this.start(transfer);
    return transfer.reply;
  }

  /** Why a handle cannot be read: dead, released, ended or of a call whose deadline passed; `null` when it can. */
  private refusal(record: HeldRecord): AsyncException | null {
    if (record.session.ended)
      return transferFailed(`Lease ${record.id} belongs to a session that has closed.`);
    if (record.state === "released") return transferFailed(`Lease ${record.id} was released.`);
    if (record.state === "ended")
      return transferFailed(`Lease ${record.id} ended (${codeName(record.endCode)}).`);
    if (record.readsStopped) return readStopped(record);
    return null;
  }

  /** Checks that a box can be held here; the destination is allocated by its first read. */
  private begin(
    record: HeldRecord,
    handle: TensorLease,
    offset: readonly number[],
    size: readonly number[],
  ): LeaseTransfer | AsyncException {
    const elements = elementsOf(size);
    const bytes = elements * elementSizeOf(record.head);
    if (elements > MaximumLoadedElements)
      return AsyncException.from(
        new RangeError(
          `Lease ${record.id} is ${record.head.toString()}; a box of ${elements} elements is more than a tensor ` +
            "can hold here. Read it in parts with getRegion.",
        ),
      );
    return new LeaseTransfer(record, handle, { offset: [...offset], size: [...size] }, bytes);
  }

  /** Allocates the destination of a transfer from the head; false when it failed the transfer. */
  private allocate(transfer: LeaseTransfer): boolean {
    if (transfer.buffer) return true;
    const record = transfer.record;
    try {
      transfer.buffer = Tensor.zeros(record.head.element, transfer.box.size);
      return true;
    } catch (error) {
      this.fail(
        transfer,
        AsyncException.from(
          new RangeError(
            `Lease ${record.id}: ${transfer.totalBytes} bytes could not be allocated for ` +
              `${record.head.toString()}: ${error instanceof Error ? error.message : String(error)}`,
          ),
        ),
      );
      return false;
    }
  }

  /**
   * Puts a transfer in the window's queue; its chunks are planned in row-major order one at a
   * time, as {@link pump} sends them.
   */
  private start(transfer: LeaseTransfer): void {
    const record = transfer.record;
    record.transfers.add(transfer);
    transfer.chunks = TensorChunks.enumerate(
      transfer.box.offset,
      transfer.box.size,
      elementSizeOf(record.head),
      this.host.connection.chunkBytes,
    );
    nextChunk(transfer);
    if (transfer.nextChunk) this.windowQueue.add(transfer);
    this.pump();
  }

  /**
   * Sends reads while the connection's window has room, shared by every load and handle read:
   * the chunks of the first transfer in the queue, then of the next.
   */
  private pump(): void {
    const window = Math.max(Math.trunc(this.host.connection.leaseReadWindow) || 1, 1);
    while (this.windowOutstanding < window && this.windowQueue.size > 0) {
      const transfer = this.windowQueue.values().next().value!;
      const chunk = transfer.nextChunk;
      if (transfer.finished || !chunk) {
        this.windowQueue.delete(transfer);
        continue;
      }
      nextChunk(transfer);
      if (!transfer.nextChunk) this.windowQueue.delete(transfer);
      this.issue(transfer, chunk);
    }
  }

  private issue(transfer: LeaseTransfer, chunk: TensorBox): void {
    const record = transfer.record;
    if (!this.allocate(transfer)) return;
    let sent: { callbackId: number; reply: AsyncReply };
    try {
      const value = composeLeaseRegionRequest(record.id, chunk.offset, chunk.size, this.host.connection);
      sent = this.host.sendRequest(EpPacketRequest.GetLeaseRegion, value);
    } catch (error) {
      this.fail(
        transfer,
        transferFailed(`Lease ${record.id} could not be read: ${error instanceof Error ? error.message : String(error)}`),
      );
      return;
    }

    const { callbackId } = sent;
    this.windowOutstanding++;
    const stall = this.host.connection.leaseStallTimeout;
    const timer =
      stall > 0
        ? startTimer(
            () =>
              this.fail(
                transfer,
                new AsyncException(
                  ErrorType.Management,
                  ExceptionCode.Timeout,
                  `A read of lease ${record.id} had no reply for ${stall} ms.`,
                ),
              ),
            stall,
          )
        : undefined;
    transfer.outstanding.set(callbackId, timer);
    // Replies are delivered as they are parsed, not through the queue that orders
    // notifications: a lease has no ordering duty.
    sent.reply.then(
      (value: unknown) => this.onChunk(transfer, callbackId, chunk, value),
      (error: AsyncException) => this.onChunkFailed(transfer, callbackId, error),
    );
  }

  /** Frees the window slot of a read; false when the read was already given up. */
  private settle(transfer: LeaseTransfer, callbackId: number): boolean {
    if (!transfer.outstanding.has(callbackId)) return false;
    const timer = transfer.outstanding.get(callbackId);
    if (timer !== undefined) clearTimeout(timer);
    transfer.outstanding.delete(callbackId);
    this.windowOutstanding = Math.max(0, this.windowOutstanding - 1);
    return true;
  }

  private onChunk(transfer: LeaseTransfer, callbackId: number, chunk: TensorBox, value: unknown): void {
    if (!this.settle(transfer, callbackId)) return;
    if (transfer.finished) {
      this.pump();
      return;
    }
    const record = transfer.record;

    let region: Tensor;
    try {
      const read = readRegionReply(value);
      // A lease has one revision.
      if (read.age !== 0n)
        throw new Error(`Lease ${record.id} was answered with age ${read.age}; a lease has one revision, 0.`);
      region = read.value;
      if (region.element !== record.head.element || !sameExtents(region.shape, chunk.size))
        throw new Error(
          `Lease ${record.id} was answered with ${region.toString()} for a region of size [${chunk.size.join(",")}].`,
        );
      const at = chunk.offset.map((start, i) => start - transfer.box.offset[i]);
      transfer.buffer!.assignRegion(new TensorRegion(at, region));
    } catch (error) {
      this.fail(transfer, transferFailed(error instanceof Error ? error.message : String(error)));
      return;
    }

    transfer.doneBytes += elementsOf(chunk.size) * elementSizeOf(record.head);
    for (const progress of transfer.progress.slice()) progress(transfer.doneBytes, transfer.totalBytes);
    transfer.reply.triggerProgress(ProgressType.Network, transfer.doneBytes, transfer.totalBytes);

    if (!transfer.nextChunk && transfer.outstanding.size === 0) {
      transfer.finished = true;
      record.transfers.delete(transfer);
      transfer.reply.trigger(transfer.buffer!);
    }
    this.pump();
  }

  private onChunkFailed(transfer: LeaseTransfer, callbackId: number, error: AsyncException): void {
    if (!this.settle(transfer, callbackId)) return;
    if (transfer.finished) {
      this.pump();
      return;
    }
    this.fail(transfer, transferFailed(`Lease ${transfer.record.id} could not be read: ${error.message}`));
  }

  /**
   * Fails a transfer: its outstanding reads leave the pending table and free their window
   * slots, its queued chunks are dropped, and a late reply to one of them is ignored.
   */
  private fail(transfer: LeaseTransfer, error: AsyncException): void {
    if (transfer.finished) return;
    transfer.finished = true;
    for (const [callbackId, timer] of transfer.outstanding) {
      if (timer !== undefined) clearTimeout(timer);
      this.host.forgetRequest(callbackId);
      this.windowOutstanding = Math.max(0, this.windowOutstanding - 1);
    }
    transfer.outstanding.clear();
    this.windowQueue.delete(transfer);
    transfer.nextChunk = null;
    transfer.chunks = null;
    transfer.record.transfers.delete(transfer);
    transfer.reply.triggerError(error);
    this.pump();
  }

  // ---- holder: loading leased values of a call ----

  /**
   * Admits argument bytes against `maximumArgumentLoad` of the connection and of the process
   * (docs/tensor-arguments.md, "Node", step 4): more than either bound alone is Management
   * `ParserLimitExceeded` at once; bytes that fit alone but not beside the calls in progress
   * wait, first come first served, for the connection and then for the process, and a wait
   * longer than `leaseStallTimeout` in all is Management `Timeout`.
   *
   * @param signal ends the wait when it is aborted: the deadline of the call
   */
  admitArguments(bytes: number, signal?: AbortSignal): AsyncReply<LeaseAdmission> {
    const maximum = this.host.connection.maximumArgumentLoad;
    if (maximum > 0 && bytes > maximum)
      return failed(
        new AsyncException(
          ErrorType.Management,
          ExceptionCode.ParserLimitExceeded,
          `The leased arguments of the call are ${bytes} bytes, above maximumArgumentLoad (${maximum}).`,
        ),
      );
    const processMaximum = this.processArgumentBound();
    if (processMaximum > 0 && bytes > processMaximum)
      return failed(
        new AsyncException(
          ErrorType.Management,
          ExceptionCode.ParserLimitExceeded,
          `The leased arguments of the call are ${bytes} bytes, above maximumArgumentLoad of this process (${processMaximum}).`,
        ),
      );
    if (this.session.ended) return failed(transferFailed("The connection has closed."));

    const reply = new AsyncReply<LeaseAdmission>();
    const entry: ArgumentWait = { bytes, reply, tables: this, session: this.session, counted: false };
    this.admissions.push(entry);
    this.admitWaiting();
    if (reply.ready) return reply;

    if (signal) {
      const stop = (): void => {
        if (this.stopWaiting(entry))
          reply.triggerError(transferFailed("The call ended while it waited for its argument load."));
      };
      signal.addEventListener("abort", stop, { once: true });
      const settled = (): void => signal.removeEventListener("abort", stop);
      reply.onReady(settled).error(settled);
    }
    const stall = this.host.connection.leaseStallTimeout;
    if (stall > 0)
      entry.timer = startTimer(() => {
        if (this.stopWaiting(entry))
          reply.triggerError(
            new AsyncException(
              ErrorType.Management,
              ExceptionCode.Timeout,
              `The call waited ${stall} ms for ${bytes} bytes of argument load.`,
            ),
          );
      }, stall);
    return reply;
  }

  /** The process bound on argument loads; 0 is none. */
  private processArgumentBound(): number {
    return this.host.warehouseConfiguration()?.maximumArgumentLoad ?? 0;
  }

  /**
   * Takes a call out of the queue it waits in, and gives back what its connection counted for
   * it; false when it no longer waits.
   */
  private stopWaiting(entry: ArgumentWait): boolean {
    const account = processAccount(this.host.warehouseConfiguration());
    let at = this.admissions.indexOf(entry);
    if (at >= 0) this.admissions.splice(at, 1);
    else if (account && (at = account.waiting.indexOf(entry)) >= 0) account.waiting.splice(at, 1);
    else return false;
    if (entry.timer !== undefined) clearTimeout(entry.timer);
    entry.timer = undefined;
    if (entry.counted && entry.session === this.session)
      this.admittedArgumentBytes = Math.max(0, this.admittedArgumentBytes - entry.bytes);
    entry.counted = false;
    // Whoever waited behind it may fit now, here and in the process.
    this.admitWaiting();
    if (account) admitProcessWaiting(account, this.processArgumentBound());
    return true;
  }

  /** Admits the calls at the head of this connection's queue, and passes them to the process. */
  private admitWaiting(): void {
    const maximum = this.host.connection.maximumArgumentLoad;
    const account = processAccount(this.host.warehouseConfiguration());
    let passed = false;
    while (this.admissions.length > 0) {
      const next = this.admissions[0];
      if (maximum > 0 && this.admittedArgumentBytes + next.bytes > maximum) break;
      this.admissions.shift();
      this.admittedArgumentBytes += next.bytes;
      next.counted = true;
      if (account) {
        account.waiting.push(next);
        passed = true;
      } else next.tables.grantArguments(next, null);
    }
    if (account && passed) admitProcessWaiting(account, this.processArgumentBound());
  }

  /** @internal The call is admitted by its connection and by the process. */
  grantArguments(entry: ArgumentWait, account: ProcessAccount | null): void {
    if (entry.timer !== undefined) clearTimeout(entry.timer);
    entry.timer = undefined;
    const { bytes, session } = entry;
    if (account) this.processArgumentBytes += bytes;
    let released = false;
    entry.reply.trigger({
      bytes,
      release: () => {
        if (released) return;
        released = true;
        // A session that closed gave back all it counted, here and in the process.
        if (session !== this.session) return;
        this.admittedArgumentBytes = Math.max(0, this.admittedArgumentBytes - bytes);
        if (account) {
          this.processArgumentBytes = Math.max(0, this.processArgumentBytes - bytes);
          account.argumentBytes = Math.max(0, account.argumentBytes - bytes);
        }
        this.admitWaiting();
        if (account) admitProcessWaiting(account, this.processArgumentBound());
      },
    });
  }

  /**
   * Loads the leased arguments of a call this side runs: admitted against
   * `maximumArgumentLoad` first, then loaded within the read window. The admission is the
   * caller's to release when the call ends; the handles end with it ({@link endHandles}).
   *
   * @param extraBytes bytes the call loads besides `handles`, admitted with them: a forwarding
   *   lease of this side returned to it, which is read from the connection it forwards
   * @param signal ends the wait for admission when it is aborted
   */
  loadArguments<T extends Tensor | RaggedTensor = Tensor>(
    handles: readonly TensorLease[],
    extraBytes = 0,
    signal?: AbortSignal,
  ): AsyncReply<{ tensors: T[]; admission: LeaseAdmission }> {
    let bytes = extraBytes;
    for (const handle of handles) bytes += recordOf(handle).head.byteLength;
    const reply = new AsyncReply<{ tensors: T[]; admission: LeaseAdmission }>();
    this.admitArguments(bytes, signal).then(
      (admission) => {
        this.loadEach(handles, false).then(
          (tensors) => reply.trigger({ tensors: tensors as T[], admission }),
          (error: AsyncException) => {
            admission.release();
            reply.triggerError(error);
          },
        );
      },
      (error: AsyncException) => reply.triggerError(error),
    );
    return reply;
  }

  /**
   * Loads the leased tensors of a result (docs/tensor-arguments.md, "Caller", step 4): above
   * `maximumResultLoad` together, nothing is read, every lease is released and the load fails
   * with Management `ParserLimitExceeded`. Each lease is released as its load completes; a load
   * that fails releases the rest.
   *
   * @param extraBytes bytes the result loads besides `handles`, counted with them: a forwarding
   *   lease of this side returned to it, which is read from the connection it forwards
   */
  loadResult<T extends Tensor | RaggedTensor = Tensor>(
    handles: readonly TensorLease[],
    extraBytes = 0,
  ): AsyncReply<T[]> {
    let bytes = extraBytes;
    for (const handle of handles) bytes += recordOf(handle).head.byteLength;
    const maximum = this.host.connection.maximumResultLoad;
    if (maximum > 0 && bytes > maximum) {
      this.releaseHandles(handles);
      return failed(
        new AsyncException(
          ErrorType.Management,
          ExceptionCode.ParserLimitExceeded,
          `The leased result is ${bytes} bytes, above maximumResultLoad (${maximum}).`,
        ),
      );
    }
    return this.loadEach(handles, true) as unknown as AsyncReply<T[]>;
  }

  private loadEach(handles: readonly TensorLease[], release: boolean): AsyncReply<Array<Tensor | RaggedTensor>> {
    const reply = new AsyncReply<Array<Tensor | RaggedTensor>>();
    const tensors = new Array<Tensor | RaggedTensor>(handles.length);
    let remaining = handles.length;
    if (remaining === 0) {
      reply.trigger(tensors);
      return reply;
    }
    handles.forEach((handle, i) => {
      handle.load<Tensor | RaggedTensor>().then(
        (tensor) => {
          tensors[i] = tensor;
          if (release) this.releaseHandles([handle]);
          if (--remaining === 0) reply.trigger(tensors);
        },
        (error: AsyncException) => {
          if (reply.ready || reply.failed) return;
          if (release) this.releaseHandles(handles);
          else for (const other of handles) this.cancelLoad(other);
          reply.triggerError(error);
        },
      );
    });
    return reply;
  }

  /**
   * Stops the reads of the argument handles of a call at its deadline, those in flight and those
   * to come, without ending the leases: what they have loaded stays readable (docs/call-deadline.md, "Node", steps 3 and 5).
   */
  stopReads(handles: readonly TensorLease[]): void {
    const stopped = handles.flatMap((handle) => {
      const record = recordOf(handle);
      if (record.owner !== this) return [];
      record.readsStopped = true;
      return [...record.transfers].map((transfer) => ({ record, transfer }));
    });
    // None of them takes the window slot another one frees.
    for (const { transfer } of stopped) this.windowQueue.delete(transfer);
    for (const { record, transfer } of stopped)
      this.fail(transfer, readStopped(record));
  }

  /** Stops the load of a handle that is no longer wanted, without ending the lease. */
  private cancelLoad(handle: TensorLease): void {
    const record = recordOf(handle);
    const loading = record.loading;
    if (loading && !loading.finished) this.fail(loading, transferFailed(`The load of lease ${record.id} was stopped.`));
  }

  // ---- the session ----

  /**
   * The connection closed (docs/tensor-arguments.md, "Failure, timeout and connection loss"):
   * both tables end, loads and reads fail with `TransferFailed`, waiting admissions fail, and
   * every handle of the session is dead. The next session allocates ids from the start.
   */
  close(): void {
    const session = this.session;
    session.ended = true;
    this.session = new LeaseSession();

    if (this.drainTimer !== undefined) clearTimeout(this.drainTimer);
    this.drainTimer = undefined;
    this.waiting.length = 0;
    this.pendingReads = 0;
    for (const lease of [...this.owned.values()]) this.endOwned(lease);
    this.owned.clear();
    this.nextId = 0;

    // The queued reads go first: failing a transfer frees window slots, and a read still queued
    // would be started then, allocating its whole box only to fail on the closed connection.
    this.windowQueue.clear();
    this.windowOutstanding = 0;
    const closed = transferFailed("Connection closed.");
    for (const record of [...this.held.values()]) {
      if (record.state !== "live") continue;
      record.state = "ended";
      finalizer?.unregister(record);
      this.failTransfers(record, closed);
      // A forwarding lease of another connection that reads this one ends with it.
      for (const listener of [...record.endListeners]) listener(ExceptionCode.TransferFailed);
    }
    this.held.clear();
    this.windowQueue.clear();
    this.windowOutstanding = 0;

    // The calls of the session leave both counts: those that wait, here or for the process,
    // fail; what the process counted for those in progress is given back.
    const account = processAccount(this.host.warehouseConfiguration());
    const waiting = this.admissions.splice(0);
    if (account)
      for (let i = account.waiting.length - 1; i >= 0; i--)
        if (account.waiting[i].tables === this) waiting.push(...account.waiting.splice(i, 1));
    for (const entry of waiting) {
      if (entry.timer !== undefined) clearTimeout(entry.timer);
      entry.timer = undefined;
      entry.reply.triggerError(closed);
    }
    this.admittedArgumentBytes = 0;
    if (account) {
      account.argumentBytes = Math.max(0, account.argumentBytes - this.processArgumentBytes);
      this.processArgumentBytes = 0;
      admitProcessWaiting(account, this.processArgumentBound());
    }
  }
}

/**
 * Admits the calls at the head of the process queue (docs/tensor-arguments.md, "Limits and
 * memory bounds"): first come first served across the connections of a warehouse.
 *
 * @param maximum the process bound on argument loads; 0 is none
 */
function admitProcessWaiting(account: ProcessAccount, maximum: number): void {
  while (account.waiting.length > 0) {
    const next = account.waiting[0];
    if (maximum > 0 && account.argumentBytes + next.bytes > maximum) return;
    account.waiting.shift();
    account.argumentBytes += next.bytes;
    next.tables.grantArguments(next, account);
  }
}

/** Plans the next chunk of a transfer. */
function nextChunk(transfer: LeaseTransfer): void {
  const next = transfer.chunks?.next();
  if (next && !next.done) {
    transfer.nextChunk = next.value;
  } else {
    transfer.nextChunk = null;
    transfer.chunks = null;
  }
}

function failed<T>(error: Error | AsyncException): AsyncReply<T> {
  const reply = new AsyncReply<T>();
  reply.triggerError(error);
  return reply;
}
