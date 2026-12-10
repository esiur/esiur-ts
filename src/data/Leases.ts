import { ParsedTdu } from "./ParsedTdu.js";
import { Tdu } from "./Tdu.js";
import { TduClass } from "./TduClass.js";
import { TduIdentifier } from "./TduIdentifier.js";
import { TruComposite, type RemoteTypeDefResolver, type Tru } from "./Tru.js";
import { TruIdentifier } from "./TruIdentifier.js";
import { Tensor } from "./Tensor.js";
import { RaggedTensor, raggedRegionValueMessage } from "./RaggedTensor.js";
import { TensorHead } from "./TensorHead.js";
import { LeaseRef, type LeasePosition } from "./LeaseRef.js";
import { describeMissingRegion, readRegionOffset } from "./TensorRegion.js";
import { t, typedList } from "./descriptors.js";
import { u8, u16, u32, u64 } from "./widths.js";
import { compose, composeInternal, composeLeased, joinItems, parseAsync, parseAsyncTdu } from "./Codec.js";
import * as D from "./DataDeserializer.js";
import { ensureCollectionCount, ensureRemoteCollectionCount, ensureRemotePacketSize } from "./ParserGuard.js";
import { wellKnownRecordsDecoded } from "./wellKnown.js";
import { EpPacketRequest } from "../net/packets/EpPacketRequest.js";

// Tensors above the limits as arguments and return values (docs/tensor-arguments.md): the
// values of call requests and of `Leased` replies, with their `Leases`, the bodies of
// `GetLeaseRegion` and `LeaseEnded`, and the rule that decides which tensors are leased. This
// module reads and writes; the lease tables, serving and loading are the connection's.

export { LeaseRef, type LeasePosition } from "./LeaseRef.js";

/**
 * The low bit of the lease ids a side allocates (docs/tensor-arguments.md, "Lease ids"): 0 for
 * the side that opened the connection, 1 for the side that accepted it.
 */
export type LeaseParity = 0 | 1;

/** The parity of the ids a side allocates, from whether it opened the connection. */
export function leaseParity(openedConnection: boolean): LeaseParity {
  return openedConnection ? 0 : 1;
}

/** The parity of an id: that of the side that allocated it. */
export function parityOf(leaseId: number): LeaseParity {
  return (leaseId % 2) as LeaseParity;
}

/**
 * The value of a call request or of a `Leased` reply breaks a rule of
 * docs/tensor-arguments.md ("Call requests", "Where a head is valid"). The message is answered
 * with the Management error `ParseError`, or its request fails with it.
 */
export class CallValueError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "CallValueError";
    Object.setPrototypeOf(this, CallValueError.prototype);
  }
}

/** The texts of the errors of this module, the same in every library. */
export const LeaseErrors = {
  /** The `Arguments` of a call are neither a `List` nor a `TypedMap<UInt8, Dynamic>`. */
  arguments: "The arguments must be a list or an indexed map.",
  /** The `Leases` item is neither `Null` nor a `TypedList<UInt32>`. */
  leasesType: "Leases must be a TypedList<UInt32> or null.",
  /** The `Leases` item is a list without ids. */
  leasesEmpty: "Leases is an empty list; it is null when there is no head.",
  /** An id of 0. */
  leaseZero: "0 is not a lease id.",
  /** An id of the sender's parity named twice. */
  leaseRepeated: (leaseId: number): string => `Lease ${leaseId} is named twice.`,
  /** Heads, and `Leases` is `Null`. */
  leasesNull: (heads: number): string => `Leases is null beside ${heads} ${heads === 1 ? "head" : "heads"}.`,
  /** As many ids as heads, but not. */
  leasesCount: (ids: number, heads: number): string =>
    `Leases names ${ids} ${ids === 1 ? "id" : "ids"} for ${heads} ${heads === 1 ? "head" : "heads"}.`,
  /** A `Leased` reply whose value has no head. */
  noHead: "A Leased reply holds no head; a result without one is Completed.",
  /** The `Deadline` of a call request is no integer in its range (docs/call-deadline.md). */
  deadline: "The deadline must be an integer from 0 to 2147483647.",
  /** A call whose deadline passed, by the `Deadline` its request carried. */
  deadlineExceeded: (milliseconds: number): string => `The deadline of ${milliseconds} ms passed.`,
  /** A call its caller cancelled (docs/call-deadline.md, "Cancel"). */
  cancelled: "The call was cancelled.",
  /** A request with fewer items than a call has. */
  callItems: (items: number, needed: number): string =>
    `A call request has ${needed} items; this one has ${items}.`,
  /** The value of a call request or a `Leased` reply that is not a list. */
  notAList: "The value of a call request or of a Leased reply is a list.",
  /** An indexed map whose keys and values differ in number. */
  mapCounts: (keys: number, values: number): string =>
    `The arguments map has ${keys} ${keys === 1 ? "key" : "keys"} and ${values} ${values === 1 ? "value" : "values"}.`,
  /** An indexed map that names an argument twice. */
  argumentRepeated: (index: number): string => `Argument ${index} is given twice.`,
  /** `GetLeaseRegion` with an id that is no live lease of the receiver on the connection. */
  leaseNotFound: (leaseId: number): string => `Lease ${leaseId} is not held on this connection.`,
  /** `GetLeaseRegion` with a region the leased tensor does not have. */
  leaseRegion: (leaseId: number, head: TensorHead, offset: unknown, size: unknown): string =>
    `Lease ${leaseId} is ${head.describeWithValues()} and ${describeMissingRegion(offset, size)}.`,
} as const;

/** How a reader is told who sent the value and how it decodes what is not a head. */
export interface CallReadOptions {
  /** The parity of the ids the sender of the message allocates ({@link leaseParity}). */
  senderParity: LeaseParity;
  warehouse?: unknown;
  resolver?: RemoteTypeDefResolver;
  requestSequence?: readonly bigint[] | null;
}

/** The options of {@link readCallRequest}. */
export interface CallRequestReadOptions extends CallReadOptions {
  /**
   * Called with the `Deadline` of the request, when it has one, before the arguments are read:
   * reading them may take long, and that time counts (docs/call-deadline.md, "Node").
   */
  onDeadline?: (milliseconds: number) => void;
}

/** A call request as {@link readCallRequest} reads it. */
export interface CallRequestRead {
  /** The items before `Arguments`: `ResourceId` and `Index`, `TypeId` and `Index`, or `Name`. */
  target: unknown[];
  /** `"list"`: the positional `List`; `"map"`: the `TypedMap<UInt8, Dynamic>` by argument index. */
  form: "list" | "map";
  /** The arguments, a {@link LeaseRef} where a head was (an argument, or a field or element of one). */
  arguments: unknown[] | Map<number, unknown>;
  /** The leased values in the order of their heads in the bytes; `leases[i].leaseId` is `Leases[i]`. */
  leases: LeaseRef[];
  /** `Deadline`: the milliseconds from the arrival of the request; `null` for none. */
  deadline: number | null;
  /**
   * The parser's note: it decoded a well-known record while the request was read, so the
   * arguments may hold one at any depth (docs/tensor-quantized.md, "Validation").
   */
  wellKnown: boolean;
}

/** A `Leased` reply as {@link readLeasedReply} reads it. */
export interface LeasedReplyRead {
  /** The result, a {@link LeaseRef} where a head was (the value, or a field or element of it). */
  value: unknown;
  /** The leased values in the order of their heads in the bytes; at least one. */
  leases: LeaseRef[];
  /** The parser's note: it decoded a well-known record while the reply was read. */
  wellKnown: boolean;
}

/**
 * The items before `Arguments` in a call request (docs/tensor-arguments.md, "Call requests"):
 * `ResourceId` and `Index` of `InvokeFunction`, `TypeId` and `Index` of `StaticCall`, `Name`
 * of `ProcedureCall`.
 */
export function callTargetCount(request: EpPacketRequest): number {
  switch (request) {
    case EpPacketRequest.InvokeFunction:
    case EpPacketRequest.StaticCall:
      return 2;
    case EpPacketRequest.ProcedureCall:
      return 1;
    default:
      throw new RangeError(`Request 0x${request.toString(16)} is not a call with a target this library reads.`);
  }
}

/** Whether `Leased` may answer `request`: a call (docs/tensor-arguments.md, "Reply: Leased"). */
export function isLeasedAnswerable(request: EpPacketRequest): boolean {
  return (
    request === EpPacketRequest.InvokeFunction ||
    request === EpPacketRequest.StaticCall ||
    request === EpPacketRequest.ProcedureCall ||
    request === EpPacketRequest.IndirectCall
  );
}

// ---- deadlines --------------------------------------------------------------------

/** The largest `Deadline`: the longest timer JavaScript has (docs/call-deadline.md, "Wire"). */
export const MAXIMUM_CALL_DEADLINE = 0x7fff_ffff;

/** Whether `value` is a `Deadline` a request can carry. */
export function isCallDeadline(value: unknown): value is number {
  return typeof value === "number" && Number.isInteger(value) && value >= 0 && value <= MAXIMUM_CALL_DEADLINE;
}

/** The TDUs a `Deadline` is read from: an integer of any width, never a float of its value. */
const INTEGER_TDUS: ReadonlySet<TduIdentifier> = new Set([
  TduIdentifier.UInt8,
  TduIdentifier.Int8,
  TduIdentifier.UInt16,
  TduIdentifier.Int16,
  TduIdentifier.UInt32,
  TduIdentifier.Int32,
  TduIdentifier.UInt64,
  TduIdentifier.Int64,
  TduIdentifier.UInt128,
  TduIdentifier.Int128,
]);

/**
 * The value of a `Deadline` item, `null` for `Null`.
 *
 * @throws CallValueError for any other value that is no integer in range
 */
async function readDeadlineItem(item: ParsedTdu, options: CallReadOptions): Promise<number | null> {
  if (item.identifier === TduIdentifier.Null) return null;
  if (!INTEGER_TDUS.has(item.identifier)) throw new CallValueError(LeaseErrors.deadline);
  const value = Number(
    await parseAsyncTdu(item, options.warehouse ?? null, options.resolver, options.requestSequence ?? null),
  );
  if (!isCallDeadline(value)) throw new CallValueError(LeaseErrors.deadline);
  return value;
}

// ---- reading --------------------------------------------------------------------

interface Items {
  tdu: ParsedTdu;
  items: ParsedTdu[];
}

/** The item TDUs of the list at `offset`, their short forms resolved, their values not read. */
async function listItems(data: Uint8Array, offset: number, options: CallReadOptions): Promise<Items> {
  const { warehouse = null, resolver, requestSequence = null } = options;
  const tdu = await ParsedTdu.parseAsync(data, offset, data.length, warehouse, resolver, requestSequence);
  if (tdu.tduClass === TduClass.Invalid) throw new Error("DataType can't be parsed.");
  if (tdu.identifier !== TduIdentifier.List) throw new CallValueError(LeaseErrors.notAList);

  const items: ParsedTdu[] = [];
  const ends = tdu.payloadOffset + tdu.payloadLength;
  for (let at = tdu.payloadOffset; at < ends; ) {
    const current = await ParsedTdu.parseAsync(data, at, ends, warehouse, resolver, requestSequence);
    if (current.tduClass === TduClass.Invalid || current.totalLength <= 0) throw new Error("Unknown type.");
    items.push(current);
    ensureCollectionCount(warehouse, items.length, 8);
    at += current.totalLength;
  }
  return { tdu, items };
}

function isUInt32List(tdu: ParsedTdu): boolean {
  const tru = tdu.metadata;
  return (
    tdu.tduClass === TduClass.Typed &&
    tdu.identifier === TduIdentifier.Typed &&
    tru instanceof TruComposite &&
    tru.identifier === TruIdentifier.TypedList &&
    tru.subTypes[0]?.identifier === TruIdentifier.UInt32 &&
    !tru.subTypes[0].nullable
  );
}

/**
 * The ids of a `Leases` item, `null` for `Null`, checked against every rule that needs no heads:
 * its type, an empty list, the id 0, and an id of the sender's parity named twice.
 */
async function readLeasesItem(item: ParsedTdu, previous: ParsedTdu | null, options: CallReadOptions): Promise<number[] | null> {
  const { warehouse = null, resolver, requestSequence = null } = options;
  if (item.identifier === TduIdentifier.TypeContinuation && previous) {
    item.tduClass = previous.tduClass;
    item.identifier = previous.identifier;
    item.metadata = previous.metadata;
  }
  if (item.identifier === TduIdentifier.Null) return null;
  if (!isUInt32List(item)) throw new CallValueError(LeaseErrors.leasesType);

  const values = (await parseAsyncTdu(item, warehouse, resolver, requestSequence)) as unknown[];
  if (values.length === 0) throw new CallValueError(LeaseErrors.leasesEmpty);

  const ids = values.map((value) => Number(value));
  const own = new Set<number>();
  for (const id of ids) {
    if (id === 0) throw new CallValueError(LeaseErrors.leaseZero);
    if (parityOf(id) !== options.senderParity) continue; // a return to owner may repeat
    if (own.has(id)) throw new CallValueError(LeaseErrors.leaseRepeated(id));
    own.add(id);
  }
  return ids;
}

/** Pairs the heads of one message with its ids, in byte order. */
class HeadCounter {
  readonly leases: LeaseRef[] = [];
  count = 0;

  constructor(
    private readonly ids: number[] | null,
    private readonly senderParity: LeaseParity,
  ) {}

  /** What stands where the head was: its lease, or nothing when the ids ran out (an error later). */
  take(head: TensorHead, position: LeasePosition): LeaseRef | null {
    const at = this.count++;
    const id = this.ids?.[at];
    if (id === undefined) return null;
    const lease = new LeaseRef(id, head, Object.freeze(position), parityOf(id) !== this.senderParity);
    this.leases.push(lease);
    return lease;
  }

  /** The rules between the heads and the ids (docs/tensor-arguments.md, "Rules for positions 5-8"). */
  check(): void {
    if (this.ids === null) {
      if (this.count > 0) throw new CallValueError(LeaseErrors.leasesNull(this.count));
    } else if (this.ids.length !== this.count) {
      throw new CallValueError(LeaseErrors.leasesCount(this.ids.length, this.count));
    }
  }
}

/** The items of a list or of a typed array's block, each where a leased value may be. */
async function readLeasedItems(
  data: Uint8Array,
  start: number,
  ends: number,
  options: CallReadOptions,
  read: (current: ParsedTdu, previous: ParsedTdu | null, at: number) => Promise<unknown>,
): Promise<unknown[]> {
  const { warehouse = null, resolver, requestSequence = null } = options;
  const values: unknown[] = [];
  let previous: ParsedTdu | null = null;
  for (let at = start; at < ends; ) {
    const current = await ParsedTdu.parseAsync(data, at, ends, warehouse, resolver, requestSequence);
    if (current.tduClass === TduClass.Invalid || current.totalLength <= 0) throw new Error("Unknown type.");
    values.push(await read(current, previous, values.length));
    ensureCollectionCount(warehouse, values.length, 8);
    at += current.totalLength;
    previous = current;
  }
  return values;
}

function isIndexedMap(tdu: ParsedTdu): boolean {
  const tru = tdu.metadata;
  return (
    tdu.tduClass === TduClass.Typed &&
    tdu.identifier === TduIdentifier.Typed &&
    tru instanceof TruComposite &&
    tru.identifier === TruIdentifier.TypedMap &&
    tru.subTypes[0]?.identifier === TruIdentifier.UInt8 &&
    tru.subTypes[1]?.identifier === TruIdentifier.Dynamic
  );
}

/** `Arguments`: a positional `List` or a `TypedMap<UInt8, Dynamic>`, heads in positions 5 and 6. */
async function readArguments(
  item: ParsedTdu,
  counter: HeadCounter,
  options: CallReadOptions,
): Promise<{ form: "list" | "map"; value: unknown[] | Map<number, unknown> }> {
  const { warehouse = null, resolver, requestSequence = null } = options;
  const readItem = (argument: number) => (current: ParsedTdu, previous: ParsedTdu | null) =>
    D.leasedItemParserAsync(current, previous, warehouse, resolver, requestSequence ?? null, (head, member) =>
      counter.take(head, { argument, member }),
    );

  if (item.identifier === TduIdentifier.List) {
    const value = await readLeasedItems(
      item.data,
      item.payloadOffset,
      item.payloadOffset + item.payloadLength,
      options,
      (current, previous, at) => readItem(at)(current, previous),
    );
    return { form: "list", value };
  }

  if (!isIndexedMap(item)) throw new CallValueError(LeaseErrors.arguments);

  const tru = item.metadata as TruComposite;
  const ends = item.payloadOffset + item.payloadLength;
  const keysTdu = await ParsedTdu.parseAsync(item.data, item.payloadOffset, ends, warehouse, resolver, requestSequence);
  if (keysTdu.tduClass === TduClass.Invalid) throw new Error("Unknown type.");
  const valuesStart = keysTdu.payloadOffset + keysTdu.payloadLength;
  const valuesTdu = await ParsedTdu.parseAsync(item.data, valuesStart, ends, warehouse, resolver, requestSequence);
  if (valuesTdu.tduClass === TduClass.Invalid) throw new Error("Unknown type.");

  const keys = (
    await D.typedArrayItemsAsync(keysTdu, tru.subTypes[0], warehouse, resolver, requestSequence ?? null)
  ).map((key) => Number(key));
  const seen = new Set<number>();
  for (const key of keys) {
    if (seen.has(key)) throw new CallValueError(LeaseErrors.argumentRepeated(key));
    seen.add(key);
  }

  const values = await readLeasedItems(
    valuesTdu.data,
    valuesTdu.payloadOffset,
    valuesTdu.payloadOffset + valuesTdu.payloadLength,
    options,
    (current, previous, at) => {
      // A value without its key: the counts disagree, which is checked below.
      if (at >= keys.length) throw new CallValueError(LeaseErrors.mapCounts(keys.length, at + 1));
      return readItem(keys[at])(current, previous);
    },
  );
  if (values.length !== keys.length) throw new CallValueError(LeaseErrors.mapCounts(keys.length, values.length));
  ensureCollectionCount(warehouse, keys.length, 16);

  const map = new Map<number, unknown>();
  for (let i = 0; i < keys.length; i++) map.set(keys[i], values[i]);
  return { form: "map", value: map };
}

/**
 * Reads the value of a call request (docs/tensor-arguments.md, "Call requests"): the list
 * `[target..., Arguments, Leases]` at `offset`, then optionally `Deadline`
 * (docs/call-deadline.md, "Wire"), items after it ignored. `Arguments` is the positional `List` or the `TypedMap<UInt8, Dynamic>`; each argument may be a head, and so may
 * each field of a `Record` or element of a `Tuple` that is an argument, nothing deeper. Every
 * head becomes a {@link LeaseRef} with the id `Leases` names for it in byte order.
 *
 * @param targetCount the items before `Arguments` ({@link callTargetCount})
 * @throws CallValueError when a rule of the value or of `Leases` is broken; any other error
 *   when an item cannot be decoded (a head where none may be among them). Both are parse errors.
 */
export async function readCallRequest(
  data: Uint8Array,
  offset: number,
  targetCount: number,
  options: CallRequestReadOptions,
): Promise<CallRequestRead> {
  const { warehouse = null, resolver, requestSequence = null } = options;
  const decodedBefore = wellKnownRecordsDecoded();
  const { items } = await listItems(data, offset, options);
  if (items.length < targetCount + 2) throw new CallValueError(LeaseErrors.callItems(items.length, targetCount + 2));

  // The ids first: they are paired with the heads as the heads are read.
  const ids = await readLeasesItem(items[targetCount + 1], items[targetCount], options);
  const counter = new HeadCounter(ids, options.senderParity);

  const last = items[targetCount + 2];
  const deadline = last === undefined ? null : await readDeadlineItem(last, options);
  if (deadline !== null) options.onDeadline?.(deadline);

  const target: unknown[] = [];
  for (let i = 0; i < targetCount; i++) {
    const current = items[i];
    if (current.identifier === TduIdentifier.TypeContinuation && i > 0) {
      current.tduClass = items[i - 1].tduClass;
      current.identifier = items[i - 1].identifier;
      current.metadata = items[i - 1].metadata;
    }
    target.push(await parseAsyncTdu(current, warehouse, resolver, requestSequence));
  }

  const args = await readArguments(items[targetCount], counter, options);
  counter.check();
  return {
    target,
    form: args.form,
    arguments: args.value,
    leases: counter.leases,
    deadline,
    wellKnown: wellKnownRecordsDecoded() !== decodedBefore,
  };
}

/**
 * Reads the value of a `Leased` reply (docs/tensor-arguments.md, "Reply: Leased"): the list
 * `[Value, Leases]` at `offset`, items after `Leases` ignored. The value may be a head, or a
 * `Record` or `Tuple` with heads as fields or elements; it has at least one.
 *
 * @throws CallValueError when a rule of the value or of `Leases` is broken; any other error
 *   when the value cannot be decoded. Both are parse errors.
 */
export async function readLeasedReply(
  data: Uint8Array,
  offset: number,
  options: CallReadOptions,
): Promise<LeasedReplyRead> {
  const { warehouse = null, resolver, requestSequence = null } = options;
  const decodedBefore = wellKnownRecordsDecoded();
  const { items } = await listItems(data, offset, options);
  if (items.length < 2) throw new CallValueError(LeaseErrors.callItems(items.length, 2));

  const ids = await readLeasesItem(items[1], items[0], options);
  const counter = new HeadCounter(ids, options.senderParity);
  const value = await D.leasedItemParserAsync(items[0], null, warehouse, resolver, requestSequence, (head, member) =>
    counter.take(head, { argument: null, member }),
  );
  if (counter.count === 0) throw new CallValueError(LeaseErrors.noHead);
  counter.check();
  return { value, leases: counter.leases, wellKnown: wellKnownRecordsDecoded() !== decodedBefore };
}

// ---- composing -------------------------------------------------------------------

/** What a composer of this module composes with. */
export interface CallComposeOptions {
  warehouse?: unknown;
  /** The connection the message is for: its peer's limits bound what is composed. */
  connection?: unknown;
  /** The parity of the sender; when given, an id of it named twice is refused here. */
  senderParity?: LeaseParity;
}

/** What {@link composeCallRequest} composes with. */
export interface CallRequestComposeOptions extends CallComposeOptions {
  /** `Deadline`: the milliseconds left; left out of the request when the call has none. */
  deadline?: number | null;
}

/** A composed call request or `Leased` reply, and the lease ids of its heads in byte order. */
export interface ComposedLeases {
  /** The value of the message: the bytes after its header and callback id. */
  value: Uint8Array;
  /** `Leases`: the id of every head, in the order of the heads in `value`. Empty without heads. */
  leases: number[];
}

function checkComposedIds(leases: readonly number[], senderParity: LeaseParity | undefined): void {
  if (senderParity === undefined) return;
  const own = new Set<number>();
  for (const id of leases) {
    if (parityOf(id) !== senderParity) continue;
    if (own.has(id)) throw new Error(LeaseErrors.leaseRepeated(id));
    own.add(id);
  }
}

/** `Leases`: `Null` without heads, never an empty list. */
function leasesItem(leases: readonly number[], warehouse: unknown, connection: unknown): Tdu {
  return composeInternal(leases.length === 0 ? null : typedList(t.u32, [...leases]), warehouse, connection);
}

/** The `Arguments` of a call, its heads where they may be. Run inside {@link composeLeased}. */
function composeArguments(
  args: readonly unknown[] | ReadonlyMap<number, unknown>,
  warehouse: unknown,
  connection: unknown,
): Tdu {
  if (Array.isArray(args)) {
    const items: Tdu[] = [];
    for (const arg of args) {
      ensureRemoteCollectionCount(connection, items.length + 1, 8);
      items.push(composeInternal(arg, warehouse, connection));
    }
    const content = joinItems(items, null);
    return new Tdu(TduIdentifier.List, content, content.length);
  }

  if (args instanceof Map) {
    // TypedMap<UInt8, Dynamic>, as `typedMap(t.u8, t.dynamic, args)` composes it, the values
    // being where a head may be.
    const keys: Tdu[] = [];
    const values: Tdu[] = [];
    ensureRemoteCollectionCount(connection, args.size, 8);
    for (const [key, value] of args) {
      if (!Number.isInteger(key) || key < 0 || key > 0xff)
        throw new RangeError(`An argument index is 0 to 255; ${String(key)} is not one.`);
      keys.push(composeInternal(u8(key), warehouse, connection));
      values.push(composeInternal(value, warehouse, connection));
    }
    const keyBlock = joinItems(keys, t.u8);
    const valueBlock = joinItems(values, t.dynamic);
    const content = new Uint8Array([
      ...new Tdu(TduIdentifier.TypeOfTarget, keyBlock, keyBlock.length).composed,
      ...new Tdu(TduIdentifier.TypeOfTarget, valueBlock, valueBlock.length).composed,
    ]);
    return new Tdu(
      TduIdentifier.Typed,
      content,
      content.length,
      new TruComposite(TruIdentifier.TypedMap, false, [t.u8, t.dynamic] as Tru[]),
      connection,
    );
  }

  throw new TypeError("The arguments of a call are an array, or a Map of argument index to value.");
}

/**
 * Composes the value of a call request (docs/tensor-arguments.md, "Call requests"):
 * `[target..., Arguments, Leases]`, and `Deadline` last when the call has one. `args` is an array (the positional `List`) or a `Map` of
 * argument index to value (the indexed `TypedMap<UInt8, Dynamic>`, never the dynamic `Map`). An
 * argument may be a {@link LeaseRef}, and so may a field of a record or an element of a
 * `TypedTuple` that is an argument; it is written as its head, in the complete typed form, and
 * its id goes into `Leases` in byte order. `Leases` is `Null` when there is no head.
 *
 * @param target the items before `Arguments`, e.g. `[u32(resourceId), u16(index)]`
 * @throws Error for a `LeaseRef` anywhere else, or a `TensorHead` that is no lease;
 *   `RemoteParserLimitException` when the peer's limits refuse what is inline.
 */
export function composeCallRequest(
  target: readonly unknown[],
  args: readonly unknown[] | ReadonlyMap<number, unknown>,
  options: CallRequestComposeOptions = {},
): ComposedLeases {
  const { warehouse = null, connection = null, deadline = null } = options;
  if (deadline !== null && !isCallDeadline(deadline)) throw new RangeError(LeaseErrors.deadline);
  const items = target.map((item) => composeInternal(item, warehouse, connection));
  const { result, leases } = composeLeased(() => composeArguments(args, warehouse, connection));
  checkComposedIds(leases, options.senderParity);
  items.push(result, leasesItem(leases, warehouse, connection));
  if (deadline !== null) items.push(composeInternal(u32(deadline), warehouse, connection));

  const content = joinItems(items, null);
  const value = new Tdu(TduIdentifier.List, content, content.length).composed;
  ensureRemotePacketSize(connection, value.length);
  return { value, leases };
}

/**
 * Composes the value of a `Leased` reply (docs/tensor-arguments.md, "Reply: Leased"):
 * `[Value, Leases]`. The result may be a {@link LeaseRef}, or a record or `TypedTuple` with
 * `LeaseRef` fields or elements, and holds at least one.
 *
 * @throws Error when the result holds no lease (it is sent as `Completed`), or holds one where a
 *   head may not be.
 */
export function composeLeasedReply(result: unknown, options: CallComposeOptions = {}): ComposedLeases {
  const { warehouse = null, connection = null } = options;
  const { result: tdu, leases } = composeLeased(() => composeInternal(result, warehouse, connection));
  if (leases.length === 0) throw new Error(LeaseErrors.noHead);
  checkComposedIds(leases, options.senderParity);

  const content = joinItems([tdu, leasesItem(leases, warehouse, connection)], null);
  const value = new Tdu(TduIdentifier.List, content, content.length).composed;
  ensureRemotePacketSize(connection, value.length);
  return { value, leases };
}

// ---- which tensors are leased ------------------------------------------------------

/** What a sender decides with (docs/tensor-arguments.md, "Sender: head or inline"). */
export interface LeaseChoiceLimits {
  /** The peer's `MaximumAllocationSize`; 0 is no limit. */
  maximumAllocationSize: number;
  /** The peer's `MaximumPacketSize`; 0 is no limit. */
  maximumPacketSize: number;
  /** The sender's `InlineTensorLimit`; 0 is unset. */
  inlineTensorLimit: number;
  /** Bytes of tensor elements the message holds inline besides these tensors. */
  alreadyInline?: number;
}

/**
 * Which of a message's tensors are leased (docs/tensor-arguments.md, "Sender: head or
 * inline", rules 1 to 3; the rule of docs/tensor-large.md, "Node: head or inline", applied to a
 * message): one above the peer's allocation limit or above the inline limit; then, while the
 * tensors left inline pass half of the peer's packet limit, the largest, the earlier first among
 * equals. A tensor without elements (0 bytes) is never leased.
 *
 * @param byteLengths the bytes of the elements of each tensor, in byte order
 * @returns for each tensor, whether it is leased
 */
export function chooseLeases(byteLengths: readonly number[], limits: LeaseChoiceLimits): boolean[] {
  return planLeases(byteLengths, null, limits).leased;
}

/** What {@link planLeases} decides: which items are leased, and whether rule 6 refuses the message. */
export interface LeasePlan {
  /** For each item, whether it is leased. */
  leased: boolean[];
  /** Whether sender rule 6 refuses the message (docs/tensor-ragged.md, "Leases"). */
  refused: boolean;
}

/**
 * {@link chooseLeases} with ragged values (docs/tensor-ragged.md, "Leases"). An item is a tensor
 * (`offsetBytes` 0) or a ragged value: `byteLengths` its element bytes, what a lease moves, and
 * `offsetBytes` the bytes of its offsets, which stay inline when it is leased. Rules 1 to 3, and
 * the largest-first order of rule 2, use the content length, the sum of the two; an item without
 * elements is passed over by them and its offsets count as inline.
 *
 * Rule 6 refuses the message when one item's offsets are above the smaller of the peer's
 * `MaximumAllocationSize` and half its `MaximumPacketSize`, or when rule 2 has leased every item
 * with elements and the offsets left inline (of the leased ragged values and of those without
 * elements) still pass half the packet limit. `alreadyInline` takes part in rule 2 as in
 * {@link chooseLeases}, and not in rule 6, which counts the offsets alone.
 *
 * @param offsetBytes the offset bytes of each item, or `null` when every item is a tensor
 */
export function planLeases(
  byteLengths: readonly number[],
  offsetBytes: readonly number[] | null,
  limits: LeaseChoiceLimits,
): LeasePlan {
  const allocation = limits.maximumAllocationSize;
  const packet = limits.maximumPacketSize;
  const inlineLimit = limits.inlineTensorLimit;
  const half = Math.floor(packet / 2);
  const leased = byteLengths.map(() => false);
  const offsetsOf = (index: number): number => offsetBytes?.[index] ?? 0;

  // Rule 6, its first half: offsets that no packet carries.
  let offsetsTotal = 0;
  for (let index = 0; index < byteLengths.length; index++) {
    const offsets = offsetsOf(index);
    offsetsTotal += offsets;
    if ((allocation > 0 && offsets > allocation) || (packet > 0 && offsets > half))
      return { leased, refused: true };
  }

  const inline: Array<{ index: number; bytes: number }> = [];
  let total = limits.alreadyInline ?? 0;
  byteLengths.forEach((elements, index) => {
    const offsets = offsetsOf(index);
    if (!(elements > 0)) {
      total += offsets;
      return;
    }
    const bytes = elements + offsets;
    if ((allocation > 0 && bytes > allocation) || (inlineLimit > 0 && bytes > inlineLimit)) {
      leased[index] = true;
      total += offsets;
      return;
    }
    inline.push({ index, bytes });
    total += bytes;
  });

  if (packet <= 0 || total <= half) return { leased, refused: false };

  // Largest first; among equals the earlier, as a stable sort leaves them.
  inline.sort((a, b) => b.bytes - a.bytes);
  for (const { index, bytes } of inline) {
    leased[index] = true;
    total -= bytes - offsetsOf(index);
    if (total <= half) return { leased, refused: false };
  }
  // Rule 6, its second half: everything with elements is leased and the offsets still pass half.
  return { leased, refused: offsetsTotal > half };
}

// ---- region reads: GetPropertyRegion and GetLeaseRegion ----------------------------

/**
 * `Offset` and `Size`, the tail `GetPropertyRegion` and `GetLeaseRegion` share
 * (docs/tensor-arguments.md, "Room for F, Q2 and I"): `TypedList<UInt32>` each, `Size` written
 * as a continuation of `Offset` by the list it is in.
 */
export function regionRequestTail(offset: readonly number[], size: readonly number[]): unknown[] {
  return [typedList(t.u32, [...offset]), typedList(t.u32, [...size])];
}

/** `Offset` and `Size` at `items[at]` and `items[at + 1]`, each `null` when it is no list of indexes. */
export function readRegionRequestTail(
  items: readonly unknown[],
  at: number,
): { offset: number[] | null; size: number[] | null } {
  return { offset: readRegionOffset(items[at]), size: readRegionOffset(items[at + 1]) };
}

/** The value of `GetLeaseRegion` (docs/tensor-arguments.md, "Request: GetLeaseRegion"). */
export interface LeaseRegionRequest {
  leaseId: number;
  offset: number[];
  size: number[];
}

/**
 * Composes the value of `GetLeaseRegion`: `[LeaseId, Offset, Size]`, `LeaseId` unsigned in
 * the fewest bytes.
 */
export function composeLeaseRegionRequest(
  leaseId: number,
  offset: readonly number[],
  size: readonly number[],
  connection: unknown = null,
): Uint8Array {
  if (!Number.isInteger(leaseId) || leaseId < 0 || leaseId > 0xffffffff)
    throw new RangeError(`A lease id is a UInt32; ${String(leaseId)} is not one.`);
  return compose([u32(leaseId), ...regionRequestTail(offset, size)], null, connection);
}

/**
 * Reads the value of `GetLeaseRegion`. The id is not checked against anything here: an id the
 * receiver holds no lease under, 0 included, is answered `LeaseNotFound` by the connection.
 *
 * @throws CallValueError when an item is missing or not of its type (a `ParseError`)
 */
export async function readLeaseRegionRequest(
  data: Uint8Array,
  offset: number,
  warehouse: unknown = null,
): Promise<LeaseRegionRequest> {
  const { value } = await parseAsync(data, offset, warehouse, undefined, null);
  if (!Array.isArray(value) || value.length < 3)
    throw new CallValueError("GetLeaseRegion has three items: LeaseId, Offset and Size.");
  const leaseId = typeof value[0] === "bigint" ? Number(value[0]) : value[0];
  if (typeof leaseId !== "number" || !Number.isInteger(leaseId) || leaseId < 0 || leaseId > 0xffffffff)
    throw new CallValueError("The LeaseId of GetLeaseRegion is an unsigned integer.");
  const tail = readRegionRequestTail(value, 1);
  if (tail.offset === null || tail.size === null)
    throw new CallValueError("The Offset and Size of GetLeaseRegion are lists of indexes.");
  return { leaseId, offset: tail.offset, size: tail.size };
}

/**
 * Composes the reply of a region read, `GetPropertyRegion` or `GetLeaseRegion`: `[Age, Value]`,
 * `Age` 0 for a lease, which has one revision.
 */
export function composeRegionReply(age: number | bigint, region: Tensor, connection: unknown = null): Uint8Array {
  return compose([u64(BigInt(age)), region], null, connection);
}

/**
 * Reads the decoded reply of a region read. A head as the `Value` never gets here: the general
 * parser refuses it (docs/tensor-arguments.md, "Room for F, Q2 and I").
 *
 * @throws CallValueError when it is not `[Age, Tensor]`; a ragged `Value` with the message of
 *   docs/tensor-ragged.md ("Heads")
 */
export function readRegionReply(value: unknown): { age: bigint; value: Tensor } {
  // A ragged value decodes, and is refused before the region is looked at (docs/tensor-ragged.md, "Heads").
  if (Array.isArray(value) && value[1] instanceof RaggedTensor) throw new CallValueError(raggedRegionValueMessage(value[1]));
  if (!Array.isArray(value) || value.length < 2 || !(value[1] instanceof Tensor))
    throw new CallValueError("The reply to a region read carried no tensor.");
  const age = value[0];
  if (typeof age !== "number" && typeof age !== "bigint")
    throw new CallValueError("The age of a region read is an unsigned integer.");
  return { age: BigInt(age), value: value[1] };
}

// ---- LeaseEnded ---------------------------------------------------------------------

/** The value of `LeaseEnded` (docs/tensor-arguments.md, "Notification: LeaseEnded"). */
export interface LeaseEndedValue {
  /** The ids that end. */
  leases: number[];
  /** The exception code, kept as its number when this library does not know it; `null` for a release. */
  code: number | null;
}

/** Composes the value of `LeaseEnded`: `[Leases, Code]`, `Code` unsigned in the fewest bytes or `Null`. */
export function composeLeaseEnded(leases: readonly number[], code: number | null, connection: unknown = null): Uint8Array {
  if (code !== null && (!Number.isInteger(code) || code < 0 || code > 0xffff))
    throw new RangeError(`An exception code is a UInt16; ${String(code)} is not one.`);
  return compose([typedList(t.u32, [...leases]), code === null ? null : u16(code)], null, connection);
}

/**
 * Reads the value of `LeaseEnded`. An id the receiver does not know is the connection's to
 * ignore; a code it does not know is kept as its number.
 *
 * @throws CallValueError when an item is missing or not of its type (the notification is dropped)
 */
export async function readLeaseEnded(data: Uint8Array, offset: number, warehouse: unknown = null): Promise<LeaseEndedValue> {
  const tdu = await ParsedTdu.parseAsync(data, offset, data.length, warehouse, undefined, null);
  if (tdu.tduClass === TduClass.Invalid) throw new Error("DataType can't be parsed.");
  if (tdu.identifier !== TduIdentifier.List) throw new CallValueError("LeaseEnded is a list: Leases and Code.");
  const ends = tdu.payloadOffset + tdu.payloadLength;
  const first = await ParsedTdu.parseAsync(data, tdu.payloadOffset, ends, warehouse, undefined, null);
  if (first.tduClass === TduClass.Invalid || !isUInt32List(first))
    throw new CallValueError("The Leases of LeaseEnded is a TypedList<UInt32>.");
  const leases = ((await parseAsyncTdu(first, warehouse, undefined, null)) as unknown[]).map((id) => Number(id));

  const at = tdu.payloadOffset + first.totalLength;
  if (at >= ends) throw new CallValueError("LeaseEnded has two items: Leases and Code.");
  const { value } = await parseAsync(data.subarray(0, ends), at, warehouse, undefined, null);
  if (value === null) return { leases, code: null };
  const code = typeof value === "bigint" ? Number(value) : value;
  if (typeof code !== "number" || !Number.isInteger(code) || code < 0 || code > 0xffff)
    throw new CallValueError("The Code of LeaseEnded is a UInt16 or null.");
  return { leases, code };
}
