import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { AsyncReply } from "../../src/core/AsyncReply.js";
import { compose, parse, parseAsync, parseNotificationAsync, parseStateAsync } from "../../src/data/Codec.js";
import * as DC from "../../src/data/DC.js";
import { t, typedList, typedMap, typedTuple } from "../../src/data/descriptors.js";
import { LeaseRef } from "../../src/data/LeaseRef.js";
import {
  LeaseErrors,
  callTargetCount,
  chooseLeases,
  composeCallRequest,
  composeLeaseEnded,
  composeLeaseRegionRequest,
  composeLeasedReply,
  composeRegionReply,
  CallValueError,
  isLeasedAnswerable,
  planLeases,
  readCallRequest,
  readLeaseEnded,
  readLeaseRegionRequest,
  readLeasedReply,
  readRegionReply,
} from "../../src/data/Leases.js";
import { StreamErrors, composePullStream, composeStreamItem, readPullStream, readStreamItem } from "../../src/data/StreamItems.js";
import {
  Tensor,
  float8E4M3FromNumber,
  float8E4M3ToNumber,
  float8E5M2FromNumber,
  float8E5M2ToNumber,
  tensorDtypeName,
  type TensorData,
} from "../../src/data/Tensor.js";
import { castToDeclared } from "../../src/data/TensorCast.js";
import {
  RaggedTensor,
  raggedLengthMismatch,
  raggedRegionValueMessage,
  raggedRowsRegion,
  type RaggedDimension,
} from "../../src/data/RaggedTensor.js";
import { TensorChunks, type TensorBox } from "../../src/data/TensorChunks.js";
import { RaggedHead, TensorHead } from "../../src/data/TensorHead.js";
import { TensorRegion } from "../../src/data/TensorRegion.js";
import { Tru, TruComposite, TruRagged, TruTensor, TruTypeDef, tensorElementSize } from "../../src/data/Tru.js";
import { TruIdentifier } from "../../src/data/TruIdentifier.js";
import { Uuid } from "../../src/data/Uuid.js";
import { u8, u16, u32, u64 } from "../../src/data/widths.js";
import { ExceptionCode } from "../../src/core/ExceptionCode.js";
import { EpAuthPacketHeader } from "../../src/net/packets/EpAuthPacketHeader.js";
import { EpPacket } from "../../src/net/packets/EpPacket.js";
import { EpPacketMethod } from "../../src/net/packets/EpPacketMethod.js";
import { EpPacketNotification } from "../../src/net/packets/EpPacketNotification.js";
import { EpPacketReply } from "../../src/net/packets/EpPacketReply.js";
import { EpPacketRequest } from "../../src/net/packets/EpPacketRequest.js";
import { EpConnection } from "../../src/protocol/EpConnection.js";
import { SharedPropertyPacket } from "../../src/protocol/SharedPropertyPacket.js";
import { Export } from "../../src/resource/decorators.js";
import type { IResource } from "../../src/resource/IResource.js";
import { Record as EsiurRecord } from "../../src/resource/records.js";
import { RegionLog } from "../../src/resource/RegionLog.js";
import { Resource } from "../../src/resource/Resource.js";
import type { LocalTypeDef } from "../../src/resource/typedef.js";
import { ResourceCursor } from "../../src/resource/ResourceCursor.js";
import {
  ResourceJournalBuffer,
  ResourceJournalEntryKind,
  ensureValidJournalQuery,
  type ResourceJournalEntry,
  type ResourceJournalPage,
  type ResourceJournalQuery,
} from "../../src/resource/ResourceJournal.js";
import { Warehouse } from "../../src/resource/Warehouse.js";
import { MemoryStore } from "../../src/stores/MemoryStore.js";
import {
  QuantizedTensor,
  validateQuantizedDeep,
  validateQuantizedReceived,
  validateQuantizedValue,
} from "../../src/resource/QuantizedTensor.js";
import {
  QUANTIZED_TENSOR_TYPEDEF_ID,
  isWellKnownTypeDefId,
  wellKnownRecordsDecoded,
  wellKnownTypeDefById,
  wellKnownTypeDefByType,
} from "../../src/data/wellKnown.js";
import { composeForSignature, name64, signatureOf } from "../../src/data/typeDefSignature.js";

/**
 * Cross-implementation tensor vectors (docs/tensor-type.md, "Conformance").
 * The file is written by `tools/gen-tensor-fixture.mjs`; the .NET library reads
 * the same file. Every entry is checked in both directions: composing the
 * described value gives `hex`, and parsing `hex` gives the described value.
 * The JSON sections hold JSON text: `Tensor.toJSON` writes `json` exactly, and
 * `Tensor.fromJSON` reads it, the nested arrays of `jsonNested` and the texts
 * of `jsonReads`, and refuses every text of `jsonRejects`.
 * The region sections hold a tensor and a region of it: `copyRegion` gives
 * `region`, assigning `patch` gives `after`, and a region of `regionRejects`
 * fails with `message`. `notifications` holds whole packets of
 * `PropertyModified` and `PropertyRegionModified`: the composer of the shared
 * packet gives `packet` exactly, and `packet` parses to the described arguments.
 * The journal sections are for "Journaling region updates": `journalReplies`
 * holds replies to `QueryResourceJournal`, which the composer writes as
 * `payload` and the client reads as the described page; `journalScripts` holds
 * appends to a bounded journal, with what it retains afterwards and the state
 * of every property at every revision; `journalRejects` holds the queries a
 * journal refuses, with the text of the error.
 * The sections for tensors beyond one packet, region writes and regions on
 * reattach (docs/tensor-large.md, docs/tensor-region-writes.md,
 * docs/tensor-reattach.md): `heads` holds a head alone and in each of its four
 * positions, and `headRejects` the same bytes where a value is expected;
 * `chunkPlans` holds a box and the chunks a load fetches it in; `regionLogs`
 * holds modifications of one property, with the change log and the answer of a
 * reattach to every age after each; `regionReads` and `regionWrites` hold the
 * arguments of `GetPropertyRegion` and `SetPropertyRegion` and of their
 * replies; `reattach` holds requests with `Ages` and replies with `Regions`.
 * The lease sections (docs/tensor-arguments.md): `leasedCalls` and
 * `leasedReplies` hold call requests and `Leased` replies with heads, which
 * compose to `packet` and read back with their lease ids; `leaseReads` holds
 * `GetLeaseRegion` with its reply and `LeaseEnded`; `leaseChoices` which
 * tensors of a message are leased; `leaseRejects` messages refused, with the
 * error the document gives; `leaseScripts` packet sequences with their
 * outcome, whose packets are checked here and whose outcome belongs to the
 * connection.
 * `callDeadlines` (docs/call-deadline.md) holds call requests that end in a
 * `Deadline`, and the ones refused for it.
 * The stream sections (docs/stream-items.md): `streamItems` holds `Chunk`
 * replies and the item of each, `pulls` `PullStream` requests and the stream
 * each names; `streamItemRejects` and `pullRejects` the ones refused.
 * The quantized sections (docs/tensor-quantized.md): `wellKnown` pins the
 * built-in definition of `Esiur.QuantizedTensor` (its fixed TypeDefInfo and
 * signature) and the references to it; `quantized` holds records that compose
 * to `hex`, read back and dequantize to Float32 bits; `quantizedAccepts` holds
 * declarations and values a member accepts; `quantizedRejects` holds records
 * that decode and fail validation with `message`, that record inside a list,
 * a map, a tuple and another record, which a receiver refuses with the same
 * `message`, and references that fail to parse; `quantizedFields`
 * holds records whose integer fields are sent as other types (rule 0), refused
 * with `message` or equal to a `quantized` record.
 */

type ElementName =
  | "Bool"
  | "UInt8"
  | "Int8"
  | "UInt16"
  | "Int16"
  | "UInt32"
  | "Int32"
  | "Float32"
  | "UInt64"
  | "Int64"
  | "Float64"
  | "Float16"
  | "BFloat16"
  | "Float8E4M3"
  | "Float8E5M2";

/** docs/tensor-quantized.md, "Narrowing": a narrowing of binary64 bits, or Casting rule 2. */
type Float8NarrowingEntry =
  | {
      name: string;
      kind: "narrow";
      element: "Float8E4M3" | "Float8E5M2";
      input: string;
      bits: string;
      saturateBits: string;
      signVisible: boolean;
    }
  | { name: string; kind: "cast"; element: "Float8E4M3" | "Float8E5M2"; declared: string; list: number[]; dataHex: string };

interface TensorFixture {
  fixtureVersion: number;
  protocolVersion: number;
  producer: string;
  encoding: string;
  descriptors: Array<{
    name: string;
    element: ElementName;
    nullable: boolean;
    rank: number | null;
    sizes: Array<number | null>;
    hex: string;
  }>;
  tensors: Array<{ name: string; element: ElementName; shape: number[]; dataHex: string; hex: string }>;
  floatLists: Array<{ name: string; element: "Float32" | "Float64"; dataHex: string; hex: string }>;
  floatMaps: Array<{
    name: string;
    keys: number[];
    valueElement: "Float32" | "Float64";
    valuesHex: string;
    hex: string;
  }>;
  /** An item with `offsets` is a ragged value, in a list declared `TypedList<Ragged<element>>`. */
  tensorLists: Array<{
    name: string;
    element: ElementName;
    items: Array<{ element: ElementName; shape: number[]; offsets?: number[][]; dataHex: string }>;
    hex: string;
  }>;
  rejects: Array<{ name: string; hex: string; reason: string }>;
  /** A tensor and the JSON text it is written as. */
  json: Array<{ name: string; element: ElementName; shape: number[]; dataHex: string; json: string }>;
  /** Nested arrays, as JSON text, and the tensor of `element` they are read as. */
  jsonNested: Array<{ name: string; element: ElementName; json: string; shape: number[]; dataHex: string }>;
  /** JSON text that a reader told `element` (null: told nothing) must refuse. */
  jsonRejects: Array<{ name: string; element: ElementName | null; json: string; reason: string }>;
  /** The object form in texts no writer here produces, and the tensor a reader told `declared` reads. */
  float8Narrowing: Float8NarrowingEntry[];
  jsonReads: Array<{
    name: string;
    declared: ElementName | null;
    json: string;
    element: ElementName;
    shape: number[];
    dataHex: string;
  }>;
  /**
   * A region of a tensor. `whole`, `region`, `patch` and `after` are raw
   * little-endian elements in hex: the tensor, the region copied out of it,
   * other elements of the region's size, and the tensor once those are assigned.
   */
  regions: Array<{
    name: string;
    dtype: DtypeName;
    shape: number[];
    /** A ragged value: its offsets; `shape` writes "~" and the region addresses its values tensor. */
    offsets?: number[][];
    offset: number[];
    size: number[];
    whole: string;
    region: string;
    patch: string;
    after: string;
  }>;
  /** A region that does not exist in the tensor, and the text of the error. */
  regionRejects: Array<{
    name: string;
    dtype: DtypeName;
    shape: number[];
    offsets?: number[][];
    offset: number[];
    size: number[];
    message: string;
  }>;
  /**
   * A notification as a node sends it. `action` is 0 (PropertyModified, `base`
   * and `offset` null) or 2 (PropertyRegionModified). `base` is the age the
   * property had before the region update, as a decimal string like `revision`.
   * `generation`, `data` and `packet` are hex; `packet` starts with the byte
   * 0x20 or 0x22.
   */
  notifications: Array<{
    name: string;
    action: 0 | 2;
    resourceId: number;
    generation: string;
    revision: string;
    recordedAt: string;
    index: number;
    base: string | null;
    offset: number[] | null;
    dtype: DtypeName;
    shape: number[];
    offsets?: number[][];
    data: string;
    packet: string;
  }>;
  /**
   * A reply to `QueryResourceJournal`. `payload` is its nine arguments as one
   * list: the three cursors as generation and revision, `cursorExpired`,
   * `hasMore`, and the entries, each the list of generation, revision,
   * recordedAt, kind, memberIndex and value. The value of a kind 2 entry is the
   * list of the offset and the tensor.
   */
  journalReplies: Array<{
    name: string;
    oldestAvailable: JournalCursor;
    highWatermark: JournalCursor;
    next: JournalCursor;
    cursorExpired: boolean;
    hasMore: boolean;
    entries: Array<
      JournalCursor & { recordedAt: string; kind: 0 | 1 | 2; memberIndex: number; value: JournalValue }
    >;
    payload: string;
  }>;
  /**
   * Appends to a `ResourceJournalBuffer(maximumEntries, maximumBytes)`, one per
   * step, and what it holds afterwards. `whole` is the live tensor after the
   * change of a region step. `retained` is what a query from an empty cursor
   * returns, `propertyRevisions` the revisions it returns with `kind =
   * PropertyModified`, and `states` the answer to every state query.
   */
  journalScripts: Array<{
    name: string;
    maximumEntries: number;
    maximumBytes: number;
    generation: string;
    steps: Array<{
      op: "whole" | "region" | "event";
      revision: string;
      recordedAt: string;
      memberIndex: number;
      retain: boolean;
      value: JournalValue;
      whole: (JournalTensor & { offsets?: number[][] }) | null;
    }>;
    head: string;
    discardedThrough: string;
    oldestAvailable: string;
    retained: Array<{ revision: string; kind: 0 | 1 | 2; memberIndex: number; value: JournalValue }>;
    propertyRevisions: string[];
    states: Array<{
      memberIndex: number;
      throughRevision: string | null;
      cursorExpired: boolean;
      next: string;
      entry: { revision: string; recordedAt: string; value: JournalValue } | null;
    }>;
  }>;
  /** A query a journal refuses. `kind` and `memberIndex` are null when the query has none. */
  journalRejects: Array<{
    name: string;
    state: boolean;
    kind: 0 | 1 | 2 | null;
    memberIndex: number | null;
    message: string;
  }>;
  /**
   * A head in one of its four positions. `value`: `hex` is the head alone. The notifications:
   * `packet` is a whole packet. `attach` and `reattach`: `payload` is the arguments of the reply.
   */
  heads: Array<{
    name: string;
    position: "value" | "propertyModified" | "propertyRegionModified" | "attach" | "reattach";
    dtype?: DtypeName;
    shape?: number[];
    offsets?: number[][];
    byteLength?: number;
    hex?: string;
    action?: 0 | 2;
    resourceId?: number;
    generation?: string;
    revision?: string;
    recordedAt?: string;
    index?: number;
    base?: string | null;
    offset?: number[] | null;
    packet?: string;
    typeDefId?: string;
    link?: string;
    hops?: number;
    reset?: boolean;
    properties?: FixtureState[];
    payload?: string;
  }>;
  /** A head where a value is expected. With `stateIndex` the bytes are the arguments of a notification. */
  headRejects: Array<{ name: string; hex: string; stateIndex: number | null; reason: string }>;
  /** A box and the chunks it is fetched in. */
  chunkPlans: Array<{
    name: string;
    offset: number[];
    size: number[];
    elementSize: number;
    maximumBytes: number;
    limits: {
      chunkSize: number;
      localAllocation: number;
      localPacket: number;
      remoteAllocation: number;
      remotePacket: number;
      encrypted: boolean;
      localEncryptedRecord: number;
      remoteEncryptedRecord: number;
    } | null;
    chunks: FixtureBox[];
  }>;
  /** Modifications of one tensor property, with the change log and the answers of a reattach after each. */
  regionLogs: Array<{
    name: string;
    shape: number[];
    maximumEntries: number;
    maximumBoxes: number;
    steps: Array<{
      op: "whole" | "region";
      revision: string;
      offset: number[] | null;
      size: number[] | null;
      floor: string | null;
      log: Array<FixtureBox & { revision: string }>;
      answers: Array<{ age: string; answer: "nothing" | "whole" | FixtureBox[] }>;
    }>;
  }>;
  /** `GetPropertyRegion`: the arguments of the request and of the reply. */
  regionReads: Array<{
    name: string;
    resourceId: number;
    index: number;
    dtype: DtypeName;
    shape: number[];
    offsets?: number[][];
    /** The rows `GetRows` reads; its run is `offset` and `size`. */
    rows?: { first: number; count: number };
    /** A reply whose region is refused, with this text; the entry then has no `region`. */
    message?: string;
    whole: string;
    offset: number[];
    size: number[];
    age: string;
    request: string;
    region: string;
    reply: string;
  }>;
  /** `SetPropertyRegion`: the request, the reply, the tensor afterwards and the notification. */
  regionWrites: Array<{
    name: string;
    resourceId: number;
    index: number;
    dtype: DtypeName;
    shape: number[];
    offsets?: number[][];
    rows?: { first: number; count: number };
    /** A write the node refuses, with this text; the entry then has no `reply`, `after` or `notification`. */
    message?: string;
    patchDtype?: DtypeName;
    whole: string;
    offset: number[];
    size: number[];
    patch: string;
    base: string | null;
    age: string;
    generation: string;
    revision: string;
    recordedAt: string;
    request: string;
    reply: string;
    after: string;
    notification: string;
  }>;
  /** `ReattachResource`: requests with `Ages` and replies with `Regions`. */
  reattach: Array<{
    name: string;
    kind: "request" | "reply";
    link: string | null;
    resourceId: number | null;
    generation: string;
    revision: string;
    ages?: Array<[number, string]> | null;
    regions?: Array<{
      index: number;
      age: string;
      recordedAt: string;
      base: string;
      boxes: Array<JournalTensor & { offset: number[] }>;
    }> | null;
    payload: string;
  }>;
  /** Call requests whose arguments hold heads. */
  leasedCalls: Array<{
    name: string;
    request: "InvokeFunction" | "StaticCall" | "ProcedureCall";
    callbackId: number;
    opened: boolean;
    target: { resourceId?: number; typeId?: string; index?: number; procedure?: string };
    form: "list" | "map";
    arguments: Array<{ index: number; value: LeaseValue }>;
    leases: number[];
    heads: LeaseHead[];
    records: LeaseRecordType[];
    packet: string;
  }>;
  /** `Leased` replies. */
  leasedReplies: Array<{
    name: string;
    callbackId: number;
    opened: boolean;
    value: LeaseValue;
    leases: number[];
    heads: LeaseHead[];
    records: LeaseRecordType[];
    packet: string;
  }>;
  /** `GetLeaseRegion` and its reply, and `LeaseEnded`. */
  leaseReads: Array<
    | {
        name: string;
        kind: "read";
        leaseId: number;
        callbackId: number;
        dtype: DtypeName;
        shape: number[];
        offsets?: number[][];
        whole: string | null;
        offset: number[];
        size: number[];
        region: string | null;
        request: string;
        reply: string | null;
      }
    | { name: string; kind: "ended"; from: "owner" | "holder"; leases: number[]; code: number | null; packet: string }
  >;
  /** Which tensors of a message are leased. */
  leaseChoices: Array<{
    name: string;
    limits: { maximumAllocationSize: number; maximumPacketSize: number; inlineTensorLimit: number; alreadyInline: number };
    byteLengths: number[];
    /** The offset bytes of each item, 0 for a tensor (docs/tensor-ragged.md, "Leases"). */
    offsetBytes?: number[];
    leased: boolean[];
    /** Whether sender rule 6 refuses the message. */
    refused?: boolean;
  }>;
  /** Messages a receiver refuses. */
  leaseRejects: Array<{
    name: string;
    message: string;
    answers: string | null;
    opened: boolean;
    packet: string;
    error: string | null;
    reason: string;
  }>;
  /** Packet sequences an owner, holder, caller or node receives, and the outcome. */
  leaseScripts: Array<{
    name: string;
    side: "owner" | "caller" | "node";
    opened: boolean;
    leases: Array<{ leaseId: number; dtype: DtypeName; shape: number[]; offsets?: number[][] }>;
    limits: { maximumAllocationSize: number; maximumPacketSize: number };
    steps: Array<{ from: "peer" | "self"; packet: string }>;
    expect:
      | { kind: "error"; on: "reply" | "call"; errorType: "Management" | "Exception"; code: number; message: string | null }
      | { kind: "reply"; packet: string }
      | { kind: "ownTensor"; leaseId: number }
      | { kind: "ignored" };
  }>;
  /** Call requests with a `Deadline` (docs/call-deadline.md). */
  callDeadlines: Array<{
    name: string;
    request: "InvokeFunction" | "StaticCall" | "ProcedureCall";
    callbackId: number;
    target: { resourceId?: number; typeId?: string; index?: number; procedure?: string };
    arguments: Array<{ index: number; value: LeaseValue }>;
    leases: number[];
    /** What a node reads, null for none. */
    deadline: number | null;
    /** Whether a sender composes these bytes. */
    composed: boolean;
    /** The message of the `ParseError` that answers it, null when it is accepted. */
    error: string | null;
    packet: string;
  }>;
  /** `Chunk` replies: `value` is the item. */
  streamItems: Array<{
    name: string;
    callbackId: number;
    value: StreamItemValue;
    records: LeaseRecordType[];
    /** Whether a node composes these bytes; the others have items after the value. */
    composed: boolean;
    packet: string;
  }>;
  /** `Chunk` replies that end the request with `ParseError` and `message`. */
  streamItemRejects: Array<{ name: string; callbackId: number; message: string; packet: string }>;
  /** `PullStream` requests. */
  pulls: Array<{ name: string; callbackId: number; execution: number; composed: boolean; packet: string }>;
  /** `PullStream` requests a node answers with `ParseError` and `message`. */
  pullRejects: Array<{ name: string; callbackId: number; message: string; packet: string }>;
  /** The well-known definitions (docs/tensor-quantized.md): the definition, its references, and a reject. */
  wellKnown: Array<
    | {
        name: string;
        kind: "definition";
        typeDefId: string;
        typeName: string;
        fields: Array<{ name: string; type: string }>;
        canonical: string;
        answer: string;
        signature: string;
      }
    | { name: string; kind: "reference"; hex: string; typeDefId: string; nullable: boolean }
    | { name: string; kind: "signatureReference"; hex: string }
    | { name: string; kind: "reject"; hex: string; message: string }
  >;
  /** QuantizedTensor records, their bytes and fields, and what they dequantize to. */
  quantized: Array<{
    name: string;
    hex: string;
    fields: QuantizedFields;
    dequantized: { shape: number[]; data: string } | null;
    refusal: string | null;
  }>;
  /** Declarations and values a member accepts. */
  quantizedAccepts: Array<{ name: string; declared: string; value: string }>;
  /** Records refused at a member boundary, a record inside another value, and references that fail. */
  quantizedRejects: Array<
    | { name: string; kind: "record"; hex: string; fields: QuantizedFields; message: string; outcomes: QuantizedOutcomes }
    | {
        name: string;
        kind: "nested";
        container: "list" | "map" | "tuple" | "record";
        hex: string;
        fields: QuantizedFields;
        message: string;
        records: LeaseRecordType[];
        outcomes: QuantizedNestedOutcomes;
      }
    | { name: string; kind: "reference"; hex: string; message: string }
  >;
  /** Records whose integer fields are sent as other types than the declared ones (rule 0). */
  quantizedFields: Array<{
    name: string;
    hex: string;
    message: string | null;
    dequantized: { shape: number[]; data: string } | null;
  }>;
}

/** A ragged value in a field: a tensor's form with `"~"` in `shape` and its `offsets` (docs/tensor-ragged.md). */
interface RaggedField {
  dtype: DtypeName;
  shape: RaggedDimension[];
  offsets: number[][];
  data: string;
}

/** The fields of a QuantizedTensor as the quantized sections write them; a tensor is `{ dtype, shape, data }`. */
interface QuantizedFields {
  Blocks: number[] | null;
  Packing: number;
  Scale: JournalTensor | RaggedField | null;
  Values: JournalTensor | RaggedField | null;
  Width: number;
  ZeroPoint: JournalTensor | null;
}

/** The outcome of an invalid record at each member boundary. */
interface QuantizedOutcomes {
  send: "refused";
  argument: { errorType: "Exception"; code: number };
  writtenProperty: { errorType: "Exception"; code: number };
  returnValue: { errorType: "Exception"; code: number };
  reply: { errorType: "Exception"; code: number; local: true };
  attachReply: "attachFails";
  notification: "dropped";
}

/** The outcomes of a record inside another value: a sender does not check it, every receiver does. */
interface QuantizedNestedOutcomes {
  send: "notChecked";
  argument: { errorType: "Exception"; code: number };
  writtenProperty: { errorType: "Exception"; code: number };
  returnValue: "notChecked";
  reply: { errorType: "Exception"; code: number; local: true };
  attachReply: "attachFails";
  notification: "dropped";
  streamItem: { errorType: "Exception"; code: number; local: true };
}

/** A value of the lease sections. */
type LeaseValue =
  | JournalValue
  | { lease: number; head: FixtureHead }
  | { record: { typeDefId: string; fields: LeaseValue[] } }
  | { tuple: { types: string[]; elements: LeaseValue[] } }
  | { int32List: number[] };

/** An item of a stream: a value of the lease sections, or a `List`. */
type StreamItemValue = LeaseValue | { null: true } | { uint8: number } | { list: StreamItemValue[] };

interface LeaseHead {
  leaseId: number;
  argument: number | null;
  member: number | null;
  returned: boolean;
  dtype: DtypeName;
  shape: number[];
  offsets?: number[][];
}

interface LeaseRecordType {
  /** A decimal string, as every TypeDef id of the file. */
  typeDefId: string;
  name: string;
  fields: Array<{ name: string; type: string }>;
}

interface FixtureBox {
  offset: number[];
  size: number[];
}

/** A value where a head may be: a value of the journal sections, or a head. */
type StateValue = JournalValue | { head: FixtureHead };

/** A head as the fixture writes it: a ragged one has `offsets`, and its `shape` writes "~". */
interface FixtureHead {
  dtype: DtypeName;
  shape: number[];
  offsets?: number[][];
}

/** A ragged value as the fixture writes it (docs/tensor-ragged.md, "Conformance"). */
interface RaggedJson {
  dtype: DtypeName;
  shape: RaggedDimension[];
  offsets: number[][];
  data: string;
}

/** The state of a property in an attach or reattach reply. `index` is there in a reattach reply. */
interface FixtureState {
  index?: number;
  age: string;
  recordedAt: string;
  value: StateValue;
}

/** The first eight arguments of a reattach reply. */
interface ReattachHead {
  resourceId: number;
  typeDefId: string;
  generation: string;
  revision: string;
  link: string;
  hops: number;
  reset: boolean;
  properties: FixtureState[];
}

interface JournalCursor {
  generation: string;
  revision: string;
}

interface JournalTensor {
  dtype: DtypeName;
  shape: number[];
  data: string;
}

/**
 * A value in the journal sections: a tensor, a region of one, or a text. The lease sections
 * add four kinds for the other fields of a QuantizedTensor (docs/tensor-quantized.md,
 * "Conformance"): `Null`, a number written as its declared `UInt8` or `UInt32`, and the list of
 * `Blocks`, written as its declared `TypedList<UInt32>`.
 */
type JournalValue =
  | { tensor: JournalTensor }
  | { ragged: RaggedJson }
  | { region: JournalTensor & { offset: number[] } }
  | { text: string }
  | { null: true }
  | { uint8: number }
  | { uint32: number }
  | { uint32List: number[] };

/**
 * The name of an element type in the JSON form, which the region sections use: the library's
 * own `dtype` name ({@link tensorDtypeName}), which is not always the lowercased element name
 * (`float8_e4m3fn` for `Float8E4M3`).
 */
type DtypeName = string;

const ELEMENT_NAMES: readonly ElementName[] = [
  "Bool",
  "UInt8",
  "Int8",
  "UInt16",
  "Int16",
  "UInt32",
  "Int32",
  "Float32",
  "UInt64",
  "Int64",
  "Float64",
  "Float16",
  "BFloat16",
  "Float8E4M3",
  "Float8E5M2",
];

/** The element a `dtype` names, by the library's own table. */
const ELEMENT_OF: Record<DtypeName, ElementName> = Object.fromEntries(
  ELEMENT_NAMES.map((element) => [tensorDtypeName(TruIdentifier[element]), element]),
);

/** The `dtype` of an element type, by the library's own table. */
const dtypeOf = (element: TruIdentifier): DtypeName => tensorDtypeName(element);

const fixture = JSON.parse(
  readFileSync(new URL("./fixtures/tensor-v1.json", import.meta.url), "utf8"),
) as TensorFixture;

/** How many element types the fixture covers: every count of element types below is this one. */
const ELEMENT_COUNT = new Set(fixture.tensors.map((d) => d.element)).size;

const bytes = (hex: string): Uint8Array => DC.fromHex(hex, null);

const NOT_A_STORED_TENSOR = "The bytes are not a stored tensor.";
const hex = (data: Uint8Array): string => DC.toHex(data);

/** The typed array a tensor of `element` is parsed into on this host. */
function arrayType(element: ElementName): new (buffer: ArrayBuffer) => TensorData {
  switch (element) {
    case "Bool":
    case "UInt8":
      return Uint8Array;
    case "Int8":
      return Int8Array;
    case "UInt16":
      return Uint16Array;
    case "Int16":
      return Int16Array;
    case "UInt32":
      return Uint32Array;
    case "Int32":
      return Int32Array;
    case "Float32":
      return Float32Array;
    case "UInt64":
      return BigUint64Array;
    case "Int64":
      return BigInt64Array;
    case "Float64":
      return Float64Array;
    case "Float16":
      return (
        (globalThis as { Float16Array?: new (buffer: ArrayBuffer) => TensorData }).Float16Array ??
        Uint16Array
      );
    case "BFloat16":
      return Uint16Array;
    case "Float8E4M3":
    case "Float8E5M2":
      return Uint8Array;
  }
}

/** The described tensor, built from the raw little-endian elements. */
function tensorOf(element: ElementName, shape: number[], dataHex: string): Tensor {
  const raw = bytes(dataHex);
  const buffer = new ArrayBuffer(raw.length);
  new Uint8Array(buffer).set(raw);
  // Float16 is given as bit patterns, which a Tensor accepts on every host.
  const Data = element === "Float16" ? Uint16Array : arrayType(element);
  return new Tensor(TruIdentifier[element], shape, new Data(buffer));
}

function expectTensor(
  value: unknown,
  expected: { element: ElementName; shape: number[]; dataHex: string },
): void {
  expect(value).toBeInstanceOf(Tensor);
  const tensor = value as Tensor;
  expect(TruIdentifier[tensor.element]).toBe(expected.element);
  expect(tensor.shape).toEqual(expected.shape);
  expect(tensor.data).toBeInstanceOf(arrayType(expected.element));
  expect(hex(tensor.toBytes())).toBe(expected.dataHex);
}

/** Bytes of one element. */
function elementWidth(element: ElementName): number {
  switch (element) {
    case "Bool":
    case "UInt8":
    case "Int8":
    case "Float8E4M3":
    case "Float8E5M2":
      return 1;
    case "UInt16":
    case "Int16":
    case "Float16":
    case "BFloat16":
      return 2;
    case "UInt32":
    case "Int32":
    case "Float32":
      return 4;
    default:
      return 8;
  }
}

function floats(element: "Float32" | "Float64", dataHex: string): Float32Array | Float64Array {
  const raw = bytes(dataHex);
  const buffer = new ArrayBuffer(raw.length);
  new Uint8Array(buffer).set(raw);
  return element === "Float32" ? new Float32Array(buffer) : new Float64Array(buffer);
}

/** The tensor a reader that is told `declared` (null: nothing) makes of a JSON text. */
function readJson(text: string, declared: ElementName | null): Tensor {
  return Tensor.fromJSON(JSON.parse(text), declared === null ? undefined : TruIdentifier[declared]);
}

const journalTensor = (value: JournalTensor): Tensor => tensorOf(ELEMENT_OF[value.dtype], value.shape, value.data);

/** A ragged value of the fixture: its element type, its shape with "~", its offsets and its values. */
const raggedOf = (value: { dtype: DtypeName; shape: readonly unknown[]; offsets: number[][]; data: string }): RaggedTensor =>
  RaggedTensor.fromBytes(
    TruIdentifier[ELEMENT_OF[value.dtype]],
    value.shape as RaggedDimension[],
    value.offsets,
    bytes(value.data),
  );

/** The shape of the values tensor: the last offset, then the sizes after the last ragged dimension. */
function valuesShapeOf(shape: readonly unknown[], offsets: number[][]): number[] {
  const last = shape.lastIndexOf("~");
  return [offsets[offsets.length - 1].at(-1)!, ...(shape.slice(last + 1) as number[])];
}

/** A head of the fixture; a ragged one is the head of its values tensor with its offsets. */
function headOf(head: FixtureHead): TensorHead {
  const element = TruIdentifier[ELEMENT_OF[head.dtype]];
  if (!head.offsets) return new TensorHead(element, head.shape);
  const shape = head.shape as unknown as RaggedDimension[];
  return new TensorHead(
    element,
    valuesShapeOf(shape, head.offsets),
    new RaggedHead(new TruRagged(element, false, shape), head.offsets.map((list) => Uint32Array.from(list))),
  );
}

/** A head as the fixture writes it. */
function describeHead(head: TensorHead): FixtureHead {
  if (!head.ragged) return { dtype: dtypeOf(head.element), shape: [...head.shape] };
  return {
    dtype: dtypeOf(head.element),
    shape: [...head.ragged.descriptor.sizes] as number[],
    offsets: head.ragged.offsets.map((list) => Array.from(list)),
  };
}

const describeRagged = (value: RaggedTensor): RaggedJson => ({
  dtype: dtypeOf(value.element),
  shape: [...value.shape],
  offsets: value.offsets.map((list) => Array.from(list)),
  data: hex(value.values.toBytes()),
});

/** A value of the journal sections as a journal entry holds it. */
function journalValue(value: JournalValue): unknown {
  if ("text" in value) return value.text;
  if ("tensor" in value) return journalTensor(value.tensor);
  if ("ragged" in value) return raggedOf(value.ragged);
  if ("null" in value) return null;
  if ("uint8" in value) return u8(value.uint8);
  if ("uint32" in value) return u32(value.uint32);
  if ("uint32List" in value) return typedList(t.u32, [...value.uint32List]);
  return new TensorRegion(value.region.offset, journalTensor(value.region));
}

/** A value a journal gave, as the journal sections write it. */
function describeJournalValue(value: unknown): JournalValue {
  const describe = (tensor: Tensor): JournalTensor => ({
    dtype: dtypeOf(tensor.element),
    shape: [...tensor.shape],
    data: hex(tensor.toBytes()),
  });
  if (typeof value === "string") return { text: value };
  if (value === null) return { null: true };
  if (value instanceof Tensor) return { tensor: describe(value) };
  if (value instanceof RaggedTensor) return { ragged: describeRagged(value) };
  if (value instanceof TensorRegion) {
    const { dtype, shape, data } = describe(value.value);
    return { region: { offset: [...value.offset], dtype, shape, data } };
  }
  throw new Error("A journal value of the fixture is a tensor, a region or a text.");
}

const journalCursor = (cursor: JournalCursor): ResourceCursor =>
  new ResourceCursor(new Uuid(bytes(cursor.generation)), BigInt(cursor.revision));

/** Same number, telling -0 from 0 and treating every NaN as equal. */
function expectSameNumbers(actual: unknown, expected: ArrayLike<number>): void {
  expect(Array.isArray(actual)).toBe(true);
  const list = actual as number[];
  expect(list.length).toBe(expected.length);
  for (let i = 0; i < expected.length; i++) expect(Object.is(list[i], expected[i])).toBe(true);
}

/** The age a proxy names for a copy it does not trust: no node has it. */
const NO_NODE_HAS_THIS_AGE = "18446744073709551615";

/** A property whose change log the `regionLogs` section follows on a real instance. */
class LoggedTensor extends Resource {
  @Export(t.tensor(t.f32)) accessor value: Tensor | null = null;
}

const describeTensor = (tensor: Tensor): JournalTensor => ({
  dtype: dtypeOf(tensor.element),
  shape: [...tensor.shape],
  data: hex(tensor.toBytes()),
});

/** A value where a head may be, as the composer takes it. */
function stateValue(value: StateValue): unknown {
  if ("head" in value) return headOf(value.head);
  return journalValue(value);
}

/** A value read from where a head may be, as the fixture writes it. */
function describeState(value: unknown): StateValue {
  if (value instanceof TensorHead) return { head: describeHead(value) };
  return describeJournalValue(value);
}

/** The property values of an attach or reattach reply: with `indexed`, each is preceded by its index. */
function composeStates(properties: FixtureState[], indexed: boolean): Uint8Array {
  const parts: Uint8Array[] = [];
  for (const property of properties) {
    if (indexed) parts.push(compose(u16(property.index!)));
    parts.push(compose(u64(BigInt(property.age))), compose(new Date(property.recordedAt)), compose(stateValue(property.value)));
  }
  const out = new Uint8Array(parts.reduce((sum, part) => sum + part.length, 0));
  let at = 0;
  for (const part of parts) {
    out.set(part, at);
    at += part.length;
  }
  return out;
}

interface ReadState {
  index: number;
  age: number;
  date: Date;
  value: unknown;
}

/** The readers a connection uses for the property values of an attach and of a reattach reply. */
interface StateReader {
  parsePropertyValueArray(
    raw: Uint8Array,
    typeDef: { properties: Array<{ index: number }> },
    requestSequence: readonly bigint[],
  ): Promise<ReadState[]>;
  parsePropertyValueMap(raw: Uint8Array, requestSequence: readonly bigint[]): Promise<ReadState[]>;
}

const stateReader = (): StateReader => new EpConnection() as unknown as StateReader;

const describeRead = (state: ReadState): FixtureState => ({
  age: String(state.age),
  recordedAt: state.date.toISOString(),
  value: describeState(state.value),
});

/** The first eight arguments of a reattach reply. */
function reattachHead(reply: ReattachHead): unknown[] {
  return [
    u32(reply.resourceId),
    u64(BigInt(reply.typeDefId)),
    bytes(reply.generation),
    u64(BigInt(reply.revision)),
    reply.link,
    u8(reply.hops),
    reply.reset,
    composeStates(reply.properties, true),
  ];
}

async function expectReattachHead(parsed: unknown[], reply: ReattachHead): Promise<void> {
  expect(Number(parsed[0])).toBe(reply.resourceId);
  expect(BigInt(parsed[1] as number | bigint)).toBe(BigInt(reply.typeDefId));
  expect(hex(parsed[2] as Uint8Array)).toBe(reply.generation);
  expect(BigInt(parsed[3] as number | bigint)).toBe(BigInt(reply.revision));
  expect(parsed[4]).toBe(reply.link);
  expect(Number(parsed[5])).toBe(reply.hops);
  expect(parsed[6]).toBe(reply.reset);
  const read = await stateReader().parsePropertyValueMap(parsed[7] as Uint8Array, []);
  expect(read.map((state) => ({ index: state.index, ...describeRead(state) }))).toEqual(reply.properties);
}

// ---- the lease sections ----------------------------------------------------------

class LeasedLayer extends EsiurRecord {
  @Export(t.tensor(t.f32, [2048, 1024])) accessor weights: unknown = null;
  @Export(t.tensor(t.f32)) accessor moments: unknown = null;
  @Export(t.tensor(t.f32, [2])) accessor bias: unknown = null;
  @Export(t.string) accessor label: unknown = null;
}

class LeasedOuter extends EsiurRecord {
  @Export(t.dynamic) accessor inner: unknown = null;
  @Export(t.string) accessor step: unknown = null;
}

/** The record types of the lease sections, registered in the order that gives them TypeDefs 1 and 2. */
const leaseWarehouse = new Warehouse();
const LEASE_RECORDS = new Map<string, new () => EsiurRecord>();
for (const Class of [LeasedLayer, LeasedOuter])
  LEASE_RECORDS.set(String(leaseWarehouse.getLocalTypeDefByType(Class).id), Class);
// An id in the reserved range is resolved from the built-in table, never from the fixture's `records`.
const leaseRecordClass = (typeDefId: string): new () => EsiurRecord =>
  isWellKnownTypeDefId(BigInt(typeDefId))
    ? (wellKnownTypeDefById(BigInt(typeDefId))!.createInstance().constructor as new () => EsiurRecord)
    : LEASE_RECORDS.get(typeDefId)!;

type RecordFields = { [field: string]: unknown };

const leaseTypeDef = (Class: new () => EsiurRecord): LocalTypeDef =>
  leaseWarehouse.getLocalTypeDefByType(Class) as LocalTypeDef;
const fieldsOf = (Class: new () => EsiurRecord): string[] =>
  leaseTypeDef(Class).template.properties.map((property) => property.name);
const leaseRecordFields = (typeDefId: string): string[] =>
  isWellKnownTypeDefId(BigInt(typeDefId))
    ? wellKnownTypeDefById(BigInt(typeDefId))!.template.properties.map((property) => property.name)
    : fieldsOf(LEASE_RECORDS.get(typeDefId)!);

/** A value of the lease sections as a sender passes it. */
function leaseArgument(value: LeaseValue): unknown {
  if ("lease" in value) return new LeaseRef(value.lease, headOf(value.head));
  if ("record" in value) {
    const Class = leaseRecordClass(value.record.typeDefId);
    const record = new Class() as unknown as RecordFields;
    leaseRecordFields(value.record.typeDefId).forEach((field, at) => (record[field] = leaseArgument(value.record.fields[at])));
    return record;
  }
  if ("tuple" in value)
    return typedTuple(
      value.tuple.types.map((type) => Tru.parseSync(bytes(type), 0).value),
      value.tuple.elements.map(leaseArgument),
    );
  if ("int32List" in value) return typedList(t.i32, value.int32List);
  return journalValue(value);
}

/** A value a receiver read, as the lease sections write it; a tuple by its elements alone. */
function describeLease(value: unknown): unknown {
  if (value instanceof LeaseRef) return { lease: value.leaseId, head: describeHead(value.head) };
  if (value instanceof EsiurRecord) {
    const builtIn = wellKnownTypeDefByType(value.constructor);
    const typeDefId = builtIn
      ? String(builtIn.id)
      : [...LEASE_RECORDS].find(([, Class]) => value instanceof Class)?.[0];
    if (typeDefId !== undefined)
      return {
        record: {
          typeDefId,
          fields: leaseRecordFields(typeDefId).map((field, at) =>
            describeLeaseField(builtIn?.template.properties[at].valueType, (value as unknown as RecordFields)[field]),
          ),
        },
      };
  }
  // A List<Int32> reads as an array of numbers; a tuple of the fixture never holds a bare number.
  if (Array.isArray(value) && value.length > 0 && value.every((item) => typeof item === "number"))
    return { int32List: [...(value as number[])] };
  if (Array.isArray(value)) return { tuple: value.map(describeLease) };
  return describeJournalValue(value);
}

/**
 * A field of a record a receiver read: a number by the width its declaration gives it, as the
 * fixture writes the fields of a QuantizedTensor; anything else as {@link describeLease} does.
 */
function describeLeaseField(declared: Tru | null | undefined, value: unknown): unknown {
  if (typeof value === "number" && declared != null) {
    if (declared.identifier === TruIdentifier.UInt8) return { uint8: value };
    if (declared.identifier === TruIdentifier.UInt32) return { uint32: value };
  }
  if (Array.isArray(value) && declared instanceof TruComposite && declared?.identifier === TruIdentifier.TypedList)
    return { uint32List: [...(value as number[])] };
  return describeLease(value);
}

function comparableLease(value: LeaseValue): unknown {
  if ("tuple" in value) return { tuple: value.tuple.elements.map(comparableLease) };
  if ("record" in value) return { record: { typeDefId: value.record.typeDefId, fields: value.record.fields.map(comparableLease) } };
  return value;
}

const describeLeaseRef = (lease: LeaseRef): LeaseHead => ({
  leaseId: lease.leaseId,
  argument: lease.position.argument,
  member: lease.position.member,
  returned: lease.returned,
  ...describeHead(lease.head),
});

function callTarget(entry: Pick<TensorFixture["leasedCalls"][number], "request" | "target">): unknown[] {
  const { target } = entry;
  if (entry.request === "InvokeFunction") return [u32(target.resourceId!), u16(target.index!)];
  if (entry.request === "StaticCall") return [u64(BigInt(target.typeId!)), u16(target.index!)];
  return [target.procedure!];
}

/** The header of a whole packet. */
function expectPacket(data: Uint8Array, method: EpPacketMethod, action: number, callbackId: number | undefined): void {
  const packet = new EpPacket();
  expect(packet.parse(data, 0, data.length)).toBe(data.length);
  expect(packet.method).toBe(method);
  expect(packet.action).toBe(action);
  if (callbackId !== undefined && method !== EpPacketMethod.Notification) expect(packet.callbackId).toBe(callbackId);
}

/** A QuantizedTensor with the fields the quantized sections give. */
function quantizedRecord(fields: QuantizedFields): QuantizedTensor {
  const tensor = (value: JournalTensor | RaggedField | null): Tensor | null => {
    if (value === null) return null;
    // A ragged Values, which only rule 1 refuses: the field holds whatever the wire gave.
    if ("offsets" in value)
      return RaggedTensor.fromBytes(TruIdentifier[ELEMENT_OF[value.dtype]], value.shape, value.offsets, bytes(value.data)) as unknown as Tensor;
    return journalTensor(value);
  };
  return new QuantizedTensor({
    Blocks: fields.Blocks,
    Packing: fields.Packing,
    Scale: tensor(fields.Scale),
    Values: tensor(fields.Values),
    Width: fields.Width,
    ZeroPoint: tensor(fields.ZeroPoint),
  });
}

/** A record read back, in the form of the quantized sections. */
function describeQuantized(value: unknown): QuantizedFields {
  expect(value).toBeInstanceOf(QuantizedTensor);
  const record = value as QuantizedTensor;
  const tensor = (field: unknown): JournalTensor | RaggedField | null => {
    if (field === null) return null;
    if (field instanceof RaggedTensor)
      return {
        dtype: dtypeOf(field.element),
        shape: [...field.shape],
        offsets: field.offsets.map((list) => Array.from(list)),
        data: hex(field.values.toBytes()),
      };
    expect(field).toBeInstanceOf(Tensor);
    return describeTensor(field as Tensor);
  };
  return {
    Blocks: record.Blocks === null ? null : [...record.Blocks],
    Packing: record.Packing,
    Scale: tensor(record.Scale),
    Values: tensor(record.Values),
    Width: record.Width,
    ZeroPoint: tensor(record.ZeroPoint) as JournalTensor | null,
  };
}

describe("tensor conformance fixture (tensor-v1.json)", () => {
  it("is the fixture this library version produces", () => {
    expect(fixture.fixtureVersion).toBe(1);
    expect(fixture.protocolVersion).toBe(2);
    expect(fixture.encoding).toBe("tensor");
  });

  it("contains the two examples of the document", () => {
    // Tensor<Float32>[*,768]
    expect(fixture.descriptors.map((d) => d.hex)).toContain("490a02ffffffff00030000");
    // Tensor<Float32>[2,3] holding 0.5, 0.25, 1, 2, 3, 4: "88 23", the 11-byte
    // descriptor and 24 bytes of elements.
    expect(fixture.tensors.map((d) => d.hex)).toContain(
      "8823" + "490a020200000003000000" + "0000003f0000803e0000803f" + "000000400000404000008040",
    );
  });

  it("covers every element type and every required case", () => {
    // The element types of the fixture are those of this library, and those of this test.
    const libraryElements = Object.values(TruIdentifier).filter(
      (identifier): identifier is TruIdentifier => typeof identifier === "number" && tensorElementSize(identifier) > 0,
    );
    expect(ELEMENT_COUNT).toBe(libraryElements.length);
    expect(new Set(fixture.tensors.map((d) => d.element))).toEqual(new Set(ELEMENT_NAMES));
    expect(new Set(fixture.tensors.map((d) => d.element)).size).toBe(ELEMENT_COUNT);
    for (const rank of [0, 1, 3])
      expect(new Set(fixture.tensors.filter((d) => d.shape.length === rank).map((d) => d.element)).size).toBe(ELEMENT_COUNT);
    expect(new Set(fixture.descriptors.map((d) => d.element)).size).toBe(ELEMENT_COUNT);
    for (const rank of [0, 1, 3, 8, null])
      expect(fixture.descriptors.some((d) => d.rank === rank)).toBe(true);
    expect(fixture.descriptors.some((d) => d.nullable)).toBe(true);
    expect(fixture.tensors.some((d) => d.shape.includes(0))).toBe(true);
    // docs/tensor-bfloat16.md, "Conformance".
    const names = (entries: ReadonlyArray<{ name: string }>) => entries.map((d) => d.name);
    expect(names(fixture.tensors)).toContain("bfloat16-special-values");
    expect(names(fixture.json)).toContain("bfloat16-special-values");
    expect(names(fixture.jsonNested)).toEqual(
      expect.arrayContaining([
        "bfloat16-ties-to-even",
        "bfloat16-rounds-once",
        "bfloat16-overflow-is-infinity",
        "bfloat16-subnormals",
        "bfloat16-negative-zero",
      ]),
    );
    expect(names(fixture.rejects)).toEqual(
      expect.arrayContaining([
        "bfloat16-descriptor-outside-tensor",
        "bfloat16-list-descriptor",
        "bfloat16-list-value",
      ]),
    );
    expect(names(fixture.notifications)).toContain("region-bfloat16");
    // docs/tensor-quantized.md, "Conformance".
    expect(names(fixture.tensors)).toEqual(
      expect.arrayContaining(["float8e4m3-special-values", "float8e5m2-special-values"]),
    );
    expect(names(fixture.json)).toEqual(
      expect.arrayContaining(["float8e4m3-special-values", "float8e5m2-special-values"]),
    );
    expect(names(fixture.jsonNested)).toEqual(
      expect.arrayContaining([
        "float8e4m3-ties-to-even",
        "float8e4m3-rounds-once",
        "float8e4m3-464-is-max",
        "float8e4m3-overflow-is-nan",
        "float8e4m3-subnormals",
        "float8e5m2-rounds-once",
        "float8e5m2-overflow-is-infinity",
        "float8e5m2-subnormals",
        "float8-negative-zero",
      ]),
    );
    expect(names(fixture.rejects)).toEqual(
      expect.arrayContaining(
        ["float8e4m3", "float8e5m2"].flatMap((lower) => [
          `${lower}-descriptor-outside-tensor`,
          `${lower}-list-descriptor`,
          `${lower}-list-value`,
        ]),
      ),
    );
    expect(fixture.jsonRejects.map((d) => d.json)).toEqual(
      expect.arrayContaining([expect.stringContaining('"float8_e4m3"'), expect.stringContaining('"float8_e4m3fnuz"')]),
    );
    expect(names(fixture.tensorLists)).toContain("float8e4m3-equal-shapes");
    expect(names(fixture.regionRejects)).toContain("float8e5m2-one-past-the-edge");
    expect(names(fixture.notifications)).toContain("region-float8e4m3");
    // The narrowing table: overflow, saturation, infinity, NaN with and without its sign, and rule 2.
    const narrowings = fixture.float8Narrowing;
    expect(new Set(narrowings.map((d) => d.name)).size).toBe(narrowings.length);
    for (const element of ["Float8E4M3", "Float8E5M2"]) {
      const of = narrowings.filter((d) => d.kind === "narrow" && d.element === element);
      expect(of.some((d) => d.kind === "narrow" && d.bits !== d.saturateBits)).toBe(true);
      expect(of.some((d) => d.kind === "narrow" && d.signVisible)).toBe(true);
      for (const input of ["7ff8000000000000", "7ff0000000000001", "fff8000000000000", "7ff0000000000000", "fff0000000000000"])
        expect(of.some((d) => d.kind === "narrow" && d.input === input)).toBe(true);
    }
    expect(narrowings.filter((d) => d.kind === "cast")).toEqual([
      expect.objectContaining({ element: "Float8E4M3", list: [1, 465], dataHex: "387f" }),
    ]);
  });

  it("contains the JSON example of the document, and every element type and rank in JSON", () => {
    expect(fixture.json.map((d) => d.json)).toContain(
      '{"dtype":"float32","shape":[2,3],"data":"AAAAPwAAgD4AAIA/AAAAQAAAQEAAAIBA"}',
    );
    for (const rank of [0, 1, 3])
      expect(new Set(fixture.json.filter((d) => d.shape.length === rank).map((d) => d.element)).size).toBe(ELEMENT_COUNT);
    for (const rank of [0, 1, 2, 3])
      expect(
        new Set(fixture.jsonNested.filter((d) => d.shape.length === rank).map((d) => d.element)).size,
      ).toBe(ELEMENT_COUNT);
    // Base64 with two, one and no padding characters.
    for (const padding of [/[^=]==",?\}$/, /[^=]=",?\}$/, /[^="]",?\}$/])
      expect(fixture.json.some((d) => padding.test(d.json))).toBe(true);
    expect(fixture.jsonNested.map((d) => d.json)).toEqual(expect.arrayContaining(["[]", "[[],[]]"]));
    expect(fixture.jsonRejects.some((d) => d.element === null)).toBe(true);
  });

  describe("descriptors", () => {
    it.each(fixture.descriptors)("$name", (entry) => {
      const tru = new TruTensor(
        TruIdentifier[entry.element],
        entry.nullable,
        entry.rank === null ? null : entry.sizes,
      );
      expect(hex(tru.compose())).toBe(entry.hex);

      const parsed = Tru.parseSync(bytes(entry.hex), 0);
      expect(parsed.size).toBe(entry.hex.length / 2);
      expect(parsed.value).toBeInstanceOf(TruTensor);
      const tensor = parsed.value as TruTensor;
      expect(TruIdentifier[tensor.element.identifier]).toBe(entry.element);
      expect(tensor.nullable).toBe(entry.nullable);
      expect(tensor.rank).toBe(entry.rank);
      expect([...tensor.sizes]).toEqual(entry.sizes);
      expect(tensor.match(tru)).toBe(true);
    });
  });

  describe("tensors", () => {
    it.each(fixture.tensors)("$name", async (entry) => {
      expect(hex(compose(tensorOf(entry.element, entry.shape, entry.dataHex)))).toBe(entry.hex);

      const parsed = parse(bytes(entry.hex));
      expectTensor(parsed, entry);

      const viaAsync = await parseAsync(bytes(entry.hex), 0, null, undefined, null);
      expect(viaAsync.length).toBe(entry.hex.length / 2);
      expectTensor(viaAsync.value, entry);
    });
  });

  // docs/tensor-type.md, "Stores": a stored tensor is the same bytes, written and read
  // without a connection or a warehouse.
  describe("tensors, as a store keeps them", () => {
    const refusal = (data: Uint8Array): unknown => {
      try {
        Tensor.parse(data);
      } catch (error) {
        return error;
      }
      throw new Error("The bytes were read as a tensor.");
    };
    const expectRefused = (data: Uint8Array): void => {
      const error = refusal(data);
      expect(error).toBeInstanceOf(Error);
      expect((error as Error).message).toBe(NOT_A_STORED_TENSOR);
    };

    it.each(fixture.tensors)("$name", (entry) => {
      const tensor = tensorOf(entry.element, entry.shape, entry.dataHex);
      const stored = tensor.compose();
      expect(hex(stored)).toBe(entry.hex);

      const read = Tensor.parse(bytes(entry.hex));
      expectTensor(read, entry);
      // Its own elements: not the bytes it was read from, and not the tensor that was stored.
      expect(read.data.buffer).not.toBe(stored.buffer);
      expect(hex(read.compose())).toBe(entry.hex);

      // The bytes inside a larger buffer, as a store that read a row hands them over.
      const framed = new Uint8Array(stored.length + 5);
      framed.set(stored, 3);
      expectTensor(Tensor.parse(framed.subarray(3, 3 + stored.length)), entry);

      // One byte more or one byte less is not a tensor.
      const longer = new Uint8Array(stored.length + 1);
      longer.set(stored);
      expectRefused(longer);
      expectRefused(stored.subarray(0, stored.length - 1));
    });

    it("refuses whatever is not exactly one tensor", () => {
      const stored = bytes(fixture.tensors.find((entry) => entry.element === "Float32" && entry.shape.join() === "2,3")!.hex);
      expectTensor(Tensor.parse(stored), { element: "Float32", shape: [2, 3], dataHex: hex(stored.subarray(13)) });

      expectRefused(new Uint8Array(0));
      // A packed float list, an integer, a text, a list holding a tensor, a descriptor alone.
      for (const entry of fixture.floatLists) expectRefused(bytes(entry.hex));
      expectRefused(compose(5));
      expectRefused(compose("tensor"));
      expectRefused(compose(null));
      expectRefused(compose([Tensor.parse(stored)]));
      for (const entry of fixture.tensorLists) expectRefused(bytes(entry.hex));
      expectRefused(compose(new TruTensor(TruIdentifier.Float32, false, [2, 3])));
      // Cut short anywhere: in the length, in the descriptor, in the elements.
      for (let length = 1; length < stored.length; length++) expectRefused(stored.subarray(0, length));
      // Two tensors one after the other.
      const twice = new Uint8Array(stored.length * 2);
      twice.set(stored);
      twice.set(stored, stored.length);
      expectRefused(twice);
      // The reason stays with the error.
      expect((refusal(bytes(fixture.rejects[0].hex)) as Error).message).toBe(NOT_A_STORED_TENSOR);
    });

    it.each(fixture.rejects)("refuses $name", (entry) => {
      expectRefused(bytes(entry.hex));
    });
  });

  describe("float lists", () => {
    it.each(fixture.floatLists)("$name", async (entry) => {
      const values = floats(entry.element, entry.dataHex);
      const element = entry.element === "Float32" ? t.f32 : t.f64;

      // A typed array carries every bit pattern, NaN payloads included.
      expect(hex(compose(typedList(element, values)))).toBe(entry.hex);

      // The parser returns the number[] it has always returned.
      const parsed = parse(bytes(entry.hex));
      expectSameNumbers(parsed, values);
      expectSameNumbers((await parseAsync(bytes(entry.hex), 0, null, undefined, null)).value, values);

      // A number[] gives the same bytes, except that it cannot hold a NaN payload.
      if (!(parsed as number[]).some(Number.isNaN))
        expect(hex(compose(typedList(element, parsed as number[])))).toBe(entry.hex);
    });
  });

  describe("float maps", () => {
    it.each(fixture.floatMaps)("$name", async (entry) => {
      const values = floats(entry.valueElement, entry.valuesHex);
      expect(values.length).toBe(entry.keys.length);
      const map = typedMap(
        t.i32,
        entry.valueElement === "Float32" ? t.f32 : t.f64,
        entry.keys.map((key, index) => [key, values[index]] as const),
      );
      expect(hex(compose(map))).toBe(entry.hex);

      for (const parsed of [
        parse(bytes(entry.hex)),
        (await parseAsync(bytes(entry.hex), 0, null, undefined, null)).value,
      ]) {
        expect(parsed).toBeInstanceOf(Map);
        const decoded = parsed as Map<number, number>;
        expect([...decoded.keys()]).toEqual(entry.keys);
        expectSameNumbers([...decoded.values()], values);
      }
    });
  });

  describe("lists of tensors", () => {
    it.each(fixture.tensorLists)("$name", async (entry) => {
      // TypedList<Tensor<element>> with any rank, or TypedList<Ragged<element>> with any rank
      // when the items are ragged (docs/tensor-ragged.md, "Inside other values").
      const ragged = entry.items.some((item) => item.offsets !== undefined);
      const list = ragged
        ? typedList(
            new TruRagged(TruIdentifier[entry.element]),
            entry.items.map((item) =>
              RaggedTensor.fromBytes(TruIdentifier[item.element], item.shape, item.offsets!, bytes(item.dataHex)),
            ),
          )
        : typedList(
            new TruTensor(TruIdentifier[entry.element]),
            entry.items.map((item) => tensorOf(item.element, item.shape, item.dataHex)),
          );
      expect(hex(compose(list))).toBe(entry.hex);

      for (const parsed of [
        parse(bytes(entry.hex)),
        (await parseAsync(bytes(entry.hex), 0, null, undefined, null)).value,
      ]) {
        expect(Array.isArray(parsed)).toBe(true);
        const decoded = parsed as unknown[];
        expect(decoded.length).toBe(entry.items.length);
        entry.items.forEach((item, index) => {
          if (item.offsets === undefined) return expectTensor(decoded[index], item);
          const value = decoded[index] as RaggedTensor;
          expect(value).toBeInstanceOf(RaggedTensor);
          expect({
            element: TruIdentifier[value.element],
            shape: [...value.shape],
            offsets: value.offsets.map((offsets) => Array.from(offsets)),
            dataHex: hex(value.values.toBytes()),
          }).toEqual(item);
        });
      }
    });
  });

  describe("JSON, written and read back", () => {
    it.each(fixture.json)("$name", (entry) => {
      const tensor = tensorOf(entry.element, entry.shape, entry.dataHex);
      expect(JSON.stringify(tensor)).toBe(entry.json);
      expect(tensor.toJSON()).toEqual(JSON.parse(entry.json));

      expectTensor(readJson(entry.json, null), entry);
      expectTensor(readJson(entry.json, entry.element), entry);
    });
  });

  describe("JSON, nested arrays", () => {
    it.each(fixture.jsonNested)("$name", (entry) => {
      expectTensor(readJson(entry.json, entry.element), entry);
    });
  });

  describe("JSON, the object form as a reader takes it", () => {
    it.each(fixture.jsonReads)("$name", (entry) => {
      expectTensor(readJson(entry.json, entry.declared), entry);
    });
  });

  // docs/tensor-quantized.md, "Narrowing". A JavaScript number does not carry the sign of a
  // NaN reliably, so the entries whose result depends on it are not this library's to check.
  describe("FP8 narrowing", () => {
    const helpers = {
      Float8E4M3: { narrow: float8E4M3FromNumber, widen: float8E4M3ToNumber },
      Float8E5M2: { narrow: float8E5M2FromNumber, widen: float8E5M2ToNumber },
    };
    const numberOfBits = (input: string): number => {
      const raw = bytes(input);
      return new DataView(raw.buffer, raw.byteOffset, raw.byteLength).getFloat64(0);
    };

    it.each(fixture.float8Narrowing.filter((d) => !(d.kind === "narrow" && d.signVisible)))("$name", (entry) => {
      if (entry.kind === "cast") {
        // Casting rule 2, on the sender and on the receiver.
        const declared = Tru.parseSync(bytes(entry.declared), 0).value;
        for (const receive of [false, true]) {
          const cast = castToDeclared(declared, entry.list, () => "Argument `values` of `Load`", receive);
          expectTensor(cast, { element: entry.element, shape: [entry.list.length], dataHex: entry.dataHex });
        }
        return;
      }
      const { narrow, widen } = helpers[entry.element];
      const value = numberOfBits(entry.input);
      expect(narrow(value)).toBe(parseInt(entry.bits, 16));
      expect(narrow(value, false)).toBe(parseInt(entry.bits, 16));
      expect(narrow(value, true)).toBe(parseInt(entry.saturateBits, 16));
      // The result widens to a value that narrows to itself, saturated or not.
      for (const bits of [entry.bits, entry.saturateBits]) {
        const widened = widen(parseInt(bits, 16));
        if (!Number.isNaN(widened)) expect(narrow(widened)).toBe(parseInt(bits, 16));
      }
    });

    it("marks the entries this library skips, and only NaNs with the sign set", () => {
      const skipped = fixture.float8Narrowing.filter((d) => d.kind === "narrow" && d.signVisible);
      expect(skipped.length).toBeGreaterThan(0);
      for (const entry of skipped) {
        expect(entry.kind === "narrow" && entry.input).toMatch(/^fff/);
        expect(Number.isNaN(entry.kind === "narrow" && numberOfBits(entry.input))).toBe(true);
      }
    });
  });

  describe("JSON, rejections", () => {
    it.each(fixture.jsonRejects)("$name", (entry) => {
      // The text is JSON; it is the tensor reader that refuses it.
      expect(() => JSON.parse(entry.json) as unknown).not.toThrow();
      expect(() => readJson(entry.json, entry.element)).toThrow();
    });
  });

  describe("rejections", () => {
    it.each(fixture.rejects)("$name", async (entry) => {
      expect(() => parse(bytes(entry.hex))).toThrow();
      await expect(parseAsync(bytes(entry.hex), 0, null, undefined, null)).rejects.toThrow();
    });
  });

  it("covers every required case of regions and notifications", () => {
    const product = (sizes: number[]): number => sizes.reduce((a, b) => a * b, 1);
    for (const section of [fixture.regions, fixture.regionRejects, fixture.notifications])
      expect(new Set(section.map((d) => d.name)).size).toBe(section.length);

    expect(new Set(fixture.regions.map((d) => d.dtype)).size).toBe(ELEMENT_COUNT);
    for (const rank of [0, 1, 2, 3, 8]) expect(fixture.regions.some((d) => d.shape.length === rank)).toBe(true);
    // The whole tensor, an empty region, one row of a matrix, one column.
    expect(fixture.regions.some((d) => d.shape.length > 0 && d.size.join() === d.shape.join())).toBe(true);
    expect(fixture.regions.some((d) => product(d.size) === 0 && product(d.shape) > 0)).toBe(true);
    expect(fixture.regions.some((d) => d.shape.length === 2 && d.size[0] === 1 && d.size[1] === d.shape[1])).toBe(true);
    expect(fixture.regions.some((d) => d.shape.length === 2 && d.size[1] === 1 && d.size[0] === d.shape[0])).toBe(true);

    expect(fixture.regionRejects[0].message).toBe(
      "Tensor<Float32>[2,3] has no region of size [1,4] at offset [1,0].",
    );
    expect(fixture.regionRejects.some((d) => d.offset.length < d.shape.length)).toBe(true);
    expect(fixture.regionRejects.some((d) => d.offset.length > d.shape.length)).toBe(true);
    expect(fixture.regionRejects.some((d) => d.offset.some((start) => start < 0))).toBe(true);

    for (const action of [0, 2]) {
      const entries = fixture.notifications.filter((d) => d.action === action);
      expect(entries.some((d) => product(d.shape) === 0)).toBe(true);
      expect(entries.some((d) => d.shape.length === 0)).toBe(true);
      expect(entries.some((d) => d.data.length / 2 > 255)).toBe(true);
      expect(entries.some((d) => BigInt(d.revision) > 0xffffffffn)).toBe(true);
      expect(entries.some((d) => d.resourceId > 0xffff)).toBe(true);
      expect(entries.every((d) => (d.offset === null) === (action === 0))).toBe(true);
      expect(entries.every((d) => (d.base === null) === (action === 0))).toBe(true);
    }
    // What a region builds on: nothing, the revision before its own, and one past 32 bits.
    const bases = fixture.notifications.filter((d) => d.base !== null);
    expect(bases.some((d) => d.base === "0")).toBe(true);
    expect(bases.some((d) => BigInt(d.base!) === BigInt(d.revision) - 1n)).toBe(true);
    expect(bases.some((d) => BigInt(d.base!) > 0xffffffffn)).toBe(true);
    expect(bases.every((d) => BigInt(d.base!) < BigInt(d.revision))).toBe(true);
    for (const [low, high] of [[0x100n, 0xffffn], [0x10000n, 0xffffffffn]])
      expect(bases.some((d) => BigInt(d.base!) >= low && BigInt(d.base!) <= high)).toBe(true);
    expect(fixture.notifications.some((d) => d.data.length / 2 > 65535)).toBe(true);
    expect(fixture.notifications.some((d) => d.resourceId > 0xff && d.resourceId <= 0xffff)).toBe(true);
    expect(fixture.notifications.some((d) => d.index > 127)).toBe(true);
    // A member index is 16 bits wide: two bytes from 256 on, in a whole value and in a region.
    for (const index of [256, 65535])
      for (const action of [0, 2])
        expect(fixture.notifications.some((d) => d.index === index && d.action === action)).toBe(true);
  });

  describe("regions", () => {
    it.each(fixture.regions)("$name", (entry) => {
      const element = ELEMENT_OF[entry.dtype];
      if (entry.offsets) {
        // A region of a ragged value is one of its values tensor; the offsets do not change.
        const value = raggedOf({ ...entry, offsets: entry.offsets, data: entry.whole });
        const copied = value.copyRegion(entry.offset, entry.size);
        expect(copied.shape).toEqual(entry.size);
        expect(hex(copied.toBytes())).toBe(entry.region);
        value.assignRegion(new TensorRegion(entry.offset, tensorOf(element, entry.size, entry.patch)));
        expect(hex(value.values.toBytes())).toBe(entry.after);
        expect(describeRagged(value).offsets).toEqual(entry.offsets);
        expect(hex(copied.toBytes())).toBe(entry.region);
        return;
      }
      const whole = tensorOf(element, entry.shape, entry.whole);

      const copied = whole.copyRegion(entry.offset, entry.size);
      expect(copied.element).toBe(whole.element);
      expect(copied.shape).toEqual(entry.size);
      // A Float16 tensor keeps the representation it has: here, bit patterns.
      expect(copied.data.constructor).toBe(whole.data.constructor);
      expect(hex(copied.toBytes())).toBe(entry.region);

      const region = new TensorRegion(entry.offset, tensorOf(element, entry.size, entry.patch));
      expect(region.fitsInto(whole)).toBe(true);
      whole.assignRegion(region);
      expect(hex(whole.toBytes())).toBe(entry.after);
      expect(whole.shape).toEqual(entry.shape);

      // The copy is not a view of the tensor, and the region can be read back.
      expect(hex(copied.toBytes())).toBe(entry.region);
      expect(hex(whole.copyRegion(entry.offset, entry.size).toBytes())).toBe(entry.patch);
    });
  });

  describe("regions that do not exist", () => {
    it.each(fixture.regionRejects)("$name", (entry) => {
      const element = ELEMENT_OF[entry.dtype];
      const width = elementWidth(element);
      if (entry.offsets) {
        const values = valuesShapeOf(entry.shape, entry.offsets);
        const before = "01".repeat(values.reduce((a, b) => a * b, 1) * width);
        const value = raggedOf({ ...entry, offsets: entry.offsets, data: before });
        expect(() => value.copyRegion(entry.offset, entry.size)).toThrow(entry.message);
        const region = new TensorRegion(entry.offset, tensorOf(element, entry.size, "00".repeat(entry.size[0] * width)));
        expect(() => value.assignRegion(region)).toThrow(entry.message);
        expect(hex(value.values.toBytes())).toBe(before);
        return;
      }
      const count = entry.shape.reduce((a, b) => a * b, 1);
      const before = "01".repeat(count * width);
      const whole = tensorOf(element, entry.shape, before);

      let thrown: unknown;
      try {
        whole.copyRegion(entry.offset, entry.size);
      } catch (error) {
        thrown = error;
      }
      expect(thrown).toBeInstanceOf(RangeError);
      expect((thrown as Error).message).toBe(entry.message);

      // Assigning a region of that size at that offset fails with the same
      // text and changes nothing. A region is not made of a negative offset or
      // size, nor of an offset and a size of different ranks.
      const makes =
        entry.offset.length === entry.size.length &&
        entry.offset.every((start) => start >= 0) &&
        entry.size.every((extent) => extent >= 0);
      if (!makes) return;
      const elements = entry.size.reduce((a, b) => a * b, 1);
      const region = new TensorRegion(entry.offset, tensorOf(element, entry.size, "00".repeat(elements * width)));
      expect(region.fitsInto(whole)).toBe(false);
      expect(() => whole.assignRegion(region)).toThrow(entry.message);
      expect(hex(whole.toBytes())).toBe(before);
    });
  });

  describe("notifications", () => {
    it.each(fixture.notifications)("$name", async (entry) => {
      const element = ELEMENT_OF[entry.dtype];
      const action =
        entry.action === 2 ? EpPacketNotification.PropertyRegionModified : EpPacketNotification.PropertyModified;
      expect(entry.action).toBe(action);
      const generation = bytes(entry.generation);
      const cursor = new ResourceCursor(new Uuid(generation), BigInt(entry.revision));
      const recordedAt = new Date(entry.recordedAt);
      expect(recordedAt.toISOString()).toBe(entry.recordedAt);
      if (entry.offsets) {
        // A whole ragged value: the shared packet, the general composer, and the reader of a
        // notification, which takes a ragged value with no element as the value it is.
        const value = raggedOf({ ...entry, offsets: entry.offsets });
        const shared = new SharedPropertyPacket(entry.resourceId, entry.index, value, undefined, cursor, recordedAt, 0n);
        expect(shared.needsHead(0, 0, 0)).toBe(false);
        expect(hex(shared.get())).toBe(entry.packet);
        const args: unknown[] = [u32(entry.resourceId), generation, u64(cursor.revision), recordedAt, u16(entry.index), value];
        expect(hex(compose(args))).toBe(entry.packet.slice(2));
        const parsed = (await parseNotificationAsync(bytes(entry.packet), 1, 5, null, undefined, null, true)) as unknown[];
        expect(parsed).toHaveLength(6);
        expect(parsed[5]).toBeInstanceOf(RaggedTensor);
        expect(describeRagged(parsed[5] as RaggedTensor)).toEqual({
          dtype: entry.dtype,
          shape: entry.shape,
          offsets: entry.offsets,
          data: entry.data,
        });
        return;
      }
      const tensor = tensorOf(element, entry.shape, entry.data);
      const offset = entry.offset ?? undefined;
      const base = BigInt(entry.base ?? "0");

      // The packet every connection shares.
      const shared = new SharedPropertyPacket(entry.resourceId, entry.index, tensor, offset, cursor, recordedAt, base);
      expect(shared.isRegion).toBe(entry.action === 2);
      expect(hex(shared.get())).toBe(entry.packet);
      expect(shared.get()).toBe(shared.get());

      // The general composer gives the same bytes for the same arguments.
      const args: unknown[] = [u32(entry.resourceId), generation, u64(cursor.revision), recordedAt, u16(entry.index)];
      if (entry.offset) args.push(u64(base), typedList(t.u32, entry.offset));
      args.push(tensor);
      expect(entry.packet.slice(0, 2)).toBe(entry.action === 2 ? "22" : "20");
      expect(hex(compose(args))).toBe(entry.packet.slice(2));

      // And the packet parses to those arguments.
      const parsed = parse(bytes(entry.packet), 1) as unknown[];
      expect(parsed).toHaveLength(entry.offset ? 8 : 6);
      expect(Number(parsed[0])).toBe(entry.resourceId);
      expect(hex(parsed[1] as Uint8Array)).toBe(entry.generation);
      expect(BigInt(parsed[2] as number | bigint)).toBe(BigInt(entry.revision));
      expect(parsed[3]).toBeInstanceOf(Date);
      expect((parsed[3] as Date).toISOString()).toBe(entry.recordedAt);
      expect(Number(parsed[4])).toBe(entry.index);
      if (entry.offset) {
        expect(BigInt(parsed[5] as number | bigint)).toBe(base);
        expect(parsed[6]).toEqual(entry.offset);
      }
      expectTensor(parsed[parsed.length - 1], { element, shape: entry.shape, dataHex: entry.data });
    });
  });

  it("covers every required case of the journal", () => {
    for (const section of [fixture.journalReplies, fixture.journalScripts, fixture.journalRejects])
      expect(new Set(section.map((d) => d.name)).size).toBe(section.length);

    const replies = fixture.journalReplies;
    const entries = replies.flatMap((d) => d.entries);
    expect(replies.some((d) => d.entries.length === 0 && !d.cursorExpired)).toBe(true);
    expect(replies.some((d) => d.cursorExpired && d.entries.length === 0)).toBe(true);
    expect(replies.some((d) => d.cursorExpired && d.entries.length > 0)).toBe(true);
    expect(replies.some((d) => d.hasMore)).toBe(true);
    // One reply holds a whole value, an event and a region.
    expect(replies.some((d) => [0, 1, 2].every((kind) => d.entries.some((entry) => entry.kind === kind)))).toBe(true);
    // A state reply: one whole value, at a revision before the one asked for.
    expect(
      replies.some(
        (d) => d.entries.length === 1 && d.entries[0].kind === 0 && BigInt(d.entries[0].revision) < BigInt(d.next.revision),
      ),
    ).toBe(true);
    const regions = entries.flatMap((entry) => ("region" in entry.value ? [entry.value.region] : []));
    for (const rank of [0, 1, 2, 3]) expect(regions.some((region) => region.offset.length === rank)).toBe(true);
    expect(new Set(regions.map((region) => region.dtype)).size).toBeGreaterThanOrEqual(2);
    expect(entries.every((entry) => (entry.kind === 2) === "region" in entry.value)).toBe(true);
    expect(entries.some((entry) => BigInt(entry.revision) > 0xffffffffn)).toBe(true);

    const scripts = fixture.journalScripts;
    const steps = scripts.flatMap((d) => d.steps);
    // Every step is in order and names what its kind needs.
    for (const script of scripts) {
      expect(script.steps.map((step) => step.revision)).toEqual(script.steps.map((_, at) => String(at + 1)));
      expect(script.head).toBe(String(script.steps.length));
    }
    expect(steps.every((step) => (step.op === "region") === (step.whole !== null))).toBe(true);
    expect(steps.every((step) => (step.op === "region") === "region" in step.value)).toBe(true);
    expect(steps.some((step) => !step.retain)).toBe(true);
    expect(steps.some((step) => step.op === "whole" && "text" in step.value)).toBe(true);
    // Nothing discarded; discarded by the bound on entries; discarded by the bound on bytes.
    expect(scripts.some((d) => d.discardedThrough === "0" && d.retained.some((entry) => entry.kind === 2))).toBe(true);
    expect(scripts.some((d) => d.discardedThrough !== "0" && d.retained.length === d.maximumEntries)).toBe(true);
    expect(scripts.some((d) => d.discardedThrough !== "0" && d.retained.length < d.maximumEntries)).toBe(true);
    // A region step that the journal holds as a whole value.
    expect(
      scripts.some((d) =>
        d.steps.some(
          (step) => step.op === "region" && d.retained.some((entry) => entry.revision === step.revision && entry.kind === 0),
        ),
      ),
    ).toBe(true);
    // A state that is built from discarded entries, one that has expired, and one of no change.
    expect(
      scripts.some((d) =>
        d.states.some((state) => state.entry !== null && BigInt(state.entry.revision) <= BigInt(d.discardedThrough)),
      ),
    ).toBe(true);
    const states = scripts.flatMap((d) => d.states);
    expect(states.some((state) => state.cursorExpired)).toBe(true);
    expect(states.every((state) => !state.cursorExpired || state.entry === null)).toBe(true);
    expect(states.some((state) => !state.cursorExpired && state.entry === null && state.next !== "0")).toBe(true);
    expect(states.some((state) => state.entry !== null && "text" in state.entry.value)).toBe(true);
    // Properties and events are numbered separately: a script uses one index for both.
    expect(
      scripts.some((d) =>
        d.steps.some((step) => step.op === "event" && d.steps.some((other) => other.op !== "event" && other.memberIndex === step.memberIndex)),
      ),
    ).toBe(true);

    expect(new Set(fixture.journalRejects.map((d) => d.message)).size).toBe(2);
  });

  describe("journal replies", () => {
    it.each(fixture.journalReplies)("$name", async (entry) => {
      // The reply as a node composes it.
      const wire = (cursor: JournalCursor): unknown[] => [bytes(cursor.generation), u64(BigInt(cursor.revision))];
      const args: unknown[] = [
        ...wire(entry.oldestAvailable),
        ...wire(entry.highWatermark),
        ...wire(entry.next),
        entry.cursorExpired,
        entry.hasMore,
        entry.entries.map((item) => [
          ...wire(item),
          new Date(item.recordedAt),
          u8(item.kind),
          u16(item.memberIndex),
          "region" in item.value
            ? [typedList(t.u32, item.value.region.offset), journalTensor(item.value.region)]
            : journalValue(item.value),
        ]),
      ];
      expect(hex(compose(args))).toBe(entry.payload);

      // And as the client reads it: a connection whose request is answered with the payload.
      const connection = new EpConnection();
      const sent: unknown[][] = [];
      connection.sendRequest = (...request: unknown[]) => {
        sent.push(request);
        return AsyncReply.fromResult(parse(bytes(entry.payload)));
      };
      const page: ResourceJournalPage = await connection.queryResourceJournal(7, { state: entry.name.startsWith("state-"), memberIndex: 3 });

      // The request has ten arguments, the last of them `State`.
      expect(sent).toHaveLength(1);
      expect(sent[0][0]).toBe(EpPacketRequest.QueryResourceJournal);
      expect(sent[0]).toHaveLength(11);
      expect(sent[0][10]).toBe(entry.name.startsWith("state-"));

      const read = (cursor: ResourceCursor): JournalCursor => ({
        generation: hex(cursor.generation.data),
        revision: String(cursor.revision),
      });
      expect(read(page.oldestAvailable)).toEqual(entry.oldestAvailable);
      expect(read(page.highWatermark)).toEqual(entry.highWatermark);
      expect(read(page.next)).toEqual(entry.next);
      expect(page.cursorExpired).toBe(entry.cursorExpired);
      expect(page.hasMore).toBe(entry.hasMore);
      expect(
        page.entries.map((item) => ({
          ...read(item.cursor),
          recordedAt: item.recordedAt.toISOString(),
          kind: item.kind,
          memberIndex: item.memberIndex,
          value: describeJournalValue(item.value),
        })),
      ).toEqual(entry.entries);
      for (const item of page.entries) {
        expect(item.value instanceof TensorRegion).toBe(item.kind === ResourceJournalEntryKind.PropertyRegionModified);
        expect(item.wholeValue).toBeUndefined();
      }
    });
  });

  describe("journal scripts", () => {
    const kinds = {
      whole: ResourceJournalEntryKind.PropertyModified,
      region: ResourceJournalEntryKind.PropertyRegionModified,
      event: ResourceJournalEntryKind.EventOccurred,
    };

    it.each(fixture.journalScripts)("$name", (script) => {
      const journal = new ResourceJournalBuffer(script.maximumEntries, script.maximumBytes);
      const resource = {} as IResource;
      const at = (revision: string | bigint): ResourceCursor =>
        journalCursor({ generation: script.generation, revision: String(revision) });
      const head = BigInt(script.head);
      const discardedThrough = BigInt(script.discardedThrough);

      // The live tensors of the node, which it goes on changing after every append.
      const live: Tensor[] = [];
      for (const step of script.steps) {
        const entry: ResourceJournalEntry = {
          cursor: at(step.revision),
          recordedAt: new Date(step.recordedAt),
          kind: kinds[step.op],
          memberIndex: step.memberIndex,
          value: journalValue(step.value),
        };
        if (step.whole)
          entry.wholeValue = step.whole.offsets ? raggedOf({ ...step.whole, offsets: step.whole.offsets }) : journalTensor(step.whole);
        expect(journal.appendJournalEntry(resource, entry, step.retain)).toBe(true);
        if (step.op === "whole" && entry.value instanceof Tensor) live.push(entry.value);
        if (entry.wholeValue instanceof Tensor) live.push(entry.wholeValue);
        // A ragged value's elements change in place as a tensor's do; its offsets never.
        for (const value of [step.op === "whole" ? entry.value : undefined, entry.wholeValue])
          if (value instanceof RaggedTensor) live.push(value.values);
        for (const tensor of live) new Uint8Array(tensor.data.buffer, tensor.data.byteOffset, tensor.data.byteLength).fill(0xee);
      }

      const page = journal.queryJournal(resource, { limit: 10000 });
      expect(
        page.entries.map((entry) => ({
          revision: String(entry.cursor.revision),
          kind: entry.kind,
          memberIndex: entry.memberIndex,
          value: describeJournalValue(entry.value),
        })),
      ).toEqual(script.retained);
      expect(page.entries.every((entry) => entry.wholeValue === undefined)).toBe(true);
      expect(page.hasMore).toBe(false);
      expect(page.highWatermark.equals(at(head))).toBe(true);
      expect(page.next.equals(at(head))).toBe(true);
      expect(page.oldestAvailable.equals(at(script.oldestAvailable))).toBe(true);

      // A cursor expires when what follows it was discarded, and only then.
      expect(page.cursorExpired).toBe(discardedThrough > 0n);
      expect(journal.queryJournal(resource, { after: at(discardedThrough) }).cursorExpired).toBe(false);
      if (discardedThrough > 0n)
        expect(journal.queryJournal(resource, { after: at(discardedThrough - 1n) }).cursorExpired).toBe(true);

      // `PropertyModified` selects whole values and regions.
      const properties = journal.queryJournal(resource, {
        kind: ResourceJournalEntryKind.PropertyModified,
        limit: 10000,
      });
      expect(properties.entries.map((entry) => String(entry.cursor.revision))).toEqual(script.propertyRevisions);
      const events = journal.queryJournal(resource, { kind: ResourceJournalEntryKind.EventOccurred, limit: 10000 });
      expect(events.entries.map((entry) => String(entry.cursor.revision))).toEqual(
        script.retained.filter((entry) => entry.kind === 1).map((entry) => entry.revision),
      );

      // Every state, asked twice: answering one leaves the journal as it was.
      for (let round = 0; round < 2; round++)
        for (const state of script.states) {
          const query: ResourceJournalQuery = { state: true, memberIndex: state.memberIndex };
          if (state.throughRevision !== null) query.throughRevision = BigInt(state.throughRevision);
          const answer = journal.queryJournal(resource, query);
          const where = `property ${state.memberIndex} through ${state.throughRevision}`;
          expect(answer.cursorExpired, where).toBe(state.cursorExpired);
          expect(answer.next.equals(at(state.next)), where).toBe(true);
          expect(answer.hasMore, where).toBe(false);
          expect(answer.highWatermark.equals(at(head)), where).toBe(true);
          expect(answer.oldestAvailable.equals(at(script.oldestAvailable)), where).toBe(true);
          if (state.entry === null) {
            expect(answer.entries, where).toHaveLength(0);
            continue;
          }
          expect(answer.entries, where).toHaveLength(1);
          const [entry] = answer.entries;
          expect(entry.kind, where).toBe(ResourceJournalEntryKind.PropertyModified);
          expect(entry.memberIndex, where).toBe(state.memberIndex);
          expect(entry.cursor.equals(at(state.entry.revision)), where).toBe(true);
          expect(entry.recordedAt.toISOString(), where).toBe(state.entry.recordedAt);
          expect(describeJournalValue(entry.value), where).toEqual(state.entry.value);
          expect(entry.wholeValue, where).toBeUndefined();
        }

      // The retained entries are what they were before the states were asked for.
      expect(
        journal.queryJournal(resource, { limit: 10000 }).entries.map((entry) => describeJournalValue(entry.value)),
      ).toEqual(script.retained.map((entry) => entry.value));
    });
  });

  describe("journal queries that are refused", () => {
    it.each(fixture.journalRejects)("$name", (entry) => {
      const query: ResourceJournalQuery = { state: entry.state };
      if (entry.kind !== null) query.kind = entry.kind;
      if (entry.memberIndex !== null) query.memberIndex = entry.memberIndex;

      expect(() => ensureValidJournalQuery(query)).toThrow(RangeError);
      let thrown: unknown;
      try {
        new ResourceJournalBuffer().queryJournal({} as IResource, query);
      } catch (error) {
        thrown = error;
      }
      expect(thrown).toBeInstanceOf(RangeError);
      expect((thrown as Error).message).toBe(entry.message);
    });
  });

  it("covers every required case of heads, chunks, change logs, region reads and writes, and reattach", () => {
    for (const section of [
      fixture.heads,
      fixture.headRejects,
      fixture.chunkPlans,
      fixture.regionLogs,
      fixture.regionReads,
      fixture.regionWrites,
      fixture.reattach,
    ])
      expect(new Set(section.map((d) => d.name)).size).toBe(section.length);

    // A head in each of the four positions, and alone for every element type.
    expect([...new Set(fixture.heads.map((d) => d.position))].sort()).toEqual([
      "attach",
      "propertyModified",
      "propertyRegionModified",
      "reattach",
      "value",
    ]);
    const alone = fixture.heads.filter((d) => d.position === "value");
    expect(new Set(alone.map((d) => d.dtype)).size).toBe(ELEMENT_COUNT);
    expect(alone.some((d) => d.shape!.length === 0)).toBe(true);
    // Elements no length field of a TDU has to hold.
    expect(alone.some((d) => d.byteLength! > 0xffffffff)).toBe(true);
    // Where a value parser fails, and where the reader of a notification does.
    expect(fixture.headRejects.some((d) => d.stateIndex === null)).toBe(true);
    expect(fixture.headRejects.some((d) => d.stateIndex === 5)).toBe(true);
    expect(fixture.headRejects.some((d) => d.stateIndex === 7)).toBe(true);

    // Chunks: one that fits, rows, a row that is too large, an element that is, nothing, a box, limits.
    expect(fixture.chunkPlans.some((d) => d.chunks.length === 1)).toBe(true);
    expect(fixture.chunkPlans.some((d) => d.chunks.length === 0)).toBe(true);
    expect(fixture.chunkPlans.some((d) => d.elementSize > d.maximumBytes)).toBe(true);
    expect(fixture.chunkPlans.some((d) => d.offset.some((start) => start > 0))).toBe(true);
    expect(fixture.chunkPlans.filter((d) => d.limits !== null).length).toBeGreaterThanOrEqual(5);
    // An encrypted record limit below the packet limit, on either side (docs/tensor-arguments.md).
    const encrypted = fixture.chunkPlans.filter((d) => d.limits?.encrypted);
    expect(encrypted.some((d) => Math.floor(d.limits!.localEncryptedRecord / 2) === d.maximumBytes)).toBe(true);
    expect(encrypted.some((d) => Math.floor(d.limits!.remoteEncryptedRecord / 2) === d.maximumBytes)).toBe(true);
    expect(fixture.chunkPlans.some((d) => d.limits && !d.limits.encrypted && d.limits.localEncryptedRecord > 0)).toBe(true);

    // Change logs: every answer, a log that was merged, and one that a whole value ended.
    const answers = fixture.regionLogs.flatMap((d) => d.steps.flatMap((step) => step.answers.map((a) => a.answer)));
    expect(answers).toContain("nothing");
    expect(answers).toContain("whole");
    expect(answers.some((answer) => Array.isArray(answer) && answer.length > 1)).toBe(true);
    expect(fixture.regionLogs.some((d) => d.steps.some((step) => step.op === "whole" && step.floor === null))).toBe(true);
    expect(fixture.regionLogs.some((d) => d.steps.some((step) => step.log.length === d.maximumEntries))).toBe(true);

    expect(new Set(fixture.regionReads.map((d) => d.dtype)).size).toBe(ELEMENT_COUNT);
    expect(new Set(fixture.regionWrites.map((d) => d.dtype)).size).toBe(ELEMENT_COUNT);
    expect(fixture.regionWrites.some((d) => d.base === null)).toBe(true);
    expect(fixture.regionWrites.some((d) => d.base !== null)).toBe(true);

    expect(fixture.reattach.some((d) => d.kind === "request" && d.ages === null)).toBe(true);
    expect(fixture.reattach.some((d) => d.kind === "request" && d.ages?.some(([, age]) => age === NO_NODE_HAS_THIS_AGE))).toBe(true);
    expect(fixture.reattach.some((d) => d.kind === "reply" && d.regions === null)).toBe(true);
    expect(fixture.reattach.some((d) => d.kind === "reply" && d.regions?.some((delta) => delta.boxes.length > 1))).toBe(true);
  });

  it("contains what esiur-dotnet composes for the same values", () => {
    const named = <T extends { name: string }>(section: T[], name: string): T => section.find((d) => d.name === name)!;
    expect(named(fixture.heads, "float32-2x3").hex).toBe("880b490a020200000003000000");
    expect(named(fixture.heads, "int16-4").hex).toBe("880749070104000000");
    expect(named(fixture.heads, "float64-1000x768").hex).toBe("880b490d02e803000000030000");
    expect(named(fixture.heads, "uint8-70000x3x2").hex).toBe("880f490303701101000300000002000000");
    expect(named(fixture.regionReads, "float32-one-row").request).toBe("4a0e08070802880448080100c8020103");
    expect(named(fixture.regionWrites, "float32-one-row").request).toMatch(
      /^4a2408070802008804480801008817490a020100000003000000/,
    );
    expect(named(fixture.regionWrites, "float32-one-row").reply).toBe("080d");
    expect(named(fixture.regionWrites, "float32-one-row-on-a-base").request).toMatch(
      /^4a250807080208098804480801008817490a020100000003000000/,
    );
    expect(named(fixture.reattach, "request-an-untrusted-copy").payload).toMatch(
      /881351060bc9020003c90a0587ffffffffffffffff$/,
    );
    expect(named(fixture.reattach, "reply-one-box").payload).toMatch(
      /883a510601c90102c9324a30080d238000b796ab49de0808094a214a1f8804480801008817490a0201000000030000000000e0400000004100001041$/,
    );
  });

  describe("heads", () => {
    it.each(fixture.heads.filter((d) => d.position === "value"))("$name", async (entry) => {
      const element = ELEMENT_OF[entry.dtype!];
      const fixtureHead: FixtureHead = { dtype: entry.dtype!, shape: entry.shape! };
      if (entry.offsets) fixtureHead.offsets = entry.offsets;
      const head = headOf(fixtureHead);
      expect(hex(compose(head))).toBe(entry.hex);
      // A ragged head's byte length is its values tensor's elements.
      expect(head.byteLength).toBe(entry.byteLength);
      expect(head.byteLength).toBe(head.length * elementWidth(element));

      // Where a head may be, the bytes are that head.
      const data = bytes(entry.hex!);
      const read = await parseStateAsync(data, 0, null, undefined, null);
      expect(read.length).toBe(data.length);
      expect(read.value).toBeInstanceOf(TensorHead);
      expect(describeState(read.value)).toEqual({ head: fixtureHead });

      // Anywhere else they are a tensor whose content is missing.
      expect(() => parse(data)).toThrow();
      await expect(parseAsync(data, 0, null, undefined, null)).rejects.toThrow();
    });

    it.each(fixture.heads.filter((d) => d.position === "propertyModified" || d.position === "propertyRegionModified"))(
      "$name",
      async (entry) => {
        const element = TruIdentifier[ELEMENT_OF[entry.dtype!]];
        const shape = entry.shape!;
        const generation = bytes(entry.generation!);
        const cursor = new ResourceCursor(new Uuid(generation), BigInt(entry.revision!));
        const recordedAt = new Date(entry.recordedAt!);
        if (entry.offsets) {
          // A ragged head: sent for a ragged value whose elements pass the peer's limits, and
          // by a relay that holds the head; read where a head may be.
          const fixtureHead: FixtureHead = { dtype: entry.dtype!, shape, offsets: entry.offsets };
          const head = headOf(fixtureHead);
          const values = valuesShapeOf(shape, entry.offsets);
          const width = elementWidth(ELEMENT_OF[entry.dtype!]);
          const value = raggedOf({ ...fixtureHead, offsets: entry.offsets, data: "00".repeat(values.reduce((a, b) => a * b, 1) * width) });
          const shared = new SharedPropertyPacket(entry.resourceId!, entry.index!, value, undefined, cursor, recordedAt, 0n);
          expect(shared.elementBytes).toBe(head.byteLength);
          expect(shared.needsHead(0, shared.elementBytes - 1, 0)).toBe(true);
          expect(hex(shared.getHead())).toBe(entry.packet);
          const relayed = new SharedPropertyPacket(entry.resourceId!, entry.index!, head, undefined, cursor, recordedAt, 0n);
          expect(hex(relayed.get())).toBe(entry.packet);
          const args: unknown[] = [u32(entry.resourceId!), generation, u64(cursor.revision), recordedAt, u16(entry.index!), head];
          expect(hex(compose(args))).toBe(entry.packet!.slice(2));
          const parsed = (await parseNotificationAsync(bytes(entry.packet!), 1, 5, null, undefined, null, true)) as unknown[];
          expect(describeState(parsed[5])).toEqual({ head: fixtureHead });
          expect(() => parse(bytes(entry.packet!), 1)).toThrow();
          return;
        }
        const offset = entry.offset ?? undefined;
        const base = BigInt(entry.base ?? "0");
        const region = entry.position === "propertyRegionModified";
        expect(entry.action).toBe(
          region ? EpPacketNotification.PropertyRegionModified : EpPacketNotification.PropertyModified,
        );

        // A node that holds the elements sends the head to a peer whose limits they pass.
        const tensor = Tensor.zeros(element, shape);
        const shared = new SharedPropertyPacket(entry.resourceId!, entry.index!, tensor, offset, cursor, recordedAt, base);
        expect(shared.isRegion).toBe(region);
        expect(shared.headOnly).toBe(false);
        expect(shared.needsHead(0, 0, 0)).toBe(false);
        expect(shared.needsHead(0, shared.elementBytes, 0)).toBe(false);
        expect(shared.needsHead(shared.elementBytes, 0, 0)).toBe(false);
        if (shared.elementBytes > 1) {
          expect(shared.needsHead(0, shared.elementBytes - 1, 0)).toBe(true);
          expect(shared.needsHead(shared.elementBytes - 1, 0, 0)).toBe(true);
        }
        expect(hex(shared.getHead())).toBe(entry.packet);
        expect(shared.getHead()).toBe(shared.getHead());

        // A relay that holds a head itself has nothing else to send.
        const relayed = new SharedPropertyPacket(
          entry.resourceId!,
          entry.index!,
          new TensorHead(element, shape),
          offset,
          cursor,
          recordedAt,
          base,
        );
        expect(relayed.headOnly).toBe(true);
        expect(relayed.needsHead(0, 0, 0)).toBe(true);
        expect(relayed.elementBytes).toBe(shared.elementBytes);
        expect(hex(relayed.get())).toBe(entry.packet);

        // The general composer gives the same bytes for the same arguments.
        const args: unknown[] = [u32(entry.resourceId!), generation, u64(cursor.revision), recordedAt, u16(entry.index!)];
        if (offset) args.push(u64(base), typedList(t.u32, offset));
        args.push(new TensorHead(element, shape));
        expect(entry.packet!.slice(0, 2)).toBe(region ? "22" : "20");
        expect(hex(compose(args))).toBe(entry.packet!.slice(2));

        // The reader of the notification takes a head as its value, and a value parser does not.
        const data = bytes(entry.packet!);
        const stateIndex = region ? 7 : 5;
        const parsed = (await parseNotificationAsync(data, 1, stateIndex, null, undefined, null)) as unknown[];
        expect(parsed).toHaveLength(stateIndex + 1);
        expect(Number(parsed[0])).toBe(entry.resourceId);
        expect(hex(parsed[1] as Uint8Array)).toBe(entry.generation);
        expect(BigInt(parsed[2] as number | bigint)).toBe(BigInt(entry.revision!));
        expect((parsed[3] as Date).toISOString()).toBe(entry.recordedAt);
        expect(Number(parsed[4])).toBe(entry.index);
        if (region) {
          expect(BigInt(parsed[5] as number | bigint)).toBe(base);
          expect(parsed[6]).toEqual(entry.offset);
        }
        expect(describeState(parsed[stateIndex])).toEqual({ head: { dtype: entry.dtype, shape } });
        expect(() => parse(data, 1)).toThrow();
      },
      // The ragged head builds its 16 MB of elements from hex: about 4 s alone, up to 16 s seen in the full suite.
      60_000,
    );

    it.each(fixture.heads.filter((d) => d.position === "attach"))("$name", async (entry) => {
      const properties = entry.properties!;
      const args: unknown[] = [
        u64(BigInt(entry.typeDefId!)),
        bytes(entry.generation!),
        u64(BigInt(entry.revision!)),
        entry.link,
        u8(entry.hops!),
        composeStates(properties, false),
      ];
      expect(hex(compose(args))).toBe(entry.payload);

      // And as the proxy reads the reply: the values in the order of the properties of the type.
      const parsed = parse(bytes(entry.payload!)) as unknown[];
      expect(parsed).toHaveLength(6);
      expect(BigInt(parsed[0] as number | bigint)).toBe(BigInt(entry.typeDefId!));
      expect(hex(parsed[1] as Uint8Array)).toBe(entry.generation);
      expect(BigInt(parsed[2] as number | bigint)).toBe(BigInt(entry.revision!));
      expect(parsed[3]).toBe(entry.link);
      expect(Number(parsed[4])).toBe(entry.hops);
      const read = await stateReader().parsePropertyValueArray(
        parsed[5] as Uint8Array,
        { properties: properties.map((_, index) => ({ index })) },
        [],
      );
      expect(read.map((state) => state.index)).toEqual(properties.map((_, index) => index));
      expect(read.map(describeRead)).toEqual(properties);
      expect(read.some((state) => state.value instanceof TensorHead)).toBe(true);
    });

    it.each(fixture.heads.filter((d) => d.position === "reattach"))("$name", async (entry) => {
      const head = entry as ReattachHead;
      expect(hex(compose(reattachHead(head)))).toBe(entry.payload);
      const parsed = parse(bytes(entry.payload!)) as unknown[];
      expect(parsed).toHaveLength(8);
      await expectReattachHead(parsed, head);
    });
  });

  describe("heads where a value is expected", () => {
    it.each(fixture.headRejects)("$name", async (entry) => {
      const data = bytes(entry.hex);
      if (entry.stateIndex === null) {
        expect(() => parse(data)).toThrow();
        await expect(parseAsync(data, 0, null, undefined, null)).rejects.toThrow();
        // Not where a head may be either, unless the bytes are a head and nothing else.
        const alone = await parseStateAsync(data, 0, null, undefined, null).then(
          (read) => read.value,
          () => undefined,
        );
        expect(alone === undefined || alone instanceof TensorHead).toBe(true);
        expect(alone instanceof TensorHead).toBe(entry.name === "as-a-value");
      } else {
        await expect(
          parseNotificationAsync(data, 0, entry.stateIndex, null, undefined, null, entry.stateIndex !== 7),
        ).rejects.toThrow(entry.reason.startsWith("Ragged<") ? entry.reason : undefined);
        expect(() => parse(data)).toThrow();
      }
    });
  });

  describe("chunk plans", () => {
    it.each(fixture.chunkPlans)("$name", (entry) => {
      const plain = (boxes: ReadonlyArray<{ offset: readonly number[]; size: readonly number[] }>) =>
        boxes.map((box) => ({ offset: [...box.offset], size: [...box.size] }));
      expect(plain(TensorChunks.planBox(entry.offset, entry.size, entry.elementSize, entry.maximumBytes))).toEqual(
        entry.chunks,
      );
      if (entry.offset.every((start) => start === 0))
        expect(plain(TensorChunks.plan(entry.size, entry.elementSize, entry.maximumBytes))).toEqual(entry.chunks);

      // The lazy plan a load cuts its chunks from, one at a time: the same chunks, in order.
      const lazy = TensorChunks.enumerate(entry.offset, entry.size, entry.elementSize, entry.maximumBytes);
      const planned = plain(TensorChunks.planBox(entry.offset, entry.size, entry.elementSize, entry.maximumBytes));
      for (const expected of planned) {
        const step = lazy.next();
        expect(step.done).toBe(false);
        expect(plain([step.value as TensorBox])).toEqual([expected]);
      }
      expect(lazy.next().done).toBe(true);

      // The chunks are the box, in row-major order, and none of them is larger than the bound.
      const count = (size: number[]): number => size.reduce((a, b) => a * b, 1);
      const most = Math.max(1, Math.floor(entry.maximumBytes / entry.elementSize));
      for (const chunk of entry.chunks) expect(count(chunk.size)).toBeLessThanOrEqual(most);
      expect(entry.chunks.reduce((sum, chunk) => sum + count(chunk.size), 0)).toBe(count(entry.size));

      if (entry.limits) {
        // The bound a connection with these limits takes for its chunks.
        const connection = new EpConnection();
        connection.warehouse = new Warehouse();
        connection.warehouse.configuration.parser.maximumAllocationSize = entry.limits.localAllocation;
        connection.warehouse.configuration.parser.maximumPacketSize = entry.limits.localPacket;
        const remote = (connection as unknown as { remoteHeaders: Map<EpAuthPacketHeader, unknown> }).remoteHeaders;
        remote.set(EpAuthPacketHeader.MaximumAllocationSize, entry.limits.remoteAllocation);
        remote.set(EpAuthPacketHeader.MaximumPacketSize, entry.limits.remotePacket);
        connection.warehouse.configuration.encryption.maximumRecordSize = entry.limits.localEncryptedRecord;
        remote.set(EpAuthPacketHeader.MaximumEncryptedRecordSize, entry.limits.remoteEncryptedRecord);
        (connection as unknown as { encryptionActive: boolean }).encryptionActive = entry.limits.encrypted;
        connection.tensorChunkSize = entry.limits.chunkSize;
        expect(connection.chunkBytes).toBe(entry.maximumBytes);
        expect(TensorChunks.chunkBytes(entry.limits)).toBe(entry.maximumBytes);
      }
    });
  });

  describe("change logs", () => {
    it.each(fixture.regionLogs)("$name", async (entry) => {
      // The log alone.
      let log: RegionLog | null = null;
      let age = 0;
      const answerOf = (proxyAge: bigint): "nothing" | "whole" | FixtureBox[] => {
        if (proxyAge === BigInt(age)) return "nothing";
        if (proxyAge > BigInt(age) || log === null) return "whole";
        const boxes = log.since(Number(proxyAge), entry.shape, entry.maximumBoxes);
        return boxes ? boxes.map((box) => ({ offset: [...box.offset], size: [...box.size] })) : "whole";
      };

      // And a resource of a node, whose instance keeps the log and answers a reattach from it.
      const warehouse = new Warehouse();
      await warehouse.put("sys", new MemoryStore());
      const holder = new LoggedTensor();
      holder.value = Tensor.zeros(t.f32, entry.shape);
      const node = await warehouse.put("sys/logged", holder);
      const instance = node.instance!;
      const index = warehouse.getTypeDef(LoggedTensor).getPropertyByName("value")!.index;
      instance.maximumRegionLogEntries = entry.maximumEntries;
      expect(instance.getAge(index)).toBe(0);

      for (const step of entry.steps) {
        const revision = Number(step.revision);
        if (step.op === "whole") {
          log = null;
          node.value = Tensor.zeros(t.f32, entry.shape);
        } else {
          log ??= new RegionLog(age);
          log.add(revision, step.offset!, step.size!, entry.maximumEntries);
          instance.modifiedRegion("value", step.offset!, step.size!);
        }
        age = revision;

        const describe = (held: RegionLog | null | undefined) => ({
          floor: held ? String(held.floor) : null,
          log: (held?.entries ?? []).map((item) => ({
            revision: String(item.revision),
            offset: [...item.offset],
            size: [...item.size],
          })),
        });
        expect(describe(log)).toEqual({ floor: step.floor, log: step.log });
        expect(instance.getAge(index)).toBe(revision);
        expect(describe(instance.getRegionLog(index))).toEqual({ floor: step.floor, log: step.log });

        for (const { age: proxyAge, answer } of step.answers) {
          expect(answerOf(BigInt(proxyAge))).toEqual(answer);

          const delta = instance.serializeDelta(
            0n,
            undefined,
            new Map([[index, BigInt(proxyAge)]]),
            entry.maximumBoxes,
          );
          const whole = delta.properties.some((state) => state.index === index);
          const boxes = delta.regions?.get(index);
          if (answer === "nothing") {
            expect(whole).toBe(false);
            expect(boxes).toBeUndefined();
          } else if (answer === "whole") {
            expect(whole).toBe(true);
            expect(boxes).toBeUndefined();
          } else {
            expect(whole).toBe(false);
            expect(boxes!.age).toBe(revision);
            expect(BigInt(boxes!.base)).toBe(BigInt(proxyAge));
            expect(boxes!.boxes.map((box) => ({ offset: [...box.offset], size: [...box.value.shape] }))).toEqual(answer);
          }
        }
      }
    });
  });

  describe("region reads", () => {
    it.each(fixture.regionReads)("$name", async (entry) => {
      const element = ELEMENT_OF[entry.dtype];
      if (entry.offsets) {
        const offsets = entry.offsets;
        const value = raggedOf({ ...entry, offsets, data: entry.whole });
        // GetRows computes the run of the values tensor from the offsets.
        if (entry.rows) {
          const run = raggedRowsRegion(value.shape, value.offsets, entry.rows.first, entry.rows.count);
          expect(run.offset).toEqual(entry.offset);
          expect(run.size).toEqual(entry.size);
        }
        const connection = new EpConnection();
        const sent: unknown[][] = [];
        connection.sendRequest = (...request: unknown[]) => {
          sent.push(request);
          return AsyncReply.fromResult(parse(bytes(entry.reply)));
        };
        const reading = connection.sendGetPropertyRegion(entry.resourceId, entry.index, entry.offset, entry.size);
        expect(hex(compose(sent[0].slice(1)))).toBe(entry.request);
        if (entry.message !== undefined) {
          // A ragged value as the region of the reply fails the request with ParseError.
          const failure = await reading.then(
            () => null,
            (error: unknown) => error,
          );
          expect((failure as { code?: number }).code).toBe(ExceptionCode.ParseError);
          expect((failure as Error).message).toBe(entry.message);
          const answered = parse(bytes(entry.reply)) as unknown[];
          expect(raggedRegionValueMessage(answered[1] as RaggedTensor)).toBe(entry.message);
          return;
        }
        const read = await reading;
        expectTensor(read.value, { element, shape: entry.size, dataHex: entry.region });
        expect(hex(compose([u64(BigInt(entry.age)), value.copyRegion(entry.offset, entry.size)]))).toBe(entry.reply);
        if (entry.rows) {
          const rows = new RaggedTensor(
            value.element,
            [entry.rows.count, ...value.shape.slice(1)],
            raggedRowsRegion(value.shape, value.offsets, entry.rows.first, entry.rows.count).offsets,
            read.value,
          );
          expect(describeRagged(rows)).toEqual(describeRagged(value.rows(entry.rows.first, entry.rows.count)));
        }
        return;
      }
      const whole = tensorOf(element, entry.shape, entry.whole);

      // The request as a proxy sends it, answered with the reply of the fixture.
      const connection = new EpConnection();
      const sent: unknown[][] = [];
      connection.sendRequest = (...request: unknown[]) => {
        sent.push(request);
        return AsyncReply.fromResult(parse(bytes(entry.reply)));
      };
      const read = await connection.sendGetPropertyRegion(entry.resourceId, entry.index, entry.offset, entry.size);
      expect(sent).toHaveLength(1);
      expect(sent[0][0]).toBe(EpPacketRequest.GetPropertyRegion);
      expect(hex(compose(sent[0].slice(1)))).toBe(entry.request);
      expect(read.age).toBe(Number(entry.age));
      expectTensor(read.value, { element, shape: entry.size, dataHex: entry.region });

      // The node reads the request and answers with the elements and the age of one moment.
      const asked = parse(bytes(entry.request)) as unknown[];
      expect(asked).toHaveLength(4);
      expect(Number(asked[0])).toBe(entry.resourceId);
      expect(Number(asked[1])).toBe(entry.index);
      expect(asked[2]).toEqual(entry.offset);
      expect(asked[3]).toEqual(entry.size);
      const region = whole.copyRegion(asked[2] as number[], asked[3] as number[]);
      expect(hex(region.toBytes())).toBe(entry.region);
      expect(hex(compose([u64(BigInt(entry.age)), region]))).toBe(entry.reply);
    });
  });

  describe("region writes", () => {
    it.each(fixture.regionWrites)("$name", async (entry) => {
      const element = ELEMENT_OF[entry.dtype];
      if (entry.offsets && entry.message !== undefined) {
        // A write the node refuses: it reads the request, and the message names the value.
        const asked = parse(bytes(entry.request)) as unknown[];
        expect(asked).toHaveLength(5);
        expect(asked[3]).toEqual(entry.offset);
        const value = raggedOf({ ...entry, offsets: entry.offsets, data: entry.whole });
        if (asked[4] instanceof RaggedTensor) expect(raggedRegionValueMessage(asked[4])).toBe(entry.message);
        else {
          expect(asked[4]).toBeInstanceOf(Tensor);
          expect(entry.patchDtype).toBe(dtypeOf((asked[4] as Tensor).element));
          expect(entry.message).toBe(
            `Property \`Tokens\` is ${value.describeWithValues()} and cannot take a region of Tensor<${TruIdentifier[(asked[4] as Tensor).element]}>.`,
          );
        }
        return;
      }
      if (entry.offsets && entry.rows) {
        // SetRows: the run of the rows, whose lengths are those held.
        const value = raggedOf({ ...entry, offsets: entry.offsets, data: entry.whole });
        const run = raggedRowsRegion(value.shape, value.offsets, entry.rows.first, entry.rows.count);
        expect(run.offset).toEqual(entry.offset);
        expect(run.size).toEqual(entry.size);
        expect(raggedLengthMismatch([entry.rows.count, ...value.shape.slice(1)], run.offsets, run.offsets)).toBeNull();
        expect(entry.base).toBe(entry.age);
      }
      const patch = tensorOf(element, entry.size, entry.patch);

      // The request as a proxy sends it, answered with the reply of the fixture.
      const connection = new EpConnection();
      const sent: unknown[][] = [];
      connection.sendRequest = (...request: unknown[]) => {
        sent.push(request);
        return AsyncReply.fromResult(parse(bytes(entry.reply)));
      };
      const revision = await connection.sendSetPropertyRegion(
        entry.resourceId,
        entry.index,
        entry.base === null ? null : BigInt(entry.base),
        entry.offset,
        patch,
      );
      expect(sent).toHaveLength(1);
      expect(sent[0][0]).toBe(EpPacketRequest.SetPropertyRegion);
      expect(hex(compose(sent[0].slice(1)))).toBe(entry.request);
      expect(revision).toBe(Number(entry.revision));
      expect(hex(compose(u64(BigInt(entry.revision))))).toBe(entry.reply);

      // The node applies what the request holds.
      const asked = parse(bytes(entry.request)) as unknown[];
      expect(asked).toHaveLength(5);
      expect(Number(asked[0])).toBe(entry.resourceId);
      expect(Number(asked[1])).toBe(entry.index);
      if (entry.base === null) expect(asked[2]).toBeNull();
      else expect(BigInt(asked[2] as number | bigint)).toBe(BigInt(entry.base));
      expect(asked[3]).toEqual(entry.offset);
      expectTensor(asked[4], { element, shape: entry.size, dataHex: entry.patch });
      // A conditional write is applied because the property is at the revision it names.
      if (entry.base !== null) expect(entry.base).toBe(entry.age);
      if (entry.offsets) {
        const value = raggedOf({ ...entry, offsets: entry.offsets, data: entry.whole });
        value.assignRegion(new TensorRegion(asked[3] as number[], asked[4] as Tensor));
        expect(hex(value.values.toBytes())).toBe(entry.after);
      } else {
        const tensor = tensorOf(element, entry.shape, entry.whole);
        tensor.assignRegion(new TensorRegion(asked[3] as number[], asked[4] as Tensor));
        expect(hex(tensor.toBytes())).toBe(entry.after);
      }

      // Every subscriber is told with the notification of any region; its base is the age before the write.
      const cursor = new ResourceCursor(new Uuid(bytes(entry.generation)), BigInt(entry.revision));
      const shared = new SharedPropertyPacket(
        entry.resourceId,
        entry.index,
        patch,
        entry.offset,
        cursor,
        new Date(entry.recordedAt),
        BigInt(entry.age),
      );
      expect(hex(shared.get())).toBe(entry.notification);
    });
  });

  describe("reattach", () => {
    it.each(fixture.reattach.filter((d) => d.kind === "request"))("$name", (entry) => {
      const args: unknown[] = [
        entry.link ?? u32(entry.resourceId!),
        bytes(entry.generation),
        u64(BigInt(entry.revision)),
      ];
      if (entry.ages)
        args.push(typedMap(t.u16, t.u64, new Map(entry.ages.map(([index, age]) => [index, BigInt(age)]))));
      expect(hex(compose(args))).toBe(entry.payload);

      const parsed = parse(bytes(entry.payload)) as unknown[];
      expect(parsed).toHaveLength(entry.ages ? 4 : 3);
      if (entry.link !== null) expect(parsed[0]).toBe(entry.link);
      else expect(Number(parsed[0])).toBe(entry.resourceId);
      expect(hex(parsed[1] as Uint8Array)).toBe(entry.generation);
      expect(BigInt(parsed[2] as number | bigint)).toBe(BigInt(entry.revision));
      if (entry.ages) {
        expect(parsed[3]).toBeInstanceOf(Map);
        expect(
          [...(parsed[3] as Map<number, number | bigint>)].map(([index, age]) => [Number(index), String(BigInt(age))]),
        ).toEqual(entry.ages);
      }
    });

    it.each(fixture.reattach.filter((d) => d.kind === "reply"))("$name", async (entry) => {
      const head = entry as unknown as ReattachHead;
      const args = reattachHead(head);
      if (entry.regions)
        args.push(
          typedMap(
            t.u16,
            t.dynamic,
            new Map(
              entry.regions.map((delta) => [
                delta.index,
                [
                  u64(BigInt(delta.age)),
                  new Date(delta.recordedAt),
                  u64(BigInt(delta.base)),
                  delta.boxes.map((box) => [typedList(t.u32, box.offset), journalTensor(box)]),
                ],
              ]),
            ),
          ),
        );
      expect(hex(compose(args))).toBe(entry.payload);

      const parsed = parse(bytes(entry.payload)) as unknown[];
      expect(parsed).toHaveLength(entry.regions ? 9 : 8);
      await expectReattachHead(parsed, head);
      if (entry.regions) {
        expect(parsed[8]).toBeInstanceOf(Map);
        const read = [...(parsed[8] as Map<number, unknown[]>)].map(([index, delta]) => ({
          index: Number(index),
          age: String(BigInt(delta[0] as number | bigint)),
          recordedAt: (delta[1] as Date).toISOString(),
          base: String(BigInt(delta[2] as number | bigint)),
          boxes: (delta[3] as unknown[][]).map(([offset, value]) => {
            expect(value).toBeInstanceOf(Tensor);
            return { offset: [...(offset as number[])].map(Number), ...describeTensor(value as Tensor) };
          }),
        }));
        expect(read).toEqual(entry.regions);
      }
    });
  });

  // ---- leases (docs/tensor-arguments.md) ----------------------------------------

  it("covers every required case of leases", () => {
    for (const section of [
      fixture.leasedCalls,
      fixture.leasedReplies,
      fixture.leaseReads,
      fixture.leaseChoices,
      fixture.leaseRejects,
      fixture.leaseScripts,
    ])
      expect(new Set(section.map((d) => d.name)).size).toBe(section.length);

    const calls = fixture.leasedCalls;
    expect(calls.some((d) => d.form === "list" && d.heads.length === 1)).toBe(true);
    expect(calls.some((d) => d.form === "map" && d.heads.some((head) => head.argument === 1))).toBe(true);
    expect(calls.some((d) => d.heads.length === 2 && d.arguments.length === 3)).toBe(true);
    expect(calls.some((d) => d.records.length > 0 && d.heads.some((head) => head.member !== null))).toBe(true);
    expect(calls.some((d) => d.arguments.some(({ value }) => "tuple" in value) && d.heads.some((h) => h.member === 0))).toBe(true);
    expect(calls.some((d) => d.request === "StaticCall")).toBe(true);
    expect(calls.some((d) => d.request === "ProcedureCall")).toBe(true);
    expect(calls.some((d) => d.heads.some((head) => head.returned))).toBe(true);
    expect(calls.some((d) => d.leases.length === 2 && d.leases[0] === d.leases[1])).toBe(true);
    expect(calls.some((d) => d.leases.length === 0 && d.arguments.length > 0)).toBe(true);
    expect(calls.some((d) => !d.opened)).toBe(true);

    // Three or more arguments of one type in a row, chained as continuations, in both forms:
    // with no head, before a head, and around one.
    // A continuation is c8, its length in one byte, then the content: [4, 5] zigzagged, or the
    // 24 bytes of a Tensor<Float32>[2,3].
    const runs: Record<string, number> = { "three-int32-lists": 2, "three-tensors-then-a-head": 2, "head-between-two-pairs": 2 };
    for (const [name, count] of Object.entries(runs))
      for (const suffix of ["", "-map"]) {
        const entry = calls.find((d) => d.name === `continuations-${name}${suffix}`)!;
        expect(entry.form).toBe(suffix === "" ? "list" : "map");
        const continuation = name === "three-int32-lists" ? /c80[23]/g : /c818/g;
        expect(entry.packet.match(continuation)?.length).toBe(count);
      }

    // A QuantizedTensor with its `Values` leased, and one whose `Scale` is a head too
    // (docs/tensor-quantized.md, "Conformance"), with the value kinds of its other fields.
    for (const section of [calls.map((d) => d.arguments[0]?.value), fixture.leasedReplies.map((d) => d.value)]) {
      const quantized = section.filter(
        (value): value is Extract<LeaseValue, { record: unknown }> =>
          value !== undefined && "record" in value && value.record.typeDefId === String(QUANTIZED_TENSOR_TYPEDEF_ID),
      );
      expect(quantized.length).toBeGreaterThanOrEqual(2);
      const kinds = new Set(quantized.flatMap((value) => value.record.fields.map((field) => Object.keys(field)[0])));
      for (const kind of ["null", "uint8", "uint32", "uint32List", "tensor", "lease"]) expect(kinds.has(kind)).toBe(true);
    }

    const replies = fixture.leasedReplies;
    expect(replies.some((d) => "record" in d.value && d.heads.length === 2)).toBe(true);
    expect(replies.some((d) => "tuple" in d.value)).toBe(true);
    const equalInline = replies.find((d) => d.name === "tuple-three-equal-inline-tensors-and-a-head")!;
    expect("tuple" in equalInline.value && equalInline.value.tuple.elements.length).toBe(4);

    const ended = fixture.leaseReads.filter((d) => d.kind === "ended");
    expect(ended.some((d) => d.from === "owner" && d.code !== null)).toBe(true);
    expect(ended.some((d) => d.from === "holder" && d.code === null)).toBe(true);
    expect(fixture.leaseReads.filter((d) => d.kind === "read").length).toBeGreaterThanOrEqual(5);

    expect(fixture.leaseChoices.some((d) => d.leased.filter(Boolean).length > 1)).toBe(true);
    expect(fixture.leaseChoices.some((d) => d.limits.inlineTensorLimit > 0)).toBe(true);

    // headRejects/as-an-argument moved here, its bytes ending in the Null of Leases.
    expect(fixture.headRejects.some((d) => d.name === "as-an-argument")).toBe(false);
    const moved = fixture.leaseRejects.find((d) => d.name === "head-with-leases-null")!;
    expect(moved.packet).toBe("6005000000" + "4a14" + "0807" + "0800" + "4a0d" + "880b490a020200000003000000" + "00");
    expect(moved.error).toBe(LeaseErrors.leasesNull(1));
    for (const message of ["InvokeFunction", "Completed", "Chunk", "EventOccurred", "Leased"])
      expect(fixture.leaseRejects.some((d) => d.message === message)).toBe(true);
    expect(fixture.leaseRejects.some((d) => d.message === "Leased" && d.answers === "GetPropertyRegion")).toBe(true);
    expect(fixture.leaseRejects.some((d) => d.answers === "GetLeaseRegion")).toBe(true);

    const outcomes = fixture.leaseScripts.map((d) => d.expect);
    for (const code of [ExceptionCode.LeaseNotFound, ExceptionCode.TransferFailed, ExceptionCode.ParserLimitExceeded])
      expect(outcomes.some((o) => o.kind === "error" && o.code === code)).toBe(true);
    for (const kind of ["reply", "ownTensor", "ignored"]) expect(outcomes.some((o) => o.kind === kind)).toBe(true);
    expect(fixture.leaseScripts.length).toBeGreaterThanOrEqual(10);
  });

  it("contains the lease examples of the document", () => {
    const named = <T extends { name: string }>(section: T[], name: string): T => section.find((d) => d.name === name)!;
    expect(named(fixture.leasedCalls, "doc-example").packet).toBe(
      "6005000000" + "4a18" + "0807" + "0800" + "4a0d" + "880b490a02" + "0008000000040000" + "8803480802",
    );
    expect(named(fixture.leasedCalls, "inline-argument").packet).toMatch(/00$/);
    expect(named(fixture.leasedReplies, "doc-example").packet).toBe(
      "a305000000" + "4a12" + "880b490a02" + "0010000000040000" + "8803480801",
    );
    const read = named(fixture.leaseReads, "doc-float32-whole") as Extract<TensorFixture["leaseReads"][number], { kind: "read" }>;
    expect(read.request).toBe("6709000000" + "4a0c" + "0801" + "880448080000" + "c8020203");
    expect(read.reply).toMatch(/^a0090000004a2708008823490a020200000003000000/);
    // The reply of a lease read is that of a property read at age 0.
    expect(read.reply!.slice(10)).toBe(named(fixture.regionReads, "float32-whole").reply);
    const chunk = named(fixture.leaseReads, "doc-first-chunk") as Extract<TensorFixture["leaseReads"][number], { kind: "read" }>;
    expect(chunk.request).toBe("6709000000" + "4a0f" + "0801" + "880448080000" + "c805850001" + "0004");
    const release = named(fixture.leaseReads, "doc-released-by-the-holder") as { packet: string };
    expect(release.packet).toBe("2c4a06880348080100");
    const timeout = named(fixture.leaseReads, "doc-ended-by-the-owner") as { packet: string };
    expect(timeout.packet).toBe("2c4a0788034808010825");
  });

  it("names its record types as this library registers them", () => {
    const records = [...fixture.leasedCalls, ...fixture.leasedReplies].flatMap((d) => d.records);
    expect(records.length).toBeGreaterThan(0);
    for (const record of records) {
      const Class = LEASE_RECORDS.get(record.typeDefId)!;
      expect(Class.name).toBe(record.name);
      const typeDef = leaseTypeDef(Class);
      expect(String(typeDef.id)).toBe(record.typeDefId);
      expect(
        typeDef.template.properties.map((property) => ({ name: property.name, type: hex(property.valueType!.compose()) })),
      ).toEqual(record.fields);
    }
  });

  describe("leased calls", () => {
    it.each(fixture.leasedCalls)("$name", async (entry) => {
      const request = EpPacketRequest[entry.request];
      const senderParity = entry.opened ? 0 : 1;
      const args =
        entry.form === "list"
          ? entry.arguments.map(({ value }) => leaseArgument(value))
          : new Map(entry.arguments.map(({ index, value }) => [index, leaseArgument(value)]));
      const composed = composeCallRequest(callTarget(entry), args, { warehouse: leaseWarehouse, senderParity });
      expect(hex(EpPacket.composeRequest(request, entry.callbackId, composed.value))).toBe(entry.packet);
      expect(composed.leases).toEqual(entry.leases);

      const data = bytes(entry.packet);
      expectPacket(data, EpPacketMethod.Request, request, entry.callbackId);
      const read = await readCallRequest(data, 5, callTargetCount(request), { senderParity, warehouse: leaseWarehouse });
      expect(read.form).toBe(entry.form);
      const readArgs =
        read.form === "list"
          ? (read.arguments as unknown[]).map((value, index) => ({ index, value: describeLease(value) }))
          : [...(read.arguments as Map<number, unknown>)].map(([index, value]) => ({ index, value: describeLease(value) }));
      expect(readArgs).toEqual(entry.arguments.map(({ index, value }) => ({ index, value: comparableLease(value) })));
      expect(read.leases.map(describeLeaseRef)).toEqual(entry.heads);
    });
  });

  describe("Leased replies", () => {
    it.each(fixture.leasedReplies)("$name", async (entry) => {
      const senderParity = entry.opened ? 0 : 1;
      const composed = composeLeasedReply(leaseArgument(entry.value), { warehouse: leaseWarehouse, senderParity });
      expect(hex(EpPacket.composeReply(EpPacketReply.Leased, entry.callbackId, composed.value))).toBe(entry.packet);
      expect(composed.leases).toEqual(entry.leases);

      const data = bytes(entry.packet);
      expectPacket(data, EpPacketMethod.Reply, EpPacketReply.Leased, entry.callbackId);
      const read = await readLeasedReply(data, 5, { senderParity, warehouse: leaseWarehouse });
      expect(describeLease(read.value)).toEqual(comparableLease(entry.value));
      expect(read.leases.map(describeLeaseRef)).toEqual(entry.heads);
    });
  });

  describe("QuantizedTensor under the handle API (fromLeased)", () => {
    const isQuantized = (value: LeaseValue): boolean =>
      "record" in value && isWellKnownTypeDefId(BigInt(value.record.typeDefId));
    // Every QuantizedTensor of the lease sections, as an argument and as a reply.
    const cases = [
      ...fixture.leasedCalls.flatMap((entry) =>
        entry.arguments.flatMap(({ index, value }) =>
          isQuantized(value) ? [{ name: `leasedCalls/${entry.name}`, entry, index }] : [],
        ),
      ),
      ...fixture.leasedReplies.flatMap((entry) =>
        isQuantized(entry.value) ? [{ name: `leasedReplies/${entry.name}`, entry, index: null }] : [],
      ),
    ];

    it("covers the record of the document under both lease positions, and a leased Scale", () => {
      const names = cases.map(({ name }) => name);
      expect(names).toContain("leasedCalls/quantized-values-leased");
      expect(names).toContain("leasedReplies/quantized-values-leased");
      for (const section of ["leasedCalls", "leasedReplies"])
        expect(
          cases.some(
            ({ name, entry }) => name.startsWith(section) && entry.heads.some((head) => head.member === 2) && entry.heads.some((head) => head.member === 3),
          ),
        ).toBe(true);
      for (const { entry } of cases) expect(entry.records).toEqual([]);
    });

    it.each(cases)("$name", async ({ entry, index }) => {
      // Decoded with no warehouse: the definition is built in.
      const data = bytes(entry.packet);
      const senderParity = entry.opened ? 0 : 1;
      const value =
        index === null
          ? (await readLeasedReply(data, 5, { senderParity })).value
          : ((await readCallRequest(data, 5, callTargetCount(EpPacketRequest[(entry as TensorFixture["leasedCalls"][number]).request]), { senderParity }))
              .arguments as unknown[])[index];
      expect(value).toBeInstanceOf(QuantizedTensor);
      const record = value as QuantizedTensor;

      // The handle API gives a handle in each field that was a head; each is served here from a
      // tensor of the head's element and shape, and counted as it loads.
      const served = new Map<string, Tensor>();
      let loads = 0;
      for (const field of ["Scale", "Values", "ZeroPoint"] as const) {
        const ref = record[field];
        if (!(ref instanceof LeaseRef)) continue;
        const element = ref.head.element;
        const content = new Uint8Array(ref.head.byteLength).map((_, i) => (i * 7 + 3) & 0xff);
        const tensor = Tensor.fromBytes(element, [...ref.head.shape], content);
        served.set(field, tensor);
        record[field] = {
          leaseId: ref.leaseId,
          head: ref.head,
          load: async () => {
            loads++;
            return tensor;
          },
        } as unknown as QuantizedTensor["Values"];
      }
      expect(served.size).toBe(entry.heads.length);
      // Validated against the heads' descriptors, before anything is loaded.
      expect(() => record.validate()).not.toThrow();
      expect(loads).toBe(0);

      const whole = await QuantizedTensor.fromLeased(record);
      expect(loads).toBe(served.size);
      expect(whole).toBeInstanceOf(QuantizedTensor);
      expect(whole).not.toBe(record);
      for (const field of ["Scale", "Values", "ZeroPoint"] as const) {
        if (served.has(field)) expect(whole[field]).toBe(served.get(field));
        else expect(whole[field]).toBe(record[field]);
        expect(whole[field] === null || whole[field] instanceof Tensor).toBe(true);
      }
      for (const field of ["Blocks", "Packing", "Width"] as const) expect(whole[field]).toBe(record[field]);
      expect(() => whole.validate()).not.toThrow();
    });
  });

  describe("lease reads and ends", () => {
    it.each(fixture.leaseReads)("$name", async (entry) => {
      if (entry.kind === "ended") {
        expect(hex(EpPacket.composeNotification(EpPacketNotification.LeaseEnded, composeLeaseEnded(entry.leases, entry.code)))).toBe(
          entry.packet,
        );
        const data = bytes(entry.packet);
        expectPacket(data, EpPacketMethod.Notification, EpPacketNotification.LeaseEnded, 0);
        expect(await readLeaseEnded(data, 1)).toEqual({ leases: entry.leases, code: entry.code });
        return;
      }

      const request = composeLeaseRegionRequest(entry.leaseId, entry.offset, entry.size);
      expect(hex(EpPacket.composeRequest(EpPacketRequest.GetLeaseRegion, entry.callbackId, request))).toBe(entry.request);
      const data = bytes(entry.request);
      expectPacket(data, EpPacketMethod.Request, EpPacketRequest.GetLeaseRegion, entry.callbackId);
      expect(await readLeaseRegionRequest(data, 5)).toEqual({ leaseId: entry.leaseId, offset: entry.offset, size: entry.size });
      if (entry.reply === null) return;

      const element = ELEMENT_OF[entry.dtype];
      // A lease of a ragged value serves regions of its values tensor.
      const region = (
        entry.offsets ? raggedOf({ ...entry, offsets: entry.offsets, data: entry.whole! }) : tensorOf(element, entry.shape, entry.whole!)
      ).copyRegion(entry.offset, entry.size);
      expect(hex(EpPacket.composeReply(EpPacketReply.Completed, entry.callbackId, composeRegionReply(0, region)))).toBe(
        entry.reply,
      );
      const answered = readRegionReply(parse(bytes(entry.reply), 5));
      expect(answered.age).toBe(0n);
      expectTensor(answered.value, { element, shape: entry.size, dataHex: entry.region! });
    });
  });

  describe("lease choices", () => {
    it.each(fixture.leaseChoices)("$name", (entry) => {
      if (entry.offsetBytes) {
        // Ragged items: sized by their content length; sender rule 6 (docs/tensor-ragged.md, "Leases").
        expect(planLeases(entry.byteLengths, entry.offsetBytes, entry.limits)).toEqual({
          leased: entry.leased,
          refused: entry.refused ?? false,
        });
        return;
      }
      expect(chooseLeases(entry.byteLengths, entry.limits)).toEqual(entry.leased);
      expect(planLeases(entry.byteLengths, null, entry.limits)).toEqual({ leased: entry.leased, refused: false });
    });
  });

  describe("lease rejects", () => {
    // Where the fixture leaves the text to each library, this one's own refusal is pinned, so a
    // parse that breaks for another reason is not taken for the refusal: a head is a descriptor
    // with no content, which no reader outside positions 5 to 8 accepts.
    const headWithoutContent = /requires \d+ content bytes; none follow the descriptor\./;
    // Where this library refuses a vector with a message of its own; none does today. A tuple
    // element that continues the type of the one before it is read as such, so a continuation
    // without content is a tensor without its elements, never a head.
    const ownRefusals: Record<string, RegExp> = {};

    it.each(fixture.leaseRejects)("$name", async (entry) => {
      const data = bytes(entry.packet);
      const senderParity = entry.opened ? 0 : 1;
      const answers = entry.answers === null ? null : EpPacketRequest[entry.answers as keyof typeof EpPacketRequest];
      if (entry.message === "Leased" && entry.error === null && answers !== null && !isLeasedAnswerable(answers)) {
        // The value reads; what is refused is the reply itself, which answers no call.
        await expect(readLeasedReply(data, 5, { senderParity, warehouse: leaseWarehouse })).resolves.toBeDefined();
        expect(isLeasedAnswerable(answers)).toBe(false);
        return;
      }
      const refusal = async (): Promise<unknown> => {
        if (entry.message in EpPacketRequest)
          return readCallRequest(data, 5, callTargetCount(EpPacketRequest[entry.message as keyof typeof EpPacketRequest]), {
            senderParity,
            warehouse: leaseWarehouse,
          });
        if (entry.message === "Leased") return readLeasedReply(data, 5, { senderParity, warehouse: leaseWarehouse });
        return parseAsync(data, entry.message === "EventOccurred" ? 1 : 5, leaseWarehouse, undefined, null);
      };
      await expect(refusal()).rejects.toThrow(entry.error ?? ownRefusals[entry.name] ?? headWithoutContent);
    });
  });

  describe("lease scripts (their packets; the outcome is the connection's)", () => {
    it.each(fixture.leaseScripts)("$name", async (entry) => {
      for (const step of entry.steps) {
        const data = bytes(step.packet);
        const packet = new EpPacket();
        expect(packet.parse(data, 0, data.length)).toBe(data.length);
        if (packet.method === EpPacketMethod.Request && packet.action === EpPacketRequest.GetLeaseRegion)
          await readLeaseRegionRequest(data, 5);
        else if (packet.method === EpPacketMethod.Notification) await readLeaseEnded(data, 1);
        else if (packet.method === EpPacketMethod.Request)
          await readCallRequest(data, 5, 2, { senderParity: step.from === "self" ? (entry.opened ? 0 : 1) : entry.opened ? 1 : 0 });
      }
      const outcome = entry.expect;
      if (outcome.kind === "error" && outcome.code === ExceptionCode.LeaseNotFound) {
        const read = await readLeaseRegionRequest(bytes(entry.steps.at(-1)!.packet), 5);
        expect(outcome.message).toBe(LeaseErrors.leaseNotFound(read.leaseId));
      }
      if (outcome.kind === "reply") expectPacket(bytes(outcome.packet), EpPacketMethod.Reply, EpPacketReply.Completed, undefined);
    });
  });

  // ---- deadlines (docs/call-deadline.md) ----------------------------------------------

  it("covers every required case of deadlines", () => {
    for (const request of ["InvokeFunction", "StaticCall", "ProcedureCall"])
      expect(
        fixture.callDeadlines.filter((d) => d.request === request && d.composed && d.leases.length === 0).map((d) => d.deadline),
      ).toEqual([0, 250, 70_000, 2_147_483_647]);
    expect(fixture.callDeadlines.some((d) => d.error === null && d.deadline === null)).toBe(true);
    expect(fixture.callDeadlines.filter((d) => d.error !== null).map((d) => d.name)).toEqual([
      "negative",
      "above-the-bound",
      "string",
      "boolean",
      "float",
    ]);
    expect(LeaseErrors.deadlineExceeded(250)).toBe("The deadline of 250 ms passed.");
    expect(ExceptionCode.DeadlineExceeded).toBe(50);
  });

  describe("stream items", () => {
    const itemOf = (value: StreamItemValue): unknown => {
      if ("null" in value) return null;
      if ("uint8" in value) return u8(value.uint8);
      if ("list" in value) return value.list.map(itemOf);
      return leaseArgument(value);
    };
    const describeItem = (value: unknown): unknown => {
      if (value === null) return { null: true };
      if (typeof value === "number") return { uint8: value };
      if (Array.isArray(value)) return { list: value.map(describeItem) };
      return describeLease(value);
    };
    const tduOf = (packet: string): EpPacket["tdu"] => {
      const parsed = new EpPacket();
      const data = bytes(packet);
      expect(parsed.parse(data, 0, data.length)).toBe(data.length);
      return parsed.tdu;
    };

    const names = (entries: ReadonlyArray<{ name: string }>): string[] => entries.map((entry) => entry.name);

    it("are the cases of the document", () => {
      expect(names(fixture.streamItems)).toEqual([
        "null", "integer", "text", "text-of-300", "empty-list", "list", "tensor", "record", "two-items-after-the-value",
      ]);
      expect(names(fixture.streamItemRejects)).toEqual(["no-value", "bare-text", "bare-null", "bare-typed-list", "empty-list"]);
      expect(names(fixture.pulls)).toEqual(["one-byte", "two-bytes", "four-bytes", "largest", "as-int64", "an-item-after-the-id"]);
      expect(names(fixture.pullRejects)).toEqual(["bare-id", "empty-list", "text-first", "float-first", "negative-first"]);
      expect(fixture.streamItems.find((entry) => entry.name === "text")!.packet).toBe("a905000000" + "4a07490548656c6c6f");
    });

    it.each(fixture.streamItems)("$name", async (entry) => {
      const composed = hex(
        EpPacket.composeReply(EpPacketReply.Chunk, entry.callbackId, composeStreamItem(itemOf(entry.value), leaseWarehouse)),
      );
      if (entry.composed) expect(composed).toBe(entry.packet);
      else expect(composed).not.toBe(entry.packet);

      expectPacket(bytes(entry.packet), EpPacketMethod.Reply, EpPacketReply.Chunk, entry.callbackId);
      const item = readStreamItem(tduOf(entry.packet));
      expect(describeItem(parse(item.data, item.tduOffset, leaseWarehouse))).toEqual(entry.value);
      expect(describeItem((await parseAsync(item.data, item.tduOffset, leaseWarehouse, undefined, null)).value)).toEqual(entry.value);
    });

    it.each(fixture.streamItemRejects)("refuses $name", (entry) => {
      expectPacket(bytes(entry.packet), EpPacketMethod.Reply, EpPacketReply.Chunk, entry.callbackId);
      expect(entry.message).toBe(StreamErrors.item);
      expect(() => readStreamItem(tduOf(entry.packet))).toThrow(new CallValueError(entry.message));
    });

    it.each(fixture.pulls)("pull $name", (entry) => {
      const composed = hex(
        EpPacket.composeRequest(EpPacketRequest.PullStream, entry.callbackId, composePullStream(entry.execution)),
      );
      if (entry.composed) expect(composed).toBe(entry.packet);
      else expect(composed).not.toBe(entry.packet);
      expectPacket(bytes(entry.packet), EpPacketMethod.Request, EpPacketRequest.PullStream, entry.callbackId);
      expect(readPullStream(tduOf(entry.packet))).toBe(entry.execution);
    });

    it.each(fixture.pullRejects)("refuses the pull $name", (entry) => {
      expectPacket(bytes(entry.packet), EpPacketMethod.Request, EpPacketRequest.PullStream, entry.callbackId);
      expect(entry.message).toBe(StreamErrors.pull);
      expect(() => readPullStream(tduOf(entry.packet))).toThrow(new CallValueError(entry.message));
    });
  });

  describe("call deadlines", () => {
    it.each(fixture.callDeadlines)("$name", async (entry) => {
      const request = EpPacketRequest[entry.request];
      const data = bytes(entry.packet);
      expectPacket(data, EpPacketMethod.Request, request, entry.callbackId);
      const read = (): ReturnType<typeof readCallRequest> =>
        readCallRequest(data, 5, callTargetCount(request), { senderParity: 0, warehouse: leaseWarehouse });

      if (entry.error !== null) {
        await expect(read()).rejects.toThrow(new CallValueError(entry.error));
        return;
      }
      const result = await read();
      expect(result.deadline).toBe(entry.deadline);
      expect(result.leases.map((lease) => lease.leaseId)).toEqual(entry.leases);

      if (entry.composed) {
        const composed = composeCallRequest(
          callTarget(entry),
          entry.arguments.map(({ value }) => leaseArgument(value)),
          { warehouse: leaseWarehouse, senderParity: 0, deadline: entry.deadline },
        );
        expect(hex(EpPacket.composeRequest(request, entry.callbackId, composed.value))).toBe(entry.packet);
      }
    });
  });

  // ---- quantized tensors (docs/tensor-quantized.md) ----------------------------------

  describe("well-known definitions", () => {
    const builtIn = wellKnownTypeDefById(QUANTIZED_TENSOR_TYPEDEF_ID)!;

    it.each(fixture.wellKnown)("$name", (entry) => {
      switch (entry.kind) {
        case "definition": {
          const definition = wellKnownTypeDefById(BigInt(entry.typeDefId))!;
          expect(definition).toBe(builtIn);
          expect(definition.name).toBe(entry.typeName);
          expect(
            definition.template.properties.map((property) => ({ name: property.name, type: hex(property.valueType!.compose()) })),
          ).toEqual(entry.fields);
          expect(hex(definition.info.canonical)).toBe(entry.canonical);
          expect(hex(definition.info.answer)).toBe(entry.answer);
          expect(String(definition.info.signature)).toBe(entry.signature);
          expect(String(signatureOf(definition.info.canonical))).toBe(entry.signature);
          expect(String(definition.signature)).toBe(entry.signature);
          // The answer decodes to the definition, under its id and with its signature.
          const answer = parse(definition.info.answer) as { id: bigint; name: string; signature: bigint };
          expect(String(answer.id)).toBe(entry.typeDefId);
          expect(answer.name).toBe(entry.typeName);
          expect(String(answer.signature)).toBe(entry.signature);
          break;
        }
        case "reference": {
          const declared = entry.nullable ? t.nullable(t.quantizedTensor) : t.quantizedTensor;
          expect(hex(declared.compose())).toBe(entry.hex);
          // A connection does not make it RemoteType: the id means the same to the receiver.
          expect(hex(declared.compose({}))).toBe(entry.hex);
          const read = Tru.parseSync(bytes(entry.hex), 0);
          expect(read.size).toBe(9);
          expect(read.value).toBeInstanceOf(TruTypeDef);
          expect((read.value as TruTypeDef).typeDef).toBe(builtIn);
          expect(String((read.value as TruTypeDef).typeDef.id)).toBe(entry.typeDefId);
          expect(read.value.nullable).toBe(entry.nullable);
          break;
        }
        case "signatureReference":
          expect(hex(composeForSignature(() => t.quantizedTensor.compose()))).toBe(entry.hex);
          expect(entry.hex).toBe("46" + hex(DC.uint64ToBytes(name64("Esiur.QuantizedTensor"))));
          break;
        case "reject":
          expect(() => Tru.parseSync(bytes(entry.hex), 0)).toThrow(entry.message);
          break;
      }
    });
  });

  describe("quantized records", () => {
    it.each(fixture.quantized)("$name", (entry) => {
      expect(hex(compose(quantizedRecord(entry.fields)))).toBe(entry.hex);
      const read = parse(bytes(entry.hex));
      expect(describeQuantized(read)).toEqual(entry.fields);
      const record = read as QuantizedTensor;
      expect(() => record.validate()).not.toThrow();
      if (entry.dequantized === null) {
        expect(() => record.dequantize()).toThrow(entry.refusal!);
      } else {
        const real = record.dequantize();
        expect(real.element).toBe(TruIdentifier.Float32);
        expect({ shape: [...real.shape], data: hex(real.toBytes()) }).toEqual(entry.dequantized);
      }
    });
  });

  describe("quantized accepts", () => {
    it.each(fixture.quantizedAccepts)("$name", (entry) => {
      const declared = Tru.parseSync(bytes(entry.declared), 0).value as TruTypeDef;
      expect(declared.typeDef).toBe(wellKnownTypeDefById(QUANTIZED_TENSOR_TYPEDEF_ID));
      const value = parse(bytes(entry.value));
      if (value === null) expect(declared.nullable).toBe(true);
      else expect(value).toBeInstanceOf(QuantizedTensor);
      expect(castToDeclared(declared, value, () => entry.name)).toBe(value);
    });
  });

  describe("quantized rejects", () => {
    it.each(fixture.quantizedRejects)("$name", (entry) => {
      switch (entry.kind) {
        case "record": {
          // The composer and the parser never validate: the record travels and decodes.
          expect(hex(compose(quantizedRecord(entry.fields)))).toBe(entry.hex);
          const read = parse(bytes(entry.hex)) as QuantizedTensor;
          expect(describeQuantized(read)).toEqual(entry.fields);
          expect(() => read.validate()).toThrow(entry.message);
          // So does every helper, which validates first.
          expect(() => read.dequantize()).toThrow(entry.message);
          expect(entry.outcomes.argument.code).toBe(ExceptionCode.RuntimeException);
          expect(entry.outcomes.reply.code).toBe(ExceptionCode.RuntimeException);
          break;
        }
        case "nested": {
          // The record inside another value: this library composes the bytes, and reads them back.
          const record = quantizedRecord(entry.fields);
          const outer = new LeasedOuter();
          outer.inner = record;
          outer.step = "x";
          const value = {
            list: [record],
            map: new Map<unknown, unknown>([["k", record]]),
            tuple: typedTuple([t.string, t.quantizedTensor], ["a", record]),
            record: outer,
          }[entry.container];
          expect(entry.records.map((type) => type.name)).toEqual(entry.container === "record" ? ["LeasedOuter"] : []);
          expect(hex(compose(value, leaseWarehouse))).toBe(entry.hex);

          const decodedBefore = wellKnownRecordsDecoded();
          const read = parse(bytes(entry.hex), 0, leaseWarehouse);
          // The parser's note, which is what makes a receiver walk the value.
          expect(wellKnownRecordsDecoded()).toBe(decodedBefore + 1);
          const inner = {
            list: () => (read as unknown[])[0],
            map: () => (read as Map<unknown, unknown>).get("k"),
            tuple: () => (read as unknown[])[1],
            record: () => (read as LeasedOuter).inner,
          }[entry.container]();
          expect(describeQuantized(inner)).toEqual(entry.fields);

          // A sender checks the top level only; a receiver every record in the value.
          expect(entry.outcomes.send).toBe("notChecked");
          expect(() => validateQuantizedValue(value)).not.toThrow();
          expect(() => validateQuantizedDeep(read)).toThrow(entry.message);
          expect(() => validateQuantizedReceived(read, true)).toThrow(entry.message);
          expect(entry.outcomes.argument.code).toBe(ExceptionCode.RuntimeException);
          expect(entry.outcomes.reply.code).toBe(ExceptionCode.RuntimeException);
          expect(entry.outcomes.streamItem.code).toBe(ExceptionCode.RuntimeException);
          break;
        }
        case "reference":
          expect(() => Tru.parseSync(bytes(entry.hex), 0)).toThrow(entry.message);
          break;
      }
    });

    it("has a record for every message of the rules", () => {
      const messages = fixture.quantizedRejects.flatMap((entry) => (entry.kind === "record" ? [entry.message] : []));
      for (const pattern of [
        /^QuantizedTensor `Values` must be a tensor of a quantized element type, not Float32\.$/,
        /^QuantizedTensor `Values` must be a tensor of a quantized element type, not Null\.$/,
        // docs/tensor-ragged.md, "Inside other values": a ragged Values is named by its descriptor.
        /^QuantizedTensor `Values` must be a tensor of a quantized element type, not Ragged<Int8>\[2,~\]\.$/,
        /^QuantizedTensor `Values` with packing Int4 must be a tensor of UInt8 of rank 1 or more, not /,
        /^QuantizedTensor `Values` with packing Int4 and width \d+ must have \d+ in its last dimension, not \d+\.$/,
        /^QuantizedTensor `Width` must be 0 without a packing, not \d+\.$/,
        /^QuantizedTensor `Scale` must not be null\.$/,
        /^QuantizedTensor `Scale` must be a tensor of Float16, BFloat16, Float32 or Float64, not Tensor<Int8>\[2\]\.$/,
        /^QuantizedTensor `Scale` must be a tensor of Float16, BFloat16, Float32 or Float64, not Ragged<Float32>\[2,~\]\.$/,
        /^QuantizedTensor `Blocks` has 3 items and the values have rank 2\.$/,
        /^QuantizedTensor `Blocks` has 0 items and the values have rank 2\.$/,
        /^QuantizedTensor `Scale` is Tensor<Float32>\[4,1\]; blocks \[1,4\] of \[4,6\] need \[4,2\]\.$/,
        /^QuantizedTensor `Scale` is Tensor<Float64>\[4,2\]; blocks \[2,3\] of \[4,6\] need \[2,2\]\.$/,
        /^QuantizedTensor `Scale` is Tensor<Float32>\[3\]; blocks null of \[3\] need \[\]\.$/,
        /^QuantizedTensor `Scale` is Tensor<Float32>\[2\]; blocks \[0,0\] of \[2,3\] need \[\]\.$/,
        /^QuantizedTensor `ZeroPoint` must be null or a tensor of \w+ with shape \[[\d,]*\]\.$/,
        /^QuantizedTensor `ZeroPoint` must be null with packing Float4E2M1\.$/,
        /^QuantizedTensor `Values` with packing 9 must be a tensor of UInt8 of rank 1 or more, not /,
        /^QuantizedTensor `Width` 0 with packing 9 needs 0 in the last dimension of `Values`, not \d+\.$/,
      ])
        expect(messages.some((message) => pattern.test(message)), String(pattern)).toBe(true);
      expect(fixture.quantizedRejects.flatMap((entry) => (entry.kind === "nested" ? [entry.container] : []))).toEqual([
        "list",
        "map",
        "tuple",
        "record",
      ]);
      expect(fixture.quantizedRejects.some((entry) => entry.kind === "reference" && entry.hex === "4602ffffffffffffff")).toBe(true);
    });
  });

  describe("quantized fields (rule 0)", () => {
    const NOT_FORWARDED_AS_RECEIVED = ["blocks-int32-list-negative", "blocks-uint64-list-2pow32", "values-uint8"];

    // The outcomes at the member boundary of a record refused by rule 0 are those of quantizedRejects.
    const outcomes = fixture.quantizedRejects.flatMap((entry) => (entry.kind === "record" ? [entry.outcomes] : []))[0];

    it.each(fixture.quantizedFields)("$name", (entry) => {
      // The parser never validates and keeps each field as the wire gave it.
      const read = parse(bytes(entry.hex)) as QuantizedTensor;
      expect(read).toBeInstanceOf(QuantizedTensor);
      if (entry.message !== null) {
        expect(() => read.validate()).toThrow(entry.message);
        expect(() => read.dequantize()).toThrow(entry.message);
        expect(entry.dequantized).toBeNull();
        // Composed again, as a relay forwards it, the record is written as it was received.
        // Where this library cannot (a list of integers out of range, a number in a `Dynamic`
        // field, which keeps no width), what it forwards is refused the same.
        const forwarded = compose(read);
        if (hex(forwarded) !== entry.hex) {
          expect(NOT_FORWARDED_AS_RECEIVED).toContain(entry.name);
          expect(() => (parse(forwarded) as QuantizedTensor).validate()).toThrow(entry.message);
        }
        expect(outcomes.argument.code).toBe(ExceptionCode.RuntimeException);
        expect(outcomes.reply.code).toBe(ExceptionCode.RuntimeException);
      } else {
        expect(() => read.validate()).not.toThrow();
        const real = read.dequantize();
        expect(real.element).toBe(TruIdentifier.Float32);
        expect({ shape: [...real.shape], data: hex(real.toBytes()) }).toEqual(entry.dequantized);
        // The same record with the declared types: one of the quantized entries.
        const twin = fixture.quantized.find((candidate) => candidate.hex === hex(compose(read)));
        expect(twin, "a quantized entry with the declared types").toBeDefined();
        expect(twin!.dequantized).toEqual(entry.dequantized);
      }
    });

    it("has the entries of the document", () => {
      expect(fixture.quantizedFields.map((entry) => entry.name)).toEqual([
        "packing-uint16-300",
        "width-uint64-2pow32",
        "width-int8-minus-1",
        "packing-null",
        "width-null",
        "packing-float32",
        "packing-float32-300",
        "packing-float64-fraction",
        "width-float64",
        "packing-decimal",
        "packing-bool",
        "width-bool",
        "width-string",
        "packing-and-width",
        "width-and-blocks",
        "blocks-float32-list",
        "blocks-list",
        "blocks-uint8",
        "blocks-string",
        "blocks-int32-list-negative",
        "blocks-uint64-list-2pow32",
        "values-uint8",
        "scale-string",
        "width-uint16",
        "packing-int64-width-uint64",
        "blocks-typed",
        "blocks-uint8-list",
        "blocks-int32-list",
        "blocks-uint64-list",
      ]);
      for (const entry of fixture.quantizedFields)
        expect(Object.keys(entry)).toEqual(["name", "hex", "message", "dequantized"]);
      // The messages of rule 0, and the ones with no tail of rules 1 and 3: the same in every library.
      const messages = new Set(fixture.quantizedFields.flatMap((entry) => (entry.message === null ? [] : [entry.message])));
      expect([...messages].sort()).toEqual(
        [
          "QuantizedTensor `Packing` must be an integer from 0 to 255, not 300.",
          "QuantizedTensor `Packing` must be an integer from 0 to 255.",
          "QuantizedTensor `Width` must be an integer from 0 to 4294967295, not 4294967296.",
          "QuantizedTensor `Width` must be an integer from 0 to 4294967295, not -1.",
          "QuantizedTensor `Width` must be an integer from 0 to 4294967295.",
          "QuantizedTensor `Blocks` must be null or a list of integers from 0 to 4294967295.",
          "QuantizedTensor `Values` must be a tensor of a quantized element type.",
          "QuantizedTensor `Scale` must be a tensor of Float16, BFloat16, Float32 or Float64.",
        ].sort(),
      );
      // A float is never named, whatever its value.
      expect(fixture.quantizedFields.find((entry) => entry.name === "packing-float32-300")!.message).toBe(
        "QuantizedTensor `Packing` must be an integer from 0 to 255.",
      );
    });
  });
});
