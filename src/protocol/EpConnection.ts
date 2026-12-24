import { AsyncReply } from "../core/AsyncReply.js";
import { AsyncStreamReply } from "../core/AsyncStreamReply.js";
import { AsyncException } from "../core/AsyncException.js";
import { ErrorType } from "../core/ErrorType.js";
import { ExceptionCode } from "../core/ExceptionCode.js";
import { ProgressType } from "../core/ProgressType.js";
import { NetworkConnection } from "../net/NetworkConnection.js";
import type { NetworkBuffer } from "../net/NetworkBuffer.js";
import { EpPacket } from "../net/packets/EpPacket.js";
import { EpPacketMethod } from "../net/packets/EpPacketMethod.js";
import { EpPacketRequest } from "../net/packets/EpPacketRequest.js";
import { EpPacketReply } from "../net/packets/EpPacketReply.js";
import { EpPacketNotification } from "../net/packets/EpPacketNotification.js";
import type { PlainTdu } from "../data/PlainTdu.js";
import {
  compose,
  parse,
  parseAsync,
  parseNotificationAsync,
  parseStateAsync,
  parseSyncTdu,
} from "../data/Codec.js";
import { TduIdentifier } from "../data/TduIdentifier.js";
import { TduClass } from "../data/TduClass.js";
import { ParsedTdu } from "../data/ParsedTdu.js";
import { ParserLimitException, RemoteParserLimitException, maximumPacketSize } from "../data/ParserGuard.js";
import { TypeDefKind, type ITypeDef } from "../data/types/ITypeDef.js";
import { StreamMode } from "../data/types/StreamMode.js";
import { Tru, TruComposite, TruRagged, TruTensor, TruTypeDef, type RemoteTypeDefResolver } from "../data/Tru.js";
import { TruIdentifier } from "../data/TruIdentifier.js";
import { getUint32, getUint64, merge, uint32ToBytes } from "../data/DC.js";
import { Endian } from "../data/Endian.js";
import { typedList, typedMap } from "../data/descriptors.js";
import { t } from "../data/descriptors.js";
import { u8, u16, u32, u64 } from "../data/widths.js";
import { Uuid } from "../data/Uuid.js";
import { ResourceId } from "../data/ResourceId.js";
import { WSocket } from "../net/sockets/WSocket.js";
import { HttpPollSocket } from "../net/sockets/HttpPollSocket.js";
import { parseIpAddress } from "../net/ipAddress.js";
import type { ISocket } from "../net/sockets/ISocket.js";
import { EpAuthPacket } from "../net/packets/EpAuthPacket.js";
import { EpAuthPacketCommand } from "../net/packets/EpAuthPacketCommand.js";
import { EpAuthPacketMethod } from "../net/packets/EpAuthPacketMethod.js";
import {
  EpAuthPacketHeader,
  EP_PROTOCOL_VERSION,
  EP_PROTOCOL_VERSION_UNSTATED,
  EP_LOCAL_FEATURES,
  EpFeature,
  readFeatures,
} from "../net/packets/EpAuthPacketHeader.js";
import { AuthenticationMode } from "../security/AuthenticationMode.js";
import { EncryptionMode } from "../security/EncryptionMode.js";
import { AuthenticationDirection } from "../security/AuthenticationDirection.js";
import { AuthenticationMaterialType } from "../security/AuthenticationMaterialType.js";
import { AuthenticationResult } from "../security/AuthenticationResult.js";
import { AuthenticationRuling } from "../security/AuthenticationRuling.js";
import type { AuthenticationSession } from "../security/AuthenticationSession.js";
import {
  AuthenticationKeyRotationRuling,
  isKeyRotationHandler,
  type AuthenticationKeyRotationResult,
  type IAuthenticationHandler,
} from "../security/IAuthenticationHandler.js";
import type { IAuthenticationProvider } from "../security/IAuthenticationProvider.js";
import type { IEncryptionProvider } from "../security/cryptography/IEncryptionProvider.js";
import type { ISymetricCipher } from "../security/cryptography/ISymetricCipher.js";
import type { EncryptionContext } from "../security/cryptography/EncryptionContext.js";
import { randomBytes } from "../security/random.js";
import { SessionToken } from "../security/providers/sessionTokens/SessionToken.js";
import {
  SESSION_TOKEN_PROTOCOL,
  SessionTokenCredentialProvider,
} from "../security/providers/sessionTokens/SessionTokenCredentialProvider.js";
import {
  decodeSessionTokenId,
  deriveSessionTokenSecret,
} from "../security/providers/sessionTokens/SessionTokenDerivation.js";
import { ResourceManagerContext } from "../security/management/ResourceManagerContext.js";
import { ActionType } from "../security/permissions/ActionType.js";
import type { IResourceManager } from "../security/management/IResourceManager.js";
import { Ruling } from "../security/permissions/Ruling.js";
import type { Warehouse } from "../resource/Warehouse.js";
import {
  EncryptionConfiguration,
  ParserConfiguration,
  ResourceAttachmentConfiguration,
} from "../resource/WarehouseConfiguration.js";
import { TypeDef, type ArgumentTemplate, type MemberTemplate, type FunctionTemplate } from "../resource/template.js";
import type { IResource } from "../resource/IResource.js";
import { refusingUnheldResources } from "../resource/resources.js";
import {
  isDynamicRegionResource,
  isDynamicResource,
  type TensorRegionRead,
} from "../resource/IDynamicResource.js";
import { LocalTypeDef } from "../resource/typedef.js";
import { typeDefInfoFromTypeDef } from "../resource/typeDefInfoCompose.js";
import { ResourceCursor } from "../resource/ResourceCursor.js";
import {
  castArguments,
  castPropertyValue,
  castReturnValue,
  encodeArguments,
} from "../resource/declaredValues.js";
import {
  QuantizedTensorError,
  validateQuantizedArguments,
  validateQuantizedDeep,
  validateQuantizedReceived,
  validateQuantizedValue,
} from "../resource/QuantizedTensor.js";
import { receivedRecordType } from "../data/receivedRecords.js";
import { TensorDeclarationError, castToDeclared, declaredMember, isCastDeclaration } from "../data/TensorCast.js";
import { Tensor } from "../data/Tensor.js";
import { TensorHead } from "../data/TensorHead.js";
import { TensorSource } from "../data/TensorSource.js";
import { RaggedTensor, raggedOfHead, raggedRegionValueMessage } from "../data/RaggedTensor.js";
import { TensorChunks } from "../data/TensorChunks.js";
import {
  CallValueError,
  LeaseErrors,
  MAXIMUM_CALL_DEADLINE,
  callTargetCount,
  planLeases,
  composeCallRequest,
  composeLeasedReply,
  isLeasedAnswerable,
  leaseParity,
  readCallRequest,
  readLeasedReply,
  readRegionRequestTail,
  regionRequestTail,
  type CallRequestRead,
  type LeaseParity,
  type LeasedReplyRead,
} from "../data/Leases.js";
import { LeaseRef } from "../data/LeaseRef.js";
import { composePullStream, composeStreamItem, readPullStream, readStreamItem } from "../data/StreamItems.js";
import {
  ConnectionLeases,
  LeaseCopies,
  TensorLease,
  leaseCopiesOf,
  type LeaseAdmission,
  type LeaseHost,
  type LeaseOwnership,
} from "./EpConnectionLeases.js";
import { KeepAlive, type KeepAliveHost } from "./EpKeepAlive.js";
import { leasePositions, replaceLeaseRefs, type LeaseSlot } from "./EpCallLeases.js";
import { TensorRegion, readRegionOffset } from "../data/TensorRegion.js";
import type { Instance, PropertyModificationInfo, PropertyState } from "../resource/Instance.js";
import { SharedPropertyPacket, sharedModification } from "./SharedPropertyPacket.js";
import {
  ResourceJournalEntryKind,
  type ResourceJournalEntry,
  type ResourceJournalPage,
  type ResourceJournalQuery,
} from "../resource/ResourceJournal.js";
import {
  EpResource,
  type EpResourceConstructor,
  type EpResourceOptions,
  type RemotePropertyValue,
} from "./EpResource.js";
import { ResourceRestore, RestoreWindow } from "./ResourceRestore.js";
import { RemoteTypeDef } from "./RemoteTypeDef.js";
import {
  TypeDefCacheEntry,
  readTypeDefSyncInfo,
  type TypeDefLayout,
  type TypeDefSyncInfo,
} from "./TypeDefSync.js";
import { toIndexedMap } from "../data/IndexedStructureCodec.js";
import { IndexedStructure } from "../data/IndexedStructure.js";
import type { TypeDefInfo } from "../data/types/TypeDefInfo.js";
import { computeTypeDefSignature, localTypeDefSignature } from "./typeDefSigning.js";
import {
  isWellKnownTypeDefId,
  wellKnownRecordsDecoded,
  wellKnownTypeDefById,
  wellKnownTypeDefByType,
} from "../data/wellKnown.js";
import { adaptContract, typeIdOfNextNode } from "./contractBinding.js";
import { TypedMap } from "../data/descriptors.js";
import { ServedDeadline, callCancelled, deadlineExceeded, monotonicNow, startDeadlineTimer } from "./CallDeadline.js";
import { RelayedInvocationContext, ServerInvocationContext, isIterableResult } from "./ServerInvocationContext.js";
import { parseEndpointUrl, type EndpointUrl } from "../net/endpointUrl.js";
import { normalizeEsiurEndpoint } from "./EpProtocol.js";
import { EventHandler } from "../core/EventHandler.js";
import {
  backoffDelay,
  resolveBackoff,
  type EpConnectionState,
  type EpConnectionStateChange,
  type EpReconnectBackoff,
  type EpReconnectFailure,
} from "./EpConnectionState.js";
import {
  disabledEpConnectionMetrics,
  EpConnectionMetricsCollector,
  type EpConnectionRuntimeMetricsSnapshot,
  type EpConnectionRuntimeState,
} from "./EpConnectionMetrics.js";

/** Handles an inbound request packet (server-side dispatch). */
export type RequestHandler = (
  connection: EpConnection,
  action: EpPacketRequest,
  callbackId: number,
  tdu: PlainTdu | null,
) => void;

/** Handles an inbound notification packet. */
export type NotificationHandler = (
  connection: EpConnection,
  action: EpPacketNotification,
  tdu: PlainTdu | null,
) => void | Promise<void>;

export interface EpConnectionOptions {
  /** Reconnect automatically after an unexpected client-side disconnect. */
  autoReconnect?: boolean;
  /** .NET-compatible alias for {@link autoReconnect}. */
  AutoReconnect?: boolean;
  /**
   * A fixed delay between reconnect attempts, in milliseconds: the behaviour before backoff.
   * Given without {@link reconnectBackoff}, it replaces the backoff.
   */
  reconnectInterval?: number;
  /** .NET-compatible alias for {@link reconnectInterval}. */
  ReconnectInterval?: number;
  /**
   * Exponential backoff with jitter between automatic reconnect attempts (the default), or
   * `false` for the fixed {@link reconnectInterval} (docs/connection-state.md).
   */
  reconnectBackoff?: EpReconnectBackoff | false;
  /**
   * Milliseconds between keep-alive requests to the node, 30,000 by default; 0 turns them off
   * (docs/connection-state.md, "Keep-alive"). Milliseconds, as every time here; .NET's
   * `KeepAliveInterval` is in seconds.
   */
  keepAliveInterval?: number;
  /** PascalCase alias for {@link keepAliveInterval}, also in milliseconds. */
  KeepAliveInterval?: number;
  /**
   * Milliseconds without anything from the node, after a keep-alive request, before the
   * connection counts as lost. Default 30,000.
   */
  keepAliveTime?: number;
  /** PascalCase alias for {@link keepAliveTime}, also in milliseconds. */
  KeepAliveTime?: number;
  /** Authentication mode requested by the initiator. Default `None`. */
  authenticationMode?: AuthenticationMode;
  /** .NET-compatible alias for {@link authenticationMode}. */
  AuthenticationMode?: AuthenticationMode;
  /** Authentication protocol name. Default `"password-sha3-v1"`. */
  authenticationProtocol?: string;
  /** .NET-compatible alias for {@link authenticationProtocol}. */
  AuthenticationProtocol?: string;
  /** Transport encryption mode requested by the initiator. Default `None`. */
  encryptionMode?: EncryptionMode;
  /**
   * Whether the node this connection is opened to may use this node's resources through it:
   * attach to them, query them, call them. Default false, so that connecting to a node hands it
   * nothing. See {@link EpConnection.serveRequests}.
   */
  serveRequests?: boolean;
  /** .NET-compatible alias for {@link encryptionMode}. */
  EncryptionMode?: EncryptionMode;
  /** Provider used to create the initiator authentication handler. */
  authenticationProvider?: IAuthenticationProvider;
  /** PascalCase alias for {@link authenticationProvider}. */
  AuthenticationProvider?: IAuthenticationProvider;
  /** Initiator identity for protocols that need one. */
  identity?: string;
  /** .NET-compatible alias for {@link identity}. */
  Identity?: string;
  /** Optional responder identity for protocols that need one. */
  responderIdentity?: string;
  /** PascalCase alias for {@link responderIdentity}. */
  ResponderIdentity?: string;
  /** Remote domain. Defaults to the WebSocket host. */
  domain?: string;
  /** .NET-compatible alias for {@link domain}. */
  Domain?: string;
  /**
   * Absolute `ws`/`wss` URL used verbatim as the socket transport, overriding
   * whatever host/port was parsed from the `Warehouse.get`/`connect` path.
   * Lets a resource path (e.g. `sys/counter`) and a WebSocket upgrade route
   * that doesn't match it (e.g. an ASP.NET Core host mounting Esiur at
   * `/esiur`) be specified independently — mirrors dotnet's
   * `EpConnectionContext.WebSocketUri`, which is used as-is, never
   * concatenated with the resource path.
   */
  webSocketUri?: string | URL;
  /** .NET-compatible alias for {@link webSocketUri}. */
  WebSocketUri?: string | URL;
  /** Maximum time for the authentication handshake in milliseconds. Default 30 seconds. */
  authenticationTimeoutMs?: number;
  /** .NET-compatible alias for {@link authenticationTimeoutMs}. */
  AuthenticationTimeoutMs?: number;
  /** See {@link EpConnection.maximumTensorSize}. Default 0: nothing loads by itself. */
  maximumTensorSize?: number;
  /** See {@link EpConnection.tensorChunkSize}. Default 1 MiB. */
  tensorChunkSize?: number;
  /** See {@link EpConnection.tensorFetchWindow}. Default 4. */
  tensorFetchWindow?: number;
  /** See {@link EpConnection.inlineTensorLimit}. Default 0: unset. */
  inlineTensorLimit?: number;
  /** See {@link EpConnection.maximumArgumentLoad}. Default 256 MiB. */
  maximumArgumentLoad?: number;
  /** See {@link EpConnection.maximumResultLoad}. Default 256 MiB. */
  maximumResultLoad?: number;
  /** See {@link EpConnection.maximumLeasedBytes}. Default 256 MiB. */
  maximumLeasedBytes?: number;
  /** See {@link EpConnection.maximumLeases}. Default 1024. */
  maximumLeases?: number;
  /** See {@link EpConnection.leaseIdleTimeout}. Default 60 seconds. */
  leaseIdleTimeout?: number;
  /** See {@link EpConnection.maximumPendingLeaseReads}. Default 64. */
  maximumPendingLeaseReads?: number;
  /**
   * See {@link EpConnection.leaseCopies}. Default `"results"`. The boolean of the first previews
   * is still taken: `true` is `"all"`, `false` is `"none"`.
   */
  leaseCopies?: LeaseCopies | boolean;
  /** See {@link EpConnection.leaseReadWindow}. Default 4. */
  leaseReadWindow?: number;
  /** See {@link EpConnection.leaseStallTimeout}. Default 30 seconds. */
  leaseStallTimeout?: number;
  /** See {@link EpConnection.reattachWithAges}. Default false. */
  reattachWithAges?: boolean;
}

/**
 * How a call is sent and how its result is given (docs/tensor-arguments.md, "Caller").
 */
export interface EpCallOptions {
  /**
   * The handle API: a `Leased` result resolves at once with a {@link TensorLease} in place of
   * each leased tensor, and nothing is read. Releasing the handles is the caller's job; the
   * node's idle timeout, and the garbage collector here, are the safety nets.
   */
  leased?: boolean;
  /** The declared return type the heads of a `Leased` result are checked against before any read. */
  returnType?: Tru;
  /** The name of the function, for the message of that check. */
  functionName?: string;
  /**
   * The milliseconds this call may take, loading a leased result and, for a stream, every item
   * included (docs/call-deadline.md). Then it fails here with `DeadlineExceeded`, whether or not
   * its function ran, and the node, which is told, does not run it any more or drops its result.
   * Unset for none; 0 fails the call at once. At most 2,147,483,647; a fraction is dropped.
   */
  deadline?: number;
  /**
   * Cancels the call (docs/call-deadline.md, "Cancel"). When it is aborted before the call is
   * answered, the call fails here at once with Management `Cancelled`, whatever the signal's
   * reason, its argument leases end as they do when a caller gives up, and the node is sent a
   * `TerminateExecution` for it, whose answer is not waited for. A signal that is already aborted
   * fails the call and sends nothing. A stream that has started is ended this way too.
   */
  signal?: AbortSignal;
  /**
   * @internal A relay: a handle of another connection is composed as a forwarding lease and
   * not loaded, and the result's handles are kept unloaded (docs/tensor-arguments.md, "Relay").
   */
  forward?: boolean;
  /** @internal The connection whose `maximumLeases` forwarding leases count against. */
  countAgainst?: EpConnection;
  /**
   * @internal Given the chunks of a call that is not a stream, in their order and before its
   * result: a relay passes them on.
   */
  onChunk?: (value: unknown) => void;
  /**
   * Progress of the call's leased arguments, as the node reads them (docs/file-transfer.md): the
   * bytes served so far and the bytes of every leased argument of the call. Served bytes are the
   * highest offset each lease was read to, so they never go back when the node reads a region
   * twice, and they reach the total only when the node read everything. Not called for a call
   * whose arguments all went inline.
   */
  onLeaseProgress?: (servedBytes: number, totalBytes: number) => void;
}

/** A call this side sent and has no ending reply to (docs/tensor-arguments.md, "Caller"). */
interface CallState {
  readonly action: EpPacketRequest;
  /** What the argument leases of the call belong to. */
  readonly call: object;
  readonly options: EpCallOptions;
  /** Handles of this session the call returns to their owner; not released until it ends. */
  pinned: TensorLease[];
  /** The deadline of the call, when it has one. */
  deadline: {
    /** When it passes, by `monotonicNow`. */
    readonly endsAt: number;
    /** What the request carries. */
    milliseconds: number;
    /** Whether the call waited for handles to load before it is composed. */
    waited: boolean;
    readonly stopTimer: () => void;
  } | null;
  /** Whether the request was sent: a call cancelled before it sends nothing. */
  sent: boolean;
}

/** What the node does at the end of a call it serves (docs/tensor-arguments.md, "Node"). */
/** What a call in progress is a call of: a function of a resource, or a static one of a type. */
interface CallTarget {
  readonly member: FunctionTemplate;
  readonly resource: IResource | null;
  readonly typeDef: ITypeDef | null;
}

interface ServedCall {
  /** A relay: handles are forwarded, and errors from upstream are passed on as they are. */
  readonly relay: boolean;
  /**
   * The lease session the call arrived on (`ConnectionLeases.sessionToken`), `null` for a call
   * with no lease: a call whose session ended is not answered, and its result is not leased.
   */
  readonly session: object | null;
  /** Ends the argument handles and the admission of the call, after its ending reply. */
  readonly end: () => void;
  /** The deadline of the call, which answers it when it passes. */
  readonly deadline: ServedDeadline | null;
  /** Set once a relayed chunk was answered with an error: the call has had its ending reply. */
  refused?: boolean;
}

const NO_SERVED_CALL: ServedCall = { relay: false, session: null, end: () => undefined, deadline: null };

/** Elements a tensor of this library holds at most (docs/tensor-arguments.md, "Caller", step 4). */
const MAXIMUM_TENSOR_ELEMENTS = 0x7fff_ffff;

/**
 * The SHA3 password protocol. A server accepts it only when its allowed list names it: use
 * `ppap-mlkem768-v1` for passwords instead.
 */
export const PASSWORD_SHA3_PROTOCOL = "password-sha3-v1";

/** The requests a node answers for the calls it makes itself, whatever it serves. */
function concernsOwnCalls(action: EpPacketRequest): boolean {
  return (
    action === EpPacketRequest.TypeDefIdsByNames ||
    action === EpPacketRequest.TypeDefById ||
    action === EpPacketRequest.LinkTypeDefs ||
    action === EpPacketRequest.SyncTypeDefs ||
    action === EpPacketRequest.PullStream ||
    action === EpPacketRequest.TerminateExecution ||
    action === EpPacketRequest.HaltExecution ||
    action === EpPacketRequest.ResumeExecution
  );
}

/** .NET-compatible connection context accepted by `Warehouse.get` and `EpConnection.connect`. */
export class EpConnectionContext implements EpConnectionOptions {
  AutoReconnect?: boolean;
  ReconnectInterval?: number;
  AuthenticationMode?: AuthenticationMode;
  AuthenticationProtocol?: string;
  AuthenticationProvider?: IAuthenticationProvider;
  EncryptionMode?: EncryptionMode;
  Identity?: string;
  ResponderIdentity?: string;
  Domain?: string;
  WebSocketUri?: string | URL;
  AuthenticationTimeoutMs?: number;

  constructor(options?: EpConnectionOptions) {
    if (options) Object.assign(this, options);
  }
}

export interface EpReconnectMetrics {
  connectMs: number;
  reattachMs: number;
  recoveryMs: number;
  restoredResources: number;
  failedResources: number;
}

export type EpResourceAttachTarget<T extends EpResource = EpResource> =
  | TypeDef
  | EpResourceConstructor<T>;

interface TypeDefFetchRequestInfo {
  reply: AsyncReply<RemoteTypeDef>;
  requestSequence: bigint[];
}

interface ResourceAttachRequestInfo {
  reply: AsyncReply;
  requestSequence: bigint[];
}

/**
 * IIP/Ep connection — request/reply correlation and packet dispatch
 * (the backbone of C# `EpConnection`/`EpConnectionProtocol`).
 *
 * This build implements the request/reply engine, SHA3 password-hash
 * authentication, resource operations, and reply decoding. Incoming
 * requests/notifications can still be surfaced via {@link onRequest}/
 * {@link onNotification} for custom protocol handlers.
 */
export class EpConnection extends NetworkConnection {
  /** Warehouse used to resolve types/resources during (de)serialization. */
  warehouse?: Warehouse;

  /** Invoked for inbound Request packets. */
  onRequest?: RequestHandler;
  /** Invoked for inbound Notification packets. */
  onNotification?: NotificationHandler;

  private readonly requests = new Map<number, AsyncReply>();
  /** The calls among {@link requests}, with their argument leases. */
  private readonly calls = new Map<number, CallState>();
  private runtimeMetrics?: EpConnectionMetricsCollector;
  private callbackCounter = 0;
  private readonly packet = new EpPacket();
  private readonly defaultResourceAttachmentConfiguration =
    new ResourceAttachmentConfiguration();
  private readonly defaultEncryptionConfiguration = new EncryptionConfiguration();
  private readonly defaultParserConfiguration = new ParserConfiguration();

  /** Remote resources attached through this connection (instance id → proxy state). */
  private readonly attachedResources = new Map<number, EpResource>();
  /** Placeholders registered before property decoding so reference cycles can close safely. */
  private readonly neededResources = new Map<number, EpResource>();
  /** Shared in-flight attaches prevent duplicate AttachResource requests for one id. */
  private readonly resourceAttachRequests = new Map<number, ResourceAttachRequestInfo>();
  /** Wait-for graph used to distinguish independent duplicate attaches from real cycles. */
  private readonly resourcesFetchBlockedOn = new Map<number, Set<number>>();
  /**
   * Top-level attaches beyond `maximumPendingAttachmentsPerConnection`, in the order they were
   * asked for: each starts when a pending attach finishes.
   */
  private readonly queuedAttaches: Array<{
    instanceId: number;
    target: EpResourceAttachTarget | undefined;
    reply: AsyncReply;
  }> = [];

  /** Connection-aware resolver used by async value decoding. */
  private readonly valueResolver: RemoteTypeDefResolver = Object.assign(
    (id: bigint, sequence: readonly bigint[] | null) => this.fetchTypeDef(id, sequence),
    {
      resolveRemoteResource: (id: number, sequence: readonly bigint[] | null) => {
        // While a reconnect restores resources, an id may be that of another one than it was.
        const attached = this.restore ? undefined : this.attachedResources.get(id);
        return attached
          ? EpResource.createProxy(attached)
          : this.attachResource(id, undefined, sequence);
      },
      resolveLocalResource: (id: number) => this.warehouse?.getById(id),
      resolveResourceLink: (link: string) => this.get(link),
    },
  );

  /**
   * The raw {@link EpResource} behind an id returned by {@link get}/{@link attach}
   * (which hand back the ergonomic dot-access proxy instead). Needed to
   * `warehouse.put()` a fetched resource for relaying to a third node — the
   * warehouse machinery needs the real object, not a Proxy wrapper, so it can
   * assign `.instance` and use it as an `IDynamicResource` directly.
   */
  getAttachedResource(instanceId: number): EpResource | undefined {
    return this.attachedResources.get(instanceId);
  }

  /**
   * Start per-connection diagnostics. No counters are allocated or updated
   * before this is called. Calling it again resets the monitoring window.
   */
  enableRuntimeMetrics(): EpConnectionRuntimeMetricsSnapshot {
    this.runtimeMetrics = new EpConnectionMetricsCollector();
    return this.getRuntimeMetrics();
  }

  /** Stop diagnostics and release all counters. */
  disableRuntimeMetrics(): void {
    this.runtimeMetrics = undefined;
  }

  /** Read totals, current rates, attachment state, queues, and negotiated limits. */
  getRuntimeMetrics(): EpConnectionRuntimeMetricsSnapshot {
    const session = this.session;
    let explicitEventSubscriptions = 0;
    for (const events of this.eventSubscriptions.values())
      explicitEventSubscriptions += events.size;
    const state: EpConnectionRuntimeState = {
      connected: this.isConnected,
      authenticated: session.authenticated,
      encrypted: session.encryptionActive,
      attachedResources: this.attachedResources.size,
      localResourceSubscriptions: this.subscriptions.size,
      eventSubscriptions: explicitEventSubscriptions,
      pendingRequests: this.requests.size,
      pendingResourceAttachments: this.resourceAttachRequests.size,
      pendingTypeDefinitions: this.typeDefRequests.size,
      cachedTypeDefinitions: this.cachedTypeDefs.size,
      neededResources: this.neededResources.size,
      neededTypeDefinitions: this.neededTypeDefs.size,
      activeInvocations: this.invocations.size,
      queuedNotificationWork: this.pendingNotificationWork,
      outstandingStateBytes: this.outstandingStateBytes,
      staleProperties: this.stalePropertyCount,
      remoteMaximumPacketSize: session.remoteMaximumPacketSize ?? 0,
      remoteMaximumAllocationSize: session.remoteMaximumAllocationSize ?? 0,
      remoteMaximumCollectionItems: session.remoteMaximumCollectionItems ?? 0,
      remoteMaximumTypeMetadataDepth: session.remoteMaximumTypeMetadataDepth ?? 0,
      remoteMaximumEncryptedRecordSize: session.remoteMaximumEncryptedRecordSize ?? 0,
    };
    return this.runtimeMetrics?.snapshot(state) ?? disabledEpConnectionMetrics(state);
  }
  /** Remote TypeDefs currently needed by an in-flight parse (type id to placeholder). */
  private readonly neededTypeDefs = new Map<bigint, RemoteTypeDef>();
  /** Fully parsed remote TypeDefs (type id to definition). */
  private readonly cachedTypeDefs = new Map<bigint, RemoteTypeDef>();
  /**
   * Definition requests sent together with the attach of a resource that has a compiled
   * contract (contract class name to request), so concurrent attaches of one contract share one.
   */
  private readonly nodeDefinitionRequests = new Map<string, Promise<RemoteTypeDef | undefined>>();
  /** In-flight TypeDef fetches, used to share work and detect recursive cycles. */
  private readonly typeDefRequests = new Map<bigint, TypeDefFetchRequestInfo>();
  /** Wait-for graph for in-flight remote TypeDef parsing. */
  private readonly typeDefsFetchBlockedOn = new Map<bigint, Set<bigint>>();
  /** Server-side notification subscriptions (instance id → unsubscribe). */
  private readonly subscriptions = new Map<number, () => void>();

  // ---- tensors beyond one packet, region writes and regions on reattach ----
  // (docs/tensor-large.md, docs/tensor-region-writes.md, docs/tensor-reattach.md)

  /**
   * A tensor the node sent without its elements is loaded without being asked for when it is
   * at most this many bytes. With the default of 0 nothing loads by itself: the property reads
   * as null until {@link EpResource.loadTensor} is called.
   */
  maximumTensorSize = 0;
  /** Target size in bytes of a chunk asked for while a tensor loads. */
  tensorChunkSize = 1024 * 1024;
  /** Chunk requests a loading tensor keeps outstanding. */
  tensorFetchWindow = 4;
  /** Boxes in the region delta of one property of a reattach reply. */
  maximumRegionDeltaBoxes = 16;
  /**
   * Sends the age of every property with a reattach, and not only of the tensors, so that a
   * copy that is behind is repaired whatever its type (docs/tensor-reattach.md).
   */
  reattachWithAges = false;
  /**
   * A tensor of more bytes than this is sent to the peer as a head, without its elements,
   * whatever the peer allows: a property value (docs/tensor-large.md), an argument or a return
   * value, which is leased (docs/tensor-arguments.md, "Sender: head or inline"). 0, the
   * default, leaves the decision to the limits the peer advertises. A server gives its own
   * value to the connections it accepts; a client sets its own.
   */
  inlineTensorLimit = 0;

  // ---- tensors above the limits as arguments and return values ----
  // (docs/tensor-arguments.md, "Limits and memory bounds"; each is local to this side, and 0
  // is no bound unless said otherwise)

  /** Node: bytes of leased arguments loaded for the calls in progress on this connection. */
  maximumArgumentLoad = 256 * 1024 * 1024;
  /** Caller: bytes of the leased tensors of one result loaded by default. */
  maximumResultLoad = 256 * 1024 * 1024;
  /** Owner: bytes of the result leases held for this connection. */
  maximumLeasedBytes = 256 * 1024 * 1024;
  /** Owner: result and forwarding leases held for this connection. */
  maximumLeases = 1024;
  /**
   * Owner: milliseconds after which a result or forwarding lease with no read and no call
   * naming it ends, with `LeaseEnded` `Timeout`. 0: never.
   */
  leaseIdleTimeout = 60_000;
  /** Owner: lease reads of this connection waiting behind the sender guard. */
  maximumPendingLeaseReads = 64;
  /**
   * Owner: which tensors are copied when they are leased, so that every read of a lease gives
   * the bytes the tensor had when it was leased (docs/tensor-arguments.md, "LeaseCopies").
   * `"results"` (the default) copies a result lease and serves an argument lease by reference;
   * `"all"` copies both; `"none"` copies neither, for a node whose functions return tensors
   * that nothing else can change.
   */
  leaseCopies: LeaseCopies = LeaseCopies.Results;
  /** Holder: lease reads outstanding on this connection, shared by every load and handle read. */
  leaseReadWindow = 4;
  /**
   * Holder: milliseconds a lease read, or a call waiting for argument admission, may go
   * without progress before it fails with `Timeout`. 0: no limit.
   */
  leaseStallTimeout = 30_000;

  /**
   * Told of an event this connection was not sent because the peer's limits refuse its
   * argument (docs/tensor-arguments.md, "Events and stream items"). The other subscribers
   * still receive it, and nothing is thrown into the code that raised it. The count is the
   * `refusedEvents` metric.
   */
  onEventRefused?: (refused: { resourceId: number; eventIndex: number; reason: string }) => void;

  /**
   * Told of a proxy whose attachment the node gave up to send its whole state, and then refused
   * to make again: a ragged value whose offsets pass this side's limits, for one
   * (docs/tensor-ragged.md, "Properties, heads and loading"). The proxy keeps the values it
   * holds, receives nothing any more and is no longer {@link EpResource.attached};
   * {@link attach} makes a new one. The resource given here is another wrapper of the proxy than
   * the one the application holds: compare their `instanceId`.
   */
  onResourceLost?: (lost: { resource: EpResource & Record<string, any>; error: AsyncException }) => void;

  /**
   * @internal The leases this side owns and holds on this connection, for the session that is
   * open (docs/tensor-arguments.md, "Implementation notes").
   */
  readonly leases: ConnectionLeases = new ConnectionLeases(this.createLeaseHost());

  /**
   * @internal The size of a chunk on this connection: the configured target, and never more
   * than what either side accepts in one value or in half a packet, nor, on an encrypted
   * session, in half an encrypted record (`TensorChunks.chunkBytes`).
   */
  get chunkBytes(): number {
    const local = this.warehouse?.configuration.parser ?? this.defaultParserConfiguration;
    return TensorChunks.chunkBytes({
      chunkSize: this.tensorChunkSize,
      localAllocation: local.maximumAllocationSize,
      localPacket: local.maximumPacketSize,
      remoteAllocation: this.remoteLimit(EpAuthPacketHeader.MaximumAllocationSize),
      remotePacket: this.remoteLimit(EpAuthPacketHeader.MaximumPacketSize),
      encrypted: this.encryptionActive,
      localEncryptedRecord:
        this.warehouse?.configuration.encryption.maximumRecordSize ??
        this.defaultEncryptionConfiguration.maximumRecordSize,
      remoteEncryptedRecord: this.remoteLimit(EpAuthPacketHeader.MaximumEncryptedRecordSize),
    });
  }

  /** Requests whose reply is handed over in the order of the notifications. */
  private readonly orderedRequests = new Set<number>();

  // ---- delivery of property notifications (docs/tensor-type.md, "Delivery") ----
  //
  // A property notification is state: the peer's copy is wrong without it, and for a region it
  // stays wrong, because every later region applies cleanly to a tensor that is missing one. So
  // a notification is never left to pile up without bound for a peer that is not keeping up.
  // The property becomes stale on this connection, its notifications are skipped, and when the
  // transport has drained it is sent once as its whole current value. A slow peer gets fewer
  // and larger updates and never a wrong value.

  /** The bound on unsent data the two marks are taken from, unless a connection overrides it. */
  static readonly DefaultStateDeliveryBound = 16 * 1024 * 1024;
  /**
   * How often a connection that has stale properties looks at its transport, in milliseconds.
   * A WebSocket has no event for having drained, so the connection polls, and only while
   * something is stale.
   */
  static StaleFlushPollMs = 50;

  /**
   * @internal Replaces {@link DefaultStateDeliveryBound} as the base of the two marks on this
   * connection. For tests.
   */
  stateDeliveryBound?: number;

  /**
   * Properties whose notifications are being skipped on this connection, by instance id.
   * Unfit ones are stale too, but their whole value is refused by the peer's limits, so
   * sending it again is pointless until the property changes.
   */
  private readonly staleProperties = new Map<number, { indexes: Set<number>; unfit: Set<number> }>();
  /** Stale properties that are not unfit: what a flush can recover. */
  private recoverableStale = 0;
  private staleFlushTimer?: ReturnType<typeof setTimeout>;
  /** Whether the pending flush was scheduled to run at once, and not at the poll interval. */
  private staleFlushImmediate = false;

  /** @internal Queueing a property notification above this makes its property stale. */
  get stateHighMark(): number {
    return Math.floor((this.stateDeliveryBound ?? EpConnection.DefaultStateDeliveryBound) / 2);
  }

  /** @internal Stale properties are sent again when the unsent bytes fall below this. */
  get stateLowMark(): number {
    return Math.floor((this.stateDeliveryBound ?? EpConnection.DefaultStateDeliveryBound) / 4);
  }

  /**
   * @internal Bytes handed to the transport and not written yet: its `bufferedAmount`. A
   * transport that does not report one counts as having nothing unsent.
   */
  get outstandingStateBytes(): number {
    const amount = this.socket?.bufferedAmount;
    return typeof amount === "number" && amount > 0 ? amount : 0;
  }

  /** @internal Properties this connection is currently skipping notifications of. */
  get stalePropertyCount(): number {
    let count = 0;
    for (const stale of this.staleProperties.values()) count += stale.indexes.size;
    return count;
  }

  /** @internal Whether notifications of a property are being skipped on this connection. */
  isPropertyStale(instanceId: number, index: number): boolean {
    return this.staleProperties.get(instanceId)?.indexes.has(index) ?? false;
  }
  /** Inbound peer attachment operations that have reserved admission capacity. */
  private readonly peerAttachmentRequests = new Set<number>();
  /**
   * Server-side explicit per-event subscriptions (instance id → subscribed
   * event indices), consulted only for events where {@link EventTemplate.subscribable}
   * is true — other events keep being pushed to every attached connection
   * unconditionally, as `subscribeToInstance` already does.
   */
  private readonly eventSubscriptions = new Map<number, Set<number>>();
  /**
   * Per (instanceId, eventIndex) marker listener used to ref-count an
   * upstream `.on()` subscription when relaying a `subscribable` event
   * through an {@link EpResource} — keeps the upstream connection subscribed
   * only while at least one downstream peer here still is.
   */
  private readonly relayListeners = new Map<string, (value: unknown) => void>();
  /**
   * In-flight streamed calls, keyed by the *originating* `InvokeFunction`/
   * `StaticCall` request's callback id — the same id `PullStream`/
   * `TerminateExecution`/`HaltExecution`/`ResumeExecution` reference as
   * their "execution callback" (see `sendStreamRequest`, the client-side
   * counterpart that keys these the same way).
   */
  private readonly invocations = new Map<number, ServerInvocationContext | RelayedInvocationContext>();
  /**
   * The calls this node serves that are in progress, by callback id: waiting for their managers
   * or admission, loading their arguments or running, until they are answered. What a
   * `TerminateExecution` that names a call that is not a running stream cancels
   * (docs/call-deadline.md, "Cancel").
   */
  private readonly servedCalls = new Map<number, ServedDeadline>();
  /**
   * What each call in progress is a call of, so that a request to pull, halt, resume or end it
   * asks the managers of that resource or type, as the call itself did.
   */
  private readonly callTargets = new Map<number, CallTarget>();
  private readonly streamTargets = new WeakMap<object, CallTarget>();
  /** Preserves property/event delivery order while async decoding attaches referenced resources. */
  private notificationQueue: Promise<void> = Promise.resolve();
  private notificationGeneration = 0;
  /**
   * Promise continuations are microtasks. A large notification burst can keep
   * appending continuations faster than the browser gets a chance to process
   * input, paint, or timers. Preserve wire order, but yield to the host event
   * loop after a bounded batch so live resources cannot starve their consumer.
   */
  private notificationsSinceYield = 0;
  /** Notifications received from the wire but not yet decoded and applied. */
  private pendingNotificationWork = 0;
  private notificationWorkStartedAt = 0;
  private static readonly NotificationBatchSize = 8;
  private static readonly NotificationTimeSliceMs = 8;
  /** Preserves streamed chunk order while async decoding resource-valued chunks. */
  private readonly chunkDecodeQueues = new Map<number, Promise<void>>();

  // ---- handshake --------------------------------------------------------------

  /**
   * True once the connection is past the auth phase. Defaults to true so a
   * directly-`assign`ed connection processes packets immediately; `connect` and
   * `EpServer` switch it off to run the (anonymous) handshake first.
   */
  private authenticated = true;
  private authSessionEstablished = true;
  private keyRotationStarted = false;
  private keyRotationSucceeded = false;
  /** Maximum authentication-handshake duration. `0` disables the deadline. */
  authenticationTimeoutMs = 30_000;
  private authenticationDeadline?: ReturnType<typeof setTimeout>;
  private direction: "initiator" | "responder" | null = null;
  private readonly authPacket = new EpAuthPacket();
  private readyReply?: AsyncReply;
  private domain = "";
  private hostName: string | null = null;
  private authenticationMode = AuthenticationMode.None;
  private encryptionMode = EncryptionMode.None;
  private encryptionProvider: IEncryptionProvider | null = null;
  /** @internal The peer's IP address as the host that accepted the connection knows it. */
  peerAddress: string | null = null;
  private symetricCipher: ISymetricCipher | null = null;
  /** True once inbound records are being decrypted (mirrors dotnet's `_decryptInbound`). */
  private decryptInbound = false;
  /** True once outbound records are being encrypted. */
  private encryptionActive = false;
  /**
   * True between the end of the handshake and the moment the session cipher
   * is ready. The peer may already be sending encrypted records in this
   * window, so inbound bytes are held in {@link pendingInbound} rather than
   * parsed as plaintext, then replayed through the decryption path.
   */
  private encryptionPending = false;
  /** The provider's `login` has not answered yet: nothing the peer sends is read as a request. */
  private loginPending = false;
  /** The rest of a decrypted record that arrived while {@link loginPending}. */
  private pendingPlaintext: Uint8Array[] = [];
  /** Counts handshakes, so a cipher that becomes ready after its handshake ended is dropped. */
  private encryptionAttempt = 0;
  private pendingInbound: Uint8Array[] = [];
  private pendingInboundBuffer: NetworkBuffer | null = null;
  /** Encryption protocols offered in this connection's own Initialize headers (initiator only). */
  private offeredEncryptionProviders: string[] = [];
  private authenticationProtocol = "password-sha3-v1";
  private authenticationProvider?: IAuthenticationProvider;
  private authenticationHandler?: IAuthenticationHandler;
  private localIdentity: string | null = null;
  private remoteIdentity: string | null = null;
  private responderIdentity: string | null = null;
  private sessionKey: Uint8Array | null = null;
  private readonly localHeaders = new Map<EpAuthPacketHeader, unknown>();
  private readonly remoteHeaders = new Map<EpAuthPacketHeader, unknown>();
  private peerFeatures: ReadonlySet<number> = new Set<number>();
  /** When the previous `KeepAlive` of the peer arrived, in milliseconds. */
  private lastKeepAliveReceived: number | undefined;
  /** Rate-control denials of the peer in the current window (`RateControlConfiguration`). */
  private rateControlDenials = 0;
  private rateControlWindowStarted: number | undefined;
  /** The peer was denied too often: nothing it asks is served, and the connection is closing. */
  private rateControlBlocked = false;
  private rateControlCloseTimer: ReturnType<typeof setTimeout> | undefined;
  /** When this client last sent one, in milliseconds. */
  private lastKeepAliveSent: number | undefined;
  private peerJitter = 0;
  private readonly keepAlive = new KeepAlive(this.createKeepAliveHost());
  /** Why the transport is being closed here, for what fails with it. */
  private closeReason?: AsyncException;
  private readonly variables = new Map<string, unknown>();
  /** Responder: accept unauthenticated (anonymous, None-mode) peers. Off unless asked for. */
  allowUnauthorized = false;
  /** Responder: refuse a peer that does not ask for an encrypted session. */
  requireEncryption = false;
  /**
   * On a connection this node opened: whether the node it is opened to may use this node's
   * resources through it. Off unless asked for. A node that connects out is a client of the
   * other, and without this the other could attach to whatever this warehouse holds, the
   * resources of its other connections included, by trying ids in turn. With it off the requests
   * that concern resources are answered `NotAllowed`; type definitions, the leases of this
   * node's own calls, stream control and keep-alives are still served, as a call needs them. A
   * connection a server accepted always serves, under the managers of what it serves.
   */
  serveRequests = false;
  /**
   * Responder: the authentication protocols a peer may choose, of those registered. `undefined`,
   * the default, allows every registered one but `password-sha3-v1`, which a server accepts only
   * when it is listed here; an empty list allows none.
   */
  allowedAuthenticationProviders: readonly string[] | undefined;
  /** Responder: the same for encryption providers. */
  allowedEncryptionProviders: readonly string[] | undefined;
  /** Reconnect automatically after an unexpected client-side disconnect. */
  autoReconnect = false;
  /** The fixed delay between reconnect attempts, in milliseconds, when {@link reconnectBackoff} is `false`. */
  reconnectInterval = 5000;
  /**
   * The delays between automatic reconnect attempts: exponential backoff with jitter and a cap
   * (the default), or `false` for the fixed {@link reconnectInterval}.
   */
  reconnectBackoff: EpReconnectBackoff | false = {};
  /**
   * Milliseconds between keep-alive requests of a client; 0 turns them off from the next session
   * on (docs/connection-state.md, "Keep-alive").
   */
  keepAliveInterval = 30_000;
  /** Milliseconds without anything from the node after which a client takes the connection for lost. */
  keepAliveTime = 30_000;

  /** How far apart, in milliseconds, the node got the last two keep-alives from when they were sent. */
  get jitter(): number {
    return this.peerJitter;
  }

  /** Metrics from the most recent reconnect attempt. */
  lastReconnectMetrics?: EpReconnectMetrics;

  /** Where this connection is (docs/connection-state.md). */
  get state(): EpConnectionState {
    return this.connectionState;
  }

  /** Why the connection last failed or left `ready`, until it is ready again. */
  get lastError(): AsyncException | undefined {
    return this.connectionError;
  }

  /** Reconnects that completed since this connection was made. */
  get reconnectCount(): number {
    return this.completedReconnects;
  }

  /** Failed reconnect attempts since the connection was lost; 0 while ready. */
  get reconnectAttempt(): number {
    return this.failedAttempts;
  }

  /**
   * Raised on every change of {@link state}. Unlike `onConnect`, which fires when the transport
   * opens and before authentication, `ready` means the session can be used.
   */
  readonly onStateChange = new EventHandler<EpConnectionStateChange>();
  /** Raised each time the connection becomes ready: after the first open and after each reconnect. */
  readonly onReady = new EventHandler<EpConnection>();
  /** Raised when a reconnect completed and the attached resources were restored. */
  readonly onReconnected = new EventHandler<EpReconnectMetrics>();
  /** Raised when a reconnect attempt failed, automatic or not. */
  readonly onReconnectFailed = new EventHandler<EpReconnectFailure>();

  private connectionState: EpConnectionState = "idle";
  private connectionError?: AsyncException;
  private completedReconnects = 0;
  private failedAttempts = 0;
  private nextAttemptAt?: number;
  /** An open or a reconnect is in progress: it publishes `ready` itself, once it is done. */
  private opening = false;

  private setState(state: EpConnectionState, error?: AsyncException): void {
    if (error) this.connectionError = error;
    else if (state === "ready") this.connectionError = undefined;
    if (state !== "offline") this.nextAttemptAt = undefined;
    if (state === "ready") this.failedAttempts = 0;
    const previous = this.connectionState;
    if (previous === state && state !== "offline") return;
    this.connectionState = state;
    if (state === "ready") this.scheduleTokenRenewal();
    else this.clearTokenRenewal();
    this.onStateChange.emit({
      state,
      previous,
      error: this.connectionError,
      attempt: this.failedAttempts,
      nextAttemptAt: this.nextAttemptAt,
      reconnectCount: this.completedReconnects,
    });
    if (state === "ready") this.onReady.emit(this);
  }

  /**
   * Resolves once the connection is {@link state} `ready`, and rejects when it becomes `closed`
   * or `authFailed` first. While `offline` or `connecting` it waits.
   */
  untilReady(): Promise<EpConnection> {
    if (this.connectionState === "ready") return Promise.resolve(this);
    if (this.connectionState === "closed" || this.connectionState === "authFailed")
      return Promise.reject(this.connectionError ?? closedError());
    return new Promise((resolve, reject) => {
      const watch = (change: EpConnectionStateChange): void => {
        if (change.state === "ready") {
          this.onStateChange.remove(watch);
          resolve(this);
        } else if (change.state === "closed" || change.state === "authFailed") {
          this.onStateChange.remove(watch);
          reject(change.error ?? closedError());
        }
      };
      this.onStateChange.add(watch);
    });
  }

  /** True once the authentication phase has completed. */
  get isAuthenticated(): boolean {
    return this.authenticated;
  }

  /** Local identity reported by the authentication handler. */
  get localAuthenticationIdentity(): string | null {
    return this.localIdentity;
  }

  /** Remote identity reported by the authentication handler. */
  get remoteAuthenticationIdentity(): string | null {
    return this.remoteIdentity;
  }

  private reconnectUrl?: string;
  private reconnectUsesEsiurDefaultPort = true;
  /** A refused token login is waiting for the storage to be read again. */
  private tokenRecheckPending = false;
  /** The current session was opened with `token-sha3-v1`. */
  private openedWithToken = false;
  private tokenRenewalTimer?: ReturnType<typeof setTimeout>;
  private reconnectTimer?: ReturnType<typeof setTimeout>;
  private reconnectReply?: AsyncReply<boolean>;
  private manualClose = false;
  /** The resources a reconnect is restoring, while it does. */
  private restore?: ResourceRestore;
  private lastRestoreStats = { restored: 0, failed: 0 };

  /** Whether the peer has sent the Initialize of this handshake. */
  private initializeReceived = false;

  /** Begin the client-side handshake; resolves via {@link whenReady}. */
  startInitiatorHandshake(domain = ""): void {
    this.authenticated = false;
    this.authSessionEstablished = false;
    this.resetEncryption();
    this.direction = "initiator";
    if (domain) this.domain = domain;
    this.authenticationHandler = undefined;
    this.remoteHeaders.clear();
    this.peerFeatures = new Set<number>();
    this.lastKeepAliveReceived = undefined;
    this.localHeaders.clear();
    if (this.domain) this.localHeaders.set(EpAuthPacketHeader.Domain, this.domain);
    this.readyReply = new AsyncReply();
    this.lastKeepAliveSent = undefined;
    this.restartAuthenticationDeadline();
  }

  /** Begin the server-side handshake (waits for the peer's Initialize). */
  startResponderHandshake(): void {
    this.authenticated = false;
    this.authSessionEstablished = false;
    this.resetEncryption();
    this.direction = "responder";
    this.authenticationHandler = undefined;
    this.remoteHeaders.clear();
    this.peerFeatures = new Set<number>();
    this.lastKeepAliveReceived = undefined;
    this.localHeaders.clear();
    this.localIdentity = null;
    this.remoteIdentity = null;
    this.sessionKey = null;
    this.restartAuthenticationDeadline();
  }

  /** Resolves when the handshake completes (initiator side). */
  whenReady(): AsyncReply {
    return this.readyReply ?? AsyncReply.fromResult(true);
  }

  /**
   * Open a client connection to `url` over WebSocket, run the anonymous
   * handshake, and resolve once the session is established.
   */
  static async connect(
    url: string,
    warehouseOrOptions?: Warehouse | EpConnectionOptions,
    options?: EpConnectionOptions,
  ): Promise<EpConnection> {
    const connection = new EpConnection();
    const config = isConnectionOptions(warehouseOrOptions) ? warehouseOrOptions : options;
    if (!isConnectionOptions(warehouseOrOptions) && warehouseOrOptions)
      connection.warehouse = warehouseOrOptions;
    connection.applyOptions(config);
    // `webSocketUri`, when set, is used verbatim as the socket transport —
    // never combined with `url` — matching dotnet's `WebSocketUri` override.
    const webSocketUri = config?.webSocketUri ?? config?.WebSocketUri;
    try {
      await connection.openFirst(webSocketUri ? String(webSocketUri) : url, webSocketUri == null, false);
    } catch (error) {
      // The caller never gets this connection: nothing may retry it.
      connection.manualClose = true;
      connection.clearReconnectTimer();
      throw error;
    }
    return connection;
  }

  /**
   * Make a client connection to `url` and start opening it, returning at once: for an
   * application that follows {@link state} instead of awaiting the open (the React provider
   * does). With `autoReconnect`, a first open that fails is retried like a lost connection;
   * a refused authentication ends in `authFailed`. {@link untilReady} waits for the result.
   * `webSocketUri`, when given, is the transport used, as for {@link connect}.
   */
  static open(
    url: string,
    warehouseOrOptions?: Warehouse | EpConnectionOptions,
    options?: EpConnectionOptions,
  ): EpConnection {
    const connection = new EpConnection();
    const config = isConnectionOptions(warehouseOrOptions) ? warehouseOrOptions : options;
    if (!isConnectionOptions(warehouseOrOptions) && warehouseOrOptions)
      connection.warehouse = warehouseOrOptions;
    return connection.start(url, config);
  }

  /**
   * Start opening this connection, which must be `idle`, to `url` with `options`, and return it
   * at once: what {@link EpConnection.open} does with a connection made beforehand.
   */
  start(url: string, options?: EpConnectionOptions): this {
    if (this.connectionState !== "idle") throw new Error(`The connection was opened already; it is ${this.connectionState}.`);
    this.applyOptions(options);
    const webSocketUri = options?.webSocketUri ?? options?.WebSocketUri;
    this.openFirst(webSocketUri ? String(webSocketUri) : url, webSocketUri == null, true).catch(() => {
      /* reported through state */
    });
    return this;
  }

  /** The first open: `connecting`, then `ready`, or `offline` and retrying, `authFailed` or `closed`. */
  private async openFirst(url: string, useEsiurDefaultPort: boolean, retry: boolean): Promise<void> {
    this.manualClose = false;
    this.setState("connecting");
    this.opening = true;
    try {
      await this.openAuthenticated(url, useEsiurDefaultPort);
      this.requireConnected();
      this.opening = false;
      this.setState("ready");
    } catch (error) {
      this.opening = false;
      const exception = AsyncException.from(error);
      if (this.connectionState === "authFailed") throw exception;
      if (retry && this.shouldAutoReconnect()) {
        this.closeTransport();
        this.failedAttempts = 1;
        this.onReconnectFailed.emit({ error: exception, attempt: 1, nextDelay: this.nextReconnectDelay() });
        this.scheduleReconnect(exception);
      } else {
        this.setState("closed", exception);
      }
      throw exception;
    }
  }

  private applyOptions(options?: EpConnectionOptions): void {
    if (!options) return;
    const autoReconnect = options.autoReconnect ?? options.AutoReconnect;
    const reconnectInterval = options.reconnectInterval ?? options.ReconnectInterval;
    const authenticationMode = options.authenticationMode ?? options.AuthenticationMode;
    const authenticationProtocol = options.authenticationProtocol ?? options.AuthenticationProtocol;
    const authenticationProvider = options.authenticationProvider ?? options.AuthenticationProvider;
    const encryptionMode = options.encryptionMode ?? options.EncryptionMode;
    const identity = options.identity ?? options.Identity;
    const responderIdentity = options.responderIdentity ?? options.ResponderIdentity;
    const domain = options.domain ?? options.Domain;
    const authenticationTimeoutMs =
      options.authenticationTimeoutMs ?? options.AuthenticationTimeoutMs;

    if (autoReconnect != null) this.autoReconnect = autoReconnect;
    if (reconnectInterval != null) {
      this.reconnectInterval = reconnectInterval;
      // A fixed interval given alone keeps the behaviour from before backoff.
      if (options.reconnectBackoff === undefined) this.reconnectBackoff = false;
    }
    if (options.reconnectBackoff !== undefined) {
      if (options.reconnectBackoff !== false) resolveBackoff(options.reconnectBackoff);
      this.reconnectBackoff = options.reconnectBackoff;
    }
    const keepAliveInterval = options.keepAliveInterval ?? options.KeepAliveInterval;
    const keepAliveTime = options.keepAliveTime ?? options.KeepAliveTime;
    if (keepAliveInterval != null) {
      if (!Number.isFinite(keepAliveInterval) || keepAliveInterval < 0)
        throw new RangeError("keepAliveInterval must be a non-negative finite number.");
      this.keepAliveInterval = keepAliveInterval;
    }
    if (keepAliveTime != null) {
      if (!Number.isFinite(keepAliveTime) || keepAliveTime <= 0)
        throw new RangeError("keepAliveTime must be a positive finite number.");
      this.keepAliveTime = keepAliveTime;
    }
    if (authenticationMode != null) this.authenticationMode = authenticationMode;
    if (encryptionMode != null) this.encryptionMode = encryptionMode;
    if (options.serveRequests != null) this.serveRequests = options.serveRequests;
    if (authenticationProtocol != null) this.authenticationProtocol = authenticationProtocol;
    if (authenticationProvider != null) this.authenticationProvider = authenticationProvider;
    // A token provider names its protocol and takes the identity from its token; it runs in the
    // one mode it supports unless another is given (which then fails the handshake).
    if (authenticationProvider instanceof SessionTokenCredentialProvider) {
      this.authenticationProtocol = authenticationProvider.defaultName;
      if (authenticationMode == null) this.authenticationMode = AuthenticationMode.InitializerIdentity;
    }
    if (identity != null) this.localIdentity = identity;
    if (responderIdentity != null) this.responderIdentity = responderIdentity;
    if (domain != null) this.domain = domain;
    if (authenticationTimeoutMs != null) {
      if (!Number.isFinite(authenticationTimeoutMs) || authenticationTimeoutMs < 0)
        throw new RangeError("authenticationTimeoutMs must be a non-negative finite number.");
      this.authenticationTimeoutMs = authenticationTimeoutMs;
    }
    if (options.maximumTensorSize != null) this.maximumTensorSize = options.maximumTensorSize;
    if (options.tensorChunkSize != null) this.tensorChunkSize = options.tensorChunkSize;
    if (options.tensorFetchWindow != null) this.tensorFetchWindow = options.tensorFetchWindow;
    if (options.inlineTensorLimit != null) this.inlineTensorLimit = options.inlineTensorLimit;
    if (options.maximumArgumentLoad != null) this.maximumArgumentLoad = options.maximumArgumentLoad;
    if (options.maximumResultLoad != null) this.maximumResultLoad = options.maximumResultLoad;
    if (options.maximumLeasedBytes != null) this.maximumLeasedBytes = options.maximumLeasedBytes;
    if (options.maximumLeases != null) this.maximumLeases = options.maximumLeases;
    if (options.leaseIdleTimeout != null) this.leaseIdleTimeout = options.leaseIdleTimeout;
    if (options.maximumPendingLeaseReads != null)
      this.maximumPendingLeaseReads = options.maximumPendingLeaseReads;
    if (options.leaseCopies != null) this.leaseCopies = leaseCopiesOf(options.leaseCopies);
    if (options.leaseReadWindow != null) this.leaseReadWindow = options.leaseReadWindow;
    if (options.leaseStallTimeout != null) this.leaseStallTimeout = options.leaseStallTimeout;
    if (options.reattachWithAges != null) this.reattachWithAges = options.reattachWithAges;
  }

  private async openClientSocket(url: string, useEsiurDefaultPort = true): Promise<void> {
    const socketUrl = useEsiurDefaultPort ? normalizeEsiurEndpoint(url) : validateEndpoint(url);
    this.reconnectUrl = socketUrl;
    this.reconnectUsesEsiurDefaultPort = useEsiurDefaultPort;
    try {
      this.hostName = parseEndpointUrl(socketUrl).hostname;
      if (!this.domain) this.domain = this.hostName;
    } catch {
      /* leave domain empty */
    }
    this.startInitiatorHandshake(this.domain);

    const socket = await this.createClientSocket(socketUrl);
    if (this.manualClose) throw closedError(); // closed while the transport was being made
    this.assign(socket);
    // The deadline of the handshake covers the transport too, which may never open and, once
    // given up, never say so: a node that accepts nothing, or a network that drops everything.
    await new Promise<void>((resolve, reject) => {
      socket.connect(socketUrl).then(() => undefined, reject);
      this.whenReady().then(() => resolve(), reject);
    });
    // Validate cached definitions before anything depends on their ids (docs/typedef-sync.md).
    await this.syncTypeDefCache();
  }

  /**
   * Choose the transport for `url`'s scheme. Unlike C#'s `CreateClientSocket`
   * (which picks `TcpSocket` vs `FrameworkWebSocket` based on whether
   * `WebSocketUri`/a browser runtime is in play, since dotnet's connect API
   * takes a bare host/port), esiur-ts's `connect()`/`Warehouse.get()` always
   * take a single URL string — so the URL's own scheme is the natural,
   * explicit selector here: `tcp://host:port` dials a raw {@link TcpSocket}
   * (Node-only; esiur-dotnet servers exposing only their native `TcpServer`,
   * with no WebSocket upgrade route, are otherwise unreachable from
   * esiur-ts), `http://`/`https://` use {@link HttpPollSocket} (EP over plain
   * HTTP requests, for hosts that cannot upgrade to WebSocket), anything else
   * (`ws://`/`wss://`/`ep://`/`eps://`) keeps using {@link WSocket} as before.
   */
  private async createClientSocket(url: string): Promise<ISocket> {
    let scheme = "";
    try {
      scheme = parseEndpointUrl(url).protocol.slice(0, -1);
    } catch {
      /* fall through to the default WebSocket transport */
    }
    if (scheme === "tcp") {
      const { TcpSocket } = await import("../net/sockets/TcpSocket.js");
      return new TcpSocket();
    }
    if (scheme === "http" || scheme === "https") return new HttpPollSocket();
    return new WSocket();
  }

  /** Send the initiator's Initialize packet. */
  private declare(): void {
    try {
      this.populateLocalLimitHeaders();
      const headers = new Map(this.localHeaders);
      if (this.domain) headers.set(EpAuthPacketHeader.Domain, this.domain);

      if (this.encryptionMode !== EncryptionMode.None) this.prepareEncryptionOffer(headers);

      if (this.authenticationMode !== AuthenticationMode.None) {
        const handler = this.getOrCreateInitiatorAuthenticationHandler();
        const initAuthResult = handler.process(null);
        // No credential to offer (a provider without the password, a token that was revoked or
        // cleared): the open fails as for wrong credentials, and a reconnect does not try again.
        if (initAuthResult.ruling === AuthenticationRuling.Failed)
          throw new AsyncException(
            ErrorType.Management,
            ExceptionCode.AccessDenied,
            "Authentication initialization failed.",
          );
        headers.set(EpAuthPacketHeader.AuthenticationProtocol, handler.protocol);
        headers.set(EpAuthPacketHeader.AuthenticationData, initAuthResult.authenticationData);
      }

      this.send(
        EpAuthPacket.composeInitialize(
          this.authenticationMode,
          this.encryptionMode,
          this.composeAuthHeaders(headers),
        ),
      );
    } catch (e) {
      this.failAuthentication(e);
    }
  }

  /** Initiator: offer supported cipher names and a fresh nonce before sending Initialize. */
  private prepareEncryptionOffer(headers: Map<EpAuthPacketHeader, unknown>): void {
    if (this.authenticationMode === AuthenticationMode.None)
      throw new Error("Session-key encryption requires an authenticated session.");
    if (
      this.encryptionMode !== EncryptionMode.EncryptWithSessionKey &&
      this.encryptionMode !== EncryptionMode.EncryptWithSessionKeyAndAddress
    )
      throw new Error(`Unsupported encryption mode \`${this.encryptionMode}\`.`);

    const names = this.offeredEncryptionProviders.length > 0
      ? this.offeredEncryptionProviders
      : (this.warehouse?.getEncryptionProviderNames() ?? []);
    const offered = [...new Set(names.filter((n) => n && this.warehouse?.tryGetEncryptionProvider(n)))];

    if (offered.length === 0)
      throw new Error("Encryption was requested but none of the offered providers are registered.");

    this.offeredEncryptionProviders = offered;
    this.localHeaders.set(EpAuthPacketHeader.SupportedCiphers, offered);
    this.localHeaders.delete(EpAuthPacketHeader.CipherType);
    const nonce = randomBytes(32);
    this.localHeaders.set(EpAuthPacketHeader.CipherNonce, nonce);
    headers.set(EpAuthPacketHeader.SupportedCiphers, offered);
    headers.set(EpAuthPacketHeader.CipherNonce, nonce);
    if (this.encryptionMode === EncryptionMode.EncryptWithSessionKeyAndAddress) {
      const address = this.observedPeerAddress();
      if (!address)
        throw new Error(
          `Address-bound encryption needs the IP address of the node, and \`${this.hostName}\` is a host name ` +
            "whose address the transport does not tell: connect to a URL with the IP address, or use EncryptWithSessionKey.",
        );
      this.localHeaders.set(EpAuthPacketHeader.IPAddress, address);
      headers.set(EpAuthPacketHeader.IPAddress, address);
    }
  }

  /** The peer's IP address as this side sees it, in bytes; `null` when it is not known. */
  private observedPeerAddress(): Uint8Array | null {
    return concreteAddress(parseIpAddress(this.peerAddress ?? this.socket?.remoteAddress));
  }

  /**
   * Responder: negotiate an offered cipher against this connection's
   * registered providers, mutating `localHeaders` (the Acknowledge headers
   * about to be sent) with the selection.
   */
  private negotiateEncryptionAsResponder(localHeaders: Map<EpAuthPacketHeader, unknown>): boolean {
    this.encryptionMode = this.authPacket.encryptionMode;
    if (this.encryptionMode === EncryptionMode.None)
      return !this.requireEncryption
        || this.rejectEncryption("This server requires an encrypted authenticated session.");

    if (
      this.encryptionMode !== EncryptionMode.EncryptWithSessionKey &&
      this.encryptionMode !== EncryptionMode.EncryptWithSessionKeyAndAddress
    )
      return this.rejectEncryption("The requested encryption mode is not supported.");
    if (this.authPacket.authMode === AuthenticationMode.None)
      return this.rejectEncryption("Session-key encryption requires authentication.");

    const offered = asStringArray(this.remoteHeaders.get(EpAuthPacketHeader.SupportedCiphers));
    const allowedCiphers = this.allowedEncryptionProviders;
    const usable = (name: string): boolean =>
      !!name
      && (allowedCiphers === undefined || allowedCiphers.includes(name))
      && !!this.warehouse?.tryGetEncryptionProvider(name);
    const selected = offered.find(usable);
    if (!selected) return this.rejectEncryption("No mutually supported encryption provider is available.");

    const remoteNonce = this.remoteHeaders.get(EpAuthPacketHeader.CipherNonce);
    if (!(remoteNonce instanceof Uint8Array) || remoteNonce.length < 16 || remoteNonce.length > 64)
      return this.rejectEncryption("The initiator did not supply a valid cipher nonce.");

    const addressBound = this.encryptionMode === EncryptionMode.EncryptWithSessionKeyAndAddress;
    const observed = addressBound ? this.observedPeerAddress() : null;
    if (addressBound && !observed)
      return this.rejectEncryption("Address-bound encryption: the initiator's IP address is not known here.");
    if (addressBound && !concreteAddress(this.remoteHeaders.get(EpAuthPacketHeader.IPAddress)))
      return this.rejectEncryption("Address-bound encryption: the initiator did not state this node's IP address.");

    this.encryptionProvider = this.warehouse!.getEncryptionProvider(selected);
    const localOffered = (this.warehouse?.getEncryptionProviderNames() ?? []).filter(usable);
    this.localHeaders.set(EpAuthPacketHeader.SupportedCiphers, localOffered);
    this.localHeaders.set(EpAuthPacketHeader.CipherType, selected);
    const nonce = randomBytes(32);
    this.localHeaders.set(EpAuthPacketHeader.CipherNonce, nonce);

    localHeaders.set(EpAuthPacketHeader.SupportedCiphers, localOffered);
    localHeaders.set(EpAuthPacketHeader.CipherType, selected);
    localHeaders.set(EpAuthPacketHeader.CipherNonce, nonce);
    if (observed) {
      this.localHeaders.set(EpAuthPacketHeader.IPAddress, observed);
      localHeaders.set(EpAuthPacketHeader.IPAddress, observed);
    }
    return true;
  }

  /** Initiator: accept the responder's cipher selection from its Acknowledge headers. */
  private acceptEncryptionAsInitiator(): boolean {
    if (this.encryptionMode === EncryptionMode.None) {
      const selected = this.remoteHeaders.get(EpAuthPacketHeader.CipherType);
      return selected == null || this.rejectEncryption("The responder selected encryption that was not requested.");
    }

    const selected = this.remoteHeaders.get(EpAuthPacketHeader.CipherType);
    if (typeof selected !== "string" || !selected.trim() || !this.offeredEncryptionProviders.includes(selected))
      return this.rejectEncryption("The responder did not select an offered encryption provider.");

    const remoteNonce = this.remoteHeaders.get(EpAuthPacketHeader.CipherNonce);
    if (!(remoteNonce instanceof Uint8Array) || remoteNonce.length < 16 || remoteNonce.length > 64)
      return this.rejectEncryption("The responder did not supply a valid cipher nonce.");
    if (
      this.encryptionMode === EncryptionMode.EncryptWithSessionKeyAndAddress &&
      !concreteAddress(this.remoteHeaders.get(EpAuthPacketHeader.IPAddress))
    )
      return this.rejectEncryption("Address-bound encryption: the responder did not state this side's IP address.");

    const provider = this.warehouse?.tryGetEncryptionProvider(selected);
    if (!provider) return this.rejectEncryption(`Encryption provider \`${selected}\` is not registered locally.`);

    this.encryptionProvider = provider;
    return true;
  }

  private rejectEncryption(message: string): false {
    try {
      this.sendAuthData(EpAuthPacketMethod.ErrorMustEncrypt, message);
    } catch {
      /* best effort */
    }
    this.failAuthentication(message, true);
    return false;
  }

  /**
   * Once a session key and negotiated provider are available, derive the
   * session cipher (port of C# `PrepareSessionEncryption`). Async only
   * because {@link IEncryptionProvider.createCipher} may need to resolve a
   * Node-only crypto module once per session — see `AesEncryptionProvider.ts`.
   */
  private async prepareSessionEncryption(): Promise<void> {
    if (this.encryptionMode === EncryptionMode.None || this.symetricCipher) return;
    if (!this.sessionKey || this.sessionKey.length === 0)
      throw new Error("The authentication provider did not derive a session key for encryption.");
    if (!this.encryptionProvider) throw new Error("No encryption provider was negotiated.");

    const initiator = this.direction === "initiator";
    const initiatorNonce = asBytes(
      initiator
        ? this.localHeaders.get(EpAuthPacketHeader.CipherNonce)
        : this.remoteHeaders.get(EpAuthPacketHeader.CipherNonce),
    );
    const responderNonce = asBytes(
      initiator
        ? this.remoteHeaders.get(EpAuthPacketHeader.CipherNonce)
        : this.localHeaders.get(EpAuthPacketHeader.CipherNonce),
    );
    if (!initiatorNonce || !responderNonce) throw new Error("Missing negotiated cipher nonce.");

    // Each side states the address it sees the other at, so the initiator's address is the one
    // the responder stated, and both derive their keys from the same two (as in C#).
    const addressBound = this.encryptionMode === EncryptionMode.EncryptWithSessionKeyAndAddress;
    const stated = (headers: Map<EpAuthPacketHeader, unknown>): Uint8Array | null =>
      addressBound ? concreteAddress(headers.get(EpAuthPacketHeader.IPAddress)) : null;

    const offeredProtocols = initiator
      ? this.offeredEncryptionProviders
      : asStringArray(this.remoteHeaders.get(EpAuthPacketHeader.SupportedCiphers));
    const authenticationProtocol = initiator
      ? this.authenticationHandler?.protocol
      : String(this.remoteHeaders.get(EpAuthPacketHeader.AuthenticationProtocol) ?? "");
    const selectedProtocol = String(
      initiator
        ? this.remoteHeaders.get(EpAuthPacketHeader.CipherType)
        : this.localHeaders.get(EpAuthPacketHeader.CipherType),
    );

    const context: EncryptionContext = {
      key: this.sessionKey,
      direction: initiator ? AuthenticationDirection.Initiator : AuthenticationDirection.Responder,
      mode: this.encryptionMode,
      protocol: selectedProtocol,
      offeredProtocols,
      authenticationMode: this.authenticationMode,
      authenticationProtocol: authenticationProtocol ?? "",
      domain: initiator ? this.domain : String(this.remoteHeaders.get(EpAuthPacketHeader.Domain) ?? ""),
      initiatorNonce,
      responderNonce,
      initiatorAddress: stated(initiator ? this.remoteHeaders : this.localHeaders),
      responderAddress: stated(initiator ? this.localHeaders : this.remoteHeaders),
    };

    const attempt = this.encryptionAttempt;
    const cipher = await this.encryptionProvider.createCipher(context);
    if (attempt === this.encryptionAttempt) this.symetricCipher = cipher;
  }

  /** Turn on record protection for both directions once the cipher is ready. */
  private enableEncryption(): void {
    if (!this.symetricCipher) throw new Error("Cannot enable encryption before creating a cipher.");
    this.decryptInbound = true;
    this.encryptionActive = true;
  }

  /** Handle an auth-phase packet. */
  private handleAuthPacket(packet: EpAuthPacket): void {
    try {
      if (packet.command === EpAuthPacketCommand.Initialize) {
        this.handleAuthInitialize(packet);
      } else if (packet.command === EpAuthPacketCommand.Acknowledge) {
        this.handleAuthAcknowledge(packet);
      } else if (packet.command === EpAuthPacketCommand.Action) {
        this.handleAuthAction(packet);
      } else if (packet.command === EpAuthPacketCommand.Event) {
        this.handleAuthEvent(packet);
      }
    } catch (e) {
      this.failAuthentication(e);
    }
  }

  private handleAuthInitialize(packet: EpAuthPacket): void {
    // A handshake has one Initialize, from the side that opened the connection. A second one
    // would start the exchange again with what the first left behind: another try at the
    // credentials under the same deadline, and other headers under a handler already chosen.
    if (this.direction === "initiator")
      throw new Error("Bad authentication packet received. Connection is initiator but received an initialization packet.");
    if (this.initializeReceived)
      throw new Error("Bad authentication packet received. The handshake was already initialized.");
    this.initializeReceived = true;

    const { headers: remoteHeaders, authData: remoteAuthData } = this.parseAuthHeaders(packet);
    this.remoteHeaders.clear();
    for (const [key, value] of remoteHeaders) this.remoteHeaders.set(key, value);
    this.readPeerFeatures();

    this.populateLocalLimitHeaders();
    const localHeaders = new Map(this.localHeaders);

    if (!this.negotiateEncryptionAsResponder(localHeaders)) return;

    if (packet.authMode === AuthenticationMode.None) {
      if (!this.allowUnauthorized) {
        this.sendAuthData(EpAuthPacketMethod.ErrorTerminate, "Unauthorized access not allowed.");
        this.failAuthentication("Unauthorized access not allowed.", true);
        return;
      }

      this.authenticationMode = AuthenticationMode.None;
      this.completeAuthentication(nullResult(), undefined, () =>
        this.sendAuthHeaders(EpAuthPacketMethod.SessionEstablished, localHeaders),
      );
      return;
    }

    const protocol = this.remoteHeaders.get(EpAuthPacketHeader.AuthenticationProtocol);
    if (typeof protocol !== "string") {
      this.sendAuthHeaders(EpAuthPacketMethod.NotSupported, localHeaders);
      this.failAuthentication("Authentication protocol is missing.", true);
      return;
    }

    // Unless a list says otherwise, every registered protocol but the SHA3 password one: what a
    // peer learns from one handshake of it is enough to guess the password offline.
    const allowedProtocols = this.allowedAuthenticationProviders;
    const allowed =
      allowedProtocols !== undefined ? allowedProtocols.includes(protocol) : protocol !== PASSWORD_SHA3_PROTOCOL;
    const provider =
      !allowed
        ? undefined
        : this.warehouse?.tryGetAuthenticationProvider(protocol) ??
          (this.authenticationProvider?.defaultName === protocol ? this.authenticationProvider : undefined);
    if (!provider) {
      this.sendAuthHeaders(EpAuthPacketMethod.NotSupported, localHeaders);
      this.failAuthentication("Authentication provider not found.", true);
      return;
    }

    this.authenticationMode = packet.authMode;
    this.authenticationProtocol = protocol;
    this.authenticationProvider = provider;
    const handler = provider.createAuthenticationHandler({
      direction: AuthenticationDirection.Responder,
      mode: packet.authMode,
      domain: String(this.remoteHeaders.get(EpAuthPacketHeader.Domain) ?? this.domain ?? ""),
      hostName: this.hostName,
      materials: [{ type: AuthenticationMaterialType.Data, value: remoteAuthData }],
    });
    if (!handler) {
      this.sendAuthHeaders(EpAuthPacketMethod.NotSupported, localHeaders);
      this.failAuthentication("Authentication handler not found.", true);
      return;
    }

    this.authenticationHandler = handler;
    if (this.requiresKeyRotation() && this.encryptionMode === EncryptionMode.None) {
      this.rejectEncryption("Authentication key rotation requires encrypted transport protection.");
      return;
    }
    const authResult = handler.process(remoteAuthData);
    localHeaders.set(EpAuthPacketHeader.AuthenticationData, authResult.authenticationData);

    if (authResult.ruling === AuthenticationRuling.Failed) {
      this.sendAuthHeaders(EpAuthPacketMethod.Denied, localHeaders);
      this.failAuthentication("Authentication failed.", true);
    } else if (authResult.ruling === AuthenticationRuling.InProgress) {
      this.sendAuthHeaders(EpAuthPacketMethod.ProceedToHandshake, localHeaders);
    } else {
      // The initiator needs the selected cipher and nonce of these headers to derive its own, so
      // they are the last plaintext packet; the Established that confirms the key is protected.
      // Without encryption they are also what tells the initiator the session is open, and are
      // sent once the provider accepted it.
      const established = (): void => this.sendAuthHeaders(EpAuthPacketMethod.SessionEstablished, localHeaders);
      if (this.encryptionMode !== EncryptionMode.None) established();
      this.completeAuthentication(
        authResult,
        () => this.sendAuth(EpAuthPacketMethod.Established),
        established,
      );
    }
  }

  private handleAuthAcknowledge(packet: EpAuthPacket): void {
    if (this.authenticationMode === AuthenticationMode.None) {
      if (packet.method === EpAuthPacketMethod.SessionEstablished) {
        const { headers: remoteHeaders } = this.parseAuthHeaders(packet);
        this.remoteHeaders.clear();
        for (const [key, value] of remoteHeaders) this.remoteHeaders.set(key, value);
        this.readPeerFeatures();
        this.completeAuthentication(nullResult());
      } else {
        this.failAuthentication(this.readAuthErrorMessage(packet), true);
      }
      return;
    }

    if (
      packet.method === EpAuthPacketMethod.Denied ||
      packet.method === EpAuthPacketMethod.NotSupported
    ) {
      this.failAuthentication(this.readAuthErrorMessage(packet), true);
      return;
    }

    if (
      packet.method !== EpAuthPacketMethod.ProceedToHandshake &&
      packet.method !== EpAuthPacketMethod.ProceedToFinalHandshake &&
      packet.method !== EpAuthPacketMethod.SessionEstablished
    ) {
      return;
    }

    const { headers: remoteHeaders, authData: remoteAuthData } = this.parseAuthHeaders(packet);
    this.remoteHeaders.clear();
    for (const [key, value] of remoteHeaders) this.remoteHeaders.set(key, value);
    this.readPeerFeatures();

    if (!this.acceptEncryptionAsInitiator()) return;

    const authResult = this.requireAuthenticationHandler().process(remoteAuthData);
    if (authResult.ruling === AuthenticationRuling.Failed) {
      this.failAuthentication("Authentication failed.");
    } else if (authResult.ruling === AuthenticationRuling.InProgress) {
      if (packet.method === EpAuthPacketMethod.ProceedToHandshake)
        this.sendAuthData(EpAuthPacketMethod.Handshake, authResult.authenticationData);
      else
        this.failAuthentication("Bad authentication protocol sequence.");
    } else {
      this.storeAuthenticationResult(authResult);
      if (packet.method === EpAuthPacketMethod.SessionEstablished) {
        // An encrypted session is complete at the responder's protected Established.
        if (this.encryptionMode !== EncryptionMode.None) this.armInboundEncryption();
        else this.completeAuthentication(authResult);
      } else {
        // This side's last plaintext packet. What follows it from the responder is protected.
        this.armInboundEncryption();
        this.sendAuthData(EpAuthPacketMethod.FinalHandshake, authResult.authenticationData);
      }
    }
  }

  private handleAuthAction(packet: EpAuthPacket): void {
    if (packet.method === EpAuthPacketMethod.KeyRotation) {
      this.processKeyRotation(this.decodeAuthValue(packet));
      return;
    }
    if (
      packet.method !== EpAuthPacketMethod.Handshake &&
      packet.method !== EpAuthPacketMethod.FinalHandshake
    ) {
      return;
    }

    const authData = this.decodeAuthValue(packet);
    const authResult = this.requireAuthenticationHandler().process(authData);
    if (authResult.ruling === AuthenticationRuling.Failed) {
      this.failAuthentication("Authentication failed.");
    } else if (authResult.ruling === AuthenticationRuling.InProgress) {
      this.sendAuthData(EpAuthPacketMethod.Handshake, authResult.authenticationData);
    } else {
      this.storeAuthenticationResult(authResult);
      if (this.encryptionMode !== EncryptionMode.None) {
        if (this.direction === "responder" && packet.method === EpAuthPacketMethod.FinalHandshake) {
          // The initiator sent its last plaintext packet and reads records from here on.
          this.completeAuthentication(authResult, () => {
            if (authResult.authenticationData != null)
              this.sendAuthData(EpAuthPacketMethod.FinalHandshake, authResult.authenticationData);
            this.sendAuth(EpAuthPacketMethod.Established);
          });
          return;
        }
        if (this.direction === "initiator" && authResult.authenticationData != null) {
          this.armInboundEncryption();
          this.sendAuthData(EpAuthPacketMethod.FinalHandshake, authResult.authenticationData);
          return;
        }
      }
      if (authResult.authenticationData != null) {
        this.sendAuthData(EpAuthPacketMethod.FinalHandshake, authResult.authenticationData);
      }

      if (packet.method === EpAuthPacketMethod.FinalHandshake || authResult.authenticationData == null) {
        const established = (): void => this.sendAuth(EpAuthPacketMethod.Established);
        if (this.encryptionMode !== EncryptionMode.None) established();
        this.completeAuthentication(authResult, undefined, established);
      }
    }
  }

  private handleAuthEvent(packet: EpAuthPacket): void {
    if (packet.method === EpAuthPacketMethod.Established) {
      if (this.authSessionEstablished) this.completeAuthentication();
      else this.failAuthentication("Authentication error.");
    } else if (packet.method === EpAuthPacketMethod.KeyRotationEstablished) {
      if (
        this.direction !== "initiator" ||
        !this.encryptionActive ||
        !this.keyRotationStarted ||
        !this.keyRotationSucceeded
      ) {
        this.failKeyRotation("Unexpected authentication key-rotation completion event.");
        return;
      }
      this.authenticationHandler?.dispose?.();
      this.finishAuthenticationReady();
    } else if (
      packet.method === EpAuthPacketMethod.ErrorTerminate ||
      packet.method === EpAuthPacketMethod.ErrorMustEncrypt ||
      packet.method === EpAuthPacketMethod.ErrorRetry
    ) {
      this.failAuthentication(this.readAuthErrorMessage(packet), true);
    }
  }

  private getOrCreateInitiatorAuthenticationHandler(): IAuthenticationHandler {
    if (this.authenticationHandler) return this.authenticationHandler;

    const provider =
      this.authenticationProvider ??
      this.warehouse?.tryGetAuthenticationProvider(this.authenticationProtocol);
    if (!provider)
      throw new AsyncException(
        ErrorType.Management,
        ExceptionCode.AccessDenied,
        "Authentication provider not found.",
      );

    const handler = provider.createAuthenticationHandler({
      direction: AuthenticationDirection.Initiator,
      mode: this.authenticationMode,
      domain: this.domain,
      hostName: this.hostName,
      // A token connection names the id of the token its provider holds now: a renewed one, or
      // one read again from storage (docs/session-token.md).
      initiatorIdentity:
        provider instanceof SessionTokenCredentialProvider ? (provider.token?.id ?? null) : this.localIdentity,
      responderIdentity: this.responderIdentity,
    });
    if (!handler)
      throw new AsyncException(
        ErrorType.Management,
        ExceptionCode.NotSupported,
        "Authentication handler not found.",
      );

    this.authenticationProvider = provider;
    this.authenticationHandler = handler;
    return handler;
  }

  private requireAuthenticationHandler(): IAuthenticationHandler {
    if (!this.authenticationHandler)
      throw new AsyncException(
        ErrorType.Management,
        ExceptionCode.AccessDenied,
        "Authentication handler is not initialized.",
      );
    return this.authenticationHandler;
  }

  private composeAuthHeaders(headers: Map<EpAuthPacketHeader, unknown>): Uint8Array {
    return compose(
      typedMap(
        t.u8,
        t.dynamic,
        [...headers.entries()].map(([key, value]) => [u8(key), value] as const),
      ),
      this.warehouse,
      this,
    );
  }

  private sendAuth(method: EpAuthPacketMethod): void {
    this.send(EpAuthPacket.composeMethod(method));
  }

  private sendAuthData(method: EpAuthPacketMethod, data: unknown): void {
    const tdu = data == null ? undefined : compose(data, this.warehouse, this);
    this.send(EpAuthPacket.composeMethod(method, tdu));
  }

  private sendAuthHeaders(
    method: EpAuthPacketMethod,
    headers: Map<EpAuthPacketHeader, unknown>,
  ): void {
    this.send(EpAuthPacket.composeMethod(method, this.composeAuthHeaders(headers)));
  }

  private parseAuthHeaders(packet: EpAuthPacket): {
    headers: Map<EpAuthPacketHeader, unknown>;
    authData: unknown;
  } {
    const value = this.decodeAuthValue(packet);
    const headers = new Map<EpAuthPacketHeader, unknown>();
    let authData: unknown = null;
    if (value == null) {
      this.requireRemoteProtocolVersion(headers);
      return { headers, authData };
    }
    if (!(value instanceof Map))
      throw new AsyncException(
        ErrorType.Management,
        ExceptionCode.ParseError,
        "Authentication headers must be a map.",
      );

    for (const [rawKey, headerValue] of value.entries()) {
      const key = Number(rawKey) as EpAuthPacketHeader;
      if (key === EpAuthPacketHeader.AuthenticationData) authData = headerValue;
      else headers.set(key, headerValue);
    }

    this.requireRemoteProtocolVersion(headers);
    return { headers, authData };
  }

  /**
   * Refuse a peer of another protocol version. Nothing is negotiated, so this
   * fails the handshake with both versions named, instead of the first value
   * the other side cannot parse. A peer that states no version is version 1.
   */
  private requireRemoteProtocolVersion(headers: Map<EpAuthPacketHeader, unknown>): void {
    const stated = headers.get(EpAuthPacketHeader.Version) ?? EP_PROTOCOL_VERSION_UNSTATED;
    const remoteVersion = typeof stated === "bigint" ? Number(stated) : stated;
    if (remoteVersion !== EP_PROTOCOL_VERSION)
      throw new AsyncException(
        ErrorType.Management,
        ExceptionCode.NotSupported,
        `Protocol version mismatch: this peer speaks version ${EP_PROTOCOL_VERSION} and the remote peer speaks version ${String(stated)}.`,
      );
  }

  private decodeAuthValue(packet: EpAuthPacket): unknown {
    if (!packet.tdu) return null;
    return parse(packet.tdu.data, packet.tdu.tduOffset, this.warehouse);
  }

  private readAuthErrorMessage(packet: EpAuthPacket): string {
    const fallback = "Authentication error.";
    try {
      const value = this.decodeAuthValue(packet);
      if (typeof value === "string") return value;
      if (value instanceof Map) {
        const msg = value.get(EpAuthPacketHeader.ErrorMessage);
        if (msg != null) return String(msg);
      }
    } catch {
      /* keep fallback */
    }
    return fallback;
  }

  private storeAuthenticationResult(result: AuthenticationResult): void {
    this.openedWithToken =
      this.direction === "initiator" && this.authenticationHandler?.protocol === SESSION_TOKEN_PROTOCOL;
    // A handler that goes on to rotate its keys is still needed; it is disposed when that ends.
    if (!this.requiresKeyRotation()) this.authenticationHandler?.dispose?.();
    this.authSessionEstablished = true;
    this.localIdentity = result.localIdentity;
    this.remoteIdentity = result.remoteIdentity;
    this.sessionKey = result.sessionKey;
  }

  /**
   * The handshake succeeded: publish the session, once it is encrypted if that was negotiated.
   *
   * @param confirm what a responder sends as the first protected packets of an encrypted
   *   session, before anything else: its `Established`, which confirms to the initiator that
   *   both sides derived the same key (as the C# node's `SendPlaintextAndEnableEncryption`)
   * @param announce what tells the peer of a session without encryption that it is open
   *
   * Both are sent only once the provider's `login` accepted the session, so a peer is never
   * told that a session is open which is then refused.
   */
  private completeAuthentication(
    result?: AuthenticationResult | null,
    confirm?: () => void,
    announce?: () => void,
  ): void {
    if (result) this.storeAuthenticationResult(result);
    this.authSessionEstablished = true;

    // A handler that rotates its keys does so on the encrypted session, before it is published.
    const rotate = this.requiresKeyRotation();

    if (this.encryptionMode === EncryptionMode.None) {
      if (rotate) this.failKeyRotation("Authentication key rotation requires encrypted transport protection.");
      else this.finishAuthenticationReady(announce);
      return;
    }

    // The initiator armed its inbound side before its final handshake, and this is the
    // responder's protected Established: the rest switches here, within that record.
    if (this.decryptInbound && this.symetricCipher) {
      this.enableEncryption();
      if (rotate) this.beginKeyRotation();
      else this.finishAuthenticationReady();
      return;
    }

    // Every call site above has already sent its final plaintext auth message before reaching
    // this point, so it's safe to derive the cipher and flip to encrypted transport here.
    this.whenCipherReady(() => {
      this.enableEncryption();
      // The responder confirms the key and waits for the initiator to start the rotation.
      if (rotate) confirm?.();
      else this.finishAuthenticationReady(confirm);
    });
  }

  private requiresKeyRotation(): boolean {
    const handler = this.authenticationHandler;
    return isKeyRotationHandler(handler) && handler.requiresKeyRotation;
  }

  /** Initiator, on the responder's protected Established: start replacing the keys. */
  private beginKeyRotation(): void {
    const handler = this.authenticationHandler;
    if (this.direction !== "initiator")
      return this.failKeyRotation("Only the connection initiator can begin authentication key rotation.");
    if (!isKeyRotationHandler(handler) || !handler.requiresKeyRotation)
      return this.failKeyRotation("The authentication handler does not support required key rotation.");
    if (!this.encryptionActive)
      return this.failKeyRotation("Authentication key rotation requires active encrypted transport protection.");
    if (this.keyRotationStarted)
      return this.failKeyRotation("Authentication key rotation was started more than once.");

    this.keyRotationStarted = true;
    let result: AuthenticationKeyRotationResult;
    try {
      result = handler.beginKeyRotation();
    } catch {
      return this.failKeyRotation();
    }
    this.handleKeyRotationResult(result);
  }

  /** One protected rotation message of the peer. */
  private processKeyRotation(data: unknown): void {
    const handler = this.authenticationHandler;
    if (!isKeyRotationHandler(handler) || !handler.requiresKeyRotation || !this.authSessionEstablished || this.authenticated)
      return this.failKeyRotation("Unexpected authentication key-rotation message.");
    if (!this.encryptionActive)
      return this.failKeyRotation("Authentication key rotation was received outside encrypted transport protection.");
    if (this.direction === "initiator" && !this.keyRotationStarted)
      return this.failKeyRotation("Authentication key rotation was not initiated locally.");

    this.keyRotationStarted = true;
    let result: AuthenticationKeyRotationResult;
    try {
      result = handler.processKeyRotation(data);
    } catch {
      return this.failKeyRotation();
    }
    this.handleKeyRotationResult(result);
  }

  private handleKeyRotationResult(result: AuthenticationKeyRotationResult): void {
    if (!result || result.ruling === AuthenticationKeyRotationRuling.Failed) return this.failKeyRotation();
    if (result.ruling === AuthenticationKeyRotationRuling.InProgress) {
      this.keyRotationSucceeded = false;
      this.sendAuthData(EpAuthPacketMethod.KeyRotation, result.data);
      return;
    }
    if (result.ruling !== AuthenticationKeyRotationRuling.Succeeded) return this.failKeyRotation();

    this.keyRotationSucceeded = true;
    if (this.direction === "initiator") {
      // Sent even without data: it tells the responder to finish its side and say so.
      this.sendAuthData(EpAuthPacketMethod.KeyRotation, result.data);
      return;
    }
    this.authenticationHandler?.dispose?.();
    this.finishAuthenticationReady(() => this.sendAuthData(EpAuthPacketMethod.KeyRotationEstablished, result.data));
  }

  /**
   * A rotation that fails ends the session. What the handler knows of why stays here: the peer
   * is told one thing whatever it was, so that the failure says nothing of accounts or stores.
   */
  private failKeyRotation(_reason?: string): void {
    this.keyRotationSucceeded = false;
    this.authSessionEstablished = false;
    this.failAuthentication("Authentication key rotation failed.");
  }

  /**
   * Initiator of an encrypted session, before its last plaintext packet: what arrives from now
   * on is protected, while this side sends plaintext until the responder's Established. Armed
   * first, so a fast responder cannot answer ahead of it.
   */
  private armInboundEncryption(): void {
    if (this.encryptionMode === EncryptionMode.None) return;
    this.whenCipherReady(() => {
      this.decryptInbound = true;
    });
  }

  /**
   * Derives the session cipher and runs `then` with it. Cipher creation is async, but the peer
   * may already have switched to encrypted records (its first can even share a buffer with its
   * last auth packet). C# switches `_decryptInbound` synchronously; here, `dataReceived` holds
   * everything that arrives until the cipher exists and then replays it through the decryption
   * path, so no record is parsed as plaintext.
   */
  private whenCipherReady(then: () => void): void {
    const attempt = this.encryptionAttempt;
    this.encryptionPending = true;
    void this.prepareSessionEncryption()
      .then(() => {
        if (attempt !== this.encryptionAttempt) return;
        this.encryptionPending = false;
        then();
        this.replayPendingInbound();
      })
      .catch((e) => {
        if (attempt !== this.encryptionAttempt) return;
        this.clearPendingInbound();
        this.failAuthentication(e);
      });
  }

  /** Forget the cipher of the previous session: a new handshake is plaintext and derives its own. */
  private resetEncryption(): void {
    this.encryptionAttempt++;
    this.initializeReceived = false;
    this.keyRotationStarted = false;
    this.keyRotationSucceeded = false;
    this.clearPendingInbound();
    this.symetricCipher = null;
    this.encryptionProvider = null;
    this.decryptInbound = false;
    this.encryptionActive = false;
  }

  private clearPendingInbound(): void {
    this.encryptionPending = false;
    this.loginPending = false;
    this.pendingPlaintext = [];
    this.pendingInbound = [];
    this.pendingInboundBuffer = null;
  }

  /** Stash the unparsed rest of `msg` until the session cipher is ready. */
  private holdPendingInbound(buffer: NetworkBuffer, msg: Uint8Array, offset: number): void {
    this.pendingInboundBuffer = buffer;
    if (offset < msg.length) this.pendingInbound.push(msg.slice(offset));
  }

  /** Feed bytes held during {@link encryptionPending} back through the receive path. */
  private replayPendingInbound(): void {
    const buffer = this.pendingInboundBuffer;
    const chunks = this.pendingInbound;
    this.pendingInbound = [];
    this.pendingInboundBuffer = null;
    if (!buffer || chunks.length === 0 || !this.socket) return;
    // While encryption was pending every `dataReceived` call drained the
    // socket buffer completely, so the held bytes go back in front of nothing.
    for (const chunk of chunks) buffer.write(chunk);
    this.networkReceive(this.socket, buffer);
  }

  /**
   * The handshake succeeded: ask the provider whether it accepts the session, and publish it
   * only then (as the C# node's `AuthenticatonCompleted`). A provider that answers false, throws
   * or fails refuses the session, whatever credentials it was opened with. The authentication
   * deadline keeps running meanwhile, so a provider that never answers does not hold a slot.
   */
  private finishAuthenticationReady(announce?: () => void): void {
    const publish = (): void => {
      announce?.();
      this.publishAuthentication();
    };
    const provider = this.authenticationProvider;
    if (!provider?.login) return publish();

    let reply: ReturnType<NonNullable<IAuthenticationProvider["login"]>>;
    try {
      reply = provider.login({ ...this.getAuthenticationSession(), authenticated: true });
    } catch {
      return this.refuseLogin();
    }
    if (reply instanceof AsyncReply && reply.ready && !reply.failed) reply = reply.result === true;
    if (reply === true) return publish();
    if (typeof reply === "boolean" || reply == null) return this.refuseLogin();

    // What the peer sends meanwhile is held, and read once the session is published.
    const socket = this.socket;
    this.loginPending = true;
    const settle = (accepted: boolean): void => {
      if (!this.loginPending || this.socket !== socket) return;
      this.loginPending = false;
      if (!accepted) return this.refuseLogin();
      publish();
      const held = this.pendingPlaintext;
      this.pendingPlaintext = [];
      try {
        for (const plaintext of held) this.dispatchPlaintext(plaintext);
        this.replayPendingInbound();
      } catch {
        this.close();
      }
    };
    Promise.resolve(reply).then(
      (accepted) => settle(accepted === true),
      () => settle(false),
    );
  }

  /** The provider refused the session. The peer is told what it is told for wrong credentials. */
  private refuseLogin(): void {
    this.loginPending = false;
    this.pendingPlaintext = [];
    this.pendingInbound = [];
    this.pendingInboundBuffer = null;
    this.failAuthentication(
      new AsyncException(ErrorType.Management, ExceptionCode.AccessDenied, "Authentication error."),
    );
  }

  private publishAuthentication(): void {
    this.cancelAuthenticationDeadline();
    this.authenticated = true;
    // From here and not from `ready`: a reconnect still has its resources to restore, and would
    // wait for a peer that died meanwhile. A peer that does not list the feature answers with an
    // error, so it is not asked (docs/protocol-compatibility.md).
    if (this.direction === "initiator" && this.supports(EpFeature.KeepAlive)) this.keepAlive.start();
    // A connection opened by open(), connect() or reconnect() is ready once that is done.
    if (!this.opening) this.setState("ready");
    this.readyReply?.trigger(true);
  }

  private failAuthentication(error: unknown, suppressSend = false): void {
    this.cancelAuthenticationDeadline();
    const exception =
      error instanceof AsyncException
        ? error
        : new AsyncException(ErrorType.Management, ExceptionCode.AccessDenied, String(error));
    this.authenticationHandler?.dispose?.();
    // A handshake that ran out of time is a transport failure, retried like a lost connection;
    // any other refusal (wrong credentials, a refused Login, a missing provider) is final.
    const refused = exception.code !== ExceptionCode.Timeout;
    // A refused token whose provider has storage is not final yet: another tab may have renewed
    // it there. openAuthenticated reads the storage once and tries again before it gives up.
    const recheck =
      refused &&
      this.direction === "initiator" &&
      this.opening &&
      this.authenticationProvider instanceof SessionTokenCredentialProvider &&
      this.authenticationProvider.storage != null;
    if (recheck) this.tokenRecheckPending = true;
    if (refused && !recheck && this.direction === "initiator") this.setState("authFailed", exception);
    this.readyReply?.triggerError(exception);
    if (!suppressSend) this.sendAuthData(EpAuthPacketMethod.ErrorTerminate, exception.message);
    if (refused && !recheck) this.close();
    else this.closeTransport();
  }

  private restartAuthenticationDeadline(): void {
    this.cancelAuthenticationDeadline();
    if (this.authenticationTimeoutMs <= 0) return;
    this.authenticationDeadline = setTimeout(() => {
      this.authenticationDeadline = undefined;
      if (this.authenticated) return;
      this.failAuthentication(
        new AsyncException(
          ErrorType.Management,
          ExceptionCode.Timeout,
          "Authentication did not complete before the configured deadline.",
        ),
        true,
      );
    }, this.authenticationTimeoutMs);
  }

  private cancelAuthenticationDeadline(): void {
    if (this.authenticationDeadline) clearTimeout(this.authenticationDeadline);
    this.authenticationDeadline = undefined;
  }

  private getAuthenticationSession(): AuthenticationSession {
    return {
      authenticationMode: this.authenticationMode,
      localHeaders: this.localHeaders,
      remoteHeaders: this.remoteHeaders,
      localIdentity: this.localIdentity,
      remoteIdentity: this.remoteIdentity,
      key: this.sessionKey,
      authenticated: this.authenticated,
      variables: this.variables,
      encryptionMode: this.encryptionMode,
      encryptionProvider: this.encryptionProvider,
      symetricCipher: this.symetricCipher,
      encryptionActive: this.encryptionActive,
      remoteMaximumPacketSize: this.remoteLimit(EpAuthPacketHeader.MaximumPacketSize),
      remoteMaximumAllocationSize: this.remoteLimit(EpAuthPacketHeader.MaximumAllocationSize),
      remoteMaximumCollectionItems: this.remoteLimit(EpAuthPacketHeader.MaximumCollectionItems),
      remoteMaximumTypeMetadataDepth: this.remoteLimit(EpAuthPacketHeader.MaximumTypeMetadataDepth),
      remoteMaximumEncryptedRecordSize: this.remoteLimit(
        EpAuthPacketHeader.MaximumEncryptedRecordSize,
      ),
    };
  }

  /** Current authenticated session, including the peer's advertised parser budgets. */
  get session(): AuthenticationSession {
    return this.getAuthenticationSession();
  }

  /**
   * The features the peer listed in its `Features` header (docs/protocol-compatibility.md):
   * what it answers or understands beyond the baseline. Empty until the handshake has read the
   * peer's headers, and for a peer that sent no such header.
   */
  get remoteFeatures(): ReadonlySet<number> {
    return this.peerFeatures;
  }

  /** Whether the peer listed `feature`. An optional feature is used only towards such a peer. */
  supports(feature: EpFeature | number): boolean {
    return this.peerFeatures.has(feature);
  }

  /** Never fails: a value that is no list of integers is an empty list. */
  private readPeerFeatures(): void {
    this.peerFeatures = readFeatures(this.remoteHeaders.get(EpAuthPacketHeader.Features));
  }

  private remoteLimit(header: EpAuthPacketHeader): number {
    const value = Number(this.remoteHeaders.get(header) ?? 0);
    return Number.isSafeInteger(value) && value >= 0 ? value : 0;
  }

  // ---- outbound ---------------------------------------------------------------

  /** Send a request and return a reply that settles when the peer responds. */
  sendRequest(action: EpPacketRequest, ...args: unknown[]): AsyncReply {
    // A call composes its tensors through the head-or-inline decision (docs/tensor-arguments.md).
    if (args.length === 1 && args[0] instanceof CallPayload) {
      const { onChunk } = args[0].options;
      return this.sendCall(action, args[0], () => (onChunk ? new AsyncReply().chunk(onChunk) : new AsyncReply()));
    }
    const reply = new AsyncReply();
    if (!this.isConnected) {
      reply.triggerError(
        new AsyncException(
          ErrorType.Management,
          ExceptionCode.HostNotReachable,
          "Connection is not available while the transport reconnects.",
        ),
      );
      return reply;
    }

    const callbackId = this.nextCallbackId();
    this.requests.set(callbackId, reply);
    this.runtimeMetrics?.sentRequest();
    try {
      this.send(EpPacket.composeRequest(action, callbackId, this.composeArgs(args)));
    } catch (error) {
      this.requests.delete(callbackId);
      if (error instanceof RemoteParserLimitException) {
        reply.triggerError(
          new AsyncException(ErrorType.Management, ExceptionCode.ParserLimitExceeded, error.message),
        );
      } else {
        // A browser WebSocket can become CLOSING between the isConnected check
        // above and the actual send. Convert that transport race into the same
        // asynchronous HostNotReachable result used for an ordinary close.
        reply.triggerError(
          new AsyncException(
            ErrorType.Management,
            ExceptionCode.HostNotReachable,
            error instanceof Error ? error.message : "Connection closed.",
          ),
        );
      }
    }
    return reply;
  }

  /**
   * The callback id of the next request: the id as it travels, a `UInt32`, by which the
   * pending request is kept (docs/tensor-arguments.md, "Implementation notes", TypeScript). It
   * wraps after 2^32 requests and skips ids still pending.
   */
  private nextCallbackId(): number {
    for (let tries = 0; tries < 0x1_0000_0000; tries++) {
      this.callbackCounter = (this.callbackCounter + 1) >>> 0;
      if (!this.requests.has(this.callbackCounter)) return this.callbackCounter;
    }
    throw new RangeError("Every callback id is pending.");
  }

  /**
   * Sends a request whose value is already composed, keeps it pending, and gives its callback
   * id with the reply.
   *
   * @throws when the connection is not available or the socket refuses the packet
   */
  private sendComposedRequest(action: EpPacketRequest, value: Uint8Array): { callbackId: number; reply: AsyncReply } {
    if (!this.isConnected) throw new Error("Connection is not available while the transport reconnects.");
    const reply = new AsyncReply();
    const callbackId = this.nextCallbackId();
    this.requests.set(callbackId, reply);
    this.runtimeMetrics?.sentRequest();
    try {
      this.send(EpPacket.composeRequest(action, callbackId, value));
    } catch (error) {
      this.requests.delete(callbackId);
      throw error;
    }
    return { callbackId, reply };
  }

  /** What the lease tables need of this connection (see {@link leases}). */
  private createLeaseHost(): LeaseHost {
    return {
      connection: this,
      // The side that opened the connection allocates even ids, the side that accepted it odd.
      parity: () => leaseParity(this.direction !== "responder"),
      isOpen: () => this.isConnected,
      unsentBytes: () => this.outstandingStateBytes,
      guardBound: () => this.stateHighMark,
      drainPollMs: () => EpConnection.StaleFlushPollMs,
      ownReadBound: () => {
        const parser = this.warehouse?.configuration.parser ?? this.defaultParserConfiguration;
        let bound = 0;
        const take = (limit: number, divisor: number): void => {
          if (limit > 0 && (bound === 0 || Math.floor(limit / divisor) < bound)) bound = Math.floor(limit / divisor);
        };
        take(parser.maximumAllocationSize, 1);
        take(parser.maximumPacketSize, 2);
        if (this.encryptionActive)
          take(
            this.warehouse?.configuration.encryption.maximumRecordSize ??
              this.defaultEncryptionConfiguration.maximumRecordSize,
            2,
          );
        return bound;
      },
      remoteAllocation: () => this.remoteLimit(EpAuthPacketHeader.MaximumAllocationSize),
      sendRequest: (action, value) => this.sendComposedRequest(action, value),
      forgetRequest: (callbackId) => {
        this.requests.delete(callbackId);
        this.orderedRequests.delete(callbackId);
        this.chunkDecodeQueues.delete(callbackId);
      },
      sendNotification: (action, value) => {
        this.runtimeMetrics?.sentNotification(false, false);
        this.send(EpPacket.composeNotification(action, value));
      },
      warehouseConfiguration: () => this.warehouse?.configuration,
    };
  }

  /** Invoke function `index` on the resource with `instanceId`, resolving its result. */
  invoke(instanceId: number, index: number, ...args: unknown[]): AsyncReply {
    // The member index is unsigned in the fewest bytes on the wire, as the resource id is.
    return this.sendRequest(EpPacketRequest.InvokeFunction, new CallPayload([u32(instanceId), u16(index)], args));
  }

  /**
   * As {@link invoke}, with the handle API (docs/tensor-arguments.md, "Caller", step 5): a
   * leased result resolves at once with a {@link TensorLease} in place of each leased tensor,
   * and nothing is read. The caller releases the handles.
   */
  invokeLeased(instanceId: number, index: number, ...args: unknown[]): AsyncReply {
    return this.invokeWith(instanceId, index, args, { leased: true });
  }

  /**
   * Invoke function `index` with the arguments in either form (an array, or a `Map` of
   * argument index to value) and the options of the call.
   */
  invokeWith(instanceId: number, index: number, args: unknown, options: EpCallOptions): AsyncReply {
    return this.sendRequest(
      EpPacketRequest.InvokeFunction,
      new CallPayload([u32(instanceId), u16(index)], args, options),
    );
  }

  /**
   * Invoke a `static` exported function `index` on TypeDef `typeId` — no resource instance
   * involved. When this connection holds the definition (it fetched it, for example with
   * {@link fetchTypeDefById}), the arguments are encoded by the declared types
   * (docs/declared-types.md); otherwise they are sent as they are.
   */
  staticCall(typeId: bigint, index: number, ...args: unknown[]): AsyncReply {
    return this.staticCallWith(typeId, index, args, {});
  }

  /** As {@link staticCall}, with the handle API of {@link invokeLeased}. */
  staticCallLeased(typeId: bigint, index: number, ...args: unknown[]): AsyncReply {
    return this.staticCallWith(typeId, index, args, { leased: true });
  }

  /** As {@link staticCall}, with the arguments in either form and the options of the call. */
  staticCallWith(typeId: bigint, index: number, args: unknown, options: EpCallOptions): AsyncReply {
    return this.sendRequest(EpPacketRequest.StaticCall, this.staticCallPayload(typeId, index, args, options));
  }

  /**
   * As {@link staticCall}, for a function that streams: the counterpart of {@link invokeStream}.
   * A stream called with `staticCall` cannot be iterated or pulled.
   */
  staticStreamCall<T = unknown>(
    streamMode: StreamMode,
    typeId: bigint,
    index: number,
    ...args: unknown[]
  ): AsyncStreamReply<T> {
    return this.staticStreamCallWith<T>(streamMode, typeId, index, args, {});
  }

  /** As {@link staticStreamCall}, with the arguments in either form and the options of the call. */
  staticStreamCallWith<T = unknown>(
    streamMode: StreamMode,
    typeId: bigint,
    index: number,
    args: unknown,
    options: EpCallOptions,
  ): AsyncStreamReply<T> {
    return this.sendStreamRequest<T>(
      streamMode,
      EpPacketRequest.StaticCall,
      this.staticCallPayload(typeId, index, args, options),
    );
  }

  private staticCallPayload(typeId: bigint, index: number, args: unknown, options: EpCallOptions): CallPayload {
    const fn = this.cachedTypeDefs.get(typeId)?.template.getFunctionByIndex(index);
    if (fn && options.forward !== true) args = encodeArguments(fn, castArguments(fn, args));
    return new CallPayload([u64(typeId), u16(index)], args, options);
  }

  /** The low bit of the lease ids the peer allocates. */
  private get peerLeaseParity(): LeaseParity {
    return leaseParity(this.direction === "responder");
  }

  /** The low bit of the lease ids this side allocates. */
  private get ownLeaseParity(): LeaseParity {
    return leaseParity(this.direction !== "responder");
  }

  /** The fields of a record as it is composed, for finding the tensors among them. */
  private readonly recordFields = (record: object): readonly string[] | null => {
    const received = receivedRecordType(record);
    if (received) return received.properties.map((property) => property.name);
    // A well-known record is known without a warehouse, so a client without one leases a large
    // `Values` of a QuantizedTensor.
    const builtIn = wellKnownTypeDefByType(record.constructor);
    if (builtIn) return builtIn.template.properties.map((property) => property.name);
    if (!this.warehouse) return null;
    try {
      const typeDef = this.warehouse.getLocalTypeDefByType(record.constructor) as LocalTypeDef;
      return typeDef.template.properties.map((property) => property.name);
    } catch {
      return null;
    }
  };

  /**
   * Sends a call (docs/tensor-arguments.md, "Caller"). Its tensors in positions 5 and 6 are
   * leased or inline by the sender's rule; a handle of another connection is loaded first and a
   * handle of this session is returned to its owner. The leases are registered before the
   * request is queued and end with the call, after its ending reply's returns to owner are
   * resolved. A caller that gives up (the reply fails here, by a timeout or a cancel, before
   * the node answers) ends them and sends `LeaseEnded`.
   */
  private sendCall<R extends AsyncReply>(
    action: EpPacketRequest,
    payload: CallPayload,
    makeReply: (callbackId: number) => R,
  ): R {
    let deadline: number | null;
    const { signal } = payload.options;
    try {
      deadline = callDeadline(payload.options.deadline);
      if (deadline === 0) throw deadlineExceeded(0);
      // A call cancelled before it is sent sends nothing (docs/call-deadline.md, "Cancel").
      if (signal?.aborted) throw callCancelled();
    } catch (error) {
      const reply = makeReply(0);
      reply.triggerError(AsyncException.from(error));
      return reply;
    }
    if (!this.isConnected) {
      const reply = makeReply(0);
      reply.triggerError(
        new AsyncException(
          ErrorType.Management,
          ExceptionCode.HostNotReachable,
          "Connection is not available while the transport reconnects.",
        ),
      );
      return reply;
    }

    const callbackId = this.nextCallbackId();
    const reply = makeReply(callbackId);
    const state: CallState = { action, call: {}, options: payload.options, pinned: [], deadline: null, sent: false };
    this.requests.set(callbackId, reply);
    this.calls.set(callbackId, state);
    if (deadline !== null) this.startCallDeadline(callbackId, reply, state, deadline);
    if (signal) this.watchCallSignal(callbackId, reply, state, signal);
    // A reply that fails here while the request is still pending is the caller giving up.
    reply.error(() => {
      if (this.requests.get(callbackId) === reply) this.giveUpCall(callbackId);
    });

    let args: unknown[] | Map<number, unknown>;
    try {
      args = callArguments(payload.args);
      // A QuantizedTensor argument that breaks a rule of its own fails the call here, before
      // anything is leased or sent; a relay forwards what it was given unchecked
      // (docs/tensor-quantized.md, "Validation").
      if (payload.options.forward !== true) validateQuantizedArguments(args);
    } catch (error) {
      this.requests.delete(callbackId);
      this.calls.delete(callbackId);
      reply.triggerError(AsyncException.from(error));
      return reply;
    }
    const keys = args instanceof Map ? [...args.keys()] : null;
    const values = args instanceof Map ? [...args.values()] : args;
    // The handles of this session among them are pinned now, not when the call is composed: a
    // release while other handles load waits for the call's end, as it would without them
    // (docs/tensor-arguments.md, "Caller", step 5).
    state.pinned = values.flatMap((value) =>
      leasePositions(value, this.recordFields).slots.flatMap(({ value: slot }) =>
        slot instanceof TensorLease && this.leases.isSessionHandle(slot) ? [slot] : [],
      ),
    );
    this.leases.pinHandles(state.pinned);
    this.loadForeignHandles(
      values,
      payload.options.forward === true,
      (loaded) => {
        if (this.requests.get(callbackId) !== reply) return; // given up, or closed, while loading
        this.composeCall(callbackId, reply, state, payload.target, keys, loaded);
      },
      (error) => {
        if (this.requests.get(callbackId) !== reply) return;
        this.requests.delete(callbackId);
        this.calls.delete(callbackId);
        this.endCallState(state);
        reply.triggerError(error);
      },
    );
    if (state.deadline) state.deadline.waited = true;
    return reply;
  }

  private composeCall(
    callbackId: number,
    reply: AsyncReply,
    state: CallState,
    target: unknown[],
    keys: number[] | null,
    values: unknown[],
  ): void {
    // The call's argument leases end, and its pins with them, on every path that fails it.
    const fail = (error: AsyncException): void => {
      this.requests.delete(callbackId);
      this.calls.delete(callbackId);
      this.endCallState(state);
      reply.triggerError(error);
    };

    let value: Uint8Array;
    let deadline: number | null = null;
    try {
      if (state.deadline) deadline = state.deadline.milliseconds;
      if (state.deadline?.waited) {
        // What is left, never less than there is: the node's clock may run longer than this side's.
        const left = Math.ceil(state.deadline.endsAt - monotonicNow());
        if (left <= 0) throw deadlineExceeded(state.deadline.milliseconds);
        deadline = state.deadline.milliseconds = Math.min(left, state.deadline.milliseconds);
      }
      const prepared = this.prepareLeases(
        values,
        { call: state.call },
        state.options.forward === true,
        state.options.countAgainst,
        undefined,
        state.options.onLeaseProgress,
      );
      // What is returned to its owner stays pinned until the call ends; the rest was pinned
      // only while the call waited for its loads.
      const early = state.pinned;
      state.pinned = prepared.returned;
      this.leases.pinHandles(state.pinned);
      this.leases.unpinHandles(early);
      const args = keys ? new Map(keys.map((key, i) => [key, prepared.values[i]])) : prepared.values;
      value = composeCallRequest(target, args, {
        warehouse: this.warehouse,
        connection: this,
        senderParity: this.ownLeaseParity,
        deadline,
      }).value;
    } catch (error) {
      fail(
        error instanceof AsyncException
          ? error
          : error instanceof RemoteParserLimitException
            ? new AsyncException(ErrorType.Management, ExceptionCode.ParserLimitExceeded, error.message)
            : new AsyncException(
                ErrorType.Management,
                ExceptionCode.HostNotReachable,
                error instanceof Error ? error.message : "Connection closed.",
              ),
      );
      return;
    }

    this.runtimeMetrics?.sentRequest();
    try {
      state.sent = true;
      this.send(EpPacket.composeRequest(state.action, callbackId, value));
    } catch (error) {
      // A browser WebSocket can become CLOSING between the isConnected check and the send.
      fail(
        new AsyncException(
          ErrorType.Management,
          ExceptionCode.HostNotReachable,
          error instanceof Error ? error.message : "Connection closed.",
        ),
      );
    }
  }

  /** Starts the timer of a call's deadline, which stops when the call resolves (docs/call-deadline.md, "Caller"). */
  private startCallDeadline(callbackId: number, reply: AsyncReply, state: CallState, milliseconds: number): void {
    const endsAt = monotonicNow() + milliseconds;
    const stopTimer = startDeadlineTimer(endsAt, () => {
      reply.triggerError(deadlineExceeded(state.deadline!.milliseconds));
      // A stream that was terminated here has no error to take, and is given up all the same.
      if (this.requests.get(callbackId) === reply) this.giveUpCall(callbackId);
    });
    state.deadline = { endsAt, milliseconds, waited: false, stopTimer };
    reply.onReady(stopTimer).error(stopTimer);
  }

  /**
   * Cancels a call when `signal` is aborted before it resolves (docs/call-deadline.md, "Cancel"):
   * it fails here with `Cancelled` and is given up, as at its deadline, and a call that was sent
   * and is not answered is ended at the node with `TerminateExecution`. Neither answer is waited
   * for: the call's is one to an id that is forgotten, and that of the request, `NotAllowed` from
   * a node that cancels only streams, is ignored.
   */
  private watchCallSignal(callbackId: number, reply: AsyncReply, state: CallState, signal: AbortSignal): void {
    const cancel = (): void => {
      const pending = this.requests.get(callbackId) === reply;
      reply.triggerError(callCancelled());
      // A stream that was terminated here has no error to take, and is given up all the same.
      if (this.requests.get(callbackId) === reply) this.giveUpCall(callbackId);
      if (!pending || !state.sent || !this.isConnected) return;
      try {
        this.sendRequest(EpPacketRequest.TerminateExecution, callbackId).error(() => undefined);
      } catch {
        /* the connection cannot send: the node is told nothing, as at a close */
      }
    };
    signal.addEventListener("abort", cancel, { once: true });
    const settled = (): void => signal.removeEventListener("abort", cancel);
    reply.onReady(settled).error(settled);
  }

  /**
   * The caller gives up a call (docs/tensor-arguments.md, "Caller", step 3): it is forgotten,
   * so a late reply is one to an unknown id, and its argument leases end with `LeaseEnded`, so
   * a node still loading them stops and never runs the function.
   */
  private giveUpCall(callbackId: number): void {
    const state = this.calls.get(callbackId);
    this.requests.delete(callbackId);
    this.calls.delete(callbackId);
    this.chunkDecodeQueues.delete(callbackId);
    if (!state) return;
    this.leases.endCallLeases(state.call, { giveUp: true });
    this.leases.unpinHandles(state.pinned);
  }

  /** The call ended with a reply or a failure: its argument leases end, with no packet. */
  private endCall(callbackId: number, failed = false): void {
    const state = this.calls.get(callbackId);
    if (!state) return;
    this.calls.delete(callbackId);
    // A reply that loads or decodes still counts; a stream terminated here takes no error.
    if (failed) state.deadline?.stopTimer();
    this.endCallState(state);
  }

  private endCallState(state: CallState): void {
    this.leases.endCallLeases(state.call);
    this.leases.unpinHandles(state.pinned);
    state.pinned = [];
  }

  /**
   * Loads the handles of other connections in positions 5 to 8 of a message, before it is
   * composed (docs/tensor-arguments.md, "Sender: head or inline", rule 4): each is then a
   * tensor like any other. A load that fails fails the message with `TransferFailed`, and
   * nothing is sent. A relay forwards them instead (`forward`). `then` runs at once when there
   * is nothing to load.
   */
  private loadForeignHandles(
    values: readonly unknown[],
    forward: boolean,
    then: (values: unknown[]) => void,
    fail: (error: AsyncException) => void,
  ): void {
    const positions = values.map((value) => leasePositions(value, this.recordFields));
    const loads: LeaseSlot[] = [];
    for (const { slots } of positions)
      for (const slot of slots) {
        const handle = slot.value;
        if (!(handle instanceof TensorLease) || forward || this.leases.isSessionHandle(handle)) continue;
        if (handle.isDead) {
          fail(leaseTransferFailed(`Lease ${handle.leaseId} belongs to a session that has closed.`));
          return;
        }
        loads.push(slot);
      }
    if (loads.length === 0) {
      then([...values]);
      return;
    }

    let remaining = loads.length;
    let failed = false;
    for (const slot of loads) {
      const handle = slot.value as TensorLease;
      handle.load().then(
        (tensor) => {
          if (failed) return;
          slot.replacement = tensor;
          if (--remaining === 0) then(positions.map((position) => position.rebuild()));
        },
        (error: AsyncException) => {
          if (failed) return;
          failed = true;
          fail(leaseTransferFailed(`Lease ${handle.leaseId} could not be loaded: ${error.message}`));
        },
      );
    }
  }

  /**
   * Decides, for the values of a message in positions 5 to 8, which tensors are leased
   * (docs/tensor-arguments.md, "Sender: head or inline"): a handle of this session is returned
   * to its owner; a relay's handle of another connection becomes a forwarding lease; a tensor
   * is leased by the rule of `chooseLeases`. The leases are registered here, before the message
   * is queued.
   *
   * @throws AsyncException `TransferFailed` for a handle that cannot be composed
   * @throws RemoteParserLimitException when the leases would pass this side's bounds
   */
  private prepareLeases(
    values: readonly unknown[],
    ownership: LeaseOwnership,
    forward: boolean,
    countAgainst?: EpConnection,
    converted?: ReadonlySet<Tensor | RaggedTensor>,
    onProgress?: (servedBytes: number, totalBytes: number) => void,
  ): { values: unknown[]; registered: number[]; returned: TensorLease[] } {
    const positions = values.map((value) => leasePositions(value, this.recordFields));
    const tensors: Array<{ slot: LeaseSlot; tensor: Tensor | RaggedTensor }> = [];
    const forwarded: LeaseSlot[] = [];
    // Sources are read on demand, so they are always heads (docs/file-transfer.md).
    const sourced: LeaseSlot[] = [];
    const returned: TensorLease[] = [];
    // The offsets of the heads of returned and forwarded handles: their `LeaseRef` carries them
    // inline, so they count in rules 2 and 6 as items with no elements.
    const handleOffsets: number[] = [];

    for (const { slots } of positions)
      for (const slot of slots) {
        const value = slot.value;
        if (value instanceof Tensor || value instanceof RaggedTensor) {
          tensors.push({ slot, tensor: value });
          continue;
        }
        if (value instanceof TensorSource) {
          // A source without elements has no head: it is the empty tensor it stands for.
          if (value.length === 0) slot.replacement = Tensor.zeros(value.element, value.shape);
          else sourced.push(slot);
          continue;
        }
        if (value.isDead)
          throw leaseTransferFailed(`Lease ${value.leaseId} belongs to a session that has closed.`);
        if (this.leases.isSessionHandle(value) && !value.isReleased && !value.isEnded) {
          // A return to owner: the owner's own id, and no element moves.
          slot.replacement = new LeaseRef(value.leaseId, value.head);
          returned.push(value);
          handleOffsets.push(value.head.ragged?.contentLength ?? 0);
          continue;
        }
        if (forward && !this.leases.isSessionHandle(value)) {
          forwarded.push(slot);
          handleOffsets.push(value.head.ragged?.contentLength ?? 0);
          continue;
        }
        // A handle released or ended here, or one of another connection: its loaded copy.
        const copy = value.isLoaded ? value.load<Tensor | RaggedTensor>().result : undefined;
        if (!(copy instanceof Tensor) && !(copy instanceof RaggedTensor))
          throw leaseTransferFailed(
            `Lease ${value.leaseId} is ${value.isReleased ? "released" : "ended"} and was not loaded; it cannot be sent.`,
          );
        tensors.push({ slot, tensor: copy });
      }

    // A ragged value is sized by its content length; its offsets stay inline when it is leased
    // (docs/tensor-ragged.md, "Leases").
    const plan = planLeases(
      [
        ...tensors.map(({ tensor }) => (tensor instanceof RaggedTensor ? tensor.values : tensor).data.byteLength),
        ...handleOffsets.map(() => 0),
      ],
      [...tensors.map(({ tensor }) => (tensor instanceof RaggedTensor ? tensor.offsetBytes : 0)), ...handleOffsets],
      {
        maximumAllocationSize: this.remoteLimit(EpAuthPacketHeader.MaximumAllocationSize),
        maximumPacketSize: this.remoteLimit(EpAuthPacketHeader.MaximumPacketSize),
        inlineTensorLimit: this.inlineTensorLimit,
      },
    );
    // Sender rule 6: the offsets do not fit, leased or not.
    if (plan.refused)
      throw new RemoteParserLimitException(
        "The offsets of the ragged values of the message pass the peer's limits, whatever is leased.",
      );
    const leased = plan.leased;
    const sources: Array<Tensor | RaggedTensor | TensorLease | TensorSource> = [];
    const targets: LeaseSlot[] = [];
    tensors.forEach(({ slot, tensor }, i) => {
      if (leased[i]) {
        sources.push(tensor);
        targets.push(slot);
      } else slot.replacement = tensor;
    });
    for (const slot of [...forwarded, ...sourced]) {
      sources.push(slot.value);
      targets.push(slot);
    }

    const ids =
      sources.length > 0 ? this.leases.registerOwnedLeases(sources, ownership, { countAgainst, converted, onProgress }) : [];
    targets.forEach((slot, i) => {
      const source = sources[i];
      slot.replacement = new LeaseRef(
        ids[i],
        source instanceof Tensor || source instanceof RaggedTensor ? TensorHead.of(source) : source.head,
      );
    });
    return { values: positions.map((position) => position.rebuild()), registered: ids, returned };
  }

  /**
   * Send a stream-flavored request: the callback id also drives
   * `PullStream`/`TerminateExecution`/`HaltExecution`/`ResumeExecution`
   * against the same remote invocation via the returned {@link AsyncStreamReply}.
   */
  sendStreamRequest<T = unknown>(
    streamMode: StreamMode,
    action: EpPacketRequest,
    ...args: unknown[]
  ): AsyncStreamReply<T> {
    const streamReply = (callbackId: number): AsyncStreamReply<T> =>
      new AsyncStreamReply<T>(
        streamMode,
        () => this.sendRequest(EpPacketRequest.PullStream, new PullPayload(callbackId)),
        () => this.sendRequest(EpPacketRequest.TerminateExecution, callbackId),
        () => this.sendRequest(EpPacketRequest.HaltExecution, callbackId),
        () => this.sendRequest(EpPacketRequest.ResumeExecution, callbackId),
      );
    if (args.length === 1 && args[0] instanceof CallPayload) return this.sendCall(action, args[0], streamReply);

    const callbackId = this.nextCallbackId();
    const reply = streamReply(callbackId);
    this.requests.set(callbackId, reply);
    this.runtimeMetrics?.sentRequest();
    try {
      this.send(EpPacket.composeRequest(action, callbackId, this.composeArgs(args)));
    } catch (error) {
      if (!(error instanceof RemoteParserLimitException)) throw error;
      this.requests.delete(callbackId);
      reply.triggerError(
        new AsyncException(ErrorType.Management, ExceptionCode.ParserLimitExceeded, error.message),
      );
    }
    return reply;
  }

  /** Invoke a streaming function `index` on the resource with `instanceId`. */
  invokeStream<T = unknown>(
    streamMode: StreamMode,
    instanceId: number,
    index: number,
    ...args: unknown[]
  ): AsyncStreamReply<T> {
    return this.invokeStreamWith<T>(streamMode, instanceId, index, args, {});
  }

  /** As {@link invokeStream}, with the arguments in either form and the options of the call. */
  invokeStreamWith<T = unknown>(
    streamMode: StreamMode,
    instanceId: number,
    index: number,
    args: unknown,
    options: EpCallOptions,
  ): AsyncStreamReply<T> {
    return this.sendStreamRequest<T>(
      streamMode,
      EpPacketRequest.InvokeFunction,
      new CallPayload([u32(instanceId), u16(index)], args, options),
    );
  }

  /**
   * Invoke function `index` with an already-shaped argument payload: an array of the arguments
   * in order, or a `Map` of argument index to value (sent as `TypedMap<UInt8, Dynamic>`); a
   * `TypedMap<UInt8, Dynamic>` or an `IndexedStructure` is taken as that indexed form.
   */
  invokeWithArguments(instanceId: number, index: number, args: unknown, options: EpCallOptions = {}): AsyncReply {
    return this.sendRequest(
      EpPacketRequest.InvokeFunction,
      new CallPayload([u32(instanceId), u16(index)], shapedArguments(args), options),
    );
  }

  /** Set property `index` on the resource with `instanceId`. */
  set(instanceId: number, index: number, value: unknown): AsyncReply {
    return this.sendRequest(EpPacketRequest.SetProperty, instanceId, u16(index), value);
  }

  /**
   * @internal Write a region of tensor property `index` (docs/tensor-region-writes.md). With
   * `baseAge` the node applies the write only if the property is still at that revision. The
   * reply is the revision the write was given.
   */
  sendSetPropertyRegion(
    instanceId: number,
    index: number,
    baseAge: number | bigint | undefined | null,
    offset: readonly number[],
    value: Tensor,
  ): AsyncReply<number> {
    return this.sendRequest(
      EpPacketRequest.SetPropertyRegion,
      u32(instanceId),
      u16(index),
      baseAge == null ? null : u64(BigInt(baseAge)),
      typedList(t.u32, [...offset]),
      value,
    ).then((revision) => asNumber(revision));
  }

  /**
   * @internal Read a region of tensor property `index` of an attached resource
   * (docs/tensor-large.md). The answer is handed over through the queue that orders the
   * notifications of this connection: a callback of the returned reply runs after every
   * modification that precedes the answer on the wire has been applied, and before any later
   * one is.
   */
  sendGetPropertyRegion(
    instanceId: number,
    index: number,
    offset: readonly number[],
    size: readonly number[],
  ): AsyncReply<TensorRegionRead> {
    const before = this.callbackCounter;
    const request = this.sendRequest(
      EpPacketRequest.GetPropertyRegion,
      u32(instanceId),
      u16(index),
      ...regionRequestTail(offset, size),
    );
    // A request that was sent has the newest callback id.
    if (this.callbackCounter !== before && this.requests.get(this.callbackCounter) === request)
      this.orderedRequests.add(this.callbackCounter);

    return request.then((reply) => {
      const args = Array.isArray(reply) ? (reply as unknown[]) : [];
      const region = args[1];
      // A ragged value decodes, and is refused before the region is looked at
      // (docs/tensor-ragged.md, "Heads").
      if (region instanceof RaggedTensor)
        throw new AsyncException(ErrorType.Management, ExceptionCode.ParseError, raggedRegionValueMessage(region));
      if (!(region instanceof Tensor))
        throw new AsyncException(
          ErrorType.Management,
          ExceptionCode.ParseError,
          "The reply to a region read carried no tensor.",
        );
      return { age: asNumber(args[0]), value: region };
    });
  }

  /**
   * Subscribe to event `index` on the resource with `instanceId` — required
   * before the server pushes `EventOccurred` notifications for events where
   * {@link RemoteEventDef.subscribable} is true (`autoDelivered` events are
   * pushed unconditionally and never need this). The server errors
   * (`AlreadyListened`) on a duplicate call for an already-subscribed event,
   * so callers must track subscription state themselves — see
   * {@link EpResource.on}, which does this per-event, ref-counted by listener
   * count, rather than sending on every call.
   */
  subscribe(
    instanceId: number,
    index: number,
    after: ResourceCursor = ResourceCursor.empty(),
  ): AsyncReply<ResourceCursor> {
    return this.sendRequest(
      EpPacketRequest.Subscribe,
      instanceId,
      u16(index),
      after.generation.data,
      u64(after.revision),
    ).then(async (result) => {
      // Historical subscriptions are replayed as EventOccurred notifications
      // immediately before the Completed reply. Notification values may now
      // require asynchronous resource resolution, so preserve the original
      // await contract: once subscribe()/onFromAsync() resolves, all replayed
      // entries that preceded its reply have already reached listeners.
      const replayBarrier = this.notificationQueue;
      await replayBarrier;
      const values = result as unknown[];
      return cursorFromWire(values[0], values[1]);
    }) as AsyncReply<ResourceCursor>;
  }

  /** Unsubscribe from event `index` on the resource with `instanceId`. See {@link subscribe}. */
  unsubscribe(instanceId: number, index: number): AsyncReply {
    return this.sendRequest(EpPacketRequest.Unsubscribe, instanceId, u16(index));
  }

  /** Query retained property changes and event occurrences without changing subscriptions. */
  queryResourceJournal(
    instanceId: number,
    query: ResourceJournalQuery = {},
  ): AsyncReply<ResourceJournalPage> {
    const after = query.after ?? ResourceCursor.empty();
    return this.sendRequest(
      EpPacketRequest.QueryResourceJournal,
      instanceId,
      after.generation.data,
      u64(after.revision),
      query.throughRevision == null ? null : u64(query.throughRevision),
      query.fromTime ?? null,
      query.toTime ?? null,
      query.kind == null ? null : u8(query.kind),
      query.memberIndex == null ? null : u16(query.memberIndex),
      query.limit ?? 1_000,
      query.state === true,
    ).then((result) => {
      const values = result as unknown[];
      const rawEntries = (values[8] as unknown[] | undefined) ?? [];
      return {
        oldestAvailable: cursorFromWire(values[0], values[1]),
        highWatermark: cursorFromWire(values[2], values[3]),
        next: cursorFromWire(values[4], values[5]),
        cursorExpired: Boolean(values[6]),
        hasMore: Boolean(values[7]),
        entries: rawEntries.map((raw) => {
          const entry = raw as unknown[];
          const kind = asNumber(entry[3]) as ResourceJournalEntryKind;
          return {
            cursor: cursorFromWire(entry[0], entry[1]),
            recordedAt: asDate(entry[2]) ?? new Date(0),
            kind,
            memberIndex: memberIndexFromWire(entry[4]),
            value: journalValueFromWire(kind, entry[5]),
          };
        }),
      };
    }) as AsyncReply<ResourceJournalPage>;
  }

  /** Resolve a resource path to a {@link ResourceId} reference. */
  getResourceIdByLink(link: string): AsyncReply<ResourceId> {
    return this.sendRequest(EpPacketRequest.GetResourceIdByLink, link).then((value) =>
      value instanceof ResourceId ? value : new ResourceId(false, asNumber(value))
    ) as AsyncReply<ResourceId>;
  }

  /** Stop receiving notifications for a resource on this connection (it keeps living for other subscribers). */
  detach(instanceId: number): AsyncReply {
    // A detached proxy is no longer part of this connection's live working
    // set. Remove it before attempting the wire request so an explicit release
    // made while disconnected cannot be restored by reconnect(). The old
    // server-side subscription disappears with that closed transport anyway.
    const detached = this.attachedResources.get(instanceId);
    if (detached) detached.attached = false;
    this.attachedResources.delete(instanceId);
    if (!this.isConnected) return AsyncReply.fromResult(undefined);
    return this.sendRequest(EpPacketRequest.DetachResource, instanceId);
  }

  /** Rename a resource (single path segment — no `/`). */
  moveResource(instanceId: number, newName: string): AsyncReply {
    return this.sendRequest(EpPacketRequest.MoveResource, instanceId, newName);
  }

  /** Remove a resource from the peer's warehouse. */
  deleteResource(instanceId: number): AsyncReply {
    return this.sendRequest(EpPacketRequest.DeleteResource, instanceId);
  }

  /**
   * Create a resource of a type already registered on the peer's warehouse.
   * `properties` is keyed by wire property index; replies with the new
   * resource's instance id.
   */
  createResource(
    path: string,
    typeIdOrName: bigint | string,
    properties?: Map<number, unknown>,
    attributes?: Map<string, unknown>,
  ): AsyncReply<number> {
    return this.sendRequest(
      EpPacketRequest.CreateResource,
      path,
      typeof typeIdOrName === "bigint" ? u64(typeIdOrName) : typeIdOrName,
      // Keyed by member index, which is 16 bits wide.
      typedMap(
        t.u16,
        t.dynamic,
        properties ?? new Map<number, unknown>(),
      ),
      attributes ?? new Map<string, unknown>(),
    ).then((reply) => Number(reply));
  }

  /**
   * Resolve a resource path and attach each visible child returned by the
   * peer. Distinct from {@link getResourceIdByLink}, which resolves only the
   * requested link's numeric id.
   */
  queryResources(path: string): AsyncReply<EpResource[]> {
    return this.sendRequest(EpPacketRequest.Query, path).then(
      (reply) => (reply as EpResource[]) ?? [],
    );
  }

  /** Bulk-fetch a resource type's full TypeDef dependency graph in one round trip. */
  fetchLinkedTypeDefs(path: string): AsyncReply<RemoteTypeDef[]> {
    return this.sendRequest(EpPacketRequest.LinkTypeDefs, path).then(async (reply) => {
      const payloads = (reply as unknown[]) ?? [];
      const results: RemoteTypeDef[] = [];
      for (const p of payloads) {
        const data = this.expectTypeDefPayload(p, "LinkTypeDefs did not return raw TypeDef payloads.");
        // A well-known definition is built in: nothing is taken from a peer's copy of it.
        if (isWellKnownTypeDefId(readTypeDefPayloadId(data, this.warehouse))) continue;
        results.push(await this.parseTypeDefPayload(data, null));
      }
      return results;
    });
  }

  /** Fetch and parse the runtime TypeDef for a remote resource id. */
  fetchTypeDefByResourceId(instanceId: number): AsyncReply<RemoteTypeDef> {
    return this.sendRequest(EpPacketRequest.TypeDefByResourceId, instanceId).then((reply) => {
      const data = this.expectTypeDefPayload(
        reply,
        "TypeDefByResourceId did not return a raw TypeDef payload.",
      );
      return this.parseTypeDefPayload(data, null);
    });
  }

  /** Fetch and parse a runtime TypeDef by its remote TypeDef id. */
  fetchTypeDefById(typeDefId: bigint): AsyncReply<RemoteTypeDef> {
    return this.fetchTypeDef(typeDefId, null);
  }

  /** How long connection establishment waits for the node to answer `SyncTypeDefs`. */
  static typeDefSyncTimeoutMs = 15_000;

  /**
   * Validates the warehouse's cached definitions for this domain with the node and brings the
   * cache and this connection's id map in line with the answer. Never fails: a cache the node
   * could not validate is dropped and definitions are fetched lazily, as without a cache.
   */
  private async syncTypeDefCache(): Promise<void> {
    const warehouse = this.warehouse;
    if (!warehouse) return;

    const domain = this.domain;
    const cached = warehouse
      .getCachedRemoteTypeDefs(domain)
      .filter(
        (definition) =>
          definition.id !== 0n && definition.name !== "" && !isWellKnownTypeDefId(definition.id),
      );
    if (cached.length === 0) return;

    const entries = cached.map((definition) => {
      const entry = new TypeDefCacheEntry();
      entry.id = definition.id;
      entry.name = definition.name;
      entry.kind = definition.kind;
      entry.version = definition.version;
      entry.signature = definition.signature;
      return toIndexedMap(entry);
    });

    try {
      // Bounded: a node that predates the request ignores it, and connection establishment must
      // not wait forever for an answer that never comes.
      const reply = await withTimeout(
        this.sendRequest(EpPacketRequest.SyncTypeDefs, entries),
        EpConnection.typeDefSyncTimeoutMs,
        "The node did not answer SyncTypeDefs.",
      );
      await this.applyTypeDefSync(cached, readTypeDefSyncInfo(reply));
    } catch {
      warehouse.clearRemoteTypeDefs(domain);
      this.cachedTypeDefs.clear();
    }
  }

  private async applyTypeDefSync(
    requested: RemoteTypeDef[],
    answer: TypeDefSyncInfo,
  ): Promise<void> {
    const warehouse = this.warehouse!;
    // An id in the range of well-known definitions is never a cached definition: a move or an
    // update to one drops the definition, and its bytes are never parsed.
    const reserved = (oldId: bigint, newId: bigint) => isWellKnownTypeDefId(oldId) || isWellKnownTypeDefId(newId);
    // An update carries the definition under its new id (docs/typedef-sync.md). The id inside its
    // bytes is read first, as every other definition reply is: one in the range, one other than
    // the new id, or bytes whose id cannot be read drop the definition unparsed.
    const refusedUpdate = (update: TypeDefSyncInfo["updated"][number]): boolean => {
      if (reserved(update.oldId, update.newId)) return true;
      try {
        const payloadId = readTypeDefPayloadId(update.definition, warehouse);
        return isWellKnownTypeDefId(payloadId) || payloadId !== update.newId;
      } catch {
        return true;
      }
    };
    const info: TypeDefSyncInfo = {
      moved: answer.moved.filter((move) => !reserved(move.oldId, move.newId)),
      updated: answer.updated.filter((update) => !refusedUpdate(update)),
      removed: [
        ...answer.removed,
        ...answer.moved.filter((move) => reserved(move.oldId, move.newId)).map((move) => move.oldId),
        ...answer.updated.filter(refusedUpdate).map((update) => update.oldId),
      ],
    };
    const moves: Array<readonly [bigint, bigint]> = [
      ...info.moved.map((move) => [move.oldId, move.newId] as const),
      ...info.updated.map((update) => [update.oldId, update.newId] as const),
    ];

    // Layouts and templates of the definitions about to change in place, taken before the change.
    const before = new Map<RemoteTypeDef, { layout: TypeDefLayout; template: TypeDef }>();
    const targets: Array<{ definition: RemoteTypeDef; definitionBytes: Uint8Array; newId: bigint }> = [];
    for (const update of info.updated) {
      const definition = requested.find((candidate) => candidate.id === update.oldId);
      if (!definition) continue;
      before.set(definition, { layout: definition.captureLayout(), template: definition.template });
      targets.push({ definition, definitionBytes: update.definition, newId: update.newId });
    }

    // Resources whose type the node no longer serves; their compiled members then fail clearly.
    const removedTemplates = new Set(
      requested.filter((definition) => info.removed.includes(definition.id)).map((d) => d.template),
    );

    warehouse.applyRemoteTypeDefIdChanges(this.domain, requested, info.removed, moves);

    // This connection's id map is exactly the validated definitions under the ids the node uses
    // now. Built before any definition is parsed, so references between definitions resolve to
    // the existing objects and never need an id patch.
    this.cachedTypeDefs.clear();
    for (const definition of warehouse.getCachedRemoteTypeDefs(this.domain))
      if (!isWellKnownTypeDefId(definition.id)) this.cachedTypeDefs.set(definition.id, definition);

    await Promise.all(
      targets.map(({ definition, definitionBytes, newId }) =>
        RemoteTypeDef.parseAsyncInto(
          definition,
          definitionBytes,
          this.warehouse,
          this.valueResolver,
          [newId],
        ),
      ),
    );

    // Resources already attached (a reconnect keeps them) follow their members by name.
    for (const resource of this.attachedResources.values()) {
      if (resource.remoteTemplate && removedTemplates.has(resource.remoteTemplate))
        resource.definitionRemoved = true;
      for (const [definition, previous] of before) {
        if ((resource.remoteTemplate ?? resource.typeDef) !== previous.template) continue;
        resource.rebindDefinition(previous.layout, definition.template);
        break;
      }
    }
  }

  /** Batch-resolve full class names to their remote TypeDef ids. */
  getTypeDefIds(fullNames: string[]): AsyncReply<bigint[]> {
    return this.sendRequest(EpPacketRequest.TypeDefIdsByNames, fullNames).then((reply) => {
      if (!Array.isArray(reply))
        throw new AsyncException(
          ErrorType.Management,
          ExceptionCode.ParseError,
          "TypeDefIdsByNames did not return an id array.",
        );
      return reply.map(asBigInt);
    });
  }

  /** Fetch and parse a runtime TypeDef by id, resolving cyclic remote TypeDef references. */
  fetchTypeDef(
    typeDefId: bigint,
    requestSequence: readonly bigint[] | null = null,
  ): AsyncReply<RemoteTypeDef> {
    // A well-known definition is built in and never fetched (docs/tensor-quantized.md).
    if (isWellKnownTypeDefId(typeDefId)) return failedReply<RemoteTypeDef>(wellKnownPayloadError(typeDefId));
    const cached = this.cachedTypeDefs.get(typeDefId);
    if (cached) return AsyncReply.fromResult(cached);

    const needed = this.neededTypeDefs.get(typeDefId);
    const requestInfo = this.typeDefRequests.get(typeDefId);
    const parent =
      requestSequence && requestSequence.length > 0
        ? requestSequence[requestSequence.length - 1]
        : undefined;

    if (requestInfo) {
      if (needed && requestSequence?.includes(typeDefId))
        return AsyncReply.fromResult(needed);

      if (needed && this.hasTypeDefWaitForCycle(typeDefId, requestSequence))
        return AsyncReply.fromResult(needed);

      if (parent != null) this.addTypeDefFetchBlock(parent, typeDefId);
      return requestInfo.reply;
    }

    const newSequence = requestSequence ? [...requestSequence, typeDefId] : [typeDefId];
    const reply = new AsyncReply<RemoteTypeDef>();
    this.typeDefRequests.set(typeDefId, { reply, requestSequence: newSequence });

    if (parent != null) this.addTypeDefFetchBlock(parent, typeDefId);

    this.sendRequest(EpPacketRequest.TypeDefById, u64(typeDefId))
      .onReady((result) => {
        void (async () => {
          try {
            const data = this.expectTypeDefPayload(
              result,
              "TypeDefById did not return a raw TypeDef payload.",
            );
            const typeDef = await this.finishTypeDefRequest(typeDefId, data, newSequence);
            reply.trigger(typeDef);
          } catch (e) {
            this.typeDefRequests.delete(typeDefId);
            this.neededTypeDefs.delete(typeDefId);
            this.clearTypeDefFetchNode(typeDefId);
            reply.triggerError(AsyncException.from(e));
          }
        })();
      })
      .error((ex) => {
        this.typeDefRequests.delete(typeDefId);
        this.clearTypeDefFetchNode(typeDefId);
        reply.triggerError(ex);
      });

    return reply;
  }

  private expectTypeDefPayload(value: unknown, message: string): Uint8Array {
    if (value instanceof Uint8Array) return value;
    throw new AsyncException(ErrorType.Management, ExceptionCode.ParseError, message);
  }

  private parseTypeDefPayload(
    data: Uint8Array,
    requestSequence: readonly bigint[] | null,
  ): AsyncReply<RemoteTypeDef> {
    const typeDefId = readTypeDefPayloadId(data, this.warehouse);
    if (isWellKnownTypeDefId(typeDefId))
      return failedReply<RemoteTypeDef>(wellKnownPayloadError(typeDefId));
    const cached = this.cachedTypeDefs.get(typeDefId);
    if (cached) return AsyncReply.fromResult(cached);

    const pending = this.typeDefRequests.get(typeDefId);
    if (pending) return pending.reply;

    const newSequence = requestSequence ? [...requestSequence, typeDefId] : [typeDefId];
    const reply = new AsyncReply<RemoteTypeDef>();
    this.typeDefRequests.set(typeDefId, { reply, requestSequence: newSequence });

    void (async () => {
      try {
        const typeDef = await this.finishTypeDefRequest(typeDefId, data, newSequence);
        reply.trigger(typeDef);
      } catch (e) {
        reply.triggerError(AsyncException.from(e));
      }
    })();

    return reply;
  }

  private async finishTypeDefRequest(
    typeDefId: bigint,
    data: Uint8Array,
    requestSequence: readonly bigint[],
  ): Promise<RemoteTypeDef> {
    const placeholder = this.neededTypeDefs.get(typeDefId) ?? new RemoteTypeDef();
    this.neededTypeDefs.set(typeDefId, placeholder);
    try {
      // A reply that carries a well-known definition is never parsed or cached per domain.
      const answered = readTypeDefPayloadId(data, this.warehouse);
      if (isWellKnownTypeDefId(answered)) throw wellKnownPayloadError(answered);
      const typeDef = await RemoteTypeDef.parseAsyncInto(
        placeholder,
        data,
        this.warehouse,
        this.valueResolver,
        requestSequence,
      );
      this.cachedTypeDefs.set(typeDefId, typeDef);
      if (typeDef.id !== typeDefId) this.cachedTypeDefs.set(typeDef.id, typeDef);
      this.warehouse?.cacheRemoteTypeDef(this.domain, typeDef);
      return typeDef;
    } finally {
      this.typeDefRequests.delete(typeDefId);
      this.neededTypeDefs.delete(typeDefId);
      this.clearTypeDefFetchNode(typeDefId);
    }
  }

  private addTypeDefFetchBlock(parent: bigint, child: bigint): void {
    let children = this.typeDefsFetchBlockedOn.get(parent);
    if (!children) {
      children = new Set<bigint>();
      this.typeDefsFetchBlockedOn.set(parent, children);
    }
    children.add(child);
  }

  private clearTypeDefFetchNode(typeDefId: bigint): void {
    this.typeDefsFetchBlockedOn.delete(typeDefId);
    for (const children of this.typeDefsFetchBlockedOn.values())
      children.delete(typeDefId);
  }

  private hasTypeDefWaitForCycle(
    typeDefId: bigint,
    requestSequence: readonly bigint[] | null,
  ): boolean {
    if (!requestSequence || requestSequence.length === 0) return false;

    const chain = new Set(requestSequence);
    const visited = new Set<bigint>();
    const stack = [typeDefId];
    while (stack.length > 0) {
      const current = stack.pop();
      if (current == null) continue;
      if (visited.has(current)) continue;
      visited.add(current);

      const children = this.typeDefsFetchBlockedOn.get(current);
      if (!children) continue;

      for (const child of children) {
        if (chain.has(child)) return true;
        stack.push(child);
      }
    }
    return false;
  }

  /**
   * Resolve and attach a remote resource by its path on this connection. When
   * `typeDef` is omitted, its TypeDef is fetched from the server first (one
   * extra round trip) — mirrors dotnet's `Get<T>`, which never needs a
   * caller-supplied type because C# generates the proxy dynamically.
   */
  get<T extends EpResource = EpResource>(
    path: string,
    target?: EpResourceAttachTarget<T>,
  ): AsyncReply {
    return this.getResourceIdByLink(path).then((resourceRef) => {
      const instanceId = toInstanceId(resourceRef);
      if (instanceId == null)
        throw new AsyncException(
          ErrorType.Management,
          ExceptionCode.ResourceNotFound,
          `Remote resource '${path}' was not found.`,
        );
      return this.attach(instanceId, target);
    });
  }

  /** .NET-compatible alias for {@link get}. */
  Get<T extends EpResource = EpResource>(
    path: string,
    target?: EpResourceAttachTarget<T>,
  ): AsyncReply {
    return this.get(path, target);
  }

  // ---- session tokens (docs/session-token.md) ------------------------------------------------

  /**
   * Open the socket and authenticate. When a token login is refused and the token's provider
   * has storage, the storage is read once more: a different token there (another tab renewed or
   * signed in) is tried. When that fails too, or there is none, the token is deleted from the
   * storage and from the provider, and the connection ends in `authFailed`.
   */
  private async openAuthenticated(url: string, useEsiurDefaultPort: boolean): Promise<void> {
    try {
      await this.openClientSocket(url, useEsiurDefaultPort);
      return;
    } catch (error) {
      if (!this.tokenRecheckPending) throw error;
      this.tokenRecheckPending = false;
      const provider = this.authenticationProvider as SessionTokenCredentialProvider;
      const failed = provider.token;
      let stored: SessionToken | null = null;
      try {
        stored = await provider.storage!.load();
      } catch {
        /* unreadable storage: nothing else to try */
      }
      if (!stored || stored.sameAs(failed))
        return this.abandonToken(provider, failed, AsyncException.from(error));
      provider.token = stored;
      try {
        await this.openClientSocket(url, useEsiurDefaultPort);
      } catch (second) {
        if (!this.tokenRecheckPending) throw second;
        this.tokenRecheckPending = false;
        return this.abandonToken(provider, stored, AsyncException.from(second));
      }
    }
  }

  /** The end of a refused token: deleted, and the connection in `authFailed`. */
  private async abandonToken(
    provider: SessionTokenCredentialProvider,
    failed: SessionToken | null,
    error: AsyncException,
  ): Promise<never> {
    try {
      // Only the token that failed: one another tab stored meanwhile is left for it.
      const stored = await provider.storage!.load();
      if (!stored || stored.sameAs(failed)) await provider.storage!.remove();
    } catch {
      /* the storage is the application's; a failure there does not change the outcome */
    }
    if (!provider.token || provider.token.sameAs(failed)) provider.token = null;
    this.setState("authFailed", error);
    this.close();
    throw error;
  }

  /**
   * Make later reconnects of this connection use a session token instead of the credentials it
   * was opened with, typically right after {@link requestToken} on a password session: the
   * password provider is dropped and the connection keeps no reference to it. The session stays
   * as it is; only the next handshake changes.
   */
  useSessionToken(provider: SessionTokenCredentialProvider): void {
    this.authenticationProvider = provider;
    this.authenticationProtocol = provider.defaultName;
    this.authenticationMode = AuthenticationMode.InitializerIdentity;
    this.scheduleTokenRenewal();
  }

  /** The token provider of this connection, if it connects with one. */
  get sessionTokenProvider(): SessionTokenCredentialProvider | undefined {
    return this.authenticationProvider instanceof SessionTokenCredentialProvider
      ? this.authenticationProvider
      : undefined;
  }

  /** Whether the current session was opened with a session token. */
  get sessionOpenedWithToken(): boolean {
    return this.openedWithToken;
  }

  /**
   * Ask the node for a session token (`Token` Issue) and compute its secret from this session's
   * key. Keep it (a {@link SessionTokenStorage}) and connect with it later through a
   * {@link SessionTokenCredentialProvider}: the password is then no longer needed.
   *
   * Fails with `NotSupported`, sending nothing, when the node does not list `SessionToken`.
   * @throws RangeError at once for a lifetime that is not positive or a label over 128 characters.
   */
  requestToken(options: { lifetimeSeconds?: number | null; label?: string | null } = {}): AsyncReply<SessionToken> {
    let seconds: number | null = null;
    if (options.lifetimeSeconds != null) {
      const lifetime = options.lifetimeSeconds;
      if (typeof lifetime !== "number" || Number.isNaN(lifetime) || lifetime <= 0)
        throw new RangeError("A token lifetime must be a positive number of seconds.");
      seconds = Math.min(0xffffffff, Math.ceil(lifetime));
    }
    const label = options.label ?? null;
    if (label != null && label.length > MAXIMUM_TOKEN_LABEL_LENGTH)
      throw new RangeError(`A token label is at most ${MAXIMUM_TOKEN_LABEL_LENGTH} characters.`);
    return this.sendTokenRequest(TokenAction.Issue, seconds == null ? null : u32(seconds), label);
  }

  /**
   * Replace the token this session was opened with by a new one (`Token` Renew), with the same
   * label, attributes and lifetime; the old one stops working. The new secret is computed from
   * this session's key. The connection's {@link SessionTokenCredentialProvider} (and its storage)
   * gets the new token, so reconnects use it.
   */
  renewToken(): AsyncReply<SessionToken> {
    return this.sendTokenRequest(TokenAction.Renew, null, undefined);
  }

  /**
   * Revoke a token of this session's account (`Token` Revoke); with no id, the token this session
   * was opened with, which signs out: the provider's token is cleared, the storage's deleted, and
   * this connection closes (the node closes it too). Resolves with the number revoked, 0 or 1.
   */
  revokeToken(id: string | null = null): AsyncReply<number> {
    const reply = new AsyncReply<number>();
    if (!this.supports(EpFeature.SessionToken)) {
      reply.triggerError(tokensNotSupported());
      return reply;
    }
    const provider = this.sessionTokenProvider;
    const own = provider?.token ?? null;
    const signsOut = own != null && this.openedWithToken && (id == null || id === own.id);
    this.sendRequest(EpPacketRequest.Token, u8(TokenAction.Revoke), id).then(
      (result: unknown) => {
        const count = Array.isArray(result) ? result[0] : undefined;
        if (typeof count !== "number" && typeof count !== "bigint") {
          reply.triggerError(malformedTokenReply("the count is missing"));
          return;
        }
        const finish = () => {
          if (signsOut) {
            this.clearTokenRenewal();
            this.close();
          }
          reply.trigger(Number(count));
        };
        if (provider && own && (id == null || id === own.id) && provider.token === own) {
          provider.token = null;
          Promise.resolve()
            .then(() => provider.storage?.remove())
            .catch(() => undefined)
            .then(finish);
        } else finish();
      },
      (error: AsyncException) => reply.triggerError(error),
    );
    return reply;
  }

  private sendTokenRequest(action: TokenAction, argument: unknown, label: string | null | undefined): AsyncReply<SessionToken> {
    const reply = new AsyncReply<SessionToken>();
    if (!this.supports(EpFeature.SessionToken)) {
      reply.triggerError(tokensNotSupported());
      return reply;
    }
    // The node derives the secret from the key of this session as it is when the request
    // arrives; the copy is of the same key, and is overwritten once the secret is made.
    const key = this.sessionKey ? this.sessionKey.slice() : null;
    const request =
      label === undefined
        ? this.sendRequest(EpPacketRequest.Token, u8(action), argument)
        : this.sendRequest(EpPacketRequest.Token, u8(action), argument, label);
    request.then(
      (result: unknown) => {
        let secret: Uint8Array | null = null;
        let idBytes: Uint8Array | null = null;
        try {
          if (!key || key.length === 0) {
            reply.triggerError(
              new AsyncException(
                ErrorType.Management,
                ExceptionCode.AccessDenied,
                "This session has no session key to derive a token from.",
              ),
            );
            return;
          }
          const items = Array.isArray(result) ? result : [];
          const id = items[0];
          const expiry = items[1];
          idBytes = decodeSessionTokenId(id);
          if (!idBytes) throw new Error("The token id is not 22 characters of base64url.");
          if (!(expiry instanceof Date)) throw new Error("The expiry is not a DateTime.");
          secret = deriveSessionTokenSecret(key, idBytes);
          const token = new SessionToken(id as string, secret, expiry);
          const provider = this.sessionTokenProvider;
          if (action === TokenAction.Renew && provider) {
            provider.token = token;
            this.scheduleTokenRenewal();
            Promise.resolve()
              .then(() => provider.storage?.save(token))
              .catch(() => undefined)
              .then(() => reply.trigger(token));
            return;
          }
          reply.trigger(token);
        } catch (error) {
          reply.triggerError(malformedTokenReply(error instanceof Error ? error.message : String(error)));
        } finally {
          secret?.fill(0);
          idBytes?.fill(0);
          key?.fill(0);
        }
      },
      (error: AsyncException) => {
        key?.fill(0);
        reply.triggerError(error);
      },
    );
    return reply;
  }

  /**
   * With a provider that asks for it ({@link SessionTokenCredentialOptions.autoRenew}), renew the
   * token of a session opened with it once less than a fifth of its lifetime is left.
   */
  private scheduleTokenRenewal(): void {
    this.clearTokenRenewal();
    const provider = this.sessionTokenProvider;
    const token = provider?.token;
    if (!provider?.autoRenew || !token || !this.openedWithToken || this.connectionState !== "ready") return;
    const received = token.received.getTime();
    const lifetime = token.expiry.getTime() - received;
    if (lifetime <= 0) return;
    const delay = Math.max(0, received + lifetime * 0.8 - Date.now());
    // setTimeout holds at most 2^31 - 1 ms (about 24.8 days): a longer wait is taken in steps.
    const step = Math.min(delay, 0x7fffffff);
    this.tokenRenewalTimer = setTimeout(() => {
      this.tokenRenewalTimer = undefined;
      if (step < delay) {
        this.scheduleTokenRenewal();
        return;
      }
      if (provider.token !== token || this.connectionState !== "ready" || !this.openedWithToken) return;
      // A renewal that fails leaves the token as it is: it works until it expires.
      this.renewToken().then(
        () => undefined,
        () => undefined,
      );
    }, step);
    (this.tokenRenewalTimer as { unref?: () => void }).unref?.();
  }

  private clearTokenRenewal(): void {
    if (this.tokenRenewalTimer) clearTimeout(this.tokenRenewalTimer);
    this.tokenRenewalTimer = undefined;
  }

  /** Reopen the WebSocket session and reattach all known remote resources. */
  reconnect(): AsyncReply<boolean> {
    if (!this.reconnectUrl) {
      const reply = new AsyncReply<boolean>();
      reply.triggerError(
        new AsyncException(ErrorType.Management, ExceptionCode.HostNotReachable, "No reconnect URL."),
      );
      return reply;
    }
    if (this.reconnectReply) return this.reconnectReply;
    if (this.opening) {
      // The first open is still in progress: its outcome is the answer.
      const opened = new AsyncReply<boolean>();
      this.untilReady().then(() => opened.trigger(true), (error) => opened.triggerError(AsyncException.from(error)));
      return opened;
    }

    const reply = new AsyncReply<boolean>();
    this.reconnectReply = reply;
    this.clearReconnectTimer();
    // From closed or authFailed a manual reconnect is a new open; from offline the connection
    // stays offline until it is back.
    if (this.connectionState !== "offline") this.setState("connecting");
    this.opening = true;
    // The session it replaces, if one is open, ends first: its requests fail and nothing of it
    // reaches the new one.
    this.closeSocket();
    this.manualClose = false;
    (async () => {
      const started = nowMs();
      try {
        await this.openAuthenticated(
          this.reconnectUrl!,
          this.reconnectUsesEsiurDefaultPort,
        );
        const connected = nowMs();
        await this.restoreAttachedResources();
        this.requireConnected();
        const finished = nowMs();
        this.lastReconnectMetrics = {
          connectMs: connected - started,
          reattachMs: finished - connected,
          recoveryMs: finished - started,
          restoredResources: this.lastRestoreStats.restored,
          failedResources: this.lastRestoreStats.failed,
        };
        this.opening = false;
        if (this.reconnectReply === reply) this.reconnectReply = undefined;
        this.completedReconnects++;
        this.setState("ready");
        this.onReconnected.emit(this.lastReconnectMetrics);
        reply.trigger(true);
      } catch (e) {
        this.opening = false;
        if (this.reconnectReply === reply) this.reconnectReply = undefined;
        const error = AsyncException.from(e);
        this.failedAttempts++;
        if (this.connectionState === "authFailed") {
          this.onReconnectFailed.emit({ error, attempt: this.failedAttempts });
        } else if (this.shouldAutoReconnect() && this.failedAttempts < this.maximumAttempts()) {
          this.closeTransport();
          this.onReconnectFailed.emit({ error, attempt: this.failedAttempts, nextDelay: this.nextReconnectDelay() });
          this.scheduleReconnect(error);
        } else {
          this.onReconnectFailed.emit({ error, attempt: this.failedAttempts });
          this.manualClose = true;
          this.closeTransport();
          this.setState("closed", error);
        }
        reply.triggerError(error);
      }
    })();
    return reply;
  }

  /**
   * Attach to a remote resource, returning a live {@link EpResource}. Passing
   * a generated EpResource subclass instantiates that class; passing a TypeDef
   * keeps the dynamic-proxy behavior.
   */
  attach(instanceId: number): AsyncReply<any>;
  attach(instanceId: number, typeDef: TypeDef): AsyncReply<any>;
  attach<T extends EpResource>(
    instanceId: number,
    ctor: EpResourceConstructor<T>,
  ): AsyncReply<T & Record<string, any>>;
  attach<T extends EpResource>(
    instanceId: number,
    target?: EpResourceAttachTarget<T>,
  ): AsyncReply<any>;
  attach<T extends EpResource>(
    instanceId: number,
    target?: EpResourceAttachTarget<T>,
  ): AsyncReply {
    return this.attachResource(instanceId, target, null);
  }

  private attachResource<T extends EpResource>(
    instanceId: number,
    target: EpResourceAttachTarget<T> | undefined,
    requestSequence: readonly bigint[] | null,
  ): AsyncReply {
    return this.restore?.concerns(instanceId)
      ? this.attachDuringRestore(this.restore, instanceId, target, requestSequence)
      : this.attachResourceNow(instanceId, target, requestSequence);
  }

  /**
   * {@link attachResource} while a reconnect restores resources, one of which `instanceId` may
   * be. Within a graph its proxy is enough, and waiting for it could be a cycle; the application
   * gets it once it is restored.
   */
  private attachDuringRestore<T extends EpResource>(
    restore: ResourceRestore,
    instanceId: number,
    target: EpResourceAttachTarget<T> | undefined,
    requestSequence: readonly bigint[] | null,
  ): AsyncReply {
    const reply = new AsyncReply();
    void (async () => {
      try {
        if (requestSequence && requestSequence.length > 0) {
          const restoring = await restore.proxyOf(instanceId);
          if (restoring) {
            reply.trigger(EpResource.createProxy(restoring));
            return;
          }
        } else await restore.ready(instanceId);
        reply.trigger(await this.attachResourceNow(instanceId, target, requestSequence));
      } catch (error) {
        reply.triggerError(AsyncException.from(error));
      }
    })();
    return reply;
  }

  private attachResourceNow<T extends EpResource>(
    instanceId: number,
    target: EpResourceAttachTarget<T> | undefined,
    requestSequence: readonly bigint[] | null,
  ): AsyncReply {
    const attached = this.attachedResources.get(instanceId);
    if (attached) return AsyncReply.fromResult(EpResource.createProxy(attached));

    const parent = requestSequence && requestSequence.length > 0
      ? Number(requestSequence[requestSequence.length - 1])
      : undefined;
    const pending = this.resourceAttachRequests.get(instanceId);
    if (pending) {
      const placeholder = this.neededResources.get(instanceId);
      const closesSameChain = requestSequence?.includes(BigInt(instanceId)) ?? false;
      const closesCrossChain = this.hasResourceWaitForCycle(instanceId, requestSequence);
      if (placeholder && (closesSameChain || closesCrossChain))
        return AsyncReply.fromResult(EpResource.createProxy(placeholder));

      if (parent != null) this.addResourceFetchBlock(parent, instanceId);
      return pending.reply;
    }

    const attachmentConfiguration = this.warehouse?.configuration.resourceAttachments
      ?? this.defaultResourceAttachmentConfiguration;
    // Queued and pending attaches count as attached: the limit is on what this connection would
    // hold. Map sizes, so the check does not walk the resources.
    if (
      attachmentConfiguration.maximumAttachedResourcesPerConnection > 0
      && this.attachedResources.size + this.resourceAttachRequests.size + this.queuedAttaches.length
        >= attachmentConfiguration.maximumAttachedResourcesPerConnection
    )
      return this.attachmentLimitError(
        "The resource attachment limit for this connection was reached.",
      );

    // A top-level attach beyond the pending limit waits in order for a slot, as the .NET client
    // does. An attach within a chain (a resource a pending attach refers to) goes ahead: the
    // attach holding the slot waits for it, so queueing it could never finish.
    if (
      parent == null
      && attachmentConfiguration.maximumPendingAttachmentsPerConnection > 0
      && this.resourceAttachRequests.size
        >= attachmentConfiguration.maximumPendingAttachmentsPerConnection
    ) {
      const queued = this.queuedAttaches.find((entry) => entry.instanceId === instanceId);
      if (queued) return queued.reply;
      const reply = new AsyncReply();
      this.queuedAttaches.push({ instanceId, target: target as EpResourceAttachTarget | undefined, reply });
      return reply;
    }

    const resolved = this.resolveAttachTarget(target);
    const sequence = requestSequence
      ? [...requestSequence, BigInt(instanceId)]
      : [BigInt(instanceId)];
    const reply = new AsyncReply();
    this.resourceAttachRequests.set(instanceId, { reply, requestSequence: sequence });
    if (parent != null) this.addResourceFetchBlock(parent, instanceId);

    void (async () => {
      try {
        // The contract compiled client code was built against, when the caller supplied one. Its
        // definition of the node's type is requested now, so it travels in the same flight as the
        // attach instead of after its reply.
        const contract = resolved.typeDef;
        const nodeDefinition = contract ? this.requestNodeDefinition(instanceId, contract) : undefined;

        // Without a contract the reply to the attach names the type, and the definition comes from
        // this connection's cache or, on a miss, from the node (see `attachWithTypeDef`).
        const resource = await this.attachWithTypeDef(
          instanceId,
          resolved.typeDef,
          resolved.ctor,
          sequence,
          contract,
          nodeDefinition,
        );
        this.finishResourceAttach(instanceId);
        reply.trigger(resource);
      } catch (error) {
        this.finishResourceAttach(instanceId);
        reply.triggerError(AsyncException.from(error));
      }
    })();

    return reply;
  }

  private attachmentLimitError(message: string): AsyncReply {
    const reply = new AsyncReply();
    reply.triggerError(
      new AsyncException(
        ErrorType.Management,
        ExceptionCode.AttachmentLimitExceeded,
        message,
      ),
    );
    return reply;
  }

  /**
   * Attaches to a resource. The attach request goes first and its reply names the resource's type
   * by id (as the .NET client does); the definition is then taken from this connection's own map,
   * which the `SyncTypeDefs` validation seeded and earlier fetches filled, and the node is asked
   * only on a miss. `typeDef` is the contract compiled client code was built against, if any.
   */
  private async attachWithTypeDef<T extends EpResource>(
    instanceId: number,
    typeDef: TypeDef | undefined,
    ctor?: EpResourceConstructor<T>,
    requestSequence: readonly bigint[] = [BigInt(instanceId)],
    contract?: TypeDef,
    nodeDefinition?: Promise<RemoteTypeDef | undefined>,
  ): Promise<EpResource & Record<string, any>> {
    const reply = await this.sendRequest(EpPacketRequest.AttachResource, instanceId);
      // Reply: [typeDefId, generation, revision, link, hops, propertyValues]. The
      // 6th element is a RawData blob of (age, date, value) self-describing TDUs,
      // one triple per property in index order.
      const list = reply as unknown[];
      let typeDefId = asBigInt(list[0]);
      const withoutTypeId = typeDefId === 0n;
      const cursor = cursorFromWire(list[1], list[2]);
      const link = String(list[3] ?? "");
      const hops = asNumber(list[4]);
      const raw = list[5] as Uint8Array | undefined;

      let wire: TypeDef;
      let applicationTypeDef: TypeDef;
      if (!typeDef) {
        // No contract: the node's definition is the type of the resource.
        const node = await this.resolveAttachedTypeDef(instanceId, typeDefId);
        typeDefId = node.id;
        typeDef = node.template;
        wire = typeDef;
        applicationTypeDef = typeDef;
        ctor ??= this.findProxyType(node) as EpResourceConstructor<T> | undefined;
        if (ctor) contract = getGeneratedTypeDef(ctor, this.warehouse);
      } else {
        wire = typeDef;
        applicationTypeDef = typeDef;
        // A compiled contract (template or stub) carries the member indexes of the definition it
        // was generated from. What the node serves now decides the indexes and the layout of the
        // values it sends; the contract keeps its own names, so a renumbered member still binds
        // (by name) and a removed one fails with a clear error (docs/typedef-sync.md). Without
        // the node's definition (it may not allow viewing it) the contract is used as it always
        // was.
        if (contract && typeDef === contract) {
          try {
            const node = await this.resolveAttachedTypeDef(instanceId, typeDefId, nodeDefinition);
            typeDefId = node.id;
            wire = node.template;
            applicationTypeDef = adaptContract(contract, wire);
          } catch {
            wire = typeDef;
            applicationTypeDef = typeDef;
          }
        }
      }

      const resource = this.createAttachedResource(instanceId, applicationTypeDef, ctor, {
        typeDefId,
        age: Number(cursor.revision),
        cursor,
        link,
        hops,
      });
      resource[typeIdOfNextNode] = withoutTypeId;
      // Publish the identity before decoding properties. Any back-reference in
      // the graph can now resolve to this placeholder instead of awaiting the
      // same attachment forever.
      this.neededResources.set(instanceId, resource);
      resource.remoteTemplate = wire;
      if (contract) resource.expectedTypeDef = contract;
      if (raw) {
        const snapshots = await this.parsePropertyValueArray(raw, wire, requestSequence);
        for (const pv of snapshots)
          resource.setPropertySnapshot(pv.index, pv.age, pv.date, pv.value);
      }

      this.attachedResources.set(instanceId, resource);
      resource.attached = true;
      // Tensors within the connection's bound are loaded before the attach completes, so
      // typed code finds them (docs/tensor-large.md).
      await resource.loadWanted();
      return EpResource.createProxy(resource);
  }

  /**
   * The definition of the type a freshly attached resource reports. This connection's map has it
   * when `SyncTypeDefs` validated it or an earlier fetch brought it, so only a miss asks the node:
   * by type id, and through the resource when the node does not serve the type by id (a node
   * may allow viewing a definition through the resource but not by id, and a TypeScript relay up
   * to 4.0.0-preview.2 reports id 0).
   *
   * `requestedWithAttach` is a by-resource request already made together with the attach; it is
   * not repeated when it failed.
   */
  private async resolveAttachedTypeDef(
    instanceId: number,
    typeDefId: bigint,
    requestedWithAttach?: Promise<RemoteTypeDef | undefined>,
  ): Promise<RemoteTypeDef> {
    const identified = typeDefId !== 0n;
    if (identified) {
      const known = this.cachedTypeDefs.get(typeDefId);
      if (known) return known;
    }

    if (requestedWithAttach) {
      const early = await requestedWithAttach;
      if (early && (!identified || early.id === typeDefId)) return early;
    }

    if (identified) {
      try {
        return await this.fetchTypeDef(typeDefId, null);
      } catch (error) {
        if (requestedWithAttach) throw error;
      }
    } else if (requestedWithAttach) {
      throw new AsyncException(
        ErrorType.Management,
        ExceptionCode.TypeDefNotFound,
        "The node did not provide the definition of the resource.",
      );
    }

    return await this.fetchTypeDefByResourceId(instanceId);
  }

  /**
   * Asks the node for the definition of a resource that is attached with a compiled contract,
   * in the same flight as the attach request, so binding the contract by name costs no extra
   * round trip. Nothing is asked when this connection already holds a definition of that name
   * (validated by `SyncTypeDefs`, or fetched earlier). Concurrent attaches of one contract share
   * one request. Never rejects: without the definition the contract is used as it always was.
   */
  private requestNodeDefinition(
    instanceId: number,
    contract: TypeDef,
  ): Promise<RemoteTypeDef | undefined> | undefined {
    const name = contract.className;
    if (!name) return undefined;
    for (const known of this.cachedTypeDefs.values()) if (known.name === name) return undefined;

    const shared = this.nodeDefinitionRequests.get(name);
    if (shared) return shared;

    const request = (async () => {
      try {
        return await this.fetchTypeDefByResourceId(instanceId);
      } catch {
        return undefined;
      }
    })().finally(() => {
      this.nodeDefinitionRequests.delete(name);
    });
    this.nodeDefinitionRequests.set(name, request);
    return request;
  }

  private finishResourceAttach(instanceId: number): void {
    this.resourceAttachRequests.delete(instanceId);
    this.neededResources.delete(instanceId);
    this.clearResourceFetchNode(instanceId);
    this.startQueuedAttaches();
  }

  /** Start the queued top-level attaches that the pending limit has room for, in order. */
  private startQueuedAttaches(): void {
    const configuration = this.warehouse?.configuration.resourceAttachments
      ?? this.defaultResourceAttachmentConfiguration;
    const limit = configuration.maximumPendingAttachmentsPerConnection;
    while (
      this.queuedAttaches.length > 0
      && (limit <= 0 || this.resourceAttachRequests.size < limit)
    ) {
      const next = this.queuedAttaches.shift()!;
      const started = this.attachResource(next.instanceId, next.target, null);
      started.then(
        (resource) => next.reply.trigger(resource),
        (error: AsyncException) => next.reply.triggerError(error),
      );
    }
  }

  private addResourceFetchBlock(parent: number, child: number): void {
    let children = this.resourcesFetchBlockedOn.get(parent);
    if (!children) {
      children = new Set<number>();
      this.resourcesFetchBlockedOn.set(parent, children);
    }
    children.add(child);
  }

  private clearResourceFetchNode(instanceId: number): void {
    this.resourcesFetchBlockedOn.delete(instanceId);
    for (const children of this.resourcesFetchBlockedOn.values())
      children.delete(instanceId);
  }

  private hasResourceWaitForCycle(
    instanceId: number,
    requestSequence: readonly bigint[] | null,
  ): boolean {
    if (!requestSequence || requestSequence.length === 0) return false;

    const chain = new Set(requestSequence.map(Number));
    const visited = new Set<number>();
    const stack = [instanceId];
    while (stack.length > 0) {
      const current = stack.pop();
      if (current == null || visited.has(current)) continue;
      visited.add(current);

      const children = this.resourcesFetchBlockedOn.get(current);
      if (!children) continue;
      for (const child of children) {
        if (chain.has(child)) return true;
        stack.push(child);
      }
    }
    return false;
  }

  private resolveAttachTarget<T extends EpResource>(
    target?: EpResourceAttachTarget<T>,
  ): { typeDef?: TypeDef; ctor?: EpResourceConstructor<T> } {
    if (!target) return {};
    if (isTypeDef(target)) return { typeDef: target };

    return {
      ctor: target,
      typeDef: getGeneratedTypeDef(target, this.warehouse),
    };
  }

  private createAttachedResource<T extends EpResource>(
    instanceId: number,
    typeDef: TypeDef,
    ctor: EpResourceConstructor<T> | undefined,
    options: EpResourceOptions,
  ): EpResource {
    const resource = ctor
      ? new ctor(this, instanceId, options.age ?? 0, options.link ?? "")
      : new EpResource();
    resource.initializeRemote(this, instanceId, typeDef, options);
    return resource;
  }

  private findProxyType(typeDef: RemoteTypeDef): EpResourceConstructor | undefined {
    return this.warehouse?.tryGetProxyType(
      typeDef.kind,
      this.domain || this.hostName || "",
      typeDef.name,
    ) as EpResourceConstructor | undefined;
  }

  /**
   * Reattach an already-known resource by link or instance id, sending its
   * last-known age. The peer returns only properties modified after that
   * age. Prefer the link — the remote node may have freed/recreated the
   * resource since, so its id is not permanent, but the link is. The reply
   * leads with the resolved id so an id change (link re-resolved to a
   * different instance) can be detected and tracking re-keyed.
   */
  reattach(
    resourceLinkOrId: string | number,
    cursor: ResourceCursor,
    resource: EpResource,
  ): AsyncReply<EpResource> {
    // The age of each tensor this proxy holds, so that the node answers with the elements
    // that changed and not with the tensor (docs/tensor-reattach.md).
    const proxyAges = resource.reattachAges(this.reattachWithAges);
    const args: unknown[] = [
      typeof resourceLinkOrId === "number" ? u32(resourceLinkOrId) : resourceLinkOrId,
      cursor.generation.data,
      u64(cursor.revision),
    ];
    if (proxyAges) args.push(typedMap(t.u16, t.u64, proxyAges));

    return this.sendRequest(EpPacketRequest.ReattachResource, ...args).then(async (reply) => {
      const list = reply as unknown[];
      const oldId = resource.instanceId;
      const resolvedId = asNumber(list[0]);
      // Before the delta is read: what it refers to may wait for this id.
      this.restore?.identified(resource, resolvedId);
      const remoteCursor = cursorFromWire(list[2], list[3]);
      const sameGeneration =
        !resource.cursor.isEmpty && resource.cursor.generation.equals(remoteCursor.generation);
      // The delta is parsed, and its records checked, before the proxy takes the node's cursor:
      // a delta that is refused leaves the proxy at the identity and cursor it had, so nothing
      // the delta held is skipped by a later reattach (docs/tensor-quantized.md, "Validation").
      const raw = list[7] as Uint8Array | undefined;
      const delta = raw ? await this.parsePropertyValueMap(raw, [BigInt(resolvedId)]) : [];
      resource.setRemoteIdentity({
        instanceId: resolvedId,
        typeDefId: asBigInt(list[1]),
        age: Number(remoteCursor.revision),
        cursor: remoteCursor,
        link: String(list[4] ?? ""),
        hops: asNumber(list[5]),
      });

      resource.attached = true;
      // The ninth item has the boxes of the tensors that changed in part.
      resource.applyDelta(delta, sameGeneration ? list[8] : undefined);
      resource.needsFullReattach = false;

      if (resolvedId !== oldId) {
        // Only evict oldId's entry if it still points to this resource —
        // if the remote node reused oldId for something else in the
        // meantime, a blind delete would wrongly evict that unrelated
        // resource's own valid tracking.
        if (this.attachedResources.get(oldId) === resource) this.attachedResources.delete(oldId);
      }
      this.attachedResources.set(resolvedId, resource);
      return resource;
    });
  }

  /**
   * @internal Ask the node for the whole state of a resource that is attached on this
   * connection, and merge it. A proxy does this when a notification cannot be applied to the
   * value it holds, so that it never guesses (docs/tensor-type.md, "Region updates").
   */
  resynchronize(resource: EpResource): AsyncReply<void> {
    if (!resource.attached) {
      // The state would come with an attachment this connection delivers nothing of.
      const reply = new AsyncReply<void>();
      reply.triggerError(
        new AsyncException(
          ErrorType.Management,
          ExceptionCode.ResourceNotFound,
          `Resource ${resource.instanceId} is not attached on this connection.`,
        ),
      );
      return reply;
    }
    if (!this.supports(EpFeature.Reattach)) return this.resynchronizeByAttach(resource);

    // A cursor no node generation matches is answered with every property.
    const none = ResourceCursor.empty();
    return this.sendRequest(
      EpPacketRequest.ReattachResource,
      resource.instanceId,
      none.generation.data,
      u64(none.revision),
    ).then(async (reply) => {
      // resolvedId, typeId, generation, revision, link, hops, reset, delta
      if (!Array.isArray(reply))
        throw new AsyncException(ErrorType.Management, ExceptionCode.ResourceNotFound, "Null response");
      const list = reply as unknown[];
      const resolvedId = asNumber(list[0]);
      const remoteCursor = cursorFromWire(list[2], list[3]);
      const raw = list[7];
      const state = raw instanceof Uint8Array
        ? await this.parsePropertyValueMap(raw, [BigInt(resolvedId)])
        : [];
      resource.mergeResynchronization(state, remoteCursor);
    }) as AsyncReply<void>;
  }

  /**
   * The whole state of a resource this connection holds a proxy of, asked for with
   * `AttachResource`: what a node that does not list the `Reattach` feature answers
   * (docs/protocol-compatibility.md). The values are laid out by the definition the proxy has.
   */
  private async attachState(
    instanceId: number,
    resource: EpResource,
    refused?: (error: AsyncException) => Promise<void>,
    answered?: () => void,
  ): Promise<{
    typeDefId: bigint;
    cursor: ResourceCursor;
    link: string;
    hops: number;
    state: RemotePropertyValue[];
  }> {
    // typeDefId, generation, revision, link, hops, propertyValues
    let reply: unknown;
    try {
      reply = await this.sendRequest(EpPacketRequest.AttachResource, instanceId);
    } catch (error) {
      await refused?.(AsyncException.from(error));
      throw error;
    }
    if (!Array.isArray(reply))
      throw new AsyncException(ErrorType.Management, ExceptionCode.ResourceNotFound, "Null response");
    answered?.();
    const list = reply as unknown[];
    const raw = list[5];
    return {
      typeDefId: asBigInt(list[0]),
      cursor: cursorFromWire(list[1], list[2]),
      link: String(list[3] ?? ""),
      hops: asNumber(list[4]),
      state: raw instanceof Uint8Array
        ? await this.parsePropertyValueArray(
            raw,
            resource.remoteTemplate ?? resource.typeDef,
            [BigInt(instanceId)],
          )
        : [],
    };
  }

  /**
   * {@link reattach} towards a node that does not answer `ReattachResource`: the resource is
   * attached again on the new session, and the answer, every property whole, is merged into
   * the proxy the application holds. The link is resolved first when there is one, since the
   * id of a resource is not permanent.
   */
  private async attachAgain(resource: EpResource): Promise<EpResource> {
    const oldId = resource.instanceId;
    let resolvedId = oldId;
    if (resource.link) {
      try {
        resolvedId = (await this.getResourceIdByLink(resource.link)).id;
      } catch (e) {
        if (AsyncException.from(e).code === ExceptionCode.ResourceNotFound) throw e;
        // A node that does not resolve links still has the resource under the id it gave.
      }
    }

    const attached = await this.attachState(resolvedId, resource, undefined, () =>
      this.restore?.identified(resource, resolvedId),
    );
    resource.setRemoteIdentity({
      instanceId: resolvedId,
      typeDefId: attached.typeDefId,
      age: Number(attached.cursor.revision),
      cursor: attached.cursor,
      link: attached.link,
      hops: attached.hops,
    });
    resource.attached = true;
    resource.applyDelta(attached.state);
    resource.needsFullReattach = false;

    if (resolvedId !== oldId && this.attachedResources.get(oldId) === resource)
      this.attachedResources.delete(oldId);
    this.attachedResources.set(resolvedId, resource);
    return resource;
  }

  /**
   * {@link resynchronize} towards a node that does not answer `ReattachResource`. The node
   * holds the attachment of this connection, so it is given up first and taken again: the
   * answer to the attach is the whole state. A node that refuses the attach no longer watches
   * the resource, so the proxy is lost ({@link onResourceLost}).
   */
  private resynchronizeByAttach(resource: EpResource): AsyncReply<void> {
    const reply = new AsyncReply<void>();
    void (async () => {
      try {
        const instanceId = resource.instanceId;
        // The proxy that receives the notifications, where `resource` may be a wrapper of it.
        const held = this.attachedResources.get(instanceId);
        const socket = this.socket;
        try {
          await this.sendRequest(EpPacketRequest.DetachResource, instanceId);
        } catch {
          /* not attached there any more: the attach that follows says what is */
        }
        const attached = await this.attachState(instanceId, resource, async (error) => {
          // The node did not give up the attachment, so it still notifies.
          if (error.code === ExceptionCode.AlreadyAttached) return;
          // A node may refuse after it began to watch; it would refuse the next attach as a
          // duplicate. An attachment made meanwhile is not this one to give up.
          if (this.isConnected && this.socket === socket && held && this.attachedResources.get(instanceId) === held)
            await this.sendRequest(EpPacketRequest.DetachResource, instanceId).then(undefined, () => {});
          // A connection that closed refused nothing: the reconnect restores the resource.
          if (!this.isConnected || this.socket !== socket || !held) return;
          this.loseResource(held, error);
        });
        resource.mergeResynchronization(attached.state, attached.cursor);
        reply.trigger(undefined);
      } catch (error) {
        reply.triggerError(AsyncException.from(error));
      }
    })();
    return reply;
  }

  /** A proxy the node holds no attachment for any more. */
  private loseResource(resource: EpResource, error: AsyncException): void {
    // The application gave it up meanwhile, or attached another.
    if (this.attachedResources.get(resource.instanceId) !== resource) return;
    this.attachedResources.delete(resource.instanceId);
    resource.attachmentLost(error);
    try {
      this.onResourceLost?.({ resource: EpResource.createProxy(resource), error });
    } catch {
      /* the request that failed reports its own error */
    }
  }

  /**
   * Send a reply to a peer request. A value that cannot be composed for the peer is answered
   * with an execution error instead, and the result is false.
   */
  sendReply(action: EpPacketReply, callbackId: number, ...args: unknown[]): boolean {
    const isErrorReply =
      action === EpPacketReply.PermissionError ||
      action === EpPacketReply.ExecutionError ||
      action === EpPacketReply.Warning;
    this.runtimeMetrics?.sentReply(isErrorReply);
    let packet: Uint8Array;
    try {
      const compose = (): Uint8Array => EpPacket.composeReply(action, callbackId, this.composeArgs(args));
      packet = args[0] instanceof ChunkPayload ? refusingUnheldResources(compose) : compose();
    } catch (error) {
      if (isErrorReply) throw error;
      // The reply value can't be serialized (an unsupported type, or one over
      // the peer's parser limits). Tell the caller instead of throwing: reply
      // paths often run in promise callbacks, where a throw would become an
      // unhandled rejection and take the whole process down.
      this.sendError(
        ErrorType.Exception,
        callbackId,
        error instanceof RemoteParserLimitException
          ? ExceptionCode.ParserLimitExceeded
          : ExceptionCode.RuntimeException,
        error instanceof Error ? error.message : String(error),
      );
      return false;
    }
    this.send(packet);
    return true;
  }

  /** Send a notification (no reply expected). */
  sendNotification(action: EpPacketNotification, ...args: unknown[]): void {
    // Counted once sent: a notification the peer's limits refuse is not, and an event is
    // counted as refused instead (docs/tensor-arguments.md, "Events and stream items").
    this.send(EpPacket.composeNotification(action, this.composeArgs(args)));
    this.runtimeMetrics?.sentNotification(
      action === EpPacketNotification.PropertyModified ||
        action === EpPacketNotification.PropertyRegionModified,
      action === EpPacketNotification.EventOccurred,
    );
  }

  /** Send an error/warning reply. */
  sendError(type: ErrorType, callbackId: number, code: number, message = ""): void {
    // An error answers a call this node serves: it can no longer be cancelled.
    if (type !== ErrorType.Warning) this.servedCalls.get(callbackId)?.clear();
    if (type === ErrorType.Management)
      this.sendReply(EpPacketReply.PermissionError, callbackId, code, message);
    else if (type === ErrorType.Exception)
      this.sendReply(EpPacketReply.ExecutionError, callbackId, code, message);
    else this.sendReply(EpPacketReply.Warning, callbackId, code, message);
  }

  sendProgress(callbackId: number, value: number, max: number): void {
    this.sendReply(EpPacketReply.Progress, callbackId, value, max);
  }

  /**
   * Encode request/reply arguments: one value as-is, multiple as a list, none → no TDU. The two
   * messages of a stream that are lists of one item are given as their payload classes.
   */
  private composeArgs(args: unknown[]): Uint8Array | undefined {
    // A call is composed by sendCall, which decides its leases; nothing else composes one.
    if (args.some((arg) => arg instanceof CallPayload))
      throw new TypeError("A call request is composed with its leases when it is sent; it is not a value.");
    if (args.length === 0) return undefined;
    if (args.length === 1) {
      const [arg] = args;
      if (arg instanceof ChunkPayload) return composeStreamItem(arg.value, this.warehouse, this);
      if (arg instanceof PullPayload) return composePullStream(arg.execution, this);
      return compose(arg, this.warehouse, this);
    }
    return compose(args, this.warehouse, this);
  }

  private async parsePropertyValueArray(
    raw: Uint8Array,
    typeDef: TypeDef,
    requestSequence: readonly bigint[],
  ): Promise<RemotePropertyValue[]> {
    const values: RemotePropertyValue[] = [];
    let offset = 0;
    for (const p of typeDef.properties) {
      const age = await parseAsync(
        raw,
        offset,
        this.warehouse,
        this.valueResolver,
        requestSequence,
      );
      offset += age.length;
      const date = await parseAsync(
        raw,
        offset,
        this.warehouse,
        this.valueResolver,
        requestSequence,
      );
      offset += date.length;
      const decodedBefore = wellKnownRecordsDecoded();
      const value = await parseStateAsync(
        raw,
        offset,
        this.warehouse,
        this.valueResolver,
        requestSequence,
      );
      offset += value.length;
      refuseQuantizedState(value.value, wellKnownRecordsDecoded() !== decodedBefore);
      values.push({
        index: p.index,
        age: asNumber(age.value),
        date: asDate(date.value),
        value: value.value,
      });
    }
    return values;
  }

  private async parsePropertyValueMap(
    raw: Uint8Array,
    requestSequence: readonly bigint[],
  ): Promise<RemotePropertyValue[]> {
    const values: RemotePropertyValue[] = [];
    let offset = 0;
    while (offset < raw.length) {
      const index = await parseAsync(
        raw,
        offset,
        this.warehouse,
        this.valueResolver,
        requestSequence,
      );
      offset += index.length;
      const age = await parseAsync(
        raw,
        offset,
        this.warehouse,
        this.valueResolver,
        requestSequence,
      );
      offset += age.length;
      const date = await parseAsync(
        raw,
        offset,
        this.warehouse,
        this.valueResolver,
        requestSequence,
      );
      offset += date.length;
      const decodedBefore = wellKnownRecordsDecoded();
      const value = await parseStateAsync(
        raw,
        offset,
        this.warehouse,
        this.valueResolver,
        requestSequence,
      );
      offset += value.length;
      refuseQuantizedState(value.value, wellKnownRecordsDecoded() !== decodedBefore);
      values.push({
        index: memberIndexFromWire(index.value),
        age: asNumber(age.value),
        date: asDate(date.value),
        value: value.value,
      });
    }
    return values;
  }

  private composePropertyValueArray(instanceId: number): Uint8Array {
    const resource = this.warehouse?.getById(instanceId);
    if (!resource?.instance) return new Uint8Array(0);

    const instance = resource.instance;
    const dyn = isDynamicResource(resource) ? resource : undefined;
    const bag = resource as unknown as Record<string, unknown>;
    // Attaching does not imply reading: a property this peer may not read is not read, and is
    // sent as the C# node sends it, null with age 0 (Instance.Hidden).
    const readable = instance.definition.properties.map((p) =>
      this.isActionAllowed(resource, ActionType.GetProperty, p),
    );
    const values = instance.definition.properties.map((p, at) => ({
      value: readable[at]
        ? declaredWireValue(p.valueType, dyn ? dyn.getResourceProperty(p.index) : bag[p.name])
        : null,
    }));
    // A tensor the peer's limits refuse travels as a head, so that the resource attaches
    // whatever it holds (docs/tensor-large.md).
    this.applyHeads(values);

    const parts: Uint8Array[] = [];
    instance.definition.properties.forEach((p, at) => {
      const age = readable[at] ? (instance.getAge(p.index) ?? 0) : 0;
      const date = readable[at] ? instance.getModificationDate(p.index) : undefined;
      parts.push(compose(u64(BigInt(age)), this.warehouse, this));
      parts.push(compose(date ?? new Date(0), this.warehouse, this));
      parts.push(compose(values[at].value, this.warehouse, this));
    });
    return merge(...parts);
  }

  /**
   * Decides, for the property values of an attach or reattach reply, which tensors travel as
   * heads (docs/tensor-large.md, "Node: head or inline"): one that passes the peer's allocation
   * limit or this node's inline limit, and then the largest ones until the tensors left inline
   * are at most half of the peer's packet limit.
   *
   * A ragged value is sized by its content length and keeps its offsets inline as a head; a
   * reply whose offsets do not fit, whatever is a head, fails to compose (docs/tensor-ragged.md,
   * "Properties, heads and loading").
   *
   * @param alreadyInline bytes of tensor elements the reply holds besides these values
   * @throws RemoteParserLimitException when the offsets of the ragged values do not fit
   */
  private applyHeads(values: Array<{ value: unknown }>, alreadyInline = 0): void {
    // The rule a call or a result leases by (docs/tensor-arguments.md, "Sender: head or inline").
    const plan = planLeases(
      values.map(({ value }) =>
        value instanceof Tensor ? value.data.byteLength : value instanceof RaggedTensor ? value.values.data.byteLength : 0,
      ),
      // A head already (a relay's of a value it does not hold) has no elements here, and its
      // offsets travel with it.
      values.map(({ value }) =>
        value instanceof RaggedTensor
          ? value.offsetBytes
          : value instanceof TensorHead
            ? (value.ragged?.contentLength ?? 0)
            : 0,
      ),
      {
        maximumAllocationSize: this.remoteLimit(EpAuthPacketHeader.MaximumAllocationSize),
        maximumPacketSize: this.remoteLimit(EpAuthPacketHeader.MaximumPacketSize),
        inlineTensorLimit: this.inlineTensorLimit,
        alreadyInline,
      },
    );
    if (plan.refused)
      throw new RemoteParserLimitException(
        "The offsets of the ragged property values pass the peer's limits, whatever travels as a head.",
      );
    plan.leased.forEach((head, i) => {
      if (head) values[i].value = TensorHead.of(values[i].value as Tensor | RaggedTensor);
    });
  }

  /**
   * The whole values of a reattach reply, as `Instance.serializeDelta` chose them: index, age,
   * date and value of each. A tensor the peer's limits refuse travels as a head.
   *
   * @param alreadyInline bytes of tensor elements the reply holds besides these values
   */
  private composePropertyValueMap(
    instance: Instance,
    states: readonly PropertyState[],
    alreadyInline = 0,
  ): Uint8Array {
    const values = states.map((state) => ({
      value: declaredWireValue(
        instance.definition.getPropertyByIndex(state.index)?.valueType,
        state.value,
      ),
    }));
    this.applyHeads(values, alreadyInline);

    const parts: Uint8Array[] = [];
    states.forEach((state, at) => {
      parts.push(compose(u16(state.index), this.warehouse, this));
      parts.push(compose(u64(BigInt(state.age)), this.warehouse, this));
      parts.push(compose(state.date ?? new Date(0), this.warehouse, this));
      parts.push(compose(values[at].value, this.warehouse, this));
    });
    return merge(...parts);
  }

  /**
   * Reattaches every attached resource after a reconnect, many at a time. One that fails costs
   * itself and not the others. Throws when the session is lost on the way.
   */
  private async restoreAttachedResources(): Promise<void> {
    const resources = [...new Set(this.attachedResources.values())];
    const stats = { restored: 0, failed: 0 };
    // A node counts the attaches in progress of a connection against this limit.
    const limit = (this.warehouse?.configuration.resourceAttachments
      ?? this.defaultResourceAttachmentConfiguration).maximumPendingAttachmentsPerConnection;
    const restore = new ResourceRestore(
      resources,
      limit > 0 ? Math.min(limit, RestoreWindow) : RestoreWindow,
    );
    const restoring: Promise<void>[] = [];
    let lost: AsyncException | undefined;

    const start = (resource: EpResource, mayAskAgain: boolean): void => {
      restoring.push(
        this.restoreResource(resource).then(
          () => {
            stats.restored++;
            restore.settled(resource);
          },
          (e: unknown) => {
            const error = AsyncException.from(e);
            if (!this.isConnected) lost ??= error;
            else if (mayAskAgain && error.code === ExceptionCode.AttachmentLimitExceeded) {
              restore.refused(resource);
              return;
            } else {
              stats.failed++;
              this.restoreFailed(resource, error);
            }
            restore.settled(resource);
          },
        ),
      );
    };

    this.restore = restore;
    try {
      for (const resource of resources) {
        await restore.takeSlot();
        if (!this.isConnected) break;
        start(resource, true);
      }

      if (this.isConnected) await restore.allAnswered();

      // A node with a lower limit refused some. One at a time is within any limit.
      for (const resource of restore.takeRefused()) {
        if (!this.isConnected) break;
        await restore.takeSlot();
        start(resource, false);
        await restore.allAnswered();
      }

      restore.stopExpecting();
      await Promise.all(restoring);
    } finally {
      restore.stopExpecting();
      if (this.restore === restore) this.restore = undefined;
    }

    if (!this.isConnected) throw lost ?? this.connectionError ?? closedError();
    this.lastRestoreStats = stats;
  }

  private async restoreResource(resource: EpResource): Promise<void> {
    // Only a node that lists the feature is asked to reattach; another one is asked for
    // the resource again (docs/protocol-compatibility.md).
    if (this.supports(EpFeature.Reattach))
      await this.reattach(resource.link || resource.instanceId, resource.reattachCursor, resource);
    else await this.attachAgain(resource);
    resource.resubscribeAfterReconnect();
  }

  /** The node answered, and `resource` is not restored. The next reconnect asks for it again. */
  private restoreFailed(resource: EpResource, error: AsyncException): void {
    if (error.code === ExceptionCode.ResourceNotFound) return;
    resource.attached = false;

    // A record the reply holds broke its own rules: the attach of this resource fails, and
    // it is not reattached on its own (docs/tensor-quantized.md, "Validation").
    if (error.inner instanceof QuantizedTensorError) {
      // The proxy is no longer attached on this connection: notifications the node still
      // sends for it are not applied on top of the state it lacks, and the next reconnect
      // does not restore it. Should the application reattach it, it asks for every property.
      for (const [id, attached] of this.attachedResources)
        if (attached === resource) this.attachedResources.delete(id);
      resource.needsFullReattach = true;
    }
  }

  // ---- outbound (encrypted transport) ------------------------------------------

  private static readonly ENCRYPTED_RECORD_HEADER_SIZE = 4;

  /**
   * Wrap outbound bytes in an AES-GCM-protected record once encryption is
   * active (port of C# `SendAsync`'s `ComposeEncryptedRecord` path):
   * `[4-byte BE protected-length][cipher.encrypt(message)]`. Plain
   * pass-through otherwise.
   */
  override send(message: Uint8Array): void {
    this.runtimeMetrics?.sent(message.length);
    if (!this.encryptionActive || !this.symetricCipher) {
      super.send(message);
      return;
    }
    const remoteMaximumRecordSize = this.remoteLimit(
      EpAuthPacketHeader.MaximumEncryptedRecordSize,
    );
    const maximumRecordOverhead = this.encryptionProvider?.maximumRecordOverhead ?? 0;
    if (
      remoteMaximumRecordSize > 0 &&
      message.length + maximumRecordOverhead > remoteMaximumRecordSize
    )
      throw new RemoteParserLimitException(
        `Encrypted record would exceed the peer's advertised ${remoteMaximumRecordSize}-byte limit.`,
      );
    const protectedPayload = this.symetricCipher.encrypt(message);
    if (remoteMaximumRecordSize > 0 && protectedPayload.length > remoteMaximumRecordSize)
      throw new RemoteParserLimitException(
        `Encrypted record of ${protectedPayload.length} bytes exceeds the peer's advertised ${remoteMaximumRecordSize}-byte limit.`,
      );
    super.send(merge(uint32ToBytes(protectedPayload.length, Endian.Big), protectedPayload));
  }

  override networkReceive(sender: ISocket, buffer: NetworkBuffer): void {
    try {
      super.networkReceive(sender, buffer);
    } catch {
      // Whatever the peer's bytes made the receive path throw ends this connection only. Thrown
      // on into the socket's data event it would be an uncaught exception, and end a Node host.
      this.close();
    }
  }

  // ---- inbound ----------------------------------------------------------------

  protected override dataReceived(buffer: NetworkBuffer): void {
    const msg = buffer.read();
    if (!msg) return;
    this.runtimeMetrics?.received(msg.length);
    this.keepAlive.received();

    const socket = this.socket;
    let offset = 0;
    const ends = msg.length;
    // A packet that closes the connection is the last one read of it.
    while (offset < ends && this.socket === socket) {
      // The handshake just finished (possibly earlier in this same buffer)
      // and the session cipher is still being created: whatever follows is
      // already encrypted, so keep it for replay instead of parsing it.
      if (this.encryptionPending || this.loginPending) {
        this.holdPendingInbound(buffer, msg, offset);
        return;
      }

      if (this.decryptInbound) {
        const remaining = ends - offset;
        const headerSize = EpConnection.ENCRYPTED_RECORD_HEADER_SIZE;
        if (remaining < headerSize) {
          buffer.holdFor(msg, offset, remaining, headerSize);
          return;
        }

        const protectedLength = getUint32(msg, offset, Endian.Big);
        const maximumRecordSize = this.warehouse?.configuration.encryption.maximumRecordSize
          ?? this.defaultEncryptionConfiguration.maximumRecordSize;
        if (maximumRecordSize > 0 && protectedLength > maximumRecordSize) {
          // Before the session is confirmed this is most likely a plaintext refusal: a C# node
          // whose provider refuses the login sends its ErrorTerminate unprotected. It cannot be
          // trusted as such, but the open fails now rather than at its deadline.
          if (!this.authenticated)
            this.failAuthentication("The peer did not confirm the encrypted session.", true);
          this.close();
          return;
        }
        const totalLength = headerSize + protectedLength;
        if (remaining < totalLength) {
          buffer.holdFor(msg, offset, remaining, totalLength);
          return;
        }

        const protectedPayload = msg.subarray(offset + headerSize, offset + totalLength);
        offset += totalLength;

        let plaintext: Uint8Array;
        try {
          plaintext = this.symetricCipher!.decrypt(protectedPayload);
        } catch (e) {
          this.failAuthentication(e, true);
          this.close();
          return;
        }

        this.dispatchPlaintext(plaintext);
        continue;
      }

      // Auth phase: consume auth packets until the session is established; the
      // handshake may finish mid-buffer and the rest continues as Ep packets.
      if (!this.authenticated) {
        const consumed = this.authPacket.parse(msg, offset, ends, this.packetLimit());
        if (consumed <= 0) {
          const size = ends - offset;
          buffer.holdFor(msg, offset, size, size + -consumed);
          return;
        }
        offset += consumed;
        this.handleAuthPacket(this.authPacket);
        continue;
      }

      const consumed = this.packet.parse(msg, offset, ends, this.packetLimit());
      if (consumed <= 0) {
        const size = ends - offset;
        buffer.holdFor(msg, offset, size, size + -consumed);
        return;
      }
      offset += consumed;
      this.dispatch(this.packet);
    }
  }

  /** The largest packet payload this host takes: its parser's `maximumPacketSize`. */
  private packetLimit(): number {
    return maximumPacketSize(this.warehouse);
  }

  /**
   * Parse and dispatch every complete packet within an already-decrypted
   * record. Unlike the plaintext path above, a truncated packet here is a
   * genuine protocol error rather than "need more data" — the whole record
   * was already fully received and authenticated before decryption.
   */
  private dispatchPlaintext(plaintext: Uint8Array): void {
    let offset = 0;
    const ends = plaintext.length;
    while (offset < ends) {
      if (this.loginPending) {
        this.pendingPlaintext.push(plaintext.slice(offset));
        return;
      }
      if (!this.authenticated) {
        const consumed = this.authPacket.parse(plaintext, offset, ends, this.packetLimit());
        if (consumed <= 0) throw new Error("Truncated encrypted auth packet.");
        offset += consumed;
        this.handleAuthPacket(this.authPacket);
        continue;
      }
      const consumed = this.packet.parse(plaintext, offset, ends, this.packetLimit());
      if (consumed <= 0) throw new Error("Truncated encrypted packet.");
      offset += consumed;
      this.dispatch(this.packet);
    }
  }

  private dispatch(packet: EpPacket): void {
    switch (packet.method) {
      case EpPacketMethod.Reply:
        this.runtimeMetrics?.receivedPacket(
          "reply",
          packet.reply === EpPacketReply.PermissionError ||
          packet.reply === EpPacketReply.ExecutionError ||
          packet.reply === EpPacketReply.Warning ? "error" : undefined,
        );
        this.dispatchReply(packet);
        break;
      case EpPacketMethod.Request:
        this.runtimeMetrics?.receivedPacket("request");
        this.processRequest(packet.request, packet.callbackId, packet.tdu);
        break;
      case EpPacketMethod.Notification:
        this.runtimeMetrics?.receivedPacket(
          "notification",
          packet.notification === EpPacketNotification.PropertyModified ||
            packet.notification === EpPacketNotification.PropertyRegionModified
            ? "property"
            : packet.notification === EpPacketNotification.EventOccurred ? "event" : undefined,
        );
        // Handled at the connection level, outside the queue that orders the notifications of
        // resources (docs/tensor-arguments.md, "Notification: LeaseEnded").
        if (packet.notification === EpPacketNotification.LeaseEnded) {
          void this.leases.receiveLeaseEnded(packet.tdu);
          break;
        }
        this.enqueueNotification(packet.notification, packet.tdu);
        break;
      case EpPacketMethod.Extension:
        break;
    }
  }

  /** Route an inbound request to a built-in handler, or fall back to {@link onRequest}. */
  private processRequest(action: EpPacketRequest, callbackId: number, tdu: PlainTdu | null): void {
    if (this.rateControlBlocked) return;
    // Answered with or without a warehouse: it concerns the connection and no resource.
    if (action === EpPacketRequest.KeepAlive) {
      this.epRequestKeepAlive(callbackId, tdu);
      return;
    }
    // A lease read is the connection's too, so a pure client serves the leases of its calls; no
    // manager sees it (docs/tensor-arguments.md, "Request: GetLeaseRegion").
    if (action === EpPacketRequest.GetLeaseRegion) {
      void this.leases.serveRead(callbackId, tdu);
      return;
    }
    // This library keeps no session tokens and does not list SessionToken. The request is
    // answered at once, with or without arguments, as esiur-dotnet answers it without a token
    // store (docs/session-token.md).
    if (action === EpPacketRequest.Token) {
      this.sendError(
        ErrorType.Management,
        callbackId,
        ExceptionCode.NotSupported,
        "Session tokens are not supported.",
      );
      return;
    }
    if (this.direction === "initiator" && !this.serveRequests && !concernsOwnCalls(action)) {
      this.sendError(
        ErrorType.Management,
        callbackId,
        ExceptionCode.NotAllowed,
        "This connection does not serve requests.",
      );
      return;
    }
    if (this.warehouse) {
      switch (action) {
        case EpPacketRequest.InvokeFunction:
          this.answer(callbackId, this.epRequestInvokeFunction(callbackId, tdu));
          return;
        case EpPacketRequest.StaticCall:
          this.answer(callbackId, this.epRequestStaticCall(callbackId, tdu));
          return;
        case EpPacketRequest.SetProperty:
          this.answer(callbackId, this.epRequestSetProperty(callbackId, tdu));
          return;
        case EpPacketRequest.Subscribe:
          this.answer(callbackId, this.epRequestSubscribe(callbackId, tdu));
          return;
        case EpPacketRequest.Unsubscribe:
          this.answer(callbackId, this.epRequestUnsubscribe(callbackId, tdu));
          return;
        case EpPacketRequest.QueryResourceJournal:
          this.answer(callbackId, this.epRequestQueryResourceJournal(callbackId, tdu));
          return;
        case EpPacketRequest.SetPropertyRegion:
          this.answer(callbackId, this.epRequestSetPropertyRegion(callbackId, tdu));
          return;
        case EpPacketRequest.GetPropertyRegion:
          this.answer(callbackId, this.epRequestGetPropertyRegion(callbackId, tdu));
          return;
        case EpPacketRequest.AttachResource:
          this.answer(callbackId, this.epRequestAttachResource(callbackId, tdu));
          return;
        case EpPacketRequest.ReattachResource:
          this.answer(callbackId, this.epRequestReattachResource(callbackId, tdu));
          return;
        case EpPacketRequest.GetResourceIdByLink:
          try {
            this.epRequestGetResourceIdByLink(callbackId, tdu);
          } catch {
            this.sendError(ErrorType.Management, callbackId, ExceptionCode.ParseError);
          }
          return;
        case EpPacketRequest.TypeDefById:
          this.answer(callbackId, this.epRequestTypeDefById(callbackId, tdu));
          return;
        case EpPacketRequest.TypeDefByResourceId:
          this.answer(callbackId, this.epRequestTypeDefByResourceId(callbackId, tdu));
          return;
        case EpPacketRequest.TypeDefIdsByNames:
          this.answer(callbackId, this.epRequestTypeDefIdsByNames(callbackId, tdu));
          return;
        case EpPacketRequest.SyncTypeDefs:
          this.answer(callbackId, this.epRequestSyncTypeDefs(callbackId, tdu));
          return;
        case EpPacketRequest.Query:
          this.answer(callbackId, this.epRequestQueryResources(callbackId, tdu));
          return;
        case EpPacketRequest.LinkTypeDefs:
          this.answer(callbackId, this.epRequestLinkTypeDefs(callbackId, tdu));
          return;
        case EpPacketRequest.DetachResource:
          this.answer(callbackId, this.epRequestDetachResource(callbackId, tdu));
          return;
        case EpPacketRequest.CreateResource:
          this.answer(callbackId, this.epRequestCreateResource(callbackId, tdu));
          return;
        case EpPacketRequest.DeleteResource:
          this.answer(callbackId, this.epRequestDeleteResource(callbackId, tdu));
          return;
        case EpPacketRequest.MoveResource:
          this.answer(callbackId, this.epRequestMoveResource(callbackId, tdu));
          return;
        case EpPacketRequest.PullStream:
          this.answer(callbackId, this.epRequestPullStream(callbackId, tdu));
          return;
        case EpPacketRequest.TerminateExecution:
          this.answer(callbackId, this.epRequestTerminateExecution(callbackId, tdu));
          return;
        case EpPacketRequest.HaltExecution:
          this.answer(callbackId, this.epRequestHaltExecution(callbackId, tdu));
          return;
        case EpPacketRequest.ResumeExecution:
          this.answer(callbackId, this.epRequestResumeExecution(callbackId, tdu));
          return;
      }
    }
    if (this.onRequest) {
      this.onRequest(this, action, callbackId, tdu);
      return;
    }
    // A request this library does not know is answered, so that a peer that sends a later
    // addition is told and does not wait.
    this.sendError(
      ErrorType.Management,
      callbackId,
      ExceptionCode.NotSupported,
      `Request 0x${action.toString(16).toUpperCase().padStart(2, "0")} is not supported.`,
    );
  }

  /**
   * Every request is answered (docs/protocol-compatibility.md). A handler answers what it can
   * name itself; what is left is arguments it could not read, too few of them or of another
   * kind, which is the Management error `ParseError`.
   */
  private answer(callbackId: number, handled: Promise<void>): void {
    handled.catch(() => {
      try {
        this.sendError(ErrorType.Management, callbackId, ExceptionCode.ParseError);
      } catch {
        /* the connection is gone, and the request with it */
      }
    });
  }

  /**
   * Server handler: `[Time, Interval]`, the peer's UTC time and the milliseconds since its
   * previous keep-alive. The answer is `[Time, Jitter]`: this node's UTC time and how far the
   * interval the peer named is from the one measured here, 0 for the first.
   */
  private epRequestKeepAlive(callbackId: number, tdu: PlainTdu | null): void {
    let args: unknown;
    try {
      args = this.decode(tdu);
    } catch {
      args = undefined;
    }
    const interval = Array.isArray(args) && args.length >= 2 ? asNumber(args[1]) : Number.NaN;
    if (
      !Array.isArray(args) ||
      !(args[0] instanceof Date) ||
      (typeof args[1] !== "number" && typeof args[1] !== "bigint") ||
      !Number.isInteger(interval) ||
      interval < 0 ||
      interval > 0xffff_ffff
    ) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.ParseError);
      return;
    }

    const now = Date.now();
    const jitter = this.lastKeepAliveReceived === undefined
      ? 0
      : Math.min(Math.abs(now - this.lastKeepAliveReceived - interval), 0xffff_ffff);
    this.lastKeepAliveReceived = now;
    this.sendReply(EpPacketReply.Completed, callbackId, new Date(now), u32(jitter));
  }

  /**
   * Evaluate permissions/rate-control/auditing managers for one operation
   * (port of C# `TryApplyManagers`). Sends the denial error itself and
   * returns `false` when the operation isn't admitted; otherwise waits out
   * any rate-control-assigned delay and returns `true`.
   *
   * A rate-control denial is answered `RateLimitExceeded`, not `denialCode`, so a caller can tell
   * "later" from "never"; one that permissions or auditing deny too is answered `denialCode`.
   * Either counts towards blocking the connection ({@link countRateControlDenial}).
   */
  /** The target of a call stays known for as long as its stream does. */
  private keepStreamTarget(callbackId: number, context: object): void {
    const target = this.callTargets.get(callbackId);
    if (target) this.streamTargets.set(context, target);
  }

  /**
   * Asks the managers about a request that acts on a call in progress. They are those of the
   * resource or the type the call is on: with the default managers alone, one that denies
   * `PullStream` or `TerminateExecution` on a resource would never be asked.
   */
  private tryApplyCallManagers(
    executionCallbackId: number,
    action: ActionType,
    callbackId: number,
  ): Promise<boolean> {
    const context = this.invocations.get(executionCallbackId);
    const target =
      (context && this.streamTargets.get(context)) ?? this.callTargets.get(executionCallbackId);
    return this.tryApplyManagers(
      target?.member ?? null,
      target?.resource ?? null,
      action,
      callbackId,
      ErrorType.Management,
      ExceptionCode.NotAllowed,
      false,
      target?.typeDef ?? null,
    );
  }

  private async tryApplyManagers(
    member: MemberTemplate | null,
    resource: IResource | null,
    action: ActionType,
    callbackId: number,
    denialErrorType: ErrorType,
    denialCode: ExceptionCode,
    supportsDelay = false,
    /** For an operation on a type and not on a resource: the type, whose managers are asked. */
    typeDef: ITypeDef | null = null,
  ): Promise<boolean> {
    if (!this.warehouse) return true;

    const context = new ResourceManagerContext(
      this.warehouse,
      this,
      this.getAuthenticationSession(),
      resource,
      member,
      action,
      this,
      [],
      null,
      supportsDelay,
    );

    try {
      const evaluation = this.warehouse.evaluateManagers(context, this.typeManagers(typeDef));
      const rateDenied = evaluation.rateControl === Ruling.Denied;
      if (rateDenied && evaluation.permissions === Ruling.Allowed && evaluation.auditing !== Ruling.Denied) {
        this.denyRateControlled(
          callbackId,
          evaluation.rateControlDenialReason ?? "Rate control denied the operation.",
        );
        return false;
      }
      if (!evaluation.isAllowed) {
        if (rateDenied) this.countRateControlDenial();
        this.sendError(
          denialErrorType,
          callbackId,
          denialCode,
          evaluation.permissionsDenialReason ??
            evaluation.auditingDenialReason,
        );
        return false;
      }
      if (evaluation.delay > 0) {
        if (!supportsDelay) {
          this.denyRateControlled(callbackId, `Delayed \`${ActionType[action]}\` operations are not supported.`);
          return false;
        }
        await new Promise<void>((resolve) => setTimeout(resolve, evaluation.delay));
        // Blocked meanwhile: the connection is closing and answers nothing.
        if (this.rateControlBlocked) return false;
      }
      return true;
    } catch (error) {
      this.sendError(
        denialErrorType,
        callbackId,
        denialCode,
        error instanceof Error ? error.message : String(error),
      );
      return false;
    }
  }

  /** Answers a request that rate control denied, and counts it (C# `DenyRateControlledRequest`). */
  private denyRateControlled(callbackId: number, message: string): void {
    this.sendError(ErrorType.Management, callbackId, ExceptionCode.RateLimitExceeded, message);
    this.countRateControlDenial();
  }

  /** Counts a denial, and blocks and closes the connection of a peer that had too many. */
  private countRateControlDenial(): void {
    const configuration = this.warehouse!.configuration.rateControl;
    const now = monotonicNow();
    const window = configuration.denialWindowMs > 0 ? configuration.denialWindowMs : 60_000;
    if (this.rateControlWindowStarted === undefined || now - this.rateControlWindowStarted > window) {
      this.rateControlWindowStarted = now;
      this.rateControlDenials = 0;
    }
    this.rateControlDenials++;
    if (
      this.rateControlBlocked
      || configuration.denialsBeforeConnectionBlock <= 0
      || this.rateControlDenials < configuration.denialsBeforeConnectionBlock
    )
      return;
    this.rateControlBlocked = true;
    this.rateControlCloseTimer = setTimeout(
      () => this.closeTransport(),
      Math.max(configuration.connectionBlockDelayMs, 0),
    );
  }

  private beginPeerAttachment(
    resourceId: number,
    reattach = false,
  ): { code: ExceptionCode; message: string } | null {
    const configuration = this.warehouse?.configuration.resourceAttachments
      ?? this.defaultResourceAttachmentConfiguration;

    // A reattach of a resource this connection has attached is how a peer asks for the state
    // again when its copy cannot be trusted (docs/tensor-type.md, "Region updates"). It
    // replaces the attachment and does not add one.
    const replaces = reattach && this.subscriptions.has(resourceId);

    if (
      configuration.rejectDuplicateAttachments
      && ((this.subscriptions.has(resourceId) && !replaces)
        || this.peerAttachmentRequests.has(resourceId))
    )
      return {
        code: ExceptionCode.AlreadyAttached,
        message: `Resource ${resourceId} is already attached or being attached by this connection.`,
      };

    if (
      configuration.maximumPendingAttachmentsPerConnection > 0
      && this.peerAttachmentRequests.size
        >= configuration.maximumPendingAttachmentsPerConnection
    )
      return {
        code: ExceptionCode.AttachmentLimitExceeded,
        message: "The pending resource attachment limit for this connection was reached.",
      };

    if (
      configuration.maximumAttachedResourcesPerConnection > 0
      && this.subscriptions.size - (replaces ? 1 : 0) + this.peerAttachmentRequests.size
        >= configuration.maximumAttachedResourcesPerConnection
    )
      return {
        code: ExceptionCode.AttachmentLimitExceeded,
        message: "The resource attachment limit for this connection was reached.",
      };

    this.peerAttachmentRequests.add(resourceId);
    return null;
  }

  /**
   * The type id this node reports for a resource it serves. The definition of a relayed resource
   * (an `EpResource`) has an id that this node gave it, never the next node's, which can name
   * another class here (dotnet's `RemoteTypeDef.ServedId`).
   */
  private reportedTypeDefId(resource: IResource): bigint {
    if (resource instanceof EpResource) return this.warehouse!.relayedTypeDefId(resource.instance!.definition);
    return this.warehouse!.getLocalTypeDefByType(resource.constructor).id;
  }

  /** Server handler: send current property values and subscribe the peer to changes. */
  private async epRequestAttachResource(callbackId: number, tdu: PlainTdu | null): Promise<void> {
    if (!tdu || !this.warehouse) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.ParseError);
      return;
    }

    let instanceId: number;
    try {
      instanceId = Number(this.decode(tdu));
    } catch {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.ParseError);
      return;
    }

    const rejection = this.beginPeerAttachment(instanceId);
    if (rejection) {
      this.sendError(ErrorType.Management, callbackId, rejection.code, rejection.message);
      return;
    }

    try {
      const resource = this.warehouse.getById(instanceId);
      if (!resource?.instance) {
        this.sendError(ErrorType.Management, callbackId, ExceptionCode.ResourceNotFound);
        return;
      }

      if (
        !(await this.tryApplyManagers(
          null,
          resource,
          ActionType.Attach,
          callbackId,
          ErrorType.Management,
          ExceptionCode.AttachDenied,
        ))
      )
        return;

      const instance = resource.instance;
      if (!instance) return;
      const head = instance.cursor;
      const propertyValues = this.composePropertyValueArray(instanceId);
      const typeDefId = this.reportedTypeDefId(resource);

      this.subscribeToInstance(instanceId);
      this.sendReply(
        EpPacketReply.Completed,
        callbackId,
        u64(typeDefId),
        head.generation.data,
        u64(head.revision),
        instance.link ?? "",
        u8(0), // hops is a protocol byte, not a signed inferred JS integer
        propertyValues,
      );
    } catch (error) {
      // A reply whose ragged offsets do not fit fails to compose, as a too-large reply value
      // does (docs/tensor-ragged.md, "Properties, heads and loading").
      if (error instanceof RemoteParserLimitException)
        this.sendError(ErrorType.Exception, callbackId, ExceptionCode.ParserLimitExceeded, error.message);
      else
        this.sendError(
          ErrorType.Management,
          callbackId,
          ExceptionCode.GeneralFailure,
          String(error),
        );
    } finally {
      this.peerAttachmentRequests.delete(instanceId);
    }
  }

  private populateLocalLimitHeaders(): void {
    this.localHeaders.set(EpAuthPacketHeader.Version, EP_PROTOCOL_VERSION);
    // Sent wherever the version is (docs/protocol-compatibility.md, "Features").
    this.localHeaders.set(EpAuthPacketHeader.Features, typedList(t.u16, [...EP_LOCAL_FEATURES]));
    const parser = this.warehouse?.configuration.parser ?? this.defaultParserConfiguration;
    const encryption = this.warehouse?.configuration.encryption ?? this.defaultEncryptionConfiguration;
    this.localHeaders.set(EpAuthPacketHeader.MaximumPacketSize, parser.maximumPacketSize);
    this.localHeaders.set(EpAuthPacketHeader.MaximumAllocationSize, parser.maximumAllocationSize);
    this.localHeaders.set(EpAuthPacketHeader.MaximumCollectionItems, parser.maximumCollectionItems);
    this.localHeaders.set(
      EpAuthPacketHeader.MaximumTypeMetadataDepth,
      parser.maximumTypeMetadataDepth,
    );
    this.localHeaders.set(
      EpAuthPacketHeader.MaximumEncryptedRecordSize,
      encryption.maximumRecordSize,
    );
  }

  /**
   * Server handler: send only properties modified after the caller's known
   * age. Accepts either a resource link (string) or a previously-known
   * instance id (number) — the id is not permanent (the remote node may
   * free/recreate a resource from memory), but the link is, so reconnecting
   * clients resolve by link. Reply leads with the resolved id so the caller
   * can detect it changed since its last attach.
   */
  private async epRequestReattachResource(callbackId: number, tdu: PlainTdu | null): Promise<void> {
    if (!tdu || !this.warehouse) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.ParseError);
      return;
    }

    // linkOrId, generation, revision, and optionally the ages.
    let parsed: unknown[];
    let requestedCursor: ResourceCursor;
    try {
      const decoded = this.decode(tdu);
      if (!Array.isArray(decoded) || decoded.length < 3) throw new Error("Too few arguments.");
      parsed = decoded;
      requestedCursor = cursorFromWire(parsed[1], parsed[2]);
    } catch {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.ParseError);
      return;
    }

    const linkOrId = parsed[0];
    // Optionally the age of the proxy's copy of each property it lists
    // (docs/tensor-reattach.md).
    const proxyAges = readProxyAges(parsed[3]);

    let resource: IResource | undefined;
    if (typeof linkOrId === "string") {
      try {
        resource = await this.warehouse.query(linkOrId);
      } catch {
        resource = undefined;
      }
    } else {
      resource = this.warehouse.getById(Number(linkOrId));
    }

    if (!resource?.instance) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.ResourceNotFound);
      return;
    }

    const instance = resource.instance;
    if (!instance) return;
    const resolvedId = instance.id;
    const rejection = this.beginPeerAttachment(resolvedId, true);
    if (rejection) {
      this.sendError(ErrorType.Management, callbackId, rejection.code, rejection.message);
      return;
    }

    try {
      if (
        !(await this.tryApplyManagers(
          null,
          resource,
          ActionType.Attach,
          callbackId,
          ErrorType.Management,
          ExceptionCode.AttachDenied,
        ))
      )
        return;

      const typeDefId = this.reportedTypeDefId(resource);
      const head = instance.cursor;
      const reset = !requestedCursor.generation.equals(head.generation);
      // What this connection skipped for a slow peer is older than the peer's cursor may be,
      // so the delta has to name it. The reply carries the current values, so those
      // properties are live again once it is queued.
      const stale = this.takeStaleProperties(resolvedId);

      // A box travels like a region notification: within the peer's allocation limit, and
      // all of them within a quarter of its packet limit.
      let boxBytes = 0;
      const boxFits = (box: Tensor): boolean => {
        const allocation = this.remoteLimit(EpAuthPacketHeader.MaximumAllocationSize);
        const packet = this.remoteLimit(EpAuthPacketHeader.MaximumPacketSize);
        const bytes = box.data.byteLength;
        if (allocation > 0 && bytes > allocation) return false;
        if (packet > 0 && boxBytes + bytes > Math.floor(packet / 4)) return false;
        boxBytes += bytes;
        return true;
      };

      // The values, the boxes and their ages are read here, and the subscription and the
      // reply follow in the same turn: they are of one moment.
      const delta = instance.serializeDelta(
        reset ? undefined : requestedCursor.revision,
        stale,
        reset ? undefined : proxyAges,
        this.maximumRegionDeltaBoxes,
        boxFits,
      );
      // As in an attach, what this peer may not read is left out, values and regions alike.
      const mayRead = (index: number): boolean => {
        const property = instance.definition.getPropertyByIndex(index);
        return !!property && this.isActionAllowed(resource, ActionType.GetProperty, property);
      };
      delta.properties = delta.properties.filter((state) => mayRead(state.index));
      if (delta.regions) {
        for (const index of [...delta.regions.keys()]) if (!mayRead(index)) delta.regions.delete(index);
        if (delta.regions.size === 0) delta.regions = undefined;
      }
      const propertyValues = this.composePropertyValueMap(instance, delta.properties, boxBytes);
      if (this.subscriptions.has(resolvedId)) {
        // The attachment is replaced, and its event subscriptions go with it: the peer
        // subscribes again to what it still listens to.
        this.subscriptions.get(resolvedId)?.();
        this.subscriptions.delete(resolvedId);
        this.dropEventSubscriptions(resolvedId, resource);
      }
      this.subscribeToInstance(resolvedId);

      const reply: unknown[] = [
        u32(resolvedId),
        u64(typeDefId),
        head.generation.data,
        u64(head.revision),
        instance.link ?? "",
        u8(0),
        reset,
        propertyValues,
      ];
      // The ninth item is there only when a property is answered with regions.
      if (delta.regions) {
        const regions = new Map<number, unknown>();
        for (const [index, region] of delta.regions)
          regions.set(index, [
            u64(BigInt(region.age)),
            region.date ?? null,
            u64(region.base),
            region.boxes.map((box) => [typedList(t.u32, [...box.offset]), box.value]),
          ]);
        reply.push(typedMap(t.u16, t.dynamic, regions));
      }
      this.sendReply(EpPacketReply.Completed, callbackId, ...reply);
    } catch (error) {
      // A reply whose ragged offsets do not fit fails to compose, as a too-large reply value
      // does (docs/tensor-ragged.md, "Properties, heads and loading").
      if (error instanceof RemoteParserLimitException)
        this.sendError(ErrorType.Exception, callbackId, ExceptionCode.ParserLimitExceeded, error.message);
      else
        this.sendError(
          ErrorType.Management,
          callbackId,
          ExceptionCode.GeneralFailure,
          String(error),
        );
    } finally {
      this.peerAttachmentRequests.delete(resolvedId);
    }
  }

  /** Server handler: resolve a resource path to an instance id. */
  private epRequestGetResourceIdByLink(callbackId: number, tdu: PlainTdu | null): void {
    if (!tdu || !this.warehouse) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.ParseError);
      return;
    }

    const link = String(this.decode(tdu) ?? "");
    this.warehouse.query(link).then(
      (resource) => {
        // A resource the peer may not attach is answered as one that is not there, so that the
        // answer does not tell which paths exist (as the C# node).
        if (!resource?.instance || !this.isActionAllowed(resource, ActionType.Attach)) {
          this.sendError(ErrorType.Management, callbackId, ExceptionCode.ResourceNotFound);
          return;
        }
        this.sendReply(EpPacketReply.Completed, callbackId, resource.instance.id);
      },
      () => this.sendError(ErrorType.Management, callbackId, ExceptionCode.ResourceNotFound),
    );
  }

  /** Server handler: compose and reply with a registered TypeDef by its numeric id. */
  private typeDefInfoWithSignature(td: ITypeDef & { kind: TypeDefKind; template: TypeDef }): TypeDefInfo {
    const info = typeDefInfoFromTypeDef(td.id, td.kind, td.template);
    info.signature =
      td instanceof LocalTypeDef
        ? localTypeDefSignature(td, this.warehouse!)
        : computeTypeDefSignature(td.kind, td.template, this.warehouse!);
    return info;
  }

  // Validates a client's cached definitions by name and signature, answering with only the
  // differences. See docs/typedef-sync.md.
  private async epRequestSyncTypeDefs(callbackId: number, tdu: PlainTdu | null): Promise<void> {
    if (!tdu || !this.warehouse) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.ParseError);
      return;
    }

    try {
      const value = this.decode(tdu);
      const items: unknown[] = value === undefined || value === null ? [] : Array.isArray(value) ? value : [];
      // A cache larger than the whole registry is not a cache.
      if (items.length > 65536) throw new RangeError("The TypeDef cache list is too large.");

      const moved: Array<[bigint, bigint]> = [];
      const removed: bigint[] = [];
      const updated: Array<[bigint, bigint, Uint8Array]> = [];
      this.ensureServedTypeDefs();

      for (const item of items) {
        if (!(item instanceof Map)) throw new TypeError("A TypeDef cache entry must be an indexed map.");
        const id = asBigInt(item.get(0));
        const name = String(item.get(1) ?? "");
        const signature = asBigInt(item.get(4) ?? 0n);

        // A well-known definition is never cached by a client, so never validated here.
        if (isWellKnownTypeDefId(id)) {
          removed.push(id);
          continue;
        }
        // A relayed definition is known by the id this node gave it; only the one the client holds
        // is confirmed, and a changed one is fetched again.
        const relayed = this.warehouse.relayedDefinitionById(id);
        if (
          relayed?.definition.className === name &&
          this.isTypeDefViewAllowed() &&
          computeTypeDefSignature(relayed.kind, relayed.definition, this.warehouse, true) === signature
        )
          continue;

        const served = this.warehouse.getLocalTypeDefByName(name);
        if (!(served instanceof LocalTypeDef) || !this.isTypeDefViewAllowed(served)) {
          removed.push(id);
          continue;
        }

        if (localTypeDefSignature(served, this.warehouse) === signature) {
          if (served.id !== id) moved.push([id, served.id]);
          continue;
        }

        updated.push([
          id,
          served.id,
          compose(this.typeDefInfoWithSignature(served), this.warehouse, this),
        ]);
      }

      const indexed = (entries: Array<[number, unknown]>) => new TypedMap(t.u8, t.dynamic, entries);
      this.sendReply(
        EpPacketReply.Completed,
        callbackId,
        indexed([
          [0, moved.map(([oldId, newId]) => indexed([[0, u64(oldId)], [1, u64(newId)]]))],
          [1, removed.map((id) => u64(id))],
          [
            2,
            updated.map(([oldId, newId, definition]) =>
              indexed([[0, u64(oldId)], [1, u64(newId)], [2, definition]]),
            ),
          ],
        ]),
      );
    } catch (error) {
      this.sendError(
        ErrorType.Management,
        callbackId,
        ExceptionCode.ParseError,
        error instanceof Error ? error.message : String(error),
      );
    }
  }

  // A definition is registered lazily, on first use, so a node that has not been asked about a
  // class yet does not know its name. Register the classes of the hosted resources and, through
  // their signatures, every record and enum their members refer to, so the names a client cached
  // are answered from the whole contract and not from whatever happened to be used already.
  private ensureServedTypeDefs(): void {
    const warehouse = this.warehouse!;
    warehouse.registerHostedTypeDefs();
    let known = -1;
    for (let pass = 0; pass < 8; pass++) {
      const definitions = warehouse.localTypeDefList();
      if (definitions.length === known) break;
      known = definitions.length;
      for (const definition of definitions)
        if (definition instanceof LocalTypeDef) localTypeDefSignature(definition, warehouse);
    }
  }

  // Same permission as TypeDefById, evaluated without replying so a batch can drop single entries.
  /**
   * The managers the class of a local type declares, for an operation that has no resource to
   * take them from (a static call, a type definition): without them only the default managers
   * would be asked, and a type its managers guard would be open. Throws when one is not
   * registered, which every caller counts as a denial.
   */
  private typeManagers(typeDef: ITypeDef | null | undefined): IResourceManager[] | undefined {
    const defined = typeDef instanceof LocalTypeDef ? typeDef.definedType : undefined;
    return defined && this.warehouse ? this.warehouse.resolveResourceManagers(defined) : undefined;
  }

  private isTypeDefViewAllowed(typeDef: ITypeDef | null = null): boolean {
    if (!this.warehouse) return true;
    try {
      const evaluation = this.warehouse.evaluateManagers(
        new ResourceManagerContext(
          this.warehouse,
          this,
          this.getAuthenticationSession(),
          null,
          null,
          ActionType.ViewTypeDef,
          this,
          [],
          null,
          false,
        ),
        this.typeManagers(typeDef),
      );
      return evaluation.isAllowed && evaluation.delay <= 0;
    } catch {
      return false;
    }
  }

  private async epRequestTypeDefById(callbackId: number, tdu: PlainTdu | null): Promise<void> {
    // A well-known definition is answered from its fixed TypeDefInfo, never composed from the
    // definition (docs/tensor-quantized.md, "Well-known definitions"), with or without a warehouse.
    if (tdu) {
      let requested: bigint | null = null;
      try {
        requested = asBigInt(this.decode(tdu));
      } catch {
        requested = null;
      }
      if (requested !== null && isWellKnownTypeDefId(requested)) {
        const builtIn = wellKnownTypeDefById(requested);
        if (!builtIn) {
          this.sendError(ErrorType.Management, callbackId, ExceptionCode.TypeDefNotFound);
          return;
        }
        if (
          !(await this.tryApplyManagers(
            null,
            null,
            ActionType.ViewTypeDef,
            callbackId,
            ErrorType.Management,
            ExceptionCode.NotAllowed,
          ))
        )
          return;
        this.sendReply(EpPacketReply.Completed, callbackId, builtIn.info.answer);
        return;
      }
    }

    if (!tdu || !this.warehouse) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.ParseError);
      return;
    }

    const id = asBigInt(this.decode(tdu));
    const relayed = this.relayedResourceOf(id);
    if (relayed) {
      await this.sendTypeDefOf(callbackId, relayed);
      return;
    }

    // A record, an enum or another type that a relayed definition or value refers to.
    const foreign = this.warehouse.relayedTypeDefById(id);
    let local: ITypeDef | undefined;
    try {
      local = foreign ?? this.warehouse.getLocalTypeDefById(id);
    } catch {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.TypeDefNotFound);
      return;
    }
    if (!foreign && !(local instanceof LocalTypeDef)) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.TypeDefNotFound);
      return;
    }

    if (
      !(await this.tryApplyManagers(
        null,
        null,
        ActionType.ViewTypeDef,
        callbackId,
        ErrorType.Management,
        ExceptionCode.NotAllowed,
        false,
        local,
      ))
    )
      return;

    if (foreign) {
      this.sendReply(
        EpPacketReply.Completed,
        callbackId,
        this.relayedTypeDefPayload(id, foreign.kind, foreign.template),
      );
      return;
    }
    const served = local as LocalTypeDef;
    const info = typeDefInfoFromTypeDef(served.id, served.kind, served.template);
    info.signature = localTypeDefSignature(served, this.warehouse);
    this.sendReply(EpPacketReply.Completed, callbackId, compose(info, this.warehouse, this));
  }

  /** Server handler: compose and reply with a resource's TypeDef. */
  private async epRequestTypeDefByResourceId(callbackId: number, tdu: PlainTdu | null): Promise<void> {
    if (!tdu || !this.warehouse) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.ParseError);
      return;
    }

    const resourceId = Number(this.decode(tdu));
    const resource = this.warehouse.getById(resourceId);
    if (!resource?.instance) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.ResourceNotFound);
      return;
    }
    await this.sendTypeDefOf(callbackId, resource);
  }

  /** Answers with the definition of `resource`, when its managers let the peer view it. */
  private async sendTypeDefOf(callbackId: number, resource: IResource): Promise<void> {
    if (
      !(await this.tryApplyManagers(
        null,
        resource,
        ActionType.ViewTypeDef,
        callbackId,
        ErrorType.Management,
        ExceptionCode.NotAllowed,
      ))
    )
      return;

    const warehouse = this.warehouse!;
    const { definition } = resource.instance!;
    if (resource instanceof EpResource) {
      this.sendReply(
        EpPacketReply.Completed,
        callbackId,
        this.relayedTypeDefPayload(this.reportedTypeDefId(resource), TypeDefKind.Resource, definition),
      );
      return;
    }
    const { kind } = warehouse.getLocalTypeDefByType(resource.constructor);
    const info = typeDefInfoFromTypeDef(this.reportedTypeDefId(resource), kind, definition);
    info.signature = computeTypeDefSignature(kind, definition, warehouse);
    this.sendReply(EpPacketReply.Completed, callbackId, compose(info, this.warehouse, this));
  }

  /**
   * A definition of another node as this one serves it: under `id`, which this node gave it. Its
   * parent too goes out under an id of this node, or not at all when this node has not received
   * it: the next node's id would name another type here (dotnet's `ServedParentId`).
   */
  private relayedTypeDefPayload(id: bigint, kind: TypeDefKind, definition: TypeDef): Uint8Array {
    const warehouse = this.warehouse!;
    const info = typeDefInfoFromTypeDef(id, kind, definition);
    const parent = warehouse.relayedParentOf(definition);
    info.parent = parent && warehouse.relayTypeDef(parent);
    info.signature = computeTypeDefSignature(kind, definition, warehouse, true);
    return compose(info, warehouse, this);
  }

  /**
   * @internal How a reference to `typeDef`, a definition another node sent, is written to this
   * peer: by the peer's own id when it is the peer's definition, and otherwise as a type of this
   * node, which relays it, under the id this node gave it.
   */
  typeDefReference(typeDef: ITypeDef): { id: bigint; remote: boolean } {
    const { id } = typeDef;
    if (!(typeDef instanceof RemoteTypeDef) || !this.warehouse) return { id, remote: false };
    if (this.cachedTypeDefs.get(id) === typeDef || this.neededTypeDefs.get(id) === typeDef)
      return { id, remote: false };
    // The peer has the very same type, such as the one it sent on an earlier connection.
    if (typeDef.signature !== 0n)
      for (const own of this.cachedTypeDefs.values())
        if (own.signature === typeDef.signature && own.name === typeDef.name) return { id: own.id, remote: false };
    return { id: this.warehouse.relayTypeDef(typeDef), remote: true };
  }

  /** Server handler: batch name -> id lookup. Misses are skipped, not errored. */
  private async epRequestTypeDefIdsByNames(callbackId: number, tdu: PlainTdu | null): Promise<void> {
    if (!tdu || !this.warehouse) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.ParseError);
      return;
    }

    let names: unknown[];
    try {
      names = (this.decode(tdu) as unknown[]) ?? [];
    } catch {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.ParseError);
      return;
    }

    const resolved = names
      .map((n) => this.warehouse!.getLocalTypeDefByName(String(n)))
      .filter((td): td is ITypeDef => td != null);

    if (resolved.length === 0) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.TypeDefNotFound);
      return;
    }

    // Each type is asked of its own managers; one refusal refuses the request.
    for (const typeDef of resolved)
      if (
        !(await this.tryApplyManagers(
          null,
          null,
          ActionType.ViewTypeDef,
          callbackId,
          ErrorType.Management,
          ExceptionCode.NotAllowed,
          false,
          typeDef,
        ))
      )
        return;

    this.sendReply(
      EpPacketReply.Completed,
      callbackId,
      resolved.map((td) => u64(td.id)),
    );
  }

  /**
   * Server handler (Query, 0xB): resolve a link and reply with full resource
   * references for children the caller may Attach. The receiver's async
   * decoder attaches those references before completing the request.
   */
  private async epRequestQueryResources(callbackId: number, tdu: PlainTdu | null): Promise<void> {
    if (!tdu || !this.warehouse) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.ParseError);
      return;
    }

    const link = String(this.decode(tdu) ?? "");
    let resource: IResource | undefined;
    try {
      resource = await this.warehouse.query(link);
    } catch {
      resource = undefined;
    }
    if (!resource?.instance) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.ResourceNotFound);
      return;
    }

    // The children of a resource are told to a peer that may attach it (as the C# node).
    if (!this.isActionAllowed(resource, ActionType.Attach)) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.NotAllowed);
      return;
    }

    const children = await resource.instance.store.children<IResource>(resource);
    const allowed = children.filter((child) => this.isActionAllowed(child, ActionType.Attach));
    this.sendReply(EpPacketReply.Completed, callbackId, allowed);
  }

  /**
   * Server handler (LinkTypeDefs, 0xC): resolve a link, reply with the
   * composed TypeDef payloads for the resource's type and every type it
   * transitively references through property/argument/return `Tru`s — a
   * bulk fetch of a type's full dependency graph in one round trip. Remote
   * (relayed) types are unsupported, matching dotnet.
   */
  private async epRequestLinkTypeDefs(callbackId: number, tdu: PlainTdu | null): Promise<void> {
    if (!tdu || !this.warehouse) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.ParseError);
      return;
    }

    const link = String(this.decode(tdu) ?? "");
    let resource: IResource | undefined;
    try {
      resource = await this.warehouse.query(link);
    } catch {
      resource = undefined;
    }
    if (!resource?.instance) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.ResourceNotFound);
      return;
    }

    const local = this.warehouse.getLocalTypeDefByType(resource.constructor);
    if (!(local instanceof LocalTypeDef)) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.NotSupported);
      return;
    }

    if (
      !(await this.tryApplyManagers(
        null,
        resource,
        ActionType.ViewTypeDef,
        callbackId,
        ErrorType.Management,
        ExceptionCode.NotAllowed,
      ))
    )
      return;

    const closure = new Map<bigint, LocalTypeDef>();
    collectTypeDefDependencies(local, closure);
    const payloads = [...closure.values()].map((td) =>
      compose(this.typeDefInfoWithSignature(td), this.warehouse, this),
    );
    this.sendReply(EpPacketReply.Completed, callbackId, payloads);
  }

  /**
   * Silent (no error reply) permission check, for filtering a list of
   * candidates (e.g. Query's children) rather than gating a single request.
   */
  private isActionAllowed(
    resource: IResource | null,
    action: ActionType,
    member: MemberTemplate | null = null,
  ): boolean {
    if (!this.warehouse) return true;
    const context = new ResourceManagerContext(
      this.warehouse,
      this,
      this.getAuthenticationSession(),
      resource,
      member,
      action,
      this,
    );
    try {
      return this.warehouse.evaluateManagers(context).isAllowed;
    } catch {
      return false;
    }
  }

  /**
   * Server handler: pure per-connection bookkeeping — stop notifying *this*
   * connection about a resource; the resource itself keeps living in the
   * warehouse for other subscribers. The cleanup closure is the same one
   * {@link subscribeToInstance} stores on attach.
   */
  private async epRequestDetachResource(callbackId: number, tdu: PlainTdu | null): Promise<void> {
    if (!tdu || !this.warehouse) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.ParseError);
      return;
    }

    const resourceId = Number(this.decode(tdu));
    const resource = this.warehouse.getById(resourceId);
    if (!resource?.instance) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.ResourceNotFound);
      return;
    }

    if (
      !(await this.tryApplyManagers(
        null,
        resource,
        ActionType.Detach,
        callbackId,
        ErrorType.Management,
        ExceptionCode.NotAllowed,
      ))
    )
      return;

    this.subscriptions.get(resourceId)?.();
    this.subscriptions.delete(resourceId);
    // The event subscriptions end with the attachment: a later one asks for them again, and
    // is checked again.
    this.dropEventSubscriptions(resourceId, resource);
    this.sendReply(EpPacketReply.Completed, callbackId);
  }

  /**
   * Server handler: rename a resource within its current parent (dotnet's
   * MoveResource never actually re-parents — same restriction here, no `/`
   * allowed in the new name). Unlike dotnet, which gets away with a bare
   * `Instance.Name = name` assignment, ts's `MemoryStore.link()` tracks a
   * resource's path via a separate `instance.variables` entry rather than
   * deriving it from `Instance.name` — so the rename has to go through
   * `IStore.move()`, which keeps both in sync.
   */
  private async epRequestMoveResource(callbackId: number, tdu: PlainTdu | null): Promise<void> {
    if (!tdu || !this.warehouse) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.ParseError);
      return;
    }

    let args: unknown[];
    try {
      args = this.decode(tdu) as unknown[];
    } catch {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.ParseError);
      return;
    }

    const resourceId = Number(args[0]);
    const newName = String(args[1] ?? "");
    if (newName.includes("/")) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.NotSupported);
      return;
    }

    const resource = this.warehouse.getById(resourceId);
    if (!resource?.instance) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.ResourceNotFound);
      return;
    }

    if (
      !(await this.tryApplyManagers(
        null,
        resource,
        ActionType.Rename,
        callbackId,
        ErrorType.Management,
        ExceptionCode.RenameDenied,
      ))
    )
      return;

    const store = resource.instance.store;
    const relativeLink = store.link(resource) ?? resource.instance.name;
    const parts = relativeLink.split("/");
    parts[parts.length - 1] = newName;
    await store.move(resource, parts.join("/"));
    this.sendReply(EpPacketReply.Completed, callbackId);
  }

  /** Server handler: remove a resource from the warehouse and its store. */
  private async epRequestDeleteResource(callbackId: number, tdu: PlainTdu | null): Promise<void> {
    if (!tdu || !this.warehouse) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.ParseError);
      return;
    }

    const resourceId = Number(this.decode(tdu));
    const resource = this.warehouse.getById(resourceId);
    if (!resource?.instance) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.ResourceNotFound);
      return;
    }

    if (
      !(await this.tryApplyManagers(
        null,
        resource,
        ActionType.Delete,
        callbackId,
        ErrorType.Management,
        ExceptionCode.DeleteDenied,
      ))
    )
      return;

    if (this.warehouse.remove(resource)) this.sendReply(EpPacketReply.Completed, callbackId);
    else this.sendError(ErrorType.Management, callbackId, ExceptionCode.DeleteFailed);
  }

  /**
   * Server handler: create a resource of a type already registered on this
   * warehouse (no dynamic/generic creation — matches dotnet's
   * `Activator.CreateInstance`-on-a-known-compiled-`Type` restriction).
   */
  private async epRequestCreateResource(callbackId: number, tdu: PlainTdu | null): Promise<void> {
    if (!tdu || !this.warehouse) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.ParseError);
      return;
    }

    let args: unknown[];
    try {
      args = this.decode(tdu) as unknown[];
    } catch {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.ParseError);
      return;
    }

    const path = String(args[0] ?? "");
    const typeIdOrName = args[1];
    const props = (args[2] as Map<number, unknown> | undefined) ?? new Map<number, unknown>();
    const attrs = (args[3] as Map<string, unknown> | undefined) ?? undefined;

    let local: ITypeDef | undefined;
    try {
      local =
        typeof typeIdOrName === "string"
          ? this.warehouse.getLocalTypeDefByName(typeIdOrName)
          : this.warehouse.getLocalTypeDefById(asBigInt(typeIdOrName));
    } catch {
      local = undefined;
    }
    if (!local || !(local instanceof LocalTypeDef)) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.ClassNotFound);
      return;
    }

    const parts = path.replace(/^\/+/, "").split("/");
    const parentPath = parts.slice(0, -1).join("/");
    let parent: IResource | undefined;
    try {
      parent = await this.warehouse.query(parentPath);
    } catch {
      parent = undefined;
    }
    if (!parent?.instance) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.StoreNotFound);
      return;
    }

    if (
      !(await this.tryApplyManagers(
        null,
        parent,
        ActionType.CreateResource,
        callbackId,
        ErrorType.Management,
        ExceptionCode.CreateDenied,
      ))
    )
      return;

    try {
      const instance = local.createInstance() as IResource;
      for (const [key, value] of props) {
        const name = local.template.getPropertyByIndex(memberIndexFromWire(key))?.name;
        if (name) local.setProperty(instance, name, value);
      }
      const put = await this.warehouse.put(path, instance, { attributes: attrs });
      this.sendReply(EpPacketReply.Completed, callbackId, put.instance!.id);
    } catch (e) {
      this.sendError(ErrorType.Exception, callbackId, ExceptionCode.RuntimeException, String(e));
    }
  }

  private subscribeToInstance(instanceId: number): void {
    const resource = this.warehouse?.getById(instanceId);
    if (!resource?.instance || this.subscriptions.has(instanceId)) return;

    const instance = resource.instance;
    // Whole value or region, composed once for all connections when it is a tensor, and never
    // left to pile up when the peer is slow.
    const onProp = (info: PropertyModificationInfo): void => {
      // Asked for every modification, as for every event below: an attached peer is not
      // thereby one that may read this property.
      if (!this.isActionAllowed(resource, ActionType.GetProperty, info.property)) return;
      this.sendPropertyModification(instanceId, info);
    };
    const onEvent = (info: {
      event: { index: number; subscribable?: boolean; argType?: Tru };
      value: unknown;
      cursor: ResourceCursor;
      recordedAt: Date;
    }): void => {
      if (info.event.subscribable && !this.eventSubscriptions.get(instanceId)?.has(info.event.index)) return;
      const event = instance.definition.getEventByIndex(info.event.index);
      if (!event || !this.isActionAllowed(resource, ActionType.ReceiveEvent, event)) return;
      try {
        this.sendNotification(
          EpPacketNotification.EventOccurred,
          instanceId,
          info.cursor.generation.data,
          u64(info.cursor.revision),
          info.recordedAt,
          u16(info.event.index),
          declaredWireValue(info.event.argType, info.value),
        );
      } catch (error) {
        // An argument the peer's limits refuse is not sent on this connection; the other
        // subscribers still receive it, and nothing is thrown into the code that raised it
        // (docs/tensor-arguments.md, "Events and stream items").
        this.refuseEvent(instanceId, info.event.index, error);
      }
    };
    instance.propertyModified.add(onProp);
    instance.eventOccurred.add(onEvent);
    this.subscriptions.set(instanceId, () => {
      instance.propertyModified.remove(onProp);
      instance.eventOccurred.remove(onEvent);
      this.takeStaleProperties(instanceId);
    });
  }

  /** An event this connection was not sent: counted, and told to {@link onEventRefused}. */
  private refuseEvent(resourceId: number, eventIndex: number, error: unknown): void {
    this.runtimeMetrics?.refusedEvent();
    try {
      this.onEventRefused?.({
        resourceId,
        eventIndex,
        reason: error instanceof Error ? error.message : String(error),
      });
    } catch {
      /* a listener of this connection does not reach the emitter either */
    }
  }

  /** Forget the event subscriptions of an attachment that is being replaced. */
  private dropEventSubscriptions(resourceId: number, resource: IResource): void {
    const subscribed = this.eventSubscriptions.get(resourceId);
    if (!subscribed) return;
    this.eventSubscriptions.delete(resourceId);
    if (!(resource instanceof EpResource)) return;
    // A relayed resource holds one upstream listener per event this peer subscribed to.
    for (const index of subscribed) {
      const key = `${resourceId}:${index}`;
      const listener = this.relayListeners.get(key);
      const event = resource.typeDef.getEventByIndex(index);
      if (listener && event) resource.off(event.name, listener);
      this.relayListeners.delete(key);
    }
  }

  /**
   * Send a modification to the peer, or make the property stale when it cannot be queued.
   * Called while the modification is raised, which is synchronous: that is what orders it
   * against the whole value a stale property is recovered with.
   */
  private sendPropertyModification(instanceId: number, info: PropertyModificationInfo): void {
    const index = info.property.index;

    const stale = this.staleProperties.get(instanceId);
    if (stale?.indexes.has(index)) {
      this.runtimeMetrics?.conflatedNotification();
      // The property changed, so a value the peer's limits refused may fit now.
      if (stale.unfit.delete(index)) this.recoverableStale++;
      this.scheduleStaleFlush();
      return;
    }

    const { wire, shared } = sharedModification(info, () =>
      declaredWireValue(info.property.valueType, info.value),
    );

    let packet: Uint8Array;
    if (shared) {
      if (!this.fitsPeerLimits(shared)) {
        // The peer would refuse the list or the descriptor itself, with or without the
        // elements. Its copy is behind from here on, so later regions must not reach it either.
        this.markStale(instanceId, index, true, true);
        return;
      }
      try {
        // What the peer's limits refuse travels as a head: the peer learns the revision and
        // reads the elements it wants (docs/tensor-large.md).
        packet = this.needsHead(shared) ? shared.getHead() : shared.get();
      } catch {
        this.markStale(instanceId, index, true, true);
        return;
      }
    } else {
      try {
        packet = EpPacket.composeNotification(
          EpPacketNotification.PropertyModified,
          this.composeArgs([
            instanceId,
            info.cursor.generation.data,
            u64(info.cursor.revision),
            info.recordedAt,
            u16(index),
            wire,
          ]),
        );
      } catch (error) {
        if (!(error instanceof RemoteParserLimitException)) throw error;
        this.markStale(instanceId, index, true, true);
        return;
      }
    }

    this.queueStatePacket(instanceId, index, packet, true, shared?.isRegion ?? false);
  }

  /**
   * Whether the peer accepts the form of a shared packet: the limits it advertised on the
   * items of a list and on the depth of a type descriptor, which are the same with and
   * without the elements. The limits on a packet and on what one value may make the peer
   * allocate do not refuse a notification: they make it travel as a head ({@link needsHead}).
   * Zero means no limit.
   */
  private fitsPeerLimits(shared: SharedPropertyPacket): boolean {
    const within = (header: EpAuthPacketHeader, amount: number): boolean => {
      const limit = this.remoteLimit(header);
      return limit === 0 || amount <= limit;
    };
    return (
      within(EpAuthPacketHeader.MaximumCollectionItems, shared.argumentCount) &&
      within(EpAuthPacketHeader.MaximumTypeMetadataDepth, shared.typeMetadataDepth) &&
      // The offsets of a ragged value travel with its head too (docs/tensor-ragged.md).
      shared.offsetsFit(
        this.remoteLimit(EpAuthPacketHeader.MaximumAllocationSize),
        this.remoteLimit(EpAuthPacketHeader.MaximumPacketSize),
      )
    );
  }

  /** Whether this connection is sent the head of a shared packet and not its elements. */
  private needsHead(shared: SharedPropertyPacket): boolean {
    return shared.needsHead(
      this.inlineTensorLimit,
      this.remoteLimit(EpAuthPacketHeader.MaximumAllocationSize),
      this.remoteLimit(EpAuthPacketHeader.MaximumPacketSize),
    );
  }

  /**
   * Hand a property notification to the transport. Returns false when it was not queued; the
   * property is then stale. On an encrypted connection the transport gets the record built
   * from the packet, so a shared packet is never changed.
   */
  private queueStatePacket(
    instanceId: number,
    index: number,
    packet: Uint8Array,
    respectHighMark: boolean,
    region: boolean,
  ): boolean {
    if (respectHighMark && this.outstandingStateBytes + packet.length > this.stateHighMark) {
      this.markStale(instanceId, index);
      return false;
    }

    try {
      this.send(packet);
    } catch (error) {
      // The encrypted record is over the limit the peer advertised, or the transport refused
      // it. A whole value the peer's limits refuse is not sent again until it changes.
      this.markStale(
        instanceId,
        index,
        respectHighMark,
        !region && error instanceof RemoteParserLimitException,
      );
      return false;
    }

    this.runtimeMetrics?.sentNotification(true, false);
    return true;
  }

  private markStale(instanceId: number, index: number, count = true, unfit = false): void {
    // Nothing is stale for a peer that is not attached.
    if (!this.subscriptions.has(instanceId)) return;

    let stale = this.staleProperties.get(instanceId);
    if (!stale) {
      stale = { indexes: new Set(), unfit: new Set() };
      this.staleProperties.set(instanceId, stale);
    }
    if (!stale.indexes.has(index)) {
      stale.indexes.add(index);
      this.recoverableStale++;
    }
    if (unfit && !stale.unfit.has(index)) {
      stale.unfit.add(index);
      this.recoverableStale--;
    }
    if (count) this.runtimeMetrics?.conflatedNotification();
    this.scheduleStaleFlush();
  }

  private makeLive(instanceId: number, index: number): void {
    const stale = this.staleProperties.get(instanceId);
    if (!stale) return;
    if (stale.indexes.delete(index) && !stale.unfit.delete(index)) this.recoverableStale--;
    if (stale.indexes.size === 0) this.staleProperties.delete(instanceId);
  }

  /**
   * Forget what is stale for a resource and return it. An attach or reattach reply carries
   * the current values, so the properties are live again once it is queued; a detached
   * resource has nothing to recover.
   */
  private takeStaleProperties(instanceId: number): Set<number> | undefined {
    const stale = this.staleProperties.get(instanceId);
    if (!stale) return undefined;
    this.staleProperties.delete(instanceId);
    this.recoverableStale -= stale.indexes.size - stale.unfit.size;
    if (this.recoverableStale === 0) this.cancelStaleFlush();
    return stale.indexes;
  }

  private clearStaleProperties(): void {
    this.staleProperties.clear();
    this.recoverableStale = 0;
    this.cancelStaleFlush();
  }

  private cancelStaleFlush(): void {
    if (this.staleFlushTimer !== undefined) clearTimeout(this.staleFlushTimer);
    this.staleFlushTimer = undefined;
  }

  /**
   * Arrange for the stale properties to be sent whole: at once when the transport is below the
   * low mark, otherwise at the next look at it. There is a timer only while a property is
   * stale that a flush can recover. The flush never runs inline: the caller is in the middle
   * of raising a modification.
   */
  private scheduleStaleFlush(waitForPoll = false): void {
    if (this.recoverableStale === 0) {
      this.cancelStaleFlush();
      return;
    }

    const immediate = !waitForPoll && this.outstandingStateBytes < this.stateLowMark;
    if (this.staleFlushTimer !== undefined) {
      if (!immediate || this.staleFlushImmediate) return;
      clearTimeout(this.staleFlushTimer);
    }

    this.staleFlushImmediate = immediate;
    this.staleFlushTimer = setTimeout(
      () => {
        this.staleFlushTimer = undefined;
        this.flushStaleProperties();
      },
      immediate ? 0 : EpConnection.StaleFlushPollMs,
    );
  }

  private flushStaleProperties(): void {
    let refused = false;

    try {
      flush: for (const [instanceId, stale] of [...this.staleProperties]) {
        const resource = this.warehouse?.getById(instanceId);
        const instance = resource?.instance;
        if (!resource || !instance || instance.isDestroyed || !this.subscriptions.has(instanceId)) {
          this.takeStaleProperties(instanceId);
          continue;
        }

        for (const index of [...stale.indexes]) {
          if (stale.unfit.has(index)) continue;
          // One whole value may take the count far above the low mark; the rest wait until
          // it has drained again.
          if (this.outstandingStateBytes >= this.stateLowMark) break flush;
          if (this.recoverStaleProperty(instanceId, resource, instance, index) === "refused") {
            refused = true;
            break flush;
          }
        }
      }
    } finally {
      // A refusal is not retried at once: nothing says the transport has changed its mind.
      this.scheduleStaleFlush(refused);
    }
  }

  /**
   * Send a stale property as its whole current value, with its current age as the revision.
   * Reading the value, composing it and handing it to the transport happen in one synchronous
   * step, so every later modification is raised, and sent, after it.
   */
  private recoverStaleProperty(
    instanceId: number,
    resource: IResource,
    instance: Instance,
    index: number,
  ): "sent" | "dropped" | "unfit" | "refused" {
    const property = instance.definition.getPropertyByIndex(index);
    if (!property) {
      this.makeLive(instanceId, index);
      return "dropped";
    }

    const value = isDynamicResource(resource)
      ? resource.getResourceProperty(index)
      : (resource as unknown as Record<string, unknown>)[property.name];
    const cursor = new ResourceCursor(
      instance.generation,
      BigInt(Math.trunc(instance.getAge(index) ?? 0)),
    );
    const recordedAt = instance.getModificationDate(index) ?? new Date();

    let packet: Uint8Array;
    try {
      const wire = declaredWireValue(property.valueType, value);
      if (wire instanceof Tensor || wire instanceof RaggedTensor || wire instanceof TensorHead) {
        const whole = new SharedPropertyPacket(
          instanceId,
          index,
          wire,
          undefined,
          cursor,
          recordedAt,
          0,
          this.warehouse,
        );
        if (!this.fitsPeerLimits(whole)) {
          this.markStale(instanceId, index, false, true);
          return "unfit";
        }
        // A whole value the peer's limits refuse is recovered as a head, which always fits.
        packet = this.needsHead(whole) ? whole.getHead() : whole.get();
      } else {
        packet = EpPacket.composeNotification(
          EpPacketNotification.PropertyModified,
          this.composeArgs([
            instanceId,
            cursor.generation.data,
            u64(cursor.revision),
            recordedAt,
            u16(index),
            wire,
          ]),
        );
      }
    } catch {
      // What cannot be composed for this peer stays stale; it is not retried on a timer.
      this.markStale(instanceId, index, false, true);
      return "unfit";
    }

    // Live first: a refusal by the transport makes it stale again.
    this.makeLive(instanceId, index);
    if (this.queueStatePacket(instanceId, index, packet, false, false)) return "sent";
    return this.staleProperties.get(instanceId)?.unfit.has(index) ? "unfit" : "refused";
  }

  /**
   * Serves a call under its deadline (docs/call-deadline.md, "Node"): the clock starts here, as
   * the request is read off the connection. A call that ends before it was bound is over when
   * `serve` is; one that was bound ends with `ServedCall.end`.
   */
  private async serveCall(callbackId: number, serve: (deadline: ServedDeadline) => Promise<boolean>): Promise<void> {
    const limit = this.warehouse?.configuration.connections.maximumCallsPerConnection ?? 0;
    if (limit > 0 && this.servedCalls.size >= limit && !this.servedCalls.has(callbackId)) {
      this.sendError(
        ErrorType.Management,
        callbackId,
        ExceptionCode.RateLimitExceeded,
        `This connection has ${limit} calls in progress, which is the most it may have.`,
      );
      return;
    }

    const session = this.leases.sessionToken;
    // The call is in progress, and can be cancelled, until it is answered or ends.
    const deadline: ServedDeadline = new ServedDeadline(
      (_milliseconds, { type, code, message }) => {
        if (!this.leases.isSession(session)) return;
        try {
          this.sendError(type, callbackId, code, message);
        } catch {
          /* the connection is gone, and the request with it */
        }
      },
      () => {
        if (this.servedCalls.get(callbackId) === deadline) {
          this.servedCalls.delete(callbackId);
          this.callTargets.delete(callbackId);
        }
      },
    );
    this.servedCalls.set(callbackId, deadline);
    let bound = false;
    try {
      bound = await serve(deadline);
    } catch (error) {
      // The call that failed here is answered by the caller, unless its deadline answered it.
      if (!deadline.passed) throw error;
    } finally {
      if (!bound) deadline.clear();
    }
  }

  /** Server handler: resolve the resource, invoke the function by index, reply with its result. */
  private epRequestInvokeFunction(callbackId: number, tdu: PlainTdu | null): Promise<void> {
    return this.serveCall(callbackId, (deadline) => this.serveInvokeFunction(callbackId, tdu, deadline));
  }

  /** @returns whether the call was bound, and ends with its `ServedCall` */
  private async serveInvokeFunction(
    callbackId: number,
    tdu: PlainTdu | null,
    deadline: ServedDeadline,
  ): Promise<boolean> {
    if (!tdu || !this.warehouse) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.ParseError);
      return false;
    }
    // The session the call arrived on: its ids mean nothing in the next one.
    const session = this.leases.sessionToken;

    const read = await this.readCall(callbackId, tdu, EpPacketRequest.InvokeFunction, deadline);
    if (!read) return false;

    const resourceId = Number(read.target[0]);
    const index = memberIndexFromWire(read.target[1]);

    const resource = this.warehouse.getById(resourceId);
    if (!resource?.instance) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.ResourceNotFound);
      return false;
    }

    const ft = resource.instance.definition.getFunctionByIndex(index);
    if (!ft) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.MethodNotFound);
      return false;
    }
    return this.serveResourceCall(callbackId, resource, ft, read, session, deadline);
  }

  /**
   * Serves a call that has been read, of function `ft` of `resource`: here, or at the next node for
   * a relayed resource.
   *
   * @returns whether the call was bound, and ends with its `ServedCall`
   */
  private async serveResourceCall(
    callbackId: number,
    resource: IResource,
    ft: FunctionTemplate,
    read: CallRequestRead,
    session: object,
    deadline: ServedDeadline,
  ): Promise<boolean> {
    const { index } = ft;
    if (
      !(await this.tryApplyManagers(
        ft,
        resource,
        ActionType.Execute,
        callbackId,
        ErrorType.Management,
        ExceptionCode.InvokeDenied,
        /* supportsDelay */ true,
      ))
    )
      return false;

    // A relay keeps leased arguments as handles and forwards them (docs/tensor-arguments.md, "Relay").
    const relay = resource instanceof EpResource;
    const bound = await this.bindCall(callbackId, ft, read, relay, session, deadline);
    if (!bound) return false;
    if (this.servedCalls.get(callbackId) === deadline)
      this.callTargets.set(callbackId, { member: ft, resource, typeDef: null });

    // A tensor that the declared argument does not accept is answered with an execution error
    // naming the argument (docs/tensor-type.md, "Shape validation").
    let args: unknown[];
    try {
      args = castArguments(ft, bound.args, true) as unknown[];
    } catch (e) {
      this.failCall(callbackId, bound.call, e);
      return true;
    }
    if (this.refuseOverMaximum(callbackId, ft, args, bound.call)) return true;

    // A relay with less than a millisecond left has nothing to send on.
    if (relay && deadline.timeLeft === 0) deadline.pass();
    // Immediately before the function runs.
    if (!this.answers(bound.call)) {
      bound.call.end();
      return true;
    }

    let result: unknown;
    try {
      const forwarding: EpCallOptions = {
        leased: true,
        forward: true,
        countAgainst: this,
        deadline: deadline.timeLeft,
        signal: relayCancel(deadline),
      };
      if (resource instanceof EpResource && ft.streamMode !== StreamMode.None) {
        this.relayStream(callbackId, ft, resource.invokeStream(index, args, ft.streamMode, forwarding), bound.call);
        return true;
      }
      // A relayed EpResource has no real class method matching `ft.name` —
      // only its own bespoke invoke-by-index, which forwards the call to
      // the upstream connection it's a proxy for. A static function goes on
      // as the InvokeFunction it came as, which every node and relay takes.
      if (resource instanceof EpResource) {
        forwarding.onChunk = (value) => this.relayChunk(callbackId, value, bound.call);
        result = resource.invoke(index, args, forwarding);
      } else {
        const values = withInvocationContext(ft, args, deadline);
        // A static function is a member of the class; a C# node takes it through a resource too.
        const local = ft.isStatic ? this.warehouse!.getLocalTypeDefByType(resource.constructor) : null;
        result =
          local instanceof LocalTypeDef
            ? local.invokeStaticFunction(ft.name, values)
            : (resource as unknown as Record<string, (...a: unknown[]) => unknown>)[ft.name](...values);
      }
    } catch (e) {
      this.failCall(callbackId, bound.call, e);
      return true;
    }

    this.replyWithFunctionResult(callbackId, ft, result, bound.call);
    return true;
  }

  /**
   * Reads a call request (docs/tensor-arguments.md, "Call requests"): the target, the
   * arguments in either form, with a `LeaseRef` where a head is, and `Leases`. A value that
   * breaks a rule, or cannot be decoded, is answered `ParseError`; an inline value above this
   * side's limits `ParserLimitExceeded`. `null` for a call that was answered, by its deadline
   * too, which starts here.
   */
  private async readCall(
    callbackId: number,
    tdu: PlainTdu,
    action: EpPacketRequest,
    deadline: ServedDeadline,
  ): Promise<CallRequestRead | null> {
    try {
      const read = await readCallRequest(tdu.data, tdu.tduOffset, callTargetCount(action), {
        senderParity: this.peerLeaseParity,
        warehouse: this.warehouse,
        resolver: this.valueResolver,
        onDeadline: (milliseconds) => deadline.start(milliseconds),
      });
      return deadline.check() ? null : read;
    } catch (error) {
      if (deadline.check()) return null;
      const message = error instanceof Error ? error.message : String(error);
      if (error instanceof ParserLimitException)
        this.sendError(ErrorType.Management, callbackId, ExceptionCode.ParserLimitExceeded, message);
      else this.sendError(ErrorType.Management, callbackId, ExceptionCode.ParseError, message);
      return null;
    }
  }

  /**
   * Binds the arguments of a call this node serves, once its managers passed
   * (docs/tensor-arguments.md, "Node", steps 2 to 6): returns to owner are resolved; every head
   * is checked against its declaration, the parameter's declared maximum and what a tensor here
   * holds, before any read; the heads to load are admitted against `maximumArgumentLoad` and
   * loaded. A parameter declared as a lease, and every argument at a relay, gets the handle;
   * every other one the loaded tensor. A failure is answered here, and the function is not
   * called.
   *
   * Nothing is resolved, held or answered once `session`, the one the call arrived on, has
   * ended: its ids may name other leases in the next session, and its callback id is not one
   * of that session's (docs/tensor-arguments.md, "Failure, timeout and connection loss"), nor
   * once `deadline` has passed, which answers the call and stops its loads.
   */
  private async bindCall(
    callbackId: number,
    ft: FunctionTemplate,
    read: CallRequestRead,
    relay: boolean,
    session: object,
    deadline: ServedDeadline,
  ): Promise<{ args: unknown[]; call: ServedCall } | null> {
    const params = ft.args;
    const answer = (type: ErrorType, code: number, message: string): null => {
      // A call whose connection closed while it loaded is not answered, nor is one again whose
      // deadline passed.
      if (this.leases.isSession(session) && !deadline.check()) {
        try {
          this.sendError(type, callbackId, code, message);
        } catch {
          /* the connection is gone, and the request with it */
        }
      }
      return null;
    };

    // A call whose session ended while its managers ran is dropped, unanswered, and one whose
    // deadline passed while it waited, for a rate policy for instance, is answered by that.
    if (!this.leases.isSession(session) || deadline.check()) return null;

    // Returns to owner: this side's own leases, used as they are; they are not idle while the call runs.
    const bound = new Map<LeaseRef, unknown>();
    const returned: number[] = [];
    for (const ref of read.leases) {
      if (!ref.returned) continue;
      const source = this.leases.resolveReturned(ref.leaseId);
      if (source === null)
        return answer(ErrorType.Management, ExceptionCode.TransferFailed, LeaseErrors.leaseNotFound(ref.leaseId));
      bound.set(ref, source);
      returned.push(ref.leaseId);
    }
    const releaseNamed = this.leases.nameInCall(returned);

    // Every head, before any read.
    const asHandle = (ref: LeaseRef): boolean =>
      relay || (ref.position.member === null && params[ref.position.argument ?? -1]?.lease === true);
    // A forwarding lease of this side returned to it, where a tensor is wanted, is loaded through
    // the connection it forwards, and a source of this side's read from it whole
    // (docs/file-transfer.md): a load like any other, checked and admitted with them.
    const forwardedLoads: Array<{ ref: LeaseRef; source: TensorLease | TensorSource }> = [];
    for (const ref of read.leases) {
      const source = bound.get(ref);
      if (ref.returned && (source instanceof TensorLease || source instanceof TensorSource) && !asHandle(ref))
        forwardedLoads.push({ ref, source });
    }
    for (const ref of read.leases) {
      if (ref.returned) continue;
      const refused = this.checkArgumentHead(ft, params[ref.position.argument ?? -1], ref, asHandle(ref));
      if (refused) {
        releaseNamed();
        return answer(refused.type, refused.code, refused.message);
      }
    }
    for (const { ref, source } of forwardedLoads) {
      // Its own head, which this side knows, not the one the message carried.
      const own = new LeaseRef(ref.leaseId, source.head, ref.position, true);
      const refused = this.checkArgumentHead(ft, params[ref.position.argument ?? -1], own, false);
      if (refused) {
        releaseNamed();
        return answer(refused.type, refused.code, refused.message);
      }
    }
    // A QuantizedTensor argument is checked by its own rules, a field that is a head by its
    // descriptor, so a record that fails loads nothing (docs/tensor-quantized.md, "Heads and
    // leases"), and so is one anywhere inside an argument, when the parser decoded one. A relay
    // forwards it unchecked; the node that binds it checks it.
    if (!relay) {
      try {
        if (read.wellKnown) validateQuantizedDeep(read.arguments);
        else validateQuantizedArguments(read.arguments);
      } catch (error) {
        releaseNamed();
        return answer(ErrorType.Exception, ExceptionCode.RuntimeException, executionErrorMessage(error));
      }
    }

    const held: Array<{ ref: LeaseRef; handle: TensorLease }> = [];
    let admission: LeaseAdmission | null = null;
    let ended = false;
    const call: ServedCall = {
      relay,
      session,
      deadline,
      end: () => {
        if (ended) return;
        ended = true;
        deadline.clear();
        this.leases.endHandles(held.map(({ handle }) => handle));
        admission?.release();
        releaseNamed();
      },
    };

    try {
      for (const ref of read.leases)
        if (!ref.returned) held.push({ ref, handle: this.leases.createHandle(ref, "argument") });
    } catch (error) {
      call.end();
      return answer(
        ErrorType.Management,
        ExceptionCode.TransferFailed,
        error instanceof Error ? error.message : String(error),
      );
    }
    for (const { ref, handle } of held) bound.set(ref, handle);
    // At the deadline or a cancel the loads fail, the wait for admission ends, and what a running
    // function reads from its handles fails.
    const signal = deadline.signal;
    if (held.length > 0)
      signal.addEventListener("abort", () => this.leases.stopReads(held.map(({ handle }) => handle)), { once: true });

    // Admission and loads; a handle parameter allocates only what it reads.
    const loads = held.filter(({ ref }) => !asHandle(ref));
    const forwardedBytes = forwardedLoads.reduce((total, { source }) => total + source.head.byteLength, 0);
    if (loads.length > 0 || forwardedLoads.length > 0) {
      try {
        const loaded = await this.leases.loadArguments(
          loads.map(({ handle }) => handle),
          forwardedBytes,
          signal,
        );
        admission = loaded.admission;
        loads.forEach(({ ref }, i) => bound.set(ref, loaded.tensors[i]));
      } catch (error) {
        call.end();
        const failure = AsyncException.from(error);
        return answer(failure.type, failure.code, failure.message);
      }
    }
    // A forwarding lease or a source of this side returned to it, where a tensor is wanted: its
    // tensor, read for this call and not kept.
    for (const { ref, source } of forwardedLoads) {
      if (ended || !this.leases.isSession(session) || deadline.check()) break;
      try {
        bound.set(ref, await readWholeOnce(source, signal));
      } catch (error) {
        call.end();
        const failure = AsyncException.from(error);
        return answer(ErrorType.Management, ExceptionCode.TransferFailed, failure.message);
      }
    }
    if (ended || !this.leases.isSession(session) || deadline.check()) {
      call.end();
      return null;
    }

    const leasedArguments = new Set(read.leases.map((ref) => ref.position.argument));
    const bind = (argument: number, value: unknown): unknown =>
      leasedArguments.has(argument) ? replaceLeaseRefs(value, (ref) => bound.get(ref)) : value;
    const args =
      read.arguments instanceof Map
        ? toIndexedArguments(
            new Map([...read.arguments].map(([key, value]) => [key, bind(key, value)])),
            params.length,
          )
        : read.arguments.map((value, i) => bind(i, value));
    return { args, call };
  }

  /**
   * The checks of a leased argument before any read (docs/tensor-arguments.md, "Node", step 3):
   * the declared type (Execution `RuntimeException`), and, as sizes, the parameter's declared
   * maximum and what a tensor of this library holds (Management `ParserLimitExceeded`).
   */
  private checkArgumentHead(
    ft: FunctionTemplate,
    param: ArgumentTemplate | undefined,
    ref: LeaseRef,
    asHandle: boolean,
  ): { type: ErrorType; code: number; message: string } | null {
    const member = ref.position.member;
    const start = param
      ? declaredMember.argument(param.name, ft.name)
      : `Argument ${ref.position.argument ?? "?"} of \`${ft.name}\``;
    const place = placeOfHead(start, param?.type, member);
    const mismatch = describeHeadMismatch(place, declaredAt(param?.type, member), ref.head);
    if (mismatch) return { type: ErrorType.Exception, code: ExceptionCode.RuntimeException, message: mismatch };

    const maximum = member === null ? (param?.maximumBytes ?? 0) : 0;
    if (maximum > 0 && ref.head.byteLength > maximum)
      return {
        type: ErrorType.Management,
        code: ExceptionCode.ParserLimitExceeded,
        message: `${place} is declared at most ${maximum} bytes and cannot hold ${ref.head.toString()} (${ref.head.byteLength} bytes).`,
      };
    if (!asHandle && ref.head.length > MAXIMUM_TENSOR_ELEMENTS)
      return {
        type: ErrorType.Management,
        code: ExceptionCode.ParserLimitExceeded,
        message: `${place}: ${ref.head.toString()} has more elements than a tensor holds here.`,
      };
    return null;
  }

  /**
   * A parameter's declared maximum, held for an argument that did not come as a head: a tensor
   * under the allocation limit travels inline, so the head check alone let a parameter declared
   * at most 1 KiB receive megabytes. Checked on the bound arguments, so a tensor or a source of
   * this side's own returned to it is held to it too; a lease handle was checked by its head.
   * Answered Management `ParserLimitExceeded` in the head check's words, before the function
   * runs (esiur-dotnet docs/file-transfer.md, decision 11). Node-side only; the wire is unchanged.
   */
  private refuseOverMaximum(callbackId: number, ft: FunctionTemplate, args: readonly unknown[], call: ServedCall): boolean {
    for (let i = 0; i < ft.args.length; i++) {
      const param = ft.args[i];
      const maximum = param?.maximumBytes ?? 0;
      const value = args[i];
      if (!param || maximum <= 0) continue;
      let head: TensorHead | null = null;
      if (value instanceof TensorSource) head = value.length > 0 ? value.head : null;
      else if (value instanceof Tensor || value instanceof RaggedTensor) {
        try {
          head = TensorHead.of(value);
        } catch {
          head = null; // a tensor without elements has no head, and no bytes
        }
      }
      if (head === null || head.byteLength <= maximum) continue;
      const answers = this.answers(call);
      call.end();
      if (answers)
        this.sendError(
          ErrorType.Management,
          callbackId,
          ExceptionCode.ParserLimitExceeded,
          `${declaredMember.argument(param.name, ft.name)} is declared at most ${maximum} bytes and cannot hold ${head.toString()} (${head.byteLength} bytes).`,
        );
      return true;
    }
    return false;
  }

  /** Shared invoke-result reply tail for {@link epRequestInvokeFunction} and {@link epRequestStaticCall}. */
  private replyWithFunctionResult(
    callbackId: number,
    ft: FunctionTemplate,
    result: unknown,
    call: ServedCall = NO_SERVED_CALL,
  ): void {
    if (ft.streamMode !== StreamMode.None) {
      this.beginStreamedReply(callbackId, ft, result, call);
      return;
    }
    if (isThenable(result)) {
      result.then(
        (r) => this.sendCallResult(callbackId, ft, r, call),
        (e) => {
          // A call whose session ended is not answered, nor is one again whose deadline passed.
          if (!this.answers(call)) {
            call.end();
            return;
          }
          // A relay passes the upstream error on as it is (docs/tensor-arguments.md, "Relay", errors).
          this.sendFailure(callbackId, e, call.relay);
          call.end();
        },
      );
    } else {
      this.sendCallResult(callbackId, ft, result, call);
    }
  }

  /**
   * Answers a call with its result (docs/tensor-arguments.md, "Node", step 7): the head rule
   * decides which tensors in positions 7 and 8 are leased; with a lease the reply is `Leased`,
   * the leases registered before it is queued, and `Completed` otherwise. A result lease past
   * this side's bounds is not created, and the answer is Execution `ParserLimitExceeded`. The
   * call ends after the reply. A call whose session ended is not answered, and nothing of its
   * result is leased (docs/tensor-arguments.md, "Failure, timeout and connection loss").
   */
  private sendCallResult(callbackId: number, ft: FunctionTemplate, result: unknown, call: ServedCall): void {
    if (!this.answers(call)) {
      this.releaseForwarded(result, call);
      call.end();
      return;
    }
    let value: unknown;
    try {
      value = castReturnValue(ft, result);
      // A QuantizedTensor result that breaks a rule of its own is answered as a refused one is;
      // a relay passes the upstream result on unchecked (docs/tensor-quantized.md, "Validation").
      if (!call.relay) validateQuantizedValue(value);
    } catch (e) {
      this.sendError(ErrorType.Exception, callbackId, ExceptionCode.RuntimeException, executionErrorMessage(e));
      call.end();
      return;
    }
    // A plain array returned where a tensor is declared became a new tensor: that conversion is
    // the copy of its result lease. A typed array is wrapped, not copied, and is not counted.
    const converted = Array.isArray(result) && value instanceof Tensor ? new Set([value]) : undefined;
    this.loadForeignHandles(
      [value],
      call.relay,
      ([loaded]) => {
        this.sendResult(callbackId, loaded, call, converted);
        call.end();
      },
      (error) => {
        if (this.answers(call)) this.sendError(error.type, callbackId, error.code, error.message);
        call.end();
      },
    );
  }

  /** Answers a call whose function was not run, or threw, and ends it. */
  private failCall(callbackId: number, call: ServedCall, error: unknown): void {
    const answers = this.answers(call);
    call.end();
    if (answers)
      this.sendError(ErrorType.Exception, callbackId, ExceptionCode.RuntimeException, executionErrorMessage(error));
  }

  /**
   * Whether a call can still be answered: its connection is open and in the session the call
   * arrived on. A reply to it in another session would carry an old callback id, and its result
   * leases would outlive their holder. A call whose deadline has passed is answered by that, here
   * if its timer is late (docs/call-deadline.md, "Node", step 4).
   */
  private answers(call: ServedCall): boolean {
    if (call.refused || call.deadline?.check()) return false;
    return call.session === null ? this.isConnected : this.leases.isSession(call.session);
  }

  /** Handles of another connection that a relay would have forwarded: released when they are not. */
  private releaseForwarded(value: unknown, call: ServedCall): void {
    if (!call.relay) return;
    let handles: TensorLease[];
    try {
      handles = leasePositions(value, this.recordFields).slots.flatMap(({ value: slot }) =>
        slot instanceof TensorLease && !this.leases.isSessionHandle(slot) ? [slot] : [],
      );
    } catch {
      return;
    }
    for (const handle of handles) handle.release();
  }

  private sendResult(
    callbackId: number,
    value: unknown,
    call: ServedCall,
    converted?: ReadonlySet<Tensor | RaggedTensor>,
  ): void {
    const releaseForwarded = (): void => this.releaseForwarded(value, call);
    if (!this.answers(call)) {
      releaseForwarded();
      return;
    }
    // Everything below answers the call, in this turn: its deadline does not any more.
    call.deadline?.clear();
    const refuse = (error: unknown): void => {
      if (error instanceof AsyncException) this.sendError(error.type, callbackId, error.code, error.message);
      else
        this.sendError(
          ErrorType.Exception,
          callbackId,
          error instanceof RemoteParserLimitException
            ? ExceptionCode.ParserLimitExceeded
            : ExceptionCode.RuntimeException,
          error instanceof Error ? error.message : String(error),
        );
    };

    let prepared: { values: unknown[]; registered: number[]; returned: TensorLease[] };
    try {
      prepared = this.prepareLeases([value], { idle: true }, call.relay, undefined, converted);
    } catch (error) {
      releaseForwarded();
      refuse(error);
      return;
    }
    if (prepared.registered.length === 0 && prepared.returned.length === 0) {
      refusingUnheldResources(() => this.sendReply(EpPacketReply.Completed, callbackId, prepared.values[0]));
      return;
    }

    let packet: Uint8Array;
    try {
      const composed = refusingUnheldResources(() =>
        composeLeasedReply(prepared.values[0], {
          warehouse: this.warehouse,
          connection: this,
          senderParity: this.ownLeaseParity,
        }),
      );
      packet = EpPacket.composeReply(EpPacketReply.Leased, callbackId, composed.value);
    } catch (error) {
      // Ending a forwarding lease releases the handle it reads.
      this.leases.endOwnedLeases(prepared.registered);
      refuse(error);
      return;
    }
    this.runtimeMetrics?.sentReply(false);
    try {
      this.send(packet);
    } catch {
      this.leases.endOwnedLeases(prepared.registered);
      return;
    }
    // A socket that closed does not always throw: a reply it dropped leaves nobody to release.
    if (!this.answers(call)) this.leases.endOwnedLeases(prepared.registered);
  }

  /**
   * Answers a call with one item of a streamed result, or with an execution error when the
   * item is a tensor that the declared return type does not accept (docs/tensor-type.md, "Shape
   * validation") or one the peer's limits refuse: an item cannot be a head
   * (docs/tensor-arguments.md, "Events and stream items"). Returns false when it sent the error.
   */
  private sendStreamItem(
    callbackId: number,
    ft: FunctionTemplate | undefined,
    result: unknown,
  ): boolean {
    let value = result;
    if (ft) {
      try {
        value = castReturnValue(ft, result);
      } catch (e) {
        this.sendError(
          ErrorType.Exception,
          callbackId,
          ExceptionCode.RuntimeException,
          executionErrorMessage(e),
        );
        return false;
      }
    }
    return this.sendReply(EpPacketReply.Chunk, callbackId, new ChunkPayload(value));
  }

  /**
   * Register a streaming call's result and reply `Stream` on `callbackId`
   * (the "execution callback" `PullStream`/etc. later reference). A `Push`
   * source is pumped immediately; a `Pull` source just sits registered until
   * an explicit `PullStream` request drives it.
   */
  private beginStreamedReply(callbackId: number, ft: FunctionTemplate, result: unknown, call: ServedCall): void {
    if (!isIterableResult(result)) {
      if (this.answers(call)) this.sendError(ErrorType.Management, callbackId, ExceptionCode.NotSupported);
      call.end();
      return;
    }

    const { deadline } = call;
    const context = new ServerInvocationContext(result, ft.streamMode, ft.pausable, ft, deadline);
    this.keepStreamTarget(callbackId, context);
    // The argument leases of a streamed call end with the stream.
    context.whenEnded(call.end);
    if (!this.answers(call)) {
      void this.terminateQuietly(context);
      return;
    }
    this.startStream(callbackId, context, deadline);

    if (ft.streamMode === StreamMode.Push) void this.pumpStream(callbackId, context);
  }

  /** Registers a stream and replies `Stream`. */
  private startStream(
    callbackId: number,
    context: ServerInvocationContext | RelayedInvocationContext,
    deadline: ServedDeadline | null,
  ): void {
    // The deadline ends the stream as TerminateExecution does; its own answer is the ending reply.
    if (deadline?.isSet)
      deadline.signal.addEventListener(
        "abort",
        () => {
          if (!deadline.passed) return;
          this.invocations.delete(callbackId);
          void this.terminateQuietly(context);
        },
        { once: true },
      );
    this.invocations.set(callbackId, context);
    this.sendReply(EpPacketReply.Stream, callbackId);
  }

  /**
   * Passes a stream of the next node on (docs/call-deadline.md, "Streams through a relay"): its
   * `Stream` reply, its items and its end as they come, and an error as it is. What the caller
   * asks of the execution is asked of the next node ({@link relayStreamRequest}). Nothing is held
   * here.
   */
  private relayStream(callbackId: number, ft: FunctionTemplate, upstream: AsyncStreamReply, call: ServedCall): void {
    // The argument leases of a streamed call end with the stream.
    const context = new RelayedInvocationContext(upstream, ft.streamMode, call.deadline, call.end);
    this.keepStreamTarget(callbackId, context);
    let begun = false;
    const begin = (): boolean => {
      // Never after the answer of its deadline or of a cancel, nor for a caller that has gone.
      if (!this.answers(call)) {
        void this.terminateQuietly(context);
        return false;
      }
      begun = true;
      this.startStream(callbackId, context, call.deadline);
      return true;
    };
    /** Ends the stream here; false when it has ended, and is answered, already. */
    const end = (): boolean => {
      if (context.isTerminated || !this.invocations.delete(callbackId)) return false;
      context.finish();
      return true;
    };
    const guarded = (work: () => void): void => {
      try {
        work();
      } catch {
        /* the connection cannot send; its close ends the stream */
      }
    };

    upstream.relayTo({
      started: () => guarded(begin),
      item: (value) => {
        if (!begun || context.isTerminated || !this.invocations.has(callbackId)) return;
        let sent = false;
        try {
          sent = this.sendStreamItem(callbackId, ft, value);
        } catch (error) {
          guarded(() => this.sendFailure(callbackId, error, true));
        }
        if (sent) return;
        // An item the caller cannot be sent was answered with its error, and ends the stream.
        this.invocations.delete(callbackId);
        void this.terminateQuietly(context);
      },
      completed: () =>
        guarded(() => {
          if ((begun || begin()) && end()) this.sendReply(EpPacketReply.Completed, callbackId);
        }),
      failed: (error) =>
        guarded(() => {
          if (begun) {
            if (end()) this.sendFailure(callbackId, error, true);
            return;
          }
          const answers = this.answers(call);
          call.end();
          if (answers) this.sendFailure(callbackId, error, true);
        }),
    });
  }

  /**
   * Passes on a chunk of a relayed call that is not a stream. One the caller cannot be sent was
   * answered with its error, which ends the call: what comes after it is dropped.
   */
  private relayChunk(callbackId: number, value: unknown, call: ServedCall): void {
    try {
      if (!this.answers(call) || this.sendReply(EpPacketReply.Chunk, callbackId, new ChunkPayload(value))) return;
    } catch {
      return; // the connection cannot send
    }
    call.refused = true;
    call.deadline?.clear();
  }

  /**
   * Answers a request about a relayed stream as the next node answered it. A refusal there does
   * not end the stream.
   */
  private relayStreamRequest(callbackId: number, request: AsyncReply): void {
    request.then(
      () => this.sendReply(EpPacketReply.Completed, callbackId),
      (error) => this.sendFailure(callbackId, error, true),
    );
  }

  /** Answers a request whose function failed; a relay passes the error of the next node on as it is. */
  private sendFailure(callbackId: number, error: unknown, relay: boolean): void {
    if (relay && error instanceof AsyncException) this.sendError(error.type, callbackId, error.code, error.message);
    else this.sendError(ErrorType.Exception, callbackId, ExceptionCode.RuntimeException, executionErrorMessage(error));
  }

  /** Drive a `Push`-mode stream to completion, sending one `Chunk` reply per item. */
  private async pumpStream(executionCallbackId: number, context: ServerInvocationContext): Promise<void> {
    try {
      for (;;) {
        const r = await context.pullAsync();
        // What terminated the stream has sent its ending reply, or will.
        if (context.isTerminated) return;
        if (r.done) break;
        // An item the declared return type does not accept ends the stream with that error.
        if (!this.sendStreamItem(executionCallbackId, context.definition, r.value)) {
          this.invocations.delete(executionCallbackId);
          await this.terminateQuietly(context);
          return;
        }
      }
      this.invocations.delete(executionCallbackId);
      this.sendReply(EpPacketReply.Completed, executionCallbackId);
    } catch (e) {
      this.invocations.delete(executionCallbackId);
      // The stream ends here, and the argument leases and admission of its call with it.
      void this.terminateQuietly(context);
      try {
        this.sendError(ErrorType.Exception, executionCallbackId, ExceptionCode.RuntimeException, String(e));
      } catch {
        /* the connection cannot send; the stream ended all the same */
      }
    }
  }

  /**
   * Ends a stream, at once but for its iterator: one that throws as it closes changes nothing.
   * Waiting for it is waiting for the source, which may never close; no reply does.
   */
  private async terminateQuietly(context: ServerInvocationContext | RelayedInvocationContext): Promise<void> {
    try {
      await context.terminate();
    } catch {
      /* the context finished before the iterator was asked to close */
    }
  }

  /** Server handler (PullStream): advance a `Pull`-mode stream by one item. */
  private async epRequestPullStream(callbackId: number, tdu: PlainTdu | null): Promise<void> {
    if (!this.warehouse) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.ParseError);
      return;
    }

    let executionCallbackId: number;
    try {
      executionCallbackId = readPullStream(tdu);
    } catch (error) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.ParseError, (error as Error).message);
      return;
    }
    const context = this.invocations.get(executionCallbackId);
    if (!context || context.streamMode !== StreamMode.Pull) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.NotAllowed);
      return;
    }

    if (
      !(await this.tryApplyCallManagers(executionCallbackId, ActionType.PullStream, callbackId))
    )
      return;

    if (context instanceof RelayedInvocationContext) {
      this.relayStreamRequest(callbackId, context.upstream.pull());
      return;
    }

    try {
      const r = await context.pullAsync();
      if (context.isTerminated) {
        this.sendReply(EpPacketReply.Completed, callbackId);
        return;
      }
      if (r.done) {
        this.invocations.delete(executionCallbackId);
        this.sendReply(EpPacketReply.Completed, executionCallbackId);
      } else if (
        !this.sendStreamItem(executionCallbackId, context.definition, r.value)
      ) {
        // An item the declared return type does not accept ends the stream with that error.
        this.invocations.delete(executionCallbackId);
        void this.terminateQuietly(context);
      }
      this.sendReply(EpPacketReply.Completed, callbackId);
    } catch (e) {
      this.invocations.delete(executionCallbackId);
      void this.terminateQuietly(context);
      this.sendError(ErrorType.Exception, executionCallbackId, ExceptionCode.RuntimeException, String(e));
      this.sendError(ErrorType.Exception, callbackId, ExceptionCode.RuntimeException, String(e));
    }
  }

  /**
   * Server handler (TerminateExecution): stop a stream and release its iterator, or cancel any
   * other call in progress (docs/call-deadline.md, "Cancel"). A running stream ends `Completed`,
   * as it always has. Any other call, and a call of a stream function that has not started its
   * stream, ends as at its deadline, answered `Cancelled`. Then the request itself is answered
   * `Completed`. A call that is not in progress, or that ended while the managers judged the
   * request, is answered `NotAllowed`.
   */
  private async epRequestTerminateExecution(callbackId: number, tdu: PlainTdu | null): Promise<void> {
    if (!tdu || !this.warehouse) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.ParseError);
      return;
    }

    const executionCallbackId = Number(this.decode(tdu));
    if (!this.invocations.has(executionCallbackId) && !this.servedCalls.has(executionCallbackId)) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.NotAllowed);
      return;
    }

    if (
      !(await this.tryApplyCallManagers(executionCallbackId, ActionType.TerminateExecution, callbackId))
    )
      return;

    // What the request names now: the call may have started its stream, or ended, meanwhile.
    const context = this.invocations.get(executionCallbackId);
    if (context) {
      // A stream that ended meanwhile has sent its ending reply.
      if (context.isTerminated || this.invocations.get(executionCallbackId) !== context) {
        this.sendError(ErrorType.Management, callbackId, ExceptionCode.NotAllowed);
        return;
      }
      this.invocations.delete(executionCallbackId);
      void this.terminateQuietly(context);
      this.sendReply(EpPacketReply.Completed, executionCallbackId);
      this.sendReply(EpPacketReply.Completed, callbackId);
      return;
    }

    // Answers the call `Cancelled`, stops its argument reads and tells its function; false for a
    // call that was answered meanwhile.
    if (!this.servedCalls.get(executionCallbackId)?.cancel()) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.NotAllowed);
      return;
    }
    this.sendReply(EpPacketReply.Completed, callbackId);
  }

  /** Server handler (HaltExecution): pause a pausable stream. */
  private async epRequestHaltExecution(callbackId: number, tdu: PlainTdu | null): Promise<void> {
    if (!tdu || !this.warehouse) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.ParseError);
      return;
    }

    const executionCallbackId = Number(this.decode(tdu));
    const context = this.invocations.get(executionCallbackId);
    if (!context) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.NotAllowed);
      return;
    }

    if (
      !(await this.tryApplyCallManagers(executionCallbackId, ActionType.HaltExecution, callbackId))
    )
      return;

    if (context instanceof RelayedInvocationContext) {
      this.relayStreamRequest(callbackId, context.upstream.sendHalt());
      return;
    }

    try {
      context.halt();
      this.sendReply(EpPacketReply.Completed, callbackId);
    } catch {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.NotAllowed);
    }
  }

  /** Server handler (ResumeExecution): resume a halted stream. */
  private async epRequestResumeExecution(callbackId: number, tdu: PlainTdu | null): Promise<void> {
    if (!tdu || !this.warehouse) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.ParseError);
      return;
    }

    const executionCallbackId = Number(this.decode(tdu));
    const context = this.invocations.get(executionCallbackId);
    if (!context) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.NotAllowed);
      return;
    }

    if (
      !(await this.tryApplyCallManagers(executionCallbackId, ActionType.ResumeExecution, callbackId))
    )
      return;

    if (context instanceof RelayedInvocationContext) {
      this.relayStreamRequest(callbackId, context.upstream.sendResume());
      return;
    }

    try {
      context.resume();
      this.sendReply(EpPacketReply.Completed, callbackId);
    } catch {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.NotAllowed);
    }
  }

  /**
   * Server handler (StaticCall): invoke a `static` exported function by
   * TypeDef id + function index — class-level, no resource instance
   * involved.
   */
  private epRequestStaticCall(callbackId: number, tdu: PlainTdu | null): Promise<void> {
    return this.serveCall(callbackId, (deadline) => this.serveStaticCall(callbackId, tdu, deadline));
  }

  /** @returns whether the call was bound, and ends with its `ServedCall` */
  private async serveStaticCall(callbackId: number, tdu: PlainTdu | null, deadline: ServedDeadline): Promise<boolean> {
    if (!tdu || !this.warehouse) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.ParseError);
      return false;
    }
    // The session the call arrived on: its ids mean nothing in the next one.
    const session = this.leases.sessionToken;

    const read = await this.readCall(callbackId, tdu, EpPacketRequest.StaticCall, deadline);
    if (!read) return false;

    const typeId = asBigInt(read.target[0]);
    const index = memberIndexFromWire(read.target[1]);

    // A type of another node that this one relays: its static functions run there.
    const remote = this.relayedResourceOf(typeId);
    if (remote) {
      const relayed = remote.instance!.definition.getFunctionByIndex(index);
      if (!relayed?.isStatic) {
        this.sendError(ErrorType.Management, callbackId, ExceptionCode.MethodNotFound);
        return false;
      }
      return this.serveResourceCall(callbackId, remote, relayed, read, session, deadline);
    }

    let local: ITypeDef;
    try {
      local = this.warehouse.getLocalTypeDefById(typeId);
    } catch {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.TypeDefNotFound);
      return false;
    }
    if (!(local instanceof LocalTypeDef)) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.TypeDefNotFound);
      return false;
    }

    const ft = local.template.getFunctionByIndex(index);
    if (!ft || !ft.isStatic) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.MethodNotFound);
      return false;
    }

    if (
      !(await this.tryApplyManagers(
        ft,
        null,
        ActionType.Execute,
        callbackId,
        ErrorType.Management,
        ExceptionCode.InvokeDenied,
        /* supportsDelay */ true,
        local,
      ))
    )
      return false;

    const bound = await this.bindCall(callbackId, ft, read, false, session, deadline);
    if (!bound) return false;
    if (this.servedCalls.get(callbackId) === deadline)
      this.callTargets.set(callbackId, { member: ft, resource: null, typeDef: local });

    let result: unknown;
    try {
      const args = castArguments(ft, bound.args, true) as unknown[];
      if (this.refuseOverMaximum(callbackId, ft, args, bound.call)) return true;
      // Immediately before the function runs.
      if (!this.answers(bound.call)) {
        bound.call.end();
        return true;
      }
      result = local.invokeStaticFunction(ft.name, withInvocationContext(ft, args, deadline));
    } catch (e) {
      this.failCall(callbackId, bound.call, e);
      return true;
    }

    this.replyWithFunctionResult(callbackId, ft, result, bound.call);
    return true;
  }

  /**
   * The resource through which a `StaticCall` for a type of another node is sent on. Its managers
   * decide, as they do for an `InvokeFunction` of the same function: one the caller is attached to
   * when there is one, which is where it has the type id from, and one that is connected before
   * one that is not.
   */
  private relayedResourceOf(typeId: bigint): EpResource | undefined {
    const rank = (resource: EpResource): number =>
      (this.subscriptions.has(resource.instance!.id) ? 2 : 0) + (resource.connection.isConnected ? 1 : 0);
    let best: EpResource | undefined;
    for (const resource of this.warehouse!.relayedResourcesOf(typeId))
      if (resource instanceof EpResource && (!best || rank(resource) > rank(best))) best = resource;
    return best;
  }

  /** Server handler: resolve the resource and set a property by index. */
  private async epRequestSetProperty(callbackId: number, tdu: PlainTdu | null): Promise<void> {
    if (!tdu || !this.warehouse) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.ParseError);
      return;
    }

    const parsed = await this.decodeRequestArguments(callbackId, tdu);
    if (!parsed) return;
    const resourceId = Number(parsed[0]);
    const index = memberIndexFromWire(parsed[1]);
    const value = parsed[2];

    const resource = this.warehouse.getById(resourceId);
    if (!resource?.instance) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.ResourceNotFound);
      return;
    }

    const pt = resource.instance.definition.getPropertyByIndex(index);
    if (!pt) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.PropertyNotFound);
      return;
    }

    if (
      !(await this.tryApplyManagers(
        pt,
        resource,
        ActionType.SetProperty,
        callbackId,
        ErrorType.Exception,
        ExceptionCode.SetPropertyDenied,
        /* supportsDelay */ true,
      ))
    )
      return;

    // The definition decides: a relay serves properties its upstream node declares read-only.
    if (pt.readOnly) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.ReadOnlyProperty);
      return;
    }

    // A tensor that the declared property type does not accept is answered with an execution
    // error naming the property (docs/tensor-type.md, "Shape validation").
    let cast: unknown;
    try {
      cast = castPropertyValue(pt, value, true);
      // A QuantizedTensor written to the property, or anywhere inside the written value, is
      // checked by its own rules (docs/tensor-quantized.md, "Validation").
      validateQuantizedReceived(value, holdsWellKnownRecord(parsed));
    } catch (e) {
      this.sendError(ErrorType.Exception, callbackId, ExceptionCode.RuntimeException, executionErrorMessage(e));
      return;
    }

    if (isDynamicResource(resource)) resource.setResourceProperty(pt.index, cast);
    else (resource as unknown as Record<string, unknown>)[pt.name] = cast;
    this.sendReply(EpPacketReply.Completed, callbackId);
  }

  /**
   * Server handler: write a part of a tensor property (docs/tensor-region-writes.md). The
   * checks, the write and the notification are one turn, and the reply follows them: the
   * notification of the write is queued on the writer's connection before the reply.
   */
  private async epRequestSetPropertyRegion(callbackId: number, tdu: PlainTdu | null): Promise<void> {
    if (!tdu || !this.warehouse) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.ParseError);
      return;
    }

    // resourceId, index, base (or null), offset, value
    const parsed = await this.decodeRequestArguments(callbackId, tdu);
    if (!parsed) return;
    if (parsed.length < 5) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.ParseError);
      return;
    }

    // A ragged value decodes, and is refused before the region is looked at; nothing changes
    // (docs/tensor-ragged.md, "Heads").
    if (parsed[4] instanceof RaggedTensor) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.ParseError, raggedRegionValueMessage(parsed[4]));
      return;
    }

    const resourceId = Number(parsed[0]);
    const index = memberIndexFromWire(parsed[1]);
    const baseAge = parsed[2] == null ? undefined : readProxyAge(parsed[2]);
    const offset = readRegionOffset(parsed[3]);
    const elements = parsed[4];

    const resource = this.warehouse.getById(resourceId);
    if (!resource?.instance) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.ResourceNotFound);
      return;
    }

    const pt = resource.instance.definition.getPropertyByIndex(index);
    if (!pt) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.PropertyNotFound);
      return;
    }

    // A manager that lets a client set a property lets it set a part of it.
    if (
      !(await this.tryApplyManagers(
        pt,
        resource,
        ActionType.SetProperty,
        callbackId,
        ErrorType.Exception,
        ExceptionCode.SetPropertyDenied,
        /* supportsDelay */ true,
      ))
    )
      return;

    // A property a client cannot set takes no part of it either.
    if (pt.readOnly) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.ReadOnlyProperty);
      return;
    }

    if (!(elements instanceof Tensor)) {
      this.sendError(
        ErrorType.Exception,
        callbackId,
        ExceptionCode.RuntimeException,
        `Property \`${pt.name}\` cannot take a region that is no tensor.`,
      );
      return;
    }

    const fail = (error: unknown): void => {
      if (error instanceof AsyncException)
        this.sendError(error.type, callbackId, error.code, error.message);
      else
        this.sendError(
          ErrorType.Exception,
          callbackId,
          ExceptionCode.RuntimeException,
          error instanceof Error ? error.message : String(error),
        );
    };

    try {
      if (isDynamicResource(resource)) {
        if (!isDynamicRegionResource(resource)) {
          this.sendError(
            ErrorType.Exception,
            callbackId,
            ExceptionCode.RuntimeException,
            `Property \`${pt.name}\` does not accept region writes.`,
          );
          return;
        }

        // A relay forwards the write and applies nothing itself.
        resource
          .setResourcePropertyRegion(index, new TensorRegion(offset as number[], elements), baseAge)
          .then(
            (revision) => this.sendReply(EpPacketReply.Completed, callbackId, u64(BigInt(revision))),
            fail,
          );
        return;
      }

      // The notification of the write is queued inside this call, before the reply.
      const instance = resource.instance;
      if (!instance) throw new Error("Resource no longer available.");
      const written = instance.writeRegion(pt, offset, elements, baseAge, this);
      this.sendReply(EpPacketReply.Completed, callbackId, u64(BigInt(written)));
    } catch (error) {
      fail(error);
    }
  }

  /**
   * Server handler: read a part of a tensor property (docs/tensor-large.md, "Node: reading a
   * region"). The age of the property and the elements are read, and the reply is queued, in
   * one turn: a reply with age `A` is on the connection after every notification of the
   * property up to `A` and before every later one.
   */
  private async epRequestGetPropertyRegion(callbackId: number, tdu: PlainTdu | null): Promise<void> {
    if (!tdu || !this.warehouse) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.ParseError);
      return;
    }

    // resourceId, index, offset, size
    const parsed = await this.decodeRequestArguments(callbackId, tdu);
    if (!parsed) return;
    if (parsed.length < 4) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.ParseError);
      return;
    }

    const resourceId = Number(parsed[0]);
    const index = memberIndexFromWire(parsed[1]);
    // The tail GetLeaseRegion shares (docs/tensor-arguments.md, "Room for F, Q2 and I").
    const { offset, size } = readRegionRequestTail(parsed, 2);

    const resource = this.warehouse.getById(resourceId);
    if (!resource?.instance) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.ResourceNotFound);
      return;
    }

    // The ordering a load relies on exists only between a reply and the notifications of
    // the same connection.
    if (!this.subscriptions.has(resourceId)) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.NotAttached);
      return;
    }

    const pt = resource.instance.definition.getPropertyByIndex(index);
    if (!pt) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.PropertyNotFound);
      return;
    }

    if (!this.isActionAllowed(resource, ActionType.GetProperty, pt)) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.NotAllowed);
      return;
    }

    try {
      // A relay that holds only the head asks the node it is attached to. Its proxy hands
      // the answer over in the order of the notifications, which is the order in which the
      // relay passes both on.
      if (isDynamicRegionResource(resource) && resource.getResourceProperty(index) instanceof TensorHead) {
        resource.getResourcePropertyRegion(index, offset ?? [], size ?? []).then(
          (read) => this.sendReply(EpPacketReply.Completed, callbackId, u64(BigInt(read.age)), read.value),
          (error: unknown) => {
            const x = AsyncException.from(error);
            this.sendError(x.type, callbackId, x.code, x.message);
          },
        );
        return;
      }

      // Read and queued in this turn, which is what orders the reply against the
      // notifications of the property.
      const instance = resource.instance;
      if (!instance) throw new Error("Resource no longer available.");
      const read = instance.readRegion(pt, offset, size);
      this.sendReply(EpPacketReply.Completed, callbackId, u64(BigInt(read.age)), read.value);
    } catch (error) {
      this.sendError(
        ErrorType.Exception,
        callbackId,
        ExceptionCode.RuntimeException,
        error instanceof Error ? error.message : String(error),
      );
    }
  }

  /**
   * Server handler: an already-attached connection asks to start receiving a
   * `subscribable` event's occurrences. Errors `AlreadyListened` on a
   * duplicate call — callers must track subscription state themselves (see
   * {@link EpResource.on}) rather than relying on this being a no-op.
   */
  private async epRequestSubscribe(callbackId: number, tdu: PlainTdu | null): Promise<void> {
    if (!tdu || !this.warehouse) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.ParseError);
      return;
    }

    // resourceId, index, and optionally the cursor to replay from.
    let parsed: unknown[];
    let requestedCursor: ResourceCursor;
    try {
      const decoded = this.decode(tdu);
      if (!Array.isArray(decoded) || decoded.length < 2) throw new Error("Too few arguments.");
      parsed = decoded;
      requestedCursor = parsed.length >= 4
        ? cursorFromWire(parsed[2], parsed[3])
        : ResourceCursor.empty();
    } catch {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.ParseError);
      return;
    }
    const resourceId = Number(parsed[0]);
    const index = memberIndexFromWire(parsed[1]);

    const resource = this.warehouse.getById(resourceId);
    if (!resource?.instance) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.ResourceNotFound);
      return;
    }
    if (!this.subscriptions.has(resourceId)) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.NotAttached);
      return;
    }
    const et = resource.instance.definition.getEventByIndex(index);
    if (!et) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.GeneralFailure);
      return;
    }
    if (!et.subscribable && !et.historical) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.NotSubscribable);
      return;
    }

    if (
      !(await this.tryApplyManagers(
        et,
        resource,
        ActionType.Subscribe,
        callbackId,
        ErrorType.Management,
        ExceptionCode.AccessDenied,
      ))
    )
      return;

    if (!this.isActionAllowed(resource, ActionType.ReceiveEvent, et)) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.NotAllowed);
      return;
    }

    const subscribed = this.eventSubscriptions.get(resourceId) ?? new Set<number>();
    if (subscribed.has(index)) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.AlreadyListened);
      return;
    }
    subscribed.add(index);
    this.eventSubscriptions.set(resourceId, subscribed);

    // Relaying through a proxy: this resource only receives the event at all
    // if *it* is subscribed upstream. Ref-count via .on() so the upstream
    // wire subscription stays alive for as long as any downstream peer
    // (there may be several) needs it.
    if (resource instanceof EpResource) {
      const key = `${resourceId}:${index}`;
      const listener = (): void => {};
      this.relayListeners.set(key, listener);
      try {
        if (et.historical) await resource.onFromAsync(et.name, requestedCursor, listener);
        else await resource.onAsync(et.name, listener);
      } catch (error) {
        subscribed.delete(index);
        this.relayListeners.delete(key);
        this.sendError(
          ErrorType.Exception,
          callbackId,
          ExceptionCode.GeneralFailure,
          String(error),
        );
        return;
      }
      const head = resource.instance?.cursor ?? resource.cursor;
      this.sendReply(
        EpPacketReply.Completed,
        callbackId,
        head.generation.data,
        u64(head.revision),
      );
      return;
    }

    const head = resource.instance.cursor;
    const after = requestedCursor.isEmpty ? head : requestedCursor;
    if (et.historical) {
      let replayAfter = after;
      for (;;) {
        const page = resource.instance.queryJournal({
          after: replayAfter,
          throughRevision: head.revision,
          kind: ResourceJournalEntryKind.EventOccurred,
          memberIndex: index,
          limit: 10_000,
        });
        if (page.cursorExpired) {
          subscribed.delete(index);
          this.sendError(
            ErrorType.Management,
            callbackId,
            ExceptionCode.CursorExpired,
            `The requested cursor is older than ${page.oldestAvailable}.`,
          );
          return;
        }
        for (const entry of page.entries) {
          try {
            this.sendNotification(
              EpPacketNotification.EventOccurred,
              resourceId,
              entry.cursor.generation.data,
              u64(entry.cursor.revision),
              entry.recordedAt,
              u16(entry.memberIndex),
              declaredWireValue(et.argType, entry.value),
            );
          } catch (error) {
            // A replayed event is an event: one the peer's limits refuse is skipped and counted,
            // and the replay goes on (docs/tensor-arguments.md, "Events and stream items").
            this.refuseEvent(resourceId, entry.memberIndex, error);
          }
        }
        if (!page.hasMore) break;
        if (page.next.equals(replayAfter)) {
          subscribed.delete(index);
          this.sendError(
            ErrorType.Exception,
            callbackId,
            ExceptionCode.GeneralFailure,
            "The resource journal did not advance while replaying a page.",
          );
          return;
        }
        replayAfter = page.next;
      }
    }

    this.sendReply(
      EpPacketReply.Completed,
      callbackId,
      head.generation.data,
      u64(head.revision),
    );
  }

  /** Server handler: the mirror of {@link epRequestSubscribe}. */
  private async epRequestUnsubscribe(callbackId: number, tdu: PlainTdu | null): Promise<void> {
    if (!tdu || !this.warehouse) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.ParseError);
      return;
    }

    let parsed: unknown[];
    try {
      const decoded = this.decode(tdu);
      if (!Array.isArray(decoded) || decoded.length < 2) throw new Error("Too few arguments.");
      parsed = decoded;
    } catch {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.ParseError);
      return;
    }
    const resourceId = Number(parsed[0]);
    const index = memberIndexFromWire(parsed[1]);

    const resource = this.warehouse.getById(resourceId);
    if (!resource?.instance) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.ResourceNotFound);
      return;
    }
    if (!this.subscriptions.has(resourceId)) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.NotAttached);
      return;
    }
    const et = resource.instance.definition.getEventByIndex(index);
    if (!et) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.GeneralFailure);
      return;
    }

    const subscribed = this.eventSubscriptions.get(resourceId);
    if (!subscribed?.has(index)) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.AlreadyUnsubscribed);
      return;
    }

    if (
      !(await this.tryApplyManagers(
        et,
        resource,
        ActionType.Unsubscribe,
        callbackId,
        ErrorType.Management,
        ExceptionCode.AccessDenied,
      ))
    )
      return;

    subscribed.delete(index);

    if (resource instanceof EpResource) {
      const key = `${resourceId}:${index}`;
      const listener = this.relayListeners.get(key);
      if (listener) {
        resource.off(et.name, listener);
        this.relayListeners.delete(key);
      }
    }

    this.sendReply(EpPacketReply.Completed, callbackId);
  }

  /** Server handler: query retained changes without changing live subscriptions. */
  private async epRequestQueryResourceJournal(
    callbackId: number,
    tdu: PlainTdu | null,
  ): Promise<void> {
    if (!tdu || !this.warehouse) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.ParseError);
      return;
    }

    let args: unknown[];
    try {
      args = this.decode(tdu) as unknown[];
    } catch {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.ParseError);
      return;
    }
    if (!Array.isArray(args) || args.length < 9) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.ParseError);
      return;
    }

    const resourceId = asNumber(args[0]);
    const resource = this.warehouse.getById(resourceId);
    if (!resource?.instance) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.ResourceNotFound);
      return;
    }
    if (!this.subscriptions.has(resourceId)) {
      this.sendError(ErrorType.Management, callbackId, ExceptionCode.NotAttached);
      return;
    }

    try {
      const query: ResourceJournalQuery = {
        after: cursorFromWire(args[1], args[2]),
        throughRevision: args[3] == null ? undefined : asBigInt(args[3]),
        fromTime: args[4] == null ? undefined : asDate(args[4]),
        toTime: args[5] == null ? undefined : asDate(args[5]),
        kind: args[6] == null
          ? undefined
          : asNumber(args[6]) as ResourceJournalEntryKind,
        memberIndex: args[7] == null ? undefined : memberIndexFromWire(args[7]),
        limit: asNumber(args[8]),
        // Absent means false.
        state: args.length > 9 && args[9] === true,
      };
      // A relayed proxy must ask its authoritative upstream journal. Its
      // process-local journal only contains changes observed since the relay
      // was attached and may omit older retained entries.
      const page = resource instanceof EpResource
        ? await resource.queryJournal(query)
        : resource.instance.queryJournal(query);
      const permitted = page.entries.flatMap((entry) => {
        // Both property kinds are judged as the property; properties and events are
        // numbered separately.
        const ofProperty = entry.kind !== ResourceJournalEntryKind.EventOccurred;
        const member = ofProperty
          ? resource.instance!.definition.getPropertyByIndex(entry.memberIndex)
          : resource.instance!.definition.getEventByIndex(entry.memberIndex);
        const action = ofProperty ? ActionType.GetProperty : ActionType.ReceiveEvent;
        if (!member || !this.isActionAllowed(resource, action, member)) return [];
        return [[
          entry.cursor.generation.data,
          u64(entry.cursor.revision),
          entry.recordedAt,
          u8(entry.kind),
          u16(entry.memberIndex),
          journalValueToWire(
            entry,
            "valueType" in member ? member.valueType : member.argType,
          ),
        ]];
      });

      this.sendReply(
        EpPacketReply.Completed,
        callbackId,
        page.oldestAvailable.generation.data,
        u64(page.oldestAvailable.revision),
        page.highWatermark.generation.data,
        u64(page.highWatermark.revision),
        page.next.generation.data,
        u64(page.next.revision),
        page.cursorExpired,
        page.hasMore,
        permitted,
      );
    } catch (error) {
      // A filter that is not one, a state of a property that keeps no history, or a failure
      // of the journal: the sentence itself, so both libraries report the same text.
      this.sendError(
        ErrorType.Exception,
        callbackId,
        ExceptionCode.GeneralFailure,
        error instanceof Error ? error.message : String(error),
      );
    }
  }

  private enqueueNotification(action: EpPacketNotification, tdu: PlainTdu | null): void {
    const generation = this.notificationGeneration;
    this.pendingNotificationWork++;
    this.notificationQueue = this.notificationQueue
      .then(async () => {
        if (generation !== this.notificationGeneration) return;
        const now = Date.now();
        if (this.notificationWorkStartedAt === 0)
          this.notificationWorkStartedAt = now;
        this.notificationsSinceYield++;
        if (
          this.notificationsSinceYield >= EpConnection.NotificationBatchSize ||
          now - this.notificationWorkStartedAt >= EpConnection.NotificationTimeSliceMs
        ) {
          this.notificationsSinceYield = 0;
          await new Promise<void>((resolve) => setTimeout(resolve, 0));
          if (generation !== this.notificationGeneration) return;
          this.notificationWorkStartedAt = Date.now();
        }
        await this.processNotification(action, tdu, generation);
      })
      .catch(() => {
        if (generation === this.notificationGeneration) this.close();
      })
      .finally(() => {
        if (generation === this.notificationGeneration)
          this.pendingNotificationWork = Math.max(0, this.pendingNotificationWork - 1);
      });
  }

  /** Route an inbound notification to a built-in handler, or fall back to {@link onNotification}. */
  private async processNotification(
    action: EpPacketNotification,
    tdu: PlainTdu | null,
    generation: number,
  ): Promise<void> {
    switch (action) {
      case EpPacketNotification.PropertyModified:
      case EpPacketNotification.PropertyRegionModified: {
        // resourceId, generation, revision, recordedAt, index, value. A region update has the
        // age it builds on and the offset of the region before the value; the rest is shared,
        // and so is the place in the ordered queue (docs/tensor-type.md, "Region updates").
        // The value is the state of the property, the one item that may be the head of a
        // tensor (docs/tensor-large.md, "Head").
        let a: unknown[];
        try {
          a = (await this.decodeNotificationAsync(
            tdu,
            action === EpPacketNotification.PropertyRegionModified ? 7 : 5,
            // A region is a region of a values tensor: never a ragged head (docs/tensor-ragged.md).
            action !== EpPacketNotification.PropertyRegionModified,
          ) as unknown[]) ?? [];
        } catch (error) {
          if (error instanceof ParserLimitException) throw error;
          if (generation !== this.notificationGeneration) return;
          // The value is of a kind this library does not read. The notification is dropped,
          // and the copy of the property is behind from here on, so the node is asked for its
          // state (docs/protocol-compatibility.md).
          const head = this.readNotificationHead(tdu);
          if (this.restore) {
            await this.restore.ready(Number(head[0]));
            if (generation !== this.notificationGeneration) return;
          }
          this.attachedResources
            .get(Number(head[0]))
            ?.distrustProperty(memberIndexFromWire(head[4]), asBigInt(head[2]));
          return;
        }
        // The state a resource is restored with is older than what follows it.
        if (this.restore) await this.restore.ready(Number(a[0]));
        if (generation !== this.notificationGeneration) return;
        const resource = this.attachedResources.get(Number(a[0]));
        if (!resource) return;
        // A QuantizedTensor that breaks its own rules is dropped, and the property keeps its
        // value; nothing reattaches, since the node would send the same record again
        // (docs/tensor-quantized.md, "Validation").
        if (
          action === EpPacketNotification.PropertyModified &&
          !passesQuantizedRules(a[5], holdsWellKnownRecord(a))
        )
          return;
        const index = memberIndexFromWire(a[4]);
        const cursor = cursorFromWire(a[1], a[2]);
        const recordedAt = asDate(a[3]);
        if (action === EpPacketNotification.PropertyRegionModified)
          resource.updatePropertyRegion(index, a[5], a[6], a[7], cursor, recordedAt);
        else resource.updateProperty(index, a[5], cursor, recordedAt);
        return;
      }
      case EpPacketNotification.EventOccurred: {
        let a: unknown[];
        try {
          a = (await this.decodeAsync(tdu) as unknown[]) ?? [];
        } catch (error) {
          if (error instanceof ParserLimitException) throw error;
          if (generation !== this.notificationGeneration) return;
          // An occurrence whose value cannot be read is dropped. What precedes the value must
          // still be readable; a notification that is broken there is not one of a later
          // version, and closes the connection as before.
          this.readNotificationHead(tdu);
          return;
        }
        if (this.restore) await this.restore.ready(Number(a[0]));
        if (generation !== this.notificationGeneration) return;
        // An occurrence with a QuantizedTensor that breaks its own rules is dropped.
        if (!passesQuantizedRules(a[5], holdsWellKnownRecord(a))) return;
        this.attachedResources.get(Number(a[0]))?.applyEvent(
          memberIndexFromWire(a[4]),
          a[5],
          cursorFromWire(a[1], a[2]),
          asDate(a[3]),
        );
        return;
      }
    }
    if (generation !== this.notificationGeneration) return;
    await this.onNotification?.(this, action, tdu);
  }

  /**
   * The items of a property or event notification that precede its value: resource id,
   * generation, revision, time and member index. They are frozen, and none of them needs the
   * connection to be read, so they can be read when the value cannot.
   *
   * @throws when the notification is no list, or has no five readable items
   */
  private readNotificationHead(tdu: PlainTdu | null): unknown[] {
    if (!tdu) throw new Error("The notification carries no value.");
    const list = ParsedTdu.parseSync(
      tdu.data,
      tdu.tduOffset,
      tdu.tduOffset + tdu.totalLength,
      this.warehouse,
    );
    if (list.identifier !== TduIdentifier.List) throw new Error("The notification is no list.");

    const items: unknown[] = [];
    const ends = list.payloadOffset + list.payloadLength;
    let offset = list.payloadOffset;
    let previous: ParsedTdu | null = null;
    while (items.length < 5 && offset < ends) {
      const current = ParsedTdu.parseSync(tdu.data, offset, ends, this.warehouse);
      if (current.tduClass === TduClass.Invalid || current.totalLength <= 0)
        throw new Error("The notification is incomplete.");
      if (current.identifier === TduIdentifier.TypeContinuation && previous) {
        current.tduClass = previous.tduClass;
        current.identifier = previous.identifier;
        current.metadata = previous.metadata;
        current.exponent = previous.exponent;
        current.index = previous.index;
      }
      items.push(parseSyncTdu(current, this.warehouse));
      offset += current.totalLength;
      previous = current;
    }
    if (items.length < 5) throw new Error("The notification is incomplete.");
    return items;
  }

  /**
   * The answer to a request whose reply is ordered with the notifications
   * ({@link sendGetPropertyRegion}): it takes its place in the notification queue as it
   * arrives, and is decoded and handed over there.
   */
  private replyOrdered(packet: EpPacket): void {
    // Read now: the packet is the parser's, and the next one overwrites it.
    const { callbackId, tdu, reply: kind } = packet;
    const req = this.requests.get(callbackId);
    this.requests.delete(callbackId);
    this.orderedRequests.delete(callbackId);
    if (!req) return;

    const closed = (): void =>
      req.triggerError(
        new AsyncException(ErrorType.Management, ExceptionCode.HostNotReachable, "Connection closed."),
      );
    const generation = this.notificationGeneration;
    this.pendingNotificationWork++;
    this.notificationQueue = this.notificationQueue
      .then(async () => {
        if (generation !== this.notificationGeneration) return closed();

        if (kind !== EpPacketReply.Completed) {
          let args: unknown[];
          try {
            args = (this.decode(tdu) as unknown[]) ?? [];
          } catch (error) {
            req.triggerError(
              new AsyncException(
                ErrorType.Management,
                error instanceof ParserLimitException
                  ? ExceptionCode.ParserLimitExceeded
                  : ExceptionCode.ParseError,
                error instanceof Error ? error.message : String(error),
              ),
            );
            return;
          }
          req.triggerError(
            new AsyncException(
              kind === EpPacketReply.PermissionError ? ErrorType.Management : ErrorType.Exception,
              Number(args[0] ?? 0),
              String(args[1] ?? ""),
            ),
          );
          return;
        }

        let value: unknown;
        try {
          value = await this.decodeAsync(tdu);
        } catch (error) {
          req.triggerError(
            error instanceof ParserLimitException
              ? new AsyncException(ErrorType.Management, ExceptionCode.ParserLimitExceeded, error.message)
              : AsyncException.from(error),
          );
          return;
        }
        if (generation !== this.notificationGeneration) return closed();
        req.trigger(value);
      })
      .catch(() => {
        /* a callback of the request threw; the queue goes on */
      })
      .finally(() => {
        if (generation === this.notificationGeneration)
          this.pendingNotificationWork = Math.max(0, this.pendingNotificationWork - 1);
      });
  }

  private dispatchReply(packet: EpPacket): void {
    const { callbackId, tdu } = packet;
    if (
      this.orderedRequests.has(callbackId) &&
      (packet.reply === EpPacketReply.Completed ||
        packet.reply === EpPacketReply.PermissionError ||
        packet.reply === EpPacketReply.ExecutionError)
    ) {
      this.replyOrdered(packet);
      return;
    }
    try {
      switch (packet.reply) {
        case EpPacketReply.Completed:
          this.replyCompleted(callbackId, tdu);
          break;
        case EpPacketReply.Leased:
          this.replyLeased(callbackId, tdu);
          break;
        case EpPacketReply.Stream:
          this.replyStream(callbackId);
          break;
        case EpPacketReply.Propagated:
          this.replyPropagated(callbackId, tdu);
          break;
        case EpPacketReply.PermissionError:
          this.replyError(callbackId, tdu, ErrorType.Management);
          break;
        case EpPacketReply.ExecutionError:
          this.replyError(callbackId, tdu, ErrorType.Exception);
          break;
        case EpPacketReply.Progress:
          this.replyProgress(callbackId, tdu);
          break;
        case EpPacketReply.Chunk:
          this.replyChunk(callbackId, tdu);
          break;
        case EpPacketReply.Warning:
          this.replyWarning(callbackId, tdu);
          break;
        default:
          // A reply of a later version ends the request: it never stays pending.
          this.failRequest(
            callbackId,
            new AsyncException(
              ErrorType.Management,
              ExceptionCode.NotSupported,
              `Reply 0x${(packet.reply as number).toString(16).toUpperCase().padStart(2, "0")} is not supported.`,
            ),
          );
          break;
      }
    } catch (error) {
      // A reply that cannot be read fails the request it answers, and nothing else.
      if (error instanceof ParserLimitException)
        this.failRequest(
          callbackId,
          new AsyncException(ErrorType.Management, ExceptionCode.ParserLimitExceeded, error.message),
        );
      else if (error instanceof UnreadableReplyError)
        this.failRequest(
          callbackId,
          new AsyncException(ErrorType.Management, ExceptionCode.ParseError, error.message),
        );
      else throw error;
    }
  }

  /** Ends a pending request with an error raised here, and forgets it. */
  private failRequest(callbackId: number, error: AsyncException): void {
    const req = this.requests.get(callbackId);
    this.requests.delete(callbackId);
    this.orderedRequests.delete(callbackId);
    this.chunkDecodeQueues.delete(callbackId);
    req?.triggerError(error);
    this.endCall(callbackId, true);
  }

  /** Decodes the arguments of an error, progress, warning or propagation reply. */
  private decodeReply(tdu: PlainTdu | null): unknown {
    try {
      return this.decode(tdu);
    } catch (error) {
      if (error instanceof ParserLimitException) throw error;
      throw new UnreadableReplyError(error instanceof Error ? error.message : String(error));
    }
  }

  private decode(tdu: PlainTdu | null): unknown {
    if (!tdu) return undefined;
    // A top-level `TduIdentifier.TypeDef` (0x81) value is never generically
    // decoded here: its `PropertyDefInfo.valueType`/`FunctionDefInfo.returnType`/
    // etc. fields commonly reference other not-yet-fetched remote TypeDefs on
    // this connection, which only the async, resolver-aware
    // `RemoteTypeDef.parseAsyncInto` (driven by `finishTypeDefRequest`) can
    // resolve. Hand back the raw TDU bytes instead, matching the shape the
    // legacy wire format already produced (a `RawData` payload) so
    // `expectTypeDefPayload`/`RemoteTypeDef.parse*` work unchanged either way.
    if (tdu.identifier === TduIdentifier.TypeDef)
      return tdu.data.subarray(tdu.tduOffset, tdu.tduOffset + tdu.totalLength);
    return parse(tdu.data, tdu.tduOffset, this.warehouse);
  }

  /**
   * Decode the `[target, index, value]` list of an invoke / static-call /
   * set-property request on the resolver-aware path, so resource references
   * in the arguments become real resources (a `LocalResource` reference is
   * one of this node's own resources, handed back by the peer's proxy) rather
   * than unresolved `ResourceId` placeholders. Replies ParseError and returns
   * null when the payload can't be decoded.
   */
  private async decodeRequestArguments(
    callbackId: number,
    tdu: PlainTdu,
  ): Promise<unknown[] | null> {
    try {
      const parsed = await this.decodeAsync(tdu);
      if (Array.isArray(parsed)) return parsed;
    } catch {
      /* reported below */
    }
    this.sendError(ErrorType.Management, callbackId, ExceptionCode.ParseError);
    return null;
  }

  /** Decodes the arguments of a property notification, whose item `stateIndex` may be a head. */
  private async decodeNotificationAsync(tdu: PlainTdu | null, stateIndex: number, allowRagged: boolean): Promise<unknown> {
    if (!tdu) return undefined;
    const decodedBefore = wellKnownRecordsDecoded();
    const value = await parseNotificationAsync(
      tdu.data,
      tdu.tduOffset,
      stateIndex,
      this.warehouse,
      this.valueResolver,
      null,
      allowRagged,
    );
    return noteWellKnownMessage(value, decodedBefore);
  }

  /** Resolver-aware reply decoder used whenever decoding may attach resources. */
  private async decodeAsync(tdu: PlainTdu | null): Promise<unknown> {
    if (!tdu) return undefined;
    // TypeDefs are intentionally returned as raw bytes and parsed by the
    // dedicated dependency-aware TypeDef pipeline (see decode()).
    if (tdu.identifier === TduIdentifier.TypeDef)
      return tdu.data.subarray(tdu.tduOffset, tdu.tduOffset + tdu.totalLength);
    const decodedBefore = wellKnownRecordsDecoded();
    const value = (
      await parseAsync(
        tdu.data,
        tdu.tduOffset,
        this.warehouse,
        this.valueResolver,
        null,
      )
    ).value;
    return noteWellKnownMessage(value, decodedBefore);
  }

  private replyCompleted(callbackId: number, tdu: PlainTdu | null): void {
    const req = this.requests.get(callbackId);
    if (!req) return;
    this.requests.delete(callbackId);
    // The result of a call is checked as it meets the caller; a relay passes it on unchecked.
    const call = this.calls.get(callbackId);
    const checked = call !== undefined && call.options.forward !== true && !(req instanceof AsyncStreamReply);
    // A call ends at its ending reply, and its argument leases with it; `Completed` returns none.
    this.endCall(callbackId);
    const pendingChunks = this.chunkDecodeQueues.get(callbackId) ?? Promise.resolve();
    void pendingChunks.then(async () => {
      try {
        const value = await this.decodeAsync(tdu);
        // A QuantizedTensor in the result that breaks a rule of its own fails the call here,
        // with Execution RuntimeException (docs/tensor-quantized.md, "Validation").
        if (checked) validateQuantizedReceived(value, holdsWellKnownRecord(value));
        // A `Completed` reply for a streamed invocation signals both "the call
        // is done" and "no more chunks are coming". Do this after queued chunk
        // decodes so resource-valued final chunks are not discarded.
        if (req instanceof AsyncStreamReply) req.triggerStreamCompleted();
        req.trigger(value);
      } catch (error) {
        req.triggerError(decodeFailure(error));
      } finally {
        this.chunkDecodeQueues.delete(callbackId);
      }
    });
  }

  /**
   * A `Leased` reply (docs/tensor-arguments.md, "Reply: Leased", "Caller", steps 3 to 5): it
   * ends a call of a function that does not stream. A reply to a call this side no longer
   * tracks (it gave up) is still read for its `Leases`, which are released.
   */
  private replyLeased(callbackId: number, tdu: PlainTdu | null): void {
    const req = this.requests.get(callbackId);
    if (!req) {
      void this.releaseLeasedReply(tdu);
      return;
    }
    const state = this.calls.get(callbackId);
    if (!state || req instanceof AsyncStreamReply || !isLeasedAnswerable(state.action)) {
      this.failRequest(
        callbackId,
        new AsyncException(
          ErrorType.Management,
          ExceptionCode.ParseError,
          "A Leased reply answers a call of a function that does not stream.",
        ),
      );
      void this.releaseLeasedReply(tdu);
      return;
    }
    this.requests.delete(callbackId);
    this.calls.delete(callbackId);
    const chunks = this.chunkDecodeQueues.get(callbackId);
    this.chunkDecodeQueues.delete(callbackId);
    void this.receiveLeased(req, state, tdu, chunks);
  }

  /** Releases the leases a `Leased` reply names, when nothing waits for its value. */
  private async releaseLeasedReply(tdu: PlainTdu | null): Promise<void> {
    if (!tdu) return;
    const session = this.leases.sessionToken;
    let read: LeasedReplyRead;
    try {
      read = await readLeasedReply(tdu.data, tdu.tduOffset, {
        senderParity: this.peerLeaseParity,
        warehouse: this.warehouse,
        resolver: this.valueResolver,
      });
    } catch {
      return; // nothing this side can name; the node's idle timeout ends them
    }
    // The leases ended with their session; the ids may be another session's now.
    if (!this.leases.isSession(session)) return;
    this.leases.releaseIds(read.leases.map((ref) => ref.leaseId));
  }

  private async receiveLeased(
    req: AsyncReply,
    state: CallState,
    tdu: PlainTdu | null,
    /** The chunks of the call that are still decoded, which come before its result. */
    chunks?: Promise<void>,
  ): Promise<void> {
    const session = this.leases.sessionToken;
    let read: LeasedReplyRead;
    try {
      if (!tdu) throw new CallValueError(LeaseErrors.callItems(0, 2));
      read = await readLeasedReply(tdu.data, tdu.tduOffset, {
        senderParity: this.peerLeaseParity,
        warehouse: this.warehouse,
        resolver: this.valueResolver,
      });
    } catch (error) {
      this.endCallState(state);
      req.triggerError(decodeFailure(error));
      return;
    }
    // The connection closed while the reply was read: its ids name nothing of this session, and
    // the call fails as the calls still pending at the close did.
    if (!this.leases.isSession(session)) {
      this.endCallState(state);
      req.triggerError(new AsyncException(ErrorType.Management, ExceptionCode.HostNotReachable, "Connection closed."));
      return;
    }

    // Returns to owner first, while the call's argument leases are live: a reply may return
    // an argument lease of the call it answers (docs/tensor-arguments.md, "Lease ids").
    const values = new Map<LeaseRef, unknown>();
    const held: Array<{ ref: LeaseRef; handle: TensorLease }> = [];
    let failure: AsyncException | null = null;
    for (const ref of read.leases) {
      try {
        if (ref.returned) {
          const source = this.leases.resolveReturned(ref.leaseId);
          if (source === null) throw leaseTransferFailed(LeaseErrors.leaseNotFound(ref.leaseId));
          values.set(ref, source);
        } else {
          const handle = this.leases.createHandle(ref, "result");
          held.push({ ref, handle });
          values.set(ref, handle);
        }
      } catch (error) {
        failure = AsyncException.from(error);
        break;
      }
    }
    this.endCallState(state);

    const handles = held.map(({ handle }) => handle);
    if (failure || req.ready || req.failed) {
      // The ids of the peer that no handle was made for are released with the handles.
      const named = new Set(handles.map((handle) => handle.leaseId));
      this.leases.releaseHandles(handles);
      this.leases.releaseIds(
        read.leases.filter((ref) => !ref.returned && !named.has(ref.leaseId)).map((ref) => ref.leaseId),
      );
      if (failure) req.triggerError(failure);
      return;
    }

    // A QuantizedTensor result is checked by its own rules from its heads' descriptors, before
    // anything is read; one that fails releases the result's leases. A relay passes it on
    // unchecked (docs/tensor-quantized.md, "Heads and leases").
    const checkRecord = (): boolean => {
      if (state.options.forward === true) return true;
      try {
        validateQuantizedReceived(read.value, read.wellKnown);
        return true;
      } catch (error) {
        this.leases.releaseHandles(handles);
        req.triggerError(quantizedRefusal(error));
        return false;
      }
    };

    if (state.options.leased) {
      if (!checkRecord()) return;
      if (chunks) await chunks;
      req.trigger(replaceLeaseRefs(read.value, (ref) => values.get(ref)));
      return;
    }

    // Before any read: the declared return type, and what a tensor here holds.
    for (const { ref } of held) {
      const refused = this.refuseResultHead(state, ref.position.member, ref.head);
      if (refused) {
        this.leases.releaseHandles(handles);
        req.triggerError(refused);
        return;
      }
    }

    // A forwarding lease of this side returned to it is loaded through the connection it
    // forwards: checked as a head and counted against maximumResultLoad like the others.
    const forwarded: Array<{ ref: LeaseRef; source: TensorLease }> = [];
    for (const ref of read.leases) {
      const source = values.get(ref);
      if (ref.returned && source instanceof TensorLease) forwarded.push({ ref, source });
    }
    for (const { ref, source } of forwarded) {
      const refused = this.refuseResultHead(state, ref.position.member, source.head);
      if (refused) {
        this.leases.releaseHandles(handles);
        req.triggerError(refused);
        return;
      }
    }
    // Then the record's own rules, as the node runs its step 3 before its step 4; then
    // maximumResultLoad, in the load below.
    if (!checkRecord()) return;
    const forwardedBytes = forwarded.reduce((total, { source }) => total + source.head.byteLength, 0);

    // A caller that gives up while the result loads releases what is left of it.
    req.error(() => this.leases.releaseHandles(handles));
    try {
      const tensors = await this.leases.loadResult(handles, forwardedBytes);
      held.forEach(({ ref }, i) => values.set(ref, tensors[i]));
      // Read for this result, and not kept in the handle.
      for (const { ref, source } of forwarded)
        values.set(ref, await readWholeOnce(source));
    } catch (error) {
      req.triggerError(AsyncException.from(error));
      return;
    }
    if (chunks) await chunks;
    req.trigger(replaceLeaseRefs(read.value, (ref) => values.get(ref)));
  }

  /**
   * Why a head of a result cannot be loaded here (docs/tensor-arguments.md, "Caller", step 4):
   * the declared return type refuses it, or it has more elements than a tensor holds; `null`
   * when it can.
   */
  private refuseResultHead(state: CallState, member: number | null, head: TensorHead): AsyncException | null {
    const fn = state.options.functionName ?? "the function";
    const place = placeOfHead(declaredMember.returnValue(fn), state.options.returnType, member);
    const mismatch = describeHeadMismatch(place, declaredAt(state.options.returnType, member), head);
    if (mismatch) return new AsyncException(ErrorType.Exception, ExceptionCode.RuntimeException, mismatch);
    if (head.length > MAXIMUM_TENSOR_ELEMENTS)
      return new AsyncException(
        ErrorType.Management,
        ExceptionCode.ParserLimitExceeded,
        `${place}: ${head.toString()} has more elements than a tensor holds here.`,
      );
    return null;
  }

  private replyStream(callbackId: number): void {
    const req = this.requests.get(callbackId);
    if (req instanceof AsyncStreamReply) req.triggerStreamStarted();
  }

  private replyChunk(callbackId: number, tdu: PlainTdu | null): void {
    const req = this.requests.get(callbackId);
    if (!req) return;
    // A stream item is checked as it meets the caller; a relay passes it on unchecked.
    const checked = this.calls.get(callbackId)?.options.forward !== true;
    const previous = this.chunkDecodeQueues.get(callbackId) ?? Promise.resolve();
    const next = previous
      .then(async () => {
        if (req.failed) return; // an item before this one ended the request
        const value = await this.decodeAsync(readStreamItem(tdu));
        // An item with a QuantizedTensor that breaks a rule of its own ends the stream with
        // Execution RuntimeException (docs/tensor-quantized.md, "Validation").
        if (checked && holdsWellKnownRecord(value)) validateQuantizedDeep(value);
        req.triggerChunk(value);
      })
      .catch((error) => this.failByChunk(callbackId, req, decodeFailure(error)));
    this.chunkDecodeQueues.set(callbackId, next);
    // With none left to wait for, the error of a stream is told at once, and not after the answer
    // to a PullStream that came with it.
    void next.then(() => {
      if (this.chunkDecodeQueues.get(callbackId) === next) this.chunkDecodeQueues.delete(callbackId);
    });
  }

  /**
   * Ends a request whose chunk this side cannot take. The node knows nothing of it, so the source
   * of a stream that is still running there is stopped; the answer is not waited for.
   */
  private failByChunk(callbackId: number, req: AsyncReply, error: AsyncException): void {
    const pending = this.requests.get(callbackId) === req;
    if (pending) this.failRequest(callbackId, error);
    else req.triggerError(error);
    if (!pending || !(req instanceof AsyncStreamReply) || !this.isConnected) return;
    try {
      this.sendRequest(EpPacketRequest.TerminateExecution, callbackId).error(() => undefined);
    } catch {
      /* the connection cannot send: the node ends the stream with it */
    }
  }

  private replyWarning(callbackId: number, tdu: PlainTdu | null): void {
    const args = (this.decodeReply(tdu) as unknown[]) ?? [];
    this.requests
      .get(callbackId)
      ?.triggerWarning(Number(args[0] ?? 0), String(args[1] ?? ""));
  }

  private replyPropagated(callbackId: number, tdu: PlainTdu | null): void {
    this.requests.get(callbackId)?.triggerPropagation(this.decodeReply(tdu));
  }

  private replyError(callbackId: number, tdu: PlainTdu | null, type: ErrorType): void {
    const req = this.requests.get(callbackId);
    if (!req) return;
    this.requests.delete(callbackId);
    // The items of a stream that came before the error are given before it.
    const pendingChunks = this.chunkDecodeQueues.get(callbackId);
    this.chunkDecodeQueues.delete(callbackId);
    this.endCall(callbackId, true);
    const fail = (error: AsyncException): void => {
      if (pendingChunks) void pendingChunks.then(() => req.triggerError(error));
      else req.triggerError(error);
    };
    let args: unknown[];
    try {
      args = (this.decode(tdu) as unknown[]) ?? [];
    } catch (error) {
      // The request failed either way; what the peer said about it could not be read.
      fail(
        new AsyncException(
          ErrorType.Management,
          error instanceof ParserLimitException
            ? ExceptionCode.ParserLimitExceeded
            : ExceptionCode.ParseError,
          error instanceof Error ? error.message : String(error),
        ),
      );
      return;
    }
    fail(new AsyncException(type, Number(args[0] ?? 0), String(args[1] ?? "")));
  }

  private replyProgress(callbackId: number, tdu: PlainTdu | null): void {
    const args = (this.decodeReply(tdu) as unknown[]) ?? [];
    this.requests
      .get(callbackId)
      ?.triggerProgress(ProgressType.Execution, Number(args[0] ?? 0), Number(args[1] ?? 0));
  }

  protected override connected(): void {
    if (this.direction === "initiator" && !this.authenticated) this.declare();
  }

  override close(): void {
    this.manualClose = true;
    this.clearReconnectTimer();
    this.clearTokenRenewal();
    this.cancelAuthenticationDeadline();
    if (this.authSessionEstablished)
      this.authenticationProvider?.logout?.(this.getAuthenticationSession());
    if (this.connectionState !== "authFailed" && this.connectionState !== "idle") this.setState("closed");
    super.close();
  }

  override destroy(): void {
    this.manualClose = true;
    this.clearReconnectTimer();
    this.clearTokenRenewal();
    this.cancelAuthenticationDeadline();
    if (this.connectionState !== "authFailed" && this.connectionState !== "idle") this.setState("closed");
    super.destroy();
  }

  /** Close the transport and nothing else: automatic reconnect, if on, still follows. */
  private closeTransport(): void {
    this.closeSocket();
  }

  private createKeepAliveHost(): KeepAliveHost {
    return {
      interval: () => this.keepAliveInterval,
      time: () => this.keepAliveTime,
      sentBytes: () => this.sentBytes,
      unsentBytes: () => this.socket?.bufferedAmount ?? 0,
      request: () => this.sendKeepAlive(),
      lost: (silentFor) => {
        this.closeReason = new AsyncException(
          ErrorType.Management,
          ExceptionCode.HostNotReachable,
          `Connection lost: nothing came from the node for ${silentFor} ms after a keep-alive.`,
        );
        this.closeSocket(true);
      },
    };
  }

  /** `[Time, Interval]`: this side's UTC time and the milliseconds since the previous one, 0 for the first. */
  private sendKeepAlive(): AsyncReply {
    const now = Date.now();
    const interval = this.lastKeepAliveSent === undefined
      ? 0
      : Math.min(Math.max(now - this.lastKeepAliveSent, 0), 0xffff_ffff);
    this.lastKeepAliveSent = now;
    return this.sendRequest(EpPacketRequest.KeepAlive, new Date(now), u32(interval)).then((reply: unknown) => {
      const jitter = Array.isArray(reply) ? Number(reply[1]) : Number.NaN;
      if (Number.isFinite(jitter)) this.peerJitter = jitter;
    });
  }

  /** An open that lost its connection on the way is not ready, whatever was done without it. */
  private requireConnected(): void {
    if (!this.isConnected) throw this.connectionError ?? closedError();
  }

  protected override disconnected(): void {
    this.cancelAuthenticationDeadline();
    this.keepAlive.stop();
    // Both lease tables end with the session, before the pending requests fail, so a load in
    // flight fails with TransferFailed and every handle of the session is dead from now on.
    this.leases.close();
    const connectionClosed = this.closeReason ?? closedError();
    this.closeReason = undefined;
    // Fail a pending handshake.
    this.readyReply?.triggerError(
      new AsyncException(ErrorType.Management, 1, "Connection closed during handshake."),
    );
    // A block is of the session that ended, not of the next one.
    clearTimeout(this.rateControlCloseTimer);
    this.rateControlBlocked = false;
    this.rateControlDenials = 0;
    this.rateControlWindowStarted = undefined;
    // Drop notification subscriptions and fail any in-flight requests.
    for (const unsubscribe of this.subscriptions.values()) unsubscribe();
    this.subscriptions.clear();
    this.clearStaleProperties();
    this.peerAttachmentRequests.clear();
    this.eventSubscriptions.clear();
    this.notificationGeneration++;
    this.notificationQueue = Promise.resolve();
    this.notificationsSinceYield = 0;
    this.pendingNotificationWork = 0;
    this.notificationWorkStartedAt = 0;
    this.chunkDecodeQueues.clear();

    const pending = [...this.requests.values()];
    this.requests.clear();
    for (const call of this.calls.values()) call.deadline?.stopTimer();
    this.calls.clear();
    for (const req of pending) req.triggerError(connectionClosed);

    for (const request of this.resourceAttachRequests.values())
      request.reply.triggerError(connectionClosed);
    this.resourceAttachRequests.clear();
    // Queued attaches fail with the connection, as the pending ones do.
    for (const queued of this.queuedAttaches.splice(0)) queued.reply.triggerError(connectionClosed);
    this.neededResources.clear();
    this.resourcesFetchBlockedOn.clear();

    for (const request of this.typeDefRequests.values())
      request.reply.triggerError(connectionClosed);
    this.typeDefRequests.clear();
    this.neededTypeDefs.clear();
    this.typeDefsFetchBlockedOn.clear();

    for (const invocation of this.invocations.values()) void this.terminateQuietly(invocation);
    this.invocations.clear();
    // The calls of the closed session go on as they did (docs/call-deadline.md, "A closed
    // connection"); a TerminateExecution of the next session does not reach them.
    this.servedCalls.clear();
    this.callTargets.clear();

    if (this.opening) return; // the open or reconnect in progress reports the failure itself
    if (this.shouldAutoReconnect()) this.scheduleReconnect(connectionClosed);
    else if (this.connectionState !== "authFailed" && this.connectionState !== "idle")
      this.setState("closed", this.manualClose ? undefined : connectionClosed);
  }

  private shouldAutoReconnect(): boolean {
    return (
      this.autoReconnect &&
      !this.manualClose &&
      this.direction === "initiator" &&
      this.reconnectUrl != null
    );
  }

  private scheduleReconnect(error?: AsyncException): void {
    if (this.reconnectTimer || this.reconnectReply || !this.shouldAutoReconnect()) return;
    const delay = this.nextReconnectDelay();
    this.nextAttemptAt = Date.now() + delay;
    this.setState("offline", error);
    this.reconnectTimer = setTimeout(() => {
      this.reconnectTimer = undefined;
      // A failed attempt schedules the next one itself (reconnect above).
      this.reconnect().then(
        () => undefined,
        () => undefined,
      );
    }, delay);
  }

  /** The delay before the next automatic attempt, after {@link reconnectAttempt} failures. */
  private nextReconnectDelay(): number {
    if (this.reconnectBackoff === false) return Math.max(0, this.reconnectInterval);
    return backoffDelay(resolveBackoff(this.reconnectBackoff), this.failedAttempts);
  }

  private maximumAttempts(): number {
    return this.reconnectBackoff === false
      ? Number.POSITIVE_INFINITY
      : resolveBackoff(this.reconnectBackoff).maximumAttempts;
  }

  private clearReconnectTimer(): void {
    if (!this.reconnectTimer) return;
    clearTimeout(this.reconnectTimer);
    this.reconnectTimer = undefined;
  }
}

/** Validate an explicit transport override without changing its scheme-defined port. */
function validateEndpoint(value: string): string {
  let url: EndpointUrl;
  try {
    url = parseEndpointUrl(value);
  } catch {
    throw new Error(`Invalid EP endpoint: ${value}`);
  }

  if (!url.hostname) throw new Error(`Invalid EP endpoint: ${value}`);

  return value;
}

/** Rejects when `work` does not settle within `ms` (a non-positive `ms` waits indefinitely). */
async function withTimeout<T>(work: PromiseLike<T>, ms: number, message: string): Promise<T> {
  if (!(ms > 0)) return await work;
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    return await Promise.race([
      work,
      new Promise<never>((_, reject) => {
        timer = setTimeout(() => reject(new Error(message)), ms);
      }),
    ]);
  } finally {
    if (timer) clearTimeout(timer);
  }
}

function isThenable(value: unknown): value is PromiseLike<unknown> {
  return (
    value != null &&
    (typeof value === "object" || typeof value === "function") &&
    typeof (value as { then?: unknown }).then === "function"
  );
}

function isConnectionOptions(value: unknown): value is EpConnectionOptions {
  if (value == null || typeof value !== "object") return false;
  const keys = value as Record<string, unknown>;
  return (
    "autoReconnect" in keys ||
    "AutoReconnect" in keys ||
    "reconnectInterval" in keys ||
    "ReconnectInterval" in keys ||
    "keepAliveInterval" in keys ||
    "KeepAliveInterval" in keys ||
    "keepAliveTime" in keys ||
    "KeepAliveTime" in keys ||
    "authenticationMode" in keys ||
    "AuthenticationMode" in keys ||
    "authenticationProtocol" in keys ||
    "AuthenticationProtocol" in keys ||
    "authenticationProvider" in keys ||
    "AuthenticationProvider" in keys ||
    "identity" in keys ||
    "Identity" in keys ||
    "responderIdentity" in keys ||
    "ResponderIdentity" in keys ||
    "domain" in keys ||
    "Domain" in keys
  );
}

function isTypeDef(value: unknown): value is TypeDef {
  return value instanceof TypeDef ||
    (
      value != null &&
      typeof value === "object" &&
      Array.isArray((value as { members?: unknown }).members) &&
      typeof (value as { getPropertyByIndex?: unknown }).getPropertyByIndex === "function"
    );
}

function getGeneratedTypeDef(
  ctor: Function,
  warehouse: Warehouse | undefined,
): TypeDef | undefined {
  const statics = ctor as {
    typeDef?: unknown;
    TypeDef?: unknown;
    template?: unknown;
    Template?: unknown;
  };
  const explicit =
    statics.typeDef ?? statics.TypeDef ?? statics.template ?? statics.Template;
  if (isTypeDef(explicit)) return explicit;

  const decorated = warehouse?.getTypeDef(ctor);
  return decorated && decorated.members.length > 0 ? decorated : undefined;
}

function nullResult(): AuthenticationResult {
  return new AuthenticationResult(AuthenticationRuling.Succeeded, null, null, null, null);
}

/**
 * Walk `local`'s properties/functions/events for `Tru`s referencing another
 * local type (`TruTypeDef`, recursing through `TruComposite` sub-types for
 * typed lists/maps/tuples), collecting the full transitive closure. Used by
 * `LinkTypeDefs` to bulk-fetch a type's dependency graph in one round trip.
 */
function collectTypeDefDependencies(local: LocalTypeDef, closure: Map<bigint, LocalTypeDef>): void {
  // A well-known definition needs no fetch, so it is never one of the dependencies returned.
  if (closure.has(local.id) || isWellKnownTypeDefId(local.id)) return;
  closure.set(local.id, local);

  const visitTru = (tru: Tru | undefined): void => {
    if (!tru) return;
    if (tru instanceof TruTypeDef) {
      if (tru.typeDef instanceof LocalTypeDef) collectTypeDefDependencies(tru.typeDef, closure);
      return;
    }
    if (tru instanceof TruComposite) for (const sub of tru.subTypes) visitTru(sub);
  };

  for (const p of local.template.properties) visitTru(p.valueType);
  for (const f of local.template.functions) {
    visitTru(f.returnType);
    for (const a of f.args) visitTru(a.type);
  }
  for (const e of local.template.events) visitTru(e.argType);
}

/**
 * A member index as it was received: an integer from 0 to 65535, sent as an integer of any
 * width. Anything else is -1, the index of no member, so it is handled as an unknown index is.
 */
function memberIndexFromWire(value: unknown): number {
  const index = typeof value === "bigint" ? Number(value) : value;
  return typeof index === "number" && Number.isInteger(index) && index >= 0 && index <= 0xffff
    ? index
    : -1;
}

function asNumber(value: unknown): number {
  if (typeof value === "number") return value;
  if (typeof value === "bigint") return Number(value);
  if (value instanceof Number) return Number(value.valueOf());
  return Number(value ?? 0);
}

function asBigInt(value: unknown): bigint {
  if (typeof value === "bigint") return value;
  if (typeof value === "number") return BigInt(Math.trunc(value));
  if (value != null && typeof value === "object" && "value" in value)
    return asBigInt((value as { value: unknown }).value);
  return BigInt(value == null ? 0 : String(value));
}

/** An age a peer named, or the largest one when it is not a number: an age no property has. */
function readProxyAge(value: unknown): bigint {
  try {
    const age = asBigInt(value);
    return age >= 0n ? age : 0xffff_ffff_ffff_ffffn;
  } catch {
    return 0xffff_ffff_ffff_ffffn;
  }
}

/**
 * What the fourth argument of a reattach names: the age of the proxy's copy of each property
 * it lists (docs/tensor-reattach.md, "Request"). Anything that is not such a map is no list at
 * all, and an entry that names no property is ignored.
 */
function readProxyAges(value: unknown): Map<number, bigint> | undefined {
  if (!(value instanceof Map) || value.size === 0) return undefined;
  const ages = new Map<number, bigint>();
  for (const [key, age] of value as Map<unknown, unknown>) {
    let index: number;
    try {
      index = Number(asBigInt(key));
    } catch {
      continue;
    }
    if (typeof key === "string" || typeof age === "string" || age == null) continue;
    if (!Number.isInteger(index) || index < 0 || index > 0xffff) continue;
    ages.set(index, readProxyAge(age));
  }
  return ages.size === 0 ? undefined : ages;
}

function cursorFromWire(generation: unknown, revision: unknown): ResourceCursor {
  const uuid = generation instanceof Uuid
    ? generation
    : generation instanceof Uint8Array
      ? new Uuid(generation)
      : (() => { throw new Error("Resource cursor generation must be a 16-byte value."); })();
  return new ResourceCursor(uuid, asBigInt(revision));
}

function asDate(value: unknown): Date | undefined {
  return value instanceof Date ? value : undefined;
}

/**
 * The value of a journal entry as it is sent. A region entry is `[Offset, Value]`, the two
 * values the notification carries; any other value has the wire form its member declares.
 */
function journalValueToWire(entry: ResourceJournalEntry, declared: Tru | undefined): unknown {
  return entry.kind === ResourceJournalEntryKind.PropertyRegionModified &&
    entry.value instanceof TensorRegion
    ? [typedList(t.u32, [...entry.value.offset]), entry.value.value]
    : declaredWireValue(declared, entry.value);
}

/**
 * The value of a journal entry as it was received.
 *
 * @throws a parse error when a region entry is not an offset and a tensor
 */
function journalValueFromWire(kind: ResourceJournalEntryKind, value: unknown): unknown {
  if (kind !== ResourceJournalEntryKind.PropertyRegionModified) return value;

  const offset = Array.isArray(value) && value.length === 2 ? readRegionOffset(value[0]) : null;
  try {
    if (offset === null || !((value as unknown[])[1] instanceof Tensor))
      throw new TypeError("A region entry holds an offset and a tensor.");
    // An offset no tensor has a region at is refused by the region itself.
    return new TensorRegion(offset, (value as unknown[])[1] as Tensor);
  } catch (error) {
    throw new AsyncException(
      ErrorType.Management,
      ExceptionCode.ParseError,
      error instanceof Error ? error.message : String(error),
    );
  }
}

/**
 * The wire form of a property or event value under the declaration of its member: the tensor
 * casting rules of docs/tensor-type.md (a list of numbers where a tensor is declared travels as
 * that tensor, a rank-1 tensor where a list is declared as that list). A value the declaration
 * refuses was stopped where it entered (`Instance`, on modification); one that reaches this point
 * anyway, such as an initial value, is sent as it is.
 */
function declaredWireValue(declared: Tru | undefined, value: unknown): unknown {
  if (value == null || !isCastDeclaration(declared)) return value;
  try {
    return castToDeclared(declared, value, () => "The value");
  } catch {
    return value;
  }
}

/**
 * The deadline of `EpCallOptions` as a request carries it, `null` for none.
 *
 * @throws RangeError for one that is no number, or above the largest
 */
function callDeadline(value: number | null | undefined): number | null {
  if (value == null) return null;
  if (typeof value !== "number" || Number.isNaN(value) || value > MAXIMUM_CALL_DEADLINE)
    throw new RangeError(LeaseErrors.deadline);
  return Math.max(Math.floor(value), 0);
}

/**
 * The arguments a function is run with: with `@Export`'s `context` option, the declared ones and
 * then its `InvocationContext`, in a place no argument of the caller can take.
 */
function withInvocationContext(ft: FunctionTemplate, args: unknown[], deadline: ServedDeadline): unknown[] {
  if (!ft.context) return args;
  return [...ft.args.map((_, i) => args[i]), deadline.context()];
}

/**
 * What cancels the call a relay sends on: a cancel of the call it serves, and nothing else. At
 * its deadline the next node has a deadline of its own, and the end of a stream is not a cancel
 * (docs/call-deadline.md, "Cancel").
 */
function relayCancel(deadline: ServedDeadline): AbortSignal {
  const controller = new AbortController();
  if (deadline.cancelled) controller.abort();
  else
    deadline.signal.addEventListener(
      "abort",
      () => {
        if (deadline.cancelled) controller.abort();
      },
      { once: true },
    );
  return controller.signal;
}

/**
 * The value of a call request (docs/tensor-arguments.md, "Call requests"), composed when the
 * request is sent: the target items, then `Arguments` as a positional `List` or, for a `Map` of
 * argument index to value, as the indexed `TypedMap<UInt8, Dynamic>`, then `Leases`, `Null`
 * while no argument is leased.
 */
class CallPayload {
  constructor(
    readonly target: unknown[],
    readonly args: unknown,
    readonly options: EpCallOptions = {},
  ) {}
}

/** The value of a `Chunk`, `[Value]` (docs/stream-items.md). */
class ChunkPayload {
  constructor(readonly value: unknown) {}
}

/** The value of a `PullStream`, `[Execution]` (docs/stream-items.md). */
class PullPayload {
  constructor(readonly execution: number) {}
}

/** A leased value could not be read, sent or found (docs/tensor-arguments.md, "Exception codes"). */
function leaseTransferFailed(message: string): AsyncException {
  return new AsyncException(ErrorType.Management, ExceptionCode.TransferFailed, message);
}

/**
 * The type declared at the position of a head: the declaration itself, or the field of the
 * record or the element of the tuple it declares.
 */
function declaredAt(declared: Tru | undefined, member: number | null): Tru | undefined {
  if (member === null || declared === undefined) return declared;
  if (declared instanceof TruTypeDef) return declared.typeDef.properties[member]?.valueType ?? undefined;
  if (
    declared instanceof TruComposite &&
    declared.identifier >= TruIdentifier.Tuple2 &&
    declared.identifier <= TruIdentifier.Tuple7
  )
    return declared.subTypes[member];
  return undefined;
}

/** An IPv4 or IPv6 address in bytes that names a host; `null` for anything else, `0.0.0.0` included. */
function concreteAddress(value: unknown): Uint8Array | null {
  return value instanceof Uint8Array && (value.length === 4 || value.length === 16) && value.some((b) => b !== 0)
    ? value
    : null;
}

/** How a member names the place of a head in its errors: the argument, or a field or element of it. */
function placeOfHead(start: string, declared: Tru | undefined, member: number | null): string {
  if (member === null) return start;
  const lowered = start.charAt(0).toLowerCase() + start.slice(1);
  if (declared instanceof TruTypeDef) {
    const field = declared.typeDef.properties[member]?.name;
    if (field !== undefined) return `Field \`${field}\` of ${lowered}`;
  }
  return `Element ${member} of ${lowered}`;
}

/**
 * Why a head does not fit the type declared at its position (docs/tensor-arguments.md,
 * `DescribeHeadMismatch`): the sentence of a `TensorDeclarationError`, or `null` when the
 * declaration accepts it or is no tensor.
 */
/**
 * The whole value of a handle, read once and not kept in it: the tensor, or for a ragged head
 * the ragged value over its values tensor (docs/tensor-ragged.md, "Leases").
 */
async function readWholeOnce(source: TensorLease | TensorSource, signal?: AbortSignal): Promise<Tensor | RaggedTensor> {
  const head = source.head;
  if (source instanceof TensorSource) return source.read(new Array<number>(head.rank).fill(0), head.shape);
  const values = await source.getRegion(new Array<number>(head.rank).fill(0), head.shape, signal);
  return head.ragged ? raggedOfHead(head.ragged.descriptor, head.ragged.offsets, values) : values;
}

function describeHeadMismatch(place: string, declared: Tru | undefined, head: TensorHead): string | null {
  // A ragged head is checked as the ragged value it stands for (docs/tensor-ragged.md, "Heads").
  if (!(declared instanceof TruTensor || declared instanceof TruRagged) || declared.accepts(head.valueDescriptor))
    return null;
  const text = declared.toString();
  return `${place} is declared ${declared.nullable ? text.slice(0, -1) : text} and cannot hold ${head.toString()}.`;
}

/**
 * The arguments of a call as the composer takes them (docs/tensor-arguments.md, "Call
 * requests"): an array, or a `Map` of argument index to value. Nothing is a bare value any more:
 * one that is neither is the only argument.
 */
function callArguments(args: unknown): unknown[] | Map<number, unknown> {
  if (args == null) return [];
  if (Array.isArray(args)) return args;
  if (!(args instanceof Map)) return [args];
  const indexed = new Map<number, unknown>();
  for (const [key, value] of args) indexed.set(argumentIndex(key), value);
  return indexed;
}

/**
 * An argument index given as a map key: a number, a bigint or a width wrapper such as `u8(1)`,
 * as `castArguments` takes them.
 *
 * @throws RangeError for a key that is not 0 to 255, which fails the call locally
 */
function argumentIndex(key: unknown): number {
  let index = key;
  while (index != null && typeof index === "object" && "value" in index) index = (index as { value: unknown }).value;
  const value = typeof index === "bigint" ? Number(index) : typeof index === "number" ? index : NaN;
  if (!Number.isInteger(value) || value < 0 || value > 255)
    throw new RangeError(`An argument index is 0 to 255; ${String(index)} is not one.`);
  return value;
}

/**
 * The arguments of {@link EpConnection.invokeWithArguments}, an already-shaped payload: the
 * indexed form may also be given as it is composed, a `TypedMap<UInt8, Dynamic>` or an
 * `IndexedStructure`, and is then sent as that form (docs/tensor-arguments.md, "Call requests").
 */
function shapedArguments(args: unknown): unknown {
  const indexed = args instanceof IndexedStructure ? toIndexedMap(args) : args;
  if (
    indexed instanceof TypedMap &&
    indexed.keyType.identifier === TruIdentifier.UInt8 &&
    indexed.valueType.identifier === TruIdentifier.Dynamic
  )
    return new Map(indexed.entries);
  return args;
}

/**
 * The error a request fails with when the value of its reply cannot be read: `ParserLimitExceeded`
 * for a value above this side's limits, `ParseError` for one that cannot be decoded, a head where
 * none may be among them (docs/tensor-arguments.md, "Where a head is valid"). An error the
 * decoder raised as one of the protocol's, resolving a resource for instance, is kept.
 */
function decodeFailure(error: unknown): AsyncException {
  if (error instanceof AsyncException) return error;
  if (error instanceof QuantizedTensorError) return quantizedRefusal(error);
  return new AsyncException(
    ErrorType.Management,
    error instanceof ParserLimitException ? ExceptionCode.ParserLimitExceeded : ExceptionCode.ParseError,
    error instanceof Error ? error.message : String(error),
  );
}

/**
 * A definition reply, or a fetch, for an id in the range of well-known definitions: the library
 * has the definition built in and takes nothing from a peer for it (docs/tensor-quantized.md).
 */
function wellKnownPayloadError(id: bigint): AsyncException {
  return new AsyncException(
    ErrorType.Management,
    ExceptionCode.ParseError,
    `TypeDef ${id} is well-known and is never taken from a peer.`,
  );
}

function failedReply<T>(error: AsyncException): AsyncReply<T> {
  const reply = new AsyncReply<T>();
  reply.triggerError(error);
  return reply;
}

/**
 * The decoded values of the messages in which the parser decoded a well-known record
 * (docs/tensor-quantized.md, "Validation"): the boundary walks only those.
 */
const wellKnownMessages = new WeakSet<object>();

/** Notes `value`, a decoded message, when the parser decoded a well-known record since `decodedBefore`. */
function noteWellKnownMessage<T>(value: T, decodedBefore: number): T {
  if (value !== null && typeof value === "object" && wellKnownRecordsDecoded() !== decodedBefore)
    wellKnownMessages.add(value);
  return value;
}

/** Whether the parser decoded a well-known record in the message `value` was decoded from. */
function holdsWellKnownRecord(value: unknown): boolean {
  return value !== null && typeof value === "object" && wellKnownMessages.has(value);
}

/**
 * A `QuantizedTensor` that broke its own rules where it met this side (docs/tensor-quantized.md,
 * "Validation"), as the request fails: Execution `RuntimeException` with the rule's message. The
 * error is kept as `inner`, which tells this refusal from the others.
 */
function quantizedRefusal(error: unknown): AsyncException {
  return error instanceof Error ? new AsyncException(error) : AsyncException.from(error);
}

/**
 * Checks a property value of an attach or reattach reply: a `QuantizedTensor` that breaks its
 * own rules fails the attach of the resource, with the rule's message.
 *
 * @throws AsyncException Execution `RuntimeException`, whose `inner` is the `QuantizedTensorError`
 */
function refuseQuantizedState(value: unknown, nested: boolean): void {
  try {
    validateQuantizedReceived(value, nested);
  } catch (error) {
    throw quantizedRefusal(error);
  }
}

/**
 * Whether the value of a notification passes the rules of a `QuantizedTensor`: the value when
 * it is one, and with `nested` every one inside it.
 */
function passesQuantizedRules(value: unknown, nested: boolean): boolean {
  try {
    validateQuantizedReceived(value, nested);
    return true;
  } catch {
    return false;
  }
}

/**
 * The message of an execution error for something thrown while serving a call. A refusal by a
 * declaration is sent as the sentence it is, so both libraries report the same text.
 */
function executionErrorMessage(error: unknown): string {
  return error instanceof TensorDeclarationError ? error.message : String(error);
}

function toIndexedArguments(value: unknown, expectedCount = 0): unknown[] {
  if (value == null) return [];
  if (Array.isArray(value)) return value;
  if (!(value instanceof Map)) return [value];

  let size = expectedCount;
  for (const key of value.keys()) {
    const index = asNumber(key);
    if (index >= size) size = index + 1;
  }

  const args = new Array<unknown>(size);
  for (const [key, item] of value.entries()) {
    const index = asNumber(key);
    if (Number.isInteger(index) && index >= 0) args[index] = item;
  }
  return args;
}

function asBytes(value: unknown): Uint8Array | undefined {
  return value instanceof Uint8Array ? value : undefined;
}

function asStringArray(value: unknown): string[] {
  if (!Array.isArray(value)) return [];
  return value.filter((v): v is string => typeof v === "string");
}

function readTypeDefPayloadId(data: Uint8Array, warehouse: unknown): bigint {
  if (data.length < 1)
    throw new AsyncException(
      ErrorType.Management,
      ExceptionCode.ParseError,
      "TypeDef payload is too short.",
    );

  if ((data[0] & 0xc7) === TduIdentifier.TypeDef) {
    // The TypeDef id is field 1 in its indexed TypedMap. Decode only through
    // that field: a full synchronous decode can encounter member signatures
    // that reference other remote TypeDefs, which necessarily require this
    // connection's asynchronous resolver.
    const outer = requireParsedTypeDefTdu(data, 0, data.length, warehouse);
    const map = requireParsedTypeDefTdu(
      data,
      outer.payloadOffset,
      outer.payloadOffset + outer.payloadLength,
      warehouse,
    );
    if (!(map.metadata instanceof TruComposite) || map.metadata.identifier !== TruIdentifier.TypedMap)
      throw typeDefPayloadError("TypeDef payload is not an indexed map.");

    const keys = requireParsedTypeDefTdu(
      data,
      map.payloadOffset,
      map.payloadOffset + map.payloadLength,
      warehouse,
    );
    const valuesOffset = keys.payloadOffset + keys.payloadLength;
    const values = requireParsedTypeDefTdu(
      data,
      valuesOffset,
      map.payloadOffset + map.payloadLength,
      warehouse,
    );
    const fieldIndexes = decodeTypeDefFieldIndexes(keys, map.metadata.subTypes[0], warehouse);
    return decodeTypeDefIdValue(values, fieldIndexes, map.metadata.subTypes[1], warehouse);
  }

  if (data.length < 9)
    throw new AsyncException(
      ErrorType.Management,
      ExceptionCode.ParseError,
      "TypeDef payload is too short.",
    );
  return getUint64(data, 1);
}

/** A reply whose arguments could not be decoded. It fails the request it answers. */
class UnreadableReplyError extends Error {}

function typeDefPayloadError(message: string): AsyncException {
  return new AsyncException(ErrorType.Management, ExceptionCode.ParseError, message);
}

function requireParsedTypeDefTdu(
  data: Uint8Array,
  offset: number,
  ends: number,
  warehouse: unknown,
): ParsedTdu {
  const parsed = ParsedTdu.parseSync(data, offset, ends, warehouse);
  if (parsed.tduClass === TduClass.Invalid || parsed.totalLength <= 0)
    throw typeDefPayloadError("TypeDef payload contains an incomplete value.");
  return parsed;
}

function applyTypeDefArrayElement(
  current: ParsedTdu,
  previous: ParsedTdu | null,
  declaredType: Tru,
): void {
  if (current.identifier === TduIdentifier.TypeContinuation && previous) {
    current.tduClass = previous.tduClass;
    current.identifier = previous.identifier;
    current.metadata = previous.metadata;
    current.exponent = previous.exponent;
    current.index = previous.index;
  } else if (current.identifier === TduIdentifier.TypeOfTarget) {
    current.tduClass = TduClass.Typed;
    current.identifier = TduIdentifier.Typed;
    current.metadata = declaredType;
    current.index = TduIdentifier.Typed & 0x7;
  }
}

function decodeTypeDefFieldIndexes(
  array: ParsedTdu,
  declaredType: Tru,
  warehouse: unknown,
): number[] {
  const indexes: number[] = [];
  const ends = array.payloadOffset + array.payloadLength;
  let offset = array.payloadOffset;
  let previous: ParsedTdu | null = null;
  while (offset < ends) {
    const current = requireParsedTypeDefTdu(array.data, offset, ends, warehouse);
    applyTypeDefArrayElement(current, previous, declaredType);
    const value = parseSyncTdu(current, warehouse);
    if (typeof value !== "number" || !Number.isInteger(value))
      throw typeDefPayloadError("TypeDef field index is invalid.");
    indexes.push(value);
    offset += current.totalLength;
    previous = current;
  }
  return indexes;
}

function decodeTypeDefIdValue(
  array: ParsedTdu,
  fieldIndexes: readonly number[],
  declaredType: Tru,
  warehouse: unknown,
): bigint {
  const ends = array.payloadOffset + array.payloadLength;
  let offset = array.payloadOffset;
  let previous: ParsedTdu | null = null;
  for (let i = 0; i < fieldIndexes.length && offset < ends; i++) {
    const current = requireParsedTypeDefTdu(array.data, offset, ends, warehouse);
    applyTypeDefArrayElement(current, previous, declaredType);
    const value = parseSyncTdu(current, warehouse);
    if (fieldIndexes[i] === 1) {
      if (
        (typeof value !== "bigint" &&
          (typeof value !== "number" || !Number.isSafeInteger(value) || value < 0)) ||
        (typeof value === "bigint" && value < 0n)
      )
        throw typeDefPayloadError("TypeDef id is invalid.");
      return typeof value === "bigint" ? value : BigInt(value);
    }
    offset += current.totalLength;
    previous = current;
  }
  throw typeDefPayloadError("TypeDef id field is missing.");
}

function toInstanceId(value: unknown): number | undefined {
  if (value instanceof ResourceId) return value.id;
  if (typeof value === "number") return value;
  if (typeof value === "bigint") return Number(value);
  if (value instanceof EpResource) return value.instanceId;

  const maybe = value as
    | { id?: unknown; instanceId?: unknown; instance?: { id?: unknown } }
    | undefined;
  if (!maybe || typeof maybe !== "object") return undefined;
  if (maybe.instanceId != null) return asNumber(maybe.instanceId);
  if (maybe.id != null) return asNumber(maybe.id);
  if (maybe.instance?.id != null) return asNumber(maybe.instance.id);
  return undefined;
}

function nowMs(): number {
  return globalThis.performance?.now() ?? Date.now();
}

function closedError(): AsyncException {
  return new AsyncException(ErrorType.Management, ExceptionCode.HostNotReachable, "Connection closed.");
}

/** The actions of the `Token` request (docs/session-token.md, "Wire"). */
const enum TokenAction {
  Issue = 0,
  Renew = 1,
  Revoke = 2,
}

/** The longest label a node accepts, in UTF-16 code units. */
const MAXIMUM_TOKEN_LABEL_LENGTH = 128;

function tokensNotSupported(): AsyncException {
  return new AsyncException(
    ErrorType.Management,
    ExceptionCode.NotSupported,
    "The node does not list the SessionToken feature.",
  );
}

function malformedTokenReply(reason: string): AsyncException {
  return new AsyncException(
    ErrorType.Management,
    ExceptionCode.ParseError,
    `The reply to Token could not be read: ${reason}`,
  );
}
