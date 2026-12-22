/** Parser budgets applied while decoding untrusted Esiur protocol data. */
export class ParserConfiguration {
  static readonly defaultMaximumPacketSize = 8 * 1024 * 1024;
  static readonly defaultMaximumAllocationSize = 4 * 1024 * 1024;
  static readonly defaultMaximumCollectionItems = 65_536;
  static readonly defaultMaximumTypeMetadataDepth = 64;
  static readonly defaultMaximumValueDepth = 128;

  /** Maximum declared TDU payload in bytes. Set to `0` to disable the limit. */
  maximumPacketSize = ParserConfiguration.defaultMaximumPacketSize;

  /** Maximum allocation produced by one decoded value. Set to `0` to disable. */
  maximumAllocationSize = ParserConfiguration.defaultMaximumAllocationSize;

  /** Maximum values decoded into one collection. Set to `0` to disable. */
  maximumCollectionItems = ParserConfiguration.defaultMaximumCollectionItems;

  /** Maximum recursive TRU metadata depth. Set to `0` to disable the limit. */
  maximumTypeMetadataDepth = ParserConfiguration.defaultMaximumTypeMetadataDepth;

  /** Maximum nesting of one decoded value, as in esiur-dotnet. Set to `0` to disable the limit. */
  maximumValueDepth = ParserConfiguration.defaultMaximumValueDepth;
}

/** Limits resources imported from, or attached by, one remote connection. */
export class ResourceAttachmentConfiguration {
  /** Maximum live remote resources tracked by one connection. `0` disables. */
  maximumAttachedResourcesPerConnection = 4_096;

  /** Maximum concurrent resource attachment operations. `0` disables. */
  maximumPendingAttachmentsPerConnection = 128;

  /** Reject a peer that attaches the same resource more than once. */
  rejectDuplicateAttachments = true;
}

/** Network admission controls applied by each EP server. */
export class ConnectionConfiguration {
  /** Maximum concurrent connections admitted by one server. `0` disables. */
  maximumConnections = 1_024;

  /** Maximum concurrent connections from one IP address. `0` disables. */
  maximumConnectionsPerIpAddress = 64;

  /** Maximum connection attempts during one window. `0` disables. */
  maximumConnectionAttempts = 4_096;

  /** Maximum attempts from one IP during one window. `0` disables. */
  maximumConnectionAttemptsPerIpAddress = 120;

  /** Length of the attempt window in milliseconds. `0` disables rate limits. */
  connectionAttemptWindowMs = 60_000;

  /**
   * Maximum calls one connection may have in progress at once, streams included. A call past it
   * is answered `RateLimitExceeded`, so that a peer cannot have a node run, and hold the
   * arguments of, as many calls as it can send. `0` disables.
   */
  maximumCallsPerConnection = 1_024;
}

/** Bounds encrypted transport records before peer-controlled allocation. */
export class EncryptionConfiguration {
  /** Maximum protected record size in bytes. `0` disables. */
  maximumRecordSize = 8 * 1024 * 1024 + 1_024;
}

/** How repeated rate-control denials affect an EP connection. */
export class RateControlConfiguration {
  /** Denials within `denialWindowMs` that block the connection. `0` never blocks one. */
  denialsBeforeConnectionBlock = 5;

  /** Window in which denials are counted, in milliseconds. `0` or less is one minute. */
  denialWindowMs = 60_000;

  /** Delay before a blocked connection is closed, in milliseconds: its last error is sent first. */
  connectionBlockDelayMs = 100;
}

/** Runtime configuration owned by a Warehouse. */
export class WarehouseConfiguration {
  readonly parser = new ParserConfiguration();
  readonly resourceAttachments = new ResourceAttachmentConfiguration();
  readonly connections = new ConnectionConfiguration();
  readonly encryption = new EncryptionConfiguration();
  readonly rateControl = new RateControlConfiguration();

  /**
   * Bytes of the result leases held by every connection bound to this warehouse together
   * (docs/tensor-arguments.md, "Limits and memory bounds"). Default 1 GiB; `0` is no bound.
   */
  maximumLeasedBytes = 1024 * 1024 * 1024;

  /**
   * Bytes of the leased arguments being loaded or held by the calls in progress on every
   * connection bound to this warehouse together (docs/tensor-arguments.md, "Limits and memory
   * bounds"), beside `maximumArgumentLoad` of each connection: a call that alone is above it is
   * answered Management `ParserLimitExceeded` before any read, and one that fits alone but not
   * beside the others waits, first come first served, up to `leaseStallTimeout`. Default 1 GiB;
   * `0` is no bound.
   */
  maximumArgumentLoad = 1024 * 1024 * 1024;
}
