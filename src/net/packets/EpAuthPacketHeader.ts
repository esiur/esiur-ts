/**
 * Protocol version a peer states in {@link EpAuthPacketHeader.Version}. Version 2
 * adds tensors and packed float lists (docs/tensor-type.md) and has no fallback
 * encoding, so both ends of a connection must state the same version.
 */
export const EP_PROTOCOL_VERSION = 2;

/** Version of a peer that sends no `Version` header (every release before version 2). */
export const EP_PROTOCOL_VERSION_UNSTATED = 1;

/** Header keys carried in an auth packet's TypedMap (port of C# `EpAuthPacketHeader`). */
export enum EpAuthPacketHeader {
  Version = 0,
  Domain = 1,
  SupportedAuthentications = 2,
  SupportedHashAlgorithms = 3,
  SupportedCiphers = 4,
  SupportedCompression = 5,
  SupportedMultiFactorAuthentications = 6,
  CipherType = 7,
  CipherKey = 8,
  SoftwareIdentity = 9,
  Referrer = 10,
  Time = 11,
  IPAddress = 12,
  Identity = 13,
  AuthenticationProtocol = 14,
  AuthenticationData = 15,
  ErrorMessage = 16,
  /** Fresh public nonce used with the authenticated session key to derive unique per-connection encryption keys. */
  CipherNonce = 17,
  /** Maximum declared TDU payload accepted by this peer. */
  MaximumPacketSize = 18,
  /** Maximum allocation produced by one decoded value at this peer. */
  MaximumAllocationSize = 19,
  /** Maximum number of decoded values in one collection at this peer. */
  MaximumCollectionItems = 20,
  /** Maximum recursive TRU metadata depth accepted by this peer. */
  MaximumTypeMetadataDepth = 21,
  /** Maximum protected encryption-record size accepted by this peer. */
  MaximumEncryptedRecordSize = 22,
  /** What this peer answers or understands: a list of {@link EpFeature} numbers. */
  Features = 23,
}

/**
 * A number a peer lists in {@link EpAuthPacketHeader.Features} for something it answers or
 * understands (docs/protocol-compatibility.md). Numbers are never reused.
 */
export enum EpFeature {
  /** Answers `ReattachResource`. */
  Reattach = 1,
  /** Reads the `Ages` argument of a reattach and answers with `Regions`. */
  ReattachRegions = 2,
  /** Answers `QueryResourceJournal`. */
  Journal = 3,
  /** Answers `KeepAlive`. */
  KeepAlive = 4,
  /**
   * Answers `Token` and accepts the authentication protocol `token-sha3-v1`
   * (docs/session-token.md). Listed only by a node with a token store, which this library is not:
   * it is a client of session tokens and does not list it.
   */
  SessionToken = 5,
}

/** The features this library lists, in the order it sends them. */
export const EP_LOCAL_FEATURES: readonly EpFeature[] = [
  EpFeature.Reattach,
  EpFeature.ReattachRegions,
  EpFeature.Journal,
  EpFeature.KeepAlive,
];

/**
 * The features a peer listed, read from the value of its `Features` header. A list of
 * non-negative integers of any width is taken as it is; an absent header, or a value that is
 * not such a list, is an empty list.
 */
export function readFeatures(value: unknown): ReadonlySet<number> {
  const features = new Set<number>();
  if (!Array.isArray(value)) return features;
  for (const item of value) {
    const number = typeof item === "bigint" ? Number(item) : item;
    if (typeof number !== "number" || !Number.isSafeInteger(number) || number < 0)
      return new Set<number>();
    features.add(number);
  }
  return features;
}
