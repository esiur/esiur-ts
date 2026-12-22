/** Sizes and limits of `ppap-mlkem768-v1` (port of C# `PpapProtocol`). */
export const PpapProtocol = {
  Name: "ppap-mlkem768-v1",
  WireVersion: 1,
  PublicKeyLength: 1184,
  PrivateKeyLength: 2400,
  CiphertextLength: 1088,
  KemSecretLength: 32,
  SeedLength: 64,
  HashLength: 32,
  FinishedTagLength: 32,
  IdentityMaskLength: 32,
  RegistrationNonceLength: 32,
  SessionKeyLength: 32,
  DescriptorPlaintextLength: 128,
  DescriptorKeyLength: 32,
  DescriptorNonceLength: 12,
  DescriptorTagLength: 16,
  ProtectedDescriptorLength: 128 + 16,
  MaximumIdentityBytes: 512,
  MaximumDomainBytes: 512,
  MaximumPasswordBytes: 4096,
  MaximumWireMessageBytes: 8192,
} as const;

/** Argon2id parameters, as `PpapKdfProfile` carries them. */
export interface PpapArgon2Options {
  version: number;
  memoryKiB: number;
  iterations: number;
  parallelism: number;
  length: number;
}

/**
 * The primitives PPAP is built from. This package has none of them of its own: ML-KEM-768,
 * Argon2id and AES-GCM are not in the Web Crypto API, or not synchronously. `esiur/ppap` takes
 * them from the `@noble` packages; {@link setPpapCrypto} installs others.
 */
export interface PpapCryptoSuite {
  sha3_256(data: Uint8Array): Uint8Array;
  hmacSha3_256(key: Uint8Array, data: Uint8Array): Uint8Array;
  hkdfSha3_256(input: Uint8Array, salt: Uint8Array, info: Uint8Array, length: number): Uint8Array;
  argon2id(password: Uint8Array, salt: Uint8Array, options: PpapArgon2Options): Uint8Array;
  aes256GcmEncrypt(key: Uint8Array, nonce: Uint8Array, aad: Uint8Array, plaintext: Uint8Array): Uint8Array;
  /** Throws when the tag does not verify. */
  aes256GcmDecrypt(key: Uint8Array, nonce: Uint8Array, aad: Uint8Array, ciphertext: Uint8Array): Uint8Array;
  /** A key pair from a 64-byte seed (`d || z` of FIPS 203); the secret key is the 2400-byte `dk`. */
  mlKem768KeyGen(seed: Uint8Array): { publicKey: Uint8Array; secretKey: Uint8Array };
  mlKem768Encapsulate(publicKey: Uint8Array): { cipherText: Uint8Array; sharedSecret: Uint8Array };
  mlKem768Decapsulate(cipherText: Uint8Array, secretKey: Uint8Array): Uint8Array;
}

let suite: PpapCryptoSuite | undefined;

/**
 * Install the primitives PPAP uses. `esiur/ppap` installs those of the `@noble` packages when it
 * is imported; a host that brings its own calls this afterwards.
 */
export function setPpapCrypto(value: PpapCryptoSuite): void {
  suite = value;
}

function crypto(): PpapCryptoSuite {
  if (!suite) throw new Error("The PPAP primitives are not installed: import PPAP from `esiur/ppap`.");
  return suite;
}

const ascii = (text: string): Uint8Array => Uint8Array.from(text, (c) => c.charCodeAt(0));
const label = (name: string): Uint8Array => ascii(`esiur/ppap-mlkem768-v1/${name}`);

const PasswordSeedLabel = label("password-seed");
const IdentityMaskLabel = label("masked-identity");
const DescriptorSaltLabel = label("descriptor-salt");
const DescriptorKeyLabel = label("descriptor-key");
const DescriptorNonceLabel = label("descriptor-nonce");
const DescriptorAadLabel = label("descriptor-aad");
const InitiatorDescriptorLabel = label("initiator-registration");
const ResponderDescriptorLabel = label("responder-registration");
const TranscriptLabel = label("transcript");
const KeyScheduleLabel = label("key-schedule");
const SessionKeyLabel = label("session-key");
const InitiatorFinishedKeyLabel = label("initiator-finished-key");
const ResponderFinishedKeyLabel = label("responder-finished-key");
const InitiatorFinishedLabel = label("initiator-finished");
const ResponderFinishedLabel = label("responder-finished");
const RotationProofLabel = label("rotation-proof");

/** Which side an identity belongs to (port of C# `PpapIdentityRole`). */
export enum PpapIdentityRole {
  Initiator = 1,
  Responder = 2,
}

// The message types the descriptor protection is bound to; the full list is in PpapWire.
const MessageTypeInitiatorProof = 3;
const MessageTypeResponderProof = 4;

const strictUtf8 = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true });
const utf8 = new TextEncoder();

function hasLoneSurrogate(value: string): boolean {
  for (let i = 0; i < value.length; i++) {
    const c = value.charCodeAt(i);
    if (c >= 0xd800 && c <= 0xdbff) {
      const next = value.charCodeAt(i + 1);
      if (!(next >= 0xdc00 && next <= 0xdfff)) return true;
      i++;
    } else if (c >= 0xdc00 && c <= 0xdfff) return true;
  }
  return false;
}

export function encodeUtf8(value: string | null | undefined, maximumBytes: number, name: string): Uint8Array {
  const text = value ?? "";
  if (hasLoneSurrogate(text)) throw new Error(`${name} contains invalid Unicode.`);
  const encoded = utf8.encode(text);
  if (encoded.length > maximumBytes) throw new Error(`${name}: the UTF-8 value is too long.`);
  return encoded;
}

export function decodeUtf8(value: Uint8Array, maximumBytes: number, name: string): string {
  if (!value || value.length > maximumBytes) throw new Error(`${name}: the UTF-8 value has an invalid length.`);
  try {
    return strictUtf8.decode(value).normalize("NFC");
  } catch {
    throw new Error(`${name} is not valid UTF-8.`);
  }
}

export function normalizeIdentity(identity: string | null | undefined): string {
  if (identity == null || identity.trim() === "") throw new Error("An identity is required.");
  const normalized = identity.normalize("NFC");
  encodeUtf8(normalized, PpapProtocol.MaximumIdentityBytes, "identity");
  return normalized;
}

export function normalizeDomain(domain: string | null | undefined): string {
  const normalized = (domain ?? "").normalize("NFC");
  encodeUtf8(normalized, PpapProtocol.MaximumDomainBytes, "domain");
  return normalized;
}

export function ppapRandomBytes(length: number): Uint8Array {
  if (length <= 0) throw new RangeError("length");
  const random = globalThis.crypto as { getRandomValues?: (target: Uint8Array) => Uint8Array } | undefined;
  if (!random?.getRandomValues) throw new Error("Secure random bytes are unavailable in this environment.");
  return random.getRandomValues(new Uint8Array(length));
}

export function clear(value: Uint8Array | null | undefined): void {
  value?.fill(0);
}

export function concat(...values: Uint8Array[]): Uint8Array {
  let length = 0;
  for (const value of values) length += value.length;
  const out = new Uint8Array(length);
  let offset = 0;
  for (const value of values) {
    out.set(value, offset);
    offset += value.length;
  }
  return out;
}

export function int32(value: number): Uint8Array {
  if (!Number.isInteger(value) || value < 0 || value > 0x7fffffff) throw new RangeError("value");
  return Uint8Array.of(value >>> 24, (value >>> 16) & 0xff, (value >>> 8) & 0xff, value & 0xff);
}

/** Reads a big-endian length at `at.offset` and advances it. */
export function readInt32(input: Uint8Array, at: { offset: number }): number {
  if (!input || at.offset < 0 || input.length - at.offset < 4) throw new Error("Truncated PPAP integer.");
  const o = at.offset;
  if (input[o]! & 0x80) throw new Error("Negative PPAP length.");
  const value = ((input[o]! << 24) | (input[o + 1]! << 16) | (input[o + 2]! << 8) | input[o + 3]!) >>> 0;
  at.offset += 4;
  return value;
}

/** Each value behind its four-byte big-endian length; a missing value is an empty one. */
export function encodeFrames(...values: (Uint8Array | null | undefined)[]): Uint8Array {
  const parts: Uint8Array[] = [];
  for (const value of values) {
    const field = value ?? new Uint8Array(0);
    parts.push(int32(field.length), field);
  }
  return concat(...parts);
}

export function hashFramed(...values: (Uint8Array | null | undefined)[]): Uint8Array {
  const encoded = encodeFrames(...values);
  try {
    return crypto().sha3_256(encoded);
  } finally {
    clear(encoded);
  }
}

export function computeMac(key: Uint8Array, input: Uint8Array): Uint8Array {
  if (!key || key.length === 0) throw new Error("A MAC key is required.");
  return crypto().hmacSha3_256(key, input);
}

function validateKemSecret(value: Uint8Array | null | undefined, name: string): asserts value is Uint8Array {
  if (!value || value.length !== PpapProtocol.KemSecretLength)
    throw new Error(`${name}: the KEM secret has an invalid length.`);
}

export function maskIdentity(domain: string, identity: string, mask: Uint8Array, maskKey: Uint8Array): Uint8Array {
  if (!mask || mask.length !== PpapProtocol.IdentityMaskLength)
    throw new Error("The identity mask has an invalid length.");
  validateKemSecret(maskKey, "maskKey");
  const domainBytes = encodeUtf8(normalizeDomain(domain), PpapProtocol.MaximumDomainBytes, "domain");
  const identityBytes = encodeUtf8(normalizeIdentity(identity), PpapProtocol.MaximumIdentityBytes, "identity");
  const input = encodeFrames(IdentityMaskLabel, domainBytes, identityBytes, mask);
  try {
    return computeMac(maskKey, input);
  } finally {
    clear(input);
  }
}

function deriveDescriptorProtection(
  domain: string,
  role: PpapIdentityRole,
  ephemeralSecret: Uint8Array,
): { key: Uint8Array; nonce: Uint8Array; aad: Uint8Array } {
  let roleLabel: Uint8Array;
  let messageType: number;
  if (role === PpapIdentityRole.Initiator) {
    messageType = MessageTypeResponderProof;
    roleLabel = InitiatorDescriptorLabel;
  } else if (role === PpapIdentityRole.Responder) {
    messageType = MessageTypeInitiatorProof;
    roleLabel = ResponderDescriptorLabel;
  } else throw new RangeError("role");

  const domainBytes = encodeUtf8(normalizeDomain(domain), PpapProtocol.MaximumDomainBytes, "domain");
  const binding = Uint8Array.of(PpapProtocol.WireVersion, role, messageType);
  const salt = hashFramed(DescriptorSaltLabel, roleLabel, domainBytes, binding);
  const c = crypto();
  return {
    key: c.hkdfSha3_256(
      ephemeralSecret,
      salt,
      encodeFrames(DescriptorKeyLabel, roleLabel, domainBytes, binding),
      PpapProtocol.DescriptorKeyLength,
    ),
    nonce: c.hkdfSha3_256(
      ephemeralSecret,
      salt,
      encodeFrames(DescriptorNonceLabel, roleLabel, domainBytes, binding),
      PpapProtocol.DescriptorNonceLength,
    ),
    aad: encodeFrames(DescriptorAadLabel, roleLabel, domainBytes, binding),
  };
}

/**
 * `uint32be length || descriptor || zero padding`, padded to 128 bytes and sealed with
 * AES-256-GCM under a key and a nonce derived from the fresh ephemeral secret. At most one
 * descriptor is sealed for each role under one ephemeral secret.
 */
export function protectRegistrationDescriptor(
  domain: string,
  role: PpapIdentityRole,
  ephemeralSecret: Uint8Array,
  descriptor: Uint8Array,
): Uint8Array {
  validateKemSecret(ephemeralSecret, "ephemeralSecret");
  if (!descriptor || descriptor.length === 0 || descriptor.length > PpapProtocol.DescriptorPlaintextLength - 4)
    throw new Error("The registration descriptor has an invalid length.");

  const plaintext = new Uint8Array(PpapProtocol.DescriptorPlaintextLength);
  plaintext.set(encodeFrames(descriptor));
  const { key, nonce, aad } = deriveDescriptorProtection(domain, role, ephemeralSecret);
  try {
    const output = crypto().aes256GcmEncrypt(key, nonce, aad, plaintext);
    if (output.length !== PpapProtocol.ProtectedDescriptorLength)
      throw new Error("AES-GCM produced an invalid protected descriptor length.");
    return output;
  } finally {
    clear(plaintext);
    clear(key);
    clear(nonce);
  }
}

export function unprotectRegistrationDescriptor(
  domain: string,
  role: PpapIdentityRole,
  ephemeralSecret: Uint8Array,
  protectedDescriptor: Uint8Array,
): Uint8Array {
  validateKemSecret(ephemeralSecret, "ephemeralSecret");
  if (!protectedDescriptor || protectedDescriptor.length !== PpapProtocol.ProtectedDescriptorLength)
    throw new Error("The protected registration descriptor has an invalid length.");

  const { key, nonce, aad } = deriveDescriptorProtection(domain, role, ephemeralSecret);
  let plaintext: Uint8Array | undefined;
  try {
    try {
      plaintext = crypto().aes256GcmDecrypt(key, nonce, aad, protectedDescriptor);
    } catch {
      throw new Error("Protected registration descriptor authentication failed.");
    }
    if (plaintext.length !== PpapProtocol.DescriptorPlaintextLength)
      throw new Error("AES-GCM produced an invalid registration descriptor length.");

    const at = { offset: 0 };
    const length = readInt32(plaintext, at);
    if (length === 0 || length > PpapProtocol.DescriptorPlaintextLength - at.offset)
      throw new Error("The protected registration descriptor is malformed.");
    const descriptor = plaintext.slice(at.offset, at.offset + length);
    for (let i = at.offset + length; i < plaintext.length; i++)
      if (plaintext[i] !== 0) throw new Error("The protected registration descriptor is not canonical.");
    return descriptor;
  } finally {
    clear(plaintext);
    clear(key);
    clear(nonce);
  }
}

/** The ML-KEM private key a password stands for, under a registration's nonce and KDF profile. */
export function derivePasswordPrivateKey(
  domain: string,
  identity: string,
  password: Uint8Array,
  nonce: Uint8Array,
  profile: { version: number; memoryKiB: number; iterations: number; parallelism: number },
): Uint8Array {
  if (!password || password.length === 0 || password.length > PpapProtocol.MaximumPasswordBytes)
    throw new Error("The password has an invalid length.");
  if (!nonce || nonce.length !== PpapProtocol.RegistrationNonceLength)
    throw new Error("The registration nonce has an invalid length.");
  if (!profile) throw new Error("A KDF profile is required.");

  const identityBytes = encodeUtf8(normalizeIdentity(identity), PpapProtocol.MaximumIdentityBytes, "identity");
  const domainBytes = encodeUtf8(normalizeDomain(domain), PpapProtocol.MaximumDomainBytes, "domain");
  const input = encodeFrames(PasswordSeedLabel, domainBytes, identityBytes, password, nonce);
  let seed: Uint8Array | undefined;
  try {
    seed = crypto().argon2id(input, nonce.slice(), {
      version: profile.version,
      memoryKiB: profile.memoryKiB,
      iterations: profile.iterations,
      parallelism: profile.parallelism,
      length: PpapProtocol.SeedLength,
    });
    return crypto().mlKem768KeyGen(seed).secretKey;
  } finally {
    clear(input);
    clear(seed);
  }
}

export function generateKeyPair(): { privateKey: Uint8Array; publicKey: Uint8Array } {
  const seed = ppapRandomBytes(PpapProtocol.SeedLength);
  try {
    const pair = crypto().mlKem768KeyGen(seed);
    return { privateKey: pair.secretKey, publicKey: pair.publicKey };
  } finally {
    clear(seed);
  }
}

export function validatePrivateKey(privateKey: Uint8Array | null | undefined): asserts privateKey is Uint8Array {
  if (!privateKey || privateKey.length !== PpapProtocol.PrivateKeyLength)
    throw new Error("The ML-KEM-768 private key has an invalid length.");
}

export function validatePublicKey(publicKey: Uint8Array | null | undefined): asserts publicKey is Uint8Array {
  if (!publicKey || publicKey.length !== PpapProtocol.PublicKeyLength)
    throw new Error("The ML-KEM-768 public key has an invalid length.");
}

// dk = dk_pke (1152) || ek (1184) || H(ek) (32) || z (32), FIPS 203.
const PublicKeyOffsetInPrivateKey = 1152;

export function getPublicKey(privateKey: Uint8Array): Uint8Array {
  validatePrivateKey(privateKey);
  return privateKey.slice(PublicKeyOffsetInPrivateKey, PublicKeyOffsetInPrivateKey + PpapProtocol.PublicKeyLength);
}

export function encapsulate(publicKey: Uint8Array): { ciphertext: Uint8Array; secret: Uint8Array } {
  validatePublicKey(publicKey);
  const result = crypto().mlKem768Encapsulate(publicKey);
  return { ciphertext: result.cipherText, secret: result.sharedSecret };
}

export function decapsulate(privateKey: Uint8Array, ciphertext: Uint8Array): Uint8Array {
  validatePrivateKey(privateKey);
  if (!ciphertext || ciphertext.length !== PpapProtocol.CiphertextLength)
    throw new Error("The ML-KEM-768 ciphertext has an invalid length.");
  return crypto().mlKem768Decapsulate(ciphertext, privateKey);
}

export function computeTranscriptHash(messages: readonly Uint8Array[], authenticationContext: Uint8Array): Uint8Array {
  return hashFramed(TranscriptLabel, authenticationContext ?? new Uint8Array(0), ...messages);
}

export function deriveHandshakeKeys(
  ephemeralSecret: Uint8Array,
  initiatorIdentitySecret: Uint8Array | null,
  responderIdentitySecret: Uint8Array | null,
  transcriptHash: Uint8Array,
  authenticationContext: Uint8Array,
): { sessionKey: Uint8Array; initiatorFinishedKey: Uint8Array; responderFinishedKey: Uint8Array } {
  validateKemSecret(ephemeralSecret, "ephemeralSecret");
  if (initiatorIdentitySecret) validateKemSecret(initiatorIdentitySecret, "initiatorIdentitySecret");
  if (responderIdentitySecret) validateKemSecret(responderIdentitySecret, "responderIdentitySecret");
  if (!transcriptHash || transcriptHash.length !== PpapProtocol.HashLength)
    throw new Error("The transcript hash has an invalid length.");

  const input = encodeFrames(KeyScheduleLabel, ephemeralSecret, initiatorIdentitySecret, responderIdentitySecret);
  const c = crypto();
  try {
    return {
      sessionKey: c.hkdfSha3_256(
        input,
        transcriptHash,
        encodeFrames(SessionKeyLabel, authenticationContext),
        PpapProtocol.SessionKeyLength,
      ),
      initiatorFinishedKey: c.hkdfSha3_256(
        input,
        transcriptHash,
        encodeFrames(InitiatorFinishedKeyLabel, authenticationContext),
        PpapProtocol.HashLength,
      ),
      responderFinishedKey: c.hkdfSha3_256(
        input,
        transcriptHash,
        encodeFrames(ResponderFinishedKeyLabel, authenticationContext),
        PpapProtocol.HashLength,
      ),
    };
  } finally {
    clear(input);
  }
}

export function computeFinished(initiator: boolean, finishedKey: Uint8Array, transcriptHash: Uint8Array): Uint8Array {
  if (!finishedKey || finishedKey.length !== PpapProtocol.HashLength)
    throw new Error("The Finished key has an invalid length.");
  if (!transcriptHash || transcriptHash.length !== PpapProtocol.HashLength)
    throw new Error("The transcript hash has an invalid length.");
  return computeMac(finishedKey, encodeFrames(initiator ? InitiatorFinishedLabel : ResponderFinishedLabel, transcriptHash));
}

export function computeRotationProof(
  challengeSecret: Uint8Array,
  sessionKey: Uint8Array,
  offer: Uint8Array,
  challenge: Uint8Array,
): Uint8Array {
  validateKemSecret(challengeSecret, "challengeSecret");
  if (!sessionKey || sessionKey.length !== PpapProtocol.SessionKeyLength)
    throw new Error("The session key has an invalid length.");
  const context = hashFramed(RotationProofLabel, sessionKey, offer, challenge);
  try {
    return computeMac(challengeSecret, context);
  } finally {
    clear(context);
  }
}

export function fixedTimeEquals(left: Uint8Array | null | undefined, right: Uint8Array | null | undefined): boolean {
  if (!left || !right || left.length !== right.length) return false;
  let difference = 0;
  for (let i = 0; i < left.length; i++) difference |= left[i]! ^ right[i]!;
  return difference === 0;
}
