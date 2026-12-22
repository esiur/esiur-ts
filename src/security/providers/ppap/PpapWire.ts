import { AuthenticationMode } from "esiur";
import {
  PpapIdentityRole,
  PpapProtocol,
  clear,
  concat,
  decodeUtf8,
  encodeFrames,
  encodeUtf8,
  int32,
  normalizeDomain,
  normalizeIdentity,
  protectRegistrationDescriptor,
  readInt32,
  unprotectRegistrationDescriptor,
  validatePublicKey,
} from "./PpapCrypto.js";
import { PpapIdentityKind, PpapKdfProfile, isPpapIdentityKind, type PpapRegistrationRecord } from "./PpapModels.js";

/**
 * Message codes of the `ppap-mlkem768-v1` authentication and rotation exchanges. A payload is
 * a canonical byte array, the same from every runtime.
 */
export enum PpapMessageType {
  ClientHello = 1,
  ServerHello = 2,
  InitiatorProof = 3,
  ResponderProof = 4,
  InitiatorFinished = 5,

  RotationStart = 16,
  RotationOffer = 17,
  RotationChallenge = 18,
  RotationProof = 19,
  RotationCommit = 20,
  RotationCommitAck = 21,
  RotationDone = 22,
}

/** What a registration tells the identity it belongs to, so that it can derive its key. */
export class PpapRegistrationDescriptor {
  readonly nonce: Uint8Array;

  constructor(
    readonly kind: PpapIdentityKind,
    readonly version: number,
    nonce: Uint8Array | null,
    readonly kdfProfile: PpapKdfProfile | null,
  ) {
    if (!Number.isSafeInteger(version) || version < 1) throw new Error("Invalid registration version.");
    if (kind === PpapIdentityKind.PasswordDerived) {
      if (!nonce || nonce.length !== PpapProtocol.RegistrationNonceLength || !kdfProfile)
        throw new Error("Invalid password registration descriptor.");
      this.nonce = nonce.slice();
    } else if (kind === PpapIdentityKind.StaticMlKem) {
      if ((nonce && nonce.length !== 0) || kdfProfile) throw new Error("Invalid static-key registration descriptor.");
      this.nonce = new Uint8Array(0);
    } else throw new Error("Unknown PPAP identity kind.");
  }

  static fromRecord(record: PpapRegistrationRecord): PpapRegistrationDescriptor {
    return new PpapRegistrationDescriptor(record.kind, record.version, record.nonce, record.kdfProfile);
  }
}

export interface ClientHello {
  mode: AuthenticationMode;
  domain: string;
  ephemeralKey: Uint8Array;
  initiatorMask: Uint8Array;
}

export interface ServerHello {
  ephemeralCiphertext: Uint8Array;
  responderMask: Uint8Array;
  maskedResponderIdentity: Uint8Array;
}

export interface InitiatorProof {
  maskedInitiatorIdentity: Uint8Array;
  responderCiphertext: Uint8Array;
  responderRegistration: PpapRegistrationDescriptor | null;
}

export interface ResponderProof {
  initiatorCiphertext: Uint8Array;
  initiatorRegistration: PpapRegistrationDescriptor | null;
  finished: Uint8Array;
  transcriptCore: Uint8Array;
}

export interface RotationOffer {
  role: PpapIdentityRole;
  identity: string;
  expectedVersion: number;
  nonce: Uint8Array;
  encapsulationKey: Uint8Array;
  kdfProfile: PpapKdfProfile;
}

const Magic = Uint8Array.of(0x50, 0x50, 0x41, 0x50); // "PPAP"
const empty = new Uint8Array(0);
type Cursor = { offset: number };

function field(value: Uint8Array | null | undefined): Uint8Array {
  const bytes = value ?? empty;
  return concat(int32(bytes.length), bytes);
}

function readField(input: Uint8Array, at: Cursor, maximumLength: number): Uint8Array {
  const length = readInt32(input, at);
  if (length > maximumLength || input.length - at.offset < length) throw new Error("Invalid PPAP field length.");
  const value = input.slice(at.offset, at.offset + length);
  at.offset += length;
  return value;
}

// Versions are 64-bit on the wire. Here they are numbers, so one above 2^53 - 1 is refused.
function int64(value: number): Uint8Array {
  if (!Number.isSafeInteger(value) || value < 0) throw new RangeError("value");
  const out = new Uint8Array(8);
  new DataView(out.buffer).setBigUint64(0, BigInt(value));
  return out;
}

function readInt64(input: Uint8Array, at: Cursor): number {
  if (input.length - at.offset < 8) throw new Error("Truncated PPAP integer.");
  const value = new DataView(input.buffer, input.byteOffset + at.offset, 8).getBigInt64(0);
  at.offset += 8;
  if (value < 0n) throw new Error("Negative PPAP integer.");
  if (value > BigInt(Number.MAX_SAFE_INTEGER)) throw new Error("The PPAP integer is too large.");
  return Number(value);
}

function encode(type: PpapMessageType, ...payload: Uint8Array[]): Uint8Array {
  const body = concat(...payload);
  if (body.length > PpapProtocol.MaximumWireMessageBytes - 10) throw new Error("PPAP payload is too large.");
  return concat(Magic, Uint8Array.of(PpapProtocol.WireVersion, type), int32(body.length), body);
}

function requireWireBytes(data: unknown): Uint8Array {
  if (!(data instanceof Uint8Array)) throw new Error("PPAP authentication data must be a byte array.");
  return data;
}

function decodeEnvelope(data: unknown, expectedType: PpapMessageType): Uint8Array {
  const input = requireWireBytes(data);
  if (input.length < 10 || input.length > PpapProtocol.MaximumWireMessageBytes)
    throw new Error("Invalid PPAP message length.");
  for (let i = 0; i < Magic.length; i++) if (input[i] !== Magic[i]) throw new Error("Invalid PPAP message magic.");
  if (input[4] !== PpapProtocol.WireVersion) throw new Error("Unsupported PPAP wire version.");
  if (input[5] !== expectedType) throw new Error("Unexpected PPAP message type.");
  const at = { offset: 6 };
  const length = readInt32(input, at);
  if (length !== input.length - at.offset) throw new Error("Invalid PPAP payload length.");
  return input.slice(at.offset);
}

function validateMode(mode: AuthenticationMode): void {
  if (
    mode !== AuthenticationMode.InitializerIdentity &&
    mode !== AuthenticationMode.ResponderIdentity &&
    mode !== AuthenticationMode.DualIdentity
  )
    throw new Error("Unsupported PPAP authentication mode.");
}

function validateExact(value: Uint8Array | null | undefined, length: number, name: string): void {
  if (!value || value.length !== length) throw new Error(`${name} has an invalid length.`);
}

function validateOptional(value: Uint8Array | null | undefined, length: number, name: string): void {
  if (value && value.length !== 0 && value.length !== length) throw new Error(`${name} has an invalid length.`);
}

function validatePresence(value: Uint8Array, required: boolean, length: number, name: string): void {
  if (required) validateExact(value, length, name);
  else if (value.length !== 0) throw new Error(`${name} must be absent.`);
}

function requireEnd(input: Uint8Array, at: Cursor): void {
  if (at.offset !== input.length) throw new Error("Trailing PPAP message data.");
}

function validateRole(role: number): PpapIdentityRole {
  if (role !== PpapIdentityRole.Initiator && role !== PpapIdentityRole.Responder)
    throw new Error("Invalid PPAP identity role.");
  return role;
}

function readRole(payload: Uint8Array, at: Cursor): PpapIdentityRole {
  if (at.offset >= payload.length) throw new Error("Missing PPAP identity role.");
  return validateRole(payload[at.offset++]!);
}

function encodeDescriptor(descriptor: PpapRegistrationDescriptor | null): Uint8Array {
  if (!descriptor) return empty;
  const parts = [Uint8Array.of(descriptor.kind), int64(descriptor.version), field(descriptor.nonce)];
  if (descriptor.kind === PpapIdentityKind.PasswordDerived) {
    const profile = descriptor.kdfProfile!;
    parts.push(
      Uint8Array.of(1),
      int32(profile.version),
      int32(profile.memoryKiB),
      int32(profile.iterations),
      int32(profile.parallelism),
    );
  } else parts.push(Uint8Array.of(0));
  return concat(...parts);
}

function decodeDescriptor(input: Uint8Array): PpapRegistrationDescriptor {
  if (!input || input.length < 10 || input.length > 128) throw new Error("Invalid registration descriptor.");
  const at = { offset: 0 };
  const kind = input[at.offset++]!;
  const version = readInt64(input, at);
  const nonce = readField(input, at, PpapProtocol.RegistrationNonceLength);
  if (at.offset >= input.length) throw new Error("Truncated registration descriptor.");
  const hasProfile = input[at.offset++]!;
  let profile: PpapKdfProfile | null = null;
  if (hasProfile === 1) {
    const profileVersion = readInt32(input, at);
    const memory = readInt32(input, at);
    const iterations = readInt32(input, at);
    const parallelism = readInt32(input, at);
    profile = new PpapKdfProfile(profileVersion, memory, iterations, parallelism);
  } else if (hasProfile !== 0) throw new Error("Invalid KDF profile marker.");
  requireEnd(input, at);
  if (!isPpapIdentityKind(kind)) throw new Error("Unknown PPAP identity kind.");
  return new PpapRegistrationDescriptor(kind, version, nonce, profile);
}

function protectDescriptor(
  descriptor: PpapRegistrationDescriptor | null,
  role: PpapIdentityRole,
  domain: string,
  ephemeralSecret: Uint8Array,
): Uint8Array {
  const plaintext = encodeDescriptor(descriptor);
  if (plaintext.length === 0) return plaintext;
  try {
    return protectRegistrationDescriptor(domain, role, ephemeralSecret, plaintext);
  } finally {
    clear(plaintext);
  }
}

function unprotectDescriptor(
  descriptor: Uint8Array,
  role: PpapIdentityRole,
  domain: string,
  ephemeralSecret: Uint8Array,
): PpapRegistrationDescriptor {
  const plaintext = unprotectRegistrationDescriptor(domain, role, ephemeralSecret, descriptor);
  try {
    return decodeDescriptor(plaintext);
  } finally {
    clear(plaintext);
  }
}

export function encodeClientHello(
  mode: AuthenticationMode,
  domain: string,
  ephemeralKey: Uint8Array,
  initiatorMask: Uint8Array,
): Uint8Array {
  validateMode(mode);
  validatePublicKey(ephemeralKey);
  validateExact(initiatorMask, PpapProtocol.IdentityMaskLength, "initiatorMask");
  const domainBytes = encodeUtf8(normalizeDomain(domain), PpapProtocol.MaximumDomainBytes, "domain");
  return encode(
    PpapMessageType.ClientHello,
    Uint8Array.of(mode),
    field(domainBytes),
    field(ephemeralKey),
    field(initiatorMask),
  );
}

export function decodeClientHello(data: unknown): ClientHello {
  const payload = decodeEnvelope(data, PpapMessageType.ClientHello);
  if (payload.length === 0) throw new Error("Missing authentication mode.");
  const at = { offset: 0 };
  const mode = payload[at.offset++]! as AuthenticationMode;
  validateMode(mode);
  const domainBytes = readField(payload, at, PpapProtocol.MaximumDomainBytes);
  const key = readField(payload, at, PpapProtocol.PublicKeyLength);
  const mask = readField(payload, at, PpapProtocol.IdentityMaskLength);
  requireEnd(payload, at);
  validatePublicKey(key);
  validateExact(mask, PpapProtocol.IdentityMaskLength, "mask");
  const domain = normalizeDomain(decodeUtf8(domainBytes, PpapProtocol.MaximumDomainBytes, "domain"));
  return { mode, domain, ephemeralKey: key, initiatorMask: mask };
}

export function encodeServerHello(
  ephemeralCiphertext: Uint8Array,
  responderMask: Uint8Array,
  maskedResponderIdentity: Uint8Array | null,
): Uint8Array {
  validateExact(ephemeralCiphertext, PpapProtocol.CiphertextLength, "ephemeralCiphertext");
  validateExact(responderMask, PpapProtocol.IdentityMaskLength, "responderMask");
  validateOptional(maskedResponderIdentity, PpapProtocol.HashLength, "maskedResponderIdentity");
  return encode(
    PpapMessageType.ServerHello,
    field(ephemeralCiphertext),
    field(responderMask),
    field(maskedResponderIdentity),
  );
}

export function decodeServerHello(data: unknown, responderAuthenticated: boolean): ServerHello {
  const payload = decodeEnvelope(data, PpapMessageType.ServerHello);
  const at = { offset: 0 };
  const ciphertext = readField(payload, at, PpapProtocol.CiphertextLength);
  const mask = readField(payload, at, PpapProtocol.IdentityMaskLength);
  const maskedIdentity = readField(payload, at, PpapProtocol.HashLength);
  requireEnd(payload, at);
  validateExact(ciphertext, PpapProtocol.CiphertextLength, "ciphertext");
  validateExact(mask, PpapProtocol.IdentityMaskLength, "mask");
  validatePresence(maskedIdentity, responderAuthenticated, PpapProtocol.HashLength, "maskedIdentity");
  return { ephemeralCiphertext: ciphertext, responderMask: mask, maskedResponderIdentity: maskedIdentity };
}

export function encodeInitiatorProof(
  maskedInitiatorIdentity: Uint8Array | null,
  responderCiphertext: Uint8Array | null,
  responderRegistration: PpapRegistrationDescriptor | null,
  domain: string,
  ephemeralSecret: Uint8Array,
): Uint8Array {
  validateOptional(maskedInitiatorIdentity, PpapProtocol.HashLength, "maskedInitiatorIdentity");
  validateOptional(responderCiphertext, PpapProtocol.CiphertextLength, "responderCiphertext");
  const descriptor = protectDescriptor(responderRegistration, PpapIdentityRole.Responder, domain, ephemeralSecret);
  return encode(
    PpapMessageType.InitiatorProof,
    field(maskedInitiatorIdentity),
    field(responderCiphertext),
    field(descriptor),
  );
}

export function decodeInitiatorProof(
  data: unknown,
  initiatorAuthenticated: boolean,
  responderAuthenticated: boolean,
  domain: string,
  ephemeralSecret: Uint8Array,
): InitiatorProof {
  const payload = decodeEnvelope(data, PpapMessageType.InitiatorProof);
  const at = { offset: 0 };
  const maskedIdentity = readField(payload, at, PpapProtocol.HashLength);
  const ciphertext = readField(payload, at, PpapProtocol.CiphertextLength);
  const descriptorBytes = readField(payload, at, PpapProtocol.ProtectedDescriptorLength);
  requireEnd(payload, at);
  validatePresence(maskedIdentity, initiatorAuthenticated, PpapProtocol.HashLength, "maskedIdentity");
  validatePresence(ciphertext, responderAuthenticated, PpapProtocol.CiphertextLength, "ciphertext");
  validatePresence(
    descriptorBytes,
    responderAuthenticated,
    PpapProtocol.ProtectedDescriptorLength,
    "descriptorBytes",
  );
  return {
    maskedInitiatorIdentity: maskedIdentity,
    responderCiphertext: ciphertext,
    responderRegistration: responderAuthenticated
      ? unprotectDescriptor(descriptorBytes, PpapIdentityRole.Responder, domain, ephemeralSecret)
      : null,
  };
}

function encodeResponderProofCoreProtected(
  initiatorCiphertext: Uint8Array | null,
  protectedInitiatorDescriptor: Uint8Array | null,
): Uint8Array {
  validateOptional(initiatorCiphertext, PpapProtocol.CiphertextLength, "initiatorCiphertext");
  validateOptional(
    protectedInitiatorDescriptor,
    PpapProtocol.ProtectedDescriptorLength,
    "protectedInitiatorDescriptor",
  );
  return encode(PpapMessageType.ResponderProof, field(initiatorCiphertext), field(protectedInitiatorDescriptor));
}

/** The part of ResponderProof that the transcript covers: everything but its Finished. */
export function encodeResponderProofCore(
  initiatorCiphertext: Uint8Array | null,
  initiatorRegistration: PpapRegistrationDescriptor | null,
  domain: string,
  ephemeralSecret: Uint8Array,
): { core: Uint8Array; protectedDescriptor: Uint8Array } {
  validateOptional(initiatorCiphertext, PpapProtocol.CiphertextLength, "initiatorCiphertext");
  const protectedDescriptor = protectDescriptor(
    initiatorRegistration,
    PpapIdentityRole.Initiator,
    domain,
    ephemeralSecret,
  );
  return { core: encodeResponderProofCoreProtected(initiatorCiphertext, protectedDescriptor), protectedDescriptor };
}

export function encodeResponderProof(
  initiatorCiphertext: Uint8Array | null,
  protectedInitiatorDescriptor: Uint8Array | null,
  finished: Uint8Array,
): Uint8Array {
  validateOptional(initiatorCiphertext, PpapProtocol.CiphertextLength, "initiatorCiphertext");
  validateOptional(
    protectedInitiatorDescriptor,
    PpapProtocol.ProtectedDescriptorLength,
    "protectedInitiatorDescriptor",
  );
  validateExact(finished, PpapProtocol.FinishedTagLength, "finished");
  return encode(
    PpapMessageType.ResponderProof,
    field(initiatorCiphertext),
    field(protectedInitiatorDescriptor),
    field(finished),
  );
}

export function decodeResponderProof(
  data: unknown,
  initiatorAuthenticated: boolean,
  domain: string,
  ephemeralSecret: Uint8Array,
): ResponderProof {
  const payload = decodeEnvelope(data, PpapMessageType.ResponderProof);
  const at = { offset: 0 };
  const ciphertext = readField(payload, at, PpapProtocol.CiphertextLength);
  const descriptorBytes = readField(payload, at, PpapProtocol.ProtectedDescriptorLength);
  const finished = readField(payload, at, PpapProtocol.FinishedTagLength);
  requireEnd(payload, at);
  validatePresence(ciphertext, initiatorAuthenticated, PpapProtocol.CiphertextLength, "ciphertext");
  validatePresence(
    descriptorBytes,
    initiatorAuthenticated,
    PpapProtocol.ProtectedDescriptorLength,
    "descriptorBytes",
  );
  validateExact(finished, PpapProtocol.FinishedTagLength, "finished");
  return {
    initiatorCiphertext: ciphertext,
    initiatorRegistration: initiatorAuthenticated
      ? unprotectDescriptor(descriptorBytes, PpapIdentityRole.Initiator, domain, ephemeralSecret)
      : null,
    finished,
    transcriptCore: encodeResponderProofCoreProtected(ciphertext, descriptorBytes),
  };
}

export function encodeInitiatorFinished(finished: Uint8Array): Uint8Array {
  validateExact(finished, PpapProtocol.FinishedTagLength, "finished");
  return encode(PpapMessageType.InitiatorFinished, field(finished));
}

export function decodeInitiatorFinished(data: unknown): Uint8Array {
  const payload = decodeEnvelope(data, PpapMessageType.InitiatorFinished);
  const at = { offset: 0 };
  const finished = readField(payload, at, PpapProtocol.FinishedTagLength);
  requireEnd(payload, at);
  validateExact(finished, PpapProtocol.FinishedTagLength, "finished");
  return finished;
}

/** What both sides agreed on, bound into the transcript hash and the key schedule. */
export function encodeAuthenticationContext(
  mode: AuthenticationMode,
  domain: string,
  initiatorIdentity: string | null,
  initiatorKind: PpapIdentityKind | null,
  responderIdentity: string | null,
  responderKind: PpapIdentityKind | null,
): Uint8Array {
  validateMode(mode);
  const needsInitiator = mode === AuthenticationMode.InitializerIdentity || mode === AuthenticationMode.DualIdentity;
  const needsResponder = mode === AuthenticationMode.ResponderIdentity || mode === AuthenticationMode.DualIdentity;
  if (
    needsInitiator !== (initiatorKind != null) ||
    needsInitiator !== (initiatorIdentity != null) ||
    needsResponder !== (responderKind != null) ||
    needsResponder !== (responderIdentity != null)
  )
    throw new Error("The PPAP authentication context is incomplete.");
  if (initiatorKind != null && !isPpapIdentityKind(initiatorKind)) throw new Error("Invalid initiator identity kind.");
  if (responderKind != null && !isPpapIdentityKind(responderKind)) throw new Error("Invalid responder identity kind.");

  const identityBytes = (identity: string | null, name: string): Uint8Array =>
    encodeUtf8(identity == null ? "" : normalizeIdentity(identity), PpapProtocol.MaximumIdentityBytes, name);
  return encodeFrames(
    Uint8Array.from(PpapProtocol.Name, (c) => c.charCodeAt(0)),
    Uint8Array.of(mode),
    encodeUtf8(normalizeDomain(domain), PpapProtocol.MaximumDomainBytes, "domain"),
    identityBytes(initiatorIdentity, "initiatorIdentity"),
    identityBytes(responderIdentity, "responderIdentity"),
    Uint8Array.of(initiatorKind ?? 0, responderKind ?? 0),
  );
}

// Rotation

export function encodeRotationStart(role: PpapIdentityRole): Uint8Array {
  return encode(PpapMessageType.RotationStart, Uint8Array.of(validateRole(role)));
}

export function decodeRotationStart(data: unknown): PpapIdentityRole {
  const payload = decodeEnvelope(data, PpapMessageType.RotationStart);
  const at = { offset: 0 };
  const role = readRole(payload, at);
  requireEnd(payload, at);
  return role;
}

export function encodeRotationOffer(
  role: PpapIdentityRole,
  identity: string,
  expectedVersion: number,
  nonce: Uint8Array,
  encapsulationKey: Uint8Array,
  kdfProfile: PpapKdfProfile,
): Uint8Array {
  validateRole(role);
  if (!Number.isSafeInteger(expectedVersion) || expectedVersion < 1 || expectedVersion >= Number.MAX_SAFE_INTEGER)
    throw new Error("Invalid rotation version.");
  validateExact(nonce, PpapProtocol.RegistrationNonceLength, "nonce");
  validatePublicKey(encapsulationKey);
  if (!kdfProfile) throw new Error("A KDF profile is required.");
  const identityBytes = encodeUtf8(normalizeIdentity(identity), PpapProtocol.MaximumIdentityBytes, "identity");
  const descriptor = encodeDescriptor(
    new PpapRegistrationDescriptor(PpapIdentityKind.PasswordDerived, expectedVersion + 1, nonce, kdfProfile),
  );
  return encode(
    PpapMessageType.RotationOffer,
    Uint8Array.of(role),
    field(identityBytes),
    int64(expectedVersion),
    field(encapsulationKey),
    field(descriptor),
  );
}

export function decodeRotationOffer(data: unknown): RotationOffer {
  const payload = decodeEnvelope(data, PpapMessageType.RotationOffer);
  const at = { offset: 0 };
  const role = readRole(payload, at);
  const identityBytes = readField(payload, at, PpapProtocol.MaximumIdentityBytes);
  const expectedVersion = readInt64(payload, at);
  const key = readField(payload, at, PpapProtocol.PublicKeyLength);
  const descriptorBytes = readField(payload, at, 128);
  requireEnd(payload, at);
  if (expectedVersion < 1 || expectedVersion >= Number.MAX_SAFE_INTEGER) throw new Error("Invalid rotation version.");
  validatePublicKey(key);
  const identity = normalizeIdentity(decodeUtf8(identityBytes, PpapProtocol.MaximumIdentityBytes, "identity"));
  const descriptor = decodeDescriptor(descriptorBytes);
  if (descriptor.kind !== PpapIdentityKind.PasswordDerived || descriptor.version !== expectedVersion + 1)
    throw new Error("Invalid rotated registration descriptor.");
  return {
    role,
    identity,
    expectedVersion,
    nonce: descriptor.nonce,
    encapsulationKey: key,
    kdfProfile: descriptor.kdfProfile!,
  };
}

export function encodeRotationChallenge(role: PpapIdentityRole, ciphertext: Uint8Array): Uint8Array {
  validateRole(role);
  validateExact(ciphertext, PpapProtocol.CiphertextLength, "ciphertext");
  return encode(PpapMessageType.RotationChallenge, Uint8Array.of(role), field(ciphertext));
}

export function decodeRotationChallenge(data: unknown): { role: PpapIdentityRole; ciphertext: Uint8Array } {
  const payload = decodeEnvelope(data, PpapMessageType.RotationChallenge);
  const at = { offset: 0 };
  const role = readRole(payload, at);
  const ciphertext = readField(payload, at, PpapProtocol.CiphertextLength);
  requireEnd(payload, at);
  validateExact(ciphertext, PpapProtocol.CiphertextLength, "ciphertext");
  return { role, ciphertext };
}

export function encodeRotationProof(role: PpapIdentityRole, proof: Uint8Array): Uint8Array {
  validateRole(role);
  validateExact(proof, PpapProtocol.HashLength, "proof");
  return encode(PpapMessageType.RotationProof, Uint8Array.of(role), field(proof));
}

export function decodeRotationProof(data: unknown): { role: PpapIdentityRole; proof: Uint8Array } {
  const payload = decodeEnvelope(data, PpapMessageType.RotationProof);
  const at = { offset: 0 };
  const role = readRole(payload, at);
  const proof = readField(payload, at, PpapProtocol.HashLength);
  requireEnd(payload, at);
  validateExact(proof, PpapProtocol.HashLength, "proof");
  return { role, proof };
}

function encodeRoleVersion(type: PpapMessageType, role: PpapIdentityRole, version: number): Uint8Array {
  validateRole(role);
  if (version < 2) throw new Error("Invalid committed registration version.");
  return encode(type, Uint8Array.of(role), int64(version));
}

function decodeRoleVersion(data: unknown, type: PpapMessageType, expectedRole: PpapIdentityRole): number {
  const payload = decodeEnvelope(data, type);
  const at = { offset: 0 };
  const role = readRole(payload, at);
  const version = readInt64(payload, at);
  requireEnd(payload, at);
  if (role !== expectedRole || version < 2) throw new Error("Unexpected rotation commit.");
  return version;
}

export const encodeRotationCommit = (role: PpapIdentityRole, version: number): Uint8Array =>
  encodeRoleVersion(PpapMessageType.RotationCommit, role, version);

export const decodeRotationCommit = (data: unknown, expectedRole: PpapIdentityRole): number =>
  decodeRoleVersion(data, PpapMessageType.RotationCommit, expectedRole);

export const encodeRotationCommitAck = (role: PpapIdentityRole, version: number): Uint8Array =>
  encodeRoleVersion(PpapMessageType.RotationCommitAck, role, version);

export const decodeRotationCommitAck = (data: unknown, expectedRole: PpapIdentityRole): number =>
  decodeRoleVersion(data, PpapMessageType.RotationCommitAck, expectedRole);

export const encodeRotationDone = (): Uint8Array => encode(PpapMessageType.RotationDone);

export function decodeRotationDone(data: unknown): void {
  const payload = decodeEnvelope(data, PpapMessageType.RotationDone);
  requireEnd(payload, { offset: 0 });
}

export function peekMessageType(data: unknown): PpapMessageType {
  const input = requireWireBytes(data);
  if (input.length < 10) throw new Error("Invalid PPAP message length.");
  return input[5]! as PpapMessageType;
}
