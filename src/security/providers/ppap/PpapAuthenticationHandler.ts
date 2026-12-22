import {
  AuthenticationDirection,
  AuthenticationKeyRotationRuling,
  AuthenticationMode,
  AuthenticationResult,
  AuthenticationRuling,
  type AuthenticationContext,
  type AuthenticationKeyRotationResult,
  type IAuthenticationKeyRotationHandler,
} from "esiur";
import type { PpapAuthenticationProvider } from "./PpapAuthenticationProvider.js";
import {
  PpapIdentityRole,
  PpapProtocol,
  clear,
  computeFinished,
  computeRotationProof,
  computeTranscriptHash,
  decapsulate,
  deriveHandshakeKeys,
  encapsulate,
  fixedTimeEquals,
  generateKeyPair,
  getPublicKey,
  maskIdentity,
  normalizeDomain,
  normalizeIdentity,
  ppapRandomBytes,
} from "./PpapCrypto.js";
import { PpapIdentityKind, PpapRegistrationRecord, type PpapLocalIdentity } from "./PpapModels.js";
import * as wire from "./PpapWire.js";
import { PpapMessageType, PpapRegistrationDescriptor } from "./PpapWire.js";

enum HandshakeState {
  InitiatorStart,
  InitiatorAwaitServerHello,
  InitiatorAwaitResponderProof,
  ResponderAwaitClientHello,
  ResponderAwaitInitiatorProof,
  ResponderAwaitInitiatorFinished,
  Complete,
  Failed,
  Disposed,
}

enum RotationState {
  NotStarted,
  SubjectAwaitChallenge,
  SubjectAwaitCommit,
  VerifierAwaitProof,
  ResponderAwaitNext,
  InitiatorAwaitResponderOffer,
  InitiatorAwaitResponderCommitAck,
  ResponderAwaitDone,
  InitiatorDoneSent,
  Complete,
  Failed,
}

function requireBytes(data: unknown): Uint8Array {
  if (!(data instanceof Uint8Array)) throw new Error("PPAP data must be a byte array.");
  return data;
}

const rotationInProgress = (data: Uint8Array): AuthenticationKeyRotationResult => ({
  ruling: AuthenticationKeyRotationRuling.InProgress,
  data,
});
const rotationSucceeded = (data: Uint8Array | null): AuthenticationKeyRotationResult => ({
  ruling: AuthenticationKeyRotationRuling.Succeeded,
  data,
});

/**
 * The PPAP ML-KEM state of one connection (port of C# `PpapAuthenticationHandler`). An
 * instance serves one handshake.
 */
export class PpapAuthenticationHandler implements IAuthenticationKeyRotationHandler {
  readonly protocol = PpapProtocol.Name;

  private readonly localIdentity: PpapLocalIdentity | null;
  private readonly direction: AuthenticationDirection;
  private readonly mode: AuthenticationMode;
  private readonly domain: string;
  private readonly expectedInitiatorIdentity: string | null;
  private readonly expectedResponderIdentity: string | null;
  private readonly authenticateInitiator: boolean;
  private readonly authenticateResponder: boolean;
  private transcript: Uint8Array[] = [];

  private state: HandshakeState;
  private initiatorIdentity: string | null = null;
  private responderIdentity: string | null = null;
  private initiatorRegistration: PpapRegistrationRecord | null = null;
  private responderRegistration: PpapRegistrationRecord | null = null;
  private initiatorMask: Uint8Array | null = null;
  private responderMask: Uint8Array | null = null;
  private ephemeralPrivateKey: Uint8Array | null = null;
  private ephemeralSecret: Uint8Array | null = null;
  private initiatorIdentitySecret: Uint8Array | null = null;
  private responderIdentitySecret: Uint8Array | null = null;
  private sessionKey: Uint8Array | null = null;
  private initiatorFinishedKey: Uint8Array | null = null;
  private responderFinishedKey: Uint8Array | null = null;
  private transcriptHash: Uint8Array | null = null;
  private authenticationContext: Uint8Array | null = null;

  private rotationState = RotationState.NotStarted;
  private rotationRole: PpapIdentityRole | null = null;
  private pendingRotation: PpapRegistrationRecord | null = null;
  private rotationPrivateKey: Uint8Array | null = null;
  private rotationChallengeSecret: Uint8Array | null = null;
  private rotationOffer: Uint8Array | null = null;
  private rotationChallenge: Uint8Array | null = null;

  /** @internal Made by {@link PpapAuthenticationProvider.createAuthenticationHandler}. */
  constructor(
    readonly provider: PpapAuthenticationProvider,
    context: AuthenticationContext,
  ) {
    this.localIdentity = provider.resolveLocalIdentity(context);
    this.direction = context.direction;
    this.mode = context.mode;
    this.domain = normalizeDomain(context.domain);
    this.expectedInitiatorIdentity =
      context.initiatorIdentity == null ? null : normalizeIdentity(context.initiatorIdentity);
    this.expectedResponderIdentity =
      context.responderIdentity == null ? null : normalizeIdentity(context.responderIdentity);

    if (this.direction !== AuthenticationDirection.Initiator && this.direction !== AuthenticationDirection.Responder)
      throw new RangeError("direction");
    if (
      this.mode !== AuthenticationMode.InitializerIdentity &&
      this.mode !== AuthenticationMode.ResponderIdentity &&
      this.mode !== AuthenticationMode.DualIdentity
    )
      throw new RangeError("mode");

    this.authenticateInitiator =
      this.mode === AuthenticationMode.InitializerIdentity || this.mode === AuthenticationMode.DualIdentity;
    this.authenticateResponder =
      this.mode === AuthenticationMode.ResponderIdentity || this.mode === AuthenticationMode.DualIdentity;

    const initiator = this.direction === AuthenticationDirection.Initiator;
    const localIsAuthenticated = initiator ? this.authenticateInitiator : this.authenticateResponder;
    if (localIsAuthenticated && !this.localIdentity)
      throw new Error("This PPAP mode requires a provider-configured local identity.");

    if (this.localIdentity) {
      const expectedLocal = initiator ? this.expectedInitiatorIdentity : this.expectedResponderIdentity;
      if (expectedLocal != null && expectedLocal !== this.localIdentity.identity)
        throw new Error("The connection identity does not match the PPAP provider identity.");
    }

    this.state = initiator ? HandshakeState.InitiatorStart : HandshakeState.ResponderAwaitClientHello;
  }

  process(authData: unknown): AuthenticationResult {
    if (this.state === HandshakeState.Disposed) return failed();
    try {
      return this.direction === AuthenticationDirection.Initiator
        ? this.processInitiator(authData)
        : this.processResponder(authData);
    } catch {
      this.state = HandshakeState.Failed;
      this.clearHandshakeSecrets(true);
      this.clearRotationSecrets();
      return failed();
    }
  }

  private processInitiator(authData: unknown): AuthenticationResult {
    if (this.state === HandshakeState.InitiatorStart) {
      if (authData != null) throw new Error("Unexpected initial PPAP data.");
      if (this.authenticateInitiator) this.initiatorIdentity = this.localIdentity!.identity;

      const pair = generateKeyPair();
      this.ephemeralPrivateKey = pair.privateKey;
      this.initiatorMask = ppapRandomBytes(PpapProtocol.IdentityMaskLength);
      const message = wire.encodeClientHello(this.mode, this.domain, pair.publicKey, this.initiatorMask);
      this.addTranscript(message);
      this.state = HandshakeState.InitiatorAwaitServerHello;
      return inProgress(message);
    }

    if (this.state === HandshakeState.InitiatorAwaitServerHello) {
      const raw = requireBytes(authData);
      const hello = wire.decodeServerHello(raw, this.authenticateResponder);
      this.addTranscript(raw);

      this.ephemeralSecret = decapsulate(this.ephemeralPrivateKey!, hello.ephemeralCiphertext);
      clear(this.ephemeralPrivateKey);
      this.ephemeralPrivateKey = null;
      this.responderMask = hello.responderMask;

      let maskedInitiator: Uint8Array | null = null;
      let responderCiphertext: Uint8Array | null = null;
      let responderDescriptor: PpapRegistrationDescriptor | null = null;

      if (this.authenticateInitiator)
        maskedInitiator = maskIdentity(this.domain, this.initiatorIdentity!, this.responderMask, this.ephemeralSecret);

      if (this.authenticateResponder) {
        this.responderRegistration = this.provider.registrations.resolveMasked(
          this.domain,
          this.initiatorMask!,
          this.ephemeralSecret,
          hello.maskedResponderIdentity,
        );
        validateRemoteRegistration(this.responderRegistration, this.expectedResponderIdentity);
        this.responderIdentity = this.responderRegistration.identity;
        const sealed = encapsulate(this.responderRegistration.encapsulationKey);
        responderCiphertext = sealed.ciphertext;
        this.responderIdentitySecret = sealed.secret;
        responderDescriptor = PpapRegistrationDescriptor.fromRecord(this.responderRegistration);
      }

      const message = wire.encodeInitiatorProof(
        maskedInitiator,
        responderCiphertext,
        responderDescriptor,
        this.domain,
        this.ephemeralSecret,
      );
      this.addTranscript(message);
      this.state = HandshakeState.InitiatorAwaitResponderProof;
      return inProgress(message);
    }

    if (this.state === HandshakeState.InitiatorAwaitResponderProof) {
      const proof = wire.decodeResponderProof(authData, this.authenticateInitiator, this.domain, this.ephemeralSecret!);
      this.addTranscript(proof.transcriptCore);

      if (this.authenticateInitiator) {
        const descriptor = proof.initiatorRegistration;
        validateLocalDescriptor(descriptor, this.localIdentity);
        let privateKey: Uint8Array | undefined;
        try {
          privateKey = this.provider.derivePrivateKey(
            this.localIdentity!,
            this.domain,
            descriptor.nonce,
            descriptor.kdfProfile,
          );
          this.initiatorIdentitySecret = decapsulate(privateKey, proof.initiatorCiphertext);
          this.initiatorRegistration = new PpapRegistrationRecord(
            descriptor.version,
            this.initiatorIdentity!,
            descriptor.kind,
            descriptor.nonce,
            getPublicKey(privateKey),
            descriptor.kdfProfile,
          );
        } finally {
          clear(privateKey);
        }
      }

      this.deriveKeys();
      const expected = computeFinished(false, this.responderFinishedKey!, this.transcriptHash!);
      const verified = fixedTimeEquals(expected, proof.finished);
      clear(expected);
      if (!verified) throw new Error("Responder Finished verification failed.");

      const message = wire.encodeInitiatorFinished(computeFinished(true, this.initiatorFinishedKey!, this.transcriptHash!));
      this.state = HandshakeState.Complete;
      this.clearPostConfirmationSecrets();
      return this.succeeded(message);
    }

    throw new Error("Invalid PPAP initiator state.");
  }

  private processResponder(authData: unknown): AuthenticationResult {
    if (this.state === HandshakeState.ResponderAwaitClientHello) {
      const raw = requireBytes(authData);
      const hello = wire.decodeClientHello(raw);
      if (hello.mode !== this.mode || hello.domain !== this.domain) throw new Error("PPAP context mismatch.");
      this.addTranscript(raw);
      this.initiatorMask = hello.initiatorMask;

      if (this.authenticateResponder) this.responderIdentity = this.localIdentity!.identity;

      const sealed = encapsulate(hello.ephemeralKey);
      this.ephemeralSecret = sealed.secret;
      this.responderMask = ppapRandomBytes(PpapProtocol.IdentityMaskLength);
      const maskedResponder = this.authenticateResponder
        ? maskIdentity(this.domain, this.responderIdentity!, this.initiatorMask, this.ephemeralSecret)
        : null;

      const message = wire.encodeServerHello(sealed.ciphertext, this.responderMask, maskedResponder);
      this.addTranscript(message);
      this.state = HandshakeState.ResponderAwaitInitiatorProof;
      return inProgress(message);
    }

    if (this.state === HandshakeState.ResponderAwaitInitiatorProof) {
      const raw = requireBytes(authData);
      const proof = wire.decodeInitiatorProof(
        raw,
        this.authenticateInitiator,
        this.authenticateResponder,
        this.domain,
        this.ephemeralSecret!,
      );
      this.addTranscript(raw);

      if (this.authenticateResponder) {
        const descriptor = proof.responderRegistration;
        validateLocalDescriptor(descriptor, this.localIdentity);
        let privateKey: Uint8Array | undefined;
        try {
          privateKey = this.provider.derivePrivateKey(
            this.localIdentity!,
            this.domain,
            descriptor.nonce,
            descriptor.kdfProfile,
          );
          this.responderIdentitySecret = decapsulate(privateKey, proof.responderCiphertext);
          this.responderRegistration = new PpapRegistrationRecord(
            descriptor.version,
            this.responderIdentity!,
            descriptor.kind,
            descriptor.nonce,
            getPublicKey(privateKey),
            descriptor.kdfProfile,
          );
        } finally {
          clear(privateKey);
        }
      }

      let initiatorCiphertext: Uint8Array | null = null;
      let initiatorDescriptor: PpapRegistrationDescriptor | null = null;
      if (this.authenticateInitiator) {
        this.initiatorRegistration = this.provider.registrations.resolveMasked(
          this.domain,
          this.responderMask!,
          this.ephemeralSecret!,
          proof.maskedInitiatorIdentity,
        );
        validateRemoteRegistration(this.initiatorRegistration, this.expectedInitiatorIdentity);
        this.initiatorIdentity = this.initiatorRegistration.identity;
        const sealed = encapsulate(this.initiatorRegistration.encapsulationKey);
        initiatorCiphertext = sealed.ciphertext;
        this.initiatorIdentitySecret = sealed.secret;
        initiatorDescriptor = PpapRegistrationDescriptor.fromRecord(this.initiatorRegistration);
      }

      const { core, protectedDescriptor } = wire.encodeResponderProofCore(
        initiatorCiphertext,
        initiatorDescriptor,
        this.domain,
        this.ephemeralSecret!,
      );
      this.addTranscript(core);
      this.deriveKeys();
      const responderFinished = computeFinished(false, this.responderFinishedKey!, this.transcriptHash!);
      const message = wire.encodeResponderProof(initiatorCiphertext, protectedDescriptor, responderFinished);
      this.state = HandshakeState.ResponderAwaitInitiatorFinished;
      return inProgress(message);
    }

    if (this.state === HandshakeState.ResponderAwaitInitiatorFinished) {
      const remoteFinished = wire.decodeInitiatorFinished(authData);
      const expected = computeFinished(true, this.initiatorFinishedKey!, this.transcriptHash!);
      const verified = fixedTimeEquals(expected, remoteFinished);
      clear(expected);
      if (!verified) throw new Error("Initiator Finished verification failed.");

      this.state = HandshakeState.Complete;
      this.clearPostConfirmationSecrets();
      return this.succeeded(null);
    }

    throw new Error("Invalid PPAP responder state.");
  }

  private deriveKeys(): void {
    this.authenticationContext = wire.encodeAuthenticationContext(
      this.mode,
      this.domain,
      this.initiatorIdentity,
      this.authenticateInitiator ? (this.initiatorRegistration?.kind ?? this.localIdentity!.kind) : null,
      this.responderIdentity,
      this.authenticateResponder ? (this.responderRegistration?.kind ?? this.localIdentity!.kind) : null,
    );
    this.transcriptHash = computeTranscriptHash(this.transcript, this.authenticationContext);
    const keys = deriveHandshakeKeys(
      this.ephemeralSecret!,
      this.initiatorIdentitySecret,
      this.responderIdentitySecret,
      this.transcriptHash,
      this.authenticationContext,
    );
    this.sessionKey = keys.sessionKey;
    this.initiatorFinishedKey = keys.initiatorFinishedKey;
    this.responderFinishedKey = keys.responderFinishedKey;

    clear(this.ephemeralSecret);
    clear(this.initiatorIdentitySecret);
    clear(this.responderIdentitySecret);
    this.ephemeralSecret = null;
    this.initiatorIdentitySecret = null;
    this.responderIdentitySecret = null;
  }

  private addTranscript(message: Uint8Array): void {
    if (!message || message.length === 0 || message.length > PpapProtocol.MaximumWireMessageBytes)
      throw new Error("Invalid transcript message.");
    this.transcript.push(message.slice());
  }

  private succeeded(data: Uint8Array | null): AuthenticationResult {
    const initiator = this.direction === AuthenticationDirection.Initiator;
    return new AuthenticationResult(
      AuthenticationRuling.Succeeded,
      data,
      initiator ? this.initiatorIdentity : this.responderIdentity,
      initiator ? this.responderIdentity : this.initiatorIdentity,
      // The connection keeps its own copy: this one is overwritten when the rotation ends.
      this.sessionKey!.slice(),
    );
  }

  private clearTranscript(): void {
    for (const message of this.transcript) clear(message);
    this.transcript = [];
  }

  private clearPostConfirmationSecrets(): void {
    for (const value of [
      this.initiatorFinishedKey,
      this.responderFinishedKey,
      this.transcriptHash,
      this.authenticationContext,
      this.initiatorMask,
      this.responderMask,
    ])
      clear(value);
    this.initiatorFinishedKey = null;
    this.responderFinishedKey = null;
    this.transcriptHash = null;
    this.authenticationContext = null;
    this.initiatorMask = null;
    this.responderMask = null;
    this.clearTranscript();
  }

  private clearHandshakeSecrets(clearSessionKey: boolean): void {
    for (const value of [
      this.ephemeralPrivateKey,
      this.ephemeralSecret,
      this.initiatorIdentitySecret,
      this.responderIdentitySecret,
      this.initiatorFinishedKey,
      this.responderFinishedKey,
      this.transcriptHash,
      this.authenticationContext,
    ])
      clear(value);
    this.ephemeralPrivateKey = null;
    this.ephemeralSecret = null;
    this.initiatorIdentitySecret = null;
    this.responderIdentitySecret = null;
    this.initiatorFinishedKey = null;
    this.responderFinishedKey = null;
    this.transcriptHash = null;
    this.authenticationContext = null;
    if (clearSessionKey) {
      clear(this.sessionKey);
      this.sessionKey = null;
    }
    this.clearTranscript();
  }

  dispose(): void {
    if (this.state === HandshakeState.Disposed) return;
    this.clearHandshakeSecrets(true);
    clear(this.initiatorMask);
    clear(this.responderMask);
    this.initiatorMask = null;
    this.responderMask = null;
    this.clearRotationSecrets();
    this.state = HandshakeState.Disposed;
  }

  // Rotation

  /**
   * True for every live handler: PPAP ends with a protected phase after the handshake. With
   * static identities on both sides that phase is a Done exchange and nothing else.
   */
  get requiresKeyRotation(): boolean {
    return this.state !== HandshakeState.Failed && this.state !== HandshakeState.Disposed;
  }

  beginKeyRotation(): AuthenticationKeyRotationResult {
    try {
      if (
        this.direction !== AuthenticationDirection.Initiator ||
        this.state !== HandshakeState.Complete ||
        this.rotationState !== RotationState.NotStarted
      )
        throw new Error("PPAP key rotation cannot be started in the current state.");

      if (this.roleRequiresRotation(PpapIdentityRole.Initiator))
        return this.createRotationOffer(PpapIdentityRole.Initiator);
      if (!this.roleRequiresRotation(PpapIdentityRole.Responder)) return this.sendDone();

      this.rotationState = RotationState.InitiatorAwaitResponderOffer;
      return rotationInProgress(wire.encodeRotationStart(PpapIdentityRole.Responder));
    } catch {
      return this.rotationFailed();
    }
  }

  processKeyRotation(data: unknown): AuthenticationKeyRotationResult {
    try {
      if (this.state !== HandshakeState.Complete) throw new Error("PPAP key rotation is not available.");
      return this.direction === AuthenticationDirection.Initiator
        ? this.processInitiatorRotation(data)
        : this.processResponderRotation(data);
    } catch {
      return this.rotationFailed();
    }
  }

  private rotationFailed(): AuthenticationKeyRotationResult {
    this.rotationState = RotationState.Failed;
    this.clearCompletedRotationSecrets();
    return { ruling: AuthenticationKeyRotationRuling.Failed, error: "PPAP authentication key rotation failed." };
  }

  private sendDone(): AuthenticationKeyRotationResult {
    this.rotationState = RotationState.InitiatorDoneSent;
    const done = wire.encodeRotationDone();
    this.clearCompletedRotationSecrets();
    return rotationSucceeded(done);
  }

  private processInitiatorRotation(data: unknown): AuthenticationKeyRotationResult {
    switch (this.rotationState) {
      case RotationState.SubjectAwaitChallenge:
        return this.processRotationChallenge(data, PpapIdentityRole.Initiator);

      case RotationState.SubjectAwaitCommit: {
        const committedVersion = wire.decodeRotationCommit(data, PpapIdentityRole.Initiator);
        this.commitSubjectRotation(PpapIdentityRole.Initiator, committedVersion);
        if (this.roleRequiresRotation(PpapIdentityRole.Responder)) {
          this.rotationState = RotationState.InitiatorAwaitResponderOffer;
          return rotationInProgress(wire.encodeRotationStart(PpapIdentityRole.Responder));
        }
        return this.sendDone();
      }

      case RotationState.InitiatorAwaitResponderOffer:
        return this.processRotationOffer(data, PpapIdentityRole.Responder);

      case RotationState.VerifierAwaitProof:
        return this.processRotationProof(data, PpapIdentityRole.Responder);

      case RotationState.InitiatorAwaitResponderCommitAck: {
        const version = wire.decodeRotationCommitAck(data, PpapIdentityRole.Responder);
        if (!this.responderRegistration || version !== this.responderRegistration.version)
          throw new Error("Unexpected responder rotation version.");
        return this.sendDone();
      }

      default:
        throw new Error("Unexpected PPAP initiator rotation message.");
    }
  }

  private processResponderRotation(data: unknown): AuthenticationKeyRotationResult {
    const initiatorRotates = (): boolean => this.roleRequiresRotation(PpapIdentityRole.Initiator);
    const responderRotates = (): boolean => this.roleRequiresRotation(PpapIdentityRole.Responder);
    const offerOwn = (): AuthenticationKeyRotationResult => {
      if (wire.decodeRotationStart(data) !== PpapIdentityRole.Responder) throw new Error("Unexpected rotation role.");
      return this.createRotationOffer(PpapIdentityRole.Responder);
    };

    switch (this.rotationState) {
      case RotationState.NotStarted: {
        const type = wire.peekMessageType(data);
        if (type === PpapMessageType.RotationDone && !initiatorRotates() && !responderRotates())
          return this.processRotationDone(data);
        if (type === PpapMessageType.RotationOffer && initiatorRotates())
          return this.processRotationOffer(data, PpapIdentityRole.Initiator);
        if (type === PpapMessageType.RotationStart && !initiatorRotates() && responderRotates()) return offerOwn();
        throw new Error("Unexpected initial PPAP rotation message.");
      }

      case RotationState.VerifierAwaitProof:
        return this.processRotationProof(data, PpapIdentityRole.Initiator);

      case RotationState.ResponderAwaitNext: {
        const type = wire.peekMessageType(data);
        if (type === PpapMessageType.RotationStart && responderRotates()) return offerOwn();
        if (type === PpapMessageType.RotationDone && !responderRotates()) return this.processRotationDone(data);
        throw new Error("Unexpected PPAP rotation continuation.");
      }

      case RotationState.SubjectAwaitChallenge:
        return this.processRotationChallenge(data, PpapIdentityRole.Responder);

      case RotationState.SubjectAwaitCommit: {
        const committedVersion = wire.decodeRotationCommit(data, PpapIdentityRole.Responder);
        this.commitSubjectRotation(PpapIdentityRole.Responder, committedVersion);
        this.rotationState = RotationState.ResponderAwaitDone;
        return rotationInProgress(wire.encodeRotationCommitAck(PpapIdentityRole.Responder, committedVersion));
      }

      case RotationState.ResponderAwaitDone:
        return this.processRotationDone(data);

      default:
        throw new Error("Unexpected PPAP responder rotation message.");
    }
  }

  private createRotationOffer(role: PpapIdentityRole): AuthenticationKeyRotationResult {
    const local = this.localIdentity;
    if (
      !this.localIsSubject(role) ||
      !this.roleRequiresRotation(role) ||
      !local ||
      local.kind !== PpapIdentityKind.PasswordDerived
    )
      throw new Error("The local endpoint cannot rotate this identity role.");

    const current = this.getRoleRegistration(role)!;
    const nonce = ppapRandomBytes(PpapProtocol.RegistrationNonceLength);
    this.rotationPrivateKey = this.provider.derivePrivateKey(local, this.domain, nonce, local.kdfProfile, true);
    const publicKey = getPublicKey(this.rotationPrivateKey);
    this.pendingRotation = new PpapRegistrationRecord(
      current.version + 1,
      current.identity,
      PpapIdentityKind.PasswordDerived,
      nonce,
      publicKey,
      local.kdfProfile,
    );
    const offer = wire.encodeRotationOffer(role, current.identity, current.version, nonce, publicKey, local.kdfProfile!);
    this.rotationOffer = offer.slice();
    this.rotationRole = role;
    this.rotationState = RotationState.SubjectAwaitChallenge;
    return rotationInProgress(offer);
  }

  private processRotationOffer(data: unknown, expectedRole: PpapIdentityRole): AuthenticationKeyRotationResult {
    if (this.localIsSubject(expectedRole)) throw new Error("A subject cannot verify its own rotation.");
    const raw = requireBytes(data);
    const offer = wire.decodeRotationOffer(raw);
    if (offer.role !== expectedRole) throw new Error("Unexpected rotation role.");

    const current = this.getRoleRegistration(expectedRole);
    if (
      !current ||
      current.kind !== PpapIdentityKind.PasswordDerived ||
      current.identity !== offer.identity ||
      current.version !== offer.expectedVersion ||
      !current.kdfProfile!.equals(offer.kdfProfile)
    )
      throw new Error("The rotation offer does not match the authenticated registration.");

    this.pendingRotation = new PpapRegistrationRecord(
      current.version + 1,
      current.identity,
      PpapIdentityKind.PasswordDerived,
      offer.nonce,
      offer.encapsulationKey,
      offer.kdfProfile,
    );
    const sealed = encapsulate(offer.encapsulationKey);
    this.rotationChallengeSecret = sealed.secret;
    const challenge = wire.encodeRotationChallenge(expectedRole, sealed.ciphertext);
    this.rotationOffer = raw.slice();
    this.rotationChallenge = challenge.slice();
    this.rotationRole = expectedRole;
    this.rotationState = RotationState.VerifierAwaitProof;
    return rotationInProgress(challenge);
  }

  private processRotationChallenge(data: unknown, expectedRole: PpapIdentityRole): AuthenticationKeyRotationResult {
    if (
      !this.localIsSubject(expectedRole) ||
      this.rotationRole !== expectedRole ||
      !this.rotationPrivateKey ||
      !this.pendingRotation
    )
      throw new Error("Unexpected rotation challenge.");
    const raw = requireBytes(data);
    const challenge = wire.decodeRotationChallenge(raw);
    if (challenge.role !== expectedRole) throw new Error("Unexpected rotation challenge role.");

    const secret = decapsulate(this.rotationPrivateKey, challenge.ciphertext);
    try {
      this.rotationChallenge = raw.slice();
      const proof = computeRotationProof(secret, this.sessionKey!, this.rotationOffer!, this.rotationChallenge);
      this.rotationState = RotationState.SubjectAwaitCommit;
      return rotationInProgress(wire.encodeRotationProof(expectedRole, proof));
    } finally {
      clear(secret);
      clear(this.rotationPrivateKey);
      this.rotationPrivateKey = null;
    }
  }

  private processRotationProof(data: unknown, expectedRole: PpapIdentityRole): AuthenticationKeyRotationResult {
    if (
      this.localIsSubject(expectedRole) ||
      this.rotationRole !== expectedRole ||
      !this.rotationChallengeSecret ||
      !this.pendingRotation
    )
      throw new Error("Unexpected rotation proof.");
    const proof = wire.decodeRotationProof(data);
    if (proof.role !== expectedRole) throw new Error("Unexpected rotation proof role.");
    const expected = computeRotationProof(
      this.rotationChallengeSecret,
      this.sessionKey!,
      this.rotationOffer!,
      this.rotationChallenge!,
    );
    const verified = fixedTimeEquals(expected, proof.proof);
    clear(expected);
    if (!verified) throw new Error("Rotation proof verification failed.");

    const current = this.getRoleRegistration(expectedRole)!;
    if (!this.provider.registrations.tryRotate(this.domain, current.identity, current.version, this.pendingRotation))
      throw new Error("The registration changed concurrently.");

    this.setRoleRegistration(expectedRole, this.pendingRotation);
    const committedVersion = this.pendingRotation.version;
    this.pendingRotation = null;
    this.clearRotationExchangeSecrets();

    this.rotationState =
      expectedRole === PpapIdentityRole.Initiator
        ? RotationState.ResponderAwaitNext
        : RotationState.InitiatorAwaitResponderCommitAck;
    return rotationInProgress(wire.encodeRotationCommit(expectedRole, committedVersion));
  }

  private commitSubjectRotation(role: PpapIdentityRole, committedVersion: number): void {
    if (
      !this.localIsSubject(role) ||
      this.rotationRole !== role ||
      !this.pendingRotation ||
      this.pendingRotation.version !== committedVersion
    )
      throw new Error("Unexpected rotation commit.");
    this.setRoleRegistration(role, this.pendingRotation);
    this.pendingRotation = null;
    this.clearRotationExchangeSecrets();
  }

  private processRotationDone(data: unknown): AuthenticationKeyRotationResult {
    wire.decodeRotationDone(data);
    this.rotationState = RotationState.Complete;
    this.clearCompletedRotationSecrets();
    return rotationSucceeded(null);
  }

  private roleRequiresRotation(role: PpapIdentityRole): boolean {
    return this.getRoleRegistration(role)?.kind === PpapIdentityKind.PasswordDerived;
  }

  private localIsSubject(role: PpapIdentityRole): boolean {
    return (
      (this.direction === AuthenticationDirection.Initiator && role === PpapIdentityRole.Initiator) ||
      (this.direction === AuthenticationDirection.Responder && role === PpapIdentityRole.Responder)
    );
  }

  private getRoleRegistration(role: PpapIdentityRole): PpapRegistrationRecord | null {
    return role === PpapIdentityRole.Initiator ? this.initiatorRegistration : this.responderRegistration;
  }

  private setRoleRegistration(role: PpapIdentityRole, registration: PpapRegistrationRecord): void {
    if (role === PpapIdentityRole.Initiator) this.initiatorRegistration = registration;
    else this.responderRegistration = registration;
  }

  private clearRotationExchangeSecrets(): void {
    for (const value of [
      this.rotationPrivateKey,
      this.rotationChallengeSecret,
      this.rotationOffer,
      this.rotationChallenge,
    ])
      clear(value);
    this.rotationPrivateKey = null;
    this.rotationChallengeSecret = null;
    this.rotationOffer = null;
    this.rotationChallenge = null;
  }

  private clearRotationSecrets(): void {
    this.clearRotationExchangeSecrets();
    this.pendingRotation = null;
  }

  private clearCompletedRotationSecrets(): void {
    this.clearRotationSecrets();
    clear(this.sessionKey);
    this.sessionKey = null;
  }
}

const failed = (): AuthenticationResult => new AuthenticationResult(AuthenticationRuling.Failed, null);
const inProgress = (data: Uint8Array): AuthenticationResult =>
  new AuthenticationResult(AuthenticationRuling.InProgress, data);

function validateRemoteRegistration(
  record: PpapRegistrationRecord | null,
  expectedIdentity: string | null,
): asserts record is PpapRegistrationRecord {
  if (!record) throw new Error("The masked identity could not be resolved.");
  if (expectedIdentity != null && expectedIdentity !== record.identity)
    throw new Error("The resolved identity was not expected.");
}

function validateLocalDescriptor(
  descriptor: PpapRegistrationDescriptor | null,
  identity: PpapLocalIdentity | null,
): asserts descriptor is PpapRegistrationDescriptor {
  if (!descriptor || !identity || descriptor.kind !== identity.kind)
    throw new Error("The local registration descriptor is invalid.");
  if (identity.kind === PpapIdentityKind.PasswordDerived && !identity.kdfProfile!.equals(descriptor.kdfProfile))
    throw new Error("The local registration KDF profile is not accepted.");
}
