import type { AuthenticationContext, IAuthenticationHandler, IAuthenticationProvider } from "esiur";
import { PpapAuthenticationHandler } from "./PpapAuthenticationHandler.js";
import { PpapProtocol } from "./PpapCrypto.js";
import {
  InMemoryPpapRegistrationStore,
  PpapIdentityKind,
  type IPpapRegistrationStore,
  type PpapKdfProfile,
  type PpapLocalIdentity,
} from "./PpapModels.js";

/** Chooses the local identity of a handshake, for a host of several domains or identities. */
export type PpapLocalIdentityResolver = (context: AuthenticationContext) => PpapLocalIdentity | null;

/**
 * Bounds the Argon2id derivations running for PPAP handshakes at once (port of C#
 * `PpapPasswordDerivationLimiter`). A derivation is synchronous here, so the bound matters to a
 * host that installs an asynchronous one; it is kept so that both ports refuse the same way.
 */
export class PpapPasswordDerivationLimiter {
  static readonly shared = new PpapPasswordDerivationLimiter(4, 1);
  private active = 0;

  constructor(
    readonly maximumConcurrency: number,
    /** Slots kept for the protected phase after authentication, so that handshakes cannot starve it. */
    readonly reservedPostAuthenticationSlots = 0,
  ) {
    if (!Number.isInteger(maximumConcurrency) || maximumConcurrency < 1) throw new RangeError("maximumConcurrency");
    if (
      !Number.isInteger(reservedPostAuthenticationSlots) ||
      reservedPostAuthenticationSlots < 0 ||
      reservedPostAuthenticationSlots >= maximumConcurrency
    )
      throw new RangeError("reservedPostAuthenticationSlots");
  }

  /** @internal Runs `work` in a slot; throws when none is free. */
  run<T>(postAuthentication: boolean, work: () => T): T {
    const limit = postAuthentication
      ? this.maximumConcurrency
      : this.maximumConcurrency - this.reservedPostAuthenticationSlots;
    if (this.active >= limit) throw new Error("PPAP password-derivation capacity is temporarily exhausted.");
    this.active++;
    try {
      return work();
    } finally {
      this.active--;
    }
  }
}

export interface PpapAuthenticationProviderOptions {
  /** The identity this node proves, when the mode has it prove one. */
  localIdentity?: PpapLocalIdentity | null;
  /** Chooses the identity for each handshake instead; replaces `localIdentity`. */
  localIdentityResolver?: PpapLocalIdentityResolver;
  /** The registrations this node verifies peers against. Default: an empty store in memory. */
  registrations?: IPpapRegistrationStore;
  passwordDerivationLimiter?: PpapPasswordDerivationLimiter;
}

/**
 * PPAP with ML-KEM-768 (`ppap-mlkem768-v1`), as in esiur-dotnet. A password never leaves the
 * node that knows it: it stands for an ML-KEM key, the verifier keeps the public half, and both
 * halves are replaced in every session. A recorded handshake gives nothing to guess a password
 * against, and the session key does not follow from the password.
 *
 * Imported from `esiur/ppap`, which needs the packages `@noble/post-quantum`, `@noble/hashes`
 * and `@noble/ciphers`. A session of this provider must be encrypted, since the phase that
 * replaces the keys runs inside it.
 */
export class PpapAuthenticationProvider implements IAuthenticationProvider {
  static readonly protocolName = PpapProtocol.Name;

  readonly defaultName = PpapProtocol.Name;
  readonly localIdentity: PpapLocalIdentity | null;
  readonly registrations: IPpapRegistrationStore;
  readonly passwordDerivationLimiter: PpapPasswordDerivationLimiter;
  private readonly localIdentityResolver: PpapLocalIdentityResolver | undefined;

  constructor(options: PpapAuthenticationProviderOptions = {}) {
    this.localIdentity = options.localIdentity ?? null;
    this.localIdentityResolver = options.localIdentityResolver;
    this.registrations = options.registrations ?? new InMemoryPpapRegistrationStore();
    this.passwordDerivationLimiter = options.passwordDerivationLimiter ?? PpapPasswordDerivationLimiter.shared;
  }

  /** @internal */
  resolveLocalIdentity(context: AuthenticationContext): PpapLocalIdentity | null {
    return this.localIdentityResolver ? this.localIdentityResolver(context) : this.localIdentity;
  }

  /** @internal */
  derivePrivateKey(
    identity: PpapLocalIdentity,
    domain: string,
    nonce: Uint8Array | null,
    profile: PpapKdfProfile | null,
    postAuthentication = false,
  ): Uint8Array {
    if (identity.kind !== PpapIdentityKind.PasswordDerived) return identity.derivePrivateKey(domain, nonce, profile);
    return this.passwordDerivationLimiter.run(postAuthentication, () =>
      identity.derivePrivateKey(domain, nonce, profile),
    );
  }

  createAuthenticationHandler(context: AuthenticationContext): IAuthenticationHandler {
    if (!context) throw new Error("A context is required.");
    return new PpapAuthenticationHandler(this, context);
  }

  login(): boolean {
    return true;
  }

  logout(): boolean {
    return true;
  }
}
