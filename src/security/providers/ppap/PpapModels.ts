import {
  PpapProtocol,
  clear,
  derivePasswordPrivateKey,
  fixedTimeEquals,
  generateKeyPair,
  getPublicKey,
  maskIdentity,
  normalizeDomain,
  normalizeIdentity,
  ppapRandomBytes,
  validatePrivateKey,
  validatePublicKey,
} from "./PpapCrypto.js";

/** The kind of long-lived identity PPAP authenticates (port of C# `PpapIdentityKind`). */
export enum PpapIdentityKind {
  PasswordDerived = 1,
  StaticMlKem = 2,
}

export function isPpapIdentityKind(value: number): value is PpapIdentityKind {
  return value === PpapIdentityKind.PasswordDerived || value === PpapIdentityKind.StaticMlKem;
}

/** Argon2id parameters that turn a password into an ML-KEM seed. Immutable. */
export class PpapKdfProfile {
  static readonly Argon2Version13 = 0x13;
  static readonly Default = new PpapKdfProfile(PpapKdfProfile.Argon2Version13, 32 * 1024, 3, 1);

  constructor(
    readonly version: number,
    readonly memoryKiB: number,
    readonly iterations: number,
    readonly parallelism: number,
  ) {
    for (const value of [version, memoryKiB, iterations, parallelism])
      if (!Number.isInteger(value)) throw new RangeError("A KDF profile is made of integers.");
    if (version !== PpapKdfProfile.Argon2Version13) throw new RangeError("Only Argon2 version 1.3 is supported.");
    if (memoryKiB < 8 * 1024 || memoryKiB > 256 * 1024) throw new RangeError("memoryKiB");
    if (iterations < 1 || iterations > 10) throw new RangeError("iterations");
    if (parallelism < 1 || parallelism > 16) throw new RangeError("parallelism");
    if (memoryKiB < parallelism * 8) throw new RangeError("memoryKiB");
    Object.freeze(this);
  }

  equals(other: PpapKdfProfile | null | undefined): boolean {
    return (
      other != null &&
      this.version === other.version &&
      this.memoryKiB === other.memoryKiB &&
      this.iterations === other.iterations &&
      this.parallelism === other.parallelism
    );
  }
}

const utf8 = new TextEncoder();

/** A local PPAP identity. Its secret is copied in and never handed out by a property. */
export class PpapLocalIdentity {
  readonly identity: string;
  readonly #secret: Uint8Array;
  #disposed = false;

  private constructor(
    identity: string,
    readonly kind: PpapIdentityKind,
    secret: Uint8Array,
    readonly kdfProfile: PpapKdfProfile | null,
  ) {
    this.identity = normalizeIdentity(identity);
    this.#secret = secret.slice();
  }

  /** A password identity. A string is normalized to NFC and encoded as UTF-8, as in C#. */
  static fromPassword(
    identity: string,
    password: string | Uint8Array,
    kdfProfile?: PpapKdfProfile | null,
  ): PpapLocalIdentity {
    if (password == null) throw new Error("A password is required.");
    const bytes = typeof password === "string" ? utf8.encode(password.normalize("NFC")) : password;
    try {
      if (bytes.length === 0) throw new Error("A password is required.");
      if (bytes.length > PpapProtocol.MaximumPasswordBytes) throw new Error("The password is too long.");
      return new PpapLocalIdentity(
        identity,
        PpapIdentityKind.PasswordDerived,
        bytes,
        kdfProfile ?? PpapKdfProfile.Default,
      );
    } finally {
      if (typeof password === "string") clear(bytes);
    }
  }

  static fromStaticKey(identity: string, privateKey: Uint8Array): PpapLocalIdentity {
    validatePrivateKey(privateKey);
    return new PpapLocalIdentity(identity, PpapIdentityKind.StaticMlKem, privateKey, null);
  }

  /** A new static ML-KEM-768 identity with a random key. */
  static createStatic(identity: string): PpapLocalIdentity {
    const { privateKey, publicKey } = generateKeyPair();
    try {
      return PpapLocalIdentity.fromStaticKey(identity, privateKey);
    } finally {
      clear(privateKey);
      clear(publicKey);
    }
  }

  /**
   * A copy of a static private key, to store it. The caller owns it and should overwrite it
   * once stored. A password identity has none to export.
   */
  exportStaticPrivateKey(): Uint8Array {
    this.#throwIfDisposed();
    if (this.kind !== PpapIdentityKind.StaticMlKem)
      throw new Error("Password-derived PPAP identities cannot export private key material.");
    return this.#secret.slice();
  }

  /** @internal */
  derivePrivateKey(domain: string, nonce: Uint8Array | null, profile: PpapKdfProfile | null): Uint8Array {
    this.#throwIfDisposed();
    if (this.kind === PpapIdentityKind.StaticMlKem) {
      if (nonce && nonce.length !== 0) throw new Error("A static identity cannot have a KDF nonce.");
      return this.#secret.slice();
    }
    if (!profile || !this.kdfProfile!.equals(profile))
      throw new Error("The registration KDF profile is not accepted by the local identity.");
    return derivePasswordPrivateKey(domain, this.identity, this.#secret, nonce!, profile);
  }

  /** @internal */
  getStaticPublicKey(): Uint8Array {
    this.#throwIfDisposed();
    if (this.kind !== PpapIdentityKind.StaticMlKem) throw new Error("The identity is not backed by a static key.");
    return getPublicKey(this.#secret);
  }

  #throwIfDisposed(): void {
    if (this.#disposed) throw new Error("The PPAP local identity was disposed.");
  }

  dispose(): void {
    if (this.#disposed) return;
    this.#disposed = true;
    clear(this.#secret);
  }
}

/** What a verifier keeps of one PPAP identity. Immutable. */
export class PpapRegistrationRecord {
  readonly identity: string;
  readonly kdfProfile: PpapKdfProfile | null;
  readonly #nonce: Uint8Array;
  readonly #encapsulationKey: Uint8Array;

  constructor(
    readonly version: number,
    identity: string,
    readonly kind: PpapIdentityKind,
    nonce: Uint8Array | null,
    encapsulationKey: Uint8Array,
    kdfProfile: PpapKdfProfile | null = null,
  ) {
    if (!Number.isSafeInteger(version) || version < 1) throw new RangeError("version");
    if (!isPpapIdentityKind(kind)) throw new RangeError("kind");
    this.identity = normalizeIdentity(identity);
    validatePublicKey(encapsulationKey);

    if (kind === PpapIdentityKind.PasswordDerived) {
      if (!nonce || nonce.length !== PpapProtocol.RegistrationNonceLength)
        throw new Error("A password registration requires a 32-byte nonce.");
      if (!kdfProfile) throw new Error("A password registration requires a KDF profile.");
      this.kdfProfile = kdfProfile;
      this.#nonce = nonce.slice();
    } else {
      if (nonce && nonce.length !== 0) throw new Error("A static-key registration cannot contain a KDF nonce.");
      if (kdfProfile) throw new Error("A static-key registration cannot contain a KDF profile.");
      this.kdfProfile = null;
      this.#nonce = new Uint8Array(0);
    }
    this.#encapsulationKey = encapsulationKey.slice();
  }

  /** A copy of the KDF nonce; empty for a static key. */
  get nonce(): Uint8Array {
    return this.#nonce.slice();
  }

  /** A copy of the ML-KEM-768 public key. */
  get encapsulationKey(): Uint8Array {
    return this.#encapsulationKey.slice();
  }

  static fromPassword(
    domain: string,
    identity: string,
    password: string | Uint8Array,
    version = 1,
    nonce: Uint8Array | null = null,
    kdfProfile: PpapKdfProfile | null = null,
  ): PpapRegistrationRecord {
    const local = PpapLocalIdentity.fromPassword(identity, password, kdfProfile);
    try {
      return PpapRegistrationRecord.fromLocalIdentity(domain, local, version, nonce);
    } finally {
      local.dispose();
    }
  }

  static fromLocalIdentity(
    domain: string,
    identity: PpapLocalIdentity,
    version = 1,
    nonce: Uint8Array | null = null,
  ): PpapRegistrationRecord {
    if (!identity) throw new Error("An identity is required.");
    if (identity.kind === PpapIdentityKind.StaticMlKem)
      return new PpapRegistrationRecord(version, identity.identity, identity.kind, null, identity.getStaticPublicKey());

    const registrationNonce = nonce ? nonce.slice() : ppapRandomBytes(PpapProtocol.RegistrationNonceLength);
    let privateKey: Uint8Array | undefined;
    try {
      privateKey = identity.derivePrivateKey(domain, registrationNonce, identity.kdfProfile);
      return new PpapRegistrationRecord(
        version,
        identity.identity,
        identity.kind,
        registrationNonce,
        getPublicKey(privateKey),
        identity.kdfProfile,
      );
    } finally {
      clear(privateKey);
      clear(registrationNonce);
    }
  }
}

/** Where a verifier keeps registrations (port of C# `IPpapRegistrationStore`). */
export interface IPpapRegistrationStore {
  get(domain: string, identity: string): PpapRegistrationRecord | null;

  /**
   * Resolve a keyed identity mask of one handshake. `maskKey` must not be kept, nor used as a
   * stable lookup token.
   */
  resolveMasked(
    domain: string,
    mask: Uint8Array,
    maskKey: Uint8Array,
    maskedIdentity: Uint8Array,
  ): PpapRegistrationRecord | null;

  /**
   * Replace exactly the registration of `domain`, `identity` and `expectedVersion`, as one
   * compare-and-swap. The identity, the kind and the KDF profile stay; a nonce or a key used
   * before is refused. Answers false and changes nothing when a condition fails.
   */
  tryRotate(domain: string, identity: string, expectedVersion: number, replacement: PpapRegistrationRecord): boolean;
}

function recordsEqual(left: PpapRegistrationRecord, right: PpapRegistrationRecord): boolean {
  return (
    left.version === right.version &&
    left.kind === right.kind &&
    left.identity === right.identity &&
    (left.kdfProfile === right.kdfProfile || (left.kdfProfile?.equals(right.kdfProfile) ?? false)) &&
    fixedTimeEquals(left.nonce, right.nonce) &&
    fixedTimeEquals(left.encapsulationKey, right.encapsulationKey)
  );
}

/**
 * A registration store in memory, for tests and small deployments. Resolving a mask goes
 * through every record of the domain, on purpose.
 */
export class InMemoryPpapRegistrationStore implements IPpapRegistrationStore {
  // domain -> identity -> record
  readonly #records = new Map<string, Map<string, PpapRegistrationRecord>>();

  #domain(domain: string, create: boolean): Map<string, PpapRegistrationRecord> | undefined {
    const key = normalizeDomain(domain);
    let records = this.#records.get(key);
    if (!records && create) this.#records.set(key, (records = new Map()));
    return records;
  }

  tryAdd(domain: string, record: PpapRegistrationRecord): boolean {
    if (!record) throw new Error("A record is required.");
    const records = this.#domain(domain, true)!;
    if (records.has(record.identity)) return false;
    records.set(record.identity, record);
    return true;
  }

  addOrUpdate(domain: string, record: PpapRegistrationRecord): void {
    if (!record) throw new Error("A record is required.");
    const records = this.#domain(domain, true)!;
    const current = records.get(record.identity);
    if (current && !recordsEqual(current, record))
      throw new Error("An existing PPAP registration can only be changed through tryRotate.");
    if (!current) records.set(record.identity, record);
  }

  get(domain: string, identity: string): PpapRegistrationRecord | null {
    return this.#domain(domain, false)?.get(normalizeIdentity(identity)) ?? null;
  }

  resolveMasked(
    domain: string,
    mask: Uint8Array,
    maskKey: Uint8Array,
    maskedIdentity: Uint8Array,
  ): PpapRegistrationRecord | null {
    if (!mask || mask.length !== PpapProtocol.IdentityMaskLength) return null;
    if (!maskedIdentity || maskedIdentity.length !== PpapProtocol.HashLength) return null;
    if (!maskKey || maskKey.length !== PpapProtocol.KemSecretLength) return null;

    const normalizedDomain = normalizeDomain(domain);
    let match: PpapRegistrationRecord | null = null;
    let ambiguous = false;
    for (const record of this.#records.get(normalizedDomain)?.values() ?? []) {
      const candidate = maskIdentity(normalizedDomain, record.identity, mask, maskKey);
      const equal = fixedTimeEquals(candidate, maskedIdentity);
      clear(candidate);
      if (!equal) continue;
      if (match) ambiguous = true;
      match = record;
    }
    return ambiguous ? null : match;
  }

  tryRotate(domain: string, identity: string, expectedVersion: number, replacement: PpapRegistrationRecord): boolean {
    if (!replacement) throw new Error("A replacement is required.");
    const name = normalizeIdentity(identity);
    if (name !== replacement.identity || replacement.version !== expectedVersion + 1) return false;

    const records = this.#domain(domain, false);
    const current = records?.get(name);
    if (
      !current ||
      current.version !== expectedVersion ||
      current.kind !== PpapIdentityKind.PasswordDerived ||
      replacement.kind !== PpapIdentityKind.PasswordDerived
    )
      return false;
    if (
      !current.kdfProfile!.equals(replacement.kdfProfile) ||
      fixedTimeEquals(current.nonce, replacement.nonce) ||
      fixedTimeEquals(current.encapsulationKey, replacement.encapsulationKey)
    )
      return false;

    records!.set(name, replacement);
    return true;
  }
}
