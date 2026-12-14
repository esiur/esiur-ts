import { fromBase64, toBase64 } from "../../../data/base64.js";
import { isSessionTokenId, SESSION_TOKEN_SECRET_LENGTH } from "./SessionTokenDerivation.js";

/** A stored session token: what {@link serializeSessionToken} writes. */
export interface StoredSessionToken {
  /** The id, 22 characters of base64url. */
  id: string;
  /** The secret, standard base64. */
  secret: string;
  /** The expiry, ISO 8601 UTC. */
  expiry: string;
  /** When the client received it, ISO 8601 UTC; for automatic renewal. */
  received?: string;
}

/**
 * A session token as the client keeps it: the id, the secret and the expiry (docs/session-token.md).
 * The secret signs in as the account until the token expires or is revoked: keep it as you would
 * keep a password. It is held in a private field, so it is not printed by `console.log` nor
 * written by `JSON.stringify`, and `toString()` gives the id and the expiry only.
 */
export class SessionToken {
  readonly #secret: Uint8Array;

  /**
   * @param id The id, as the node sent it.
   * @param secret The 32-byte secret; copied.
   * @param expiry When the node stops accepting the token.
   * @param received When the client received it (now by default), to know how much of its
   * lifetime is left.
   */
  constructor(
    readonly id: string,
    secret: Uint8Array,
    readonly expiry: Date,
    readonly received: Date = new Date(),
  ) {
    if (!isSessionTokenId(id)) throw new TypeError("A token id is 22 characters of base64url.");
    if (!(secret instanceof Uint8Array) || secret.length !== SESSION_TOKEN_SECRET_LENGTH)
      throw new TypeError(`A token secret is ${SESSION_TOKEN_SECRET_LENGTH} bytes.`);
    if (!(expiry instanceof Date) || Number.isNaN(expiry.getTime()))
      throw new TypeError("A token expiry is a valid Date.");
    this.#secret = secret.slice();
  }

  /** A copy of the secret, for the handshake. Overwrite it when done. */
  copySecret(): Uint8Array {
    return this.#secret.slice();
  }

  /** Whether the secrets of two tokens are the same. */
  sameAs(other: SessionToken | null | undefined): boolean {
    if (!other || other.id !== this.id) return false;
    const a = this.#secret;
    const b = other.#secret;
    let diff = 0;
    for (let i = 0; i < a.length; i++) diff |= a[i] ^ b[i];
    return diff === 0;
  }

  /** Whether the expiry has passed at `now`. */
  expired(now = Date.now()): boolean {
    return this.expiry.getTime() <= now;
  }

  /** Overwrites the secret, for a token the application is done with. */
  clear(): void {
    this.#secret.fill(0);
  }

  /** The id and the expiry only: the secret is never part of the text. */
  toString(): string {
    return `${this.id} (expires ${this.expiry.toISOString()})`;
  }

  /** The id and the expiry only. Storage uses {@link serializeSessionToken}. */
  toJSON(): { id: string; expiry: string } {
    return { id: this.id, expiry: this.expiry.toISOString() };
  }
}

/** The form a {@link SessionTokenStorage} keeps, secret included. */
export function serializeSessionToken(token: SessionToken): StoredSessionToken {
  const secret = token.copySecret();
  try {
    return {
      id: token.id,
      secret: toBase64(secret),
      expiry: token.expiry.toISOString(),
      received: token.received.toISOString(),
    };
  } finally {
    secret.fill(0);
  }
}

/** Reads what {@link serializeSessionToken} wrote; `null` for anything else. */
export function deserializeSessionToken(value: unknown): SessionToken | null {
  if (!value || typeof value !== "object") return null;
  const stored = value as Partial<StoredSessionToken>;
  if (typeof stored.id !== "string" || typeof stored.secret !== "string" || typeof stored.expiry !== "string")
    return null;
  let secret: Uint8Array | null = null;
  try {
    secret = fromBase64(stored.secret);
    const received = typeof stored.received === "string" ? new Date(stored.received) : undefined;
    return new SessionToken(
      stored.id,
      secret,
      new Date(stored.expiry),
      received && !Number.isNaN(received.getTime()) ? received : undefined,
    );
  } catch {
    return null;
  } finally {
    secret?.fill(0);
  }
}
