import { deserializeSessionToken, serializeSessionToken, type SessionToken } from "./SessionToken.js";

/**
 * Where a client keeps its session token between page loads (docs/session-token.md). A
 * {@link SessionTokenCredentialProvider} given one saves a renewed token, deletes a revoked or
 * refused one, and reads it again after a failed login before it gives up, because another tab
 * sharing it may have renewed the token. Each method may answer at once or with a promise.
 */
export interface SessionTokenStorage {
  /** The stored token, or `null`. */
  load(): SessionToken | null | PromiseLike<SessionToken | null>;
  /** Replaces the stored token. */
  save(token: SessionToken): void | PromiseLike<void>;
  /** Deletes the stored token. */
  remove(): void | PromiseLike<void>;
}

/** The part of the Web Storage API {@link LocalStorageSessionTokenStorage} uses. */
export interface WebStorageLike {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
  removeItem(key: string): void;
}

/**
 * Keeps the token in `localStorage` (or another Web Storage) under one key, shared by the tabs of
 * the origin. A script in the page can read it, as it can read a JWT kept there: expiry,
 * revocation and the node's idle timeout bound the damage (docs/session-token.md, "Security").
 */
export class LocalStorageSessionTokenStorage implements SessionTokenStorage {
  private readonly storage: WebStorageLike;

  constructor(
    readonly key = "esiur.sessionToken",
    storage?: WebStorageLike,
  ) {
    const resolved = storage ?? (globalThis as { localStorage?: WebStorageLike }).localStorage;
    if (!resolved) throw new Error("There is no localStorage here: pass a storage.");
    this.storage = resolved;
  }

  load(): SessionToken | null {
    const text = this.storage.getItem(this.key);
    if (text == null) return null;
    try {
      return deserializeSessionToken(JSON.parse(text));
    } catch {
      return null;
    }
  }

  save(token: SessionToken): void {
    this.storage.setItem(this.key, JSON.stringify(serializeSessionToken(token)));
  }

  remove(): void {
    this.storage.removeItem(this.key);
  }
}

/** Keeps the token in memory: a page reload forgets it. For tests, and for a session per tab. */
export class MemorySessionTokenStorage implements SessionTokenStorage {
  private token: SessionToken | null;

  constructor(token: SessionToken | null = null) {
    this.token = token;
  }

  load(): SessionToken | null {
    return this.token;
  }

  save(token: SessionToken): void {
    this.token = token;
  }

  remove(): void {
    this.token = null;
  }
}
