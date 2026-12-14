import { EventHandler } from "../../../core/EventHandler.js";
import { AuthenticationMode } from "../../AuthenticationMode.js";
import { IdentityPassword } from "../IdentityPassword.js";
import { PasswordAuthenticationProvider } from "../PasswordAuthenticationProvider.js";
import type { SessionToken } from "./SessionToken.js";
import { proveSessionTokenSecret } from "./SessionTokenDerivation.js";
import type { SessionTokenStorage } from "./SessionTokenStorage.js";

/** The name of the authentication protocol of session tokens. */
export const SESSION_TOKEN_PROTOCOL = "token-sha3-v1";

/** Options of a {@link SessionTokenCredentialProvider}. */
export interface SessionTokenCredentialOptions {
  /**
   * Where the token is kept. The connection saves a renewed token here, deletes a revoked or
   * refused one, and reads it again after a failed login before it gives up.
   */
  storage?: SessionTokenStorage;
  /**
   * Renew the token on a session opened with it when less than a fifth of its lifetime is left.
   * Off by default.
   */
  autoRenew?: boolean;
}

/**
 * The client's side of `token-sha3-v1`: connects with a {@link SessionToken} instead of a
 * password. Pass it as the connection's `authenticationProvider` with `authenticationMode`
 * `InitializerIdentity`; the identity the handshake names is the token's id, taken from here.
 *
 * A connection that renews the token replaces {@link token} here (and in the storage), so its
 * reconnects use the new one; one that revokes it clears it, so its reconnects fail as with a
 * wrong password.
 */
export class SessionTokenCredentialProvider extends PasswordAuthenticationProvider {
  override readonly defaultName: string = SESSION_TOKEN_PROTOCOL;
  /** Raised when {@link token} is replaced: a renewal, a revocation, a token read from storage. */
  readonly onTokenChanged = new EventHandler<SessionToken | null>();
  readonly storage: SessionTokenStorage | undefined;
  readonly autoRenew: boolean;
  private current: SessionToken | null;

  constructor(token: SessionToken | null = null, options: SessionTokenCredentialOptions = {}) {
    super();
    this.current = token;
    this.storage = options.storage;
    this.autoRenew = options.autoRenew ?? false;
  }

  /** A provider holding the token `storage` has, or none. */
  static async fromStorage(
    storage: SessionTokenStorage,
    options: Omit<SessionTokenCredentialOptions, "storage"> = {},
  ): Promise<SessionTokenCredentialProvider> {
    const token = await storage.load();
    return new SessionTokenCredentialProvider(token, { ...options, storage });
  }

  /** The token to connect with; `null` fails the next handshake. */
  get token(): SessionToken | null {
    return this.current;
  }

  set token(value: SessionToken | null) {
    if (value === this.current) return;
    this.current = value;
    this.onTokenChanged.emit(value);
  }

  /** A token authenticates an initiator; every other mode fails the handshake. */
  override supportsMode(mode: AuthenticationMode): boolean {
    return mode === AuthenticationMode.InitializerIdentity;
  }

  /** Every credential handed to a handshake is a copy, which the handler overwrites. */
  override get credentialsAreCopies(): boolean {
    return true;
  }

  /** The verifier of the secret, against the empty salt the responder sends. */
  override proveCredential(credential: Uint8Array | null, salt: Uint8Array | null): Uint8Array | null {
    return proveSessionTokenSecret(credential, salt);
  }

  /** The secret of the token, when `identity` is its id. */
  override getSelfCredential(identity: string): Uint8Array | null {
    const token = this.current;
    return token && token.id === identity ? token.copySecret() : null;
  }

  /** The token's id and secret, for a connection that names no identity. */
  override getSelfIdentityAndCredential(): IdentityPassword {
    const token = this.current;
    return token ? new IdentityPassword(token.id, token.copySecret()) : new IdentityPassword();
  }
}
