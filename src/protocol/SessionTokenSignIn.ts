import { AsyncException } from "../core/AsyncException.js";
import { stringToBytes } from "../data/DC.js";
import type { Warehouse } from "../resource/Warehouse.js";
import { AuthenticationMode } from "../security/AuthenticationMode.js";
import { IdentityPassword } from "../security/providers/IdentityPassword.js";
import { PasswordAuthenticationProvider } from "../security/providers/PasswordAuthenticationProvider.js";
import { SessionTokenCredentialProvider } from "../security/providers/sessionTokens/SessionTokenCredentialProvider.js";
import type { SessionTokenStorage } from "../security/providers/sessionTokens/SessionTokenStorage.js";
import { EpConnection, type EpConnectionOptions } from "./EpConnection.js";

/**
 * Where a {@link SessionTokenSignIn} is: `restoring` while it opens a connection with a stored
 * token, `signingIn` while it signs in with a password, `signedIn` with a connection, and
 * `signedOut` without one.
 */
export type SignInState = "signedOut" | "restoring" | "signingIn" | "signedIn";

/** What {@link SessionTokenSignIn.getSnapshot} returns; a new object on each change. */
export interface SignInSnapshot {
  readonly state: SignInState;
  /** The connection while restoring and signed in; `null` otherwise. */
  readonly connection: EpConnection | null;
  /** Why the last sign-in or restore failed, or why the session ended. */
  readonly error: AsyncException | undefined;
}

/** Options of a {@link SessionTokenSignIn}. */
export interface SessionTokenSignInOptions {
  /** The node, as for {@link EpConnection.open} (with `options.webSocketUri` it is only a name). */
  url: string;
  /** Where the token is kept, e.g. `new LocalStorageSessionTokenStorage()`. */
  storage: SessionTokenStorage;
  /**
   * Options of the connections: `webSocketUri`, `domain`, `reconnectBackoff`, .... The
   * authentication options are set here. `autoReconnect` is on unless given.
   */
  connectionOptions?: EpConnectionOptions;
  /** The warehouse of the connections. */
  warehouse?: Warehouse;
  /** The lifetime to ask for, in seconds; the node's default when left out. */
  lifetimeSeconds?: number;
  /** The label the node shows when it lists tokens, such as the browser. */
  label?: string;
  /** Renew the token when less than a fifth of its lifetime is left. Off by default. */
  autoRenew?: boolean;
}

/**
 * Signing in to an Esiur node with a session token (docs/session-token.md, docs/react.md):
 *
 * - {@link signIn} with the account and password once: the connection asks for a token, keeps it
 *   in the storage, and reconnects with it from then on; the password is not kept.
 * - {@link restore} on page load: a stored token opens the connection without the password.
 * - {@link signOut}: revokes the token on the node, deletes it and closes the connection.
 *
 * It is a small external store (`subscribe`/`getSnapshot`) that `useSignIn` from `esiur/react`
 * renders.
 */
export class SessionTokenSignIn {
  private snapshot: SignInSnapshot = { state: "signedOut", connection: null, error: undefined };
  private readonly listeners = new Set<() => void>();
  private restoring: Promise<boolean> | undefined;
  private detach: (() => void) | undefined;

  constructor(readonly options: SessionTokenSignInOptions) {}

  readonly subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  };

  readonly getSnapshot = (): SignInSnapshot => this.snapshot;

  /** The current connection, while restoring or signed in. */
  get connection(): EpConnection | null {
    return this.snapshot.connection;
  }

  /**
   * Open a connection with the stored token, if there is one. Resolves `true` once signed in,
   * `false` when there is no token or the node refused it (the token is then deleted). While the
   * node cannot be reached it keeps retrying and the state stays `restoring`. Calling it again
   * while it runs gives the same promise, so a component may call it from an effect.
   */
  restore(): Promise<boolean> {
    if (this.snapshot.state === "signedIn") return Promise.resolve(true);
    if (this.restoring) return this.restoring;
    const restoring = this.runRestore().finally(() => {
      if (this.restoring === restoring) this.restoring = undefined;
    });
    this.restoring = restoring;
    return restoring;
  }

  private async runRestore(): Promise<boolean> {
    const { storage } = this.options;
    const provider = await SessionTokenCredentialProvider.fromStorage(storage, {
      autoRenew: this.options.autoRenew,
    });
    const token = provider.token;
    if (!token) return false;
    if (token.expired()) {
      await storage.remove();
      return false;
    }
    const connection = this.openConnection({ authenticationProvider: provider });
    this.publish({ state: "restoring", connection, error: undefined });
    try {
      await connection.untilReady();
      this.adopt(connection);
      return true;
    } catch (error) {
      this.end(connection, AsyncException.from(error));
      return false;
    }
  }

  /**
   * Sign in with the account and password, ask the node for a token, keep it in the storage, and
   * make the connection reconnect with the token. The password is held only until the token is
   * issued; then its bytes are overwritten. Rejects, and closes the connection, when the password
   * is refused or the node gives no token (it must list `SessionToken`).
   */
  async signIn(identity: string, password: string | Uint8Array): Promise<EpConnection> {
    if (this.snapshot.connection) await this.signOut();
    const secret = typeof password === "string" ? stringToBytes(password) : password.slice();
    const credentials = new OneTimePassword(identity, secret);
    // A sign-in fails at once when the node cannot be reached: the user is waiting for it. The
    // connection reconnects (with the token) once it is signed in.
    const connection = this.openConnection({
      authenticationMode: AuthenticationMode.InitializerIdentity,
      authenticationProvider: credentials,
      identity,
      autoReconnect: false,
    });
    this.publish({ state: "signingIn", connection: null, error: undefined });
    try {
      await connection.untilReady();
      const token = await connection.requestToken({
        lifetimeSeconds: this.options.lifetimeSeconds,
        label: this.options.label,
      });
      await this.options.storage.save(token);
      connection.useSessionToken(
        new SessionTokenCredentialProvider(token, {
          storage: this.options.storage,
          autoRenew: this.options.autoRenew,
        }),
      );
      connection.autoReconnect = this.options.connectionOptions?.autoReconnect ?? true;
      this.adopt(connection);
      return connection;
    } catch (error) {
      const exception = AsyncException.from(error);
      this.end(connection, exception);
      throw exception;
    } finally {
      credentials.forget();
    }
  }

  /**
   * Sign out: revoke the token on the node, delete it from the storage and close the
   * connection. The storage is cleared even when the node cannot be told.
   */
  async signOut(): Promise<void> {
    const connection = this.snapshot.connection;
    const provider = connection?.sessionTokenProvider;
    const token = provider?.token ?? (await this.options.storage.load());
    if (connection && token && connection.state === "ready") {
      try {
        await connection.revokeToken(token.id);
      } catch {
        /* the node may be gone; the token is deleted here all the same */
      }
    }
    await this.options.storage.remove();
    if (provider) provider.token = null;
    if (connection) this.end(connection, undefined);
  }

  private openConnection(authentication: EpConnectionOptions): EpConnection {
    const options: EpConnectionOptions = {
      autoReconnect: true,
      ...this.options.connectionOptions,
      ...authentication,
    };
    return this.options.warehouse
      ? EpConnection.open(this.options.url, this.options.warehouse, options)
      : EpConnection.open(this.options.url, options);
  }

  /** Signed in with `connection`; a later refusal of its token (`authFailed`) signs out. */
  private adopt(connection: EpConnection): void {
    this.detach?.();
    const onChange = (change: { state: string; error?: AsyncException }) => {
      if (change.state === "authFailed" || change.state === "closed")
        this.end(connection, change.error);
    };
    connection.onStateChange.add(onChange);
    this.detach = () => connection.onStateChange.remove(onChange);
    this.publish({ state: "signedIn", connection, error: undefined });
  }

  private end(connection: EpConnection, error: AsyncException | undefined): void {
    if (this.snapshot.connection && this.snapshot.connection !== connection) return;
    this.detach?.();
    this.detach = undefined;
    connection.close();
    this.publish({ state: "signedOut", connection: null, error });
  }

  private publish(snapshot: SignInSnapshot): void {
    this.snapshot = snapshot;
    for (const listener of [...this.listeners]) listener();
  }
}

/** The password of one sign-in, handed to the handshake as copies and overwritten after it. */
class OneTimePassword extends PasswordAuthenticationProvider {
  constructor(
    private readonly identity: string,
    private password: Uint8Array | null,
  ) {
    super();
  }

  override get credentialsAreCopies(): boolean {
    return true;
  }

  override getSelfCredential(identity: string): Uint8Array | null {
    return identity === this.identity && this.password ? this.password.slice() : null;
  }

  override getSelfIdentityAndCredential(): IdentityPassword {
    return this.password ? new IdentityPassword(this.identity, this.password.slice()) : new IdentityPassword();
  }

  forget(): void {
    this.password?.fill(0);
    this.password = null;
  }
}
