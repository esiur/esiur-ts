import type { Warehouse } from "../resource/Warehouse.js";
import type { ISocket } from "../net/sockets/ISocket.js";
import type { IAuthenticationProvider } from "../security/IAuthenticationProvider.js";
import { EpConnection } from "./EpConnection.js";

export interface EpHostOptions {
  /** Warehouse whose resources are served to connecting peers. */
  warehouse: Warehouse;
  /**
   * Accept anonymous (None-mode) peers. Default false: a server that means to be open to anyone
   * says so.
   */
  allowUnauthorized?: boolean;
  /** Refuse a peer that does not ask for an encrypted session. Default false. */
  requireEncryption?: boolean;
  /**
   * The authentication protocols a peer may choose, of those registered in the warehouse.
   * Default: every registered one but `password-sha3-v1`, which is accepted only when it is
   * listed here. An empty list allows none.
   */
  allowedAuthenticationProviders?: readonly string[];
  /** The same for encryption providers. */
  allowedEncryptionProviders?: readonly string[];
  /**
   * The origins whose pages may open a WebSocket to this server, as a browser sends them in
   * `Origin`: `https://app.example.com`. Default: any. With a list, an upgrade from another
   * origin is refused with 403; one with no `Origin`, which is any client that is not a browser,
   * is accepted. Set it on a server a browser can reach that accepts unauthenticated peers, or
   * any page the user visits can connect to it.
   */
  allowedOrigins?: readonly string[];
  /** Optional authentication provider to register on the served warehouse. */
  authenticationProvider?: IAuthenticationProvider;
  /** Maximum authentication-handshake duration in milliseconds. Default 30 seconds. */
  authenticationTimeoutMs?: number;
  /**
   * A tensor of more bytes than this is sent to every peer as a head, without its elements,
   * whatever the peer allows (docs/tensor-large.md). 0, the default, leaves the decision to
   * the limits each peer advertises.
   */
  inlineTensorLimit?: number;
}

/**
 * Transport-independent half of an EP server: connection-admission limits,
 * connection bookkeeping and responder-side handshake setup. `EpServer`
 * (native WebSocket port) and `EpHttpHandler` (WebSocket upgrade or HTTP
 * long-poll inside an existing HTTP pipeline) both feed accepted sockets here.
 */
export class EpHost {
  readonly warehouse: Warehouse;
  /** Live client connections. */
  readonly connections = new Set<EpConnection>();

  private readonly allowUnauthorized: boolean;
  private readonly requireEncryption: boolean;
  private readonly allowedAuthenticationProviders: readonly string[] | undefined;
  private readonly allowedEncryptionProviders: readonly string[] | undefined;
  private readonly allowedOrigins: readonly string[] | undefined;
  private readonly authenticationTimeoutMs: number;
  /** See {@link EpHostOptions.inlineTensorLimit}. Applies to the connections accepted from now on. */
  inlineTensorLimit: number;
  private readonly connectionAddresses = new Map<EpConnection, string | null>();
  private readonly connectionCountsByAddress = new Map<string, number>();
  private readonly attemptWindowsByAddress = new Map<string, { startedAt: number; count: number }>();
  private globalAttemptWindow = { startedAt: Date.now(), count: 0 };
  private attemptSweepSequence = 0;

  constructor(options: EpHostOptions) {
    this.warehouse = options.warehouse;
    this.allowUnauthorized = options.allowUnauthorized ?? false;
    this.requireEncryption = options.requireEncryption ?? false;
    this.allowedAuthenticationProviders = options.allowedAuthenticationProviders
      && [...options.allowedAuthenticationProviders];
    this.allowedEncryptionProviders = options.allowedEncryptionProviders
      && [...options.allowedEncryptionProviders];
    this.allowedOrigins = options.allowedOrigins?.map((origin) => origin.toLowerCase());
    this.authenticationTimeoutMs = options.authenticationTimeoutMs ?? 30_000;
    if (!Number.isFinite(this.authenticationTimeoutMs) || this.authenticationTimeoutMs < 0)
      throw new RangeError("authenticationTimeoutMs must be a non-negative finite number.");
    this.inlineTensorLimit = options.inlineTensorLimit ?? 0;
    if (options.authenticationProvider)
      options.warehouse.registerAuthenticationProvider(options.authenticationProvider);
  }

  /** Whether a WebSocket upgrade whose `Origin` header is `origin` may proceed. */
  admitsOrigin(origin: string | null | undefined): boolean {
    if (this.allowedOrigins === undefined || !origin) return true;
    return this.allowedOrigins.includes(origin.toLowerCase());
  }

  /**
   * Count a connection attempt against the configured limits. Returns the
   * rejection reason, or `null` when the attempt may proceed.
   */
  admitConnectionAttempt(address: string | null): string | null {
    const configuration = this.warehouse.configuration.connections;
    const now = Date.now();
    const windowMs = configuration.connectionAttemptWindowMs;

    if (configuration.maximumConnectionAttempts > 0 && windowMs > 0) {
      if (now - this.globalAttemptWindow.startedAt >= windowMs)
        this.globalAttemptWindow = { startedAt: now, count: 0 };
      if (this.globalAttemptWindow.count >= configuration.maximumConnectionAttempts)
        return "The global EP connection-attempt limit was reached.";
      this.globalAttemptWindow.count++;
    }

    if (
      configuration.maximumConnections > 0
      && this.connectionAddresses.size >= configuration.maximumConnections
    )
      return "The global EP concurrent-connection limit was reached.";

    if (address == null) return null;

    if (++this.attemptSweepSequence % 256 === 0 && windowMs > 0) {
      for (const [key, value] of this.attemptWindowsByAddress)
        if (now - value.startedAt >= windowMs) this.attemptWindowsByAddress.delete(key);
    }

    if (configuration.maximumConnectionAttemptsPerIpAddress > 0 && windowMs > 0) {
      let attempts = this.attemptWindowsByAddress.get(address);
      if (!attempts || now - attempts.startedAt >= windowMs) {
        attempts = { startedAt: now, count: 0 };
        this.attemptWindowsByAddress.set(address, attempts);
      }
      if (attempts.count >= configuration.maximumConnectionAttemptsPerIpAddress)
        return "The per-IP EP connection-attempt limit was reached.";
      attempts.count++;
    }

    const count = this.connectionCountsByAddress.get(address) ?? 0;
    if (
      configuration.maximumConnectionsPerIpAddress > 0
      && count >= configuration.maximumConnectionsPerIpAddress
    )
      return "The per-IP EP concurrent-connection limit was reached.";

    return null;
  }

  /**
   * Bind `socket` to a new responder-side {@link EpConnection}. Returns
   * `null` (and leaves `socket` untouched) when the concurrent-connection
   * limits are exhausted; the caller then closes the socket.
   */
  accept(socket: ISocket, address: string | null): EpConnection | null {
    const connection = new EpConnection();
    if (!this.registerConnection(connection, address)) return null;
    connection.warehouse = this.warehouse;
    connection.allowUnauthorized = this.allowUnauthorized;
    connection.requireEncryption = this.requireEncryption;
    connection.allowedAuthenticationProviders = this.allowedAuthenticationProviders;
    connection.allowedEncryptionProviders = this.allowedEncryptionProviders;
    connection.authenticationTimeoutMs = this.authenticationTimeoutMs;
    connection.inlineTensorLimit = this.inlineTensorLimit;
    connection.peerAddress = address;
    connection.startResponderHandshake(); // wait for the peer's Initialize
    connection.assign(socket);
    this.connections.add(connection);
    connection.onClose.add(() => this.releaseConnection(connection));
    return connection;
  }

  /** Close every live connection. */
  closeAll(): void {
    for (const connection of [...this.connections]) connection.close();
  }

  private registerConnection(connection: EpConnection, address: string | null): boolean {
    const configuration = this.warehouse.configuration.connections;
    if (
      configuration.maximumConnections > 0
      && this.connectionAddresses.size >= configuration.maximumConnections
    )
      return false;

    if (address != null) {
      const count = this.connectionCountsByAddress.get(address) ?? 0;
      if (
        configuration.maximumConnectionsPerIpAddress > 0
        && count >= configuration.maximumConnectionsPerIpAddress
      )
        return false;
      this.connectionCountsByAddress.set(address, count + 1);
    }
    this.connectionAddresses.set(connection, address);
    return true;
  }

  private releaseConnection(connection: EpConnection): void {
    this.connections.delete(connection);
    const address = this.connectionAddresses.get(connection);
    if (!this.connectionAddresses.delete(connection) || address == null) return;

    const count = this.connectionCountsByAddress.get(address) ?? 0;
    if (count <= 1) this.connectionCountsByAddress.delete(address);
    else this.connectionCountsByAddress.set(address, count - 1);
  }
}
