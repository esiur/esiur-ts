import type { Warehouse } from "../resource/Warehouse.js";
import { WSocket } from "../net/sockets/WSocket.js";
import type { EpConnection } from "./EpConnection.js";
import type { IAuthenticationProvider } from "../security/IAuthenticationProvider.js";
import type { VerifyClientCallbackAsync } from "ws";
import { ESIUR_DEFAULT_PORT } from "./EpProtocol.js";
import { EpHost } from "./EpHost.js";
import {
  DEFAULT_MAXIMUM_HEADER_COUNT,
  DEFAULT_MAXIMUM_HEADER_LENGTH,
  EP_WEBSOCKET_SUBPROTOCOL,
  getWebSocketServer,
  normalizeAddress,
  requestedProtocols,
  selectEpSubprotocol,
  upgradeHeaderLength,
} from "./wsUpgrade.js";

export interface EpServerOptions {
  /** Port to listen on (default 51018; 0 = an ephemeral port). */
  port?: number;
  /** Host interface (default: all). */
  host?: string;
  /** Warehouse whose resources are served to connecting peers. */
  warehouse: Warehouse;
  /** Accept anonymous (None-mode) peers. Default false. */
  allowUnauthorized?: boolean;
  /** Refuse a peer that does not ask for an encrypted session. Default false. */
  requireEncryption?: boolean;
  /**
   * The authentication protocols a peer may choose. Default: every registered one but
   * `password-sha3-v1`, which is accepted only when it is listed here.
   */
  allowedAuthenticationProviders?: readonly string[];
  /** The encryption providers a peer may choose. Default: every registered one. */
  allowedEncryptionProviders?: readonly string[];
  /**
   * The origins whose pages may open a WebSocket to this server (`https://app.example.com`).
   * Default: any. A client that sends no `Origin`, which is any that is not a browser, is
   * accepted whatever the list.
   */
  allowedOrigins?: readonly string[];
  /** Optional authentication provider to register on the served warehouse. */
  authenticationProvider?: IAuthenticationProvider;
  /** Maximum WebSocket upgrade header bytes. `0` disables. Default 64 KiB. */
  maximumHeaderLength?: number;
  /** Maximum WebSocket upgrade header fields. `0` disables. Default 100. */
  maximumHeaderCount?: number;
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
 * A WebSocket server that hosts a {@link Warehouse}'s resources for remote peers
 * (the TypeScript analogue of C# `DistributedServer`/`EpServer`). Node-only: it
 * dynamically imports `ws`, so importing this module does not pull `ws` into a
 * browser bundle.
 *
 * It owns its listening port. To serve EP from an existing HTTP pipeline
 * (shared hosting, Passenger, Cloudflare Workers) use `EpHttpHandler` instead.
 */
export class EpServer {
  private readonly host: EpHost;
  private wss: any;
  private constructor(readonly warehouse: Warehouse, host: EpHost) {
    this.host = host;
  }

  /** Live client connections. */
  get connections(): Set<EpConnection> {
    return this.host.connections;
  }

  /** Start listening and accepting connections bound to `warehouse`. */
  static async listen(options: EpServerOptions): Promise<EpServer> {
    const port = options.port ?? ESIUR_DEFAULT_PORT;
    if (!Number.isInteger(port) || port < 0 || port > 65535)
      throw new RangeError("EpServer.listen port must be from 0 through 65535.");

    const maximumHeaderLength = options.maximumHeaderLength
      ?? DEFAULT_MAXIMUM_HEADER_LENGTH;
    const maximumHeaderCount = options.maximumHeaderCount
      ?? DEFAULT_MAXIMUM_HEADER_COUNT;
    for (const [name, value] of Object.entries({ maximumHeaderLength, maximumHeaderCount }))
      if (!Number.isFinite(value) || value < 0)
        throw new RangeError(`${name} must be a non-negative finite number.`);

    const host = new EpHost({
      warehouse: options.warehouse,
      allowUnauthorized: options.allowUnauthorized,
      requireEncryption: options.requireEncryption,
      allowedAuthenticationProviders: options.allowedAuthenticationProviders,
      allowedEncryptionProviders: options.allowedEncryptionProviders,
      allowedOrigins: options.allowedOrigins,
      authenticationProvider: options.authenticationProvider,
      authenticationTimeoutMs: options.authenticationTimeoutMs,
      inlineTensorLimit: options.inlineTensorLimit,
    });
    const server = new EpServer(options.warehouse, host);

    const WebSocketServer = await getWebSocketServer("EpServer");
    const verifyClient: VerifyClientCallbackAsync = (info, callback) => {
      const headerCount = Math.floor(info.req.rawHeaders.length / 2);
      const headerLength = upgradeHeaderLength(info.req.rawHeaders);
      if (maximumHeaderCount > 0 && headerCount > maximumHeaderCount) {
        callback(false, 431, "Too many WebSocket upgrade headers.");
        return;
      }
      if (maximumHeaderLength > 0 && headerLength > maximumHeaderLength) {
        callback(false, 431, "WebSocket upgrade headers are too large.");
        return;
      }
      if (!host.admitsOrigin(info.origin)) {
        callback(false, 403, "This origin may not connect.");
        return;
      }
      const protocols = requestedProtocols(info.req.headers["sec-websocket-protocol"]);
      if (!protocols.includes(EP_WEBSOCKET_SUBPROTOCOL)) {
        callback(false, 400, `The '${EP_WEBSOCKET_SUBPROTOCOL}' WebSocket subprotocol is required.`);
        return;
      }

      const rejection = host.admitConnectionAttempt(
        normalizeAddress(info.req.socket.remoteAddress),
      );
      if (rejection) callback(false, 503, rejection);
      else callback(true);
    };

    const wss = new WebSocketServer({
      port,
      host: options.host,
      verifyClient,
      handleProtocols: selectEpSubprotocol,
      maxPayload: Math.max(
        options.warehouse.configuration.parser.maximumPacketSize,
        options.warehouse.configuration.encryption.maximumRecordSize,
      ) || undefined,
    });
    server.wss = wss;

    await new Promise<void>((resolve, reject) => {
      wss.once("listening", () => resolve());
      wss.once("error", reject);
    });

    wss.on("connection", (raw, request) => {
      const address = normalizeAddress(request?.socket?.remoteAddress);
      if (!host.accept(new WSocket(raw as unknown as WebSocket), address))
        raw.close(1013, "EP connection admission limit reached.");
    });

    return server;
  }

  /** The bound port (useful when listening on port 0). */
  get port(): number {
    const addr = this.wss.address();
    return typeof addr === "object" && addr ? addr.port : 0;
  }

  /** Stop the server and close all connections. */
  close(): Promise<void> {
    return new Promise<void>((resolve) => this.wss.close(() => resolve()));
  }
}
