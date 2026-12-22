import { WSocket } from "../net/sockets/WSocket.js";
import { HttpSessionSocket } from "../net/sockets/HttpSessionSocket.js";
import { EpHost, type EpHostOptions } from "./EpHost.js";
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

/**
 * Serve a {@link Warehouse} from inside an HTTP pipeline instead of from a
 * port of its own, so Esiur can live where only HTTP is available: Node.js
 * apps on Plesk/cPanel (Passenger), behind Apache/nginx reverse proxies,
 * Express/Fastify/Connect stacks, and Cloudflare Workers.
 *
 * Two transports share one endpoint (`basePath`, default `/esiur`):
 *
 * - **WebSocket** (`Upgrade: websocket`, subprotocol `EP`): the same wire
 *   protocol as `EpServer`. Used when the host lets upgrades through.
 * - **HTTP long polling** (`POST {base}/open`, `POST {base}/{id}/send`,
 *   `GET {base}/{id}/poll`, `DELETE {base}/{id}`): the same EP bytes carried in
 *   ordinary requests, for hosts and proxies that cannot do WebSocket. Clients
 *   select it with an `http://` or `https://` endpoint.
 *
 * The routing core is runtime-neutral; adapters are {@link fetch} (Web
 * `Request`/`Response`: Workers, Deno, Bun, Node 18+ servers that speak fetch),
 * {@link nodeListener} (`http.createServer` / Express / Connect) and
 * {@link attachWebSocket} (Node `upgrade` events).
 */

export interface EpHttpHandlerOptions extends EpHostOptions {
  /** URL prefix the endpoint answers under. Default `/esiur`. */
  basePath?: string;
  /** Longest a poll request is held open waiting for output, in ms. Default 25 000 (under common 30-60 s proxy timeouts). */
  pollTimeoutMs?: number;
  /** A session with no request for this long is closed, in ms. Default 60 000. */
  sessionIdleTimeoutMs?: number;
  /** Output allowed to queue for a slow poller before its session is dropped. Default 8 MiB. */
  maximumQueuedBytes?: number;
  /** Largest accepted request body. Default: the larger of the parser packet and encryption record limits (8 MiB when both are unlimited). */
  maximumRequestBytes?: number;
  /** Origins allowed to call the endpoint cross-origin (browser clients on another domain), or `"*"`. Default none. */
  corsOrigins?: string[] | "*";
  /**
   * Take the client address from a header a reverse proxy sets. Enable only behind a proxy
   * you control; otherwise a client can spoof it to dodge the per-IP limits. Without it all
   * clients behind a reverse proxy look like one address (the proxy's) and share its limits.
   *
   * - `true`, or the number of proxies in front: the entry of `X-Forwarded-For` that the
   *   outermost of them added, counted from the right. What stands to its left came from the
   *   client and is not believed.
   * - a header name (`"cf-connecting-ip"`, `"x-real-ip"`): that header alone, for a proxy that
   *   overwrites it.
   */
  trustProxy?: boolean | number | string;
  /** Maximum WebSocket upgrade header bytes. `0` disables. Default 64 KiB. */
  maximumHeaderLength?: number;
  /** Maximum WebSocket upgrade header fields. `0` disables. Default 100. */
  maximumHeaderCount?: number;
}

/** A request, reduced to what routing needs. Adapters build these from their runtime's request type. */
export interface EpHttpRequest {
  method: string;
  /** Path without query string, percent-encoding intact. */
  pathname: string;
  query: URLSearchParams;
  header(name: string): string | null;
  /** Read the body, rejecting with a 413 {@link EpHttpError} past `limit` bytes. */
  readBody(limit: number): Promise<Uint8Array>;
  /** Peer address as seen by the runtime (before proxy headers). */
  remoteAddress: string | null;
  /** Aborts when the client goes away; releases a parked poll. */
  signal?: AbortSignal;
}

export interface EpHttpResponse {
  status: number;
  headers: Record<string, string>;
  body?: Uint8Array | string;
}

export class EpHttpError extends Error {
  constructor(readonly status: number, message: string) {
    super(message);
    this.name = "EpHttpError";
  }
}

interface Session {
  id: string;
  socket: HttpSessionSocket;
  idleTimer?: ReturnType<typeof setTimeout>;
}

const SESSION_ID = /^[0-9a-f]{32}$/;
const DEFAULT_MAXIMUM_REQUEST_BYTES = 8 * 1024 * 1024;

export class EpHttpHandler {
  readonly host: EpHost;
  readonly basePath: string;

  private readonly sessions = new Map<string, Session>();
  private readonly pollTimeoutMs: number;
  private readonly sessionIdleTimeoutMs: number;
  private readonly maximumQueuedBytes: number;
  private readonly maximumRequestBytes: number;
  private readonly corsOrigins: string[] | "*" | undefined;
  private readonly trustProxy: number | string;
  private readonly maximumHeaderLength: number;
  private readonly maximumHeaderCount: number;
  private websocketServers: { close(): void }[] = [];

  constructor(options: EpHttpHandlerOptions) {
    this.host = new EpHost(options);
    this.basePath = normalizeBasePath(options.basePath ?? "/esiur");
    this.pollTimeoutMs = nonNegative("pollTimeoutMs", options.pollTimeoutMs ?? 25_000);
    this.sessionIdleTimeoutMs = nonNegative(
      "sessionIdleTimeoutMs",
      options.sessionIdleTimeoutMs ?? 60_000,
    );
    this.maximumQueuedBytes = nonNegative(
      "maximumQueuedBytes",
      options.maximumQueuedBytes ?? 8 * 1024 * 1024,
    );
    const configuration = options.warehouse.configuration;
    this.maximumRequestBytes = nonNegative(
      "maximumRequestBytes",
      options.maximumRequestBytes
        ?? (Math.max(
          configuration.parser.maximumPacketSize,
          configuration.encryption.maximumRecordSize,
        ) || DEFAULT_MAXIMUM_REQUEST_BYTES),
    );
    this.corsOrigins = options.corsOrigins;
    const trust = options.trustProxy ?? false;
    if (typeof trust === "number" && (!Number.isInteger(trust) || trust < 0))
      throw new RangeError("trustProxy must be a number of proxies, a header name, or a boolean.");
    this.trustProxy = typeof trust === "boolean" ? Number(trust) : typeof trust === "string" ? trust.toLowerCase() : trust;
    this.maximumHeaderLength = nonNegative(
      "maximumHeaderLength",
      options.maximumHeaderLength ?? DEFAULT_MAXIMUM_HEADER_LENGTH,
    );
    this.maximumHeaderCount = nonNegative(
      "maximumHeaderCount",
      options.maximumHeaderCount ?? DEFAULT_MAXIMUM_HEADER_COUNT,
    );
  }

  /** Open HTTP sessions. */
  get sessionCount(): number {
    return this.sessions.size;
  }

  /** True when `pathname` is this endpoint's (so callers can route around it). */
  matches(pathname: string): boolean {
    return this.relativePath(pathname) != null;
  }

  /** Close every session and WebSocket attached through {@link attachWebSocket}. */
  close(): void {
    for (const session of [...this.sessions.values()]) this.dropSession(session);
    for (const server of this.websocketServers) server.close();
    this.websocketServers = [];
    this.host.closeAll();
  }

  // ---- routing core ------------------------------------------------------

  /** Answer `request`, or `null` when it is not addressed to this endpoint. */
  async handle(request: EpHttpRequest): Promise<EpHttpResponse | null> {
    const rest = this.relativePath(request.pathname);
    if (rest == null) return null;

    try {
      const response = await this.route(request, rest);
      return this.withCors(request, response);
    } catch (error) {
      const status = error instanceof EpHttpError ? error.status : 500;
      const message = error instanceof EpHttpError ? error.message : "Internal server error.";
      return this.withCors(request, text(status, message));
    }
  }

  private async route(request: EpHttpRequest, rest: string): Promise<EpHttpResponse> {
    const method = request.method.toUpperCase();
    if (method === "OPTIONS") return { status: 204, headers: {} };

    const segments = rest.split("/").filter((segment) => segment.length > 0);
    if (segments.length === 0) {
      if (method !== "GET" && method !== "HEAD") return text(405, "Method not allowed.", { allow: "GET, HEAD" });
      return json(200, { protocol: "EP", transports: ["websocket", "http-poll"] });
    }

    if (segments.length === 1 && segments[0] === "open") {
      if (method !== "POST") return text(405, "Method not allowed.", { allow: "POST" });
      return this.open(request);
    }

    const id = segments[0]!;
    if (!SESSION_ID.test(id)) return text(404, "Not found.");
    const session = this.sessions.get(id);

    if (segments.length === 1) {
      if (method !== "DELETE") return text(405, "Method not allowed.", { allow: "DELETE" });
      if (session) this.dropSession(session);
      return { status: 204, headers: {} };
    }
    if (segments.length !== 2) return text(404, "Not found.");

    if (!session) return text(410, "The session has ended.");
    if (segments[1] === "send") {
      if (method !== "POST") return text(405, "Method not allowed.", { allow: "POST" });
      return this.send(session, request);
    }
    if (segments[1] === "poll") {
      if (method !== "GET") return text(405, "Method not allowed.", { allow: "GET" });
      return this.poll(session, request);
    }
    return text(404, "Not found.");
  }

  private async open(request: EpHttpRequest): Promise<EpHttpResponse> {
    const address = this.clientAddress(request);
    const rejection = this.host.admitConnectionAttempt(address);
    if (rejection) return text(503, rejection);

    const socket = new HttpSessionSocket(this.maximumQueuedBytes);
    if (!this.host.accept(socket, address))
      return text(503, "EP connection admission limit reached.");

    const id = await randomSessionId();
    const session: Session = { id, socket };
    this.sessions.set(id, session);
    socket.onClosed = () => this.touch(session); // linger briefly so the peer can drain final output
    this.touch(session);
    return json(200, {
      session: id,
      pollTimeoutMs: this.pollTimeoutMs,
      idleTimeoutMs: this.sessionIdleTimeoutMs,
    });
  }

  private async send(session: Session, request: EpHttpRequest): Promise<EpHttpResponse> {
    const seq = Number(request.header("x-ep-seq"));
    if (!Number.isSafeInteger(seq) || seq < 1) return text(400, "A positive X-EP-Seq header is required.");

    const body = await request.readBody(this.maximumRequestBytes);
    this.touch(session);
    let result;
    try {
      result = session.socket.push(seq, body);
    } catch {
      this.dropSession(session);
      return text(400, "The request could not be processed.");
    }
    switch (result) {
      case "accepted":
      case "duplicate":
        return { status: 204, headers: {} };
      case "gap":
        return text(409, "A request is missing; the sequence cannot continue.");
      default:
        return text(410, "The session has ended.");
    }
  }

  private async poll(session: Session, request: EpHttpRequest): Promise<EpHttpResponse> {
    const ack = Number(request.query.get("ack") ?? 0);
    if (!Number.isSafeInteger(ack) || ack < 0) return text(400, "Invalid ack.");

    const onAbort = () => session.socket.cancelPoll();
    request.signal?.addEventListener("abort", onAbort, { once: true });
    const pending = session.socket.poll(ack, this.pollTimeoutMs);
    this.clearIdleTimer(session); // a parked poll is activity
    let result;
    try {
      result = await pending;
    } finally {
      request.signal?.removeEventListener("abort", onAbort);
    }

    if (result.kind === "closed") {
      this.dropSession(session);
      return text(410, "The session has ended.");
    }
    this.touch(session);
    if (result.kind === "empty") return { status: 204, headers: {} };
    return {
      status: 200,
      headers: { "content-type": "application/octet-stream", "x-ep-last": String(result.last) },
      body: result.data,
    };
  }

  // ---- sessions ----------------------------------------------------------

  private touch(session: Session): void {
    this.clearIdleTimer(session);
    if (session.socket.polling || this.sessionIdleTimeoutMs <= 0) return;
    session.idleTimer = setTimeout(() => this.dropSession(session), this.sessionIdleTimeoutMs);
    (session.idleTimer as { unref?: () => void }).unref?.();
  }

  private clearIdleTimer(session: Session): void {
    if (session.idleTimer) clearTimeout(session.idleTimer);
    session.idleTimer = undefined;
  }

  private dropSession(session: Session): void {
    this.clearIdleTimer(session);
    this.sessions.delete(session.id);
    session.socket.onClosed = undefined;
    session.socket.close();
    session.socket.cancelPoll();
  }

  // ---- helpers -----------------------------------------------------------

  private relativePath(pathname: string): string | null {
    if (pathname === this.basePath) return "";
    if (this.basePath === "") return pathname.startsWith("/") ? pathname : null;
    return pathname.startsWith(`${this.basePath}/`) ? pathname.slice(this.basePath.length) : null;
  }

  private clientAddress(request: EpHttpRequest): string | null {
    const trust = this.trustProxy;
    if (typeof trust === "string") {
      const named = request.header(trust)?.trim();
      if (named) return normalizeAddress(named);
    } else if (trust > 0) {
      // Each proxy appends the address it took the request from, so the last `trust` entries
      // are the proxies' own doing and everything before them is whatever the client sent.
      const entries = (request.header("x-forwarded-for") ?? "")
        .split(",")
        .map((entry) => entry.trim())
        .filter((entry) => entry !== "");
      const forwarded = entries[entries.length - trust];
      if (forwarded) return normalizeAddress(forwarded);
    }
    return normalizeAddress(request.remoteAddress);
  }

  private withCors(request: EpHttpRequest, response: EpHttpResponse): EpHttpResponse {
    const headers: Record<string, string> = { "cache-control": "no-store", ...response.headers };
    const origin = request.header("origin");
    const allowed = this.corsOrigins;
    if (origin && allowed && (allowed === "*" || allowed.includes(origin))) {
      headers["access-control-allow-origin"] = allowed === "*" ? "*" : origin;
      if (allowed !== "*") headers["vary"] = "Origin";
      headers["access-control-expose-headers"] = "x-ep-last";
      if (request.method.toUpperCase() === "OPTIONS") {
        headers["access-control-allow-methods"] = "GET, POST, DELETE, OPTIONS";
        headers["access-control-allow-headers"] =
          request.header("access-control-request-headers") ?? "content-type, x-ep-seq";
        headers["access-control-max-age"] = "600";
      }
    }
    return { ...response, headers };
  }

  // ---- Web fetch adapter (Cloudflare Workers, Deno, Bun, ...) -------------

  /**
   * Handle a Web `Request`. Returns a 404 `Response` when the request is not
   * addressed to this endpoint; check {@link matches} first to route around it.
   *
   * WebSocket upgrades are accepted on runtimes that expose Cloudflare's
   * `WebSocketPair`; elsewhere the upgrade is refused with 501 and clients
   * fall back to (or are pointed at) the HTTP transport.
   */
  async fetch(request: Request): Promise<Response> {
    const url = new URL(request.url);
    if (!this.matches(url.pathname)) return new Response("Not found.", { status: 404 });

    if (request.headers.get("upgrade")?.toLowerCase() === "websocket" && this.isEndpointRoot(url.pathname))
      return this.upgradeWithWebSocketPair(request);

    const response = await this.handle({
      method: request.method,
      pathname: url.pathname,
      query: url.searchParams,
      header: (name) => request.headers.get(name),
      readBody: (limit) => readWebBody(request, limit),
      remoteAddress: null,
      signal: request.signal,
    });
    return toWebResponse(response ?? text(404, "Not found."), request.method);
  }

  private isEndpointRoot(pathname: string): boolean {
    return this.relativePath(pathname)?.replace(/\/+$/, "") === "";
  }

  private upgradeWithWebSocketPair(request: Request): Response {
    const Pair = (globalThis as { WebSocketPair?: new () => Record<string, unknown> }).WebSocketPair;
    if (!Pair) return new Response("WebSocket upgrades are not available in this runtime.", { status: 501 });
    if (!requestedProtocols(request.headers.get("sec-websocket-protocol")).includes(EP_WEBSOCKET_SUBPROTOCOL))
      return new Response(`The '${EP_WEBSOCKET_SUBPROTOCOL}' WebSocket subprotocol is required.`, { status: 400 });
    if (!this.host.admitsOrigin(request.headers.get("origin")))
      return new Response("This origin may not connect.", { status: 403 });

    const address = this.clientAddress({
      header: (name) => request.headers.get(name),
      remoteAddress: null,
    } as EpHttpRequest);
    const rejection = this.host.admitConnectionAttempt(address);
    if (rejection) return new Response(rejection, { status: 503 });

    const pair = new Pair();
    const [client, server] = Object.values(pair) as [unknown, WebSocket & { accept(): void }];
    server.accept();
    if (!this.host.accept(new WSocket(server), address)) {
      server.close(1013, "EP connection admission limit reached.");
      return new Response("EP connection admission limit reached.", { status: 503 });
    }
    return new Response(null, {
      status: 101,
      webSocket: client,
      headers: { "sec-websocket-protocol": EP_WEBSOCKET_SUBPROTOCOL },
    } as ResponseInit);
  }

  // ---- Node adapters -----------------------------------------------------

  /**
   * A `(req, res, next?)` listener for `http.createServer`, Express, Connect or
   * Fastify's raw handler. Requests outside {@link basePath} go to `next()`, or
   * get a 404 when there is none. Under Express mounts (`app.use("/esiur", ...)`)
   * the original URL is used, so keep `basePath` equal to the mount path.
   */
  nodeListener(): (req: NodeRequest, res: NodeResponse, next?: (error?: unknown) => void) => void {
    return (req, res, next) => {
      // A request target Node accepts is not always one URL does ("//x:y"); thrown from this
      // listener it would end the process.
      const url = parseRequestTarget(req.originalUrl ?? req.url);
      if (!url) {
        res.writeHead(400, { "content-type": "text/plain; charset=utf-8" });
        res.end("Bad request.");
        return;
      }
      if (!this.matches(url.pathname)) {
        if (next) next();
        else {
          res.writeHead(404, { "content-type": "text/plain; charset=utf-8" });
          res.end("Not found.");
        }
        return;
      }

      const aborter = new AbortController();
      res.on("close", () => aborter.abort());
      this.handle({
        method: req.method ?? "GET",
        pathname: url.pathname,
        query: url.searchParams,
        header: (name) => {
          const value = req.headers[name.toLowerCase()];
          return Array.isArray(value) ? value.join(", ") : (value ?? null);
        },
        readBody: (limit) => readNodeBody(req, limit),
        remoteAddress: req.socket?.remoteAddress ?? null,
        signal: aborter.signal,
      }).then(
        (response) => writeNodeResponse(res, response ?? text(404, "Not found."), req.method),
        () => writeNodeResponse(res, text(500, "Internal server error."), req.method),
      );
    };
  }

  /**
   * Accept WebSocket upgrades for {@link basePath} on a Node `http.Server`
   * (needs the `ws` package). Other upgrade requests are left to other
   * listeners, or refused when there are none.
   */
  async attachWebSocket(server: NodeUpgradeServer): Promise<void> {
    const WebSocketServer = await getWebSocketServer("EpHttpHandler.attachWebSocket");
    const { warehouse } = this.host;
    const wss = new WebSocketServer({
      noServer: true,
      handleProtocols: selectEpSubprotocol,
      maxPayload: Math.max(
        warehouse.configuration.parser.maximumPacketSize,
        warehouse.configuration.encryption.maximumRecordSize,
      ) || undefined,
    });
    this.websocketServers.push({ close: () => wss.close() });

    server.on("upgrade", (req, socket, head) => {
      const url = parseRequestTarget(req.originalUrl ?? req.url);
      if (!url) return refuseUpgrade(socket, 400, "Bad Request");
      if (!this.isEndpointRoot(url.pathname) || !this.matches(url.pathname)) {
        if (server.listenerCount("upgrade") <= 1) refuseUpgrade(socket, 404, "Not Found");
        return;
      }

      const headerCount = Math.floor(req.rawHeaders.length / 2);
      if (this.maximumHeaderCount > 0 && headerCount > this.maximumHeaderCount)
        return refuseUpgrade(socket, 431, "Request Header Fields Too Large");
      if (this.maximumHeaderLength > 0 && upgradeHeaderLength(req.rawHeaders) > this.maximumHeaderLength)
        return refuseUpgrade(socket, 431, "Request Header Fields Too Large");
      if (!requestedProtocols(req.headers["sec-websocket-protocol"]).includes(EP_WEBSOCKET_SUBPROTOCOL))
        return refuseUpgrade(socket, 400, "Bad Request");
      const origin = req.headers["origin"];
      if (!this.host.admitsOrigin(Array.isArray(origin) ? origin[0] : origin))
        return refuseUpgrade(socket, 403, "Forbidden");

      const address = this.clientAddress({
        header: (name) => {
          const value = req.headers[name.toLowerCase()];
          return Array.isArray(value) ? value.join(", ") : (value ?? null);
        },
        remoteAddress: req.socket?.remoteAddress ?? null,
      } as EpHttpRequest);
      if (this.host.admitConnectionAttempt(address)) return refuseUpgrade(socket, 503, "Service Unavailable");

      wss.handleUpgrade(req as never, socket as never, head as never, (raw) => {
        if (!this.host.accept(new WSocket(raw as unknown as WebSocket), address))
          raw.close(1013, "EP connection admission limit reached.");
      });
    });
  }
}

/** The URL of a Node request target, or null when it is not one. */
function parseRequestTarget(target: string | undefined): URL | null {
  try {
    return new URL(target ?? "/", "http://localhost");
  } catch {
    return null;
  }
}

// ---- Node convenience server ----------------------------------------------

export interface EpHttpServerOptions extends EpHttpHandlerOptions {
  /**
   * Port, or a pipe/socket path. Under Passenger (Plesk, cPanel) use
   * `process.env.PORT ?? 3000`; Passenger substitutes its own socket. Default 3000.
   */
  port?: number | string;
  /** Interface to bind (default: all). */
  listenHost?: string;
  /** Also accept WebSocket upgrades (needs `ws`). Default true. */
  websocket?: boolean;
}

/**
 * A ready-made Node HTTP server hosting EP on {@link EpHttpHandler}'s endpoint
 * (and a small JSON health response at `GET {basePath}`). Applications that
 * already own an HTTP server should use {@link EpHttpHandler} directly.
 */
export class EpHttpServer {
  private constructor(
    readonly handler: EpHttpHandler,
    readonly server: NodeHttpServer,
  ) {}

  static async listen(options: EpHttpServerOptions): Promise<EpHttpServer> {
    const { createServer } = await getHttpModule();
    const handler = new EpHttpHandler(options);
    const server = createServer(handler.nodeListener() as never) as unknown as NodeHttpServer;
    if (options.websocket ?? true) await handler.attachWebSocket(server);

    await new Promise<void>((resolve, reject) => {
      server.once("error", reject);
      const port = options.port ?? 3000;
      if (options.listenHost && typeof port === "number")
        server.listen(port, options.listenHost, () => resolve());
      else server.listen(port, () => resolve());
    });
    return new EpHttpServer(handler, server);
  }

  /** The bound port (useful when listening on port 0); 0 for pipe/socket listeners. */
  get port(): number {
    const address = this.server.address();
    return typeof address === "object" && address ? address.port : 0;
  }

  /** Stop accepting requests and end every session and connection. */
  close(): Promise<void> {
    this.handler.close();
    return new Promise<void>((resolve) => {
      this.server.close(() => resolve());
      this.server.closeAllConnections?.();
    });
  }
}

/** The slice of Node's `IncomingMessage` the adapter reads. */
export interface NodeRequest {
  method?: string;
  url?: string;
  originalUrl?: string;
  headers: Record<string, string | string[] | undefined>;
  socket?: { remoteAddress?: string };
  rawHeaders?: string[];
  on(event: "data", listener: (chunk: Uint8Array) => void): unknown;
  on(event: "end", listener: () => void): unknown;
  on(event: "error", listener: (error: Error) => void): unknown;
  destroy?(): unknown;
}

/** The slice of Node's `ServerResponse` the adapter writes. */
export interface NodeResponse {
  writeHead(status: number, headers: Record<string, string>): unknown;
  end(body?: Uint8Array | string): unknown;
  on(event: "close", listener: () => void): unknown;
}

/** The slice of Node's `http.Server` {@link EpHttpHandler.attachWebSocket} needs. */
export interface NodeUpgradeServer {
  on(
    event: "upgrade",
    listener: (
      req: NodeRequest & { rawHeaders: string[] },
      socket: NodeUpgradeSocket,
      head: Uint8Array,
    ) => void,
  ): unknown;
  listenerCount(event: "upgrade"): number;
}

interface NodeUpgradeSocket {
  write(data: string): unknown;
  destroy(): unknown;
}

interface NodeHttpServer extends NodeUpgradeServer {
  listen(...args: unknown[]): unknown;
  once(event: "error", listener: (error: Error) => void): unknown;
  address(): { port: number } | string | null;
  close(callback?: () => void): unknown;
  closeAllConnections?(): void;
}

// ---- small utilities ---------------------------------------------------------

function normalizeBasePath(value: string): string {
  const trimmed = value.trim().replace(/\/+$/, "");
  if (trimmed === "") return "";
  if (!trimmed.startsWith("/")) throw new Error(`basePath must start with '/': ${value}`);
  return trimmed;
}

function nonNegative(name: string, value: number): number {
  if (!Number.isFinite(value) || value < 0)
    throw new RangeError(`${name} must be a non-negative finite number.`);
  return value;
}

function text(status: number, message: string, headers: Record<string, string> = {}): EpHttpResponse {
  return { status, headers: { "content-type": "text/plain; charset=utf-8", ...headers }, body: message };
}

function json(status: number, value: unknown): EpHttpResponse {
  return { status, headers: { "content-type": "application/json" }, body: JSON.stringify(value) };
}

// In the loaders below the `import()` must stay directly inside the `try`: React
// Native's bundler resolves every import at build time and tolerates a missing
// module only there.

async function getHttpModule(): Promise<typeof import("node:http")> {
  try {
    return await import("node:http");
  } catch (error) {
    throw new Error(
      "EpHttpServer requires Node.js — the 'node:http' module is unavailable in this environment.",
      { cause: error },
    );
  }
}

async function getNodeCrypto(): Promise<typeof import("node:crypto")> {
  try {
    return await import("node:crypto");
  } catch (error) {
    throw new Error(
      "EpHttpHandler requires the Web Crypto API or Node.js — the 'node:crypto' module is unavailable in this environment.",
      { cause: error },
    );
  }
}

async function randomSessionId(): Promise<string> {
  const bytes = new Uint8Array(16);
  const webCrypto = (globalThis as { crypto?: Crypto }).crypto;
  if (webCrypto?.getRandomValues) webCrypto.getRandomValues(bytes);
  else (await getNodeCrypto()).randomFillSync(bytes); // Node 18 without global crypto
  return Array.from(bytes, (byte) => byte.toString(16).padStart(2, "0")).join("");
}

async function readWebBody(request: Request, limit: number): Promise<Uint8Array> {
  const declared = Number(request.headers.get("content-length"));
  if (limit > 0 && Number.isFinite(declared) && declared > limit)
    throw new EpHttpError(413, "The request body is too large.");
  if (!request.body) return new Uint8Array(0);

  const reader = request.body.getReader();
  const chunks: Uint8Array[] = [];
  let total = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    total += value.length;
    if (limit > 0 && total > limit) {
      await reader.cancel().catch(() => {});
      throw new EpHttpError(413, "The request body is too large.");
    }
    chunks.push(value);
  }
  return concat(chunks, total);
}

function readNodeBody(req: NodeRequest, limit: number): Promise<Uint8Array> {
  return new Promise<Uint8Array>((resolve, reject) => {
    const declared = Number(req.headers["content-length"]);
    if (limit > 0 && Number.isFinite(declared) && declared > limit) {
      reject(new EpHttpError(413, "The request body is too large."));
      return;
    }
    const chunks: Uint8Array[] = [];
    let total = 0;
    let failed = false;
    req.on("data", (chunk) => {
      if (failed) return;
      total += chunk.length;
      if (limit > 0 && total > limit) {
        failed = true;
        reject(new EpHttpError(413, "The request body is too large."));
        return;
      }
      chunks.push(chunk);
    });
    req.on("end", () => {
      if (!failed) resolve(concat(chunks, total));
    });
    req.on("error", (error) => {
      failed = true;
      reject(error);
    });
  });
}

function concat(chunks: Uint8Array[], total: number): Uint8Array {
  if (chunks.length === 1) return chunks[0]!;
  const result = new Uint8Array(total);
  let offset = 0;
  for (const chunk of chunks) {
    result.set(chunk, offset);
    offset += chunk.length;
  }
  return result;
}

function toWebResponse(response: EpHttpResponse, method: string): Response {
  const empty = response.status === 204 || method.toUpperCase() === "HEAD";
  return new Response(empty ? null : (response.body as BodyInit | undefined) ?? null, {
    status: response.status,
    headers: response.headers,
  });
}

function writeNodeResponse(res: NodeResponse, response: EpHttpResponse, method = "GET"): void {
  const empty = response.status === 204 || method.toUpperCase() === "HEAD";
  const headers = { ...response.headers };
  if (!empty && response.body != null)
    headers["content-length"] = String(
      typeof response.body === "string" ? new TextEncoder().encode(response.body).length : response.body.length,
    );
  res.writeHead(response.status, headers);
  res.end(empty ? undefined : response.body);
}

function refuseUpgrade(socket: NodeUpgradeSocket, status: number, reason: string): void {
  socket.write(`HTTP/1.1 ${status} ${reason}\r\nConnection: close\r\nContent-Length: 0\r\n\r\n`);
  socket.destroy();
}
