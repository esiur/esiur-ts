import { AsyncReply } from "../../core/AsyncReply.js";
import { AsyncException } from "../../core/AsyncException.js";
import type { DestroyedEvent } from "../../core/IDestructible.js";
import { NetworkBuffer } from "../NetworkBuffer.js";
import type { INetworkReceiver } from "../INetworkReceiver.js";
import { literalAddressOf } from "../ipAddress.js";
import type { ISocket } from "./ISocket.js";
import { SocketState } from "./SocketState.js";

type FetchLike = (input: string, init?: RequestInit) => Promise<Response>;

export interface HttpPollSocketOptions {
  /** `fetch` implementation (default: the global one). Useful for tests and custom agents. */
  fetch?: FetchLike;
  /** Extra headers sent with every request (for example an API key). */
  headers?: Record<string, string>;
  /** Consecutive transport failures tolerated before the connection is dropped. Default 3. */
  maximumRetries?: number;
  /** Delay before retrying a failed request, in milliseconds. Default 250. */
  retryDelayMs?: number;
}

/** How long telling the node of a close may take. */
const CLOSE_TIMEOUT_MS = 10_000;

/**
 * EP over plain HTTP requests (long polling): works wherever a request/response
 * pipeline is all that is available (shared hosting behind Apache/nginx/Passenger,
 * CDNs and proxies that drop WebSocket upgrades). Selected by an `http://` or
 * `https://` endpoint; the server side is `EpHttpHandler`.
 *
 * Upstream bytes travel in numbered `POST .../send` requests (one in flight at
 * a time, retried idempotently); downstream bytes arrive from `GET .../poll`
 * requests the server holds open until it has something to say.
 */
export class HttpPollSocket implements ISocket {
  state: SocketState = SocketState.Initial;
  receiver?: INetworkReceiver<ISocket>;
  /** The address in the URL, when it is a literal one. */
  remoteAddress: string | null = null;

  private readonly buffer = new NetworkBuffer();
  private readonly destroyHandlers: DestroyedEvent[] = [];
  private readonly fetchImpl: FetchLike;
  private readonly headers: Record<string, string>;
  private readonly maximumRetries: number;
  private readonly retryDelayMs: number;

  private sessionUrl = "";
  private abort = new AbortController();
  private outbound: Uint8Array[] = [];
  private sending = false;
  private sendSeq = 1;
  private ack = 0;
  private closeNotified = false;

  constructor(options: HttpPollSocketOptions = {}) {
    const fetchImpl = options.fetch ?? (globalThis.fetch?.bind(globalThis) as FetchLike | undefined);
    if (!fetchImpl)
      throw new Error("No fetch implementation is available for the HTTP transport.");
    this.fetchImpl = fetchImpl;
    this.headers = options.headers ?? {};
    this.maximumRetries = options.maximumRetries ?? 3;
    this.retryDelayMs = options.retryDelayMs ?? 250;
  }

  connect(url: string): AsyncReply<boolean> {
    const reply = new AsyncReply<boolean>();
    this.state = SocketState.Connecting;
    this.closeNotified = false;
    this.remoteAddress = literalAddressOf(url);

    (async () => {
      try {
        const base = url.replace(/[?#].*$/, "").replace(/\/+$/, "");
        const response = await this.fetchImpl(`${base}/open`, {
          method: "POST",
          headers: this.headers,
          signal: this.abort.signal,
        });
        if (!response.ok)
          throw new Error(`The EP HTTP endpoint refused the session (HTTP ${response.status}).`);
        const { session } = (await response.json()) as { session?: string };
        if (typeof session !== "string" || !/^[0-9a-f]{16,128}$/i.test(session))
          throw new Error("The EP HTTP endpoint returned an invalid session.");
        if (this.state !== SocketState.Connecting) return; // closed while connecting

        this.sessionUrl = `${base}/${session}`;
        this.state = SocketState.Established;
        reply.trigger(true);
        this.receiver?.networkConnect(this);
        void this.pollLoop();
      } catch (error) {
        this.state = SocketState.Closed;
        reply.triggerError(AsyncException.from(error));
      }
    })();

    return reply;
  }

  send(message: Uint8Array): void {
    if (this.state !== SocketState.Established) {
      this.transitionClosed();
      return;
    }
    if (message.length === 0) return;
    this.outbound.push(message.slice());
    if (!this.sending) void this.sendLoop();
  }

  close(): void {
    if (this.state === SocketState.Closed) return;
    const wasEstablished = this.state === SocketState.Established;
    this.state = SocketState.Closed;
    if (wasEstablished && this.sessionUrl) {
      // Best effort: tell the node so it can release the session immediately.
      void this.fetchImpl(this.sessionUrl, {
        method: "DELETE",
        headers: this.headers,
        signal: AbortSignal.timeout?.(CLOSE_TIMEOUT_MS),
      }).catch(() => {});
    }
    this.abort.abort();
    this.transitionClosed();
  }

  private async sendLoop(): Promise<void> {
    this.sending = true;
    try {
      while (this.outbound.length > 0 && this.state === SocketState.Established) {
        const chunks = this.outbound;
        this.outbound = [];
        let total = 0;
        for (const chunk of chunks) total += chunk.length;
        const body = new Uint8Array(total);
        let offset = 0;
        for (const chunk of chunks) {
          body.set(chunk, offset);
          offset += chunk.length;
        }

        const seq = this.sendSeq;
        const ok = await this.withRetries(async () => {
          const response = await this.fetchImpl(`${this.sessionUrl}/send`, {
            method: "POST",
            headers: {
              ...this.headers,
              "content-type": "application/octet-stream",
              "x-ep-seq": String(seq),
            },
            body: body as unknown as BodyInit,
            signal: this.abort.signal,
          });
          if (response.ok) return true;
          if (response.status >= 500) throw new Error(`HTTP ${response.status}`);
          return false; // 4xx: the session is gone or the request refused; do not retry
        });
        if (!ok) {
          this.close();
          return;
        }
        this.sendSeq++;
      }
    } finally {
      this.sending = false;
    }
  }

  private async pollLoop(): Promise<void> {
    while (this.state === SocketState.Established) {
      const proceed = await this.withRetries(async () => {
        const response = await this.fetchImpl(`${this.sessionUrl}/poll?ack=${this.ack}`, {
          method: "GET",
          headers: this.headers,
          signal: this.abort.signal,
        });
        if (response.status === 204) return true;
        if (response.status === 410 || response.status === 404 || response.status === 403)
          return false;
        if (!response.ok) throw new Error(`HTTP ${response.status}`);

        const last = Number(response.headers.get("x-ep-last"));
        const bytes = new Uint8Array(await response.arrayBuffer());
        if (!Number.isInteger(last) || last < 0) throw new Error("Missing X-EP-Last header.");
        if (last > this.ack) {
          this.ack = last;
          if (bytes.length > 0 && this.state === SocketState.Established) {
            this.buffer.write(bytes);
            this.receiver?.networkReceive(this, this.buffer);
          }
        }
        return true;
      });
      if (!proceed) break;
    }
    this.close();
  }

  /** Run `attempt`, retrying transport failures; resolves false when the session is over. */
  private async withRetries(attempt: () => Promise<boolean>): Promise<boolean> {
    let failures = 0;
    for (;;) {
      if (this.state !== SocketState.Established) return false;
      try {
        return await attempt();
      } catch {
        if (this.state !== SocketState.Established) return false;
        if (++failures > this.maximumRetries) return false;
        await new Promise((resolve) => setTimeout(resolve, this.retryDelayMs * failures));
      }
    }
  }

  private transitionClosed(): void {
    this.state = SocketState.Closed;
    if (this.closeNotified) return;
    this.closeNotified = true;
    this.receiver?.networkClose(this);
  }

  addDestroyHandler(handler: DestroyedEvent): void {
    this.destroyHandlers.push(handler);
  }

  removeDestroyHandler(handler: DestroyedEvent): void {
    const i = this.destroyHandlers.indexOf(handler);
    if (i >= 0) this.destroyHandlers.splice(i, 1);
  }

  destroy(): void {
    this.close();
    this.receiver = undefined;
    for (const h of this.destroyHandlers.slice()) h(this);
  }
}
