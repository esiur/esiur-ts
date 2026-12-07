import { AsyncReply } from "../../core/AsyncReply.js";
import { AsyncException } from "../../core/AsyncException.js";
import type { DestroyedEvent } from "../../core/IDestructible.js";
import { NetworkBuffer } from "../NetworkBuffer.js";
import type { INetworkReceiver } from "../INetworkReceiver.js";
import type { ISocket } from "./ISocket.js";
import { SocketState } from "./SocketState.js";

export type HttpSessionPollResult =
  | { kind: "data"; last: number; data: Uint8Array }
  | { kind: "empty" }
  | { kind: "closed" };

export type HttpSessionPushResult = "accepted" | "duplicate" | "gap" | "closed";

interface OutboundChunk {
  seq: number;
  data: Uint8Array;
}

/**
 * Server half of the EP-over-HTTP long-poll transport. The peer never holds a
 * connection of its own: it POSTs request bytes ({@link push}) and collects the
 * node's output with repeated {@link poll} calls. Each direction is a numbered,
 * acknowledged byte stream, so a lost or retried HTTP request can neither lose
 * nor duplicate EP bytes.
 */
export class HttpSessionSocket implements ISocket {
  state: SocketState = SocketState.Established;
  receiver?: INetworkReceiver<ISocket>;

  private readonly buffer = new NetworkBuffer();
  private readonly destroyHandlers: DestroyedEvent[] = [];
  private outbound: OutboundChunk[] = [];
  private queuedBytes = 0;
  private nextOutboundSeq = 1;
  private nextInboundSeq = 1;
  private waiter?: (result: HttpSessionPollResult) => void;
  private waiterTimer?: ReturnType<typeof setTimeout>;
  private closeNotified = false;

  /** Called once when the session ends (either side). */
  onClosed?: () => void;

  constructor(
    /** Outbound bytes allowed to wait for a poll before the session is dropped. */
    private readonly maximumQueuedBytes = 8 * 1024 * 1024,
  ) {}

  /** True while a poll request is parked waiting for output. */
  get polling(): boolean {
    return this.waiter != null;
  }

  connect(_url: string): AsyncReply<boolean> {
    const reply = new AsyncReply<boolean>();
    reply.triggerError(
      new AsyncException(new Error("A server-side HTTP session socket cannot dial out.")),
    );
    return reply;
  }

  /** Queue `message` for the peer's next poll. */
  send(message: Uint8Array): void {
    if (this.state !== SocketState.Established) return;
    if (message.length === 0) return;
    if (this.queuedBytes + message.length > this.maximumQueuedBytes) {
      this.close();
      return;
    }
    this.outbound.push({ seq: this.nextOutboundSeq++, data: message.slice() });
    this.queuedBytes += message.length;
    this.wake();
  }

  /**
   * Accept request bytes numbered `seq`. A `seq` already consumed is a client
   * retry and is acknowledged without being applied again; a `seq` ahead of the
   * expected one means a request was lost and is refused so the client can
   * resynchronize (or give up).
   */
  push(seq: number, bytes: Uint8Array): HttpSessionPushResult {
    if (this.state === SocketState.Closed) return "closed";
    if (seq < this.nextInboundSeq) return "duplicate";
    if (seq > this.nextInboundSeq) return "gap";
    this.nextInboundSeq++;
    if (bytes.length > 0) {
      this.buffer.write(bytes);
      this.receiver?.networkReceive(this, this.buffer);
    }
    return "accepted";
  }

  /**
   * Collect output. `ack` is the highest chunk the peer has fully processed;
   * chunks after it are (re)delivered. Resolves with data as soon as any is
   * available, with `empty` after `timeoutMs`, or `closed` once the session is
   * over and drained. A newer poll supersedes a parked one.
   */
  poll(ack: number, timeoutMs: number): Promise<HttpSessionPollResult> {
    this.acknowledge(ack);
    this.releaseWaiter({ kind: "empty" });

    const ready = this.collect();
    if (ready) return Promise.resolve(ready);

    return new Promise<HttpSessionPollResult>((resolve) => {
      this.waiter = resolve;
      this.waiterTimer = setTimeout(() => this.releaseWaiter({ kind: "empty" }), timeoutMs);
      (this.waiterTimer as { unref?: () => void }).unref?.();
    });
  }

  /** Release a parked poll as empty (the peer's HTTP request went away). */
  cancelPoll(): void {
    this.releaseWaiter({ kind: "empty" });
  }

  close(): void {
    if (this.state === SocketState.Closed) return;
    this.state = SocketState.Closed;
    this.wake();
    this.notifyClosed();
  }

  /** True once closed and every queued byte has been handed to the peer. */
  get drained(): boolean {
    return this.state === SocketState.Closed && this.outbound.length === 0;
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

  private notifyClosed(): void {
    if (this.closeNotified) return;
    this.closeNotified = true;
    this.receiver?.networkClose(this);
    this.onClosed?.();
  }

  private acknowledge(ack: number): void {
    if (!(ack > 0) || this.outbound.length === 0) return;
    let dropped = 0;
    while (this.outbound.length > dropped && this.outbound[dropped]!.seq <= ack)
      this.queuedBytes -= this.outbound[dropped++]!.data.length;
    if (dropped > 0) this.outbound.splice(0, dropped);
  }

  /** Everything not yet acknowledged, as one body; `closed` when nothing is left to say. */
  private collect(): HttpSessionPollResult | null {
    if (this.outbound.length > 0) {
      let total = 0;
      for (const chunk of this.outbound) total += chunk.data.length;
      const data = new Uint8Array(total);
      let offset = 0;
      for (const chunk of this.outbound) {
        data.set(chunk.data, offset);
        offset += chunk.data.length;
      }
      return { kind: "data", last: this.outbound[this.outbound.length - 1]!.seq, data };
    }
    if (this.state === SocketState.Closed) return { kind: "closed" };
    return null;
  }

  private wake(): void {
    if (!this.waiter) return;
    const ready = this.collect();
    if (ready) this.releaseWaiter(ready);
  }

  private releaseWaiter(result: HttpSessionPollResult): void {
    const waiter = this.waiter;
    if (!waiter) return;
    this.waiter = undefined;
    if (this.waiterTimer) clearTimeout(this.waiterTimer);
    this.waiterTimer = undefined;
    waiter(result);
  }
}
