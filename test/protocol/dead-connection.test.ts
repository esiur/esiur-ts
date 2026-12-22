import { createServer, type Socket } from "node:net";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AsyncReply } from "../../src/core/AsyncReply.js";
import type { AsyncException } from "../../src/core/AsyncException.js";
import { ExceptionCode } from "../../src/core/ExceptionCode.js";
import { merge, stringToBytes } from "../../src/data/DC.js";
import { t } from "../../src/data/descriptors.js";
import type { INetworkReceiver } from "../../src/net/INetworkReceiver.js";
import { NetworkBuffer } from "../../src/net/NetworkBuffer.js";
import { EpFeature } from "../../src/net/packets/EpAuthPacketHeader.js";
import { EpPacketRequest } from "../../src/net/packets/EpPacketRequest.js";
import type { ISocket } from "../../src/net/sockets/ISocket.js";
import { SocketState } from "../../src/net/sockets/SocketState.js";
import { TcpSocket } from "../../src/net/sockets/TcpSocket.js";
import { EpConnection, type EpConnectionOptions } from "../../src/protocol/EpConnection.js";
import { KeepAlive } from "../../src/protocol/EpKeepAlive.js";
import { EpHost } from "../../src/protocol/EpHost.js";
import { Export } from "../../src/resource/decorators.js";
import { Resource } from "../../src/resource/Resource.js";
import { Warehouse } from "../../src/resource/Warehouse.js";
import { AuthenticationMode } from "../../src/security/AuthenticationMode.js";
import { EncryptionMode } from "../../src/security/EncryptionMode.js";
import { AesEncryptionProvider } from "../../src/security/cryptography/AesEncryptionProvider.js";
import {
  IdentityPassword,
  PasswordAuthenticationHandler,
  PasswordAuthenticationProvider,
  PasswordHash,
} from "../../src/security/providers/index.js";
import { MemoryStore } from "../../src/stores/MemoryStore.js";

class Counter extends Resource {
  @Export(t.i32) accessor counts = 0;

  /** Never answers. */
  @Export(t.i32)
  hang(): Promise<number> {
    return new Promise(() => {});
  }

  @Export(t.string, [t.string])
  echo(text: string): string {
    return text;
  }
}

const PASSWORD = stringToBytes("dead password");
const SALT = Uint8Array.of(1, 2, 3);

class Account extends PasswordAuthenticationProvider {
  override getSelfIdentityAndCredential(): IdentityPassword {
    return new IdentityPassword("alice", PASSWORD);
  }
  override getSelfCredential(): Uint8Array {
    return PASSWORD;
  }
  override getHostedAccountCredential(): PasswordHash {
    return new PasswordHash(PasswordAuthenticationHandler.computeSha3(merge(PASSWORD, SALT)), SALT);
  }
}

/**
 * One end of an in-memory wire. Like Chrome's WebSocket, `close()` raises no close by itself: the
 * peer has to answer, and on a dead wire nobody does.
 */
class WireSocket implements ISocket {
  state = SocketState.Initial;
  receiver?: INetworkReceiver<ISocket>;
  bufferedAmount = 0;
  peer?: WireSocket;
  /** A wire that lost its peer without a close: what is sent from now on goes nowhere. */
  dead = false;
  closeCalls = 0;
  readonly sent: Uint8Array[] = [];
  private readonly buffer = new NetworkBuffer();

  constructor(private readonly dial?: (socket: WireSocket) => void) {}

  connect(): AsyncReply<boolean> {
    const reply = new AsyncReply<boolean>();
    this.state = SocketState.Connecting;
    queueMicrotask(() => {
      if (this.state !== SocketState.Connecting || this.dead) return;
      this.state = SocketState.Established;
      this.dial?.(this);
      reply.trigger(true);
      this.receiver?.networkConnect(this);
    });
    return reply;
  }

  send(message: Uint8Array): void {
    if (this.state !== SocketState.Established) return;
    const copy = message.slice();
    this.sent.push(copy);
    if (this.dead) return;
    const peer = this.peer;
    queueMicrotask(() => peer?.deliver(copy));
  }

  deliver(bytes: Uint8Array): void {
    if (this.dead) return;
    this.buffer.write(bytes);
    this.receiver?.networkReceive(this, this.buffer);
  }

  /** The peer's answer to a close, or its own close. */
  raiseClose(): void {
    this.state = SocketState.Closed;
    this.receiver?.networkClose(this);
  }

  close(): void {
    this.closeCalls++;
    if (this.state === SocketState.Closed) return;
    this.state = SocketState.Closed;
    const peer = this.peer;
    if (!this.dead && peer)
      queueMicrotask(() => {
        peer.raiseClose();
        this.raiseClose();
      });
  }

  addDestroyHandler(): void {}
  removeDestroyHandler(): void {}
  destroy(): void {
    this.close();
    this.receiver = undefined;
  }
}

/** A node, and clients whose sockets are in-memory wires to it. */
async function network() {
  const warehouse = new Warehouse();
  const counter = new Counter();
  await warehouse.put("sys", new MemoryStore());
  await warehouse.put("sys/counter", counter);
  warehouse.registerAuthenticationProvider(new Account());
  warehouse.registerEncryptionProvider(new AesEncryptionProvider());
  await warehouse.open();
  const host = new EpHost({ allowedAuthenticationProviders: ["password-sha3-v1"], allowUnauthorized: true, warehouse });
  const wires: WireSocket[] = [];
  const plan = {
    /** Connects nowhere: the transport never opens. */
    blackhole: false,
    /** Opens the transport, and the peer says nothing. */
    mute: false,
  };
  vi.spyOn(EpConnection.prototype as unknown as { createClientSocket(): Promise<ISocket> }, "createClientSocket")
    .mockImplementation(async () => {
      const client = new WireSocket((socket) => {
        if (plan.mute) return;
        const server = new WireSocket();
        server.state = SocketState.Established;
        server.peer = socket;
        socket.peer = server;
        host.accept(server, null);
      });
      client.dead = plan.blackhole;
      wires.push(client);
      return client;
    });
  return {
    host,
    counter,
    wires,
    plan,
    async connect(options: EpConnectionOptions = {}) {
      const local = new Warehouse();
      local.registerEncryptionProvider(new AesEncryptionProvider());
      return await EpConnection.connect("ws://127.0.0.1:1", local, {
        autoReconnect: true,
        reconnectBackoff: { initialDelay: 1_000, jitter: 0 },
        ...options,
      });
    },
  };
}

const outcome = (work: PromiseLike<unknown>): { error?: AsyncException; settled: boolean } => {
  const result: { error?: AsyncException; settled: boolean } = { settled: false };
  work.then(
    () => (result.settled = true),
    (error: unknown) => {
      result.settled = true;
      result.error = error as AsyncException;
    },
  );
  return result;
};

const keepAlives = (wire: WireSocket): number =>
  wire.sent.filter((bytes) => (bytes[0] & 0x3f) === EpPacketRequest.KeepAlive && (bytes[0] & 0xc0) === 0x40).length;

beforeEach(() => void vi.useFakeTimers());
afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

describe("a connection that died without closing", () => {
  it("is found by a missed keep-alive, fails what is pending, and reconnects", async () => {
    const net = await network();
    const client = await net.connect();
    const counter = (await client.get("sys/counter")) as unknown as { counts: number; hang(): PromiseLike<number> };
    const pending = outcome(counter.hang());
    await vi.advanceTimersByTimeAsync(0);
    net.wires[0].dead = true;

    await vi.advanceTimersByTimeAsync(10 * 60_000);
    expect(pending.error?.code).toBe(ExceptionCode.HostNotReachable);
    expect(client.reconnectCount).toBe(1);
    expect(client.state).toBe("ready");
    net.counter.counts = 7;
    await vi.advanceTimersByTimeAsync(10);
    expect(counter.counts).toBe(7);
    client.close();
  });

  it("settles at once when the transport is closed here and the peer never answers the close", async () => {
    const net = await network();
    const client = await net.connect();
    const counter = (await client.get("sys/counter")) as unknown as { hang(): PromiseLike<number> };
    const pending = outcome(counter.hang());
    const closed = vi.fn();
    client.onClose.add(closed);
    net.wires[0].dead = true;

    client.close();
    expect(client.state).toBe("closed");
    expect(pending.error?.code).toBe(ExceptionCode.HostNotReachable);
    expect(closed).toHaveBeenCalledTimes(1);
    // The browser gives up on the peer at last: nothing happens twice.
    net.wires[0].raiseClose();
    expect(closed).toHaveBeenCalledTimes(1);
    await vi.advanceTimersByTimeAsync(60_000);
    expect(client.state).toBe("closed");
    expect(net.wires).toHaveLength(1);
  });

  it("is replaced by reconnect() while ready: the old socket closes and its requests fail first", async () => {
    const net = await network();
    const client = await net.connect();
    const counter = (await client.get("sys/counter")) as unknown as { counts: number; hang(): PromiseLike<number> };
    const pending = outcome(counter.hang());
    const states: string[] = [];
    client.onStateChange.add((change) => states.push(change.state));
    net.wires[0].dead = true;

    const reply = client.reconnect();
    expect(net.wires[0].closeCalls).toBeGreaterThan(0);
    expect(pending.error?.code).toBe(ExceptionCode.HostNotReachable);
    await vi.advanceTimersByTimeAsync(10);
    expect(await reply).toBe(true);
    expect(states).toEqual(["connecting", "ready"]);
    expect(net.wires).toHaveLength(2);

    // The abandoned socket comes back to life late: the new session is not touched.
    net.wires[0].dead = false;
    net.wires[0].deliver(Uint8Array.of(0xff, 0xff, 0xff));
    net.wires[0].raiseClose();
    await vi.advanceTimersByTimeAsync(10);
    expect(client.state).toBe("ready");
    net.counter.counts = 3;
    await vi.advanceTimersByTimeAsync(10);
    expect(counter.counts).toBe(3);
    client.close();
  });

  it("does not hang a reconnect whose transport never opens, or opens to a silent peer", async () => {
    const net = await network();
    const client = await net.connect({ authenticationTimeoutMs: 5_000 });
    const failures: number[] = [];
    client.onReconnectFailed.add((failure) => failures.push(failure.attempt));
    net.plan.blackhole = true;
    net.wires[0].peer!.close();
    await vi.advanceTimersByTimeAsync(1_000 + 5_000 + 10);
    expect(failures).toEqual([1]);
    net.plan.blackhole = false;
    net.plan.mute = true;
    await vi.advanceTimersByTimeAsync(2_000 + 5_000 + 10);
    expect(failures).toEqual([1, 2]);
    net.plan.mute = false;
    await vi.advanceTimersByTimeAsync(4_000 + 10);
    expect(client.state).toBe("ready");
    client.close();
  });

  it("tries again when the peer dies between the sign-in of a reconnect and its end", async () => {
    const net = await network();
    const client = await net.connect();
    await client.get("sys/counter");
    const internals = client as unknown as { restoreAttachedResources(): Promise<void> };
    const restore = internals.restoreAttachedResources;
    vi.spyOn(internals, "restoreAttachedResources").mockImplementationOnce(function (this: unknown) {
      net.wires[1].dead = true;
      return restore.call(this);
    });
    net.wires[0].peer!.close();
    await vi.advanceTimersByTimeAsync(1_000 + 10);
    expect(client.state).toBe("offline");
    await vi.advanceTimersByTimeAsync(30_000 + 30_000 + 2_000 + 10);
    expect(client.state).toBe("ready");
    expect(net.wires).toHaveLength(3);
    client.close();
  });

  it("stays closed when close() comes while a reconnect is making its transport", async () => {
    const net = await network();
    const client = await net.connect();
    const reply = outcome(client.reconnect());
    client.close();
    await vi.advanceTimersByTimeAsync(120_000);
    expect(reply.error).toBeDefined();
    expect(client.state).toBe("closed");
    expect(net.host.connections.size).toBe(0);
  });

  it("joins the first open when reconnect() is called during it", async () => {
    const net = await network();
    const client = EpConnection.open("ws://127.0.0.1:1", { autoReconnect: true });
    const reply = outcome(client.reconnect().then(() => undefined));
    await vi.advanceTimersByTimeAsync(10);
    expect(client.state).toBe("ready");
    expect(reply).toEqual({ settled: true });
    expect(net.wires.length).toBeLessThanOrEqual(1);
    client.close();
  });

  it.each([EncryptionMode.EncryptWithSessionKey, EncryptionMode.EncryptWithSessionKeyAndAddress])(
    "recovers an encrypted session (mode %s)",
    async (encryptionMode) => {
      vi.useRealTimers(); // key derivation runs outside the timers
      const net = await network();
      vi.spyOn(EpConnection.prototype as unknown as { observedPeerAddress(): Uint8Array }, "observedPeerAddress")
        .mockReturnValue(Uint8Array.of(127, 0, 0, 1));
      const client = await net.connect({
        authenticationMode: AuthenticationMode.InitializerIdentity,
        authenticationProvider: new Account(),
        identity: "alice",
        encryptionMode,
        keepAliveInterval: 40,
        keepAliveTime: 60,
        reconnectBackoff: { initialDelay: 10, jitter: 0 },
      });
      const counter = (await client.get("sys/counter")) as unknown as { echo(text: string): PromiseLike<string> };
      await new Promise((resolve) => setTimeout(resolve, 250));
      expect(client.reconnectCount).toBe(0); // encrypted answers count
      net.wires[0].dead = true;
      await vi.waitFor(() => expect(client.reconnectCount).toBe(1), 3_000);
      expect(await counter.echo("again")).toBe("again");
      client.close();
    },
  );

  it("does not leave a closed TCP socket open when the peer never answers", async () => {
    vi.useRealTimers();
    const sockets: Socket[] = [];
    const server = createServer({ allowHalfOpen: true }, (socket) => void sockets.push(socket));
    await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
    const { port } = server.address() as { port: number };
    const tcp = new TcpSocket();
    await tcp.connect(`tcp://127.0.0.1:${port}`);
    const inner = (tcp as unknown as { sock: Socket }).sock;
    tcp.terminate();
    expect(inner.destroyed).toBe(true);
    for (const socket of sockets) socket.destroy();
    server.close();
  });
});

describe("keep-alive", () => {
  const INTERVAL = 30_000;
  const TIME = 30_000;

  it("asks an idle node every 30 s, carries the interval, and stops with close()", async () => {
    const net = await network();
    const client = await net.connect();
    const asked: unknown[][] = [];
    const send = client.sendRequest.bind(client);
    vi.spyOn(client, "sendRequest").mockImplementation((action, ...args) => {
      if (action === EpPacketRequest.KeepAlive) asked.push(args);
      return send(action, ...args);
    });
    await vi.advanceTimersByTimeAsync(3 * INTERVAL + 100);
    expect(asked).toHaveLength(3);
    expect(asked.map((args) => Number((args[1] as { value?: unknown }).value ?? args[1]))).toEqual([0, INTERVAL, INTERVAL]);
    expect(asked[0][0]).toBeInstanceOf(Date);
    expect(client.jitter).toBe(0);
    expect(client.state).toBe("ready");
    expect(client.reconnectCount).toBe(0);
    client.close();
    await vi.advanceTimersByTimeAsync(10 * INTERVAL);
    expect(asked).toHaveLength(3);
    expect(vi.getTimerCount()).toBe(0);
  });

  it("is off with an interval of 0, towards a node that does not list it, and on the accepting side", async () => {
    const net = await network();
    const off = await net.connect({ keepAliveInterval: 0 });
    const supports = EpConnection.prototype.supports;
    vi.spyOn(EpConnection.prototype, "supports").mockImplementation(function (this: EpConnection, feature) {
      return feature !== EpFeature.KeepAlive && supports.call(this, feature);
    });
    const old = await net.connect();
    await vi.advanceTimersByTimeAsync(10 * INTERVAL);
    for (const wire of net.wires) {
      expect(keepAlives(wire)).toBe(0);
      expect(keepAlives(wire.peer!)).toBe(0);
    }
    off.close();
    old.close();
  });

  it("takes the .NET names and refuses times that make no sense", async () => {
    const net = await network();
    const client = await net.connect({ KeepAliveInterval: 5_000, KeepAliveTime: 1_000 });
    expect([client.keepAliveInterval, client.keepAliveTime]).toEqual([5_000, 1_000]);
    client.close();
    expect(() => EpConnection.open("ws://127.0.0.1:1", { keepAliveInterval: -1 })).toThrow(/keepAliveInterval/);
    expect(() => EpConnection.open("ws://127.0.0.1:1", { keepAliveTime: 0 })).toThrow(/keepAliveTime/);
  });

  it("says why in lastError and in the failed requests", async () => {
    const net = await network();
    const client = await net.connect();
    const counter = (await client.get("sys/counter")) as unknown as { hang(): PromiseLike<number> };
    const pending = outcome(counter.hang());
    await vi.advanceTimersByTimeAsync(0);
    net.wires[0].dead = true;
    await vi.advanceTimersByTimeAsync(INTERVAL + TIME - 10);
    expect(client.state).toBe("ready");
    await vi.advanceTimersByTimeAsync(20);
    expect(client.state).toBe("offline");
    expect(client.lastError?.message).toContain("30000 ms after a keep-alive");
    expect(pending.error).toBe(client.lastError);
    client.close();
  });

  it("keeps a connection whose answer is late while anything else arrives", async () => {
    const net = await network();
    const client = await net.connect();
    const counter = (await client.get("sys/counter")) as unknown as { counts: number };
    // The answers to keep-alives are held back, as behind a long transfer; notifications come.
    const server = [...net.host.connections][0] as unknown as { epRequestKeepAlive(): void };
    vi.spyOn(server, "epRequestKeepAlive").mockImplementation(() => {});
    for (let i = 1; i <= 20; i++) {
      net.counter.counts = i;
      await vi.advanceTimersByTimeAsync(TIME - 5_000);
    }
    expect(counter.counts).toBe(20);
    expect(client.reconnectCount).toBe(0);
    expect(client.state).toBe("ready");
    // Then they stop too.
    await vi.advanceTimersByTimeAsync(TIME + 1_100);
    expect(client.reconnectCount).toBe(1);
    client.close();
  });

  /** The class by itself, with a transport and a clock the test controls. */
  function lone() {
    const state = { sent: 0, unsent: 0, asked: 0, lost: 0, answer: undefined as undefined | (() => void) };
    const keepAlive = new KeepAlive({
      interval: () => INTERVAL,
      time: () => TIME,
      sentBytes: () => state.sent,
      unsentBytes: () => state.unsent,
      request: () => {
        state.asked++;
        return new Promise<void>((resolve) => (state.answer = resolve));
      },
      lost: () => void state.lost++,
    });
    return { state, keepAlive };
  }

  it("waits for a long upload that still drains, and not for one that is stuck", async () => {
    const { state, keepAlive } = lone();
    keepAlive.start();
    state.sent = state.unsent = 10_000_000;
    await vi.advanceTimersByTimeAsync(INTERVAL);
    for (let i = 0; i < 5; i++) {
      state.unsent -= 1_000_000;
      await vi.advanceTimersByTimeAsync(TIME);
      expect(state.lost).toBe(0);
    }
    await vi.advanceTimersByTimeAsync(TIME);
    expect(state.lost).toBe(1);
  });

  it("does not take small packets the operating system accepts for a sign of the peer", async () => {
    const { state, keepAlive } = lone();
    keepAlive.start();
    await vi.advanceTimersByTimeAsync(INTERVAL);
    for (let i = 0; i < 6; i++) {
      state.sent += 50;
      await vi.advanceTimersByTimeAsync(TIME / 6);
    }
    expect(state.lost).toBe(1);
  });

  it("asks again when its deadline fires late, as after sleep, and gives up soon when nothing comes", async () => {
    const { state, keepAlive } = lone();
    let slept = 0;
    const clock = performance.now.bind(performance);
    vi.spyOn(performance, "now").mockImplementation(() => clock() + slept);
    keepAlive.start();
    await vi.advanceTimersByTimeAsync(INTERVAL);
    slept = 3_600_000;
    await vi.advanceTimersByTimeAsync(TIME);
    expect(state).toMatchObject({ asked: 2, lost: 0 });
    // Its answer was only waiting behind the timer.
    state.answer!();
    await vi.advanceTimersByTimeAsync(INTERVAL);
    expect(state).toMatchObject({ asked: 3, lost: 0 });
    // The next sleep cost the connection: one more question, and that is all.
    slept *= 2;
    await vi.advanceTimersByTimeAsync(2 * TIME);
    expect(state).toMatchObject({ asked: 4, lost: 1 });
  });

  it("still finds a dead connection when every timer of a hidden page is throttled to a minute", async () => {
    const { state, keepAlive } = lone();
    const real = globalThis.setTimeout;
    vi.spyOn(globalThis, "setTimeout").mockImplementation(((then: () => void, delay: number) =>
      real(then, Math.ceil(delay / 60_000) * 60_000)) as typeof setTimeout);
    keepAlive.start();
    for (let minute = 0; minute < 10; minute++) {
      await vi.advanceTimersByTimeAsync(60_000);
      state.answer?.();
    }
    expect(state.lost).toBe(0);
    state.answer = undefined;
    await vi.advanceTimersByTimeAsync(4 * 60_000);
    expect(state.lost).toBe(1);
  });

  it("asks at once when the page is shown again or the network returns", async () => {
    const listeners = new Map<string, () => void>();
    const page = { visibilityState: "hidden", addEventListener: (type: string, fn: () => void) => listeners.set(type, fn) };
    vi.stubGlobal("document", page);
    vi.stubGlobal("addEventListener", (type: string, fn: () => void) => listeners.set(type, fn));
    const { state, keepAlive } = lone();
    keepAlive.start();
    listeners.get("visibilitychange")!();
    expect(state.asked).toBe(0);
    page.visibilityState = "visible";
    listeners.get("visibilitychange")!();
    expect(state.asked).toBe(1);
    listeners.get("online")!();
    expect(state.asked).toBe(2);
    await vi.advanceTimersByTimeAsync(TIME);
    expect(state.lost).toBe(1);
    listeners.get("online")!();
    expect(state.asked).toBe(2);
  });

  it("holds no timer that keeps a process alive", () => {
    vi.useRealTimers();
    const { keepAlive } = lone();
    keepAlive.start();
    const timer = () => (keepAlive as unknown as { timer: NodeJS.Timeout }).timer;
    expect(timer().hasRef()).toBe(false);
    keepAlive.check();
    expect(timer().hasRef()).toBe(false);
    keepAlive.stop();
    expect(timer()).toBeUndefined();
  });
});
