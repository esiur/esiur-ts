import { connect as dial, createServer, type AddressInfo, type Server, type Socket } from "node:net";
import { afterEach, describe, expect, it } from "vitest";
import type { AsyncException } from "../src/core/AsyncException.js";
import { ExceptionCode } from "../src/core/ExceptionCode.js";
import { stringToBytes } from "../src/data/DC.js";
import { EpFeature } from "../src/net/packets/EpAuthPacketHeader.js";
import { EpConnection, type EpConnectionOptions } from "../src/protocol/EpConnection.js";
import { MemorySessionTokenStorage, SessionTokenSignIn } from "../src/index.js";
import type { EpResource } from "../src/index.js";
import { Warehouse } from "../src/resource/Warehouse.js";
import { AuthenticationMode } from "../src/security/AuthenticationMode.js";
import { EncryptionMode } from "../src/security/EncryptionMode.js";
import { AesEncryptionProvider } from "../src/security/cryptography/AesEncryptionProvider.js";
import { IdentityPassword, PasswordAuthenticationProvider } from "../src/security/providers/index.js";

const PASSWORD = "interop password";

class Account extends PasswordAuthenticationProvider {
  override getSelfIdentityAndCredential(): IdentityPassword {
    return new IdentityPassword("accepted", stringToBytes(PASSWORD));
  }
  override getSelfCredential(): Uint8Array {
    return stringToBytes(PASSWORD);
  }
}

/**
 * A TCP relay to the node that can fall silent: it keeps every connection open, forwards nothing
 * and passes on no close, like a network path that died.
 */
class Relay {
  private silent = false;
  accepted = 0;
  private readonly sockets = new Set<Socket>();

  private constructor(private readonly server: Server) {}

  static async start(target: number): Promise<Relay> {
    const server = createServer({ allowHalfOpen: true });
    const relay = new Relay(server);
    server.on("connection", (client) => {
      relay.accepted++;
      relay.sockets.add(client);
      client.on("error", () => {});
      // Accepted while silent: it stays so, as with a suspended node.
      if (relay.silent) return;
      const node = dial({ host: "127.0.0.1", port: target, allowHalfOpen: true });
      relay.sockets.add(node);
      let dead = false;
      relay.onSilence.push(() => (dead = true));
      for (const [from, to] of [[client, node], [node, client]] as const) {
        from.on("error", () => {});
        from.on("data", (bytes) => void (dead || to.write(bytes)));
        from.on("end", () => void (dead || to.end()));
      }
    });
    await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
    return relay;
  }

  private readonly onSilence: Array<() => void> = [];

  get port(): number {
    return (this.server.address() as AddressInfo).port;
  }

  /** The connections open now never carry anything again; new ones do not either until {@link recover}. */
  fallSilent(): void {
    this.silent = true;
    for (const silence of this.onSilence.splice(0)) silence();
  }

  recover(): void {
    this.silent = false;
  }

  stop(): void {
    for (const socket of this.sockets) socket.destroy();
    this.server.close();
  }
}

/** A connection to the C# node that dies without closing (docs/connection-state.md, "Keep-alive"). */
describe("a silent path to the C# node", () => {
  const port = Number(process.env.ESIUR_INTEROP_PORT ?? 10518);
  const cleanup: Array<() => unknown> = [];
  afterEach(async () => {
    for (const fn of cleanup.splice(0).reverse()) await fn();
  });

  const times = { keepAliveInterval: 150, keepAliveTime: 400 };
  const backoff = { initialDelay: 50, maximumDelay: 200, jitter: 0 };

  async function relay(): Promise<Relay> {
    const started = await Relay.start(port);
    cleanup.push(() => started.stop());
    return started;
  }

  async function open(url: string, options: EpConnectionOptions = {}): Promise<EpConnection> {
    const warehouse = new Warehouse();
    warehouse.registerEncryptionProvider(new AesEncryptionProvider());
    const connection = EpConnection.open(url, warehouse, {
      autoReconnect: true,
      reconnectBackoff: backoff,
      authenticationTimeoutMs: 1_000,
      ...times,
      ...options,
    });
    cleanup.push(() => connection.close());
    return await connection.untilReady();
  }

  async function waitFor(predicate: () => boolean, timeoutMs = 8_000): Promise<void> {
    const deadline = Date.now() + timeoutMs;
    while (!predicate() && Date.now() < deadline) await new Promise((resolve) => setTimeout(resolve, 10));
    expect(predicate()).toBe(true);
  }

  type Probe = EpResource & {
    Ticks: number;
    Tick(): PromiseLike<number>;
    Never(): PromiseLike<number>;
    Hold(milliseconds: number): PromiseLike<number>;
  };

  const signedIn: EpConnectionOptions = {
    authenticationMode: AuthenticationMode.InitializerIdentity,
    authenticationProvider: new Account(),
    identity: "accepted",
  };

  it.each<[string, "ws" | "tcp", EpConnectionOptions]>([
    ["over WebSocket", "ws", {}],
    ["over TCP", "tcp", {}],
    ["encrypted", "ws", { ...signedIn, encryptionMode: EncryptionMode.EncryptWithSessionKey }],
    ["encrypted with addresses", "ws", { ...signedIn, encryptionMode: EncryptionMode.EncryptWithSessionKeyAndAddress }],
  ])("is noticed, fails the pending call, and is replaced with everything restored: %s", async (_name, scheme, options) => {
    const path = await relay();
    const connection = await open(`${scheme}://127.0.0.1:${path.port}`, options);
    expect(connection.supports(EpFeature.KeepAlive)).toBe(true);
    const probe = (await connection.get("sys/alive")) as Probe;
    const events: number[] = [];
    probe.on("Ticked", (value) => events.push(Number(value)));
    const first = Number(await probe.Tick());
    await waitFor(() => events.length === 1);

    // Idle for several keep-alives: the node answers them.
    await new Promise((resolve) => setTimeout(resolve, 1_000));
    expect(connection.reconnectCount).toBe(0);

    let failure: AsyncException | undefined;
    probe.Never().then(() => undefined, (error: unknown) => (failure = error as AsyncException));
    const states: string[] = [];
    connection.onStateChange.add((change) => states.push(change.state));
    await new Promise((resolve) => setTimeout(resolve, 50));
    path.fallSilent();
    const silentAt = Date.now();
    await waitFor(() => connection.state === "offline");
    expect(Date.now() - silentAt).toBeLessThan(2_000);
    expect(failure?.code).toBe(ExceptionCode.HostNotReachable);
    expect(failure?.message).toContain("keep-alive");

    // Attempts while the path is still silent fail at the handshake deadline and go on.
    await waitFor(() => connection.reconnectAttempt >= 1);
    path.recover();
    await waitFor(() => connection.state === "ready");
    expect(states[0]).toBe("offline");
    expect(connection.reconnectCount).toBe(1);
    expect(connection.lastReconnectMetrics).toMatchObject({ restoredResources: 1, failedResources: 0 });

    expect(Number(await probe.Tick())).toBe(first + 1);
    await waitFor(() => events.length === 2 && Number(probe.Ticks) === first + 1);
    expect(events).toEqual([first, first + 1]);
  }, 20_000);

  it("is left at once by reconnect(), without waiting for a keep-alive", async () => {
    const path = await relay();
    const connection = await open(`ws://127.0.0.1:${path.port}`, { keepAliveInterval: 0 });
    const probe = (await connection.get("sys/alive")) as Probe;
    let failed = false;
    probe.Never().then(() => undefined, () => (failed = true));
    path.fallSilent();
    path.recover();
    const started = Date.now();
    await connection.reconnect();
    expect(failed).toBe(true);
    expect(Date.now() - started).toBeLessThan(1_000);
    expect(Number(await probe.Tick())).toBeGreaterThan(0);
    expect(path.accepted).toBe(2);
  });

  it("signs in again with the session token", async () => {
    const path = await relay();
    const signIn = new SessionTokenSignIn({
      url: `ws://127.0.0.1:${path.port}`,
      storage: new MemorySessionTokenStorage(),
      label: "keep-alive",
      connectionOptions: { reconnectBackoff: backoff, ...times },
    });
    const connection = await signIn.signIn("accepted", PASSWORD);
    cleanup.push(() => connection.close());
    const session = (await connection.get("sys/session")) as unknown as { WhoAmI(): PromiseLike<string> };
    expect(await session.WhoAmI()).toBe("accepted|");
    path.fallSilent();
    path.recover();
    await waitFor(() => connection.reconnectCount === 1);
    expect(String(await session.WhoAmI())).toMatch(/^accepted\|.+/);
    expect(signIn.getSnapshot().state).toBe("signedIn");
  });

  it("is not seen in a node busy with a synchronous call for less than keepAliveTime", async () => {
    const connection = await open(`ws://127.0.0.1:${port}`, { keepAliveInterval: 100, keepAliveTime: 3_000 });
    const probe = (await connection.get("sys/alive")) as Probe;
    expect(Number(await probe.Hold(1_000))).toBe(1_000);
    expect(connection.reconnectCount).toBe(0);
    expect(connection.state).toBe("ready");
  });
});
