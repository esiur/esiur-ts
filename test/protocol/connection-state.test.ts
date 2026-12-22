import { describe, expect, it } from "vitest";
import { merge, stringToBytes } from "../../src/data/DC.js";
import { t } from "../../src/data/descriptors.js";
import { EpConnection } from "../../src/protocol/EpConnection.js";
import { EpServer } from "../../src/protocol/EpServer.js";
import {
  backoffDelay,
  resolveBackoff,
  type EpConnectionState,
  type EpConnectionStateChange,
} from "../../src/protocol/EpConnectionState.js";
import { Export } from "../../src/resource/decorators.js";
import { Resource } from "../../src/resource/Resource.js";
import { Warehouse } from "../../src/resource/Warehouse.js";
import { AuthenticationMode } from "../../src/security/AuthenticationMode.js";
import {
  IdentityPassword,
  PasswordAuthenticationHandler,
  PasswordAuthenticationProvider,
  PasswordHash,
} from "../../src/security/providers/index.js";
import { MemoryStore } from "../../src/stores/MemoryStore.js";
import { ExceptionCode } from "../../src/core/ExceptionCode.js";

class Counter extends Resource {
  @Export(t.i32) accessor counts = 0;
}

async function startNode(port = 0, warehouse?: Warehouse) {
  const wh = warehouse ?? new Warehouse();
  if (!warehouse) {
    await wh.put("sys", new MemoryStore());
    await wh.put("sys/counter", new Counter());
    await wh.open();
  }
  const server = await EpServer.listen({ allowedAuthenticationProviders: ["password-sha3-v1"], allowUnauthorized: true, port, warehouse: wh });
  return { warehouse: wh, server };
}

async function waitFor(predicate: () => boolean, timeoutMs = 3000): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (predicate()) return;
    await new Promise((resolve) => setTimeout(resolve, 5));
  }
  expect(predicate()).toBe(true);
}

function record(connection: EpConnection): EpConnectionStateChange[] {
  const changes: EpConnectionStateChange[] = [];
  connection.onStateChange.add((change) => changes.push(change));
  return changes;
}

const states = (changes: EpConnectionStateChange[]): EpConnectionState[] => changes.map((c) => c.state);

/** Drop every server-side connection: the client sees an unexpected close. */
function dropAll(server: EpServer): void {
  for (const connection of [...server.connections]) connection.close();
}

describe("reconnect backoff", () => {
  it("doubles the delay up to the cap, less the random share", () => {
    const policy = resolveBackoff({ initialDelay: 100, maximumDelay: 1000, multiplier: 2, jitter: 0.5, random: () => 0 });
    expect([0, 1, 2, 3, 4, 5].map((attempt) => backoffDelay(policy, attempt))).toEqual([100, 200, 400, 800, 1000, 1000]);
    const jittered = resolveBackoff({ initialDelay: 100, jitter: 0.5, random: () => 0.999999 });
    expect(backoffDelay(jittered, 0)).toBe(50);
  });

  it("refuses a policy that makes no sense", () => {
    expect(() => resolveBackoff({ multiplier: 0.5 })).toThrow(/multiplier/);
    expect(() => resolveBackoff({ jitter: 2 })).toThrow(/jitter/);
    expect(() => resolveBackoff({ initialDelay: -1 })).toThrow(/initialDelay/);
    expect(() => new EpConnection().reconnectBackoff).not.toThrow();
  });
});

describe("EpConnection state", () => {
  it("is ready only once authenticated, after onConnect", async () => {
    const { server } = await startNode();
    const order: string[] = [];
    const client = EpConnection.open(`ws://127.0.0.1:${server.port}`);
    expect(client.state).toBe("connecting");
    client.onConnect.add(() => order.push(`connect:${client.isAuthenticated}`));
    client.onReady.add(() => order.push(`ready:${client.isAuthenticated}`));
    await client.untilReady();
    expect(client.state).toBe("ready");
    expect(order).toEqual(["connect:false", "ready:true"]);
    client.close();
    expect(client.state).toBe("closed");
    await server.close();
  });

  it("goes offline when the connection is lost, retries with backoff, and counts the reconnect", async () => {
    const { server, warehouse } = await startNode();
    const port = server.port;
    const client = await EpConnection.connect(`ws://127.0.0.1:${port}`, {
      autoReconnect: true,
      reconnectBackoff: { initialDelay: 30, maximumDelay: 120, multiplier: 2, jitter: 0, random: () => 0 },
    });
    const changes = record(client);
    const failures: number[] = [];
    client.onReconnectFailed.add((failure) => failures.push(failure.nextDelay ?? -1));
    let reconnected = 0;
    client.onReconnected.add(() => reconnected++);
    const counter = (await client.get("sys/counter")) as unknown as { counts: number };

    // The node goes away: every attempt fails, with growing delays up to the cap.
    const closing = server.close();
    dropAll(server);
    await closing;
    await waitFor(() => failures.length >= 3);
    expect(client.state).toBe("offline");
    expect(failures.slice(0, 3)).toEqual([60, 120, 120]);
    expect(client.reconnectAttempt).toBeGreaterThanOrEqual(3);
    const offline = changes.find((c) => c.state === "offline")!;
    expect(offline.previous).toBe("ready");
    expect(offline.error?.message).toBe("Connection closed.");
    expect(offline.nextAttemptAt).toBeGreaterThan(0);

    // It comes back on the same port: the next attempt reconnects and restores the resource.
    const back = await startNode(port, warehouse);
    await waitFor(() => client.state === "ready");
    expect(client.reconnectCount).toBe(1);
    expect(client.reconnectAttempt).toBe(0);
    expect(reconnected).toBe(1);
    expect(client.lastError).toBeUndefined();
    expect(states(changes)[0]).toBe("offline");
    expect(states(changes).at(-1)).toBe("ready");
    expect(counter.counts).toBe(0);
    client.close();
    await back.server.close();
  });

  it("keeps the fixed interval when only reconnectInterval is given", async () => {
    const { server } = await startNode();
    const client = await EpConnection.connect(`ws://127.0.0.1:${server.port}`, {
      autoReconnect: true,
      reconnectInterval: 25,
    });
    expect(client.reconnectBackoff).toBe(false);
    const delays: number[] = [];
    client.onReconnectFailed.add((failure) => delays.push(failure.nextDelay ?? -1));
    const closing = server.close();
    dropAll(server);
    await closing;
    await waitFor(() => delays.length >= 2);
    expect(delays.slice(0, 2)).toEqual([25, 25]);
    client.close();
  });

  it("closes after maximumAttempts", async () => {
    const { server } = await startNode();
    const client = await EpConnection.connect(`ws://127.0.0.1:${server.port}`, {
      autoReconnect: true,
      reconnectBackoff: { initialDelay: 5, maximumAttempts: 2, jitter: 0 },
    });
    const closing = server.close();
    dropAll(server);
    await closing;
    await waitFor(() => client.state === "closed");
    expect(client.reconnectAttempt).toBe(2);
    expect(client.lastError).toBeDefined();
  });

  it("retries a first open that fails, with open()", async () => {
    const probe = await startNode();
    const port = probe.server.port;
    await probe.server.close();

    const client = EpConnection.open(`ws://127.0.0.1:${port}`, {
      autoReconnect: true,
      reconnectBackoff: { initialDelay: 20, maximumDelay: 40, jitter: 0 },
    });
    const ready = client.untilReady();
    await waitFor(() => client.state === "offline");
    const back = await startNode(port);
    await ready;
    expect(client.state).toBe("ready");
    client.close();
    await back.server.close();
  });

  it("is closed, not retrying, when a connection without autoReconnect is lost; a manual reconnect opens it again", async () => {
    const { server } = await startNode();
    const client = await EpConnection.connect(`ws://127.0.0.1:${server.port}`);
    const changes = record(client);
    dropAll(server);
    await waitFor(() => client.state === "closed");
    expect(client.lastError?.message).toBe("Connection closed.");

    await client.reconnect();
    expect(states(changes)).toEqual(["closed", "connecting", "ready"]);
    expect(client.reconnectCount).toBe(1);
    client.close();
    await server.close();
  });
});

describe("authentication failure", () => {
  const salt = Uint8Array.of(1, 2, 3);
  const password = stringToBytes("the password");
  const hash = PasswordAuthenticationHandler.computeSha3(merge(password, salt));

  class Server extends PasswordAuthenticationProvider {
    override getHostedAccountCredential(): PasswordHash {
      return new PasswordHash(hash, salt);
    }
  }
  class Client extends PasswordAuthenticationProvider {
    constructor(private readonly secret: Uint8Array) {
      super();
    }
    override getSelfIdentityAndCredential(): IdentityPassword {
      return new IdentityPassword("alice", this.secret);
    }
    override getSelfCredential(): Uint8Array {
      return this.secret;
    }
  }

  async function secureNode() {
    const warehouse = new Warehouse();
    await warehouse.put("sys", new MemoryStore());
    warehouse.registerAuthenticationProvider(new Server());
    await warehouse.open();
    return EpServer.listen({ allowedAuthenticationProviders: ["password-sha3-v1"], port: 0, warehouse, allowUnauthorized: false });
  }

  it("ends in authFailed and does not retry", async () => {
    const server = await secureNode();
    const client = EpConnection.open(`ws://127.0.0.1:${server.port}`, {
      autoReconnect: true,
      reconnectBackoff: { initialDelay: 10, jitter: 0 },
      authenticationMode: AuthenticationMode.InitializerIdentity,
      identity: "alice",
      authenticationProvider: new Client(stringToBytes("wrong")),
    });
    const changes = record(client);
    await expect(client.untilReady()).rejects.toMatchObject({ code: ExceptionCode.AccessDenied });
    expect(client.state).toBe("authFailed");
    const connectionsAfterFailure = server.connections.size;
    await new Promise((resolve) => setTimeout(resolve, 100));
    expect(client.state).toBe("authFailed");
    expect(states(changes)).toEqual(["authFailed"]);
    expect(server.connections.size).toBeLessThanOrEqual(connectionsAfterFailure);
    client.close();
    expect(client.state).toBe("authFailed");
    await server.close();
  });

  it("succeeds with the right password and reports ready", async () => {
    const server = await secureNode();
    const client = EpConnection.open(`ws://127.0.0.1:${server.port}`, {
      authenticationMode: AuthenticationMode.InitializerIdentity,
      identity: "alice",
      authenticationProvider: new Client(password),
    });
    await client.untilReady();
    expect(client.isAuthenticated).toBe(true);
    client.close();
    await server.close();
  });
});
