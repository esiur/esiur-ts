import { afterEach, describe, expect, it, vi } from "vitest";
import type { AsyncException } from "../../src/core/AsyncException.js";
import type { AsyncReply } from "../../src/core/AsyncReply.js";
import { ErrorType } from "../../src/core/ErrorType.js";
import { ExceptionCode } from "../../src/core/ExceptionCode.js";
import { compose } from "../../src/data/Codec.js";
import { t } from "../../src/data/descriptors.js";
import { composeCallRequest, readCallRequest } from "../../src/data/Leases.js";
import { Tensor } from "../../src/data/Tensor.js";
import { StreamMode } from "../../src/data/types/StreamMode.js";
import { u16, u32 } from "../../src/data/widths.js";
import { EpPacket } from "../../src/net/packets/EpPacket.js";
import { EpPacketMethod } from "../../src/net/packets/EpPacketMethod.js";
import { EpPacketNotification } from "../../src/net/packets/EpPacketNotification.js";
import { EpPacketReply } from "../../src/net/packets/EpPacketReply.js";
import { EpPacketRequest } from "../../src/net/packets/EpPacketRequest.js";
import { ServedDeadline, startDeadlineTimer, type InvocationContext } from "../../src/protocol/CallDeadline.js";
import { EpConnection } from "../../src/protocol/EpConnection.js";
import { TensorLease } from "../../src/protocol/index.js";
import type { EpResource } from "../../src/protocol/EpResource.js";
import { EpServer } from "../../src/protocol/EpServer.js";
import { Export } from "../../src/resource/decorators.js";
import { Resource } from "../../src/resource/Resource.js";
import { typeDefInfoFromTypeDef } from "../../src/resource/typeDefInfoCompose.js";
import { Warehouse } from "../../src/resource/Warehouse.js";
import { MemoryStore } from "../../src/stores/MemoryStore.js";
import { ActionType } from "../../src/security/permissions/ActionType.js";
import type { IPermissionsManager } from "../../src/security/permissions/IPermissionsManager.js";
import { Ruling } from "../../src/security/permissions/Ruling.js";

/**
 * Call deadlines (docs/call-deadline.md) between esiur-ts peers over a WebSocket. A caller with
 * a deadline and its node both watch it, so most tests take one of them away: `ask` sends a
 * request with a `Deadline` and no timer here, and `ignoreDeadlines` makes a node that does not
 * know the item.
 */

class AllowAll implements IPermissionsManager {
  readonly managerCategory = "permissions" as const;
  readonly settings = undefined;
  applicable(): Ruling {
    return Ruling.Allowed;
  }
  initialize(): boolean {
    return true;
  }
}

class Service extends Resource {
  static lastContext: InvocationContext | null = null;
  calls = 0;
  context: InvocationContext | null = null;
  received: unknown[] = [];
  gate: Promise<void> | null = null;
  /** The items the streams made. */
  items = 0;
  cleanedUp = false;

  @Export(t.i32, [t.i32], { context: true })
  async add(x: number, call: InvocationContext): Promise<number> {
    this.calls++;
    this.context = call;
    if (this.gate) await this.gate;
    return x + 1;
  }

  @Export(t.tensor(t.f32), [t.i32])
  async make(rows: number): Promise<Tensor> {
    this.calls++;
    if (this.gate) await this.gate;
    return Tensor.zeros(t.f32, [rows, 64]);
  }

  @Export(t.i32, [t.tensor(t.f32)])
  async size(x: Tensor): Promise<number> {
    this.calls++;
    if (this.gate) await this.gate;
    return (x.data as Float32Array).length;
  }

  @Export(t.i32, [t.tensor(t.f32)], { arguments: [{ lease: true }] })
  async read(x: TensorLease): Promise<number> {
    this.calls++;
    this.received.push(x);
    await x.getRegion([0, 0], [1, 1]);
    return 1;
  }

  /** What `use` does with its leases. */
  user: (x: TensorLease, y: TensorLease) => Promise<void> = () => Promise.resolve();

  @Export(t.i32, [t.tensor(t.f32), t.tensor(t.f32)], { arguments: [{ lease: true }, { lease: true }] })
  async use(x: TensorLease, y: TensorLease): Promise<number> {
    await this.user(x, y);
    return 1;
  }

  @Export(t.i32, [])
  block(): number {
    this.calls++;
    const until = performance.now() + 700;
    while (performance.now() < until);
    return 1;
  }

  @Export(t.i32, [])
  async refuse(): Promise<number> {
    this.calls++;
    await this.gate;
    throw new Error("Refused.");
  }

  @Export(t.i32, [t.i32, t.i32], { context: true })
  pair(a: number, b: number | undefined, call: InvocationContext): number {
    this.received = [a, b, call];
    return 0;
  }

  @Export(t.i32, [t.i32], { context: true })
  static twice(x: number, call: InvocationContext): number {
    Service.lastContext = call;
    return 2 * x;
  }

  @Export(t.i32, [], { context: true, streamMode: StreamMode.Push })
  async *ticks(call: InvocationContext): AsyncGenerator<number> {
    this.calls++;
    this.context = call;
    try {
      yield ++this.items;
      await this.gate;
      for (;;) yield ++this.items;
    } finally {
      this.cleanedUp = true;
    }
  }

  @Export(t.i32, [], { streamMode: StreamMode.Push })
  *flood(): Generator<number> {
    try {
      for (;;) yield ++this.items;
    } finally {
      this.cleanedUp = true;
    }
  }

  @Export(t.i32, [], { streamMode: StreamMode.Push })
  async *brief(): AsyncGenerator<number> {
    yield 1;
  }

  /** What the iterator of `stubborn` and `misfit` returns as it is closed. */
  returns: () => Promise<IteratorResult<never>> = () => new Promise(() => undefined);

  private iterate<T>(item: T): AsyncIterable<T> {
    let given = false;
    const next = (): Promise<IteratorResult<T>> => {
      if (given) return new Promise(() => undefined);
      given = true;
      this.items++;
      return Promise.resolve({ done: false, value: item });
    };
    return { [Symbol.asyncIterator]: () => ({ next, return: () => this.returns() }) };
  }

  @Export(t.i32, [], { streamMode: StreamMode.Push })
  stubborn(): AsyncIterable<number> {
    return this.iterate(1);
  }

  @Export(t.tensor(t.f32, [2]), [], { streamMode: StreamMode.Push })
  misfit(): AsyncIterable<Tensor> {
    return this.iterate(Tensor.zeros(t.f32, [3]));
  }

  given: TensorLease | null = null;

  @Export(t.tensor(t.f32), [])
  give(): TensorLease {
    this.calls++;
    return this.given!;
  }

  @Export(t.i32, [], { streamMode: StreamMode.Pull, pausable: true })
  async *count(): AsyncGenerator<number> {
    try {
      for (;;) yield ++this.items;
    } finally {
      this.cleanedUp = true;
    }
  }
}

type Proxied = EpResource & { size(x: unknown): AsyncReply<number> };

const EXCEEDED = (milliseconds: number): object => ({
  type: ErrorType.Management,
  code: ExceptionCode.DeadlineExceeded,
  message: `The deadline of ${milliseconds} ms passed.`,
});

const open: (() => Promise<void>)[] = [];

afterEach(async () => {
  vi.useRealTimers();
  vi.restoreAllMocks();
  for (const close of open.splice(0)) await close();
  EpConnection.StaleFlushPollMs = 50;
});

interface Node {
  service: Service;
  id: number;
  typeId: bigint;
  listener: EpServer;
  client: EpConnection;
  /** The node's end of the client's connection. */
  server: EpConnection;
  remote: Proxied;
  index(name: string): number;
  /** The replies the node sent. */
  replies: EpPacket[];
  /** The calls the client sent. */
  calls(): EpPacket[];
}

async function startNode(settings: { serverInline?: number; clientInline?: number } = {}): Promise<Node> {
  const warehouse = new Warehouse();
  warehouse.registerManager(new AllowAll(), true);
  await warehouse.put("sys", new MemoryStore());
  const service = await warehouse.put("sys/service", new Service());
  await warehouse.open();
  const typeDef = warehouse.getTypeDef(Service);
  const listener = await EpServer.listen({
    port: 0,
    warehouse,
    allowUnauthorized: true,
    inlineTensorLimit: settings.serverInline,
  });
  const client = await EpConnection.connect(`ws://127.0.0.1:${listener.port}`, new Warehouse(), {
    inlineTensorLimit: settings.clientInline,
  });
  open.unshift(async () => {
    client.close();
    await listener.close();
  });
  await waitFor(() => listener.connections.size === 1 && [...listener.connections][0].isAuthenticated, "the node's end");
  const server = [...listener.connections][0];
  const id = service.instance!.id;
  const remote = (await client.attach(id, typeDef)) as Proxied;
  return {
    service,
    id,
    typeId: warehouse.getLocalTypeDefByType(Service).id,
    listener,
    client,
    server,
    remote,
    index: (name) => typeDef.getFunctionByName(name)!.index,
    replies: watch(server, EpPacketMethod.Reply),
    calls: watchCalls(client),
  };
}

/** The packets of one kind a side sends. */
function watch(connection: EpConnection, method: EpPacketMethod): EpPacket[] {
  const seen: EpPacket[] = [];
  const send = connection.send.bind(connection);
  connection.send = (message: Uint8Array): void => {
    const packet = new EpPacket();
    if (packet.parse(message, 0, message.length) > 0 && packet.method === method) seen.push(packet);
    send(message);
  };
  return seen;
}

function watchCalls(connection: EpConnection): () => EpPacket[] {
  const requests = watch(connection, EpPacketMethod.Request);
  return () =>
    requests.filter(
      ({ request }) => request === EpPacketRequest.InvokeFunction || request === EpPacketRequest.StaticCall,
    );
}

/** The `Deadline` a call carried. */
async function deadlineOf(packet: EpPacket): Promise<number | null> {
  return (await readCallRequest(packet.tdu!.data, packet.tdu!.tduOffset, 2, { senderParity: 0 })).deadline;
}

function sendCall(connection: EpConnection, value: Uint8Array): { reply: AsyncReply; callbackId: number } {
  const internal = connection as unknown as {
    sendComposedRequest(action: EpPacketRequest, value: Uint8Array): { reply: AsyncReply; callbackId: number };
  };
  return internal.sendComposedRequest(EpPacketRequest.InvokeFunction, value);
}

/** Calls a function with a deadline that only the node watches; its tensors are leased. */
function ask(node: Node, name: string, args: unknown[], deadline: number): { reply: AsyncReply; callbackId: number } {
  const { leases } = node.client;
  const values = args.map((value) =>
    value instanceof Tensor ? leases.ownedLeaseRef(leases.registerOwnedLease(value, { call: {} })) : value,
  );
  const target = [u32(node.id), u16(node.index(name))];
  return sendCall(node.client, composeCallRequest(target, values, { senderParity: 0, deadline }).value);
}

/** The replies of the node to one call, by code. */
function repliesTo(node: Node, callbackId: number): EpPacketReply[] {
  return node.replies.filter((packet) => packet.callbackId === callbackId).map((packet) => packet.reply);
}

/** A node of before deadlines, which reads past the item. */
function ignoreDeadlines(): void {
  vi.spyOn(ServedDeadline.prototype, "start").mockImplementation(() => undefined);
}

/** Takes the caller's own timer away, so that the node's answer is seen. */
function ignoreCallerDeadlines(connection: EpConnection): void {
  const internal = connection as unknown as {
    startCallDeadline(id: number, reply: AsyncReply, state: { deadline: unknown }, milliseconds: number): void;
  };
  internal.startCallDeadline = (_id, _reply, state, milliseconds) => {
    state.deadline = { endsAt: Infinity, milliseconds, waited: false, stopTimer: () => undefined };
  };
}

/** For each call with a deadline the side sends from now on, whether its timer is stopped. */
function watchTimers(connection: EpConnection): () => boolean[] {
  const timers: unknown[] = [];
  const internal = connection as unknown as {
    startCallDeadline(id: number, reply: AsyncReply, state: unknown, milliseconds: number): void;
  };
  const start = internal.startCallDeadline.bind(connection);
  internal.startCallDeadline = (id, reply, state, milliseconds) => {
    const set = vi.spyOn(globalThis, "setTimeout");
    start(id, reply, state, milliseconds);
    timers.push(set.mock.results[set.mock.results.length - 1].value);
    set.mockRestore();
  };
  return () => timers.map((timer) => (timer as { _destroyed: boolean })._destroyed);
}

/** The rejections nobody handles while `run` runs. */
async function unhandled(run: () => Promise<void>): Promise<unknown[]> {
  const seen: unknown[] = [];
  const listener = (reason: unknown): void => void seen.push(reason);
  process.on("unhandledRejection", listener);
  try {
    await run();
    await sleep(50);
  } finally {
    process.off("unhandledRejection", listener);
  }
  return seen;
}

function gate(service: Service): () => void {
  let release!: () => void;
  service.gate = new Promise((resolve) => (release = resolve));
  return release;
}

/** Makes a side hold back its answers to lease reads, until `unsent` is 0. */
function holdReads(connection: EpConnection): { unsent: number } {
  EpConnection.StaleFlushPollMs = 10;
  connection.stateDeliveryBound = 1024;
  const state = { unsent: 10_000 };
  const socket = (connection as unknown as { socket: object }).socket;
  Object.defineProperty(socket, "bufferedAmount", { get: () => state.unsent, configurable: true });
  return state;
}

function waitFor(predicate: () => boolean, what = "the condition", timeoutMs = 10_000): Promise<void> {
  return new Promise((resolve, reject) => {
    const started = Date.now();
    const tick = (): void => {
      if (predicate()) return resolve();
      if (Date.now() - started > timeoutMs) return reject(new Error(`Timed out waiting for ${what}.`));
      setTimeout(tick, 5);
    };
    tick();
  });
}

const sleep = (ms: number): Promise<void> => new Promise((resolve) => setTimeout(resolve, ms));

function failure<T>(reply: PromiseLike<T>): Promise<AsyncException> {
  return new Promise((resolve, reject) => {
    reply.then(
      (value) => reject(new Error(`Expected a failure, got ${String(value)}.`)),
      (error: AsyncException) => resolve(error),
    );
  });
}

const invocationsOf = (connection: EpConnection): number =>
  (connection as unknown as { invocations: Map<number, unknown> }).invocations.size;
const pendingOf = (connection: EpConnection): number =>
  (connection as unknown as { requests: Map<number, unknown> }).requests.size;

const big = (): Tensor => Tensor.zeros(t.f32, [64, 64]); // 16 KiB

describe("the clock of a deadline", () => {
  it("answers once, at the deadline and never before, and not once it was cleared", () => {
    vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout", "performance"] });
    const answers: Array<number | null> = [];
    const passed = new ServedDeadline((milliseconds) => answers.push(milliseconds));
    const signal = passed.signal;
    expect(passed.timeLeft).toBeUndefined();
    passed.start(250);
    vi.advanceTimersByTime(249);
    expect(answers).toEqual([]);
    expect(passed.timeLeft).toBe(1);
    expect(signal.aborted).toBe(false);
    vi.advanceTimersByTime(1);
    expect(answers).toEqual([250]);
    expect(signal.aborted).toBe(true);
    expect(signal.reason).toMatchObject(EXCEEDED(250));
    expect(passed.check()).toBe(true);
    expect(passed.timeLeft).toBe(0);
    expect(answers).toEqual([250]);

    const cleared = new ServedDeadline(() => answers.push(-1));
    cleared.start(250);
    cleared.clear();
    expect(vi.getTimerCount()).toBe(0);
    vi.advanceTimersByTime(1000);
    expect(cleared.check()).toBe(false);
    expect(answers).toEqual([250]);

    // 0 has passed as it arrives; the signal is aborted when it is asked for later.
    const none = new ServedDeadline((milliseconds) => answers.push(milliseconds));
    none.start(0);
    expect(answers).toEqual([250, 0]);
    expect(none.signal.aborted).toBe(true);
  });

  it("is set again when a timer fires early", () => {
    vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
    let now = 100;
    vi.spyOn(performance, "now").mockImplementation(() => now);
    const callback = vi.fn();
    startDeadlineTimer(110, callback);
    now = 109.6;
    vi.advanceTimersByTime(10);
    expect(callback).not.toHaveBeenCalled();
    now = 110.1;
    vi.advanceTimersByTime(1);
    expect(callback).toHaveBeenCalledTimes(1);
    expect(vi.getTimerCount()).toBe(0);
  });
});

describe("a caller with a deadline", () => {
  it("sends nothing for one that has passed, or is none", async () => {
    const node = await startNode();
    for (const deadline of [0, -5, 0.4])
      expect(await failure(node.remote.invoke(node.index("add"), [1], { deadline }))).toMatchObject(EXCEEDED(0));
    for (const deadline of [NaN, 2 ** 31, Infinity, "250" as unknown as number])
      expect(await failure(node.remote.invoke(node.index("add"), [1], { deadline }))).toMatchObject({
        message: "The deadline must be an integer from 0 to 2147483647.",
      });
    expect(node.calls()).toHaveLength(0);
    expect(pendingOf(node.client)).toBe(0);
  });

  it("sends it by every call that takes options, and none without", async () => {
    const node = await startNode();
    const { client, id } = node;
    const add = node.index("add");
    const options = { deadline: 60_000 };
    await client.invokeWith(id, add, [1], options);
    await client.invokeWithArguments(id, add, [1], options);
    await node.remote.invoke(add, [1], options);
    await node.remote.invokeLeased(add, [1], options);
    expect(await client.staticCallWith(node.typeId, node.index("twice"), [4], options)).toBe(8);
    const stream = client.invokeStreamWith<number>(StreamMode.Pull, id, node.index("count"), [], options);
    for await (const item of stream) if (item === 2) break;
    expect(node.calls()).toHaveLength(6);
    for (const call of node.calls()) {
      const sent = await deadlineOf(call);
      expect(sent).toBeLessThanOrEqual(60_000);
      expect(sent).toBeGreaterThan(50_000);
    }

    await client.invoke(id, add, 1);
    expect(await deadlineOf(node.calls()[6])).toBeNull();
  });

  it("gives up on time against a node that ignores it, and forgets the late reply", async () => {
    ignoreDeadlines();
    const node = await startNode();
    const release = gate(node.service);
    const started = performance.now();
    const reply = node.remote.invoke(node.index("add"), [1], { deadline: 150 });
    expect(await failure(reply)).toMatchObject(EXCEEDED(150));
    expect(performance.now() - started).toBeGreaterThanOrEqual(150);
    expect(pendingOf(node.client)).toBe(0);

    await waitFor(() => node.service.calls === 1, "the call to run");
    const before = node.replies.length;
    release();
    await waitFor(() => node.replies.length === before + 1, "the late reply");
    expect(node.client.isConnected).toBe(true);
    expect(await node.remote.invoke(node.index("add"), [4])).toBe(5);
  });

  it("ends its argument leases as it gives up, so a node that loads stops", async () => {
    ignoreDeadlines();
    const node = await startNode({ clientInline: 1024 });
    const held = holdReads(node.client);
    const notifications = watch(node.client, EpPacketMethod.Notification);
    const reply = node.remote.invoke(node.index("size"), [big()], { deadline: 600 });
    await waitFor(() => node.client.leases.waitingReads > 0, "the node to read");
    expect(await failure(reply)).toMatchObject({ code: ExceptionCode.DeadlineExceeded });
    expect(notifications.map((packet) => packet.notification)).toContain(EpPacketNotification.LeaseEnded);
    held.unsent = 0;
    await waitFor(() => node.server.leases.heldCount === 0, "the node to drop its handles");
    expect(node.service.calls).toBe(0);
    expect(node.client.leases.ownedCount).toBe(0);
  });

  it("releases the leases of a Leased reply that comes after it gave up", async () => {
    ignoreDeadlines();
    const node = await startNode({ serverInline: 1024 });
    const register = vi.spyOn(node.server.leases, "registerOwnedLeases");
    const release = gate(node.service);
    const reply = node.remote.invoke(node.index("make"), [64], { deadline: 100 });
    expect(await failure(reply)).toMatchObject(EXCEEDED(100));
    release();
    await waitFor(() => register.mock.calls.length === 1, "the node to lease its result");
    await waitFor(() => node.server.leases.ownedCount === 0, "the caller to release it");
    expect(node.client.leases.heldCount).toBe(0);
  });

  it("counts the load of a leased result, which the node has answered with", async () => {
    const node = await startNode({ serverInline: 1024 });
    holdReads(node.server);
    const reply = node.remote.invoke(node.index("make"), [64], { deadline: 600 });
    await waitFor(() => node.server.leases.waitingReads > 0, "the caller to read");
    expect(await failure(reply)).toMatchObject(EXCEEDED(600));
    await waitFor(() => node.server.leases.ownedCount === 0, "the caller to release the result");
    expect(node.client.leases.heldCount).toBe(0);
    await sleep(50);
    expect(repliesTo(node, node.calls()[0].callbackId)).toEqual([EpPacketReply.Leased]);
  });

  it("takes a reply before the deadline, and stops its timer then or at the close", async () => {
    const node = await startNode();
    const stopped = watchTimers(node.client);
    expect(await node.remote.invoke(node.index("add"), [1], { deadline: 5_000 })).toBe(2);
    expect(repliesTo(node, node.calls()[0].callbackId)).toEqual([EpPacketReply.Completed]);
    expect(stopped()).toEqual([true]);

    gate(node.service);
    const reply = node.remote.invoke(node.index("add"), [1], { deadline: 5_000 });
    expect(stopped()).toEqual([true, false]);
    node.client.close();
    expect(await failure(reply)).toMatchObject({ code: ExceptionCode.HostNotReachable });
    expect(stopped()).toEqual([true, true]);
  });

  it("sends what is left once the handles of another connection have loaded", async () => {
    const node = await startNode({ serverInline: 1024 });
    const other = await EpConnection.connect(`ws://127.0.0.1:${node.listener.port}`, new Warehouse());
    open.unshift(async () => other.close());
    await waitFor(() => [...node.listener.connections].filter((end) => end.isAuthenticated).length === 2, "the other end");
    const end = [...node.listener.connections].find((connection) => connection !== node.server)!;
    const foreign = (await other.invokeLeased(node.id, node.index("make"), 64)) as TensorLease;

    const held = holdReads(end);
    const reply = node.client.invokeWith(node.id, node.index("size"), [foreign], { deadline: 60_000 });
    await waitFor(() => end.leases.waitingReads > 0, "the caller to read");
    await sleep(100);
    expect(node.calls()).toHaveLength(0);
    held.unsent = 0;
    expect(await reply).toBe(64 * 64);
    const sent = await deadlineOf(node.calls()[0]);
    expect(sent).toBeLessThanOrEqual(59_900);
    expect(sent).toBeGreaterThan(50_000);
  });

  // A stream terminated here takes no error, so nothing but the end of its call stops its timer.
  it.each([
    ["an error", (server: EpConnection, id: number) => server.sendError(ErrorType.Exception, id, 0, "No.")],
    [
      "a reply it cannot have",
      (server: EpConnection, id: number) => server.send(EpPacket.composeReply(EpPacketReply.Leased, id, compose([1, null]))),
    ],
  ])("stops the timer of a terminated stream that ends with %s", async (_name, answer) => {
    const node = await startNode();
    gate(node.service);
    const stopped = watchTimers(node.client);
    const stream = node.client.invokeStreamWith<number>(StreamMode.Push, node.id, node.index("ticks"), [], {
      deadline: 60_000,
    });
    await waitFor(() => node.service.items === 1, "the first item");
    void stream.terminate();
    answer(node.server, node.calls()[0].callbackId);
    await waitFor(() => pendingOf(node.client) === 0, "every request to be answered");
    expect(stopped()).toEqual([true]);
  });

  it("raises no unhandled rejection for a stream that fails before it starts", async () => {
    ignoreDeadlines();
    const node = await startNode();
    gate(node.service);
    const errors: AsyncException[] = [];
    let late!: AsyncIterator<number>;
    const rejections = await unhandled(async () => {
      const invoke = (deadline?: number) => {
        const stream = node.client.invokeStreamWith<number>(StreamMode.Push, node.id, node.index("ticks"), [], { deadline });
        stream.error((error) => errors.push(error));
        return stream;
      };
      // The node answers nothing.
      node.server.send = () => undefined;
      late = invoke(0)[Symbol.asyncIterator]();
      invoke(30);
      invoke();
      await waitFor(() => errors.length === 2, "the deadlines");
      node.client.close();
      await waitFor(() => errors.length === 3, "the close");
    });
    expect(rejections).toEqual([]);
    expect(errors.map((error) => error.code)).toEqual([
      ExceptionCode.DeadlineExceeded,
      ExceptionCode.DeadlineExceeded,
      ExceptionCode.HostNotReachable,
    ]);
    // It is still what an iteration fails with.
    expect(await failure(late.next())).toMatchObject(EXCEEDED(0));
  });
});

describe("a node with a call that has a deadline", () => {
  it("answers one that has passed as it arrives, without running it", async () => {
    const node = await startNode();
    expect(await failure(ask(node, "add", [1], 0).reply)).toMatchObject(EXCEEDED(0));
    expect(node.service.calls).toBe(0);
  });

  it("answers ParseError for a deadline that is none", async () => {
    const node = await startNode();
    const { value } = composeCallRequest([u32(node.id), u16(node.index("add"))], [1], { deadline: 250 });
    expect([...value.slice(-2)]).toEqual([0x08, 0xfa]);
    value[value.length - 2] = 0x09; // Int8, -6
    expect(await failure(sendCall(node.client, value).reply)).toMatchObject({
      type: ErrorType.Management,
      code: ExceptionCode.ParseError,
      message: "The deadline must be an integer from 0 to 2147483647.",
    });
    expect(node.service.calls).toBe(0);
  });

  it("does not run one that waits past it for admission", async () => {
    const node = await startNode({ clientInline: 1024 });
    node.server.maximumArgumentLoad = 24 * 1024;
    const release = gate(node.service);
    const first = node.remote.size(big());
    await waitFor(() => node.service.calls === 1, "the first call to run");
    const { reply, callbackId } = ask(node, "size", [big()], 100);
    expect(await failure(reply)).toMatchObject(EXCEEDED(100));
    expect(node.server.leases.heldCount).toBe(1); // the first call's
    expect(node.server.leases.admittedArgumentLoad).toBe(16 * 1024);
    release();
    expect(await first).toBe(64 * 64);
    await sleep(50);
    expect(node.service.calls).toBe(1);
    expect(node.server.leases.admittedArgumentLoad).toBe(0);
    expect(repliesTo(node, callbackId)).toEqual([EpPacketReply.PermissionError]);
  });

  it("stops loading at it, and does not run", async () => {
    const node = await startNode({ clientInline: 1024 });
    const held = holdReads(node.client);
    const { reply, callbackId } = ask(node, "size", [big()], 600);
    await waitFor(() => node.client.leases.waitingReads > 0, "the node to read");
    expect(await failure(reply)).toMatchObject(EXCEEDED(600));
    await waitFor(() => node.server.leases.heldCount === 0, "the node to drop its handles");
    expect(node.server.leases.admittedArgumentLoad).toBe(0);
    expect(pendingOf(node.server)).toBe(0);
    held.unsent = 0;
    await sleep(50);
    expect(node.service.calls).toBe(0);
    expect(repliesTo(node, callbackId)).toEqual([EpPacketReply.PermissionError]);
  });

  it("does not run one that a rate policy delays past it", async () => {
    const node = await startNode();
    const warehouse = node.server.warehouse!;
    const evaluate = warehouse.evaluateManagers.bind(warehouse);
    vi.spyOn(warehouse, "evaluateManagers").mockImplementation((context) => {
      const evaluation = evaluate(context);
      if (context.action === ActionType.Execute) Object.defineProperty(evaluation, "delay", { value: 200 });
      return evaluation;
    });
    const { reply, callbackId } = ask(node, "add", [1], 50);
    expect(await failure(reply)).toMatchObject(EXCEEDED(50));
    await sleep(250);
    expect(node.service.calls).toBe(0);
    expect(repliesTo(node, callbackId)).toEqual([EpPacketReply.PermissionError]);
  });

  it("tells a running function, drops its late result with no lease, and ends the call when it returns", async () => {
    const node = await startNode({ clientInline: 1024, serverInline: 1024 });
    const register = vi.spyOn(node.server.leases, "registerOwnedLeases");
    const release = gate(node.service);
    const asked = [ask(node, "add", [1], 600), ask(node, "make", [64], 600), ask(node, "size", [big()], 600)];
    await waitFor(() => node.service.calls === 3, "the calls to run");
    const { signal, timeLeft } = node.service.context!;
    expect(signal.aborted).toBe(false);
    expect(timeLeft).toBeLessThanOrEqual(600);

    for (const { reply } of asked) expect(await failure(reply)).toMatchObject(EXCEEDED(600));
    expect(signal.aborted).toBe(true);
    expect(signal.reason).toMatchObject(EXCEEDED(600));
    expect(node.service.context!.timeLeft).toBe(0);
    // The function may still use its tensor.
    expect(node.server.leases.heldCount).toBe(1);
    expect(node.server.leases.admittedArgumentLoad).toBe(16 * 1024);

    release();
    await waitFor(() => node.server.leases.heldCount === 0, "the function to return");
    await sleep(20);
    expect(node.server.leases.admittedArgumentLoad).toBe(0);
    expect(register).not.toHaveBeenCalled();
    expect(node.server.leases.ownedCount).toBe(0);
    for (const { callbackId } of asked) expect(repliesTo(node, callbackId)).toEqual([EpPacketReply.PermissionError]);
  });

  it("stops what a running function reads from a lease", async () => {
    const node = await startNode();
    holdReads(node.client);
    const { reply } = ask(node, "read", [big()], 600);
    await waitFor(() => node.client.leases.waitingReads > 0, "the function to read");
    expect(await failure(reply)).toMatchObject(EXCEEDED(600));
    await waitFor(() => node.server.leases.heldCount === 0, "the function to fail");
    expect(pendingOf(node.server)).toBe(0);
    expect(node.service.received[0]).toBeInstanceOf(TensorLease);
  });

  it("refuses what a running function reads after it from its arguments, and nothing else", async () => {
    const node = await startNode({ clientInline: 1024 });
    const other = await startNode({ serverInline: 1024 });
    const elsewhere = (await other.remote.invokeLeased(other.index("make"), [64])) as TensorLease;
    const given: TensorLease[][] = [];
    const release = gate(node.service);
    node.service.user = async (x, y) => {
      await y.load();
      given.push([x, y]);
      await node.service.gate;
    };
    const { reply } = ask(node, "use", [big(), big()], 600);
    await waitFor(() => given.length === 1, "the call to run");
    // A call of the same connection that has no deadline.
    const untimed = node.client.invokeWith(node.id, node.index("use"), [big(), big()], {});
    await waitFor(() => given.length === 2, "the other call to run");
    const [[x, y], [z]] = given;
    await x.getRegion([0, 0], [1, 1]);
    expect(await failure(reply)).toMatchObject(EXCEEDED(600));

    const stopped = {
      type: ErrorType.Management,
      code: ExceptionCode.TransferFailed,
      message: `A read of lease ${x.leaseId} was stopped: the call has ended.`,
    };
    expect(await failure(x.getRegion([0, 0], [1, 1]))).toMatchObject(stopped);
    expect(await failure(x.load())).toMatchObject(stopped);
    expect(pendingOf(node.server)).toBe(0);
    expect((await y.getRegion([0, 0], [1, 1])).shape).toEqual([1, 1]);
    expect((await y.load()).shape).toEqual([64, 64]);
    expect((await z.getRegion([0, 0], [1, 1])).shape).toEqual([1, 1]);
    expect((await elsewhere.getRegion([0, 0], [1, 1])).shape).toEqual([1, 1]);

    expect(node.server.leases.heldCount).toBe(4);
    x.release();
    expect(x.isReleased).toBe(true);
    expect(node.server.leases.heldCount).toBe(3);
    release();
    expect(await untimed).toBe(1);
    await waitFor(() => node.server.leases.heldCount === 0, "the functions to return");
  });

  it("drops the late error of a function, and the result of one that held the thread", async () => {
    const node = await startNode();
    const release = gate(node.service);
    const refused = ask(node, "refuse", [], 600);
    await waitFor(() => node.service.calls === 1, "the call to run");
    expect(await failure(refused.reply)).toMatchObject(EXCEEDED(600));
    release();
    const blocked = ask(node, "block", [], 600);
    expect(await failure(blocked.reply)).toMatchObject(EXCEEDED(600));
    await sleep(20);
    expect(node.service.calls).toBe(2);
    for (const { callbackId } of [refused, blocked])
      expect(repliesTo(node, callbackId)).toEqual([EpPacketReply.PermissionError]);
  });

  it("answers with a result just before it, once", async () => {
    const node = await startNode();
    const release = gate(node.service);
    const { reply, callbackId } = ask(node, "add", [1], 500);
    await waitFor(() => node.service.calls === 1, "the call to run");
    release();
    expect(await reply).toBe(2);
    await sleep(600);
    expect(repliesTo(node, callbackId)).toEqual([EpPacketReply.Completed]);
    expect(node.service.context!.signal.aborted).toBe(false);
  });

  it("answers with an error just before it, once", async () => {
    const node = await startNode();
    const release = gate(node.service);
    const { reply, callbackId } = ask(node, "refuse", [], 500);
    await waitFor(() => node.service.calls === 1, "the call to run");
    release();
    expect(await failure(reply)).toMatchObject({ type: ErrorType.Exception, code: ExceptionCode.RuntimeException });
    await sleep(600);
    expect(repliesTo(node, callbackId)).toEqual([EpPacketReply.ExecutionError]);
  });

  it("answers once when a handle the result holds fails to load after it", async () => {
    const node = await startNode();
    const origin = await startNode({ serverInline: 1024 });
    const handle = (await origin.remote.invokeLeased(origin.index("make"), [64])) as TensorLease;
    node.service.given = handle;
    holdReads(origin.server);
    const { reply, callbackId } = ask(node, "give", [], 600);
    await waitFor(() => origin.server.leases.waitingReads > 0, "the node to load the result");
    expect(await failure(reply)).toMatchObject(EXCEEDED(600));
    handle.release();
    await sleep(50);
    expect(pendingOf(origin.client)).toBe(0);
    expect(repliesTo(node, callbackId)).toEqual([EpPacketReply.PermissionError]);
  });

  it("tells the function and answers nobody when the connection closed before it", async () => {
    const node = await startNode();
    gate(node.service);
    const { reply } = ask(node, "add", [1], 600);
    await waitFor(() => node.service.calls === 1, "the call to run");
    node.client.close();
    await failure(reply);
    await waitFor(() => !node.server.isConnected, "the node's close");
    const before = node.replies.length;
    await waitFor(() => node.service.context!.signal.aborted, "the deadline");
    expect(node.replies).toHaveLength(before);
  });

  it("gives up the loads and the timer of a call whose connection closed", async () => {
    const node = await startNode();
    holdReads(node.client);
    const clear = vi.spyOn(ServedDeadline.prototype, "clear");
    const { reply } = ask(node, "size", [big()], 60_000);
    await waitFor(() => node.client.leases.waitingReads > 0, "the node to read");
    expect(clear).not.toHaveBeenCalled();
    node.client.close();
    await failure(reply);
    await waitFor(() => clear.mock.calls.length > 0, "the call to end");
    expect(node.service.calls).toBe(0);
  });
});

describe("the invocation context", () => {
  it("comes after the declared arguments, where no argument of the caller can be", async () => {
    const node = await startNode();
    const index = node.index("pair");
    await node.client.invoke(node.id, index, 1);
    let [a, b, call] = node.service.received as [unknown, unknown, InvocationContext];
    expect([a, b]).toEqual([1, undefined]);
    expect(call.timeLeft).toBeUndefined();
    expect(call.signal.aborted).toBe(false);

    await node.client.invokeWith(node.id, index, [1, 2, "forged", 4], { deadline: 60_000 });
    [a, b, call] = node.service.received as [unknown, unknown, InvocationContext];
    expect([a, b]).toEqual([1, 2]);
    expect(node.service.received).toHaveLength(3);
    expect(call.signal).toBeInstanceOf(AbortSignal);
    expect(call.timeLeft).toBeGreaterThan(50_000);

    await node.client.staticCallWith(node.typeId, node.index("twice"), [2], { deadline: 60_000 });
    expect(Service.lastContext!.timeLeft).toBeGreaterThan(50_000);
  });

  it("is not part of the definition a peer receives", () => {
    const definition = (context: boolean): { id: bigint; info: Uint8Array } => {
      class Defined extends Resource {
        @Export(t.i32, [t.i32], { context })
        plain(x: number, _call?: InvocationContext): number {
          return x;
        }
        @Export(t.i32, [], { context, streamMode: StreamMode.Push })
        static *stream(_call?: InvocationContext): Generator<number> {
          yield 1;
        }
      }
      const warehouse = new Warehouse();
      const local = warehouse.getLocalTypeDefByType(Defined);
      return { id: local.id, info: compose(typeDefInfoFromTypeDef(local.id, local.kind, warehouse.getTypeDef(Defined))) };
    };
    expect(definition(true)).toEqual(definition(false));
  });

  it("needs the arguments to be declared, none included", () => {
    expect(() => {
      class Undeclared extends Resource {
        @Export(t.i32, undefined, { context: true })
        ask(x: number, _call: InvocationContext): number {
          return x;
        }
      }
      return Undeclared;
    }).toThrow("@Export of 'ask' takes a context and declares no arguments; give their types, [] for none.");
    expect(() => {
      class Declared extends Resource {
        @Export(t.i32, [], { context: true })
        ask(_call: InvocationContext): number {
          return 0;
        }
      }
      return Declared;
    }).not.toThrow();
  });
});

describe("a stream with a deadline", () => {
  it("ends at it, whatever its source waits for, and tells the source", async () => {
    const node = await startNode();
    const release = gate(node.service);
    const { callbackId } = ask(node, "ticks", [], 600);
    await waitFor(() => repliesTo(node, callbackId).length === 3, "the end");
    const ended = [EpPacketReply.Stream, EpPacketReply.Chunk, EpPacketReply.PermissionError];
    expect(repliesTo(node, callbackId)).toEqual(ended);
    expect(node.service.context!.signal.reason).toMatchObject(EXCEEDED(600));
    expect(invocationsOf(node.server)).toBe(0);
    // The item it was making is not sent, and its end answers nothing more.
    release();
    await waitFor(() => node.service.cleanedUp, "the source to be closed");
    await sleep(20);
    expect(repliesTo(node, callbackId)).toEqual(ended);
  });

  it("ends at it when its source never waits", async () => {
    const node = await startNode();
    const { reply, callbackId } = ask(node, "flood", [], 50);
    expect(await failure(reply)).toMatchObject(EXCEEDED(50));
    expect(node.service.cleanedUp).toBe(true);
    const { items } = node.service;
    await sleep(20);
    expect(node.service.items).toBe(items);
    const replies = repliesTo(node, callbackId);
    expect(replies.indexOf(EpPacketReply.PermissionError)).toBe(replies.length - 1);
  });

  it("ends at it while it is halted, and answers the pull that waits", async () => {
    const node = await startNode();
    ignoreCallerDeadlines(node.client);
    const stream = node.client.invokeStreamWith<number>(StreamMode.Pull, node.id, node.index("count"), [], {
      deadline: 600,
    });
    const items = stream[Symbol.asyncIterator]();
    expect((await items.next()).value).toBe(1);
    const { callbackId } = node.calls()[0];
    await stream.halt();
    expect(await failure(items.next())).toMatchObject(EXCEEDED(600));
    await waitFor(() => node.service.cleanedUp, "the source to be closed");
    expect(invocationsOf(node.server)).toBe(0);
    await waitFor(() => pendingOf(node.client) === 0, "every request to be answered");
    expect(repliesTo(node, callbackId)).toEqual([EpPacketReply.Stream, EpPacketReply.Chunk, EpPacketReply.PermissionError]);
  });

  it("that finishes before it is answered Completed, once", async () => {
    const node = await startNode();
    const { reply, callbackId } = ask(node, "brief", [], 400);
    await reply;
    await sleep(500);
    expect(repliesTo(node, callbackId)).toEqual([EpPacketReply.Stream, EpPacketReply.Chunk, EpPacketReply.Completed]);
  });

  it("is not ended by a TerminateExecution that comes to run after it", async () => {
    const node = await startNode();
    gate(node.service);
    const warehouse = node.server.warehouse!;
    const evaluate = warehouse.evaluateManagers.bind(warehouse);
    const { callbackId } = ask(node, "ticks", [], 600);
    await waitFor(() => node.service.items === 1, "the first item");
    vi.spyOn(warehouse, "evaluateManagers").mockImplementation((context) => {
      // The deadline passes while the managers judge the request, with its timer behind them.
      if (context.action === ActionType.TerminateExecution) {
        const until = performance.now() + 700;
        while (performance.now() < until);
      }
      return evaluate(context);
    });
    const terminated = node.client.sendRequest(EpPacketRequest.TerminateExecution, callbackId);
    expect(await failure(terminated)).toMatchObject({ code: ExceptionCode.NotAllowed });
    expect(repliesTo(node, callbackId)).toEqual([EpPacketReply.Stream, EpPacketReply.Chunk, EpPacketReply.PermissionError]);
  });

  it("fails at the caller against a node that ignores it", async () => {
    ignoreDeadlines();
    const node = await startNode();
    gate(node.service);
    const stream = node.client.invokeStreamWith<number>(StreamMode.Push, node.id, node.index("ticks"), [], {
      deadline: 150,
    });
    const items = stream[Symbol.asyncIterator]();
    expect((await items.next()).value).toBe(1);
    expect(await failure(items.next())).toMatchObject(EXCEEDED(150));
    expect(pendingOf(node.client)).toBe(0);
  });

  it("that is terminated before it is answered Completed, once", async () => {
    const node = await startNode();
    const release = gate(node.service);
    const stream = node.client.invokeStreamWith<number>(StreamMode.Push, node.id, node.index("ticks"), [], {
      deadline: 60_000,
    });
    await waitFor(() => node.service.items === 1, "the first item");
    const { callbackId } = node.calls()[0];
    const terminated = stream.terminate();
    await waitFor(() => node.service.context!.signal.aborted, "the source to be told");
    release();
    await terminated;
    await waitFor(() => node.service.cleanedUp, "the source to be closed");
    await sleep(20);
    expect(repliesTo(node, callbackId)).toEqual([EpPacketReply.Stream, EpPacketReply.Chunk, EpPacketReply.Completed]);
  });
});

describe("a stream whose source does not close", () => {
  const closings: Array<[string, () => Promise<IteratorResult<never>>]> = [
    ["never settles", () => new Promise(() => undefined)],
    ["rejects", () => Promise.reject(new Error("It does not close."))],
    [
      "throws",
      () => {
        throw new Error("It does not close.");
      },
    ],
  ];

  it.each(closings)("is terminated, and answered once, when return() %s", async (_name, returns) => {
    const node = await startNode();
    node.service.returns = returns;
    const rejections = await unhandled(async () => {
      const stream = node.client.invokeStream<number>(StreamMode.Push, node.id, node.index("stubborn"));
      await waitFor(() => node.service.items === 1, "the first item");
      const { callbackId } = node.calls()[0];
      await stream.terminate();
      await stream;
      expect(pendingOf(node.client)).toBe(0);
      expect(invocationsOf(node.server)).toBe(0);
      await sleep(20);
      expect(repliesTo(node, callbackId)).toEqual([EpPacketReply.Stream, EpPacketReply.Chunk, EpPacketReply.Completed]);
    });
    expect(rejections).toEqual([]);
  });

  it.each(closings)("is answered one error for an item it may not give, when return() %s", async (_name, returns) => {
    const node = await startNode();
    node.service.returns = returns;
    const reply = node.client.invokeStream(StreamMode.Push, node.id, node.index("misfit"));
    expect(await failure(reply)).toMatchObject({ type: ErrorType.Exception, code: ExceptionCode.RuntimeException });
    await sleep(20);
    expect(repliesTo(node, node.calls()[0].callbackId)).toEqual([EpPacketReply.Stream, EpPacketReply.ExecutionError]);
  });

  it.each(closings)("raises no unhandled rejection at the close of the connection, when return() %s", async (_name, returns) => {
    const node = await startNode();
    node.service.returns = returns;
    const rejections = await unhandled(async () => {
      const stream = node.client.invokeStream(StreamMode.Push, node.id, node.index("stubborn"));
      await waitFor(() => node.service.items === 1, "the first item");
      node.client.close();
      await failure(stream);
      await waitFor(() => invocationsOf(node.server) === 0, "the stream to end");
    });
    expect(rejections).toEqual([]);
  });
});

describe("a relay", () => {
  async function startRelay(settings: { serverInline?: number } = {}) {
    const origin = await startNode(settings);
    const warehouse = new Warehouse();
    warehouse.registerManager(new AllowAll(), true);
    await warehouse.put("sys", new MemoryStore());
    await warehouse.open();
    origin.client.warehouse = warehouse;
    await warehouse.put("sys/relay", origin.client.getAttachedResource(origin.id)!);
    // A resource of the relay's own.
    const local = await warehouse.put("sys/local", new Service());
    const listener = await EpServer.listen({
      port: 0,
      warehouse,
      allowUnauthorized: true,
      inlineTensorLimit: settings.serverInline,
    });
    const downstream = await EpConnection.connect(`ws://127.0.0.1:${listener.port}`, new Warehouse());
    open.unshift(async () => {
      downstream.close();
      await listener.close();
    });
    const viaRelay = (await downstream.get("sys/relay")) as unknown as EpResource;
    const relayEnd = [...listener.connections][0];
    const replies = watch(relayEnd, EpPacketMethod.Reply);
    return { origin, downstream, calls: watchCalls(downstream), viaRelay, replies, relayEnd, local };
  }

  it("sends on less than it received", async () => {
    const { origin, calls, viaRelay } = await startRelay();
    expect(await viaRelay.invoke(origin.index("add"), [1], { deadline: 60_000 })).toBe(2);
    const received = (await deadlineOf(calls()[0]))!;
    const sent = (await deadlineOf(origin.calls()[0]))!;
    expect(sent).toBeLessThan(received);
    expect(sent).toBeGreaterThan(50_000);
    expect(origin.service.context!.timeLeft).toBeLessThanOrEqual(sent);

    await viaRelay.invoke(origin.index("add"), [1]);
    expect(await deadlineOf(origin.calls()[1])).toBeNull();
  });

  it("sends nothing on with less than a millisecond left", async () => {
    const { origin, viaRelay } = await startRelay();
    vi.spyOn(ServedDeadline.prototype, "timeLeft", "get").mockReturnValue(0);
    const reply = viaRelay.invoke(origin.index("add"), [1], { deadline: 60_000 });
    expect(await failure(reply)).toMatchObject(EXCEEDED(60_000));
    expect(origin.calls()).toHaveLength(0);
  });

  it("stops reading, at the deadline, a lease it forwards that came back to a function of its own", async () => {
    const { origin, downstream, viaRelay, relayEnd, local } = await startRelay({ serverInline: 1024 });
    ignoreCallerDeadlines(downstream);
    const handle = (await viaRelay.invokeLeased(origin.index("make"), [64])) as TensorLease;
    holdReads(origin.server);
    const reply = downstream.invokeWith(local.instance!.id, origin.index("size"), [handle], { deadline: 600 });
    await waitFor(() => origin.server.leases.waitingReads > 0, "the relay to read");
    expect(await failure(reply)).toMatchObject(EXCEEDED(600));
    await waitFor(() => relayEnd.leases.admittedArgumentLoad === 0, "the call to end");
    expect(pendingOf(origin.client)).toBe(0);
    expect(local.calls).toBe(0);
  });

  it("answers a call whose deadline passed, once, and drops what comes from upstream later", async () => {
    const { origin, downstream, calls, viaRelay, replies } = await startRelay();
    ignoreCallerDeadlines(downstream);
    const release = gate(origin.service);
    expect(await failure(viaRelay.invoke(origin.index("add"), [1], { deadline: 600 }))).toMatchObject({
      type: ErrorType.Management,
      code: ExceptionCode.DeadlineExceeded,
    });
    expect(origin.service.calls).toBe(1);
    await waitFor(() => origin.service.context!.signal.aborted, "the origin's deadline");
    release();
    await sleep(50);
    expect(replies.filter(({ callbackId }) => callbackId === calls()[0].callbackId)).toHaveLength(1);
    expect(pendingOf(origin.client)).toBe(0);
  });
});
