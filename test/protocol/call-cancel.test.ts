import { afterEach, describe, expect, it, vi } from "vitest";
import type { AsyncException } from "../../src/core/AsyncException.js";
import type { AsyncReply } from "../../src/core/AsyncReply.js";
import { ErrorType } from "../../src/core/ErrorType.js";
import { ExceptionCode } from "../../src/core/ExceptionCode.js";
import { parse } from "../../src/data/Codec.js";
import { t } from "../../src/data/descriptors.js";
import { composeCallRequest } from "../../src/data/Leases.js";
import { Tensor } from "../../src/data/Tensor.js";
import { StreamMode } from "../../src/data/types/StreamMode.js";
import { u16, u32 } from "../../src/data/widths.js";
import { EpPacket } from "../../src/net/packets/EpPacket.js";
import { EpPacketMethod } from "../../src/net/packets/EpPacketMethod.js";
import { EpPacketNotification } from "../../src/net/packets/EpPacketNotification.js";
import { EpPacketReply } from "../../src/net/packets/EpPacketReply.js";
import { EpPacketRequest } from "../../src/net/packets/EpPacketRequest.js";
import { ServedDeadline, type InvocationContext } from "../../src/protocol/CallDeadline.js";
import { EpConnection } from "../../src/protocol/EpConnection.js";
import type { EpResource } from "../../src/protocol/EpResource.js";
import { EpServer } from "../../src/protocol/EpServer.js";
import { Export } from "../../src/resource/decorators.js";
import { Resource } from "../../src/resource/Resource.js";
import { Warehouse } from "../../src/resource/Warehouse.js";
import { MemoryStore } from "../../src/stores/MemoryStore.js";
import { ActionType } from "../../src/security/permissions/ActionType.js";
import type { IPermissionsManager } from "../../src/security/permissions/IPermissionsManager.js";
import { Ruling } from "../../src/security/permissions/Ruling.js";

/**
 * Cancelling a call that is not a stream with `TerminateExecution` (docs/call-deadline.md,
 * "Cancel"), between esiur-ts peers over a WebSocket. `ask` sends a call with no cancel of the
 * caller's own, and `terminate` the request, so that what the node does is seen.
 */

class Managers implements IPermissionsManager {
  readonly managerCategory = "permissions" as const;
  readonly settings = undefined;
  /** Whether `TerminateExecution` is refused. */
  refuseTerminate = false;
  applicable(_resource: unknown, _session: unknown, action: ActionType): Ruling {
    return action === ActionType.TerminateExecution && this.refuseTerminate ? Ruling.Denied : Ruling.Allowed;
  }
  initialize(): boolean {
    return true;
  }
}

class Service extends Resource {
  static gate: Promise<void> | null = null;
  static context: InvocationContext | null = null;
  calls = 0;
  context: InvocationContext | null = null;
  gate: Promise<void> | null = null;
  items = 0;
  cleanedUp = false;

  @Export(t.i32, [t.i32], { context: true })
  async add(x: number, call: InvocationContext): Promise<number> {
    this.calls++;
    this.context = call;
    if (this.gate) await this.gate;
    return x + 1;
  }

  @Export(t.tensor(t.f32), [t.i32], { context: true })
  async make(rows: number, call: InvocationContext): Promise<Tensor> {
    this.calls++;
    this.context = call;
    if (this.gate) await this.gate;
    return Tensor.zeros(t.f32, [rows, 64]);
  }

  @Export(t.i32, [t.tensor(t.f32)])
  async size(x: Tensor): Promise<number> {
    this.calls++;
    if (this.gate) await this.gate;
    return (x.data as Float32Array).length;
  }

  @Export(t.i32, [t.i32], { context: true })
  static async twice(x: number, call: InvocationContext): Promise<number> {
    Service.context = call;
    if (Service.gate) await Service.gate;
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
}

type Proxied = EpResource & { add(x: number): AsyncReply<number> };

const CANCELLED = {
  type: ErrorType.Management,
  code: ExceptionCode.Cancelled,
  message: "The call was cancelled.",
};

const open: (() => Promise<void>)[] = [];

afterEach(async () => {
  vi.restoreAllMocks();
  for (const close of open.splice(0)) await close();
  Service.gate = null;
  Service.context = null;
  EpConnection.StaleFlushPollMs = 50;
});

interface Node {
  service: Service;
  managers: Managers;
  warehouse: Warehouse;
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
  /** The requests the client sent. */
  requests: EpPacket[];
}

async function startNode(settings: { clientInline?: number; serverInline?: number } = {}): Promise<Node> {
  const warehouse = new Warehouse();
  const managers = new Managers();
  warehouse.registerManager(managers, true);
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
    managers,
    warehouse,
    id,
    typeId: warehouse.getLocalTypeDefByType(Service).id,
    listener,
    client,
    server,
    remote,
    index: (name) => typeDef.getFunctionByName(name)!.index,
    replies: watch(server, EpPacketMethod.Reply),
    requests: watch(client, EpPacketMethod.Request),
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

/** The calls among the requests a client sent. */
function callsOf(node: Node): EpPacket[] {
  return node.requests.filter(
    ({ request }) => request === EpPacketRequest.InvokeFunction || request === EpPacketRequest.StaticCall,
  );
}

/** The callback ids the `TerminateExecution` requests a client sent name. */
function terminationsOf(node: Node): number[] {
  return node.requests
    .filter(({ request }) => request === EpPacketRequest.TerminateExecution)
    .map(({ tdu }) => Number(parse(tdu!.data, tdu!.tduOffset)));
}

/** Calls a function with no cancel of the caller's own; its tensors are leased. */
function ask(node: Node, name: string, args: unknown[]): { reply: AsyncReply; callbackId: number } {
  const { leases } = node.client;
  const values = args.map((value) =>
    value instanceof Tensor ? leases.ownedLeaseRef(leases.registerOwnedLease(value, { call: {} })) : value,
  );
  const target = [u32(node.id), u16(node.index(name))];
  const internal = node.client as unknown as {
    sendComposedRequest(action: EpPacketRequest, value: Uint8Array): { reply: AsyncReply; callbackId: number };
  };
  return internal.sendComposedRequest(
    EpPacketRequest.InvokeFunction,
    composeCallRequest(target, values, { senderParity: 0 }).value,
  );
}

function terminate(node: Node, callbackId: number): AsyncReply {
  return node.client.sendRequest(EpPacketRequest.TerminateExecution, callbackId);
}

/** The replies of the node to one request, by code. */
function repliesTo(node: Node, callbackId: number): EpPacketReply[] {
  return node.replies.filter((packet) => packet.callbackId === callbackId).map((packet) => packet.reply);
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

const pendingOf = (connection: EpConnection): number =>
  (connection as unknown as { requests: Map<number, unknown> }).requests.size;
const servedOf = (connection: EpConnection): number =>
  (connection as unknown as { servedCalls: Map<number, unknown> }).servedCalls.size;

const big = (): Tensor => Tensor.zeros(t.f32, [64, 64]); // 16 KiB

describe("the clock of a served call", () => {
  it("is ended once by a cancel, which the deadline does not end again", () => {
    vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout", "performance"] });
    try {
      const answers: Array<[number | null, number]> = [];
      const done = vi.fn();
      const served = new ServedDeadline((milliseconds, ending) => answers.push([milliseconds, ending.code]), done);
      const signal = served.signal;
      served.start(250);
      expect(served.cancel()).toBe(true);
      expect(answers).toEqual([[null, ExceptionCode.Cancelled]]);
      expect(signal.reason).toMatchObject(CANCELLED);
      expect(served.passed).toBe(true);
      expect(served.cancelled).toBe(true);
      expect(done).toHaveBeenCalledTimes(1);
      vi.advanceTimersByTime(1000);
      expect(served.cancel()).toBe(false);
      expect(answers).toHaveLength(1);
      expect(done).toHaveBeenCalledTimes(1);

      // A deadline that passed by the clock, behind a late timer, wins over a cancel.
      const late = new ServedDeadline((milliseconds, ending) => answers.push([milliseconds, ending.code]));
      late.start(100);
      vi.spyOn(performance, "now").mockReturnValue(performance.now() + 200);
      expect(late.cancel()).toBe(false);
      expect(answers[1]).toEqual([100, ExceptionCode.DeadlineExceeded]);
      expect(late.cancelled).toBe(false);

      // One that was cleared, as a call is when it is answered, is not cancelled.
      const cleared = new ServedDeadline(() => answers.push([-1, -1]), done);
      cleared.clear();
      expect(done).toHaveBeenCalledTimes(2);
      expect(cleared.cancel()).toBe(false);
      expect(answers).toHaveLength(2);
    } finally {
      vi.useRealTimers();
    }
  });
});

describe("a node that is sent TerminateExecution for a call", () => {
  it("cancels a running function: answers the call Cancelled once, then the request, and drops the late result", async () => {
    const node = await startNode({ serverInline: 1024 });
    const register = vi.spyOn(node.server.leases, "registerOwnedLeases");
    const release = gate(node.service);
    const { reply, callbackId } = ask(node, "make", [64]);
    await waitFor(() => node.service.calls === 1, "the call to run");
    const { signal } = node.service.context!;
    expect(signal.aborted).toBe(false);

    const terminated = terminate(node, callbackId);
    expect(await terminated).toBeUndefined();
    expect(await failure(reply)).toMatchObject(CANCELLED);
    expect(signal.aborted).toBe(true);
    expect(signal.reason).toMatchObject(CANCELLED);
    // The call is answered before the request.
    const order = node.replies.map((packet) => packet.callbackId);
    expect(order.indexOf(callbackId)).toBeLessThan(order.lastIndexOf(node.requests.at(-1)!.callbackId));
    expect(servedOf(node.server)).toBe(0);

    release();
    await sleep(50);
    expect(register).not.toHaveBeenCalled();
    expect(node.server.leases.ownedCount).toBe(0);
    expect(repliesTo(node, callbackId)).toEqual([EpPacketReply.PermissionError]);
    // A second one finds no call in progress.
    expect(await failure(terminate(node, callbackId))).toMatchObject({ code: ExceptionCode.NotAllowed });
  });

  it("cancels a static call", async () => {
    const node = await startNode();
    let release!: () => void;
    Service.gate = new Promise((resolve) => (release = resolve));
    const reply = node.client.staticCallWith(node.typeId, node.index("twice"), [2], {});
    await waitFor(() => Service.context !== null, "the call to run");
    const { callbackId } = callsOf(node)[0];
    await terminate(node, callbackId);
    expect(await failure(reply)).toMatchObject(CANCELLED);
    expect(Service.context!.signal.reason).toMatchObject(CANCELLED);
    release();
    await sleep(20);
    expect(repliesTo(node, callbackId)).toEqual([EpPacketReply.PermissionError]);
  });

  it("stops loading the arguments of one, and does not run it", async () => {
    const node = await startNode({ clientInline: 1024 });
    const held = holdReads(node.client);
    const { reply, callbackId } = ask(node, "size", [big()]);
    await waitFor(() => node.client.leases.waitingReads > 0, "the node to read");
    await terminate(node, callbackId);
    expect(await failure(reply)).toMatchObject(CANCELLED);
    await waitFor(() => node.server.leases.heldCount === 0, "the node to drop its handles");
    expect(node.server.leases.admittedArgumentLoad).toBe(0);
    expect(pendingOf(node.server)).toBe(0);
    held.unsent = 0;
    await sleep(50);
    expect(node.service.calls).toBe(0);
    expect(repliesTo(node, callbackId)).toEqual([EpPacketReply.PermissionError]);
  });

  it.each([
    ["the connection's", (node: Node) => (node.server.maximumArgumentLoad = 24 * 1024)],
    ["the process's", (node: Node) => (node.warehouse.configuration.maximumArgumentLoad = 24 * 1024)],
  ])("takes one out of %s queue for admission, and the next one goes on", async (_name, bound) => {
    const node = await startNode({ clientInline: 1024 });
    bound(node);
    const release = gate(node.service);
    const first = node.remote.invoke(node.index("size"), [big()]);
    await waitFor(() => node.service.calls === 1, "the first call to run");
    const second = ask(node, "size", [big()]);
    const third = ask(node, "size", [big()]);
    await sleep(50);
    expect(node.service.calls).toBe(1);

    await terminate(node, second.callbackId);
    expect(await failure(second.reply)).toMatchObject(CANCELLED);
    release();
    expect(await first).toBe(64 * 64);
    expect(await third.reply).toBe(64 * 64);
    expect(node.service.calls).toBe(2);
    await waitFor(() => node.server.leases.admittedArgumentLoad === 0, "the admissions to end");
    expect(repliesTo(node, second.callbackId)).toEqual([EpPacketReply.PermissionError]);
  });

  it("cancels one whose managers delay it, which then does not run", async () => {
    const node = await startNode();
    const evaluate = node.warehouse.evaluateManagers.bind(node.warehouse);
    vi.spyOn(node.warehouse, "evaluateManagers").mockImplementation((context) => {
      const evaluation = evaluate(context);
      if (context.action === ActionType.Execute) Object.defineProperty(evaluation, "delay", { value: 200 });
      return evaluation;
    });
    const { reply, callbackId } = ask(node, "add", [1]);
    await sleep(20);
    await terminate(node, callbackId);
    expect(await failure(reply)).toMatchObject(CANCELLED);
    await sleep(250);
    expect(node.service.calls).toBe(0);
    expect(repliesTo(node, callbackId)).toEqual([EpPacketReply.PermissionError]);
  });

  it("answers NotAllowed for a callback id with no call in progress", async () => {
    const node = await startNode();
    expect(await failure(terminate(node, 99_999))).toMatchObject({
      type: ErrorType.Management,
      code: ExceptionCode.NotAllowed,
    });
    const { reply, callbackId } = ask(node, "add", [1]);
    expect(await reply).toBe(2);
    expect(await failure(terminate(node, callbackId))).toMatchObject({ code: ExceptionCode.NotAllowed });
    expect(repliesTo(node, callbackId)).toEqual([EpPacketReply.Completed]);
    expect(servedOf(node.server)).toBe(0);
  });

  it("leaves the call running when the managers refuse the request", async () => {
    const node = await startNode();
    node.managers.refuseTerminate = true;
    const release = gate(node.service);
    const { reply, callbackId } = ask(node, "add", [1]);
    await waitFor(() => node.service.calls === 1, "the call to run");
    expect(await failure(terminate(node, callbackId))).toMatchObject({
      type: ErrorType.Management,
      code: ExceptionCode.NotAllowed,
    });
    expect(node.service.context!.signal.aborted).toBe(false);
    release();
    expect(await reply).toBe(2);
    expect(repliesTo(node, callbackId)).toEqual([EpPacketReply.Completed]);
  });

  it("ends a running stream as it always has, Completed", async () => {
    const node = await startNode();
    const release = gate(node.service);
    const { callbackId } = ask(node, "ticks", []);
    await waitFor(() => node.service.items === 1, "the first item");
    expect(await terminate(node, callbackId)).toBeUndefined();
    release();
    await waitFor(() => node.service.cleanedUp, "the source to be closed");
    await sleep(20);
    expect(repliesTo(node, callbackId)).toEqual([EpPacketReply.Stream, EpPacketReply.Chunk, EpPacketReply.Completed]);
    expect(servedOf(node.server)).toBe(0);
  });

  it("answers a call once when its deadline passes while the managers judge the request", async () => {
    const node = await startNode();
    gate(node.service);
    const internal = node.client as unknown as {
      sendComposedRequest(action: EpPacketRequest, value: Uint8Array): { reply: AsyncReply; callbackId: number };
    };
    const target = [u32(node.id), u16(node.index("add"))];
    const { reply, callbackId } = internal.sendComposedRequest(
      EpPacketRequest.InvokeFunction,
      composeCallRequest(target, [1], { senderParity: 0, deadline: 300 }).value,
    );
    await waitFor(() => node.service.calls === 1, "the call to run");
    const evaluate = node.warehouse.evaluateManagers.bind(node.warehouse);
    vi.spyOn(node.warehouse, "evaluateManagers").mockImplementation((context) => {
      // The deadline passes while the managers judge the request, with its timer behind them.
      if (context.action === ActionType.TerminateExecution) {
        const until = performance.now() + 500;
        while (performance.now() < until);
      }
      return evaluate(context);
    });
    expect(await failure(terminate(node, callbackId))).toMatchObject({ code: ExceptionCode.NotAllowed });
    expect(await failure(reply)).toMatchObject({ code: ExceptionCode.DeadlineExceeded });
    expect(repliesTo(node, callbackId)).toEqual([EpPacketReply.PermissionError]);
  });

  it("answers a call once when it is cancelled before its deadline", async () => {
    const node = await startNode();
    const release = gate(node.service);
    const reply = node.remote.invoke(node.index("add"), [1], { deadline: 150 });
    await waitFor(() => node.service.calls === 1, "the call to run");
    const { callbackId } = callsOf(node)[0];
    await terminate(node, callbackId);
    expect(await failure(reply)).toMatchObject(CANCELLED);
    await sleep(250);
    release();
    await sleep(20);
    expect(node.service.context!.signal.reason).toMatchObject(CANCELLED);
    expect(repliesTo(node, callbackId)).toEqual([EpPacketReply.PermissionError]);
  });
});

describe("a caller that cancels a call", () => {
  it("fails it at once, sends TerminateExecution, and the node stops the function", async () => {
    const node = await startNode();
    const release = gate(node.service);
    const controller = new AbortController();
    const reply = node.remote.invoke(node.index("add"), [1], { signal: controller.signal });
    await waitFor(() => node.service.calls === 1, "the call to run");
    const { callbackId } = callsOf(node)[0];
    controller.abort(new Error("Whatever the reason."));
    expect(reply.failed).toBe(true);
    expect(await failure(reply)).toMatchObject(CANCELLED);
    expect(pendingOf(node.client)).toBe(1); // the TerminateExecution
    expect(terminationsOf(node)).toEqual([callbackId]);
    await waitFor(() => node.service.context!.signal.aborted, "the function to be told");
    await waitFor(() => pendingOf(node.client) === 0, "the answer to the request");
    release();
    await sleep(20);
    expect(repliesTo(node, callbackId)).toEqual([EpPacketReply.PermissionError]);
    expect(await node.remote.invoke(node.index("add"), [4])).toBe(5);
  });

  it("sends nothing for a signal that is already aborted", async () => {
    const node = await startNode();
    const reply = node.remote.invoke(node.index("add"), [1], { signal: AbortSignal.abort() });
    expect(await failure(reply)).toMatchObject(CANCELLED);
    expect(callsOf(node)).toHaveLength(0);
    expect(terminationsOf(node)).toEqual([]);
    expect(pendingOf(node.client)).toBe(0);
  });

  it("sends nothing after the call is answered", async () => {
    const node = await startNode();
    const controller = new AbortController();
    expect(await node.remote.invoke(node.index("add"), [1], { signal: controller.signal })).toBe(2);
    controller.abort();
    expect(terminationsOf(node)).toEqual([]);
    expect(pendingOf(node.client)).toBe(0);
  });

  it("ends its argument leases, so a node that loads stops", async () => {
    const node = await startNode({ clientInline: 1024 });
    // A node that cancels only streams: only the leases stop it.
    vi.spyOn(ServedDeadline.prototype, "cancel").mockReturnValue(false);
    const held = holdReads(node.client);
    const notifications = watch(node.client, EpPacketMethod.Notification);
    const controller = new AbortController();
    const reply = node.remote.invoke(node.index("size"), [big()], { signal: controller.signal });
    await waitFor(() => node.client.leases.waitingReads > 0, "the node to read");
    controller.abort();
    expect(await failure(reply)).toMatchObject(CANCELLED);
    expect(notifications.map((packet) => packet.notification)).toContain(EpPacketNotification.LeaseEnded);
    expect(node.client.leases.ownedCount).toBe(0);
    held.unsent = 0;
    await waitFor(() => node.server.leases.heldCount === 0, "the node to drop its handles");
    expect(node.service.calls).toBe(0);
  });

  it("sends nothing for a call cancelled while the handles of another connection load", async () => {
    const node = await startNode({ serverInline: 1024 });
    const other = await EpConnection.connect(`ws://127.0.0.1:${node.listener.port}`, new Warehouse());
    open.unshift(async () => other.close());
    await waitFor(() => [...node.listener.connections].filter((end) => end.isAuthenticated).length === 2, "the other end");
    const end = [...node.listener.connections].find((connection) => connection !== node.server)!;
    const foreign = (await other.invokeLeased(node.id, node.index("make"), 64)) as unknown as Tensor;

    const held = holdReads(end);
    const controller = new AbortController();
    const reply = node.client.invokeWith(node.id, node.index("size"), [foreign], { signal: controller.signal });
    await waitFor(() => end.leases.waitingReads > 0, "the caller to read");
    controller.abort();
    expect(await failure(reply)).toMatchObject(CANCELLED);
    held.unsent = 0;
    await sleep(100);
    expect(callsOf(node)).toHaveLength(0);
    expect(terminationsOf(node)).toEqual([]);
  });

  it("ignores NotAllowed from a node that cancels only streams, and the late reply", async () => {
    const node = await startNode();
    vi.spyOn(ServedDeadline.prototype, "cancel").mockReturnValue(false);
    const release = gate(node.service);
    const controller = new AbortController();
    const rejections = await unhandled(async () => {
      const reply = node.remote.invoke(node.index("add"), [1], { signal: controller.signal });
      await waitFor(() => node.service.calls === 1, "the call to run");
      const { callbackId } = callsOf(node)[0];
      controller.abort();
      expect(await failure(reply)).toMatchObject(CANCELLED);
      await waitFor(() => pendingOf(node.client) === 0, "the answer to the request");
      const [request] = node.requests.filter(({ request }) => request === EpPacketRequest.TerminateExecution);
      expect(repliesTo(node, request.callbackId)).toEqual([EpPacketReply.PermissionError]);
      release();
      await waitFor(() => repliesTo(node, callbackId).length === 1, "the late reply");
      expect(repliesTo(node, callbackId)).toEqual([EpPacketReply.Completed]);
    });
    expect(rejections).toEqual([]);
    expect(node.client.isConnected).toBe(true);
    expect(await node.remote.invoke(node.index("add"), [4])).toBe(5);
  });

  it("ends a stream, which the node ends Completed", async () => {
    const node = await startNode();
    const release = gate(node.service);
    const controller = new AbortController();
    const stream = node.client.invokeStreamWith<number>(StreamMode.Push, node.id, node.index("ticks"), [], {
      signal: controller.signal,
    });
    const items = stream[Symbol.asyncIterator]();
    expect((await items.next()).value).toBe(1);
    const { callbackId } = callsOf(node)[0];
    controller.abort();
    expect(await failure(items.next())).toMatchObject(CANCELLED);
    expect(terminationsOf(node)).toEqual([callbackId]);
    // The source never waits once it is let go: it is let go once the node has ended the stream.
    await waitFor(() => repliesTo(node, callbackId).includes(EpPacketReply.Completed), "the end of the stream");
    release();
    await waitFor(() => node.service.cleanedUp, "the source to be closed");
    await waitFor(() => pendingOf(node.client) === 0, "every request to be answered");
    expect(repliesTo(node, callbackId)).toEqual([EpPacketReply.Stream, EpPacketReply.Chunk, EpPacketReply.Completed]);
  });

  it("is passed on by a relay, which cancels the call it sent on", async () => {
    const origin = await startNode();
    const warehouse = new Warehouse();
    warehouse.registerManager(new Managers(), true);
    await warehouse.put("sys", new MemoryStore());
    await warehouse.open();
    origin.client.warehouse = warehouse;
    await warehouse.put("sys/relay", origin.client.getAttachedResource(origin.id)!);
    const listener = await EpServer.listen({ port: 0, warehouse, allowUnauthorized: true });
    const downstream = await EpConnection.connect(`ws://127.0.0.1:${listener.port}`, new Warehouse());
    open.unshift(async () => {
      downstream.close();
      await listener.close();
    });
    const viaRelay = (await downstream.get("sys/relay")) as unknown as EpResource;

    const release = gate(origin.service);
    const controller = new AbortController();
    const reply = viaRelay.invoke(origin.index("add"), [1], { signal: controller.signal });
    await waitFor(() => origin.service.calls === 1, "the call to reach the origin");
    controller.abort();
    expect(await failure(reply)).toMatchObject(CANCELLED);
    await waitFor(() => origin.service.context!.signal.aborted, "the origin to be told");
    expect(origin.service.context!.signal.reason).toMatchObject(CANCELLED);
    expect(terminationsOf(origin)).toEqual([callsOf(origin)[0].callbackId]);
    release();
    await waitFor(() => pendingOf(origin.client) === 0, "the relay's requests to be answered");
  });
});
