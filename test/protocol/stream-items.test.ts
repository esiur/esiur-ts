import { afterEach, describe, expect, it } from "vitest";
import { AsyncException } from "../../src/core/AsyncException.js";
import { AsyncStreamReply } from "../../src/core/AsyncStreamReply.js";
import { ErrorType } from "../../src/core/ErrorType.js";
import { ExceptionCode } from "../../src/core/ExceptionCode.js";
import { compose, parse } from "../../src/data/Codec.js";
import { merge, uint32ToBytes } from "../../src/data/DC.js";
import { t } from "../../src/data/descriptors.js";
import { Tensor } from "../../src/data/Tensor.js";
import { u32 } from "../../src/data/widths.js";
import { StreamErrors } from "../../src/data/StreamItems.js";
import { TduIdentifier } from "../../src/data/TduIdentifier.js";
import { StreamMode } from "../../src/data/types/StreamMode.js";
import { EpPacket } from "../../src/net/packets/EpPacket.js";
import { EpPacketMethod } from "../../src/net/packets/EpPacketMethod.js";
import { EpPacketReply } from "../../src/net/packets/EpPacketReply.js";
import { EpPacketRequest } from "../../src/net/packets/EpPacketRequest.js";
import { EpConnection } from "../../src/protocol/EpConnection.js";
import { EpResource } from "../../src/protocol/EpResource.js";
import { EpServer } from "../../src/protocol/EpServer.js";
import { Export } from "../../src/resource/decorators.js";
import { Record as EsiurRecord } from "../../src/resource/records.js";
import { Resource } from "../../src/resource/Resource.js";
import { Warehouse } from "../../src/resource/Warehouse.js";
import type { IPermissionsManager } from "../../src/security/permissions/IPermissionsManager.js";
import { Ruling } from "../../src/security/permissions/Ruling.js";
import { MemoryStore } from "../../src/stores/MemoryStore.js";

// The two messages of a stream that are lists, docs/stream-items.md: Chunk is [Value] and
// PullStream is [Execution], and what an application streams stays what it was.

class Label extends EsiurRecord {
  @Export(t.string) accessor text = "";
}

class Source extends Resource {
  items: unknown[] = [];
  closed = 0;
  @Export(t.dynamic) accessor linked: unknown = null;
  never: Promise<void> = new Promise(() => {});

  @Export(t.dynamic, [], { streamMode: StreamMode.Pull })
  async *pulled(): AsyncGenerator<unknown> {
    try {
      yield* this.items;
    } finally {
      this.closed++;
    }
  }

  /** A function that returns what the node gives it. */
  @Export(t.dynamic)
  first(): unknown {
    return this.items[0];
  }

  @Export(t.dynamic, [], { streamMode: StreamMode.Push })
  *pushed(): Generator<unknown> {
    yield* this.items;
  }

  /** A call that is not a stream and does not end by itself. */
  @Export(t.dynamic)
  async waits(): Promise<unknown> {
    await this.never;
    return null;
  }
}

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

const cleanup: (() => unknown)[] = [];
afterEach(async () => {
  for (const end of cleanup.splice(0).reverse()) await end();
});

async function host(): Promise<{ warehouse: Warehouse; server: EpServer }> {
  const warehouse = new Warehouse();
  warehouse.registerManager(new AllowAll(), true);
  await warehouse.put("sys", new MemoryStore());
  await warehouse.open();
  const server = await EpServer.listen({ allowUnauthorized: true, port: 0, warehouse });
  cleanup.push(() => server.close());
  return { warehouse, server };
}

/** A client of the node of `source`, directly or through a relay. */
async function start(relayed = false) {
  const origin = await host();
  const source = await origin.warehouse.put("sys/source", new Source());
  let { server } = origin;
  let holder = origin.warehouse;
  let upstream: EpConnection | undefined;
  if (relayed) {
    const relay = await host();
    const next = await EpConnection.connect(`ws://127.0.0.1:${server.port}`, relay.warehouse);
    upstream = next;
    cleanup.push(() => next.close());
    const held = (await upstream.get("sys/source")) as EpResource;
    await relay.warehouse.put("sys/source", upstream.getAttachedResource(held.instanceId)!);
    server = relay.server;
    holder = relay.warehouse;
  }
  const client = await EpConnection.connect(`ws://127.0.0.1:${server.port}`, new Warehouse());
  cleanup.push(() => client.close());
  const proxy = (await client.get("sys/source")) as EpResource;
  const index = (name: string): number => proxy.typeDef.getFunctionByName(name)!.index;
  const node = [...server.connections][0] as EpConnection;

  /** The packets a side sent from now on, as they were composed. */
  const record = (connection: EpConnection): EpPacket[] => {
    const sent: EpPacket[] = [];
    const send = connection.send.bind(connection);
    connection.send = (message: Uint8Array): void => {
      const packet = new EpPacket();
      if (packet.parse(message, 0, message.length) > 0) sent.push(packet);
      send(message);
    };
    return sent;
  };
  /** The end at the node of the source: of the client's connection, or of the relay's. */
  const originNode = [...origin.server.connections][0] as EpConnection;
  return { source, client, node, originNode, origin: origin.warehouse, holder, upstream, proxy, index, record, id: proxy.instanceId };
}

const valueBytes = (packet: EpPacket): Uint8Array =>
  packet.tdu!.data.subarray(packet.tdu!.tduOffset, packet.tdu!.tduOffset + packet.tdu!.totalLength);

const failure = async (work: PromiseLike<unknown>): Promise<AsyncException> => {
  const error = await Promise.resolve(work).then(
    () => undefined,
    (e: unknown) => e,
  );
  expect(error).toBeInstanceOf(AsyncException);
  return error as AsyncException;
};

async function until(condition: () => boolean): Promise<void> {
  await expect.poll(condition, { timeout: 5000, interval: 5 }).toBe(true);
}

/** The items every kind of stream passes: what is no list, what is one, and what looks like the message. */
const ITEMS: unknown[] = [5, "Hello", null, [], [1, 2], [[1, 2]], [null], [[]], [5, null], true];

describe.each([
  ["directly", false],
  ["through a relay", true],
] as const)("a stream %s", (_, relayed) => {
  it.each([
    ["pulled", StreamMode.Pull],
    ["pushed", StreamMode.Push],
  ] as const)("gives the items of %s as they are, each in a list on the wire", async (name, mode) => {
    const { source, client, node, index, record, id } = await start(relayed);
    source.items = [...ITEMS];
    const replies = record(node);
    const received: unknown[] = [];
    for await (const item of client.invokeStream(mode, id, index(name))) received.push(item);

    expect(received).toEqual(ITEMS);
    const chunks = replies.filter((packet) => packet.method === EpPacketMethod.Reply && packet.reply === EpPacketReply.Chunk);
    expect(chunks).toHaveLength(ITEMS.length);
    chunks.forEach((chunk, at) => {
      expect(chunk.tdu!.identifier).toBe(TduIdentifier.List);
      // Exactly one item: the value as it is written anywhere else.
      const { payloadOffset, payloadLength, data } = chunk.tdu!;
      expect([...data.subarray(payloadOffset, payloadOffset + payloadLength)]).toEqual([...compose(ITEMS[at])]);
    });
  });

  it("gives records, tensors and the stream's own resource in their order", async () => {
    const { source, client, node, index, record, id } = await start(relayed);
    const label = new Label();
    label.text = "kept";
    source.items = [label, source, "between", Tensor.fromArray(t.f32, [0.5, 2]), source];
    const replies = record(node);
    const received: unknown[] = [];
    for await (const item of client.invokeStream(StreamMode.Push, id, index("pushed"))) received.push(item);

    expect(received).toHaveLength(5);
    expect((received[0] as Label).text).toBe("kept");
    expect(received[1]).toBeInstanceOf(EpResource);
    expect(received[2]).toBe("between");
    expect([...(received[3] as Tensor).shape]).toEqual([2]);
    expect((received[4] as EpResource).instanceId).toBe(id);
    // `[resource]` is a List here and not the ResourceList an array of resources is elsewhere.
    for (const packet of replies)
      if (packet.method === EpPacketMethod.Reply && packet.reply === EpPacketReply.Chunk)
        expect(packet.tdu!.identifier).toBe(TduIdentifier.List);
  });
});

describe("PullStream", () => {
  it("is a list of the unsigned callback id", async () => {
    const { source, client, index, record, id } = await start();
    source.items = [1];
    const requests = record(client);
    const stream = client.invokeStream(StreamMode.Pull, id, index("pulled"));
    for await (const _ of stream) void _;

    const call = requests.find((packet) => packet.request === EpPacketRequest.InvokeFunction)!;
    const pulls = requests.filter((packet) => packet.method === EpPacketMethod.Request && packet.request === EpPacketRequest.PullStream);
    expect(pulls).toHaveLength(2);
    for (const pull of pulls) {
      expect(pull.tdu!.identifier).toBe(TduIdentifier.List);
      expect(pull.tdu!.data[pull.tdu!.payloadOffset]).toBe(TduIdentifier.UInt8);
      expect(parse(valueBytes(pull))).toEqual([call.callbackId]);
    }
  });

  it("leaves the other requests about an execution a bare id", async () => {
    const { source, client, index, record, id } = await start();
    source.items = [1, 2, 3];
    const requests = record(client);
    const stream = client.invokeStream(StreamMode.Pull, id, index("pulled"));
    const items = stream[Symbol.asyncIterator]();
    await items.next();
    await failure(stream.halt()); // not pausable, which ends the stream for its caller
    const call = requests.find((packet) => packet.request === EpPacketRequest.InvokeFunction)!;
    const halt = requests.find((packet) => packet.method === EpPacketMethod.Request && packet.request === EpPacketRequest.HaltExecution)!;
    expect(parse(valueBytes(halt))).toBe(call.callbackId);
  });

  it("is answered ParseError when it is no list that starts with an id, and the stream goes on", async () => {
    const { source, client, record, index, id } = await start();
    source.items = ["first", "second"];
    const requests = record(client);
    const stream = client.invokeStream(StreamMode.Pull, id, index("pulled"));
    const items = stream[Symbol.asyncIterator]();
    expect((await items.next()).value).toBe("first");
    const { callbackId } = requests.find((packet) => packet.request === EpPacketRequest.InvokeFunction)!;

    for (const args of [[u32(callbackId)], [[]], [["5"]], [[null]], [[-1]], []])
      expect(await failure(client.sendRequest(EpPacketRequest.PullStream, ...args))).toMatchObject({
        type: ErrorType.Management,
        code: ExceptionCode.ParseError,
        message: StreamErrors.pull,
      });
    expect(await failure(client.sendRequest(EpPacketRequest.PullStream, [u32(0xfffffff0)]))).toMatchObject({
      type: ErrorType.Management,
      code: ExceptionCode.NotAllowed,
    });
    expect((await items.next()).value).toBe("second");
  });

  it("is answered as ever when an item follows the id", async () => {
    const { source, client, index, record, id } = await start();
    source.items = ["first", "second"];
    const requests = record(client);
    const stream = client.invokeStream(StreamMode.Pull, id, index("pulled"));
    const received: unknown[] = [];
    stream.chunk((item) => received.push(item));
    await until(() => stream.started);
    const { callbackId } = requests.find((packet) => packet.request === EpPacketRequest.InvokeFunction)!;
    await client.sendRequest(EpPacketRequest.PullStream, [u32(callbackId), u32(16)]);
    await until(() => received.length > 0);
    // One item a request: a count is a later version's.
    expect(received).toEqual(["first"]);
  });
});

describe("a Chunk", () => {
  const chunk = (callbackId: number, value: Uint8Array | null): Uint8Array =>
    value ? EpPacket.composeReply(EpPacketReply.Chunk, callbackId, value) : merge(Uint8Array.of(0x89), uint32ToBytes(callbackId));

  const REFUSED: Array<[string, Uint8Array | null]> = [
    ["without a value", null],
    ["with a bare text", compose("Hello")],
    ["with a bare null", compose(null)],
    ["with an empty list", compose([])],
  ];

  it.each(REFUSED)("%s ends its stream with ParseError, after the items before it", async (_, value) => {
    const { source, client, node, index, record, id } = await start();
    source.items = ["kept"];
    const requests = record(client);
    const stream = client.invokeStream(StreamMode.Pull, id, index("pulled"));
    const items = stream[Symbol.asyncIterator]();
    expect((await items.next()).value).toBe("kept");
    const { callbackId } = requests.find((packet) => packet.request === EpPacketRequest.InvokeFunction)!;

    node.send(chunk(callbackId, value));
    expect(await failure(stream)).toMatchObject({
      type: ErrorType.Management,
      code: ExceptionCode.ParseError,
      message: StreamErrors.item,
    });
    expect(client.isConnected).toBe(true);
    const after: unknown[] = [];
    for await (const item of client.invokeStream(StreamMode.Push, id, index("pushed"))) after.push(item);
    expect(after).toEqual(["kept"]);
  });

  it("of a call that is not a stream is read the same", async () => {
    const { client, node, index, record, id } = await start();
    const requests = record(client);
    const reply = client.invoke(id, index("waits"));
    expect(reply).not.toBeInstanceOf(AsyncStreamReply);
    const received: unknown[] = [];
    reply.chunk((item) => received.push(item));
    await until(() => requests.length > 0);
    const { callbackId } = requests[0];

    node.send(chunk(callbackId, compose([[1, 2]])));
    node.send(chunk(callbackId, compose(["part"])));
    await until(() => received.length === 2);
    expect(received).toEqual([[1, 2], "part"]);

    node.send(chunk(callbackId, compose("part")));
    expect(await failure(reply)).toMatchObject({ code: ExceptionCode.ParseError, message: StreamErrors.item });
    expect(client.isConnected).toBe(true);
  });

  it("may have items after its value, which are not even decoded", async () => {
    const { client, node, index, record, id } = await start();
    const requests = record(client);
    const reply = client.invoke(id, index("waits"));
    const received: unknown[] = [];
    reply.chunk((item) => received.push(item));
    await until(() => requests.length > 0);

    // The second item claims five bytes of text and has none.
    const value = compose("Hello");
    node.send(chunk(requests[0].callbackId, Uint8Array.of(0x4a, value.length + 2, ...value, 0x49, 0x05)));
    await until(() => received.length === 1);
    expect(received).toEqual(["Hello"]);
  });

  it("whose value runs past its list cannot be decoded", async () => {
    const { client, node, index, record, id } = await start();
    const requests = record(client);
    const reply = client.invoke(id, index("waits"));
    await until(() => requests.length > 0);
    node.send(chunk(requests[0].callbackId, Uint8Array.of(0x4a, 0x03, 0x49, 0x05, 0x48)));
    expect(await failure(reply)).toMatchObject({ type: ErrorType.Management, code: ExceptionCode.ParseError });
    expect(client.isConnected).toBe(true);
  });
});

const internals = (connection: EpConnection) =>
  connection as unknown as Record<"requests" | "calls" | "invocations" | "chunkDecodeQueues", Map<number, unknown>>;

const bare = (callbackId: number): Uint8Array => EpPacket.composeReply(EpPacketReply.Chunk, callbackId, compose("bare"));

describe.each([
  ["directly", false],
  ["through a relay", true],
] as const)("an item the caller cannot take, %s", (_, relayed) => {
  it("stops the source at the node, and leaves nothing of the stream", async () => {
    const { source, client, originNode, node, index, record, id } = await start(relayed);
    source.items = ["kept", "never asked for"];
    const calls = record(client);
    const stream = client.invokeStream(StreamMode.Pull, id, index("pulled"));
    const items = stream[Symbol.asyncIterator]();
    expect((await items.next()).value).toBe("kept");

    // The node sends one the connection next to it cannot read.
    const [callbackId] = internals(originNode).invocations.keys();
    originNode.send(bare(callbackId));
    expect(await failure(items.next())).toMatchObject({ code: ExceptionCode.ParseError, message: StreamErrors.item });

    await until(() => source.closed === 1);
    for (const connection of [originNode, node]) await until(() => internals(connection).invocations.size === 0);
    const { requests, calls: pending, chunkDecodeQueues } = internals(client);
    await until(() => requests.size === 0);
    expect([pending.size, chunkDecodeQueues.size]).toEqual([0, 0]);
    expect(client.isConnected).toBe(true);
    const ended = calls.filter((packet) => packet.method === EpPacketMethod.Request && packet.request === EpPacketRequest.TerminateExecution);
    // Through a relay it is the relay that could not read the item, and that stops the source.
    expect(ended).toHaveLength(relayed ? 0 : 1);
  });
});

describe("a call that is not a stream, through a relay", () => {
  async function waiting() {
    const started = await start(true);
    const { client, originNode, index, id } = started;
    const sent: number[] = [];
    const received: unknown[] = [];
    const request = originNode as unknown as { servedCalls: Map<number, unknown> };
    const reply = client.invoke(id, index("waits"));
    reply.chunk((item) => received.push(item));
    await until(() => request.servedCalls.size === 1);
    sent.push(...request.servedCalls.keys());
    const send = (value: Uint8Array, kind = EpPacketReply.Chunk): void => originNode.send(EpPacket.composeReply(kind, sent[0], value));
    return { ...started, reply, received, send };
  }

  it("gives its caller the chunks, in their order and before the result", async () => {
    const { source, originNode, reply, received, send } = await waiting();
    const label = new Label();
    label.text = "waits for its type";
    send(compose([label], source.instance!.warehouse, originNode));
    send(compose([[1, 2]]));
    send(compose(["last"]));
    send(compose("done"), EpPacketReply.Completed);
    expect(await reply).toBe("done");
    expect(received).toHaveLength(3);
    expect((received[0] as Label).text).toBe("waits for its type");
    expect(received.slice(1)).toEqual([[1, 2], "last"]);
  });

  it("ends with the error of a chunk its caller cannot be sent, once", async () => {
    const { node, received, reply, send, record } = await waiting();
    const replies = record(node);
    Object.defineProperty(node, "session", { value: { ...node.session, remoteMaximumPacketSize: 200 } });
    send(compose(["first"]));
    send(compose(["x".repeat(300)]));
    send(compose(["dropped"]));
    send(compose("dropped too"), EpPacketReply.Completed);
    expect(await failure(reply)).toMatchObject({ type: ErrorType.Exception, code: ExceptionCode.ParserLimitExceeded });
    await until(() => (node as unknown as { servedCalls: Map<number, unknown> }).servedCalls.size === 0);
    expect(received).toEqual(["first"]);
    expect(replies.map((packet) => packet.reply)).toEqual([EpPacketReply.Chunk, EpPacketReply.ExecutionError]);
  });
});

describe("a resource of the node that its relay has not put in its warehouse", () => {
  const MESSAGE = "A resource of another node cannot be passed on: this node has not put it in its warehouse.";

  async function withOther() {
    const started = await start(true);
    const other = await started.origin.put("sys/other", new Source());
    return { ...started, other };
  }

  it("fails the call that returns it, alone or inside a value", async () => {
    const { source, client, other, index, id } = await withOther();
    for (const result of [other, [other, source], [1, [other]]]) {
      source.items = [result];
      expect(await failure(client.invoke(id, index("first")))).toMatchObject({
        type: ErrorType.Exception,
        code: ExceptionCode.RuntimeException,
        message: expect.stringContaining(MESSAGE),
      });
    }
    source.items = [[source, null]];
    expect(((await client.invoke(id, index("first"))) as EpResource[])[0].instanceId).toBe(id);
  });

  it("ends a stream, after the items before it, and stops the source", async () => {
    const { source, client, other, index, id } = await withOther();
    source.items = ["before", other, "after"];
    const stream = client.invokeStream(StreamMode.Pull, id, index("pulled"));
    const items = stream[Symbol.asyncIterator]();
    expect((await items.next()).value).toBe("before");
    expect((await failure(items.next())).message).toContain(MESSAGE);
    await until(() => source.closed === 1);
  });

  it("arrives once the relay has put it there", async () => {
    const { source, client, other, index, id, holder, upstream } = await withOther();
    const held = (await upstream!.get("sys/other")) as EpResource;
    await holder.put("sys/other", upstream!.getAttachedResource(held.instanceId)!);
    source.items = [other];
    expect(await client.invoke(id, index("first"))).toBeInstanceOf(EpResource);
  });

  it("is null in a property, so that the resource holding it can be attached", async () => {
    const { source, proxy, other } = await withOther();
    const held = proxy as unknown as { linked: unknown };
    source.linked = "set";
    await until(() => held.linked === "set");
    source.linked = other;
    await until(() => held.linked === null);
  });
});
