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
  never: Promise<void> = new Promise(() => {});

  @Export(t.dynamic, [], { streamMode: StreamMode.Pull })
  async *pulled(): AsyncGenerator<unknown> {
    yield* this.items;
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
  const server = await EpServer.listen({ port: 0, warehouse });
  cleanup.push(() => server.close());
  return { warehouse, server };
}

/** A client of the node of `source`, directly or through a relay. */
async function start(relayed = false) {
  const origin = await host();
  const source = await origin.warehouse.put("sys/source", new Source());
  let { server } = origin;
  if (relayed) {
    const relay = await host();
    const upstream = await EpConnection.connect(`ws://127.0.0.1:${server.port}`, relay.warehouse);
    cleanup.push(() => upstream.close());
    const held = (await upstream.get("sys/source")) as EpResource;
    await relay.warehouse.put("sys/source", upstream.getAttachedResource(held.instanceId)!);
    server = relay.server;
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
  return { source, client, node, proxy, index, record, id: proxy.instanceId };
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
