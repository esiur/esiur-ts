import { describe, it, expect, vi, afterEach } from "vitest";
import { EpConnection } from "../../src/protocol/EpConnection.js";
import { EpServer } from "../../src/protocol/EpServer.js";
import { Warehouse } from "../../src/resource/Warehouse.js";
import { MemoryStore } from "../../src/stores/MemoryStore.js";
import { Resource } from "../../src/resource/Resource.js";
import { Export } from "../../src/resource/decorators.js";
import { t, typedList } from "../../src/data/descriptors.js";
import { u16, u32, u64 } from "../../src/data/widths.js";
import { compose } from "../../src/data/Codec.js";
import { merge } from "../../src/data/DC.js";
import { EpPacket } from "../../src/net/packets/EpPacket.js";
import { EpPacketRequest } from "../../src/net/packets/EpPacketRequest.js";
import { EpPacketReply } from "../../src/net/packets/EpPacketReply.js";
import { EpPacketNotification } from "../../src/net/packets/EpPacketNotification.js";
import {
  EpAuthPacketHeader,
  EpFeature,
  EP_LOCAL_FEATURES,
  readFeatures,
} from "../../src/net/packets/EpAuthPacketHeader.js";
import { AsyncException } from "../../src/core/AsyncException.js";
import { ErrorType } from "../../src/core/ErrorType.js";
import { ExceptionCode } from "../../src/core/ExceptionCode.js";
import type { IPermissionsManager } from "../../src/security/permissions/IPermissionsManager.js";
import { Ruling } from "../../src/security/permissions/Ruling.js";
import { ActionType } from "../../src/security/permissions/ActionType.js";

/** The rules of docs/protocol-compatibility.md, each against a real node and a real client. */

class CounterResource extends Resource {
  @Export(t.i32) accessor counts = 0;

  @Export(t.i32, [t.i32])
  twice(value: number): number {
    return value * 2;
  }
}

class DenyingPermissionsManager implements IPermissionsManager {
  readonly managerCategory = "permissions" as const;
  readonly settings = undefined;

  applicable(_resource: unknown, _session: unknown, action: ActionType): Ruling {
    return action === ActionType.SetProperty || action === ActionType.Execute
      ? Ruling.Denied
      : Ruling.Allowed;
  }

  initialize(): boolean {
    return true;
  }
}

/**
 * A TDU of the extension class that is neither `TypeContinuation` nor `TypeOfTarget`: framed
 * by every version 2 peer, decoded by none.
 */
const unreadable = Uint8Array.of(0xc2);

interface Internals {
  callbackCounter: number;
  requests: Map<number, unknown>;
  processRequest: (...args: unknown[]) => void;
  composeArgs: (args: unknown[]) => Uint8Array | undefined;
  populateLocalLimitHeaders: () => void;
  localHeaders: Map<number, unknown>;
  direction: string;
}

const internals = (connection: EpConnection): Internals => connection as unknown as Internals;

/** A list TDU over items that are already composed. */
function listOf(...items: Uint8Array[]): Uint8Array {
  const payload = merge(...items);
  expect(payload.length).toBeLessThan(256);
  return merge(Uint8Array.of(0x42 | (1 << 3), payload.length), payload);
}

function hex(bytes: Uint8Array): string {
  return [...bytes].map((b) => b.toString(16).padStart(2, "0")).join(" ");
}

async function waitFor(predicate: () => boolean, timeoutMs = 1500): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (predicate()) return;
    await new Promise((resolve) => setTimeout(resolve, 10));
  }
  expect(predicate()).toBe(true);
}

async function failure(work: PromiseLike<unknown>): Promise<AsyncException> {
  try {
    await work;
  } catch (error) {
    return AsyncException.from(error);
  }
  throw new Error("The request was expected to fail.");
}

/**
 * Makes every responder of this process state `features` in place of what the library lists:
 * `undefined` for a node that sends no `Features` header at all.
 */
function respondersState(features: unknown): void {
  const prototype = EpConnection.prototype as unknown as Internals;
  const original = prototype.populateLocalLimitHeaders;
  vi.spyOn(prototype, "populateLocalLimitHeaders").mockImplementation(function (this: Internals) {
    original.call(this);
    if (this.direction !== "responder") return;
    if (features === undefined) this.localHeaders.delete(EpAuthPacketHeader.Features);
    else this.localHeaders.set(EpAuthPacketHeader.Features, features);
  });
}

async function start(options: { deny?: boolean; reconnect?: boolean } = {}) {
  const wh = new Warehouse();
  if (options.deny) wh.registerManager(new DenyingPermissionsManager(), true);
  await wh.put("sys", new MemoryStore());
  const counter = await wh.put("sys/counter", new CounterResource());
  await wh.open();

  const server = await EpServer.listen({ allowUnauthorized: true, port: 0, warehouse: wh });
  const client = await EpConnection.connect(
    `ws://127.0.0.1:${server.port}`,
    options.reconnect ? { autoReconnect: true, reconnectInterval: 20 } : undefined,
  );
  const node = (): EpConnection => [...server.connections][0];
  const id = counter.instance!.id;

  return {
    wh,
    counter,
    server,
    client,
    node,
    id,
    typeDef: wh.getTypeDef(CounterResource),
    async stop() {
      client.close();
      await server.close();
    },
  };
}

/** A request of `client` that the node never answers, so the test can answer it. */
function pendingRequest(client: EpConnection, node: EpConnection) {
  internals(node).processRequest = () => {};
  const reply = client.sendRequest(EpPacketRequest.KeepAlive, new Date(), u32(0));
  return { reply, callbackId: internals(client).callbackCounter };
}

afterEach(() => {
  vi.restoreAllMocks();
});

describe("Features header", () => {
  it("is a TypedList<UInt16> of the features this library answers", () => {
    expect([...EP_LOCAL_FEATURES]).toEqual([1, 2, 3, 4]);
    expect(hex(compose(typedList(t.u16, [...EP_LOCAL_FEATURES])))).toBe(FEATURES_HEX);
  });

  it("reaches both peers with the version", async () => {
    const { client, node, stop } = await start();

    expect([...client.remoteFeatures].sort()).toEqual([1, 2, 3, 4]);
    expect([...node().remoteFeatures].sort()).toEqual([1, 2, 3, 4]);
    expect(client.supports(EpFeature.Reattach)).toBe(true);
    expect(node().supports(EpFeature.KeepAlive)).toBe(true);
    expect(client.supports(99)).toBe(false);

    await stop();
  });

  it("reads a list of integers of any width and ignores nothing it can count", () => {
    expect([...readFeatures([1, 300, 70_000, 5n])]).toEqual([1, 300, 70_000, 5]);
    expect(readFeatures([]).size).toBe(0);
  });

  it("treats an absent or malformed value as an empty list", () => {
    for (const value of [undefined, null, "1,2", 7, new Map(), [1, "2"], [1.5], [-1], [1, null]])
      expect(readFeatures(value).size).toBe(0);
  });

  it("does not fail the handshake when the peer sends no Features header", async () => {
    respondersState(undefined);
    const { client, node, stop } = await start();

    expect(client.isConnected).toBe(true);
    expect(client.remoteFeatures.size).toBe(0);
    expect(client.supports(EpFeature.Reattach)).toBe(false);
    // The client still stated its own.
    expect(node().supports(EpFeature.Reattach)).toBe(true);

    await stop();
  });

  it("does not fail the handshake when the Features header is no list of integers", async () => {
    respondersState("everything");
    const { client, stop } = await start();

    expect(client.isConnected).toBe(true);
    expect(client.remoteFeatures.size).toBe(0);

    await stop();
  });

  it("keeps the numbers it does not know", async () => {
    respondersState(typedList(t.u32, [1, 4, 90_000]));
    const { client, stop } = await start();

    expect(client.supports(EpFeature.Reattach)).toBe(true);
    expect(client.supports(EpFeature.Journal)).toBe(false);
    expect(client.supports(90_000)).toBe(true);

    await stop();
  });
});

describe("a node that does not list Reattach", () => {
  it("is asked for the resource again after a reconnect", async () => {
    respondersState(typedList(t.u16, [EpFeature.KeepAlive]));
    const { client, server, counter, id, typeDef, stop } = await start({ reconnect: true });
    const res = (await client.attach(id, typeDef)) as { counts: number; age: number };
    expect(res.counts).toBe(0);

    const sent = vi.spyOn(client, "sendRequest");
    for (const connection of [...server.connections]) connection.close();
    await waitFor(() => !client.isConnected);
    await waitFor(() => server.connections.size === 0);

    counter.counts = 5;
    await waitFor(() => client.isConnected && res.counts === 5);
    expect(res.age).toBe(counter.instance!.age);

    const actions = sent.mock.calls.map((call) => call[0]);
    expect(actions).toContain(EpPacketRequest.AttachResource);
    expect(actions).not.toContain(EpPacketRequest.ReattachResource);

    // The proxy the application holds is attached on the new session.
    counter.counts = 6;
    await waitFor(() => res.counts === 6);

    await stop();
  });

  it("is asked for the resource again when a copy has to be resynchronized", async () => {
    respondersState(undefined);
    const { client, node, counter, id, typeDef, stop } = await start();
    const res = (await client.attach(id, typeDef)) as { counts: number };

    counter.counts = 3;
    await waitFor(() => res.counts === 3);

    const sent = vi.spyOn(client, "sendRequest");
    node().send(unreadablePropertyNotification(id, counter));
    await waitFor(() => sent.mock.calls.some((call) => call[0] === EpPacketRequest.AttachResource));
    expect(sent.mock.calls.map((call) => call[0])).not.toContain(EpPacketRequest.ReattachResource);

    counter.counts = 4;
    await waitFor(() => res.counts === 4);
    expect(client.isConnected).toBe(true);

    await stop();
  });
});

describe("unknown reply code", () => {
  it("fails the request it answers and leaves nothing pending", async () => {
    const { client, node, stop } = await start();
    const { reply, callbackId } = pendingRequest(client, node());

    node().send(EpPacket.composeReply(0x07 as EpPacketReply, callbackId));
    const error = await failure(reply);

    expect(error.type).toBe(ErrorType.Management);
    expect(error.code).toBe(ExceptionCode.NotSupported);
    expect(error.message).toBe("Reply 0x07 is not supported.");
    expect(internals(client).requests.has(callbackId)).toBe(false);
    expect(client.isConnected).toBe(true);

    await stop();
  });

  it("is ended with or without a value", async () => {
    const { client, node, stop } = await start();
    const { reply, callbackId } = pendingRequest(client, node());

    node().send(EpPacket.composeReply(0x1f as EpPacketReply, callbackId, compose("later")));
    const error = await failure(reply);

    expect(error.code).toBe(ExceptionCode.NotSupported);
    expect(error.message).toBe("Reply 0x1F is not supported.");

    await stop();
  });
});

describe("a reply that cannot be read", () => {
  for (const [name, kind] of [
    ["PermissionError", EpPacketReply.PermissionError],
    ["ExecutionError", EpPacketReply.ExecutionError],
    ["Progress", EpPacketReply.Progress],
    ["Warning", EpPacketReply.Warning],
    ["Propagated", EpPacketReply.Propagated],
  ] as const)
    it(`fails that request only (${name})`, async () => {
      const { client, node, stop } = await start();
      const { reply, callbackId } = pendingRequest(client, node());

      node().send(EpPacket.composeReply(kind, callbackId, unreadable));
      const error = await failure(reply);

      expect(error.type).toBe(ErrorType.Management);
      expect(error.code).toBe(ExceptionCode.ParseError);
      expect(internals(client).requests.has(callbackId)).toBe(false);
      expect(client.isConnected).toBe(true);

      await stop();
    });
});

function unreadablePropertyNotification(id: number, counter: CounterResource): Uint8Array {
  const cursor = counter.instance!.cursor;
  return EpPacket.composeNotification(
    EpPacketNotification.PropertyModified,
    listOf(
      compose(id),
      compose(cursor.generation.data),
      compose(u64(cursor.revision + 1n)),
      compose(new Date()),
      compose(u16(0)),
      unreadable,
    ),
  );
}

describe("a notification whose value cannot be decoded", () => {
  it("is dropped, keeps the connection and resynchronizes the property", async () => {
    const { client, node, counter, id, typeDef, stop } = await start();
    const res = (await client.attach(id, typeDef)) as { counts: number };

    counter.counts = 3;
    await waitFor(() => res.counts === 3);

    const sent = vi.spyOn(client, "sendRequest");
    node().send(unreadablePropertyNotification(id, counter));

    // The copy is no longer trusted: the node is asked for the whole state.
    await waitFor(() => sent.mock.calls.some((call) => call[0] === EpPacketRequest.ReattachResource));
    expect(res.counts).toBe(3);
    expect(client.isConnected).toBe(true);

    counter.counts = 4;
    await waitFor(() => res.counts === 4);
    expect(client.isConnected).toBe(true);

    await stop();
  });

  it("is dropped for an event, and later occurrences still arrive", async () => {
    const { client, node, counter, id, typeDef, stop } = await start();
    const res = (await client.attach(id, typeDef)) as { counts: number };
    const cursor = counter.instance!.cursor;

    node().send(
      EpPacket.composeNotification(
        EpPacketNotification.EventOccurred,
        listOf(
          compose(id),
          compose(cursor.generation.data),
          compose(u64(cursor.revision + 1n)),
          compose(new Date()),
          compose(u16(0)),
          unreadable,
        ),
      ),
    );

    counter.counts = 8;
    await waitFor(() => res.counts === 8);
    expect(client.isConnected).toBe(true);

    await stop();
  });

  it("is dropped for an index the type does not have", async () => {
    const { client, node, counter, id, typeDef, stop } = await start();
    const res = (await client.attach(id, typeDef)) as { counts: number };
    const cursor = counter.instance!.cursor;

    node().send(
      EpPacket.composeNotification(
        EpPacketNotification.PropertyModified,
        compose([
          id,
          cursor.generation.data,
          u64(cursor.revision + 1n),
          new Date(),
          u16(40),
          "of a later definition",
        ]),
      ),
    );

    counter.counts = 9;
    await waitFor(() => res.counts === 9);
    expect(client.isConnected).toBe(true);
    expect((res as unknown as { properties: unknown[] }).properties[40]).toBeUndefined();

    await stop();
  });
});

describe("every request is answered", () => {
  async function expectParseError(work: PromiseLike<unknown>): Promise<void> {
    const error = await failure(work);
    expect(error.type).toBe(ErrorType.Management);
    expect(error.code).toBe(ExceptionCode.ParseError);
  }

  it("answers a ReattachResource that is no list with ParseError", async () => {
    const { client, id, stop } = await start();
    await expectParseError(client.sendRequest(EpPacketRequest.ReattachResource, id));
    expect(client.isConnected).toBe(true);
    await stop();
  });

  it("answers a ReattachResource with fewer than three items with ParseError", async () => {
    const { client, counter, id, stop } = await start();
    await expectParseError(
      client.sendRequest(
        EpPacketRequest.ReattachResource,
        id,
        counter.instance!.cursor.generation.data,
      ),
    );
    await expectParseError(
      client.sendRequest(EpPacketRequest.ReattachResource, id, "no generation", u64(0n)),
    );
    await stop();
  });

  for (const [name, action] of [
    ["Subscribe", EpPacketRequest.Subscribe],
    ["Unsubscribe", EpPacketRequest.Unsubscribe],
    ["ReattachResource", EpPacketRequest.ReattachResource],
    ["AttachResource", EpPacketRequest.AttachResource],
    ["InvokeFunction", EpPacketRequest.InvokeFunction],
    ["SetProperty", EpPacketRequest.SetProperty],
    ["QueryResourceJournal", EpPacketRequest.QueryResourceJournal],
    ["GetResourceIdByLink", EpPacketRequest.GetResourceIdByLink],
    ["DetachResource", EpPacketRequest.DetachResource],
    ["TypeDefById", EpPacketRequest.TypeDefById],
    ["PullStream", EpPacketRequest.PullStream],
    ["KeepAlive", EpPacketRequest.KeepAlive],
  ] as const)
    it(`answers a ${name} with an undecodable payload with ParseError`, async () => {
      const { client, stop } = await start();
      vi.spyOn(internals(client), "composeArgs").mockReturnValueOnce(unreadable);
      await expectParseError(client.sendRequest(action, 1));
      expect(client.isConnected).toBe(true);
      await stop();
    });

  it("answers a Subscribe that is no list, or has one item, with ParseError", async () => {
    const { client, id, stop } = await start();
    await client.attach(id);
    await expectParseError(client.sendRequest(EpPacketRequest.Subscribe, id));
    await expectParseError(client.sendRequest(EpPacketRequest.Subscribe, [id]));
    await expectParseError(client.sendRequest(EpPacketRequest.Unsubscribe, id));
    await stop();
  });

  it("answers a request it does not know with NotSupported", async () => {
    const { client, stop } = await start();
    const error = await failure(client.sendRequest(0x16 as EpPacketRequest, 1));
    expect(error.type).toBe(ErrorType.Management);
    expect(error.code).toBe(ExceptionCode.NotSupported);
    await stop();
  });
});

describe("KeepAlive", () => {
  it("is answered with the node's time and the jitter", async () => {
    const { client, stop } = await start();

    const before = Date.now();
    const first = (await client.sendRequest(EpPacketRequest.KeepAlive, new Date(), u32(0))) as unknown[];
    expect(first).toHaveLength(2);
    expect(first[0]).toBeInstanceOf(Date);
    expect((first[0] as Date).getTime()).toBeGreaterThanOrEqual(before - 5);
    expect((first[0] as Date).getTime()).toBeLessThanOrEqual(Date.now() + 5);
    // The first has nothing to compare with.
    expect(Number(first[1])).toBe(0);

    await new Promise((resolve) => setTimeout(resolve, 60));
    // An interval that is far from the one the node measured.
    const second = (await client.sendRequest(
      EpPacketRequest.KeepAlive,
      new Date(),
      u32(10_060),
    )) as unknown[];
    const jitter = Number(second[1]);
    expect(Number.isInteger(jitter)).toBe(true);
    expect(jitter).toBeGreaterThan(9_000);
    expect(jitter).toBeLessThanOrEqual(10_060);

    await stop();
  });

  it("is answered without a warehouse", async () => {
    const { client, node, stop } = await start();
    node().warehouse = undefined;

    const reply = (await client.sendRequest(EpPacketRequest.KeepAlive, new Date(), u32(0))) as unknown[];
    expect(reply[0]).toBeInstanceOf(Date);

    await stop();
  });

  it("answers what is not a time and an interval with ParseError", async () => {
    const { client, stop } = await start();

    for (const args of [[new Date()], ["now", u32(0)], [new Date(), "soon"], [new Date(), -1]]) {
      const error = await failure(client.sendRequest(EpPacketRequest.KeepAlive, ...args));
      expect(error.type).toBe(ErrorType.Management);
      expect(error.code).toBe(ExceptionCode.ParseError);
    }

    await stop();
  });
});

describe("permission denials", () => {
  it("answers a denied SetProperty with the Exception error SetPropertyDenied", async () => {
    const { client, id, typeDef, stop } = await start({ deny: true });
    await client.attach(id, typeDef);

    const error = await failure(client.set(id, 0, 5));
    expect(error.type).toBe(ErrorType.Exception);
    expect(error.code).toBe(ExceptionCode.SetPropertyDenied);

    await stop();
  });

  it("answers a denied InvokeFunction with the Management error InvokeDenied", async () => {
    const { client, id, typeDef, stop } = await start({ deny: true });
    await client.attach(id, typeDef);

    const error = await failure(client.invoke(id, 0, 21));
    expect(error.type).toBe(ErrorType.Management);
    expect(error.code).toBe(ExceptionCode.InvokeDenied);

    await stop();
  });
});

/** `Typed` with 6 bytes: the descriptor `TypedList<UInt16>`, then the four numbers packed. */
const FEATURES_HEX = "88 06 48 06 01 02 03 04";
