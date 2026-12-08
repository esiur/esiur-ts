import { afterEach, describe, expect, it, vi } from "vitest";
import { WebSocketServer, type WebSocket as WsWebSocket } from "ws";
import type { AsyncException } from "../../src/core/AsyncException.js";
import { compose, parse } from "../../src/data/Codec.js";
import { t } from "../../src/data/descriptors.js";
import { Tdu } from "../../src/data/Tdu.js";
import { TduIdentifier } from "../../src/data/TduIdentifier.js";
import { Tensor } from "../../src/data/Tensor.js";
import { TensorRegion } from "../../src/data/TensorRegion.js";
import { UInt16, i8, i32, u16, u32, u64 } from "../../src/data/widths.js";
import { EpPacketRequest } from "../../src/net/packets/EpPacketRequest.js";
import { WSocket } from "../../src/net/sockets/WSocket.js";
import { EpConnection } from "../../src/protocol/EpConnection.js";
import type { EpResource } from "../../src/protocol/EpResource.js";
import { Export, Historical, event, type EventSource } from "../../src/resource/decorators.js";
import { Resource } from "../../src/resource/Resource.js";
import { ResourceCursor } from "../../src/resource/ResourceCursor.js";
import { ResourceJournalEntryKind } from "../../src/resource/ResourceJournal.js";
import {
  ConstantTemplate,
  EventTemplate,
  FunctionTemplate,
  PropertyTemplate,
  TypeDef,
  type MemberTemplate,
} from "../../src/resource/template.js";
import { Warehouse } from "../../src/resource/Warehouse.js";
import type { IPermissionsManager } from "../../src/security/permissions/IPermissionsManager.js";
import { Ruling } from "../../src/security/permissions/Ruling.js";
import { MemoryStore } from "../../src/stores/MemoryStore.js";

/**
 * A member index is 16 bits wide: 0 to 65535 for the properties, the functions, the events
 * and the constants of a type, each kind numbered on its own. On the wire it is an unsigned
 * integer of the smallest width, so 0 to 255 is the byte it always was.
 */

class AllowAllPermissionsManager implements IPermissionsManager {
  readonly managerCategory = "permissions" as const;
  readonly settings = undefined;
  applicable(): Ruling {
    return Ruling.Allowed;
  }
  initialize(): boolean {
    return true;
  }
}

/** Members of each kind of the wide type. */
const COUNT = 300;
/** The property that holds a tensor and keeps a history; 256 keeps a history too. */
const TENSOR = 299;

type Wide = Resource & {
  values: Map<string, unknown>;
  [member: string]: unknown;
};

/**
 * A resource type with 300 properties, 300 functions and 300 events, declared the way the
 * decorators declare them, one member at a time.
 */
function wideType(): new () => Wide {
  class WideResource extends Resource {
    readonly values = new Map<string, unknown>();

    constructor() {
      super();
      for (let i = 0; i < COUNT; i++) (this as unknown as Record<string, unknown>)[`e${i}`] = event<number>();
    }
  }

  const key = (Symbol as unknown as { metadata: symbol }).metadata;
  const metadata = Object.create((Resource as unknown as Record<symbol, object | undefined>)[key] ?? null) as object;
  Object.defineProperty(WideResource, key, { value: metadata });
  const context = (kind: string, name: string): ClassMemberDecoratorContext =>
    ({ kind, name, metadata, static: false }) as unknown as ClassMemberDecoratorContext;

  for (let i = 0; i < COUNT; i++) {
    const name = `p${i}`;
    const accessor = Export(i === TENSOR ? t.tensor(t.f32, [null, 2]) : t.i32)(
      {
        get(this: Wide) {
          return this.values.has(name) ? this.values.get(name) : i === TENSOR ? null : i;
        },
        set(this: Wide, value: unknown) {
          this.values.set(name, value);
        },
      },
      context("accessor", name),
    ) as { get(): unknown; set(value: unknown): void };
    Object.defineProperty(WideResource.prototype, name, { ...accessor, enumerable: true, configurable: true });
    if (i === TENSOR || i === 256) Historical()(undefined, context("accessor", name));
  }
  for (let i = 0; i < COUNT; i++) {
    const call = (value: number): number => value + i;
    (WideResource.prototype as unknown as Record<string, unknown>)[`f${i}`] = call;
    Export(t.i32, [t.i32])(call, context("method", `f${i}`));
  }
  for (let i = 0; i < COUNT; i++) Export(t.i32)(undefined, context("field", `e${i}`));

  return WideResource as unknown as new () => Wide;
}

/** A WebSocket transport that records what it is given. */
class RecordingSocket extends WSocket {
  readonly sent: Uint8Array[] = [];
  override send(message: Uint8Array): void {
    this.sent.push(message);
    super.send(message);
  }
}

const open: (() => Promise<void>)[] = [];
afterEach(async () => {
  for (const close of open.splice(0)) await close();
});

function waitFor(predicate: () => boolean, timeoutMs = 2000): Promise<void> {
  return new Promise((resolve, reject) => {
    const start = Date.now();
    const tick = (): void => {
      if (predicate()) return resolve();
      if (Date.now() - start > timeoutMs) return reject(new Error("waitFor timed out"));
      setTimeout(tick, 5);
    };
    tick();
  });
}

async function failure(reply: PromiseLike<unknown>): Promise<AsyncException> {
  try {
    await reply;
  } catch (error) {
    return error as AsyncException;
  }
  throw new Error("The request was answered.");
}

/** A node that hosts one wide resource, and a client that learned its type from the node. */
async function pair() {
  const wh = new Warehouse();
  wh.registerManager(new AllowAllPermissionsManager(), true);
  await wh.put("sys", new MemoryStore());
  const wide = await wh.put("sys/wide", new (wideType())());
  await wh.open();
  const id = wide.instance!.id;

  const wss = new WebSocketServer({ port: 0 });
  await new Promise<void>((r) => wss.on("listening", () => r()));
  const sockets: RecordingSocket[] = [];
  wss.on("connection", (raw: WsWebSocket) => {
    const server = new EpConnection();
    server.warehouse = wh;
    const socket = new RecordingSocket(raw as unknown as WebSocket);
    server.assign(socket);
    sockets.push(socket);
  });
  open.push(() => new Promise<void>((r) => wss.close(() => r())));

  const client = new EpConnection();
  const sock = new WSocket();
  client.assign(sock);
  await sock.connect(`ws://127.0.0.1:${(wss.address() as { port: number }).port}`);
  open.unshift(async () => client.close());
  const proxy = (await client.get("sys/wide")) as unknown as EpResource & Record<string, unknown>;
  const remote = client.getAttachedResource(proxy.instanceId)!;
  await waitFor(() => sockets.length === 1);
  return { wh, wide, id, client, proxy, remote, socket: sockets[0] };
}

describe("a type with more than 256 members of a kind", () => {
  it("numbers every member of a kind on its own, without a collision", () => {
    const definition = new Warehouse().getTypeDef(wideType());
    for (const [members, prefix] of [
      [definition.properties, "p"],
      [definition.functions, "f"],
      [definition.events, "e"],
    ] as const) {
      expect(members).toHaveLength(COUNT);
      expect(members.map((member) => member.index)).toEqual(Array.from({ length: COUNT }, (_, i) => i));
      expect(new Set(members.map((member) => member.index)).size).toBe(COUNT);
      expect(members.map((member) => member.name)).toEqual(Array.from({ length: COUNT }, (_, i) => `${prefix}${i}`));
    }
    expect(definition.getPropertyByIndex(299)!.name).toBe("p299");
    // Not the member a byte would name.
    expect(definition.getPropertyByIndex(299 & 0xff)!.name).toBe("p43");
    expect(definition.getFunctionByIndex(256)!.name).toBe("f256");
    expect(definition.getEventByIndex(257)!.name).toBe("e257");
  });

  it("is refused past 65536 members of one kind", () => {
    // A constant is named by one byte, so a type has at most 256 of them.
    const build: Array<[string, number, (index: number) => MemberTemplate]> = [
      ["properties", 65536, (index) => new PropertyTemplate(`m${index}`, index, t.i32)],
      ["functions", 65536, (index) => new FunctionTemplate(`m${index}`, index, t.i32, [])],
      ["events", 65536, (index) => new EventTemplate(`m${index}`, index, t.i32)],
      ["constants", 256, (index) => new ConstantTemplate(`m${index}`, index, t.i32, index)],
    ];
    for (const [kind, limit, member] of build) {
      const members = Array.from({ length: limit + 1 }, (_, index) => member(index));
      let thrown: unknown;
      try {
        new TypeDef("Sample.Enormous", members);
      } catch (error) {
        thrown = error;
      }
      expect(thrown).toBeInstanceOf(RangeError);
      expect((thrown as Error).message).toBe(`Sample.Enormous has more than ${limit} ${kind}.`);
      // The limit itself is accepted: the indexes 0 to limit - 1.
      expect(new TypeDef("Sample.Large", members.slice(0, limit)).members).toHaveLength(limit);
    }
    // The kinds are counted apart.
    const mixed = build.flatMap(([, limit, member]) =>
      Array.from({ length: Math.min(limit, 40000) }, (_, index) => member(index)),
    );
    expect(new TypeDef("Sample.Mixed", mixed).members).toHaveLength(120256);
  });
});

describe("member indexes above 255 over a connection", () => {
  it("carries the definition, properties, functions and events", async () => {
    const { wide, client, proxy, remote } = await pair();

    // The definition the node sent names the members by the indexes the node has.
    const definition = remote.template;
    expect(definition.properties).toHaveLength(COUNT);
    expect(definition.functions).toHaveLength(COUNT);
    expect(definition.events).toHaveLength(COUNT);
    for (const index of [0, 127, 128, 255, 256, 257, 299]) {
      expect(definition.getPropertyByName(`p${index}`)!.index).toBe(index);
      expect(definition.getFunctionByName(`f${index}`)!.index).toBe(index);
      expect(definition.getEventByName(`e${index}`)!.index).toBe(index);
    }
    expect(definition.getPropertyByIndex(256)!.historical).toBe(true);
    expect(definition.getPropertyByIndex(255)!.historical).toBe(false);

    // Get: the values of the attach, by index.
    expect(proxy.p43).toBe(43);
    expect(proxy.p255).toBe(255);
    expect(proxy.p256).toBe(256);
    expect(proxy.p298).toBe(298);

    // Modify on the node.
    wide.p298 = 9;
    wide.p43 = 1;
    await waitFor(() => proxy.p298 === 9 && proxy.p43 === 1);
    expect(remote.getAge(298)).toBe(wide.instance!.getAge(298));
    expect(proxy.p42).toBe(42);

    // Set from the client.
    const sendRequest = vi.spyOn(client, "sendRequest");
    await remote.setResourceProperty(298, 77);
    expect(wide.p298).toBe(77);
    expect(wide.p42).toBe(42);
    expect(sendRequest.mock.lastCall![2]).toEqual(new UInt16(298));
    await waitFor(() => proxy.p298 === 77);

    // Invoke.
    expect(await remote.invoke(299, [5])).toBe(304);
    expect(await remote.invoke(43, [5])).toBe(48);
    expect(await (proxy.f256 as (value: number) => PromiseLike<number>)(1)).toBe(257);

    // Events: only the one subscribed to arrives.
    const received: unknown[] = [];
    await remote.onAsync("e299", (value) => received.push(value));
    (wide.e43 as EventSource<number>).emit(1);
    (wide.e299 as EventSource<number>).emit(5);
    (wide.e299 as EventSource<number>).emit(6);
    await waitFor(() => received.length === 2);
    expect(received).toEqual([5, 6]);
  });

  it("sends 255 as one byte and 256 as two, in a notification", async () => {
    const { wide, id, proxy, socket } = await pair();
    const instance = wide.instance!;
    const from = socket.sent.length;

    wide.p255 = 1;
    wide.p256 = 2;
    await waitFor(() => proxy.p255 === 1 && proxy.p256 === 2);
    const packets = socket.sent.slice(from).filter((packet) => packet[0] === 0x20);
    expect(packets).toHaveLength(2);

    const expected = (index: number, indexBytes: number[], value: number): Uint8Array => {
      const content = [
        compose(id),
        compose(instance.generation.data),
        compose(u64(BigInt(instance.getAge(index)!))),
        compose(instance.getModificationDate(index)!),
        Uint8Array.from(indexBytes),
        compose(i32(value)),
      ];
      const length = content.reduce((total, part) => total + part.length, 0);
      const header = Tdu.header(TduIdentifier.List, length);
      const packet = new Uint8Array(1 + header.length + length);
      packet[0] = 0x20;
      packet.set(header, 1);
      let at = 1 + header.length;
      for (const part of content) {
        packet.set(part, at);
        at += part.length;
      }
      return packet;
    };
    // UInt8 (0x08) and the value; UInt16 (0x10) and the value, little-endian.
    expect(Buffer.from(packets[0]).toString("hex")).toBe(Buffer.from(expected(255, [0x08, 0xff], 1)).toString("hex"));
    expect(Buffer.from(packets[1]).toString("hex")).toBe(
      Buffer.from(expected(256, [0x10, 0x00, 0x01], 2)).toString("hex"),
    );
    expect(packets[1].length).toBe(packets[0].length + 1);
    expect(Number((parse(packets[1], 1) as unknown[])[4])).toBe(256);
  });

  it("carries a region, the journal and a reattach delta", async () => {
    const { wide, id, client, proxy, remote, socket } = await pair();
    const instance = wide.instance!;

    // A region of the tensor property 299.
    const tensor = new Tensor(t.f32, [2, 2], Float32Array.of(0, 1, 2, 3));
    wide.p299 = tensor;
    await waitFor(() => proxy.p299 instanceof Tensor);
    const from = socket.sent.length;
    (tensor.data as Float32Array).fill(7, 2, 4);
    instance.modifiedRegion("p299", [1, 0], [1, 2]);
    await waitFor(() => remote.getAge(TENSOR) === instance.getAge(TENSOR));
    expect(Array.from((proxy.p299 as Tensor).data as Float32Array)).toEqual([0, 1, 7, 7]);
    const [region] = socket.sent.slice(from).filter((packet) => packet[0] === 0x22);
    expect(Number((parse(region, 1) as unknown[])[4])).toBe(TENSOR);

    // The journal, asked for by an index above 255.
    wide.p256 = 10;
    wide.p256 = 11;
    const sendRequest = vi.spyOn(client, "sendRequest");
    const followed = await remote.queryJournal({ kind: ResourceJournalEntryKind.PropertyModified, memberIndex: 256 });
    expect(sendRequest.mock.lastCall![8]).toEqual(new UInt16(256));
    expect(followed.entries.map((entry) => [entry.memberIndex, entry.value])).toEqual([
      [256, 10],
      [256, 11],
    ]);
    const all = await remote.queryJournal({});
    expect(all.entries.map((entry) => [entry.kind, entry.memberIndex])).toEqual([
      [ResourceJournalEntryKind.PropertyModified, TENSOR],
      [ResourceJournalEntryKind.PropertyRegionModified, TENSOR],
      [ResourceJournalEntryKind.PropertyModified, 256],
      [ResourceJournalEntryKind.PropertyModified, 256],
    ]);
    expect((all.entries[1].value as TensorRegion).offset).toEqual([1, 0]);
    const state = await remote.queryJournal({ state: true, memberIndex: TENSOR });
    expect(state.entries[0].memberIndex).toBe(TENSOR);
    expect(Array.from((state.entries[0].value as Tensor).data as Float32Array)).toEqual([0, 1, 7, 7]);
    // An index that names no property is what it always was.
    expect((await failure(remote.queryJournal({ state: true, memberIndex: 4000 }))).message).toMatch(
      /has no property with index 4000\.$/,
    );

    // A reattach from before the last change of 256: the delta names that one property.
    const before = new ResourceCursor(instance.generation, instance.cursor.revision - 1n);
    const reply = (await client.sendRequest(
      EpPacketRequest.ReattachResource,
      id,
      before.generation.data,
      u64(before.revision),
    )) as unknown[];
    expect(reply[6]).toBe(false);
    const delta = reply[7] as Uint8Array;
    // UInt16, 256.
    expect(Array.from(delta.subarray(0, 3))).toEqual([0x10, 0x00, 0x01]);

    // And a resynchronization, which names every property, leaves each value at its own index.
    await client.resynchronize(remote);
    expect(proxy.p257).toBe(257);
    expect(proxy.p256).toBe(11);
    expect(proxy.p1).toBe(1);
    expect(proxy.p0).toBe(0);
    expect(proxy.p255).toBe(255);
    expect(Array.from((proxy.p299 as Tensor).data as Float32Array)).toEqual([0, 1, 7, 7]);
  });

  it("takes an index as an integer of any width, and anything else as an unknown index", async () => {
    const { id, client } = await pair();
    // [ResourceId, Index, Arguments, Leases] (docs/tensor-arguments.md, "Call requests").
    const invoke = (index: unknown): PromiseLike<unknown> =>
      client.sendRequest(EpPacketRequest.InvokeFunction, id, index, [1], null);

    // Unsigned and narrowed, signed, and wider than it needs to be.
    expect(await invoke(u16(299))).toBe(300);
    expect(await invoke(299)).toBe(300);
    expect(await invoke(u64(299n))).toBe(300);
    expect(await invoke(u16(43))).toBe(44);

    const unknown = await failure(invoke(u16(4000)));
    for (const index of [u32(65536), u32(65536 + 43), i8(-1), 43.5, "43", null, [43]]) {
      const refused = await failure(invoke(index));
      expect(refused.code).toBe(unknown.code);
      expect(refused.type).toBe(unknown.type);
    }
    // The connection goes on answering.
    expect(await invoke(u16(0))).toBe(1);
  });
});
