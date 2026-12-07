import { afterEach, describe, expect, it, vi } from "vitest";
import { WebSocketServer, type WebSocket as WsWebSocket } from "ws";
import type { AsyncException } from "../../src/core/AsyncException.js";
import { AsyncReply } from "../../src/core/AsyncReply.js";
import { ErrorType } from "../../src/core/ErrorType.js";
import { ExceptionCode } from "../../src/core/ExceptionCode.js";
import { compose, parse } from "../../src/data/Codec.js";
import { t, typedList } from "../../src/data/descriptors.js";
import { Tensor } from "../../src/data/Tensor.js";
import { TensorRegion } from "../../src/data/TensorRegion.js";
import { Uuid } from "../../src/data/Uuid.js";
import { u8, u32, u64 } from "../../src/data/widths.js";
import { EpAuthPacketHeader } from "../../src/net/packets/EpAuthPacketHeader.js";
import { EpPacket } from "../../src/net/packets/EpPacket.js";
import { EpPacketNotification } from "../../src/net/packets/EpPacketNotification.js";
import { EpPacketRequest } from "../../src/net/packets/EpPacketRequest.js";
import { WSocket } from "../../src/net/sockets/WSocket.js";
import { EpConnection } from "../../src/protocol/EpConnection.js";
import { EpResource, type RemotePropertyChange } from "../../src/protocol/EpResource.js";
import { EpServer } from "../../src/protocol/EpServer.js";
import { SharedPropertyPacket } from "../../src/protocol/SharedPropertyPacket.js";
import { AutoDelivered, Export, Historical, event, type EventSource } from "../../src/resource/decorators.js";
import type { PropertyModificationInfo } from "../../src/resource/Instance.js";
import { isRegionStore, type IRegionStore, type IResource } from "../../src/resource/IResource.js";
import { Resource } from "../../src/resource/Resource.js";
import { ResourceCursor } from "../../src/resource/ResourceCursor.js";
import {
  ResourceJournalBuffer,
  ResourceJournalEntryKind,
  type ResourceJournalPage,
} from "../../src/resource/ResourceJournal.js";
import type { PropertyTemplate } from "../../src/resource/template.js";
import { Warehouse } from "../../src/resource/Warehouse.js";
import type { IPermissionsManager } from "../../src/security/permissions/IPermissionsManager.js";
import { Ruling } from "../../src/security/permissions/Ruling.js";
import { MemoryStore } from "../../src/stores/MemoryStore.js";

/**
 * Region updates between two esiur-ts peers (docs/tensor-type.md, "Region updates" and
 * "Delivery"): the notification, the recovery when a region cannot be applied, the packet
 * composed once for every connection, and the rule for a peer that is not keeping up. And the
 * journal of a tensor property read over a connection ("Journaling region updates").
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

/** A Float32 tensor whose element `i` is `start + i`. */
function f32(shape: number[], start = 0): Tensor {
  const data = new Float32Array(shape.reduce((a, b) => a * b, 1));
  for (let i = 0; i < data.length; i++) data[i] = start + i;
  return new Tensor(t.f32, shape, data);
}

const floats = (value: unknown): number[] => Array.from((value as Tensor).data as Float32Array);

class Grid extends Resource {
  @Export(t.tensor(t.f32, [null, 4])) accessor weights: Tensor | null = f32([3, 4]);
  @Export(t.tensor(t.f32)) accessor bias: Tensor | null = f32([2], 100);
  @Export(t.tensor(t.f32, [null, 2])) @Historical() accessor trail: Tensor | null = f32([2, 2]);
  @Export(t.string) accessor label = "grid";
  @Export(t.i32) ticked: EventSource<number> = event<number>();
  @Export(t.i32) @AutoDelivered() pulsed: EventSource<number> = event<number>();

  /** Replace a property's value without telling anyone, as a node whose state and notifications disagree would. */
  silently(change: () => void): void {
    const instance = this.instance;
    this.instance = undefined;
    try {
      change();
    } finally {
      this.instance = instance;
    }
  }

  /** Change part of `weights` in place and publish it as a region. */
  setRow(row: number, value: number): void {
    const weights = this.weights!;
    const cols = weights.shape[1];
    (weights.data as Float32Array).fill(value, row * cols, (row + 1) * cols);
    this.instance!.modifiedRegion("weights", [row, 0], [1, cols]);
  }

  /** The same for a row of `trail`, the property that keeps a history. */
  setTrailRow(row: number, value: number): void {
    (this.trail!.data as Float32Array).fill(value, row * 2, row * 2 + 2);
    this.instance!.modifiedRegion("trail", [row, 0], [1, 2]);
  }
}

type GridProxy = EpResource & {
  weights: Tensor | null;
  bias: Tensor | null;
  trail: Tensor | null;
  label: string;
};

/** A WebSocket transport that records what it is given and reports the unsent bytes a test sets. */
class RecordingSocket extends WSocket {
  /** What `bufferedAmount` reports. */
  pending = 0;
  /** A peer that has stopped reading: everything sent stays unsent. */
  hold = false;
  readonly sent: Uint8Array[] = [];

  override get bufferedAmount(): number {
    return this.pending;
  }

  override send(message: Uint8Array): void {
    this.sent.push(message);
    if (this.hold) this.pending += message.length;
    super.send(message);
  }

  /** The notifications recorded since `from`, by their first byte. */
  notifications(from = 0): Uint8Array[] {
    return this.sent.slice(from).filter((packet) => packet[0] === 0x20 || packet[0] === 0x22);
  }
}

interface Peer {
  client: EpConnection;
  proxy: GridProxy;
  /** The node's end of this client's connection. */
  server: EpConnection;
  socket: RecordingSocket;
}

interface Node {
  wh: Warehouse;
  grid: Grid;
  id: number;
  prop(name: string): number;
  connect(configure?: (client: EpConnection) => void): Promise<Peer>;
}

const open: (() => Promise<void>)[] = [];

afterEach(async () => {
  for (const close of open.splice(0)) await close();
});

async function node(): Promise<Node> {
  const wh = new Warehouse();
  wh.registerManager(new AllowAllPermissionsManager(), true);
  await wh.put("sys", new MemoryStore());
  const grid = await wh.put("sys/grid", new Grid());
  await wh.open();
  const typeDef = wh.getTypeDef(Grid);
  const id = grid.instance!.id;

  const wss = new WebSocketServer({ port: 0 });
  await new Promise<void>((r) => wss.on("listening", () => r()));
  const port = (wss.address() as { port: number }).port;
  const accepted: Array<{ server: EpConnection; socket: RecordingSocket }> = [];
  wss.on("connection", (raw: WsWebSocket) => {
    const server = new EpConnection();
    server.warehouse = wh;
    const socket = new RecordingSocket(raw as unknown as WebSocket);
    server.assign(socket);
    accepted.push({ server, socket });
  });
  open.push(() => new Promise<void>((r) => wss.close(() => r())));

  return {
    wh,
    grid,
    id,
    prop: (name) => typeDef.getPropertyByName(name)!.index,
    async connect(configure) {
      const client = new EpConnection();
      configure?.(client);
      const sock = new WSocket();
      client.assign(sock);
      const before = accepted.length;
      await sock.connect(`ws://127.0.0.1:${port}`);
      open.unshift(async () => client.close());
      const proxy = (await client.attach(id, typeDef)) as GridProxy;
      await waitFor(() => accepted.length > before);
      return { client, proxy, ...accepted[before] };
    },
  };
}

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

const sleep = (ms: number): Promise<void> => new Promise((resolve) => setTimeout(resolve, ms));

describe("a node publishing a region", () => {
  it("sends only the region, and the proxy gets a new tensor over the buffer it held", async () => {
    const { grid, prop, connect } = await node();
    const { proxy, socket } = await connect();
    const index = prop("weights");

    const before = proxy.weights!;
    const changes: RemotePropertyChange[] = [];
    proxy.propertyModified.add((change) => changes.push(change));
    const heard: unknown[] = [];
    proxy.on(":weights", (value) => heard.push(value));

    const raised: PropertyModificationInfo[] = [];
    grid.instance!.propertyModified.add((info) => raised.push(info));
    const sentBefore = socket.sent.length;

    grid.setRow(1, -1);
    await waitFor(() => changes.length === 1);

    // The node raised one modification that carries the whole value and the region.
    expect(raised).toHaveLength(1);
    expect(raised[0].value).toBe(grid.weights);
    expect(raised[0].region!.offset).toEqual([1, 0]);
    expect(floats(raised[0].region!.value)).toEqual([-1, -1, -1, -1]);
    expect(raised[0].age).toBe(grid.instance!.age);
    expect(grid.instance!.getAge(index)).toBe(grid.instance!.age);
    // The property was never modified before: the region builds on revision 0.
    expect(raised[0].baseAge).toBe(0);

    // One PropertyRegionModified went out, and it is small.
    const packets = socket.notifications(sentBefore);
    expect(packets).toHaveLength(1);
    expect(packets[0][0]).toBe(0x22);
    expect(packets[0].length).toBeLessThan(80);

    // A new object, the same buffer, and no element outside the region touched.
    const after = proxy.weights!;
    expect(after).not.toBe(before);
    expect(after.data).toBe(before.data);
    expect(after.shape).toEqual([3, 4]);
    expect(floats(after)).toEqual([0, 1, 2, 3, -1, -1, -1, -1, 8, 9, 10, 11]);
    expect(heard).toEqual([after]);

    // Age and revision move as for a whole value.
    expect(proxy.getAge(index)).toBe(grid.instance!.getAge(index));
    expect(proxy.age).toBe(grid.instance!.age);
    expect(changes[0].value).toBe(after);
    expect(changes[0].age).toBe(grid.instance!.age);
    expect(changes[0].region!.offset).toEqual([1, 0]);
    expect(changes[0].region!.size).toEqual([1, 4]);
  });

  it("names the revision each region builds on, which the proxy holds", async () => {
    const { grid, prop, connect } = await node();
    const { client, proxy, socket } = await connect();
    const resynchronize = vi.spyOn(client, "resynchronize");
    const index = prop("weights");
    const raised: PropertyModificationInfo[] = [];
    grid.instance!.propertyModified.add((info) => raised.push(info));
    const from = socket.sent.length;

    // A whole value, a region, another property, and a region again.
    grid.weights = f32([3, 4], 20);
    const whole = grid.instance!.getAge(index)!;
    grid.setRow(0, 1);
    const first = grid.instance!.getAge(index)!;
    grid.label = "between";
    grid.setRow(2, 2);
    await waitFor(() => proxy.getAge(index) === grid.instance!.getAge(index));

    // A whole value builds on nothing. A region builds on the age the property had, which is
    // not the revision before its own when another member has taken one in between.
    expect(raised.map((info) => info.baseAge)).toEqual([0, whole, 0, first]);
    expect(raised[3].age).toBe(first + 2);

    // resourceId, generation, revision, recordedAt, index, base, offset, value
    const regions = socket.notifications(from).filter((packet) => packet[0] === 0x22);
    expect(regions).toHaveLength(2);
    const sent = regions.map((packet) => parse(packet, 1) as unknown[]);
    expect(sent.map((args) => args.length)).toEqual([8, 8]);
    expect(sent.map((args) => Number(args[5]))).toEqual([whole, first]);
    expect(sent.map((args) => args[6])).toEqual([
      [0, 0],
      [2, 0],
    ]);
    expect(sent[1][7]).toBeInstanceOf(Tensor);

    // Each was applied to the copy at that revision; nothing had to be asked for.
    expect(resynchronize).not.toHaveBeenCalled();
    expect(floats(proxy.weights)).toEqual([1, 1, 1, 1, 24, 25, 26, 27, 2, 2, 2, 2]);
  });

  it("copies the region when it is published, not when it is sent", async () => {
    const { grid, connect } = await node();
    const { proxy } = await connect();
    const changes: unknown[] = [];
    proxy.on(":weights", (value) => changes.push(value));

    grid.setRow(0, 5);
    // Changed again in place before anything has left the process, and not published.
    (grid.weights!.data as Float32Array)[0] = 99;

    await waitFor(() => changes.length === 1);
    expect(floats(proxy.weights).slice(0, 4)).toEqual([5, 5, 5, 5]);
  });

  it("applies a run of regions in order, each as a new object", async () => {
    const { grid, connect } = await node();
    const { proxy } = await connect();
    const seen: Tensor[] = [];
    proxy.on(":weights", (value) => seen.push(value as Tensor));

    for (let i = 0; i < 20; i++) grid.setRow(i % 3, i);
    await waitFor(() => seen.length === 20);

    expect(new Set(seen).size).toBe(20);
    expect(floats(proxy.weights)).toEqual(floats(grid.weights));
    expect(proxy.age).toBe(grid.instance!.age);
  });

  it("refuses a region the property does not have, without taking a revision", async () => {
    const { grid, prop } = await node();
    const instance = grid.instance!;
    const age = instance.age;

    expect(() => instance.modifiedRegion("weights", [1, 0], [1, 5])).toThrow(
      "Property `weights` is Tensor<Float32>[3,4] and has no region of size [1,5] at offset [1,0].",
    );
    expect(() => instance.modifiedRegion("weights", [3, 0], [1, 4])).toThrow(RangeError);
    expect(() => instance.modifiedRegion("weights", [0], [3])).toThrow(
      "Property `weights` is Tensor<Float32>[3,4] and has no region of size [3] at offset [0].",
    );
    expect(() => instance.modifiedRegion("label", [0], [1])).toThrow(
      "Property `label` holds no tensor to take a region of.",
    );
    expect(() => instance.modifiedRegion("missing", [0], [1])).toThrow(
      `\`${instance.definition.className}\` has no property \`missing\`.`,
    );

    grid.weights = null;
    const afterNull = instance.age;
    expect(() => instance.modifiedRegion("weights", [0, 0], [1, 4])).toThrow(
      "Property `weights` holds no tensor to take a region of.",
    );

    expect(afterNull).toBe(age + 1);
    expect(instance.age).toBe(afterNull);
    expect(instance.getAge(prop("weights"))).toBe(afterNull);
  });

  it("publishes a region without elements, which changes nothing", async () => {
    const { grid, connect } = await node();
    const { proxy } = await connect();
    const seen: unknown[] = [];
    proxy.on(":weights", (value) => seen.push(value));

    grid.instance!.modifiedRegion("weights", [3, 0], [0, 4]);
    await waitFor(() => seen.length === 1);

    expect(floats(proxy.weights)).toEqual(floats(f32([3, 4])));
    expect(proxy.age).toBe(grid.instance!.age);
  });

  it("gives the store the whole value and the journal the region", async () => {
    const { grid, prop } = await node();
    const instance = grid.instance!;
    const trail = grid.trail!;

    // The tensor the property started with was never published: the journal holds no whole
    // value of it, so the first region is recorded as a copy of the whole value.
    (trail.data as Float32Array).fill(7, 0, 2);
    instance.modifiedRegion("trail", [0, 0], [1, 2]);
    const first = instance.cursor.revision;
    // And the next one as the region it is.
    (trail.data as Float32Array).fill(9, 2, 4);
    instance.modifiedRegion("trail", [1, 0], [1, 2]);
    const second = instance.cursor.revision;

    // Changed again in place: what the journal retained must not follow.
    (trail.data as Float32Array).fill(8);

    const page = instance.queryJournal({
      kind: ResourceJournalEntryKind.PropertyModified,
      memberIndex: prop("trail"),
    });
    expect(page.entries.map((entry) => [entry.cursor.revision, entry.kind])).toEqual([
      [first, ResourceJournalEntryKind.PropertyModified],
      [second, ResourceJournalEntryKind.PropertyRegionModified],
    ]);
    const [whole, region] = page.entries;
    expect(whole.value).toBeInstanceOf(Tensor);
    expect(whole.value).not.toBe(trail);
    expect((whole.value as Tensor).shape).toEqual([2, 2]);
    expect(floats(whole.value)).toEqual([7, 7, 2, 3]);
    expect(region.value).toBeInstanceOf(TensorRegion);
    expect((region.value as TensorRegion).offset).toEqual([1, 0]);
    expect(floats((region.value as TensorRegion).value)).toEqual([9, 9]);
    expect(page.entries.every((entry) => entry.wholeValue === undefined)).toBe(true);

    const state = instance.queryJournal({ state: true, memberIndex: prop("trail") });
    expect(floats(state.entries[0].value)).toEqual([7, 7, 9, 9]);
    expect(state.entries[0].cursor.revision).toBe(second);
  });
});

describe("a proxy that cannot apply a region", () => {
  it("discards it, asks for the whole state and ends with the node's value", async () => {
    const { grid, prop, connect } = await node();
    const { client, proxy, socket } = await connect();
    const resynchronize = vi.spyOn(client, "resynchronize");
    const index = prop("weights");
    const held = proxy.weights!;
    const seen: Tensor[] = [];
    proxy.on(":weights", (value) => seen.push(value as Tensor));

    // The node's tensor changes shape without a notification, then a row of it is published.
    grid.silently(() => (grid.weights = f32([5, 4], 50)));
    const sentBefore = socket.sent.length;
    grid.setRow(4, -4);

    await waitFor(() => seen.length === 1);

    expect(resynchronize).toHaveBeenCalledTimes(1);
    // The region was never applied to the tensor the proxy held.
    expect(floats(held)).toEqual(floats(f32([3, 4])));
    expect(seen[0]).not.toBe(held);
    expect(seen[0].shape).toEqual([5, 4]);
    expect(floats(proxy.weights)).toEqual(floats(grid.weights));
    expect(proxy.getAge(index)).toBe(grid.instance!.getAge(index));
    // The node sent the region and then answered the reattach; no notification after it.
    expect(socket.notifications(sentBefore)).toHaveLength(1);

    // What follows is applied as usual.
    const whole = proxy.weights!;
    grid.setRow(0, 9);
    await waitFor(() => seen.length === 2);
    expect(proxy.weights).not.toBe(whole);
    expect(proxy.weights!.data).toBe(whole.data);
    expect(floats(proxy.weights)).toEqual(floats(grid.weights));
    expect(resynchronize).toHaveBeenCalledTimes(1);
  });

  it("ends with the node's tensor when it missed an update its cursor is already past", async () => {
    const { grid, prop, connect } = await node();
    const { client, proxy } = await connect();
    const resynchronize = vi.spyOn(client, "resynchronize");
    const index = prop("weights");

    // One region is lost on the way: the node sent it and this proxy never saw it.
    const internals = client as unknown as { enqueueNotification(action: number, tdu: unknown): void };
    const enqueue = internals.enqueueNotification.bind(client);
    let lost = 0;
    internals.enqueueNotification = (action, tdu) => {
      if (action === EpPacketNotification.PropertyRegionModified && lost === 0) lost++;
      else enqueue(action, tdu);
    };
    grid.setRow(0, 7);

    // Another member moves the proxy's cursor past the revision it missed, so a reattach
    // with that cursor would not bring the tensor either.
    grid.label = "later";
    await waitFor(() => proxy.label === "later");
    expect(lost).toBe(1);
    expect(proxy.age).toBe(grid.instance!.age);
    expect(proxy.getAge(index)).toBe(0);
    const held = proxy.weights!;
    expect(floats(held)).toEqual(floats(f32([3, 4])));

    // The next region fits the tensor the proxy holds. It builds on a revision the proxy
    // does not have, so it is not applied to the old content.
    grid.setRow(2, 9);
    await waitFor(() => proxy.getAge(index) === grid.instance!.getAge(index));

    expect(resynchronize).toHaveBeenCalledTimes(1);
    expect(floats(held)).toEqual(floats(f32([3, 4])));
    expect(proxy.weights).not.toBe(held);
    expect(floats(proxy.weights)).toEqual([7, 7, 7, 7, 4, 5, 6, 7, 9, 9, 9, 9]);
    expect(floats(proxy.weights)).toEqual(floats(grid.weights));

    // In step again: the next region is applied in place.
    const whole = proxy.weights!;
    grid.setRow(1, 3);
    await waitFor(() => proxy.getAge(index) === grid.instance!.getAge(index));
    expect(proxy.weights!.data).toBe(whole.data);
    expect(floats(proxy.weights)).toEqual(floats(grid.weights));
    expect(resynchronize).toHaveBeenCalledTimes(1);
  });

  it("recovers when it holds no tensor for the property", async () => {
    const { grid, connect } = await node();
    grid.weights = null;
    const { client, proxy } = await connect();
    const resynchronize = vi.spyOn(client, "resynchronize");
    expect(proxy.weights).toBeNull();

    grid.silently(() => (grid.weights = f32([2, 4], 20)));
    grid.setRow(1, 3);

    await waitFor(() => proxy.weights instanceof Tensor);
    expect(resynchronize).toHaveBeenCalledTimes(1);
    expect(floats(proxy.weights)).toEqual([20, 21, 22, 23, 3, 3, 3, 3]);
  });

  it("keeps listening to its events across the resynchronization", async () => {
    const { grid, connect } = await node();
    const { client, proxy } = await connect();
    const ticks: unknown[] = [];
    await proxy.onAsync("ticked", (value) => ticks.push(value));
    const pulses: unknown[] = [];
    proxy.on("pulsed", (value) => pulses.push(value));

    grid.ticked.emit(1);
    await waitFor(() => ticks.length === 1);

    await client.resynchronize(proxy);
    // The node dropped the subscription with the attachment; the proxy subscribes again.
    await waitFor(() => {
      grid.ticked.emit(2);
      return ticks.length > 1;
    });
    grid.pulsed.emit(5);
    await waitFor(() => pulses.length === 1);
    expect(ticks[0]).toBe(1);
    expect(ticks[1]).toBe(2);
  });
});

describe("the rules of a resynchronization", () => {
  // The proxy alone, with a connection that records the requests and answers when the test says.
  function alone(): {
    resource: EpResource;
    requests: number;
    index: number;
    bias: number;
    generation: Uuid;
    at(revision: number): ResourceCursor;
  } {
    const typeDef = new Warehouse().getTypeDef(Grid);
    const state = {
      requests: 0,
      index: typeDef.getPropertyByName("weights")!.index,
      bias: typeDef.getPropertyByName("bias")!.index,
      generation: Uuid.newUuid(),
      at: (revision: number) => new ResourceCursor(state.generation, BigInt(revision)),
      resource: undefined as unknown as EpResource,
    };
    const connection = {
      resynchronize: () => {
        state.requests++;
        return new AsyncReply<void>();
      },
    } as unknown as EpConnection;
    const resource = new EpResource(connection, 1, typeDef, { cursor: state.at(5) });
    resource.setPropertySnapshot(state.index, 5, new Date(), f32([2, 4]));
    resource.setPropertySnapshot(state.bias, 3, new Date(), f32([2], 100));
    state.resource = resource;
    return state;
  }

  const value = (resource: EpResource, index: number): Tensor => resource.getResourceProperty<Tensor>(index);
  const row = (start: number): Tensor => f32([1, 4], start);

  it("discards a region for every reason it cannot be applied, and asks once", () => {
    const cannot: Array<[string, unknown, unknown]> = [
      ["outside the shape", [2, 0], row(0)],
      ["past the edge", [1, 1], row(0)],
      ["of another rank", [1], f32([4])],
      ["of another element type", [1, 0], new Tensor(t.f64, [1, 4], new Float64Array(4))],
      ["with an offset that is not a list", "1,0", row(0)],
      ["with a negative offset", [-1, 0], row(0)],
      ["with an offset of another rank", [1, 0, 0], row(0)],
      ["without a tensor", [1, 0], [1, 2, 3, 4]],
      ["without a value", [1, 0], undefined],
    ];

    for (const [name, offset, elements] of cannot) {
      const state = alone();
      const held = value(state.resource, state.index);
      const seen: unknown[] = [];
      state.resource.propertyModified.add((change) => seen.push(change));

      state.resource.updatePropertyRegion(state.index, 5, offset, elements, state.at(6));

      expect(state.requests, name).toBe(1);
      expect(value(state.resource, state.index), name).toBe(held);
      expect(floats(held), name).toEqual(floats(f32([2, 4])));
      expect(state.resource.getAge(state.index), name).toBe(5);
      expect(seen, name).toEqual([]);
    }
  });

  it("applies a region whose offset arrives as the wider integers of a list", () => {
    const state = alone();
    state.resource.updatePropertyRegion(state.index, 5n, [1n, 0n], row(40), state.at(6));
    expect(state.requests).toBe(0);
    expect(floats(value(state.resource, state.index))).toEqual([0, 1, 2, 3, 40, 41, 42, 43]);
  });

  it("applies a region that builds on the revision it holds", () => {
    const state = alone();
    const { resource, index } = state;
    const held = value(resource, index);
    const seen: RemotePropertyChange[] = [];
    resource.propertyModified.add((change) => seen.push(change));

    resource.updatePropertyRegion(index, 5, [1, 0], row(40), state.at(6));
    // The cursor of the resource has moved on without this property: the base is its age.
    resource.updateProperty(state.bias, f32([2], 300), state.at(7));
    resource.updatePropertyRegion(index, 6, [0, 0], row(50), state.at(8));

    expect(state.requests).toBe(0);
    expect(value(resource, index)).not.toBe(held);
    expect(value(resource, index).data).toBe(held.data);
    expect(floats(value(resource, index))).toEqual([50, 51, 52, 53, 40, 41, 42, 43]);
    expect(resource.getAge(index)).toBe(8);
    expect(seen.filter((change) => change.index === index).map((change) => change.age)).toEqual([6, 8]);
  });

  it("discards a region that builds on another revision than the one it holds", () => {
    const bases: Array<[string, unknown]> = [
      ["an older revision", 4],
      ["a newer revision", 6],
      ["the revision of the update itself", 6n],
      ["no revision at all", 0],
      ["a base that is text", "5"],
      ["a base that is a list", [5]],
      ["no base", undefined],
      ["a negative base", -5],
      ["a base that is not whole", 5.5],
    ];

    for (const [name, base] of bases) {
      const state = alone();
      const { resource, index } = state;
      const held = value(resource, index);
      const seen: unknown[] = [];
      resource.propertyModified.add((change) => seen.push(change));

      // It fits the tensor that is held in every other respect.
      resource.updatePropertyRegion(index, base, [1, 0], row(40), state.at(6));

      expect(state.requests, name).toBe(1);
      expect(value(resource, index), name).toBe(held);
      expect(floats(held), name).toEqual(floats(f32([2, 4])));
      expect(resource.getAge(index), name).toBe(5);
      expect(seen, name).toEqual([]);
    }
  });

  it("discards a region of another generation than the one it holds", () => {
    const state = alone();
    const { resource, index } = state;
    const held = value(resource, index);

    resource.updatePropertyRegion(index, 5, [1, 0], row(40), new ResourceCursor(Uuid.newUuid(), 6n));

    expect(state.requests).toBe(1);
    expect(value(resource, index)).toBe(held);
    expect(floats(held)).toEqual(floats(f32([2, 4])));
    expect(resource.getAge(index)).toBe(5);
  });

  it("takes the whole value after a region it could not build on, and then the regions that build on it", () => {
    const state = alone();
    const { resource, index } = state;
    const held = value(resource, index);

    // Revisions 6 and 7 of the property never arrived; the region at 8 builds on 7.
    resource.updatePropertyRegion(index, 7, [1, 0], row(80), state.at(8));
    expect(state.requests).toBe(1);
    expect(floats(held)).toEqual(floats(f32([2, 4])));

    // The property is in doubt: one request, however many regions follow, even one that
    // names the revision that is held.
    resource.updatePropertyRegion(index, 5, [0, 0], row(90), state.at(9));
    expect(state.requests).toBe(1);
    expect(floats(held)).toEqual(floats(f32([2, 4])));

    resource.mergeResynchronization(
      [{ index, age: 9, date: new Date(), value: f32([2, 4], 900) }],
      state.at(9),
    );
    expect(state.requests).toBe(1);
    expect(floats(value(resource, index))).toEqual(floats(f32([2, 4], 900)));
    expect(resource.getAge(index)).toBe(9);

    // The age of the snapshot is what the next region builds on.
    const whole = value(resource, index);
    resource.updatePropertyRegion(index, 9, [1, 0], row(100), state.at(10));
    expect(state.requests).toBe(1);
    expect(value(resource, index).data).toBe(whole.data);
    expect(floats(value(resource, index))).toEqual([900, 901, 902, 903, 100, 101, 102, 103]);
    expect(resource.getAge(index)).toBe(10);
  });

  it("ignores a region it has already passed", () => {
    const state = alone();
    const held = value(state.resource, state.index);
    state.resource.updatePropertyRegion(state.index, 4, [1, 0], row(40), state.at(5));
    state.resource.updatePropertyRegion(state.index, 3, [9, 9], row(40), state.at(4));
    expect(value(state.resource, state.index)).toBe(held);
    expect(state.requests).toBe(0);
  });

  it("discards further regions while it waits, and asks again when the snapshot is older than one of them", () => {
    const state = alone();
    const { resource, index } = state;

    resource.updatePropertyRegion(index, 5, [2, 0], row(0), state.at(6)); // cannot be applied
    resource.updatePropertyRegion(index, 6, [1, 0], row(70), state.at(7)); // would fit, but is not trusted
    expect(state.requests).toBe(1);
    expect(floats(value(resource, index))).toEqual(floats(f32([2, 4])));

    // The node composed its answer before revision 7.
    resource.mergeResynchronization(
      [{ index, age: 6, date: new Date(), value: f32([2, 4], 600) }],
      state.at(6),
    );
    expect(state.requests).toBe(2);
    expect(floats(value(resource, index))).toEqual(floats(f32([2, 4])));

    // Regions keep being discarded until a snapshot covers them.
    resource.updatePropertyRegion(index, 7, [0, 0], row(80), state.at(8));
    expect(state.requests).toBe(2);

    resource.mergeResynchronization(
      [{ index, age: 8, date: new Date(), value: f32([2, 4], 800) }],
      state.at(8),
    );
    expect(state.requests).toBe(2);
    expect(floats(value(resource, index))).toEqual(floats(f32([2, 4], 800)));
    expect(resource.getAge(index)).toBe(8);

    // Trusted again.
    resource.updatePropertyRegion(index, 8, [1, 0], row(90), state.at(9));
    expect(floats(value(resource, index)).slice(4)).toEqual([90, 91, 92, 93]);
    expect(state.requests).toBe(2);
  });

  it("keeps a property it holds at a newer revision, unless that property is the one in doubt", () => {
    const state = alone();
    const { resource, index, bias } = state;
    const seen: RemotePropertyChange[] = [];

    // `bias` moves to revision 9 while the answer, composed at revision 8, is on its way.
    resource.updatePropertyRegion(index, 5, [2, 0], row(0), state.at(6));
    resource.updateProperty(bias, f32([2], 900), state.at(9));
    resource.propertyModified.add((change) => seen.push(change));

    resource.mergeResynchronization(
      [
        { index, age: 6, date: new Date(), value: f32([3, 4], 600) },
        { index: bias, age: 8, date: new Date(), value: f32([2], 800) },
      ],
      state.at(8),
    );

    expect(floats(value(resource, bias))).toEqual([900, 901]);
    expect(resource.getAge(bias)).toBe(9);
    // The property in doubt takes the snapshot at the very revision that was discarded.
    expect(value(resource, index).shape).toEqual([3, 4]);
    expect(resource.getAge(index)).toBe(6);
    expect(seen.map((change) => change.index)).toEqual([index]);
    expect(resource.age).toBe(9);
    expect(state.requests).toBe(1);
  });

  it("takes everything when the node has a new generation", () => {
    const state = alone();
    const { resource, index, bias } = state;
    resource.updatePropertyRegion(index, 5, [2, 0], row(0), state.at(60));

    const next = new ResourceCursor(Uuid.newUuid(), 2n);
    resource.mergeResynchronization(
      [
        { index, age: 2, date: new Date(), value: f32([1, 4], 10) },
        { index: bias, age: 1, date: new Date(), value: f32([2], 20) },
      ],
      next,
    );

    expect(floats(value(resource, index))).toEqual([10, 11, 12, 13]);
    expect(floats(value(resource, bias))).toEqual([20, 21]);
    expect(resource.cursor.equals(next)).toBe(true);
    expect(state.requests).toBe(1);
  });

  it("is ended by a whole value, which later regions build on", () => {
    const state = alone();
    const { resource, index } = state;

    resource.updatePropertyRegion(index, 5, [2, 0], row(0), state.at(6));
    resource.updateProperty(index, f32([3, 4], 700), state.at(7));
    resource.updatePropertyRegion(index, 7, [2, 0], row(80), state.at(8));

    expect(state.requests).toBe(1);
    expect(floats(value(resource, index)).slice(8)).toEqual([80, 81, 82, 83]);

    // The answer to the request that is still in flight is older and changes nothing.
    resource.mergeResynchronization(
      [{ index, age: 6, date: new Date(), value: f32([2, 4], 600) }],
      state.at(6),
    );
    expect(value(resource, index).shape).toEqual([3, 4]);
    expect(resource.getAge(index)).toBe(8);
    expect(state.requests).toBe(1);
  });

  it("drops a whole value that breaks the declared shape, and resynchronizes", () => {
    const state = alone();
    const { resource, index } = state;
    const held = value(resource, index);
    const seen: unknown[] = [];
    resource.propertyModified.add((change) => seen.push(change));

    // `weights` is declared Tensor<Float32>[*,4].
    resource.updateProperty(index, f32([2, 3]), state.at(6));

    expect(state.requests).toBe(1);
    expect(value(resource, index)).toBe(held);
    expect(resource.getAge(index)).toBe(5);
    expect(seen).toEqual([]);

    // A snapshot that breaks the declaration too is not applied, and is not asked for again.
    resource.mergeResynchronization(
      [{ index, age: 6, date: new Date(), value: f32([2, 3]) }],
      state.at(6),
    );
    expect(value(resource, index)).toBe(held);
    expect(state.requests).toBe(1);

    // The value that was kept is at revision 5, and the node's property is at 6. A region
    // of the node builds on 6, so it is not applied to the value that was kept: the proxy
    // asks again, once for that region.
    resource.updatePropertyRegion(index, 6, [0, 0], row(30), state.at(7));
    expect(value(resource, index)).toBe(held);
    expect(floats(held)).toEqual(floats(f32([2, 4])));
    expect(state.requests).toBe(2);
  });

  it("asks again after a request that failed", () => {
    const typeDef = new Warehouse().getTypeDef(Grid);
    const index = typeDef.getPropertyByName("weights")!.index;
    const generation = Uuid.newUuid();
    const replies: AsyncReply<void>[] = [];
    const connection = {
      resynchronize: () => {
        const reply = new AsyncReply<void>();
        replies.push(reply);
        return reply;
      },
    } as unknown as EpConnection;
    const resource = new EpResource(connection, 1, typeDef, { cursor: new ResourceCursor(generation, 5n) });
    resource.setPropertySnapshot(index, 5, new Date(), f32([2, 4]));

    resource.updatePropertyRegion(index, 5, [2, 0], f32([1, 4]), new ResourceCursor(generation, 6n));
    expect(replies).toHaveLength(1);
    replies[0].triggerError(new Error("Connection closed."));

    // Still in doubt, so the next region is discarded and asks again.
    resource.updatePropertyRegion(index, 5, [0, 0], f32([1, 4]), new ResourceCursor(generation, 7n));
    expect(replies).toHaveLength(2);
    expect(floats(resource.getResourceProperty(index))).toEqual(floats(f32([2, 4])));
  });
});

describe("a node asked to reattach a resource the peer has attached", () => {
  it("replaces the attachment, answers with every property and counts it once", async () => {
    const { wh, grid, id, prop, connect } = await node();
    wh.configuration.resourceAttachments.maximumAttachedResourcesPerConnection = 1;
    const { client, proxy, server } = await connect();

    const none = ResourceCursor.empty();
    for (let round = 0; round < 3; round++) {
      const reply = (await client.sendRequest(
        EpPacketRequest.ReattachResource,
        id,
        none.generation.data,
        u64(none.revision),
      )) as unknown[];

      // resolvedId, typeId, generation, revision, link, hops, reset, delta
      expect(Number(reply[0])).toBe(id);
      expect(reply[6]).toBe(true);
      expect((reply[7] as Uint8Array).length).toBeGreaterThan(100);
      expect(server.getRuntimeMetrics().localResourceSubscriptions).toBe(1);
    }

    // An attach of it is still a duplicate.
    await expect(client.sendRequest(EpPacketRequest.AttachResource, id)).rejects.toMatchObject({
      code: ExceptionCode.AlreadyAttached,
    });

    // The new attachment delivers.
    grid.setRow(2, 6);
    await waitFor(() => proxy.getAge(prop("weights")) === grid.instance!.age);
    expect(floats(proxy.weights).slice(8)).toEqual([6, 6, 6, 6]);
  });

  it("names the properties that were stale on the connection in a delta", async () => {
    const { grid, id, prop, connect } = await node();
    const { client, proxy, server, socket } = await connect();
    const index = prop("weights");
    server.stateDeliveryBound = 4000;

    // The peer stops reading: the region is not queued and the property is stale.
    socket.pending = 2000;
    grid.setRow(0, 4);
    expect(server.isPropertyStale(id, index)).toBe(true);

    // The peer reattaches with the node's own cursor: nothing is newer than it.
    const head = grid.instance!.cursor;
    const reply = (await client.sendRequest(
      EpPacketRequest.ReattachResource,
      id,
      head.generation.data,
      u64(head.revision),
    )) as unknown[];

    expect(reply[6]).toBe(false);
    const delta = reply[7] as Uint8Array;
    // One property: its index, its age, its date and the tensor of 48 bytes.
    expect(delta.length).toBeGreaterThan(48);
    expect(delta[1]).toBe(index);
    expect(server.isPropertyStale(id, index)).toBe(false);
    expect(server.stalePropertyCount).toBe(0);

    // Nothing was stale this time, so the delta is empty.
    const again = (await client.sendRequest(
      EpPacketRequest.ReattachResource,
      id,
      head.generation.data,
      u64(head.revision),
    )) as unknown[];
    expect((again[7] as Uint8Array | null)?.length ?? 0).toBe(0);
    expect(proxy.weights).toBeInstanceOf(Tensor);
  });
});

describe("a peer that is not keeping up", () => {
  it("is sent the whole current value once, after the notifications it missed", async () => {
    const { grid, id, prop, connect } = await node();
    const { client, proxy, server, socket } = await connect();
    const resynchronize = vi.spyOn(client, "resynchronize");
    const index = prop("weights");
    server.enableRuntimeMetrics();
    server.stateDeliveryBound = 4000;
    expect(server.stateHighMark).toBe(2000);
    expect(server.stateLowMark).toBe(1000);

    const seen: Tensor[] = [];
    proxy.on(":weights", (value) => seen.push(value as Tensor));

    // Live: a region goes out as a region.
    grid.setRow(0, 1);
    await waitFor(() => seen.length === 1);
    expect(server.stalePropertyCount).toBe(0);

    // The transport stops draining just under the high mark: the next notification would cross it.
    socket.pending = 1990;
    const sentBefore = socket.sent.length;
    grid.setRow(1, 2);
    expect(server.isPropertyStale(id, index)).toBe(true);
    expect(server.getRuntimeMetrics().staleProperties).toBe(1);
    expect(server.getRuntimeMetrics().outstandingStateBytes).toBe(1990);

    // While it is stale its notifications are skipped, regions and whole values alike.
    grid.setRow(2, 3);
    grid.weights = f32([4, 4], 40);
    grid.setRow(3, 5);
    expect(server.getRuntimeMetrics().conflatedNotifications).toBe(4);

    // A property that is not stale is not held back by one that is: only the count decides.
    socket.pending = 1500;
    grid.label = "renamed";
    await waitFor(() => proxy.label === "renamed");

    // Above the low mark nothing of the stale property is sent, however long it takes.
    await sleep(EpConnection.StaleFlushPollMs * 3);
    expect(socket.notifications(sentBefore)).toHaveLength(1);
    expect(seen).toHaveLength(1);
    expect(floats(proxy.weights).slice(4, 8)).toEqual([4, 5, 6, 7]);

    // Drained: one PropertyModified with the whole current value and the property's age.
    socket.pending = 0;
    await waitFor(() => seen.length === 2);
    const packets = socket.notifications(sentBefore);
    expect(packets).toHaveLength(2);
    expect(packets[1][0]).toBe(0x20);
    expect(seen[1].shape).toEqual([4, 4]);
    expect(floats(proxy.weights)).toEqual(floats(grid.weights));
    expect(proxy.getAge(index)).toBe(grid.instance!.getAge(index));
    expect(proxy.getModificationDate(index)!.getTime()).toBe(
      grid.instance!.getModificationDate(index)!.getTime(),
    );
    expect(server.isPropertyStale(id, index)).toBe(false);
    expect(server.getRuntimeMetrics().conflatedNotifications).toBe(4);

    // Sent once: nothing more follows, and no timer is left behind.
    await sleep(EpConnection.StaleFlushPollMs * 3);
    expect(socket.notifications(sentBefore)).toHaveLength(2);
    expect((server as unknown as { staleFlushTimer?: unknown }).staleFlushTimer).toBeUndefined();

    // Live again: the next change is a region on top of the whole value. The whole value
    // went out at the property's own age, which is the revision that region builds on.
    const whole = proxy.weights!;
    const base = grid.instance!.getAge(index)!;
    grid.setRow(0, 8);
    await waitFor(() => seen.length === 3);
    const region = socket.notifications(sentBefore)[2];
    expect(region[0]).toBe(0x22);
    expect(Number((parse(region, 1) as unknown[])[5])).toBe(base);
    expect(proxy.weights!.data).toBe(whole.data);
    expect(floats(proxy.weights)).toEqual(floats(grid.weights));
    expect(resynchronize).not.toHaveBeenCalled();
  });

  it("stops a flush when the count has risen to the low mark again", async () => {
    const { grid, id, prop, connect } = await node();
    const { proxy, server, socket } = await connect();
    server.stateDeliveryBound = 400; // high 200, low 100
    const weights = prop("weights");
    const bias = prop("bias");

    socket.pending = 190;
    grid.bias = f32([64], 1);
    grid.setRow(0, 1);
    expect(server.stalePropertyCount).toBe(2);

    // From here everything sent stays unsent: the first whole value fills the transport.
    const sentBefore = socket.sent.length;
    socket.pending = 0;
    socket.hold = true;
    await waitFor(() => socket.notifications(sentBefore).length === 1);
    await sleep(EpConnection.StaleFlushPollMs * 3);

    expect(socket.notifications(sentBefore)).toHaveLength(1);
    expect(server.stalePropertyCount).toBe(1);
    expect(socket.pending).toBeGreaterThanOrEqual(server.stateLowMark);

    // The rest follows when it has drained.
    socket.hold = false;
    socket.pending = 0;
    await waitFor(() => server.stalePropertyCount === 0);
    await waitFor(
      () =>
        proxy.getAge(weights) === grid.instance!.getAge(weights) &&
        proxy.getAge(bias) === grid.instance!.getAge(bias),
    );
    expect(socket.notifications(sentBefore)).toHaveLength(2);
    expect(floats(proxy.weights)).toEqual(floats(grid.weights));
    expect(floats(proxy.bias)).toEqual(floats(grid.bias));
    expect(server.isPropertyStale(id, weights)).toBe(false);
  });

  it("sends a whole value the peer cannot allocate as a head, which keeps the property live", async () => {
    // The limits are exchanged in the handshake, so this one runs over a served connection.
    const { wh, grid, id, prop } = await node();
    const clientWarehouse = new Warehouse();
    clientWarehouse.configuration.parser.maximumAllocationSize = 4096;
    const listener = await EpServer.listen({ port: 0, warehouse: wh, allowUnauthorized: true });
    const client = await EpConnection.connect(`ws://127.0.0.1:${listener.port}`, clientWarehouse);
    open.unshift(async () => {
      client.close();
      await listener.close();
    });
    const proxy = (await client.attach(id, wh.getTypeDef(Grid))) as GridProxy;
    const server = [...listener.connections][0];
    const index = prop("bias");
    server.enableRuntimeMetrics();
    expect(server.session.remoteMaximumAllocationSize).toBe(4096);
    const sent = (): number => server.getRuntimeMetrics().sentPropertyModifications;
    const inStep = (): boolean => proxy.getAge(index) === grid.instance!.getAge(index);

    // 8000 bytes of elements where the peer allocates at most 4096 for one value: the peer is
    // told the revision and the shape, and no property becomes stale (docs/tensor-large.md).
    grid.bias = f32([2000], 1);
    expect(server.isPropertyStale(id, index)).toBe(false);
    expect(server.getRuntimeMetrics().conflatedNotifications).toBe(0);
    await waitFor(inStep);
    expect(sent()).toBe(1);
    expect(proxy.bias).toBeNull();
    expect(proxy.getTensorHead("bias")?.shape).toEqual([2000]);

    // A region of it fits and is sent: the copy is at the revision the region builds on.
    (grid.bias!.data as Float32Array)[0] = -1;
    grid.instance!.modifiedRegion("bias", [0], [1]);
    await waitFor(inStep);
    expect(sent()).toBe(2);
    expect(proxy.bias).toBeNull();
    expect(floats(await proxy.getRegion("bias", [0], [2]))).toEqual([-1, 2]);

    // A value that fits is sent whole.
    grid.bias = f32([8], 5);
    await waitFor(() => proxy.bias?.shape[0] === 8);
    expect(sent()).toBe(3);
    expect(server.stalePropertyCount).toBe(0);
    expect(proxy.getTensorHead("bias")).toBeNull();
    expect(floats(proxy.bias)).toEqual(floats(grid.bias));
    expect(inStep()).toBe(true);
  });

  it("does not retry a notification the peer's limits refuse until the property changes", async () => {
    // A region update is a list of eight items, which this peer says it does not accept; a
    // whole value is a list of six.
    const { wh, grid, id, prop } = await node();
    const clientWarehouse = new Warehouse();
    const listener = await EpServer.listen({ port: 0, warehouse: wh, allowUnauthorized: true });
    const client = await EpConnection.connect(`ws://127.0.0.1:${listener.port}`, clientWarehouse);
    open.unshift(async () => {
      client.close();
      await listener.close();
    });
    const proxy = (await client.attach(id, wh.getTypeDef(Grid))) as GridProxy;
    const server = [...listener.connections][0];
    const index = prop("weights");
    server.enableRuntimeMetrics();
    (server as unknown as { remoteHeaders: Map<EpAuthPacketHeader, unknown> }).remoteHeaders.set(
      EpAuthPacketHeader.MaximumCollectionItems,
      7,
    );
    const sent = (): number => server.getRuntimeMetrics().sentPropertyModifications;
    const before = floats(proxy.weights);

    grid.setRow(0, 1);
    expect(server.isPropertyStale(id, index)).toBe(true);
    expect(server.getRuntimeMetrics().conflatedNotifications).toBe(1);

    await sleep(EpConnection.StaleFlushPollMs * 3);
    expect(sent()).toBe(0);
    expect((server as unknown as { staleFlushTimer?: unknown }).staleFlushTimer).toBeUndefined();
    expect(floats(proxy.weights)).toEqual(before);

    // The peer's copy is behind, so the next region must not reach it either. The property
    // changed, so it is recovered with its whole value, which this peer accepts.
    grid.setRow(1, 2);
    await waitFor(() => proxy.getAge(index) === grid.instance!.getAge(index));
    expect(sent()).toBe(1);
    expect(server.isPropertyStale(id, index)).toBe(false);
    expect(server.getRuntimeMetrics().conflatedNotifications).toBe(2);
    expect(floats(proxy.weights)).toEqual(floats(grid.weights));
  });

  it("forgets what was stale when the peer detaches or the connection closes", async () => {
    const { grid, id, prop, connect } = await node();
    const first = await connect();
    const second = await connect();
    const timer = (connection: EpConnection): unknown =>
      (connection as unknown as { staleFlushTimer?: unknown }).staleFlushTimer;

    for (const peer of [first, second]) {
      peer.server.stateDeliveryBound = 4000;
      peer.socket.pending = 2000;
    }
    grid.setRow(0, 1);
    expect(first.server.isPropertyStale(id, prop("weights"))).toBe(true);
    expect(second.server.isPropertyStale(id, prop("weights"))).toBe(true);
    expect(timer(first.server)).toBeDefined();

    await first.client.sendRequest(EpPacketRequest.DetachResource, id);
    expect(first.server.stalePropertyCount).toBe(0);
    expect(timer(first.server)).toBeUndefined();

    second.client.close();
    await waitFor(() => !second.server.isConnected);
    expect(second.server.stalePropertyCount).toBe(0);
    expect(timer(second.server)).toBeUndefined();
  });
});

describe("a region relayed through a node between", () => {
  it("carries the revision the origin's region builds on", async () => {
    const warehouse = async (): Promise<Warehouse> => {
      const wh = new Warehouse();
      wh.registerManager(new AllowAllPermissionsManager(), true);
      await wh.put("sys", new MemoryStore());
      return wh;
    };

    // A hosts the resource. Its tensor has a revision before anyone attaches.
    const whA = await warehouse();
    const grid = await whA.put("sys/grid", new Grid());
    await whA.open();
    grid.weights = f32([3, 4], 10);
    const index = grid.instance!.definition.getPropertyByName("weights")!.index;
    const serverA = await EpServer.listen({ port: 0, warehouse: whA, allowUnauthorized: true });
    open.push(() => serverA.close());

    // B attaches to A and puts the proxy into its own warehouse.
    const whB = await warehouse();
    await whB.open();
    const toA = await EpConnection.connect(`ws://127.0.0.1:${serverA.port}`);
    open.unshift(async () => toA.close());
    toA.warehouse = whB;
    const viaB = (await toA.get("sys/grid")) as unknown as GridProxy;
    const atB = toA.getAttachedResource(viaB.instanceId)!;
    await whB.put("sys/relay", atB);
    const serverB = await EpServer.listen({ port: 0, warehouse: whB, allowUnauthorized: true });
    open.push(() => serverB.close());

    // C attaches to B only.
    const toB = await EpConnection.connect(`ws://127.0.0.1:${serverB.port}`);
    open.unshift(async () => toB.close());
    const viaC = (await toB.get("sys/relay")) as unknown as GridProxy;
    const atC = toB.getAttachedResource(viaC.instanceId)!;
    const resynchronize = vi.spyOn(toB, "resynchronize");

    const origin: PropertyModificationInfo[] = [];
    grid.instance!.propertyModified.add((info) => origin.push(info));
    const relayed: PropertyModificationInfo[] = [];
    atB.instance!.propertyModified.add((info) => relayed.push(info));
    const changes: RemotePropertyChange[] = [];
    atC.propertyModified.add((change) => changes.push(change));

    const before = grid.instance!.getAge(index)!;
    expect(before).toBeGreaterThan(0);
    expect(atC.getAge(index)).toBe(before);
    const held = viaC.weights!;

    grid.setRow(1, -3);
    grid.label = "between";
    grid.setRow(2, -4);
    await waitFor(() => changes.filter((change) => change.index === index).length === 2);

    // B raised each region again with the base the origin gave it, not one of its own.
    const regions = relayed.filter((info) => info.region);
    expect(origin.filter((info) => info.region).map((info) => info.baseAge)).toEqual([before, before + 1]);
    expect(regions.map((info) => info.baseAge)).toEqual([before, before + 1]);
    expect(regions.map((info) => info.cursor.revision)).toEqual(
      origin.filter((info) => info.region).map((info) => info.cursor.revision),
    );
    expect(relayed.filter((info) => !info.region).map((info) => info.baseAge)).toEqual([0]);

    // So C, whose copy is at those revisions, applied both in place.
    expect(resynchronize).not.toHaveBeenCalled();
    expect(viaC.weights).not.toBe(held);
    expect(viaC.weights!.data).toBe(held.data);
    expect(floats(viaC.weights)).toEqual([10, 11, 12, 13, -3, -3, -3, -3, -4, -4, -4, -4]);
    expect(atC.getAge(index)).toBe(grid.instance!.getAge(index));
    expect(changes.filter((change) => change.index === index).every((change) => change.region)).toBe(true);
  });
});

/** Why a request failed. */
async function failure(reply: PromiseLike<unknown>): Promise<AsyncException> {
  try {
    await reply;
  } catch (error) {
    return error as AsyncException;
  }
  throw new Error("The request was answered.");
}

const NOT_A_FILTER =
  "`PropertyRegionModified` is not a journal filter; `PropertyModified` selects whole values and regions.";
const NO_MEMBER = "A state query names one property with `MemberIndex`.";

describe("the journal of a tensor property, read over a connection", () => {
  const { PropertyModified, PropertyRegionModified } = ResourceJournalEntryKind;

  it("returns whole values and regions, and the state at any revision", async () => {
    const { grid, prop, connect } = await node();
    const { proxy, client } = await connect();
    const instance = grid.instance!;
    const trail = prop("trail");
    const start = instance.cursor.revision;

    grid.trail = f32([2, 2], 10); // start + 1
    grid.ticked.emit(1); // start + 2: an event that keeps no history
    grid.setTrailRow(0, 7); // start + 3
    grid.label = "moved"; // start + 4: a property that keeps no history
    grid.setTrailRow(1, 8); // start + 5
    const head = instance.cursor.revision;
    expect(head).toBe(start + 5n);

    const sendRequest = vi.spyOn(client, "sendRequest");
    const page = await proxy.queryJournal({});
    // The request names `State` as its tenth argument, after the resource and eight others.
    expect(sendRequest.mock.calls[0]).toHaveLength(11);
    expect(sendRequest.mock.calls[0][10]).toBe(false);

    expect(page.entries.map((entry) => [entry.cursor.revision - start, entry.kind, entry.memberIndex])).toEqual([
      [1n, PropertyModified, trail],
      [3n, PropertyRegionModified, trail],
      [5n, PropertyRegionModified, trail],
    ]);
    expect(page.highWatermark.revision).toBe(head);
    expect(page.cursorExpired).toBe(false);
    expect(page.hasMore).toBe(false);
    expect((page.entries[0].value as Tensor).shape).toEqual([2, 2]);
    expect(floats(page.entries[0].value)).toEqual([10, 11, 12, 13]);
    const regions = page.entries.slice(1).map((entry) => entry.value as TensorRegion);
    for (const region of regions) {
      expect(region).toBeInstanceOf(TensorRegion);
      expect(region.value.shape).toEqual([1, 2]);
      expect(region.value.data).toBeInstanceOf(Float32Array);
    }
    expect(regions.map((region) => region.offset)).toEqual([[0, 0], [1, 0]]);
    expect(regions.map((region) => floats(region.value))).toEqual([[7, 7], [8, 8]]);
    // What the node's own journal says.
    expect(page.entries.map((entry) => entry.recordedAt)).toEqual(
      instance.queryJournal({}).entries.map((entry) => entry.recordedAt),
    );

    // A property is followed through its whole values and its regions.
    const followed = await proxy.queryJournal({ kind: PropertyModified, memberIndex: trail, after: page.entries[0].cursor });
    expect(followed.entries.map((entry) => entry.kind)).toEqual([PropertyRegionModified, PropertyRegionModified]);

    const state = (throughRevision?: bigint): PromiseLike<ResourceJournalPage> =>
      proxy.queryJournal({ state: true, memberIndex: trail, throughRevision });
    const expected: Array<[bigint | undefined, bigint, number[]]> = [
      [start + 1n, 1n, [10, 11, 12, 13]],
      [start + 2n, 1n, [10, 11, 12, 13]],
      [start + 3n, 3n, [7, 7, 12, 13]],
      [start + 4n, 3n, [7, 7, 12, 13]],
      [start + 5n, 5n, [7, 7, 8, 8]],
      [start + 9n, 5n, [7, 7, 8, 8]],
      [undefined, 5n, [7, 7, 8, 8]],
    ];
    for (const [through, revision, elements] of expected) {
      const answer = await state(through);
      expect(sendRequest.mock.lastCall![10]).toBe(true);
      expect(answer.cursorExpired).toBe(false);
      expect(answer.hasMore).toBe(false);
      expect(answer.highWatermark.revision).toBe(head);
      expect(answer.next.revision).toBe(through === undefined || through > head ? head : through);
      expect(answer.entries).toHaveLength(1);
      const [entry] = answer.entries;
      expect(entry.kind).toBe(PropertyModified);
      expect(entry.memberIndex).toBe(trail);
      expect(entry.cursor.revision).toBe(start + revision);
      expect(entry.recordedAt).toEqual(page.entries.find((item) => item.cursor.revision === start + revision)!.recordedAt);
      expect((entry.value as Tensor).shape).toEqual([2, 2]);
      expect(floats(entry.value)).toEqual(elements);
    }
    // Before the first change the journal holds: no entry, and not expired.
    const before = await state(start);
    expect(before.entries).toHaveLength(0);
    expect(before.cursorExpired).toBe(false);
    expect(before.next.revision).toBe(start);
  });

  it("reports a state before the reachable range as expired", async () => {
    const wh = new Warehouse();
    wh.registerManager(new AllowAllPermissionsManager(), true);
    await wh.put("sys", new MemoryStore(new ResourceJournalBuffer(2)));
    const grid = await wh.put("sys/grid", new Grid());
    await wh.open();
    const server = await EpServer.listen({ port: 0, warehouse: wh, allowUnauthorized: true });
    open.push(() => server.close());
    const client = await EpConnection.connect(`ws://127.0.0.1:${server.port}`);
    open.unshift(async () => client.close());
    const proxy = client.getAttachedResource(((await client.get("sys/grid")) as unknown as GridProxy).instanceId)!;
    const trail = grid.instance!.definition.getPropertyByName("trail")!.index;
    const start = grid.instance!.cursor.revision;

    grid.trail = f32([2, 2], 10); // start + 1
    grid.setTrailRow(0, 7); // start + 2
    grid.setTrailRow(1, 8); // start + 3
    grid.setTrailRow(0, 9); // start + 4

    const state = (throughRevision?: bigint): PromiseLike<ResourceJournalPage> =>
      proxy.queryJournal({ state: true, memberIndex: trail, throughRevision });
    // Two entries are kept: the state through the last discarded revision is the oldest there is.
    const expired = await state(start + 1n);
    expect(expired.cursorExpired).toBe(true);
    expect(expired.entries).toHaveLength(0);
    expect(expired.next.revision).toBe(start + 1n);
    expect(expired.oldestAvailable.revision).toBe(start + 3n);
    const oldest = await state(start + 2n);
    expect(oldest.cursorExpired).toBe(false);
    expect(oldest.entries[0].cursor.revision).toBe(start + 2n);
    expect(floats(oldest.entries[0].value)).toEqual([7, 7, 12, 13]);
    expect(floats((await state(start + 3n)).entries[0].value)).toEqual([7, 7, 8, 8]);
    expect(floats((await state()).entries[0].value)).toEqual([9, 9, 8, 8]);

    // The entries from a discarded cursor: expired, and only regions are left.
    const page = await proxy.queryJournal({ after: new ResourceCursor(grid.instance!.generation, start) });
    expect(page.cursorExpired).toBe(true);
    expect(page.entries.map((entry) => entry.kind)).toEqual([PropertyRegionModified, PropertyRegionModified]);
  });

  it("answers a query the journal refuses with the journal's words", async () => {
    const { grid, prop, connect } = await node();
    const { proxy } = await connect();
    grid.trail = f32([2, 2], 10);
    grid.setTrailRow(0, 7);

    const refusals: Array<[Parameters<EpResource["queryJournal"]>[0], string]> = [
      [{ state: true, memberIndex: prop("weights") }, "Property `weights` is not historical, so the journal holds no state of it."],
      [{ state: true, memberIndex: prop("label") }, "Property `label` is not historical, so the journal holds no state of it."],
      [{ state: true, memberIndex: 200 }, "`Grid` has no property with index 200."],
      [{ state: true }, NO_MEMBER],
      [{ state: true, kind: PropertyRegionModified }, NO_MEMBER],
      [{ kind: PropertyRegionModified }, NOT_A_FILTER],
      [{ kind: PropertyRegionModified, memberIndex: prop("trail") }, NOT_A_FILTER],
    ];
    for (const [query, message] of refusals) {
      const refused = await failure(proxy.queryJournal(query));
      expect(refused.message).toBe(message);
      expect(refused.type).toBe(ErrorType.Exception);
      expect(refused.code).toBe(ExceptionCode.GeneralFailure);
    }

    // The connection goes on answering.
    expect((await proxy.queryJournal({})).entries).toHaveLength(2);
    expect((await proxy.queryJournal({ state: true, memberIndex: prop("trail"), kind: PropertyRegionModified })).entries).toHaveLength(1);
  });

  it("treats a request without the tenth argument as one for the entries", async () => {
    const { grid, id, prop, connect } = await node();
    const { client } = await connect();
    const trail = prop("trail");
    grid.trail = f32([2, 2], 10);
    grid.setTrailRow(0, 7);
    grid.setTrailRow(1, 8);

    // The nine arguments a peer of the version before sends, and then whatever comes tenth.
    const ask = async (...tenth: unknown[]): Promise<unknown[][]> => {
      const reply = (await client.sendRequest(
        EpPacketRequest.QueryResourceJournal,
        id,
        new Uint8Array(16),
        u64(0n),
        null,
        null,
        null,
        null,
        u8(trail),
        1000,
        ...tenth,
      )) as unknown[];
      expect(reply).toHaveLength(9);
      return reply[8] as unknown[][];
    };

    for (const tenth of [[], [false], [null], [1], ["true"]]) {
      const entries = await ask(...tenth);
      expect(entries.map((entry) => Number(entry[3]))).toEqual([PropertyModified, PropertyRegionModified, PropertyRegionModified]);
      // A whole value is the tensor; a region is the list of the offset and the tensor.
      expect(entries[0][5]).toBeInstanceOf(Tensor);
      const region = entries[1][5] as unknown[];
      expect(Array.isArray(region)).toBe(true);
      expect(region).toHaveLength(2);
      expect(Array.from(region[0] as ArrayLike<number>, Number)).toEqual([0, 0]);
      expect(floats(region[1])).toEqual([7, 7]);
    }

    const state = await ask(true);
    expect(state).toHaveLength(1);
    expect(Number(state[0][3])).toBe(PropertyModified);
    expect(floats(state[0][5])).toEqual([7, 7, 8, 8]);
  });

  it("fails with a parse error when a region entry is not an offset and a tensor", async () => {
    const generation = new Uint8Array(16).fill(1);
    const cursor = [generation, u64(1n)];
    const reply = (value: unknown): unknown[] => [
      ...cursor,
      ...cursor,
      ...cursor,
      false,
      false,
      [[...cursor, new Date(), u8(PropertyRegionModified), u8(0), value]],
    ];
    const read = (value: unknown): PromiseLike<ResourceJournalPage> => {
      const connection = new EpConnection();
      connection.sendRequest = () => AsyncReply.fromResult(parse(compose(reply(value))));
      return connection.queryResourceJournal(1, {});
    };
    const row = f32([1, 2]);

    const page = await read([typedList(t.u32, [1, 0]), row]);
    expect((page.entries[0].value as TensorRegion).offset).toEqual([1, 0]);

    const malformed: unknown[] = [
      row,
      null,
      "region",
      [],
      [typedList(t.u32, [1, 0])],
      [typedList(t.u32, [1, 0]), row, row],
      [row, typedList(t.u32, [1, 0])],
      [typedList(t.u32, [1, 0]), [1, 2]],
      ["1,0", row],
      // An offset of another rank than the tensor.
      [typedList(t.u32, [1]), row],
    ];
    for (const value of malformed) {
      const failed = await failure(read(value));
      expect(failed.type).toBe(ErrorType.Management);
      expect(failed.code).toBe(ExceptionCode.ParseError);
    }
    expect((await failure(read(null))).message).toBe("A region entry holds an offset and a tensor.");
  });
});

describe("a journal read through a node between", () => {
  const { PropertyModified, PropertyRegionModified } = ResourceJournalEntryKind;

  const warehouse = async (): Promise<Warehouse> => {
    const wh = new Warehouse();
    wh.registerManager(new AllowAllPermissionsManager(), true);
    await wh.put("sys", new MemoryStore());
    return wh;
  };

  /** A hosts the grid; B attaches to A and puts the proxy into its own warehouse. */
  async function relay(): Promise<{
    grid: Grid;
    trail: number;
    toA: EpConnection;
    viaB: GridProxy;
    atB: EpResource;
    whB: Warehouse;
  }> {
    const whA = await warehouse();
    const grid = await whA.put("sys/grid", new Grid());
    await whA.open();
    // A whole value the relay never sees as a change: it attaches afterwards.
    grid.trail = f32([2, 2], 10);
    const serverA = await EpServer.listen({ port: 0, warehouse: whA, allowUnauthorized: true });
    open.push(() => serverA.close());

    const whB = await warehouse();
    await whB.open();
    const toA = await EpConnection.connect(`ws://127.0.0.1:${serverA.port}`);
    open.unshift(async () => toA.close());
    toA.warehouse = whB;
    const viaB = (await toA.get("sys/grid")) as unknown as GridProxy;
    const atB = toA.getAttachedResource(viaB.instanceId)!;
    await whB.put("sys/relay", atB);
    return { grid, trail: grid.instance!.definition.getPropertyByName("trail")!.index, toA, viaB, atB, whB };
  }

  it("is answered by the origin, a state query included, and the relay journals the regions it applied", async () => {
    const { grid, trail, toA, viaB, atB, whB } = await relay();
    const serverB = await EpServer.listen({ port: 0, warehouse: whB, allowUnauthorized: true });
    open.push(() => serverB.close());
    const toB = await EpConnection.connect(`ws://127.0.0.1:${serverB.port}`);
    open.unshift(async () => toB.close());
    const viaC = (await toB.get("sys/relay")) as unknown as GridProxy;
    const atC = toB.getAttachedResource(viaC.instanceId)!;
    const upstream = vi.spyOn(toA, "queryResourceJournal");

    const whole = grid.instance!.cursor.revision;
    grid.setTrailRow(0, 7);
    const first = grid.instance!.cursor.revision;
    grid.label = "between";
    grid.setTrailRow(1, 8);
    const second = grid.instance!.cursor.revision;
    await waitFor(() => atC.getAge(trail) === Number(second));
    expect(floats(viaC.trail)).toEqual([7, 7, 8, 8]);

    // C asks B, and B asks A: the entries are those of A's journal, the whole value B never saw included.
    const page = await atC.queryJournal({ kind: PropertyModified, memberIndex: trail });
    expect(upstream).toHaveBeenCalledTimes(1);
    expect(upstream.mock.lastCall![0]).toBe(atB.instanceId);
    expect(upstream.mock.lastCall![1]).toMatchObject({ kind: PropertyModified, memberIndex: trail, state: false });
    expect(page.entries.map((entry) => [entry.cursor.revision, entry.kind])).toEqual([
      [whole, PropertyModified],
      [first, PropertyRegionModified],
      [second, PropertyRegionModified],
    ]);
    expect(floats(page.entries[0].value)).toEqual([10, 11, 12, 13]);
    const region = page.entries[2].value as TensorRegion;
    expect(region).toBeInstanceOf(TensorRegion);
    expect(region.offset).toEqual([1, 0]);
    expect(floats(region.value)).toEqual([8, 8]);

    // `state` is passed upstream with the revision.
    const state = await atC.queryJournal({ state: true, memberIndex: trail, throughRevision: second - 1n });
    expect(upstream.mock.lastCall![1]).toMatchObject({ state: true, memberIndex: trail, throughRevision: second - 1n });
    expect(state.entries).toHaveLength(1);
    expect(state.entries[0].kind).toBe(PropertyModified);
    expect(state.entries[0].cursor.revision).toBe(first);
    expect(state.next.revision).toBe(second - 1n);
    expect(floats(state.entries[0].value)).toEqual([7, 7, 12, 13]);
    expect(floats((await atC.queryJournal({ state: true, memberIndex: trail })).entries[0].value)).toEqual([7, 7, 8, 8]);

    // And so is the origin's refusal.
    const weights = grid.instance!.definition.getPropertyByName("weights")!.index;
    const refused = await failure(atC.queryJournal({ state: true, memberIndex: weights }));
    expect(refused.message).toBe("Property `weights` is not historical, so the journal holds no state of it.");
    expect(refused.type).toBe(ErrorType.Exception);
    expect(refused.code).toBe(ExceptionCode.GeneralFailure);
    expect((await failure(atC.queryJournal({ kind: PropertyRegionModified }))).message).toBe(NOT_A_FILTER);
    expect((await failure(atC.queryJournal({ state: true }))).message).toBe(NO_MEMBER);

    // B's own journal holds what B applied. It never held a whole value of the property, so the
    // first region is recorded as a copy of B's whole tensor, and the next as the region it is.
    const local = atB.instance!.queryJournal({});
    expect(local.entries.map((entry) => [entry.cursor.revision, entry.kind, entry.memberIndex])).toEqual([
      [first, PropertyModified, trail],
      [second, PropertyRegionModified, trail],
    ]);
    expect(local.entries[0].value).not.toBe(viaB.trail);
    expect((local.entries[0].value as Tensor).data.buffer).not.toBe(viaB.trail!.data.buffer);
    expect(floats(local.entries[0].value)).toEqual([7, 7, 12, 13]);
    expect((local.entries[1].value as TensorRegion).offset).toEqual([1, 0]);
    expect(floats((local.entries[1].value as TensorRegion).value)).toEqual([8, 8]);
    expect(local.entries.every((entry) => entry.wholeValue === undefined)).toBe(true);
    const held = atB.instance!.queryJournal({ state: true, memberIndex: trail });
    expect(floats(held.entries[0].value)).toEqual([7, 7, 8, 8]);
    expect(held.entries[0].cursor.revision).toBe(second);
  });

  it("does not journal a value merged at a revision its stream has passed, and journals the next region whole", async () => {
    const { grid, trail, toA, viaB, atB } = await relay();
    const resynchronize = vi.spyOn(toA, "resynchronize");
    const kinds = (): Array<[bigint, ResourceJournalEntryKind]> =>
      atB.instance!.queryJournal({}).entries.map((entry) => [entry.cursor.revision, entry.kind]);

    grid.setTrailRow(0, 7);
    const first = grid.instance!.cursor.revision;
    await waitFor(() => atB.getAge(trail) === Number(first));
    expect(kinds()).toEqual([[first, PropertyModified]]);

    // The origin replaces the tensor without a word and then publishes a region of the new one,
    // and another property after it. B cannot apply the region and asks for the whole state;
    // the answer arrives after the other property moved B's stream past the region's revision.
    grid.silently(() => {
      grid.trail = f32([3, 2], 100);
    });
    grid.setTrailRow(2, 5);
    const grown = grid.instance!.cursor.revision;
    grid.label = "later";
    await waitFor(() => viaB.trail!.shape[0] === 3 && viaB.label === "later");
    expect(resynchronize).toHaveBeenCalledTimes(1);
    expect(atB.getAge(trail)).toBe(Number(grown));
    expect(atB.instance!.cursor.revision).toBe(grown + 1n);
    expect(floats(viaB.trail)).toEqual([100, 101, 102, 103, 5, 5]);
    // A journal takes revisions in order, so the merged value is not in it.
    expect(kinds()).toEqual([[first, PropertyModified]]);

    // The next region builds on a value the journal does not hold: it is recorded whole.
    grid.setTrailRow(0, 1);
    const third = grid.instance!.cursor.revision;
    grid.setTrailRow(1, 2);
    const fourth = grid.instance!.cursor.revision;
    await waitFor(() => atB.getAge(trail) === Number(fourth));
    expect(resynchronize).toHaveBeenCalledTimes(1);
    expect(kinds()).toEqual([
      [first, PropertyModified],
      [third, PropertyModified],
      [fourth, PropertyRegionModified],
    ]);
    const entries = atB.instance!.queryJournal({}).entries;
    expect((entries[1].value as Tensor).shape).toEqual([3, 2]);
    expect(floats(entries[1].value)).toEqual([1, 1, 102, 103, 5, 5]);
    expect(floats(atB.instance!.queryJournal({ state: true, memberIndex: trail }).entries[0].value)).toEqual([
      1, 1, 2, 2, 5, 5,
    ]);
    expect(floats(viaB.trail)).toEqual([1, 1, 2, 2, 5, 5]);
  });
});

describe("the store of a node between", () => {
  interface StoreCall {
    kind: "modify" | "modifyRegion";
    property: string;
    whole: unknown;
    /** The elements of the whole value during the call. */
    elements: number[] | null;
    region?: TensorRegion;
    age: number | undefined;
    date: Date | undefined;
  }

  /** A store that writes whole values, and records what it is asked to write. */
  class WholeStore extends MemoryStore {
    readonly calls: StoreCall[] = [];

    override modify(...args: unknown[]): boolean {
      const [, property, value, age, date] = args as [IResource, PropertyTemplate, unknown, number, Date];
      this.calls.push({
        kind: "modify",
        property: property.name,
        whole: value,
        elements: value instanceof Tensor ? floats(value) : null,
        age,
        date,
      });
      return true;
    }
  }

  /** A store that takes regions as well (docs/tensor-type.md, "Stores"). */
  class RegionStore extends WholeStore implements IRegionStore {
    modifyRegion(
      _resource: IResource,
      property: PropertyTemplate,
      region: TensorRegion,
      whole: unknown,
      age: number | undefined,
      date: Date | undefined,
    ): boolean {
      this.calls.push({
        kind: "modifyRegion",
        property: property.name,
        whole,
        elements: whole instanceof Tensor ? floats(whole) : null,
        region,
        age,
        date,
      });
      return true;
    }
  }

  /** A hosts the grid; B attaches to A and puts the proxy into a warehouse whose store is `store`. */
  async function relayInto(store: WholeStore): Promise<{ grid: Grid; index: number; viaB: GridProxy; atB: EpResource }> {
    const whA = new Warehouse();
    whA.registerManager(new AllowAllPermissionsManager(), true);
    await whA.put("sys", new MemoryStore());
    const grid = await whA.put("sys/grid", new Grid());
    await whA.open();
    grid.weights = f32([3, 4], 10);
    const serverA = await EpServer.listen({ port: 0, warehouse: whA, allowUnauthorized: true });
    open.push(() => serverA.close());

    const whB = new Warehouse();
    whB.registerManager(new AllowAllPermissionsManager(), true);
    await whB.put("sys", store);
    await whB.open();
    const toA = await EpConnection.connect(`ws://127.0.0.1:${serverA.port}`);
    open.unshift(async () => toA.close());
    toA.warehouse = whB;
    const viaB = (await toA.get("sys/grid")) as unknown as GridProxy;
    const atB = toA.getAttachedResource(viaB.instanceId)!;
    await whB.put("sys/relay", atB);
    store.calls.length = 0;
    return { grid, index: grid.instance!.definition.getPropertyByName("weights")!.index, viaB, atB };
  }

  /** A region, another property and a whole value, as B's store was given them. */
  async function relayed(store: WholeStore) {
    const { grid, index, viaB, atB } = await relayInto(store);
    const held = viaB.weights!;

    grid.setRow(1, -3);
    const region = { age: grid.instance!.getAge(index)!, date: grid.instance!.getModificationDate(index)! };
    grid.label = "between";
    grid.weights = f32([2, 4], 50);
    const whole = { age: grid.instance!.getAge(index)!, date: grid.instance!.getModificationDate(index)! };
    await waitFor(() => atB.getAge(index) === whole.age && viaB.label === "between");

    expect(store.calls.map((call) => call.property)).toEqual(["weights", "label", "weights"]);
    return { held, viaB, region, whole, calls: store.calls };
  }

  it("is given a relayed region as a region when it takes regions", async () => {
    const store = new RegionStore();
    expect(isRegionStore(store)).toBe(true);
    const { held, viaB, region, whole, calls } = await relayed(store);

    // Exactly one call per change: the region as a region, the rest as whole values.
    expect(calls.map((call) => call.kind)).toEqual(["modifyRegion", "modify", "modify"]);
    const [first, label, last] = calls;
    expect(first.region).toBeInstanceOf(TensorRegion);
    expect(first.region!.offset).toEqual([1, 0]);
    expect(first.region!.value.shape).toEqual([1, 4]);
    expect(floats(first.region!.value)).toEqual([-3, -3, -3, -3]);
    // The whole value is the relay's own tensor after the change: the buffer it held, written in place.
    expect(first.whole).toBeInstanceOf(Tensor);
    expect((first.whole as Tensor).data).toBe(held.data);
    expect(first.elements).toEqual([10, 11, 12, 13, -3, -3, -3, -3, 18, 19, 20, 21]);
    // The revision and the time are the origin's.
    expect(first.age).toBe(region.age);
    expect(first.date!.getTime()).toBe(region.date.getTime());

    expect(label.whole).toBe("between");
    expect(last.region).toBeUndefined();
    expect(last.whole).toBe(viaB.weights);
    expect(last.elements).toEqual([50, 51, 52, 53, 54, 55, 56, 57]);
    expect(last.age).toBe(whole.age);
    expect(last.date!.getTime()).toBe(whole.date.getTime());
  });

  it("is given the whole tensor when it does not", async () => {
    const store = new WholeStore();
    expect(isRegionStore(store)).toBe(false);
    const { held, viaB, region, calls } = await relayed(store);

    expect(calls.map((call) => call.kind)).toEqual(["modify", "modify", "modify"]);
    expect(calls.every((call) => call.region === undefined)).toBe(true);
    expect((calls[0].whole as Tensor).data).toBe(held.data);
    expect(calls[0].elements).toEqual([10, 11, 12, 13, -3, -3, -3, -3, 18, 19, 20, 21]);
    expect(calls[0].age).toBe(region.age);
    expect(calls[2].whole).toBe(viaB.weights);
  });
});

describe("a tensor or a region sent to several peers", () => {
  it("is one packet, the one the general composer writes for those arguments", async () => {
    const { grid, id, prop, connect } = await node();
    const a = await connect();
    const b = await connect();
    const raised: PropertyModificationInfo[] = [];
    grid.instance!.propertyModified.add((info) => raised.push(info));

    const check = (action: EpPacketNotification, from: number, value: Tensor, offset?: number[]): void => {
      const info = raised[raised.length - 1];
      const [first] = a.socket.notifications(from);
      const [second] = b.socket.notifications(from);

      // The same bytes, not merely equal ones.
      expect(second).toBe(first);

      const args: unknown[] = [
        u32(id),
        info.cursor.generation.data,
        u64(info.cursor.revision),
        info.recordedAt,
        u8(info.property.index),
      ];
      if (offset) args.push(u64(BigInt(info.baseAge)), typedList(t.u32, offset));
      args.push(value);
      expect(Array.from(first)).toEqual(Array.from(EpPacket.composeNotification(action, compose(args))));
    };

    // A whole tensor.
    let from = a.socket.sent.length;
    expect(b.socket.sent.length).toBe(from);
    const whole = f32([6, 4], 1);
    grid.weights = whole;
    check(EpPacketNotification.PropertyModified, from, whole);

    // A region of it.
    from = a.socket.sent.length;
    grid.setRow(4, -2);
    check(
      EpPacketNotification.PropertyRegionModified,
      from,
      new Tensor(t.f32, [1, 4], new Float32Array([-2, -2, -2, -2])),
      [4, 0],
    );

    // A value that is not a tensor is composed for each connection.
    from = a.socket.sent.length;
    grid.label = "per connection";
    const [first] = a.socket.notifications(from);
    const [second] = b.socket.notifications(from);
    expect(second).not.toBe(first);
    expect(Array.from(second)).toEqual(Array.from(first));

    await waitFor(
      () =>
        a.proxy.label === "per connection" &&
        b.proxy.label === "per connection" &&
        a.proxy.getAge(prop("weights")) === grid.instance!.getAge(prop("weights")) &&
        b.proxy.getAge(prop("weights")) === grid.instance!.getAge(prop("weights")),
    );
    expect(floats(a.proxy.weights)).toEqual(floats(grid.weights));
    expect(floats(b.proxy.weights)).toEqual(floats(grid.weights));
  });

  it("writes what the general composer writes at every size of length field", () => {
    const generation = Uuid.newUuid();
    const recordedAt = new Date(Date.UTC(2026, 11, 6, 10, 0, 0, 123));
    const cursor = new ResourceCursor(generation, 12345n);

    // No elements, rank 0, one length byte, the list past 255 bytes, two and three length bytes.
    for (const shape of [[0], [], [2, 3], [64], [3, 100], [256, 70]]) {
      const tensor = f32(shape);

      const whole = new SharedPropertyPacket(7, 3, tensor, undefined, cursor, recordedAt).get();
      const head = [u32(7), generation.data, u64(12345n), recordedAt, u8(3)];
      expect(whole[0]).toBe(0x20);
      expect(Array.from(whole.subarray(1)), `[${shape}]`).toEqual(Array.from(compose([...head, tensor])));

      // The base is written as the revision is: in the narrowest unsigned integer that holds it.
      const offset = shape.map(() => 0);
      for (const base of [0, 255, 256, 12344, 65536, 4294967296, 2 ** 53 - 1, 18446744073709551614n]) {
        const region = new SharedPropertyPacket(7, 3, tensor, offset, cursor, recordedAt, base);
        expect(region.isRegion).toBe(true);
        expect(region.argumentCount).toBe(8);
        expect(region.elementBytes).toBe(tensor.data.byteLength);
        expect(region.get()[0]).toBe(0x22);
        expect(region.get()).toBe(region.get());
        expect(Array.from(region.get().subarray(1)), `[${shape}] region on ${base}`).toEqual(
          Array.from(compose([...head, u64(BigInt(base)), typedList(t.u32, offset), tensor])),
        );
      }
    }

    // The bytes of a base, between the index and the offset.
    const before =
      3 + // the packet's first byte, and the list: identifier and one length byte
      [u32(7), generation.data, u64(12345n), recordedAt, u8(3)].reduce(
        (length: number, argument) => length + compose(argument).length,
        0,
      );
    const baseBytes = (base: number | bigint, length: number): number[] => {
      const bytes = new SharedPropertyPacket(7, 3, f32([1]), [0], cursor, recordedAt, base).get();
      // The offset follows: a typed list of UInt32 holding 0.
      expect(Array.from(bytes.subarray(before + length, before + length + 5))).toEqual([0x88, 0x03, 0x48, 0x08, 0x00]);
      return Array.from(bytes.subarray(before, before + length));
    };
    expect(baseBytes(0, 2)).toEqual([0x08, 0x00]);
    expect(baseBytes(300, 3)).toEqual([0x10, 0x2c, 0x01]);
    expect(baseBytes(70000, 5)).toEqual([0x18, 0x70, 0x11, 0x01, 0x00]);
    expect(baseBytes(4294967296, 9)).toEqual([0x20, 0, 0, 0, 0, 1, 0, 0, 0]);
  });

  it("composes a region at its place among the notification identifiers", () => {
    expect(EpPacketNotification.PropertyRegionModified).toBe(0x2);
    const region = new TensorRegion([1], f32([2]));
    expect(region.fitsInto(f32([3]))).toBe(true);
  });
});
