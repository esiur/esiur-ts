import { afterEach, describe, expect, it, vi } from "vitest";
import type { AsyncException } from "../../src/core/AsyncException.js";
import type { AsyncReply } from "../../src/core/AsyncReply.js";
import { ErrorType } from "../../src/core/ErrorType.js";
import { ExceptionCode } from "../../src/core/ExceptionCode.js";
import { compose } from "../../src/data/Codec.js";
import { t, typedList, typedTuple, type TypedTuple } from "../../src/data/descriptors.js";
import { RaggedTensor } from "../../src/data/RaggedTensor.js";
import { RemoteParserLimitException } from "../../src/data/ParserGuard.js";
import { Tensor } from "../../src/data/Tensor.js";
import { TensorHead } from "../../src/data/TensorHead.js";
import { TruIdentifier } from "../../src/data/TruIdentifier.js";
import { u16, u32, u64 } from "../../src/data/widths.js";
import { EpPacket } from "../../src/net/packets/EpPacket.js";
import { EpPacketMethod } from "../../src/net/packets/EpPacketMethod.js";
import { EpPacketNotification } from "../../src/net/packets/EpPacketNotification.js";
import { EpPacketRequest } from "../../src/net/packets/EpPacketRequest.js";
import { EpConnection, type EpConnectionOptions } from "../../src/protocol/EpConnection.js";
import type { EpResource } from "../../src/protocol/EpResource.js";
import type { LeaseHost } from "../../src/protocol/EpConnectionLeases.js";
import { EpServer } from "../../src/protocol/EpServer.js";
import type { TensorLease } from "../../src/protocol/index.js";
import { Export, Historical, RegionWritable } from "../../src/resource/decorators.js";
import { Resource } from "../../src/resource/Resource.js";
import { ResourceJournalEntryKind } from "../../src/resource/ResourceJournal.js";
import { TensorRegion } from "../../src/data/TensorRegion.js";
import { Warehouse } from "../../src/resource/Warehouse.js";
import type { IPermissionsManager } from "../../src/security/permissions/IPermissionsManager.js";
import { Ruling } from "../../src/security/permissions/Ruling.js";
import { MemoryStore } from "../../src/stores/MemoryStore.js";

/**
 * Ragged tensors between two esiur-ts peers (docs/tensor-ragged.md, "Protocol"): a ragged
 * property attached inline and as a head, loaded, updated by regions of its values tensor, read
 * and written by rows; regions the protocol refuses; ragged arguments and results as leases,
 * sender rule 6, and the journal of a ragged property.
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

/** A ragged value of rows whose lengths are `lengths`, `width` elements to an entry; element i is i. */
function counting(lengths: number[], width?: number): RaggedTensor {
  const offsets = [0];
  for (const length of lengths) offsets.push(offsets[offsets.length - 1] + length);
  const last = offsets[offsets.length - 1];
  const tail = width === undefined ? [] : [width];
  const values = new Tensor(
    t.f32,
    [last, ...tail],
    Float32Array.from({ length: last * (width ?? 1) }, (_, i) => i),
  );
  return new RaggedTensor(t.f32, [lengths.length, "~", ...tail], [Uint32Array.from(offsets)], values);
}

const floats = (value: Tensor | RaggedTensor): number[] =>
  Array.from((value instanceof RaggedTensor ? value.values : value).data as Float32Array);
const offsetsOf = (value: RaggedTensor): number[][] => value.offsets.map((list) => Array.from(list));
const sum = (value: RaggedTensor): number => floats(value).reduce((a, b) => a + b, 0);

/** 40 entries of 256 Float32: 40 KiB, above the client's allocation limit. */
const LargeLengths = [10, 0, 20, 10];
const Width = 256;
const ClientAllocationLimit = 16 * 1024;

class Corpus extends Resource {
  @Export(t.ragged(t.f32, [null, "~"])) @RegionWritable() @Historical() accessor tokens: RaggedTensor | null =
    counting([2, 3, 1]);
  @Export(t.ragged(t.f32, [null, "~", Width])) @RegionWritable() accessor large: RaggedTensor | null = counting(
    LargeLengths,
    Width,
  );
  calls = 0;
  received: unknown[] = [];

  @Export(t.f64, [t.ragged(t.f32)])
  total(x: RaggedTensor): number {
    this.calls++;
    this.received.push(x);
    return sum(x);
  }

  @Export(t.ragged(t.f32), [t.i32])
  make(rows: number): RaggedTensor {
    this.calls++;
    return counting(Array.from({ length: rows }, (_, i) => (i % 3) * 10), Width);
  }

  @Export(t.ragged(t.f32), [t.ragged(t.f32)], { arguments: [{ lease: true }] })
  passBack(x: TensorLease): TensorLease {
    this.calls++;
    return x;
  }

  @Export(t.tuple(t.ragged(t.f32), t.ragged(t.f32)), [t.ragged(t.f32), t.ragged(t.f32)], {
    arguments: [{ lease: true }, { lease: true }],
  })
  passPair(x: TensorLease, y: TensorLease): TypedTuple {
    this.calls++;
    return typedTuple([t.ragged(t.f32), t.ragged(t.f32)], [x, y]);
  }

  /** Writes `value` into entries `first` to `first + count` of `tokens`, and says so. */
  fillTokens(first: number, count: number, value: number): void {
    (this.tokens!.values.data as Float32Array).fill(value, first, first + count);
    this.instance!.modifiedRegion("tokens", [first], [count]);
  }
}

type CorpusProxy = EpResource & {
  tokens: RaggedTensor | null;
  large: RaggedTensor | null;
  total(x: unknown): AsyncReply<number>;
  make(rows: number): AsyncReply<RaggedTensor>;
  passBack(x: unknown): AsyncReply<RaggedTensor>;
  passPair(x: unknown, y: unknown): AsyncReply<unknown[]>;
};

const open: (() => Promise<void>)[] = [];

afterEach(async () => {
  for (const close of open.splice(0)) await close();
});

interface Node {
  warehouse: Warehouse;
  corpus: Corpus;
  id: number;
  listener: EpServer;
  client: EpConnection;
  /** The node's end of the client's connection. */
  server(): EpConnection;
  property(name: string): number;
  attach(): Promise<CorpusProxy>;
}

async function startNode(
  settings: {
    clientAllocation?: number;
    clientPacket?: number;
    serverAllocation?: number;
    clientInline?: number;
    serverInline?: number;
    options?: EpConnectionOptions;
  } = {},
): Promise<Node> {
  const warehouse = new Warehouse();
  warehouse.registerManager(new AllowAll(), true);
  if (settings.serverAllocation) warehouse.configuration.parser.maximumAllocationSize = settings.serverAllocation;
  await warehouse.put("sys", new MemoryStore());
  const corpus = await warehouse.put("sys/corpus", new Corpus());
  await warehouse.open();
  const typeDef = warehouse.getTypeDef(Corpus);

  const listener = await EpServer.listen({
    port: 0,
    warehouse,
    allowUnauthorized: true,
    inlineTensorLimit: settings.serverInline,
  });
  const clientWarehouse = new Warehouse();
  const limit = settings.clientAllocation ?? ClientAllocationLimit;
  if (limit > 0) clientWarehouse.configuration.parser.maximumAllocationSize = limit;
  if (settings.clientPacket) clientWarehouse.configuration.parser.maximumPacketSize = settings.clientPacket;
  const client = await EpConnection.connect(`ws://127.0.0.1:${listener.port}`, clientWarehouse, {
    inlineTensorLimit: settings.clientInline,
    ...settings.options,
  });
  open.unshift(async () => {
    client.close();
    await listener.close();
  });
  await waitFor(() => listener.connections.size === 1 && [...listener.connections][0].isAuthenticated, "the node's end");
  const id = corpus.instance!.id;
  return {
    warehouse,
    corpus,
    id,
    listener,
    client,
    server: () => [...listener.connections][0],
    property: (name) => typeDef.getPropertyByName(name)!.index,
    attach: async () => (await client.attach(id, typeDef)) as CorpusProxy,
  };
}

function waitFor(predicate: () => boolean, what = "the condition", timeoutMs = 5000): Promise<void> {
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

/** Why a request failed; one that succeeds fails the test. */
async function failure(reply: PromiseLike<unknown>): Promise<AsyncException> {
  try {
    await reply;
  } catch (error) {
    return error as AsyncException;
  }
  throw new Error("The request did not fail.");
}

/** The requests a side sends, by code. */
function watchRequests(connection: EpConnection): EpPacketRequest[] {
  const seen: EpPacketRequest[] = [];
  const send = connection.send.bind(connection);
  connection.send = (message: Uint8Array): void => {
    const packet = new EpPacket();
    if (packet.parse(message, 0, message.length) > 0 && packet.method === EpPacketMethod.Request)
      seen.push(packet.request);
    send(message);
  };
  return seen;
}

/** Counts the lease reads a side sends. */
function countReads(connection: EpConnection): { reads: number } {
  const host = (connection.leases as unknown as { host: LeaseHost }).host;
  const sendRequest = host.sendRequest.bind(host);
  const counter = { reads: 0 };
  (host as { sendRequest: LeaseHost["sendRequest"] }).sendRequest = (action, value) => {
    if (action === EpPacketRequest.GetLeaseRegion) counter.reads++;
    return sendRequest(action, value);
  };
  return counter;
}

describe("a ragged property", () => {
  it("attaches inline as the ragged value it is", async () => {
    const node = await startNode();
    const remote = await node.attach();
    expect(remote.tokens).toBeInstanceOf(RaggedTensor);
    expect(remote.tokens!.toString()).toBe("Ragged<Float32>[3,~]");
    expect(offsetsOf(remote.tokens!)).toEqual([[0, 2, 5, 6]]);
    expect(floats(remote.tokens!)).toEqual([0, 1, 2, 3, 4, 5]);
    expect(remote.getTensorHead("tokens")).toBeNull();
  });

  it("attaches as a head above the peer's limit, with its offsets, and loads", async () => {
    const node = await startNode();
    const remote = await node.attach();
    expect(remote.large).toBeNull();
    const head = remote.getTensorHead("large");
    expect(head).not.toBeNull();
    expect(head!.element).toBe(TruIdentifier.Float32);
    // The head is the values tensor's, with the descriptor and offsets of the value.
    expect(head!.shape).toEqual([40, Width]);
    expect(head!.ragged).not.toBeNull();
    expect(head!.ragged!.descriptor.toString()).toBe(`Ragged<Float32>[4,~,${Width}]`);
    expect(head!.ragged!.offsets.map((list) => Array.from(list))).toEqual([[0, 10, 10, 30, 40]]);
    expect(head!.byteLength).toBe(40 * Width * 4);

    const loaded = await remote.loadTensor<RaggedTensor>("large");
    expect(loaded).toBeInstanceOf(RaggedTensor);
    expect(offsetsOf(loaded)).toEqual([[0, 10, 10, 30, 40]]);
    expect(floats(loaded)).toEqual(floats(node.corpus.large!));
    expect(remote.large).toBe(loaded);

    // Unloaded, the head comes back with its offsets.
    remote.unloadTensor("large");
    expect(remote.large).toBeNull();
    expect(remote.getTensorHead("large")!.ragged!.offsets.map((list) => Array.from(list))).toEqual([[0, 10, 10, 30, 40]]);
  });

  it("follows a region update of its values tensor, and a whole value with other offsets", async () => {
    const node = await startNode();
    const remote = await node.attach();
    const index = node.property("tokens");
    const held = remote.tokens!;

    node.corpus.fillTokens(1, 3, 9);
    await waitFor(() => remote.getAge(index) === node.corpus.instance!.getAge(index), "the region update");
    expect(floats(remote.tokens!)).toEqual([0, 9, 9, 9, 4, 5]);
    expect(offsetsOf(remote.tokens!)).toEqual([[0, 2, 5, 6]]);
    // A new object over the same values, so that code comparing references sees a change.
    expect(remote.tokens).not.toBe(held);
    expect(remote.tokens!.values.data.buffer).toBe(held.values.data.buffer);

    node.corpus.tokens = counting([1, 1, 4]);
    await waitFor(() => remote.getAge(index) === node.corpus.instance!.getAge(index), "the whole value");
    expect(offsetsOf(remote.tokens!)).toEqual([[0, 1, 2, 6]]);
  });

  it("gives rows of an unloaded value as one region read, and empty rows with none", async () => {
    const node = await startNode();
    const remote = await node.attach();
    const requests = watchRequests(node.client);

    const rows = await remote.getRows("large", 0, 2);
    expect(rows.toString()).toBe(`Ragged<Float32>[2,~,${Width}]`);
    expect(offsetsOf(rows)).toEqual([[0, 10, 10]]);
    expect(floats(rows)).toEqual(floats(node.corpus.large!.rows(0, 2)));
    expect(requests).toEqual([EpPacketRequest.GetPropertyRegion]);

    // Row 1 has no entries, and a count of 0 has no rows: nothing is sent for either.
    const empty = await remote.getRows("large", 1, 1);
    expect(offsetsOf(empty)).toEqual([[0, 0]]);
    expect((await remote.getRows("large", 4, 0)).rowCount).toBe(0);
    expect(requests).toHaveLength(1);

    // A loaded copy answers itself.
    const tokens = await remote.getRows("tokens", 1, 2);
    expect(offsetsOf(tokens)).toEqual([[0, 3, 4]]);
    expect(floats(tokens)).toEqual([2, 3, 4, 5]);
    expect(requests).toHaveLength(1);

    const outside = await failure(remote.getRows("large", 3, 2));
    expect(outside.message).toBe("Property `large` has 4 rows; GetRows cannot read 2 rows from row 3.");
  });

  it("reads the rows again when the offsets change while they are read, and gives up after three changes", async () => {
    const node = await startNode();
    const remote = await node.attach();
    const index = node.property("large");

    // Every read is answered after a whole value with other offsets has arrived.
    let changes = 0;
    const send = node.client.sendGetPropertyRegion.bind(node.client);
    node.client.sendGetPropertyRegion = (...args: Parameters<EpConnection["sendGetPropertyRegion"]>) => {
      changes++;
      node.corpus.large = counting(changes % 2 ? [4, 0, 26, 10] : LargeLengths, Width);
      return send(...args);
    };
    const failed = await failure(remote.getRows("large", 0, 2));
    expect(failed.message).toBe("The rows of `large` changed 3 times while they were read.");
    expect(changes).toBe(3);

    // Once, and the second read is of the run the new offsets give.
    changes = 0;
    let reads = 0;
    node.client.sendGetPropertyRegion = (...args: Parameters<EpConnection["sendGetPropertyRegion"]>) => {
      if (reads++ === 0) node.corpus.large = counting([5, 5, 5, 25], Width);
      return send(...args);
    };
    await waitFor(() => remote.getAge(index) === node.corpus.instance!.getAge(index), "the last whole value");
    const rows = await remote.getRows("large", 0, 2);
    expect(reads).toBe(2);
    expect(offsetsOf(rows)).toEqual([[0, 5, 10]]);
    expect(floats(rows)).toEqual(floats(node.corpus.large!.rows(0, 2)));
  });

  it("reads the rows again when the read fails after the offsets changed", async () => {
    const node = await startNode();
    const remote = await node.attach();
    expect(remote.getTensorHead("large")?.ragged).toBeTruthy();

    // The first read is of rows 2 and 3 of [10, 0, 20, 10]: entries 10 to 40 of a values tensor
    // that has 20 by the time the node reads it.
    let reads = 0;
    const send = node.client.sendGetPropertyRegion.bind(node.client);
    node.client.sendGetPropertyRegion = (...args: Parameters<EpConnection["sendGetPropertyRegion"]>) => {
      if (reads++ === 0) node.corpus.large = counting([5, 5, 5, 5], Width);
      return send(...args);
    };
    const rows = await remote.getRows("large", 2, 2);
    // The new value is a head too, so the rows are read again.
    expect(remote.getTensorHead("large")?.shape).toEqual([20, Width]);
    expect(reads).toBe(2);
    expect(offsetsOf(rows)).toEqual([[0, 5, 10]]);
    expect(floats(rows)).toEqual(floats(node.corpus.large!.rows(2, 2)));
  });

  it("takes the whole state and reads again when the reply is of a revision the proxy missed", async () => {
    const node = await startNode();
    const remote = await node.attach();
    const index = node.property("large");
    expect(remote.getTensorHead("large")?.ragged).toBeTruthy();

    // The proxy misses a whole value with other offsets: the counter does not move.
    let dropped = 0;
    const update = remote.updateProperty.bind(remote);
    remote.updateProperty = (...args: Parameters<EpResource["updateProperty"]>) => {
      if (args[0] === index && dropped++ === 0) return;
      update(...args);
    };
    node.corpus.large = counting([5, 5, 5, 25], Width);
    await waitFor(() => dropped === 1, "the dropped value");
    expect(remote.getAge(index)).not.toBe(node.corpus.instance!.getAge(index));

    const requests = watchRequests(node.client);
    const rows = await remote.getRows("large", 0, 2);
    expect(offsetsOf(rows)).toEqual([[0, 5, 10]]);
    expect(floats(rows)).toEqual(floats(node.corpus.large!.rows(0, 2)));
    expect(remote.getAge(index)).toBe(node.corpus.instance!.getAge(index));
    expect(requests.filter((request) => request === EpPacketRequest.GetPropertyRegion)).toHaveLength(2);
  });

  it("fails to read rows of a value the proxy cannot take, instead of rows of other offsets", async () => {
    const node = await startNode({ clientAllocation: 10240 });
    const remote = await node.attach();
    const index = node.property("large");
    expect(remote.getTensorHead("large")?.ragged).toBeTruthy();
    const held = remote.getAge(index);

    // The same values tensor in 2601 rows: 10404 bytes of offsets, above the client's limit, so
    // the property is unfit and no value of it is sent.
    node.corpus.large = counting([5, 5, 20, 10, ...Array.from({ length: 2597 }, () => 0)], Width);
    const age = node.corpus.instance!.getAge(index);
    expect(age).not.toBe(held);

    const failed = await failure(remote.getRows("large", 0, 1));
    expect(failed.message).toBe(
      `The rows of \`large\` cannot be read: the node has revision ${age} of the property and this proxy holds revision ${held}.`,
    );
  });

  describe("a resynchronization by detach and attach that the node refuses", () => {
    /** A node that answers no reattach, as Python and Go do, and what its client reports lost. */
    async function startWithoutReattach(clientAllocation = 10240) {
      const node = await startNode({ clientAllocation });
      vi.spyOn(node.client, "supports").mockReturnValue(false);
      const lost: { resource: EpResource; error: AsyncException }[] = [];
      node.client.onResourceLost = (event) => lost.push(event);
      const remote = await node.attach();
      expect(remote.attached).toBe(true);
      return { node, lost, remote };
    }

    /** 10404 bytes of offsets, above the client's limit: rule 6 refuses the value. */
    const unfit = (): RaggedTensor =>
      counting([5, 5, 20, 10, ...Array.from({ length: 2597 }, () => 0)], Width);

    it("loses the proxy, says so, and attaches another", async () => {
      const { node, lost, remote } = await startWithoutReattach();
      const index = node.property("large");
      const held = remote.getAge(index);
      node.corpus.large = unfit();
      const age = node.corpus.instance!.getAge(index);

      const failed = await failure(remote.getRows("large", 0, 1));
      expect(failed.message).toBe(
        `The rows of \`large\` cannot be read: the node has revision ${age} of the property and this proxy holds revision ${held}.`,
      );
      expect(remote.attached).toBe(false);
      expect(node.client.getAttachedResource(node.id)).toBeUndefined();
      expect(lost).toHaveLength(1);
      expect(lost[0].resource.instanceId).toBe(node.id);
      expect(lost[0].resource.attached).toBe(false);
      expect(lost[0].error.code).toBe(ExceptionCode.ParserLimitExceeded);
      expect(floats(remote.tokens!)).toEqual([0, 1, 2, 3, 4, 5]);

      // A lost proxy does not take an attachment that delivers it nothing, nor is it lost again.
      const requests = watchRequests(node.client);
      await failure(remote.getRows("large", 0, 1));
      await failure(node.client.resynchronize(remote));
      expect(requests).toEqual([EpPacketRequest.GetPropertyRegion]);
      expect(lost).toHaveLength(1);

      // The node refuses the resource while it holds the value, and not after.
      expect((await failure(node.attach())).code).toBe(ExceptionCode.ParserLimitExceeded);
      node.corpus.large = counting(LargeLengths, Width);
      const again = await node.attach();
      expect(again.attached).toBe(true);
      node.corpus.tokens = counting([4]);
      await waitFor(() => floats(again.tokens!).length === 4, "the property of the new proxy");
      expect(floats(remote.tokens!)).toHaveLength(6);
    });

    it("fails a load of the lost proxy instead of leaving it waiting", async () => {
      const { node, lost, remote } = await startWithoutReattach();
      node.client.onResourceLost = (event) => {
        lost.push(event);
        throw new Error("a listener that throws");
      };
      node.client.sendGetPropertyRegion = (() => new Promise(() => {})) as never;
      const load = failure(remote.loadTensor("large"));
      node.corpus.large = unfit();
      const refused = await failure(node.client.resynchronize(remote));
      expect(refused.code).toBe(ExceptionCode.ParserLimitExceeded);
      expect((await load).code).toBe(ExceptionCode.ParserLimitExceeded);
      expect(lost).toHaveLength(1);
    });

    it("gives up an attachment the node made before it refused", async () => {
      const { node, lost, remote } = await startWithoutReattach();
      const server = node.server();
      const sendReply = server.sendReply.bind(server);
      server.sendReply = (action, callbackId, ...args) => {
        if (args.length < 6) return sendReply(action, callbackId, ...args);
        server.sendError(ErrorType.Exception, callbackId, ExceptionCode.ParserLimitExceeded);
        return false;
      };
      await failure(node.client.resynchronize(remote));
      expect(lost).toHaveLength(1);
      server.sendReply = sendReply;
      expect((await node.attach()).attached).toBe(true);
    });

    it("keeps the proxy the node still watches", async () => {
      const { node, lost, remote } = await startWithoutReattach();
      const sendRequest = node.client.sendRequest.bind(node.client);
      // The node refuses the detach, and so the attach as a duplicate.
      vi.spyOn(node.client, "sendRequest").mockImplementation((action, ...args) =>
        sendRequest(action === EpPacketRequest.DetachResource ? EpPacketRequest.Subscribe : action, ...args),
      );
      const refused = await failure(node.client.resynchronize(remote));
      expect(refused.code).toBe(ExceptionCode.AlreadyAttached);
      expect(remote.attached).toBe(true);
      expect(lost).toEqual([]);
      node.corpus.tokens = counting([4]);
      await waitFor(() => floats(remote.tokens!).length === 4, "the property that is still watched");
    });

    it("keeps the proxy when the connection closes instead", async () => {
      const { node, lost, remote } = await startWithoutReattach();
      const server = node.server() as unknown as { epRequestAttachResource: () => Promise<void> };
      const asked = vi.spyOn(server, "epRequestAttachResource").mockImplementation(async () => {});
      const failed = failure(node.client.resynchronize(remote));
      await waitFor(() => asked.mock.calls.length > 0, "the attach");
      node.client.close();
      expect((await failed).code).toBe(ExceptionCode.HostNotReachable);
      expect(remote.attached).toBe(true);
      expect(node.client.getAttachedResource(node.id)).toBeDefined();
      expect(lost).toEqual([]);
    });

    it("leaves alone an attachment the application made meanwhile", async () => {
      const { node, lost, remote } = await startWithoutReattach();
      const server = node.server();
      const sendError = server.sendError.bind(server);
      let again: Promise<EpResource> | undefined;
      node.corpus.large = unfit();
      server.sendError = ((...args: Parameters<typeof sendError>) => {
        sendError(...args);
        if (again) return;
        node.corpus.large = counting(LargeLengths, Width);
        void node.client.detach(node.id).then(undefined, () => {});
        again = Promise.resolve(node.attach() as PromiseLike<EpResource>);
      }) as typeof server.sendError;
      await failure(node.client.resynchronize(remote));
      const fresh = (await again!) as Awaited<ReturnType<typeof node.attach>>;
      expect(fresh.attached).toBe(true);
      expect(lost).toEqual([]);
      node.corpus.tokens = counting([4]);
      await waitFor(() => floats(fresh.tokens!).length === 4, "the property of the new proxy");
    });

    it("keeps no proxy the application detached meanwhile, and does not report it", async () => {
      const { node, lost, remote } = await startWithoutReattach();
      node.corpus.large = unfit();
      const failed = failure(node.client.resynchronize(remote));
      void node.client.detach(node.id).then(undefined, () => {});
      expect(remote.attached).toBe(false);
      await failed;
      expect(lost).toEqual([]);
    });
  });

  it("reads the rows again when the definition changes while they are read", async () => {
    const node = await startNode();
    const remote = await node.attach();
    const template = remote.typeDef;
    const layout = {
      properties: new Map(template.properties.map((p) => [p.name, p.index] as [string, number])),
      functions: new Map(template.functions.map((f) => [f.name, f.index] as [string, number])),
      events: new Map(template.events.map((e) => [e.name, e.index] as [string, number])),
    };

    let reads = 0;
    const send = node.client.sendGetPropertyRegion.bind(node.client);
    node.client.sendGetPropertyRegion = (...args: Parameters<EpConnection["sendGetPropertyRegion"]>) => {
      if (reads++ === 0) remote.rebindDefinition(layout, template);
      return send(...args);
    };
    const rows = await remote.getRows("large", 0, 2);
    expect(reads).toBe(2);
    expect(offsetsOf(rows)).toEqual([[0, 10, 10]]);
    expect(floats(rows)).toEqual(floats(node.corpus.large!.rows(0, 2)));
  });

  it("writes rows whose lengths it keeps, and refuses rows of other lengths before sending", async () => {
    const node = await startNode();
    const remote = await node.attach();
    const index = node.property("tokens");
    const requests = watchRequests(node.client);

    const revision = await remote.setRows("tokens", 1, [[10, 11, 12], [13]]);
    expect(requests).toEqual([EpPacketRequest.SetPropertyRegion]);
    expect(BigInt(revision)).toBe(node.corpus.instance!.cursor.revision);
    expect(floats(node.corpus.tokens!)).toEqual([0, 1, 10, 11, 12, 13]);
    expect(offsetsOf(node.corpus.tokens!)).toEqual([[0, 2, 5, 6]]);
    await waitFor(() => remote.getAge(index) === node.corpus.instance!.getAge(index), "the notification");
    expect(floats(remote.tokens!)).toEqual([0, 1, 10, 11, 12, 13]);

    expect(() => remote.setRows("tokens", 1, [[10, 11], [13]])).toThrow(
      "Item [0] has 2 entries where the offsets of `tokens` give 3; SetRows keeps the row lengths.",
    );
    expect(() => remote.setRows("tokens", 2, [[1], [2]])).toThrow(
      "Property `tokens` has 3 rows; SetRows cannot write 2 rows from row 2.",
    );
    expect(requests).toHaveLength(1);
  });

  it("refuses rows written against offsets that changed since", async () => {
    const node = await startNode();
    const remote = await node.attach();
    // The node changes the offsets; the write names the age the proxy held, which is now past.
    const writing = remote.setRows("tokens", 0, [[7, 7]]);
    node.corpus.tokens = counting([1, 4, 1]);
    const refused = await failure(writing);
    expect(refused.code).toBe(ExceptionCode.RevisionConflict);
    expect(floats(node.corpus.tokens!)).toEqual([0, 1, 2, 3, 4, 5]);
  });
});

describe("regions the protocol refuses", () => {
  it("answers a ragged value as the region of SetPropertyRegion with ParseError", async () => {
    const node = await startNode();
    const before = floats(node.corpus.tokens!);
    const error = await failure(
      node.client.sendRequest(
        EpPacketRequest.SetPropertyRegion,
        u32(node.id),
        u16(node.property("tokens")),
        null,
        typedList(t.u32, [0]),
        counting([1, 1]),
      ),
    );
    expect(error).toMatchObject({ type: ErrorType.Management, code: ExceptionCode.ParseError });
    expect(error.message).toBe("The value of a region is a tensor, not Ragged<Float32>[2,~].");
    expect(floats(node.corpus.tokens!)).toEqual(before);
  });

  it("refuses a region outside the values tensor, and of another element type", async () => {
    const node = await startNode();
    const remote = await node.attach();
    const outside = await failure(remote.getRegion("large", [39, 0], [2, Width]));
    expect(outside.message).toContain(
      `Property \`large\` is Ragged<Float32>[4,~,${Width}] with values Tensor<Float32>[40,${Width}] and has no region of size [2,${Width}] at offset [39,0].`,
    );
    const message =
      "Property `tokens` is Ragged<Float32>[3,~] with values Tensor<Float32>[6] and cannot take a region of Tensor<Int32>.";
    const ints = new Tensor(t.i32, [1], Int32Array.of(1));
    expect(() => remote.setRegion("tokens", [0], ints)).toThrow(message);
    // Past the proxy's own check: the node says the same.
    const wrong = await failure(
      node.client.sendRequest(
        EpPacketRequest.SetPropertyRegion,
        u32(node.id),
        u16(node.property("tokens")),
        null,
        typedList(t.u32, [0]),
        ints,
      ),
    );
    expect(wrong.message).toBe(message);
    expect(floats(node.corpus.tokens!)).toEqual([0, 1, 2, 3, 4, 5]);
  });

  it("refuses a ragged value as the region of a PropertyRegionModified, and resynchronizes", async () => {
    const node = await startNode();
    const remote = await node.attach();
    const index = node.property("tokens");
    const server = node.server();
    const instance = node.corpus.instance!;
    // A region notification whose Value is ragged: the proxy takes the property again whole.
    const packet = EpPacket.composeNotification(EpPacketNotification.PropertyRegionModified, compose([
      u32(node.id),
      instance.generation.data,
      u64(instance.cursor.revision + 1n),
      new Date(),
      u16(index),
      u64(BigInt(remote.getAge(index))),
      typedList(t.u32, [0]),
      counting([1, 1]),
    ]));
    const resynchronize = vi.spyOn(node.client, "resynchronize");
    server.send(packet);
    await waitFor(() => resynchronize.mock.calls.length > 0, "the resynchronization");
    expect(resynchronize.mock.calls[0][0].instanceId).toBe(remote.instanceId);
    expect(floats(remote.tokens!)).toEqual([0, 1, 2, 3, 4, 5]);
    // The copy is taken whole, and follows the node's regions again.
    await (resynchronize.mock.results[0].value as PromiseLike<unknown>);
    node.corpus.fillTokens(0, 1, 42);
    await waitFor(() => floats(remote.tokens!)[0] === 42, "the property after the refusal");
    expect(offsetsOf(remote.tokens!)).toEqual([[0, 2, 5, 6]]);
  });
});

describe("ragged arguments and results", () => {
  it("lease a ragged argument above the inline limit, read at the node with its offsets", async () => {
    const node = await startNode({ clientInline: 1024 });
    const remote = await node.attach();
    const argument = counting([3, 0, 50], Width);
    expect(await remote.total(argument)).toBe(sum(argument));
    const received = node.corpus.received[0] as RaggedTensor;
    expect(received).toBeInstanceOf(RaggedTensor);
    expect(received).not.toBe(argument);
    expect(offsetsOf(received)).toEqual([[0, 3, 3, 53]]);
    await waitFor(() => node.client.leases.ownedCount === 0, "the argument's release");
  });

  it("lease a ragged result, load it at the caller with its offsets and release it", async () => {
    const node = await startNode({ serverInline: 1024 });
    const remote = await node.attach();
    const result = await remote.make(5);
    expect(result).toBeInstanceOf(RaggedTensor);
    expect(offsetsOf(result)).toEqual([[0, 0, 10, 30, 30, 40]]);
    expect(floats(result)).toEqual(floats(counting([0, 10, 20, 0, 10], Width)));
    await waitFor(() => node.server().leases.ownedCount === 0, "the result's release");
    expect(node.client.leases.heldCount).toBe(0);
  });

  it("resolve a returned argument lease to the caller's own ragged value", async () => {
    const node = await startNode({ clientInline: 1024 });
    const remote = await node.attach();
    const argument = counting([30, 10], Width);
    const reads = countReads(node.server());
    const back = await remote.passBack(argument);
    expect(back).toBe(argument);
    expect(reads.reads).toBe(0);
    expect(node.client.leases.ownedCount).toBe(0);
  });

  it("count the offsets of returned leases and of heads against the peer's packet limit (sender rule 6)", async () => {
    // Each argument's 701 offsets (2804 bytes) fit the client's half packet of 4 KiB; the two
    // heads of the returned leases together do not.
    const node = await startNode({ clientInline: 1024, clientPacket: 8192 });
    const remote = await node.attach();
    const x = counting([1000, ...Array.from({ length: 699 }, () => 0)]);
    const y = counting([1000, ...Array.from({ length: 699 }, () => 0)]);
    const refused = await failure(remote.passPair(x, y));
    expect(refused.code).toBe(ExceptionCode.ParserLimitExceeded);
    expect(node.corpus.calls).toBe(1);

    // One of them is returned.
    const back = await remote.passBack(x);
    expect(back).toBe(x);

    // Heads an attach reply holds already (a relay's of values it does not hold) count the same.
    const applyHeads = (values: Array<{ value: unknown }>): void =>
      (node.server() as unknown as { applyHeads(values: Array<{ value: unknown }>): void }).applyHeads(values);
    expect(() => applyHeads([{ value: TensorHead.of(x) }])).not.toThrow();
    expect(() => applyHeads([{ value: TensorHead.of(x) }, { value: TensorHead.of(y) }])).toThrow(
      RemoteParserLimitException,
    );
  });

  it("refuses a message whose offsets alone pass sender rule 6, before anything is sent", async () => {
    // The node accepts 16 KiB in one value: 5000 offsets are 20 KiB, more than any lease can carry.
    const node = await startNode({ clientInline: 1024, serverAllocation: 16 * 1024 });
    const remote = await node.attach();
    const requests = watchRequests(node.client);
    const argument = counting(Array.from({ length: 5000 }, () => 1));
    const refused = await failure(remote.total(argument));
    expect(refused.code).toBe(ExceptionCode.ParserLimitExceeded);
    expect(node.corpus.calls).toBe(0);
    expect(requests).not.toContain(EpPacketRequest.InvokeFunction);
  });

  it("fails an attach whose ragged value the peer cannot take with ParserLimitExceeded", async () => {
    const node = await startNode({ clientAllocation: 4096 });
    // 2000 offsets are 8 KiB: above what the client takes in one value, and no head can carry them.
    node.corpus.tokens = counting(Array.from({ length: 2000 }, () => 1));
    const refused = await failure(node.attach());
    expect(refused).toMatchObject({ type: ErrorType.Exception, code: ExceptionCode.ParserLimitExceeded });
  });
});

describe("the journal of a ragged property", () => {
  const { PropertyModified, PropertyRegionModified } = ResourceJournalEntryKind;

  it("returns the whole ragged values and the regions of their values tensors, and the state", async () => {
    const node = await startNode();
    const remote = await node.attach();
    const instance = node.corpus.instance!;
    const tokens = node.property("tokens");
    const start = instance.cursor.revision;

    node.corpus.tokens = counting([2, 3]); // start + 1
    node.corpus.fillTokens(1, 2, 7); // start + 2
    node.corpus.tokens = counting([1, 2, 2]); // start + 3
    node.corpus.fillTokens(0, 1, 8); // start + 4

    const page = await remote.queryJournal({ memberIndex: tokens, kind: PropertyModified });
    expect(page.entries.map((entry) => [entry.cursor.revision - start, entry.kind])).toEqual([
      [1n, PropertyModified],
      [2n, PropertyRegionModified],
      [3n, PropertyModified],
      [4n, PropertyRegionModified],
    ]);
    const first = page.entries[0].value as RaggedTensor;
    expect(first).toBeInstanceOf(RaggedTensor);
    expect(offsetsOf(first)).toEqual([[0, 2, 5]]);
    expect(floats(first)).toEqual([0, 1, 2, 3, 4]);
    // A region of a ragged property is a region of its values tensor.
    const region = page.entries[1].value as TensorRegion;
    expect(region).toBeInstanceOf(TensorRegion);
    expect(region.offset).toEqual([1]);
    expect(floats(region.value)).toEqual([7, 7]);

    const state = async (through: bigint): Promise<RaggedTensor> => {
      const answer = await remote.queryJournal({ state: true, memberIndex: tokens, throughRevision: through });
      expect(answer.entries).toHaveLength(1);
      return answer.entries[0].value as RaggedTensor;
    };
    const second = await state(start + 2n);
    expect(offsetsOf(second)).toEqual([[0, 2, 5]]);
    expect(floats(second)).toEqual([0, 7, 7, 3, 4]);
    const last = await state(start + 4n);
    expect(offsetsOf(last)).toEqual([[0, 1, 3, 5]]);
    expect(floats(last)).toEqual([8, 1, 2, 3, 4]);
  });
});
