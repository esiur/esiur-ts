import { describe, it, expect, vi } from "vitest";
import { EpConnection } from "../../src/protocol/EpConnection.js";
import { EpServer } from "../../src/protocol/EpServer.js";
import { Warehouse } from "../../src/resource/Warehouse.js";
import { MemoryStore } from "../../src/stores/MemoryStore.js";
import { Resource } from "../../src/resource/Resource.js";
import { Export } from "../../src/resource/decorators.js";
import { QuantizedTensor } from "../../src/resource/QuantizedTensor.js";
import { t } from "../../src/data/descriptors.js";
import { u64 } from "../../src/data/widths.js";
import { Tensor } from "../../src/data/Tensor.js";
import { TruIdentifier } from "../../src/data/TruIdentifier.js";
import { TruTypeDef } from "../../src/data/Tru.js";
import { AsyncReply } from "../../src/core/AsyncReply.js";
import { EpPacketRequest } from "../../src/net/packets/EpPacketRequest.js";
import { ExceptionCode } from "../../src/core/ExceptionCode.js";
import { QUANTIZED_TENSOR_TYPEDEF_ID, wellKnownTypeDefById } from "../../src/data/wellKnown.js";
import { RemoteTypeDef } from "../../src/protocol/RemoteTypeDef.js";
import { TypeDefCacheEntry } from "../../src/protocol/TypeDefSync.js";
import { toIndexedMap } from "../../src/data/IndexedStructureCodec.js";
import type { TypedMap } from "../../src/data/descriptors.js";
import { TypeDefKind } from "../../src/data/types/ITypeDef.js";

// docs/tensor-quantized.md, "Well-known definitions": the definition is built in, answered from
// its fixed TypeDefInfo, left out of LinkTypeDefs, never fetched and never cached per domain.

const RESERVED_UNKNOWN = 0xffff_ffff_ffff_ff02n;

class Quantizer extends Resource {
  @Export(t.nullable(t.quantizedTensor)) accessor weights: QuantizedTensor | null = null;

  @Export(t.quantizedTensor, [t.quantizedTensor])
  echo(record: QuantizedTensor): QuantizedTensor {
    return record;
  }
}

const perChannel = (): QuantizedTensor =>
  new QuantizedTensor({
    Blocks: [1, 0],
    Scale: new Tensor(TruIdentifier.Float32, [2], new Float32Array([0.5, 0.25])),
    Values: new Tensor(TruIdentifier.Int8, [2, 3], new Int8Array([1, -2, 3, -4, 5, -6])),
  });

async function serve(): Promise<{ server: EpServer; id: number; warehouse: Warehouse }> {
  const wh = new Warehouse();
  await wh.put("sys", new MemoryStore());
  const resource = await wh.put("sys/quantizer", new Quantizer());
  await wh.open();
  const server = await EpServer.listen({ allowUnauthorized: true, port: 0, warehouse: wh });
  return { server, id: resource.instance!.id, warehouse: wh };
}

/** A cached remote definition with an id and a name, as an earlier connection left it. */
function cachedDefinition(id: bigint, name: string): RemoteTypeDef {
  const definition = new RemoteTypeDef();
  definition.hydrate(id, TypeDefKind.Resource, name, 0, undefined, undefined, [], [], [], [], { signature: 5n });
  return definition;
}

describe("well-known TypeDefs on a connection", () => {
  it("answers TypeDefById for QuantizedTensor with the fixed TypeDefInfo", async () => {
    const { server } = await serve();
    const client = await EpConnection.connect(`ws://127.0.0.1:${server.port}`);
    try {
      const answer = await client.sendRequest(EpPacketRequest.TypeDefById, u64(QUANTIZED_TENSOR_TYPEDEF_ID));
      expect(answer).toBeInstanceOf(Uint8Array);
      expect([...(answer as Uint8Array)]).toEqual([...wellKnownTypeDefById(QUANTIZED_TENSOR_TYPEDEF_ID)!.info.answer]);
    } finally {
      client.close();
      await server.close();
    }
  });

  it("answers TypeDefNotFound for a reserved id it has no definition for", async () => {
    const { server } = await serve();
    const client = await EpConnection.connect(`ws://127.0.0.1:${server.port}`);
    try {
      await expect(
        Promise.resolve(client.sendRequest(EpPacketRequest.TypeDefById, u64(RESERVED_UNKNOWN))),
      ).rejects.toMatchObject({ code: ExceptionCode.TypeDefNotFound });
    } finally {
      client.close();
      await server.close();
    }
  });

  it("leaves the well-known definition out of LinkTypeDefs", async () => {
    const { server } = await serve();
    const client = await EpConnection.connect(`ws://127.0.0.1:${server.port}`);
    try {
      const raw = (await client.sendRequest(EpPacketRequest.LinkTypeDefs, "sys/quantizer")) as unknown[];
      const defs = await client.fetchLinkedTypeDefs("sys/quantizer");
      expect(defs.map((d) => d.name)).toEqual(["Quantizer"]);
      expect(raw).toHaveLength(1);

      // The resource's own definition refers to the built-in one, resolved without a fetch.
      const echo = defs[0].template.functions.find((f) => f.name === "echo")!;
      expect(echo.returnType).toBeInstanceOf(TruTypeDef);
      expect((echo.returnType as TruTypeDef).typeDef).toBe(wellKnownTypeDefById(QUANTIZED_TENSOR_TYPEDEF_ID));
    } finally {
      client.close();
      await server.close();
    }
  });

  it("sends and receives a QuantizedTensor from a client without a warehouse, never fetching it", async () => {
    const { server, id } = await serve();
    const client = await EpConnection.connect(`ws://127.0.0.1:${server.port}`);
    const requests: EpPacketRequest[] = [];
    const send = client.sendRequest.bind(client);
    client.sendRequest = ((action: EpPacketRequest, ...args: unknown[]) => {
      requests.push(action);
      return send(action, ...args);
    }) as EpConnection["sendRequest"];
    try {
      expect(client.warehouse).toBeFalsy();
      const echoed = (await client.invoke(id, 0, perChannel())) as QuantizedTensor;
      expect(echoed).toBeInstanceOf(QuantizedTensor);
      expect(echoed.Blocks).toEqual([1, 0]);
      expect(Array.from((echoed.Values as Tensor).data as Int8Array)).toEqual([1, -2, 3, -4, 5, -6]);
      expect(Array.from(echoed.dequantize().data as Float32Array)).toEqual([0.5, -1, 1.5, -1, 1.25, -1.5]);
      expect(requests).not.toContain(EpPacketRequest.TypeDefById);
    } finally {
      client.close();
      await server.close();
    }
  });

  it("never fetches, parses or caches a definition for an id in the range", async () => {
    const warehouse = new Warehouse();
    const connection = new EpConnection();
    connection.warehouse = warehouse;
    const answer = wellKnownTypeDefById(QUANTIZED_TENSOR_TYPEDEF_ID)!.info.answer;
    const sent: EpPacketRequest[] = [];
    connection.sendRequest = ((action: EpPacketRequest) => {
      sent.push(action);
      return AsyncReply.fromResult(action === EpPacketRequest.LinkTypeDefs ? [answer] : answer);
    }) as EpConnection["sendRequest"];

    await expect(Promise.resolve(connection.fetchTypeDefById(QUANTIZED_TENSOR_TYPEDEF_ID))).rejects.toThrow(
      "TypeDef 18446744073709551361 is well-known and is never taken from a peer.",
    );
    expect(sent).toEqual([]);

    // A peer that answers a resource's definition with the well-known one gets nothing taken from it.
    await expect(Promise.resolve(connection.fetchTypeDefByResourceId(3))).rejects.toThrow(
      "TypeDef 18446744073709551361 is well-known and is never taken from a peer.",
    );
    // LinkTypeDefs leaves it out.
    expect(await connection.fetchLinkedTypeDefs("sys/x")).toEqual([]);
    expect(warehouse.getCachedRemoteTypeDefs((connection as unknown as { domain: string }).domain)).toEqual([]);
  });

  it("drops a SyncTypeDefs move or update to or from the range, and an update whose bytes carry another id, unparsed", async () => {
    // Bytes of an ordinary definition under its own id, as a conforming node sends an update.
    const { server, warehouse: nodeWarehouse } = await serve();
    const probe = await EpConnection.connect(`ws://127.0.0.1:${server.port}`);
    const quantizerId = nodeWarehouse.getLocalTypeDefByType(Quantizer).id;
    let ordinary: Uint8Array;
    try {
      ordinary = (await probe.sendRequest(EpPacketRequest.TypeDefById, u64(quantizerId))) as Uint8Array;
    } finally {
      probe.close();
      await server.close();
    }
    const wellKnown = wellKnownTypeDefById(QUANTIZED_TENSOR_TYPEDEF_ID)!.info.answer;

    const warehouse = new Warehouse();
    const connection = new EpConnection();
    connection.warehouse = warehouse;
    (connection as unknown as { domain: string }).domain = "stub";
    for (const [id, name] of [
      [5n, "MovedIn"],
      [6n, "UpdatedIn"],
      [7n, "UpdatedWithWellKnownBytes"],
      [8n, "UpdatedWithOtherId"],
      [9n, "Quantizer"],
      [RESERVED_UNKNOWN, "Reserved"],
    ] as const)
      warehouse.cacheRemoteTypeDef("stub", cachedDefinition(id, name));
    const updatedWithWellKnownBytes = warehouse.getCachedRemoteTypeDefs("stub").find((d) => d.id === 7n)!;

    const sentIds: bigint[] = [];
    const entry = (...fields: unknown[]) => new Map(fields.map((value, index) => [index, value]));
    connection.sendRequest = ((action: EpPacketRequest, entries: TypedMap[]) => {
      expect(action).toBe(EpPacketRequest.SyncTypeDefs);
      for (const cached of entries) {
        const id = cached.entries.find(([key]) => key === 0)![1];
        sentIds.push(typeof id === "bigint" ? id : (id as { value: bigint }).value);
      }
      return AsyncReply.fromResult(
        new Map<number, unknown>([
          [0, [entry(5n, QUANTIZED_TENSOR_TYPEDEF_ID), entry(RESERVED_UNKNOWN, 20n)]],
          [1, []],
          [
            2,
            [
              entry(6n, QUANTIZED_TENSOR_TYPEDEF_ID, wellKnown),
              // A non-conforming node: an ordinary new id, the well-known definition inside.
              entry(7n, 11n, wellKnown),
              // The bytes are a definition under an id other than the new one.
              entry(8n, 12n, ordinary),
              entry(9n, quantizerId, ordinary),
            ],
          ],
        ]),
      );
    }) as unknown as EpConnection["sendRequest"];

    const parse = vi.spyOn(RemoteTypeDef, "parseAsyncInto");
    try {
      await (connection as unknown as { syncTypeDefCache(): Promise<void> }).syncTypeDefCache();
      // A cached id in the range is never sent for validation.
      expect(sentIds.sort()).toEqual([5n, 6n, 7n, 8n, 9n]);
      // Only the conforming update is parsed.
      expect(parse).toHaveBeenCalledTimes(1);
      expect(parse.mock.calls[0][1]).toBe(ordinary);
    } finally {
      parse.mockRestore();
    }

    const remaining = warehouse.getCachedRemoteTypeDefs("stub");
    // The definition under a range id was not sent, so the answer does not touch it; it is never
    // put in this connection's map.
    expect(remaining.map((d) => [d.id, d.name])).toEqual([
      [quantizerId, "Quantizer"],
      [RESERVED_UNKNOWN, "Reserved"],
    ]);
    expect(updatedWithWellKnownBytes.id).toBe(7n);
    expect(updatedWithWellKnownBytes.name).toBe("UpdatedWithWellKnownBytes");
    const ids = [...(connection as unknown as { cachedTypeDefs: Map<bigint, RemoteTypeDef> }).cachedTypeDefs.keys()];
    expect(ids).toEqual([quantizerId]);
  });

  it("answers a SyncTypeDefs entry with an id in the range as removed, whatever its name", async () => {
    const { server, warehouse } = await serve();
    const client = await EpConnection.connect(`ws://127.0.0.1:${server.port}`);
    try {
      const served = warehouse.getLocalTypeDefByType(Quantizer);
      const request = (id: bigint) => {
        const cached = new TypeDefCacheEntry();
        cached.id = id;
        cached.name = "Quantizer";
        cached.kind = TypeDefKind.Resource;
        cached.signature = 5n;
        return toIndexedMap(cached);
      };
      const reply = (await client.sendRequest(EpPacketRequest.SyncTypeDefs, [
        request(QUANTIZED_TENSOR_TYPEDEF_ID),
        request(RESERVED_UNKNOWN),
        request(served.id + 100n),
      ])) as Map<number, unknown[]>;
      const asIds = (values: unknown[] | undefined) => (values ?? []).map((value) => BigInt(value as bigint));
      expect(asIds(reply.get(1))).toEqual([QUANTIZED_TENSOR_TYPEDEF_ID, RESERVED_UNKNOWN]);
      // The same name under an ordinary id is validated: its signature differs, so it is updated.
      expect((reply.get(2) ?? []).map((update) => BigInt((update as Map<number, unknown>).get(0) as bigint))).toEqual([
        served.id + 100n,
      ]);
      expect(reply.get(0) ?? []).toEqual([]);
    } finally {
      client.close();
      await server.close();
    }
  });
});
