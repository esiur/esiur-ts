import { describe, it, expect } from "vitest";
import { compose, parse, parseAsync } from "../../src/data/Codec.js";
import * as DC from "../../src/data/DC.js";
import { t, typedList } from "../../src/data/descriptors.js";
import { ParserLimitException, RemoteParserLimitException } from "../../src/data/ParserGuard.js";
import { Tensor } from "../../src/data/Tensor.js";
import { Warehouse } from "../../src/resource/Warehouse.js";

const bytes = (h: string) => DC.fromHex(h, null);

/**
 * docs/tensor-type.md, "Limits". A tensor is bounded by its byte size
 * (MaximumAllocationSize) and by the packet that carries it
 * (MaximumPacketSize). It is one object, so MaximumCollectionItems does not
 * apply to it, while a float list still counts its elements.
 */

function warehouseWith(limits: {
  maximumAllocationSize?: number;
  maximumCollectionItems?: number;
  maximumPacketSize?: number;
}): Warehouse {
  const warehouse = new Warehouse();
  Object.assign(warehouse.configuration.parser, limits);
  return warehouse;
}

describe("tensor parse limits", () => {
  it("bounds the byte size by the allocation limit", async () => {
    const warehouse = warehouseWith({ maximumAllocationSize: 16 });
    const fits = compose(new Tensor(t.f32, [2, 2], new Float32Array(4))); // 16 bytes
    const tooLarge = compose(new Tensor(t.f32, [5], new Float32Array(5))); // 20 bytes

    expect((parse(fits, 0, warehouse) as Tensor).shape).toEqual([2, 2]);
    expect(() => parse(tooLarge, 0, warehouse)).toThrow(ParserLimitException);
    await expect(parseAsync(tooLarge, 0, warehouse, undefined, null)).rejects.toThrow(
      ParserLimitException,
    );
  });

  it("counts bytes, not elements", () => {
    const warehouse = warehouseWith({ maximumAllocationSize: 16 });
    expect(() => parse(compose(new Tensor(t.u8, [16], new Uint8Array(16))), 0, warehouse)).not.toThrow();
    expect(() => parse(compose(new Tensor(t.f64, [3], new Float64Array(3))), 0, warehouse)).toThrow(
      ParserLimitException,
    );
  });

  it("checks the limit from the shape, before looking at the content", () => {
    const warehouse = new Warehouse(); // default 4 MiB allocation limit
    // Tensor<Float64> with eight sizes of 2^31-1 and no content at all is a head where a value
    // is expected: a parse error before any allocation, not a limit error
    // (docs/tensor-arguments.md, "Where a head is valid").
    const hostile = bytes("8823" + "490d08" + "ffffff7f".repeat(8));
    expect(() => parse(hostile, 0, warehouse)).toThrow(/none follow the descriptor/);
    expect(() => parse(hostile, 0, warehouse)).not.toThrow(ParserLimitException);
    // One million Float32 elements declared, four bytes sent.
    const lying = bytes("880b" + "490a0140420f00" + "0000803f");
    expect(() => parse(lying, 0, warehouseWith({ maximumAllocationSize: 1024 }))).toThrow(
      ParserLimitException,
    );
  });

  it("still rejects a hostile shape when no limit is configured", () => {
    expect(() => parse(bytes("8823" + "490d08" + "ffffff7f".repeat(8)))).toThrow(/none follow the descriptor/);
    expect(() => parse(bytes("8813" + "490304" + "00000100".repeat(4)))).toThrow(/none follow the descriptor/);
  });

  it("is not counted against the collection-items limit", async () => {
    const warehouse = warehouseWith({ maximumCollectionItems: 2 });
    const tensor = compose(new Tensor(t.f32, [10, 10], new Float32Array(100)));
    expect((parse(tensor, 0, warehouse) as Tensor).data.length).toBe(100);
    expect(((await parseAsync(tensor, 0, warehouse, undefined, null)).value as Tensor).data.length).toBe(100);

    // The same hundred numbers as a list are a hundred items.
    const list = compose(typedList(t.f32, new Float32Array(100)));
    expect(() => parse(list, 0, warehouse)).toThrow(ParserLimitException);
  });

  it("counts a list of tensors by its tensors, not by their elements", () => {
    const warehouse = warehouseWith({ maximumCollectionItems: 2 });
    const tensor = () => new Tensor(t.f32, [50], new Float32Array(50));
    expect(parse(compose(typedList(t.tensor(t.f32), [tensor(), tensor()])), 0, warehouse)).toHaveLength(2);
    expect(() =>
      parse(compose(typedList(t.tensor(t.f32), [tensor(), tensor(), tensor()])), 0, warehouse),
    ).toThrow(ParserLimitException);
  });

  it("is bounded by the packet size like every other TDU", () => {
    const warehouse = warehouseWith({ maximumPacketSize: 32 });
    expect(() => parse(compose(new Tensor(t.u8, [16], new Uint8Array(16))), 0, warehouse)).not.toThrow();
    expect(() => parse(compose(new Tensor(t.u8, [64], new Uint8Array(64))), 0, warehouse)).toThrow(
      ParserLimitException,
    );
  });
});

describe("tensor compose limits", () => {
  const peer = (session: {
    remoteMaximumAllocationSize?: number;
    remoteMaximumCollectionItems?: number;
    remoteMaximumPacketSize?: number;
  }) => ({ session });

  it("raises RemoteParserLimitException before sending a tensor the peer would refuse", () => {
    const connection = peer({ remoteMaximumAllocationSize: 16 });
    expect(() => compose(new Tensor(t.f32, [4], new Float32Array(4)), null, connection)).not.toThrow();
    expect(() => compose(new Tensor(t.f32, [5], new Float32Array(5)), null, connection)).toThrow(
      RemoteParserLimitException,
    );
    expect(() => compose(new Tensor(t.f64, [3], new Float64Array(3)), null, connection)).toThrow(
      RemoteParserLimitException,
    );
  });

  it("applies the peer's allocation limit to a tensor inside another value", () => {
    const connection = peer({ remoteMaximumAllocationSize: 16 });
    const large = new Tensor(t.f32, [5], new Float32Array(5));
    expect(() => compose([large], null, connection)).toThrow(RemoteParserLimitException);
    expect(() => compose(typedList(t.tensor(t.f32), [large]), null, connection)).toThrow(
      RemoteParserLimitException,
    );
  });

  it("does not count a tensor against the peer's collection-items limit", () => {
    const connection = peer({ remoteMaximumCollectionItems: 2 });
    expect(() => compose(new Tensor(t.f32, [100], new Float32Array(100)), null, connection)).not.toThrow();
    expect(() => compose(typedList(t.f32, new Float32Array(100)), null, connection)).toThrow(
      RemoteParserLimitException,
    );
  });

  it("applies the peer's packet-size limit to the composed value", () => {
    const connection = peer({ remoteMaximumPacketSize: 32 });
    expect(() => compose(new Tensor(t.u8, [16], new Uint8Array(16)), null, connection)).not.toThrow();
    expect(() => compose(new Tensor(t.u8, [64], new Uint8Array(64)), null, connection)).toThrow(
      RemoteParserLimitException,
    );
  });
});
