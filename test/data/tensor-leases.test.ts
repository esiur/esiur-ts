import { describe, expect, it } from "vitest";
import { AsyncException } from "../../src/core/AsyncException.js";
import { AsyncReply } from "../../src/core/AsyncReply.js";
import { ErrorType } from "../../src/core/ErrorType.js";
import { ExceptionCode } from "../../src/core/ExceptionCode.js";
import { compose, parse } from "../../src/data/Codec.js";
import * as DC from "../../src/data/DC.js";
import { t, typedList, typedMap, typedTuple } from "../../src/data/descriptors.js";
import { LeaseRef } from "../../src/data/LeaseRef.js";
import {
  CallValueError,
  LeaseErrors,
  callTargetCount,
  chooseLeases,
  composeCallRequest,
  composeLeaseEnded,
  composeLeaseRegionRequest,
  composeLeasedReply,
  isLeasedAnswerable,
  leaseParity,
  parityOf,
  readCallRequest,
  readLeaseEnded,
  readLeaseRegionRequest,
  readLeasedReply,
  readRegionReply,
} from "../../src/data/Leases.js";
import { Tensor } from "../../src/data/Tensor.js";
import { TensorChunks } from "../../src/data/TensorChunks.js";
import { TensorHead } from "../../src/data/TensorHead.js";
import { TruIdentifier } from "../../src/data/TruIdentifier.js";
import { u16, u32 } from "../../src/data/widths.js";
import { EpPacket } from "../../src/net/packets/EpPacket.js";
import { EpPacketNotification } from "../../src/net/packets/EpPacketNotification.js";
import { EpPacketReply } from "../../src/net/packets/EpPacketReply.js";
import { EpPacketRequest } from "../../src/net/packets/EpPacketRequest.js";
import { EpConnection } from "../../src/protocol/EpConnection.js";
import { Export } from "../../src/resource/decorators.js";
import { Record } from "../../src/resource/records.js";
import { Warehouse } from "../../src/resource/Warehouse.js";

/** Tensors above the limits as arguments and return values (docs/tensor-arguments.md), layer 1: codes and codecs. */

const hex = (data: Uint8Array): string => DC.toHex(data);
const bytes = (text: string): Uint8Array => DC.fromHex(text, null);

const head = (element: TruIdentifier, shape: number[]): TensorHead => new TensorHead(element, shape);
const lease = (id: number, shape = [2048, 1024], element = TruIdentifier.Float32): LeaseRef =>
  new LeaseRef(id, head(element, shape));
const sixFloats = (): Tensor => new Tensor(TruIdentifier.Float32, [2, 3], new Float32Array([0.5, 0.25, 1, 2, 3, 4]));

const HEAD_2X3 = "880b490a020200000003000000";
const TARGET = [u32(7), u16(0)];

/** The value of an InvokeFunction: ResourceId 7, Index 0, then `args` and `leases` as hex TDUs. */
const invokeValue = (args: string, leases: string): Uint8Array => {
  const content = "0807" + "0800" + args + leases;
  return bytes("4a" + (content.length / 2).toString(16).padStart(2, "0") + content);
};

class Layer extends Record {
  @Export(t.tensor(t.f32, [2048, 1024])) accessor weights: unknown = null;
  @Export(t.tensor(t.f32, [2])) accessor bias: unknown = null;
  @Export(t.string) accessor label: unknown = null;
}

describe("lease codes", () => {
  it("are those of the document", () => {
    expect(EpPacketRequest.GetLeaseRegion).toBe(0x7);
    expect(EpPacketReply.Leased).toBe(0x3);
    expect(EpPacketNotification.LeaseEnded).toBe(0xc);
    expect(ExceptionCode.LeaseNotFound).toBe(48);
    expect(ExceptionCode.TransferFailed).toBe(49);
  });

  it("frame as packets", () => {
    expect(hex(EpPacket.composeRequest(EpPacketRequest.GetLeaseRegion, 9))).toBe("4709000000");
    expect(hex(EpPacket.composeReply(EpPacketReply.Leased, 5))).toBe("8305000000");
    expect(hex(EpPacket.composeNotification(EpPacketNotification.LeaseEnded))).toBe("0c");
  });

  it("name the requests a Leased reply answers and the items before Arguments", () => {
    expect(callTargetCount(EpPacketRequest.InvokeFunction)).toBe(2);
    expect(callTargetCount(EpPacketRequest.StaticCall)).toBe(2);
    expect(callTargetCount(EpPacketRequest.ProcedureCall)).toBe(1);
    expect(() => callTargetCount(EpPacketRequest.GetLeaseRegion)).toThrow();
    for (const request of [
      EpPacketRequest.InvokeFunction,
      EpPacketRequest.StaticCall,
      EpPacketRequest.ProcedureCall,
      EpPacketRequest.IndirectCall,
    ])
      expect(isLeasedAnswerable(request)).toBe(true);
    expect(isLeasedAnswerable(EpPacketRequest.GetPropertyRegion)).toBe(false);
    expect(isLeasedAnswerable(EpPacketRequest.GetLeaseRegion)).toBe(false);
  });
});

describe("lease ids", () => {
  it("say whose they are by their low bit", () => {
    expect(leaseParity(true)).toBe(0);
    expect(leaseParity(false)).toBe(1);
    expect(parityOf(2)).toBe(0);
    expect(parityOf(1)).toBe(1);
    expect(parityOf(0xffffffff)).toBe(1);
  });

  it("are non-zero UInt32s", () => {
    expect(() => new LeaseRef(0, head(TruIdentifier.Float32, [2]))).toThrow(RangeError);
    expect(() => new LeaseRef(2 ** 32, head(TruIdentifier.Float32, [2]))).toThrow(RangeError);
    expect(() => new LeaseRef(1.5, head(TruIdentifier.Float32, [2]))).toThrow(RangeError);
    expect(String(lease(2))).toBe("Lease 2: Tensor<Float32>[2048,1024]");
  });
});

describe("composing a call request", () => {
  it("writes Leases as Null when there is no head, and the ids in byte order otherwise", () => {
    expect(hex(composeCallRequest(TARGET, ["x"]).value)).toMatch(/00$/);
    const composed = composeCallRequest(TARGET, [lease(4), sixFloats(), lease(2, [3])]);
    expect(composed.leases).toEqual([4, 2]);
    expect(hex(composed.value).endsWith("8804480804" + "02")).toBe(true);
  });

  it("composes a JS Map as TypedMap<UInt8, Dynamic>, the bytes of typedMap(t.u8, t.dynamic, ...)", () => {
    const args = new Map<number, unknown>([
      [0, "adam"],
      [2, sixFloats()],
    ]);
    const composed = hex(composeCallRequest(TARGET, args).value);
    const expected = hex(compose([...TARGET, typedMap(t.u8, t.dynamic, args), null]));
    expect(composed).toBe(expected);
    expect(() => composeCallRequest(TARGET, new Map([[256, 1]]))).toThrow(RangeError);
    expect(() => composeCallRequest(TARGET, new Map([[-1, 1]]))).toThrow(RangeError);
  });

  it("composes the list form as a plain list followed by Null", () => {
    const args = ["x", sixFloats()];
    expect(hex(composeCallRequest(TARGET, args).value)).toBe(hex(compose([...TARGET, args, null])));
  });

  it("writes a head in full, never as a continuation or TypeOfTarget, and breaks a continuation run", () => {
    // Two equal tensors: the second continues the first. A head of the same shape between them breaks the run.
    const plain = hex(composeCallRequest(TARGET, [sixFloats(), sixFloats()]).value);
    expect(plain).toContain("c818");
    const broken = hex(composeCallRequest(TARGET, [sixFloats(), lease(2, [2, 3]), sixFloats()]).value);
    expect(broken).not.toContain("c818");
    expect(broken).toContain(HEAD_2X3);
    expect(broken.split("8823490a020200000003000000").length - 1).toBe(2);

    // A record field declared with every size fixed: the head is complete, the inline bias TypeOfTarget.
    const warehouse = new Warehouse();
    const layer = new Layer();
    layer.weights = lease(2);
    layer.bias = new Tensor(TruIdentifier.Float32, [2], new Float32Array([1, 2]));
    layer.label = "dense";
    const composed = hex(composeCallRequest(TARGET, [layer], { warehouse }).value);
    expect(composed).toContain("880b490a02" + "0008000000040000");
    expect(composed).toContain("c908" + "0000803f00000040");

    // A tuple element declared with every size fixed.
    const tuple = typedTuple([t.tensor(t.f32, [2048, 1024]), t.string], [lease(2), "q"]);
    expect(hex(composeCallRequest(TARGET, [tuple]).value)).toContain("880b490a02" + "0008000000040000" + "4901" + "71");
  });

  it("refuses a lease where no head may be", () => {
    expect(() => compose(lease(2))).toThrow(/composed only as an argument of a call or as the value of a Leased reply/);
    expect(() => composeCallRequest(TARGET, [[lease(2)]])).toThrow();
    expect(() => composeCallRequest(TARGET, [new Map([[1, lease(2)]])])).toThrow();
    const warehouse = new Warehouse();
    const layer = new Layer();
    layer.weights = lease(2);
    expect(() => composeCallRequest(TARGET, [[layer]], { warehouse })).toThrow();
    // A head that is no lease is not composed in a call.
    expect(() => composeCallRequest(TARGET, [head(TruIdentifier.Float32, [2, 3])])).toThrow();
  });

  it("refuses a lease inside a TypedMap argument, whose identifier lies between Tuple2 and Tuple3", () => {
    const map = typedMap(t.u8, t.dynamic, new Map<number, unknown>([[0, lease(2)]]));
    expect(() => composeCallRequest(TARGET, [map])).toThrow(/cannot be inside anything else/);
  });

  it("refuses an own id named twice, and accepts a returned id twice", () => {
    expect(() => composeCallRequest(TARGET, [lease(2), lease(2)], { senderParity: 0 })).toThrow(
      LeaseErrors.leaseRepeated(2),
    );
    expect(composeCallRequest(TARGET, [lease(1), lease(1)], { senderParity: 0 }).leases).toEqual([1, 1]);
  });
});

describe("composing a Leased reply", () => {
  it("holds at least one head", () => {
    expect(() => composeLeasedReply(sixFloats())).toThrow(LeaseErrors.noHead);
    const composed = composeLeasedReply(lease(1, [4096, 1024]));
    expect(hex(composed.value)).toBe("4a12" + "880b490a02" + "0010000000040000" + "8803480801");
    expect(composed.leases).toEqual([1]);
  });
});

describe("reading a call request", () => {
  const read = (value: Uint8Array, senderParity: 0 | 1 = 0, warehouse: Warehouse | null = null) =>
    readCallRequest(value, 0, 2, { senderParity, warehouse });

  it("pairs each head with its id in byte order", async () => {
    const value = composeCallRequest(TARGET, ["x", lease(2), sixFloats(), lease(4, [8], TruIdentifier.Int8)]).value;
    const call = await read(value);
    expect(call.form).toBe("list");
    expect(call.target.map(Number)).toEqual([7, 0]);
    const args = call.arguments as unknown[];
    expect(args[0]).toBe("x");
    expect(args[2]).toBeInstanceOf(Tensor);
    expect(call.leases.map((l) => [l.leaseId, l.position.argument, l.position.member, l.returned])).toEqual([
      [2, 1, null, false],
      [4, 3, null, false],
    ]);
    expect(args[1]).toBe(call.leases[0]);
    expect(String(call.leases[1].head)).toBe("Tensor<Int8>[8]");
  });

  it("reads a tuple element that continues the type of the one before it, and never takes one for a head", async () => {
    // Tuple3<Tensor<Float32>, Tensor<Float32>, Tensor<Float32>>: a tensor in full, one that
    // continues its type, and a head. The TDU rules allow a continuation in a tuple as in a
    // list, though no composer writes one.
    const full = hex(compose(sixFloats()));
    const content = full.slice("8823490a020200000003000000".length);
    const tuple = "58" + "490aff".repeat(3) + full + "c818" + content + HEAD_2X3;
    const tdu = "88" + (tuple.length / 2).toString(16).padStart(2, "0") + tuple;
    const args = "4a" + (tdu.length / 2).toString(16).padStart(2, "0") + tdu;
    const call = await read(invokeValue(args, "8803480802"));
    const [read0, read1, read2] = (call.arguments as unknown[][])[0];
    expect(Array.from((read0 as Tensor).data as Float32Array)).toEqual([0.5, 0.25, 1, 2, 3, 4]);
    expect(Array.from((read1 as Tensor).data as Float32Array)).toEqual([0.5, 0.25, 1, 2, 3, 4]);
    expect(String((read1 as Tensor).shape)).toBe("2,3");
    expect(read2).toBe(call.leases[0]);
    expect(call.leases[0].position).toEqual({ argument: 0, member: 2 });

    // Outside a call, the same tuple without the head reads both tensors.
    const plain = "58" + "490aff".repeat(3) + full + "c818" + content + "c818" + content;
    const values = parse(bytes("88" + (plain.length / 2).toString(16).padStart(2, "0") + plain)) as Tensor[];
    expect(values.map((value) => value.shape.join("x"))).toEqual(["2x3", "2x3", "2x3"]);

    // A continuation of the first element has nothing to continue.
    const first = "50" + "490aff".repeat(2) + "c818" + content + full;
    expect(() => parse(bytes("88" + (first.length / 2).toString(16).padStart(2, "0") + first))).toThrow();
  });

  it("reads the map form by argument index", async () => {
    const value = composeCallRequest(TARGET, new Map<number, unknown>([[0, "a"], [3, lease(2)]])).value;
    const call = await read(value);
    expect(call.form).toBe("map");
    const args = call.arguments as Map<number, unknown>;
    expect([...args.keys()]).toEqual([0, 3]);
    expect(args.get(0)).toBe("a");
    expect(call.leases[0].position).toEqual({ argument: 3, member: null });
  });

  it("marks an id of the receiver's parity as a return to owner, which may repeat", async () => {
    const value = composeCallRequest(TARGET, [lease(1), lease(1), lease(2)]).value;
    const call = await read(value, 0);
    expect(call.leases.map((l) => [l.leaseId, l.returned])).toEqual([
      [1, true],
      [1, true],
      [2, false],
    ]);
    // From the side that accepted the connection the roles turn.
    const accepted = await read(composeCallRequest(TARGET, [lease(2), lease(2)]).value, 1);
    expect(accepted.leases.every((l) => l.returned)).toBe(true);
    await expect(read(composeCallRequest(TARGET, [lease(1), lease(1)]).value, 1)).rejects.toThrow(
      LeaseErrors.leaseRepeated(1),
    );
  });

  it("reads a head as a record field or a tuple element of an argument", async () => {
    const warehouse = new Warehouse();
    const layer = new Layer();
    layer.weights = lease(2);
    layer.bias = new Tensor(TruIdentifier.Float32, [2], new Float32Array([1, 2]));
    layer.label = "dense";
    const tuple = typedTuple([t.string, t.tensor(t.f32)], ["q", lease(4, [3])]);
    const call = await read(composeCallRequest(TARGET, [layer, tuple], { warehouse }).value, 0, warehouse);
    const [record, elements] = call.arguments as [Layer, unknown[]];
    expect(record).toBeInstanceOf(Layer);
    expect(record.weights).toBe(call.leases[0]);
    expect(record.bias).toBeInstanceOf(Tensor);
    expect(elements[0]).toBe("q");
    expect(elements[1]).toBe(call.leases[1]);
    expect(call.leases.map((l) => l.position)).toEqual([
      { argument: 0, member: 0 },
      { argument: 1, member: 1 },
    ]);
  });

  it("refuses what breaks a rule of Leases or Arguments, with the document's message", async () => {
    const cases: Array<[Uint8Array, string]> = [
      [invokeValue("4a0d" + HEAD_2X3, "00"), LeaseErrors.leasesNull(1)],
      [invokeValue("4a0d" + HEAD_2X3, "8804480802" + "04"), LeaseErrors.leasesCount(2, 1)],
      [invokeValue("4a1a" + HEAD_2X3 + HEAD_2X3, "8803480802"), LeaseErrors.leasesCount(1, 2)],
      [invokeValue("4a03" + "490178", "88024808"), LeaseErrors.leasesEmpty],
      [invokeValue("4a0d" + HEAD_2X3, "8803480800"), LeaseErrors.leaseZero],
      [invokeValue("4a1a" + HEAD_2X3 + HEAD_2X3, "880448080202"), LeaseErrors.leaseRepeated(2)],
      [invokeValue("4a0d" + HEAD_2X3, "4a020802"), LeaseErrors.leasesType],
      [invokeValue(HEAD_2X3, "8803480802"), LeaseErrors.arguments],
      [invokeValue("4901" + "78", "00"), LeaseErrors.arguments],
    ];
    for (const [value, message] of cases) {
      const error = await read(value).then(
        () => null,
        (e: unknown) => e,
      );
      expect(error).toBeInstanceOf(CallValueError);
      expect((error as Error).message).toBe(message);
    }
    await expect(read(bytes("4a06" + "0807" + "0800" + "4a00"))).rejects.toThrow(LeaseErrors.callItems(3, 4));
    await expect(read(bytes("0807"))).rejects.toThrow(LeaseErrors.notAList);
  });

  it("refuses a head deeper than a member, as the general parser does", async () => {
    // A head in a list inside an argument: the content-length error, not a parser-limit one.
    const value = invokeValue("4a0f" + "4a0d" + HEAD_2X3, "8803480802");
    await expect(read(value)).rejects.toThrow(/requires 24 content bytes; none follow the descriptor/);
  });

  it("ignores items after Leases", async () => {
    const content = "0807" + "0800" + "4a00" + "00" + "0801";
    const call = await read(bytes("4a" + (content.length / 2).toString(16).padStart(2, "0") + content));
    expect(call.arguments).toEqual([]);
    expect(call.leases).toEqual([]);
  });
});

describe("reading a Leased reply", () => {
  it("reads its value and leases", async () => {
    const composed = composeLeasedReply(lease(1, [4096, 1024]));
    const reply = await readLeasedReply(composed.value, 0, { senderParity: 1 });
    expect(reply.value).toBe(reply.leases[0]);
    expect(reply.leases[0].leaseId).toBe(1);
    expect(reply.leases[0].returned).toBe(false);
    expect(reply.leases[0].position).toEqual({ argument: null, member: null });
  });

  it("refuses a value without a head", async () => {
    const value = compose([sixFloats(), null]);
    await expect(readLeasedReply(value, 0, { senderParity: 1 })).rejects.toThrow(LeaseErrors.noHead);
  });
});

describe("which tensors are leased", () => {
  const limits = (maximumAllocationSize: number, maximumPacketSize: number, inlineTensorLimit = 0, alreadyInline = 0) => ({
    maximumAllocationSize,
    maximumPacketSize,
    inlineTensorLimit,
    alreadyInline,
  });

  it("follows rules 1 to 3", () => {
    expect(chooseLeases([8 << 20, 24], limits(4 << 20, 8 << 20))).toEqual([true, false]);
    expect(chooseLeases([24, 1001, 1000], limits(0, 0, 1000))).toEqual([false, true, false]);
    expect(chooseLeases([300, 400, 200], limits(0, 1000))).toEqual([false, true, false]);
    expect(chooseLeases([250, 260, 260], limits(0, 1000))).toEqual([false, true, true]);
    expect(chooseLeases([300, 300, 300], limits(0, 1000))).toEqual([true, true, false]);
    expect(chooseLeases([100], limits(0, 1000, 0, 450))).toEqual([true]);
    expect(chooseLeases([0, 5], limits(0, 0, 1))).toEqual([false, true]);
    expect(chooseLeases([2 ** 31], limits(0, 0))).toEqual([false]);
    expect(chooseLeases([], limits(1, 1))).toEqual([]);
  });
});

describe("GetLeaseRegion", () => {
  it("composes [LeaseId, Offset, Size] with Size as a continuation", async () => {
    const value = composeLeaseRegionRequest(1, [0, 0], [2, 3]);
    expect(hex(value)).toBe("4a0c" + "0801" + "880448080000" + "c8020203");
    expect(await readLeaseRegionRequest(value, 0)).toEqual({ leaseId: 1, offset: [0, 0], size: [2, 3] });
    expect(await readLeaseRegionRequest(composeLeaseRegionRequest(0x80000001, [], []), 0)).toEqual({
      leaseId: 0x80000001,
      offset: [],
      size: [],
    });
    expect(() => composeLeaseRegionRequest(-1, [0], [1])).toThrow(RangeError);
  });

  it("refuses a request that is not [LeaseId, Offset, Size]", async () => {
    await expect(readLeaseRegionRequest(compose([u32(1)]), 0)).rejects.toThrow(CallValueError);
    await expect(readLeaseRegionRequest(compose(["one", typedList(t.u32, [0]), typedList(t.u32, [1])]), 0)).rejects.toThrow(
      CallValueError,
    );
    await expect(readLeaseRegionRequest(compose([u32(1), "x", typedList(t.u32, [1])]), 0)).rejects.toThrow(CallValueError);
  });

  it("is answered like GetPropertyRegion, at age 0", () => {
    const region = sixFloats();
    const answered = readRegionReply(parse(compose([0, region])));
    expect(answered.age).toBe(0n);
    expect(answered.value.shape).toEqual([2, 3]);
    expect(() => readRegionReply(parse(compose([0, "x"])))).toThrow(CallValueError);
  });

  it("states a region that does not fit the lease", () => {
    expect(LeaseErrors.leaseRegion(1, head(TruIdentifier.Float32, [2, 3]), [1, 0], [1, 4])).toBe(
      "Lease 1 is Tensor<Float32>[2,3] and has no region of size [1,4] at offset [1,0].",
    );
    expect(LeaseErrors.leaseNotFound(5)).toBe("Lease 5 is not held on this connection.");
  });
});

describe("LeaseEnded", () => {
  it("composes [Leases, Code] and reads it back", async () => {
    expect(hex(composeLeaseEnded([1], null))).toBe("4a06" + "8803480801" + "00");
    expect(hex(composeLeaseEnded([1], ExceptionCode.Timeout))).toBe("4a07" + "8803480801" + "0825");
    expect(await readLeaseEnded(composeLeaseEnded([1, 3], null), 0)).toEqual({ leases: [1, 3], code: null });
    expect(await readLeaseEnded(composeLeaseEnded([2], ExceptionCode.Timeout), 0)).toEqual({
      leases: [2],
      code: ExceptionCode.Timeout,
    });
  });

  it("keeps a code it does not know as its number", async () => {
    expect(await readLeaseEnded(composeLeaseEnded([1], 999), 0)).toEqual({ leases: [1], code: 999 });
    expect(() => composeLeaseEnded([1], 0x10000)).toThrow(RangeError);
  });

  it("refuses a value that is not [TypedList<UInt32>, UInt16 or Null]", async () => {
    await expect(readLeaseEnded(compose([[1], null]), 0)).rejects.toThrow(CallValueError);
    await expect(readLeaseEnded(compose([typedList(t.u32, [1])]), 0)).rejects.toThrow(CallValueError);
    await expect(readLeaseEnded(compose([typedList(t.u32, [1]), "x"]), 0)).rejects.toThrow(CallValueError);
    await expect(readLeaseEnded(compose("x"), 0)).rejects.toThrow(CallValueError);
  });
});

describe("chunks on an encrypted connection", () => {
  const base = { chunkSize: 1 << 20, localAllocation: 4 << 20, localPacket: 8 << 20, remoteAllocation: 4 << 20, remotePacket: 8 << 20 };

  it("are at most half of either side's encrypted record", () => {
    expect(TensorChunks.chunkBytes({ ...base, encrypted: true, localEncryptedRecord: 24000, remoteEncryptedRecord: 8 << 20 })).toBe(
      12000,
    );
    expect(TensorChunks.chunkBytes({ ...base, encrypted: true, localEncryptedRecord: 8 << 20, remoteEncryptedRecord: 20001 })).toBe(
      10000,
    );
    // Not encrypted, or no record limit: the term does not count.
    expect(TensorChunks.chunkBytes({ ...base, encrypted: false, localEncryptedRecord: 1000, remoteEncryptedRecord: 1000 })).toBe(
      1 << 20,
    );
    expect(TensorChunks.chunkBytes({ ...base, encrypted: true, localEncryptedRecord: 0, remoteEncryptedRecord: 0 })).toBe(1 << 20);
    expect(TensorChunks.chunkBytes(base)).toBe(1 << 20);
  });

  it("follow the connection's default record limit, which leaves the default chunk", () => {
    const connection = new EpConnection();
    (connection as unknown as { encryptionActive: boolean }).encryptionActive = true;
    expect(connection.chunkBytes).toBe(1 << 20);
    connection.warehouse = new Warehouse();
    connection.warehouse.configuration.encryption.maximumRecordSize = 4096;
    expect(connection.chunkBytes).toBe(2048);
    (connection as unknown as { encryptionActive: boolean }).encryptionActive = false;
    expect(connection.chunkBytes).toBe(1 << 20);
  });
});

describe("a head in a reply where none may be", () => {
  it("fails the request with ParseError", async () => {
    const connection = new EpConnection();
    const reply = new AsyncReply<unknown>();
    (connection as unknown as { requests: Map<number, AsyncReply<unknown>> }).requests.set(5, reply);
    const data = bytes("a005000000" + HEAD_2X3);
    const packet = new EpPacket();
    expect(packet.parse(data, 0, data.length)).toBe(data.length);
    (connection as unknown as { dispatchReply(packet: EpPacket): void }).dispatchReply(packet);

    const error = await new Promise<unknown>((resolve) => reply.then(() => resolve(null), resolve));
    expect(error).toBeInstanceOf(AsyncException);
    expect((error as AsyncException).type).toBe(ErrorType.Management);
    expect((error as AsyncException).code).toBe(ExceptionCode.ParseError);
    expect((error as AsyncException).message).toMatch(/requires 24 content bytes; none follow the descriptor/);
  });
});
