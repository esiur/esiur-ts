import { describe, expect, it } from "vitest";
import { compose, parse, parseAsync, parseNotificationAsync, parseStateAsync } from "../../src/data/Codec.js";
import * as DC from "../../src/data/DC.js";
import { t, typedList, typedMap } from "../../src/data/descriptors.js";
import { ParsedTdu } from "../../src/data/ParsedTdu.js";
import { Tensor } from "../../src/data/Tensor.js";
import { TensorChunks, type TensorBox } from "../../src/data/TensorChunks.js";
import { TensorHead } from "../../src/data/TensorHead.js";
import { TruIdentifier } from "../../src/data/TruIdentifier.js";
import { u16, u32, u64 } from "../../src/data/widths.js";
import { RegionLog } from "../../src/resource/RegionLog.js";

// The building blocks of docs/tensor-large.md and docs/tensor-reattach.md. Mirror of
// esiur-dotnet `Tests/Unit/TensorLargeTests.cs`.

const hex = (value: unknown): string => DC.toHex(compose(value));
const bytes = (text: string): Uint8Array => DC.fromHex(text, null);
const floats = (value: unknown): number[] => Array.from((value as Tensor).data as Float32Array);

const boxes = (list: readonly TensorBox[]): string =>
  list.map((b) => `${b.offset.join(",")}+${b.size.join(",")}`).join(" ");

const entries = (log: RegionLog): string =>
  log.entries.map((e) => `${e.revision}:${e.offset.join(",")}+${e.size.join(",")}`).join(" ");

function f32(shape: number[], values: number[]): Tensor {
  return new Tensor(t.f32, shape, new Float32Array(values));
}

describe("heads", () => {
  // A parse error, not a limit error, whatever the size (docs/tensor-arguments.md, "Where a head is valid").
  const refused = "Tensor<Int16>[4] requires 8 content bytes; none follow the descriptor.";

  it("is the descriptor of its tensor and no content", () => {
    const tensor = Tensor.zeros(t.f32, [2, 3]);
    const whole = compose(tensor);
    const head = compose(TensorHead.of(tensor));

    // The same descriptor, 24 bytes of elements fewer, and a shorter length.
    expect(head.length).toBe(whole.length - 24);
    expect(Array.from(head.subarray(2))).toEqual(Array.from(whole.subarray(2, head.length)));

    const read = TensorHead.tryRead(ParsedTdu.parseSync(head, 0, head.length, null));
    expect(read).not.toBeNull();
    expect(read!.element).toBe(TruIdentifier.Float32);
    expect(read!.shape).toEqual([2, 3]);
    expect(read!.rank).toBe(2);
    expect(read!.length).toBe(6);
    expect(read!.byteLength).toBe(24);
    expect(read!.toString()).toBe("Tensor<Float32>[2,3]");
  });

  it("is a parse error where a value is expected", async () => {
    const head = compose(new TensorHead(TruIdentifier.Int16, [4]));

    // The error a tensor whose content disagrees with its shape always was.
    expect(() => parse(head, 0, null)).toThrow(refused);
    await expect(parseAsync(head, 0, null, undefined, null)).rejects.toThrow(refused);

    // In a list, too: only the state of a property may be a head.
    const list = compose([1, new TensorHead(TruIdentifier.Int16, [4])]);
    expect(() => parse(list, 0, null)).toThrow(refused);
    await expect(parseAsync(list, 0, null, undefined, null)).rejects.toThrow(refused);
  });

  it("is read where the state of a property is, and nowhere else in the same list", async () => {
    const head = new TensorHead(TruIdentifier.Int16, [4]);

    const state = await parseStateAsync(compose(head), 0, null, undefined, null);
    expect(state.value).toBeInstanceOf(TensorHead);
    expect((state.value as TensorHead).shape).toEqual([4]);
    expect(state.length).toBe(compose(head).length);

    // Anything else is the value it always was.
    const value = await parseStateAsync(compose(f32([2], [1, 2])), 0, null, undefined, null);
    expect(floats(value.value)).toEqual([1, 2]);

    const list = (await parseNotificationAsync(compose([7, head, "x"]), 0, 1, null, undefined, null)) as unknown[];
    expect(list[0]).toBe(7);
    expect(list[1]).toBeInstanceOf(TensorHead);
    expect(list[2]).toBe("x");

    // The head is the second item and the state is the first: the same parse error.
    await expect(parseNotificationAsync(compose([7, head, "x"]), 0, 0, null, undefined, null)).rejects.toThrow(
      refused,
    );

    // Nothing inside the value is a head.
    await expect(parseNotificationAsync(compose([7, [head]]), 0, 1, null, undefined, null)).rejects.toThrow(
      refused,
    );
    await expect(parseStateAsync(compose([head]), 0, null, undefined, null)).rejects.toThrow(refused);
  });

  it("is never the head of a tensor without elements", async () => {
    expect(() => new TensorHead(TruIdentifier.Float32, [0, 3])).toThrow(RangeError);

    const empty = compose(Tensor.zeros(t.f32, [0, 3]));
    expect(TensorHead.tryRead(ParsedTdu.parseSync(empty, 0, empty.length, null))).toBeNull();
    expect(parse(empty, 0, null)).toBeInstanceOf(Tensor);
    expect((await parseStateAsync(empty, 0, null, undefined, null)).value).toBeInstanceOf(Tensor);
  });
});

describe("chunks", () => {
  it("are slabs of whole rows", () => {
    expect(boxes(TensorChunks.plan([64, 256], 4, 16 * 1024))).toBe(
      "0,0+16,256 16,0+16,256 32,0+16,256 48,0+16,256",
    );

    // The last slab takes what is left.
    expect(boxes(TensorChunks.plan([7, 4], 2, 24))).toBe("0,0+3,4 3,0+3,4 6,0+1,4");

    // Everything in one chunk when it fits.
    expect(boxes(TensorChunks.plan([7, 4], 2, 56))).toBe("0,0+7,4");
  });

  it("cut a row that is too large along the next dimension", () => {
    // Rows of 10 elements and chunks of 4.
    expect(boxes(TensorChunks.plan([2, 10], 4, 16))).toBe("0,0+1,4 0,4+1,4 0,8+1,2 1,0+1,4 1,4+1,4 1,8+1,2");

    // Three dimensions: a plane of 6 does not fit 4, a row of 3 does.
    expect(boxes(TensorChunks.plan([2, 2, 3], 1, 4))).toBe("0,0,0+1,1,3 0,1,0+1,1,3 1,0,0+1,1,3 1,1,0+1,1,3");

    // An element larger than the bound is a chunk of its own.
    expect(boxes(TensorChunks.plan([2], 8, 4))).toBe("0+1 1+1");
  });

  it("of a box keep its offset", () => {
    expect(boxes(TensorChunks.planBox([8, 2], [5, 3], 4, 24))).toBe("8,2+2,3 10,2+2,3 12,2+1,3");
    expect(TensorChunks.planBox([0, 0], [0, 3], 4, 24)).toEqual([]);
  });
});

describe("the change log", () => {
  it("keeps no box inside another", () => {
    const log = new RegionLog(10);

    log.add(11, [0, 0], [1, 4], 64);
    log.add(12, [2, 0], [1, 4], 64);
    expect(entries(log)).toBe("11:0,0+1,4 12:2,0+1,4");

    // The same row again: one box, at the later revision.
    log.add(13, [0, 0], [1, 4], 64);
    expect(entries(log)).toBe("12:2,0+1,4 13:0,0+1,4");

    // A part of a box that is there: the box stays, and is newer.
    log.add(14, [2, 1], [1, 2], 64);
    expect(entries(log)).toBe("13:0,0+1,4 14:2,0+1,4");

    // A box that covers both replaces both.
    log.add(15, [0, 0], [3, 4], 64);
    expect(entries(log)).toBe("15:0,0+3,4");
  });

  it("makes the two oldest boxes one above its maximum", () => {
    const log = new RegionLog(0);

    log.add(1, [0, 0], [1, 4], 3);
    log.add(2, [5, 0], [1, 4], 3);
    log.add(3, [9, 0], [1, 4], 3);
    log.add(4, [2, 0], [1, 4], 3);

    // Rows 0 and 5 become rows 0 to 5 at revision 2; that box holds row 2, so it takes
    // revision 4 and moves behind row 9.
    expect(entries(log)).toBe("3:9,0+1,4 4:0,0+6,4");
  });

  it("answers with the boxes after an age", () => {
    const log = new RegionLog(10);

    log.add(11, [0, 0], [1, 4], 64);
    log.add(12, [20, 0], [2, 4], 64);
    log.add(13, [40, 0], [1, 4], 64);

    const shape = [100, 4];

    expect(boxes(log.since(10, shape, 16)!)).toBe("0,0+1,4 20,0+2,4 40,0+1,4");
    expect(boxes(log.since(11, shape, 16)!)).toBe("20,0+2,4 40,0+1,4");
    expect(boxes(log.since(12, shape, 16)!)).toBe("40,0+1,4");

    // Older than the floor: the log cannot say what changed before it.
    expect(log.since(9, shape, 16)).toBeNull();

    // Nothing after the age: the caller compares ages before it asks.
    expect(log.since(13, shape, 16)).toBeNull();
  });

  it("merges the nearest boxes and gives up above half of the tensor", () => {
    const log = new RegionLog(0);

    log.add(1, [0, 0], [1, 4], 64);
    log.add(2, [2, 0], [1, 4], 64);
    log.add(3, [40, 0], [1, 4], 64);

    const shape = [100, 4];

    // Rows 0 and 2 are the nearest pair.
    expect(boxes(log.since(0, shape, 2)!)).toBe("0,0+3,4 40,0+1,4");

    // One box would be rows 0 to 40: 41 of 100 rows, still a delta.
    expect(boxes(log.since(0, shape, 1)!)).toBe("0,0+41,4");

    // Of 80 rows it would be more than half, so the tensor is sent whole.
    expect(log.since(0, [80, 4], 1)).toBeNull();
  });
});

// Bytes the .NET library composed for these values. Every line is read here, and composed
// again where this library writes the same container.
describe("the bytes of esiur-dotnet", () => {
  const row = f32([1, 3], [7, 8, 9]);
  const when = new Date(Date.UTC(2026, 0, 2, 3, 4, 5));

  it("a tensor", () => {
    const wire = "8823490a0202000000030000000000803f0000004000004040000080400000a0400000c040";
    const tensor = f32([2, 3], [1, 2, 3, 4, 5, 6]);
    expect(hex(tensor)).toBe(wire);
    expect(floats(parse(bytes(wire), 0, null))).toEqual([1, 2, 3, 4, 5, 6]);
  });

  it.each<[string, TruIdentifier, number[], string]>([
    ["Float32[2,3]", TruIdentifier.Float32, [2, 3], "880b490a020200000003000000"],
    ["Int16[4]", TruIdentifier.Int16, [4], "880749070104000000"],
    ["Float64[1000,768]", TruIdentifier.Float64, [1000, 768], "880b490d02e803000000030000"],
    ["UInt8[70000,3,2]", TruIdentifier.UInt8, [70000, 3, 2], "880f490303701101000300000002000000"],
  ])("the head of %s", async (_name, element, shape, wire) => {
    expect(hex(new TensorHead(element, shape))).toBe(wire);

    const read = (await parseStateAsync(bytes(wire), 0, null, undefined, null)).value as TensorHead;
    expect(read).toBeInstanceOf(TensorHead);
    expect(read.element).toBe(element);
    expect(read.shape).toEqual(shape);
  });

  it("the reply to GetPropertyRegion", () => {
    const wire = "4a1b080c8817490a0201000000030000000000e0400000004100001041";
    expect(hex([u64(12n), row])).toBe(wire);

    const [age, region] = parse(bytes(wire), 0, null) as [unknown, Tensor];
    expect(Number(age)).toBe(12);
    expect(region.shape).toEqual([1, 3]);
    expect(floats(region)).toEqual([7, 8, 9]);
  });

  it("the reply to SetPropertyRegion", () => {
    expect(hex(u64(13n))).toBe("080d");
    expect(Number(parse(bytes("080d"), 0, null))).toBe(13);
  });

  it("the arguments of GetPropertyRegion", () => {
    const wire = "4a0e08070802880448080100c8020103";
    expect(hex([u32(7), u16(2), typedList(t.u32, [1, 0]), typedList(t.u32, [1, 3])])).toBe(wire);

    const args = parse(bytes(wire), 0, null) as unknown[];
    expect(Number(args[0])).toBe(7);
    expect(Number(args[1])).toBe(2);
    expect(Array.from(args[2] as number[], Number)).toEqual([1, 0]);
    expect(Array.from(args[3] as number[], Number)).toEqual([1, 3]);
  });

  it.each<[string, bigint | null, string]>([
    ["no base", null, "4a2408070802008804480801008817490a0201000000030000000000e0400000004100001041"],
    ["a base", 9n, "4a250807080208098804480801008817490a0201000000030000000000e0400000004100001041"],
  ])("the arguments of SetPropertyRegion with %s", (_name, base, wire) => {
    expect(hex([u32(7), u16(2), base === null ? null : u64(base), typedList(t.u32, [1, 0]), row])).toBe(wire);

    const args = parse(bytes(wire), 0, null) as unknown[];
    expect(Number(args[0])).toBe(7);
    expect(Number(args[1])).toBe(2);
    if (base === null) expect(args[2]).toBeNull();
    else expect(BigInt(args[2] as number)).toBe(base);
    expect(Array.from(args[3] as number[], Number)).toEqual([1, 0]);
    expect(floats(args[4])).toEqual([7, 8, 9]);
  });

  it("the ages of a reattach", () => {
    const wire = "881351060bc9020003c90a0587ffffffffffffffff";
    const ages = new Map<number, bigint>([
      [0, 5n],
      [3, 0xffff_ffff_ffff_ffffn],
    ]);
    expect(hex(typedMap(t.u16, t.u64, ages))).toBe(wire);

    const read = parse(bytes(wire), 0, null) as Map<unknown, unknown>;
    expect(read).toBeInstanceOf(Map);
    expect([...read].map(([key, age]) => [Number(key), BigInt(age as number)])).toEqual([
      [0, 5n],
      [3, 0xffff_ffff_ffff_ffffn],
    ]);
  });

  it("the regions of a reattach reply", () => {
    const wire =
      "883a510601c90102c9324a30080d238000b796ab49de0808094a214a1f8804480801008817490a02010000000300" +
      "00000000e0400000004100001041";
    const regions = new Map<number, unknown>([
      [2, [u64(13n), when, u64(9n), [[typedList(t.u32, [1, 0]), row]]]],
    ]);
    expect(hex(typedMap(t.u16, t.dynamic, regions))).toBe(wire);

    const read = parse(bytes(wire), 0, null) as Map<unknown, unknown>;
    expect(read).toBeInstanceOf(Map);
    const [[index, delta]] = [...read] as [[unknown, unknown[]]];
    expect(Number(index)).toBe(2);
    expect(Number(delta[0])).toBe(13);
    expect((delta[1] as Date).getTime()).toBe(when.getTime());
    expect(Number(delta[2])).toBe(9);
    const [[offset, box]] = delta[3] as [[number[], Tensor]];
    expect(Array.from(offset, Number)).toEqual([1, 0]);
    expect(box.shape).toEqual([1, 3]);
    expect(floats(box)).toEqual([7, 8, 9]);
  });
});
