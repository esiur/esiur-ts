import { describe, expect, it } from "vitest";
import { t } from "../../src/data/descriptors.js";
import { Tensor, type TensorData } from "../../src/data/Tensor.js";
import { TensorRegion, forEachRegionRun, regionFits } from "../../src/data/TensorRegion.js";
import { TruIdentifier } from "../../src/data/TruIdentifier.js";

// docs/tensor-type.md, "Region updates": the parts that need no connection.

/** A Float32 tensor whose element `i` is `i`. */
function counting(...shape: number[]): Tensor {
  const data = new Float32Array(shape.reduce((a, b) => a * b, 1));
  for (let i = 0; i < data.length; i++) data[i] = i;
  return new Tensor(t.f32, shape, data);
}

const floats = (tensor: Tensor): number[] => Array.from(tensor.data as Float32Array);

function runsOf(shape: number[], offset: number[], size: number[]): Array<[number, number, number]> {
  const runs: Array<[number, number, number]> = [];
  forEachRegionRun(shape, offset, size, (whole, region, count) => runs.push([whole, region, count]));
  return runs;
}

/** A small deterministic generator, so a failure can be reproduced. */
function random(seed: number): (limit: number) => number {
  let state = seed >>> 0;
  return (limit) => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return Math.floor((state / 0x100000000) * limit);
  };
}

describe("where a region lies", () => {
  const cases: Array<[number[], unknown, unknown, boolean, string]> = [
    [[3, 4], [0, 0], [3, 4], true, "the whole tensor"],
    [[3, 4], [0, 0], [1, 1], true, "at the origin"],
    [[3, 4], [1, 1], [1, 2], true, "interior"],
    [[3, 4], [2, 3], [1, 1], true, "touching the far edge"],
    [[3, 4], [3, 4], [0, 0], true, "empty, at the end"],
    [[3, 4], [2, 3], [1, 2], false, "one past the edge"],
    [[3, 4], [3, 0], [1, 4], false, "offset at the end with a size"],
    [[3, 4], [-1, 0], [1, 4], false, "a negative offset"],
    [[3, 4], [0, 0], [-1, 4], false, "a negative size"],
    [[3, 4], [0], [3], false, "too few dimensions"],
    [[3, 4], [0, 0, 0], [3, 4, 1], false, "too many dimensions"],
    [[3, 4], [2147483647, 0], [1, 4], false, "an offset far outside"],
    [[3, 4], [1, 0], [2147483647, 4], false, "a size far outside"],
    [[3, 4], [0.5, 0], [1, 4], false, "an offset that is not an integer"],
    [[3, 4], [0, 0], [1, Number.NaN], false, "a size that is not a number"],
    [[3, 4], null, [1, 1], false, "no offset"],
    [[3, 4], [0, 0], undefined, false, "no size"],
    [[], [], [], true, "rank 0"],
  ];

  for (const [shape, offset, size, expected, name] of cases)
    it(`${expected ? "accepts" : "refuses"} ${name}`, () => {
      expect(regionFits(shape, offset, size)).toBe(expected);
    });
});

describe("the runs of a region", () => {
  it("copies a row as one run", () => {
    expect(runsOf([3, 4], [1, 0], [1, 4])).toEqual([[4, 0, 4]]);
  });

  it("copies a block of whole rows as one run", () => {
    expect(runsOf([3, 4], [1, 0], [2, 4])).toEqual([[4, 0, 8]]);
  });

  it("copies a column as one run per row", () => {
    expect(runsOf([3, 4], [0, 2], [3, 1])).toEqual([
      [2, 0, 1],
      [6, 1, 1],
      [10, 2, 1],
    ]);
  });

  it("merges whole trailing dimensions into the run", () => {
    expect(runsOf([2, 3, 4], [1, 1, 0], [1, 2, 4])).toEqual([[16, 0, 8]]);
  });

  it("copies an interior block as one run per line", () => {
    expect(runsOf([2, 3, 4], [1, 1, 1], [1, 2, 2])).toEqual([
      [17, 0, 2],
      [21, 2, 2],
    ]);
  });

  it("copies the whole tensor as one run", () => {
    expect(runsOf([2, 3, 4], [0, 0, 0], [2, 3, 4])).toEqual([[0, 0, 24]]);
  });

  it("has one element at rank 0", () => {
    expect(runsOf([], [], [])).toEqual([[0, 0, 1]]);
  });

  it("has no runs for an empty region", () => {
    expect(runsOf([3, 4], [1, 0], [0, 4])).toEqual([]);
    expect(runsOf([3, 4], [1, 1], [2, 0])).toEqual([]);
    expect(runsOf([0, 4], [0, 0], [0, 4])).toEqual([]);
  });
});

describe("Tensor.copyRegion", () => {
  it("takes the elements in row-major order", () => {
    const region = counting(3, 4).copyRegion([1, 1], [2, 2]);
    expect(region.shape).toEqual([2, 2]);
    expect(region.element).toBe(TruIdentifier.Float32);
    expect(floats(region)).toEqual([5, 6, 9, 10]);
  });

  it("is a copy", () => {
    const whole = counting(3, 4);
    const region = whole.copyRegion([0, 0], [1, 4]);
    (whole.data as Float32Array)[0] = 99;
    expect((region.data as Float32Array)[0]).toBe(0);
    expect(region.data.buffer).not.toBe(whole.data.buffer);
  });

  it("gives a tensor without elements for a size of 0", () => {
    const region = counting(3, 4).copyRegion([3, 1], [0, 2]);
    expect(region.shape).toEqual([0, 2]);
    expect(region.data.length).toBe(0);
  });

  it("copies a rank-0 tensor as its one element", () => {
    const scalar = new Tensor(t.f64, [], new Float64Array([Math.PI]));
    const region = scalar.copyRegion([], []);
    expect(region.shape).toEqual([]);
    expect(Array.from(region.data as Float64Array)).toEqual([Math.PI]);
  });

  it("reads a tensor that is a view into a larger buffer", () => {
    const backing = new Float32Array([-1, -1, 0, 1, 2, 3, 4, 5, -1]);
    const whole = new Tensor(t.f32, [2, 3], backing.subarray(2, 8));
    expect(floats(whole.copyRegion([1, 0], [1, 3]))).toEqual([3, 4, 5]);
  });

  it("keeps every bit pattern, and the representation of Float16 elements", () => {
    // A NaN with a payload, as bits: an element-wise copy through numbers could lose it.
    const bits = new Uint32Array([0x7fc12345, 0x80000000, 0x00000001, 0x3f800000]);
    const whole = new Tensor(t.f32, [2, 2], new Float32Array(bits.buffer));
    const region = whole.copyRegion([0, 0], [1, 2]);
    expect(Array.from(new Uint32Array(region.data.buffer))).toEqual([0x7fc12345, 0x80000000]);

    const halves = new Tensor(t.f16, [4], new Uint16Array([0x3c00, 0x7e2a, 0xc000, 0x0001]));
    const part = halves.copyRegion([1], [2]);
    expect(part.data).toBeInstanceOf(Uint16Array);
    expect(Array.from(part.data as Uint16Array)).toEqual([0x7e2a, 0xc000]);

    const wide = new Tensor(t.i64, [3], new BigInt64Array([1n, -9007199254740993n, 3n]));
    expect(Array.from(wide.copyRegion([1], [2]).data as BigInt64Array)).toEqual([-9007199254740993n, 3n]);
  });

  it("refuses a region the tensor does not have, naming both", () => {
    const whole = counting(2, 3);
    expect(() => whole.copyRegion([1, 0], [1, 4])).toThrow(RangeError);
    expect(() => whole.copyRegion([1, 0], [1, 4])).toThrow(
      "Tensor<Float32>[2,3] has no region of size [1,4] at offset [1,0].",
    );
    // Rank is part of where a region lies, and the arrays are printed as they were given.
    expect(() => whole.copyRegion([0], [2])).toThrow(
      "Tensor<Float32>[2,3] has no region of size [2] at offset [0].",
    );
    expect(() => whole.copyRegion([-1, 0], [1, 3])).toThrow(
      "Tensor<Float32>[2,3] has no region of size [1,3] at offset [-1,0].",
    );
    expect(() => whole.copyRegion([0, 0, 0], [2, 3, 1])).toThrow(
      "Tensor<Float32>[2,3] has no region of size [2,3,1] at offset [0,0,0].",
    );
  });
});

describe("Tensor.assignRegion", () => {
  it("changes only the region", () => {
    const whole = counting(3, 4);
    whole.assignRegion(
      new TensorRegion([1, 1], new Tensor(t.f32, [2, 2], new Float32Array([-1, -2, -3, -4]))),
    );
    expect(floats(whole)).toEqual([0, 1, 2, 3, 4, -1, -2, 7, 8, -3, -4, 11]);
  });

  it("changes nothing for a region without elements", () => {
    const whole = counting(3, 4);
    whole.assignRegion(new TensorRegion([3, 0], new Tensor(t.f32, [0, 4], new Float32Array(0))));
    whole.assignRegion(new TensorRegion([1, 4], new Tensor(t.f32, [2, 0], new Float32Array(0))));
    expect(floats(whole)).toEqual(floats(counting(3, 4)));
  });

  it("never converts the element type", () => {
    const whole = counting(2, 3);
    const doubles = new TensorRegion([0, 0], new Tensor(t.f64, [1, 3], new Float64Array(3)));
    expect(() => whole.assignRegion(doubles)).toThrow(TypeError);
    expect(() => whole.assignRegion(doubles)).toThrow(
      "the element type of a tensor is never converted",
    );
    expect(floats(whole)).toEqual([0, 1, 2, 3, 4, 5]);
  });

  it("refuses a region that does not lie inside the tensor", () => {
    const whole = counting(2, 3);
    const outside = new TensorRegion([2, 0], new Tensor(t.f32, [1, 3], new Float32Array(3)));
    expect(() => whole.assignRegion(outside)).toThrow(
      "Tensor<Float32>[2,3] has no region of size [1,3] at offset [2,0].",
    );
    expect(floats(whole)).toEqual([0, 1, 2, 3, 4, 5]);
  });

  it("assigns bit patterns into a Float16 tensor whichever array holds them", () => {
    const whole = new Tensor(t.f16, [4], new Uint16Array([0x3c00, 0x3c00, 0x3c00, 0x3c00]));
    whole.assignRegion(new TensorRegion([2], new Tensor(t.f16, [2], new Uint16Array([0x7e2a, 0x8000]))));
    expect(Array.from(new Uint16Array(whole.data.buffer))).toEqual([0x3c00, 0x3c00, 0x7e2a, 0x8000]);
  });
});

describe("regions of every rank", () => {
  it("agree with element-by-element indexing", () => {
    const next = random(20261206);

    for (let round = 0; round < 300; round++) {
      const rank = 1 + next(4);
      const shape: number[] = [];
      const offset: number[] = [];
      const size: number[] = [];
      for (let i = 0; i < rank; i++) {
        shape.push(1 + next(5));
        size.push(next(shape[i] + 1));
        offset.push(next(shape[i] - size[i] + 1));
      }

      const whole = counting(...shape);
      const region = whole.copyRegion(offset, size);
      const label = `shape [${shape}] offset [${offset}] size [${size}]`;

      /** The position of an element in row-major order, from its indices. */
      const flat = (indices: number[]): number => indices.reduce((at, index, i) => at * shape[i] + index, 0);

      // Read every element of the region by its indices in the whole tensor.
      const expected: number[] = [];
      const inside = new Set<number>();
      const walk = (dimension: number, indices: number[]): void => {
        if (dimension === rank) {
          const at = flat(indices);
          expected.push((whole.data as Float32Array)[at]);
          inside.add(at);
          return;
        }
        for (let i = 0; i < size[dimension]; i++) walk(dimension + 1, [...indices, offset[dimension] + i]);
      };
      walk(0, []);

      expect(region.shape, label).toEqual(size);
      expect(floats(region), label).toEqual(expected);

      // Writing the negated region back changes exactly those elements.
      const negated = new Tensor(t.f32, size, (region.data as Float32Array).map((value) => -1 - value));
      const target = counting(...shape);
      target.assignRegion(new TensorRegion(offset, negated));
      const data = target.data as Float32Array;
      for (let i = 0; i < data.length; i++)
        expect(data[i], `${label} element ${i}`).toBe(inside.has(i) ? -1 - i : i);
    }
  });
});

describe("TensorRegion", () => {
  it("has the rank of its value and no negative offset", () => {
    const row = new Tensor(t.f32, [1, 3], new Float32Array(3));
    expect(() => new TensorRegion([0], row)).toThrow(RangeError);
    expect(() => new TensorRegion([0, -1], row)).toThrow("An offset cannot be negative.");
    expect(() => new TensorRegion([0, 0.5], row)).toThrow(RangeError);

    const offset = [1, 0];
    const region = new TensorRegion(offset, row);
    offset[0] = 7; // the region keeps its own copy
    expect(region.offset).toEqual([1, 0]);
    expect(region.size).toEqual([1, 3]);
    expect(region.value).toBe(row);
    expect(region.fitsInto(counting(2, 3))).toBe(true);
    expect(region.fitsInto(counting(1, 3))).toBe(false);
    expect(region.fitsInto(new Tensor(t.f64, [2, 3], new Float64Array(6)))).toBe(false);
    expect(region.toString()).toBe("Tensor<Float32>[1,3] at [1,0]");
  });
});

describe("Tensor.withSameBuffer", () => {
  it("is a new object over the same elements", () => {
    const first = counting(2, 2);
    const second = first.withSameBuffer();

    expect(second).not.toBe(first);
    expect(second.shape).toEqual(first.shape);
    expect(second.shape).not.toBe(first.shape);
    expect(second.element).toBe(first.element);
    expect(second.data).toBe(first.data);

    (second.data as Float32Array)[0] = 42;
    expect((first.data as TensorData as Float32Array)[0]).toBe(42);
  });
});
