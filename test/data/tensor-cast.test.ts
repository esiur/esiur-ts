import { describe, expect, it } from "vitest";
import { compose, parse } from "../../src/data/Codec.js";
import * as DC from "../../src/data/DC.js";
import { t, typedList, typedMap, typedTuple, TypedList } from "../../src/data/descriptors.js";
import { Tensor } from "../../src/data/Tensor.js";
import {
  TensorDeclarationError,
  castContained,
  castToDeclared,
  declaredMember,
  describeTensorMismatch,
} from "../../src/data/TensorCast.js";
import { TruIdentifier } from "../../src/data/TruIdentifier.js";
import { Export } from "../../src/resource/decorators.js";
import { castArguments } from "../../src/resource/declaredValues.js";
import { Record } from "../../src/resource/records.js";
import { ArgumentTemplate, FunctionTemplate } from "../../src/resource/template.js";
import { Warehouse } from "../../src/resource/Warehouse.js";

const hex = (data: Uint8Array): string => DC.toHex(data);

const input = (): string => declaredMember.argument("input", "Scale");
const f32 = (shape: number[], values?: number[]): Tensor =>
  new Tensor(
    t.f32,
    shape,
    values ? new Float32Array(values) : new Float32Array(shape.reduce((a, b) => a * b, 1)),
  );

describe("the sentence of a refusal", () => {
  it("names the member as the .NET library does", () => {
    expect(declaredMember.argument("input", "Scale")).toBe("Argument `input` of `Scale`");
    expect(declaredMember.property("Embeddings")).toBe("Property `Embeddings`");
    expect(declaredMember.event("Sample")).toBe("Event `Sample`");
    expect(declaredMember.returnValue("Vector")).toBe("Return value of `Vector`");
  });

  it("says the declared type without its ? and the value as Tensor<Element>[sizes]", () => {
    const declared = t.tensor(t.f32, [null, 768]).toNullable();
    expect(describeTensorMismatch(declared, f32([3, 768]))).toBeNull();
    expect(describeTensorMismatch(declared, null)).toBeNull();
    expect(describeTensorMismatch(declared, "not a tensor")).toBeNull();
    expect(describeTensorMismatch(undefined, f32([3]))).toBeNull();
    expect(describeTensorMismatch(t.list(t.f32), f32([3]))).toBeNull();
    expect(describeTensorMismatch(declared, f32([3, 512]))).toBe(
      "is declared Tensor<Float32>[*,768] and cannot hold Tensor<Float32>[3,512].",
    );
    expect(describeTensorMismatch(declared, new Tensor(t.f64, [3, 768], new Float64Array(3 * 768)))).toBe(
      "is declared Tensor<Float32>[*,768] and cannot hold Tensor<Float64>[3,768].",
    );
    expect(describeTensorMismatch(t.tensor(t.f32), new Tensor(t.i8, [], new Int8Array(1)))).toBe(
      "is declared Tensor<Float32> and cannot hold Tensor<Int8>[].",
    );
  });
});

describe("castToDeclared, where a tensor is declared", () => {
  const declared = t.tensor(t.f32, [null, 4]);

  it("passes a tensor the declaration accepts, the same object", () => {
    const value = f32([2, 4]);
    expect(castToDeclared(declared, value, input)).toBe(value);
    expect(castToDeclared(declared, value, input, true)).toBe(value);
    expect(castToDeclared(t.tensor(t.f32), f32([]), input)).toBeInstanceOf(Tensor);
  });

  it("refuses a tensor of a shape the declaration does not accept", () => {
    const refusal = (): unknown => castToDeclared(declared, f32([2, 3]), input);
    expect(refusal).toThrow(TensorDeclarationError);
    expect(refusal).toThrow(TypeError);
    expect(refusal).toThrow(
      "Argument `input` of `Scale` is declared Tensor<Float32>[*,4] and cannot hold Tensor<Float32>[2,3].",
    );
    expect(() => castToDeclared(declared, f32([4]), input)).toThrow(/cannot hold Tensor<Float32>\[4\]\.$/);
    expect(() => castToDeclared(declared.toNullable(), f32([2, 5]), () => "Property `Embeddings`")).toThrow(
      "Property `Embeddings` is declared Tensor<Float32>[*,4] and cannot hold Tensor<Float32>[2,5].",
    );
  });

  it("never converts the element type (rule 1)", () => {
    const double = new Tensor(t.f64, [1, 4], new Float64Array(4));
    expect(() => castToDeclared(declared, double, input)).toThrow(
      "Argument `input` of `Scale` is declared Tensor<Float32>[*,4] and cannot hold Tensor<Float64>[1,4].",
    );
    expect(() => castToDeclared(t.tensor(t.bool), new Tensor(t.u8, [1], new Uint8Array(1)), input)).toThrow(
      /is declared Tensor<Bool> and cannot hold Tensor<UInt8>\[1\]\./,
    );
  });

  it("takes a plain array of numbers as a rank-1 tensor of the declared element (rule 2)", () => {
    for (const receive of [false, true]) {
      const tensor = castToDeclared(t.tensor(t.f32), [0.5, 0.1, 2], input, receive) as Tensor;
      expect(tensor).toBeInstanceOf(Tensor);
      expect(tensor.element).toBe(TruIdentifier.Float32);
      expect(tensor.shape).toEqual([3]);
      expect(hex(tensor.toBytes())).toBe("0000003f" + "cdcccc3d" + "00000040");
    }
    expect((castToDeclared(t.tensor(t.i64, [null]), [1, 2n], input) as Tensor).data).toEqual(
      new BigInt64Array([1n, 2n]),
    );
    expect((castToDeclared(t.tensor(t.f16, [2]), [1, -2], input) as Tensor).toString()).toBe(
      "Tensor<Float16>[2]",
    );
    expect((castToDeclared(t.tensor(t.u8), [], input) as Tensor).shape).toEqual([0]);
  });

  it("takes the typed array of the declared element, without a copy", () => {
    const data = new Float32Array([1, 2, 3]);
    expect((castToDeclared(t.tensor(t.f32, [3]), data, input) as Tensor).data).toBe(data);
    // A Uint8Array is the array of UInt8, so bytes are a rank-1 tensor of them.
    expect((castToDeclared(t.tensor(t.u8), new Uint8Array([1, 2]), input, true) as Tensor).shape).toEqual([2]);
    expect(() => castToDeclared(t.tensor(t.f32), new Float64Array(2), input)).toThrow(
      /^Argument `input` of `Scale` is declared Tensor<Float32> and cannot hold this Float64Array: .*never converted\.$/,
    );
  });

  it("narrows a list of numbers for an FP8 tensor by the default rule, on both sides (rule 2)", () => {
    // docs/tensor-quantized.md, "Semantics": 465 overflows to NaN in E4M3, never to 448.
    for (const receive of [false, true]) {
      const e4m3 = castToDeclared(t.tensor(t.f8e4m3, [null]), [1, 465], input, receive) as Tensor;
      expect(e4m3.toString()).toBe("Tensor<Float8E4M3>[2]");
      expect(hex(e4m3.toBytes())).toBe("387f");
      const e5m2 = castToDeclared(t.tensor(t.f8e5m2), [1, -1e6, 61439], input, receive) as Tensor;
      expect(hex(e5m2.toBytes())).toBe("3cfc7b");
    }
    // A Uint8Array is the array of FP8 bit patterns, taken as they are; any other typed array is refused.
    const bits = new Uint8Array([0x38, 0xff]);
    expect((castToDeclared(t.tensor(t.f8e4m3), bits, input) as Tensor).data).toBe(bits);
    expect(() => castToDeclared(t.tensor(t.f8e4m3), new Float32Array(2), input)).toThrow(/never converted/);
    // Rule 1: neither UInt8 nor the other FP8 type is converted to it.
    const uint8 = new Tensor(t.u8, [2], new Uint8Array([1, 2]));
    expect(() => castToDeclared(t.tensor(t.f8e4m3), uint8, input)).toThrow(
      /is declared Tensor<Float8E4M3> and cannot hold Tensor<UInt8>\[2\]\./,
    );
    const e5m2 = new Tensor(t.f8e5m2, [2], new Uint8Array([0x3c, 0x40]));
    expect(() => castToDeclared(t.tensor(t.f8e4m3), e5m2, input)).toThrow(TensorDeclarationError);
  });

  it("applies the per-element rules to a list", () => {
    expect(() => castToDeclared(t.tensor(t.i8), [1, 300], input)).toThrow(
      "Argument `input` of `Scale` is declared Tensor<Int8> and cannot hold this array: " +
        "element 1: 300 is outside the Int8 range -128 to 127.",
    );
    expect(() => castToDeclared(t.tensor(t.i32), [1.5], input)).toThrow(TensorDeclarationError);
    expect(() => castToDeclared(t.tensor(t.f32), ["1"], input)).toThrow(TensorDeclarationError);
  });

  it("changes no rank and flattens nothing (rule 4)", () => {
    // A list is rank 1: a declaration of another rank does not accept it.
    expect(() => castToDeclared(declared, [1, 2, 3, 4], input)).toThrow(
      "Argument `input` of `Scale` is declared Tensor<Float32>[*,4] and cannot hold Tensor<Float32>[4].",
    );
    expect(() => castToDeclared(t.tensor(t.f32, [3]), [1, 2], input)).toThrow(
      /is declared Tensor<Float32>\[3\] and cannot hold Tensor<Float32>\[2\]\./,
    );
    expect(() => castToDeclared(t.tensor(t.f32, []), [1], input)).toThrow(TensorDeclarationError);
    // Nested arrays are not flattened and not read as a matrix.
    expect(() => castToDeclared(declared, [[1, 2, 3, 4]], input)).toThrow(/element 0: an array where/);
    expect(() => castToDeclared(t.tensor(t.f32), [[1, 2]], input)).toThrow(TensorDeclarationError);
  });

  it("leaves null and everything that is not a tensor or a list alone", () => {
    expect(castToDeclared(declared, null, input)).toBeNull();
    expect(castToDeclared(declared, undefined, input)).toBeUndefined();
    expect(castToDeclared(declared, "text", input)).toBe("text");
    expect(castToDeclared(declared, 5, input)).toBe(5);
    const map = new Map();
    expect(castToDeclared(declared, map, input)).toBe(map);
  });
});

describe("castToDeclared, where a list is declared (rule 3)", () => {
  it("sends a rank-1 tensor of the same element as that typed list", () => {
    const data = new Float32Array([1, 2, 0.5]);
    const list = castToDeclared(t.list(t.f32), new Tensor(t.f32, [3], data), input) as TypedList;
    expect(list).toBeInstanceOf(TypedList);
    expect(list.element.identifier).toBe(TruIdentifier.Float32);
    // The typed array itself, so the packed list keeps every bit pattern.
    expect(list.values).toBe(data);
    expect(hex(compose(list))).toBe(hex(compose(typedList(t.f32, [1, 2, 0.5]))));

    const ints = castToDeclared(t.list(t.i32), new Tensor(t.i32, [2], new Int32Array([5, -70000])), input);
    expect(hex(compose(ints))).toBe(hex(compose(typedList(t.i32, [5, -70000]))));
    const longs = castToDeclared(t.list(t.i64), new Tensor(t.i64, [1], new BigInt64Array([-9n])), input);
    expect(hex(compose(longs))).toBe(hex(compose(typedList(t.i64, [-9n]))));
    const flags = castToDeclared(t.list(t.bool), new Tensor(t.bool, [3], new Uint8Array([1, 0, 7])), input);
    expect(hex(compose(flags))).toBe(hex(compose(typedList(t.bool, [true, false, true]))));
    const bytes = castToDeclared(t.list(t.u8), new Tensor(t.u8, [2], new Uint8Array([1, 200])), input);
    expect(hex(compose(bytes))).toBe(hex(compose(typedList(t.u8, [1, 200]))));
  });

  it("keeps a NaN payload that a number[] could not carry", () => {
    const special = new Float32Array(new Uint32Array([0x7fc12345, 0xff800000]).buffer);
    const list = castToDeclared(t.list(t.f32), new Tensor(t.f32, [2], special), input);
    // Typed, TypedList<Float32>, the raw elements.
    expect(hex(compose(list))).toBe("880a" + "480a" + "4523c17f000080ff");
  });

  it("gives a received rank-1 tensor as the plain array a parsed list is", () => {
    const tensor = new Tensor(t.f32, [3], new Float32Array([1, 2, 0.5]));
    expect(castToDeclared(t.list(t.f32), tensor, input, true)).toEqual([1, 2, 0.5]);
    expect(
      castToDeclared(t.list(t.i64), new Tensor(t.i64, [2], new BigInt64Array([1n, -2n])), input, true),
    ).toEqual([1n, -2n]);
    expect(
      castToDeclared(t.list(t.bool), new Tensor(t.bool, [2], new Uint8Array([0, 1])), input, true),
    ).toEqual([false, true]);
    expect(castToDeclared(t.list(t.f32), tensor, input, true)).toEqual(
      parse(compose(typedList(t.f32, [1, 2, 0.5]))),
    );
  });

  it("refuses every other tensor at a declared list (rules 1 and 4)", () => {
    // Another rank: a tensor is never flattened.
    expect(() => castToDeclared(t.list(t.f32), f32([2, 2]), input)).toThrow(
      /is declared TypedList<Float32> and cannot hold Tensor<Float32>\[2,2\]: only a tensor of rank 1 converts to a list\.$/,
    );
    expect(() => castToDeclared(t.list(t.f32), f32([]), input)).toThrow(/only a tensor of rank 1/);
    // Another element type, a nullable one included, or a list of something that is no element.
    const vector = f32([2]);
    expect(() => castToDeclared(t.list(t.f64), vector, input)).toThrow(
      /is declared TypedList<Float64> and cannot hold Tensor<Float32>\[2\]: the element type of a tensor is never converted\.$/,
    );
    expect(() => castToDeclared(t.list(t.nullable(t.f32)), vector, input)).toThrow(/never converted/);
    expect(() => castToDeclared(t.list(t.list(t.f32)), vector, input)).toThrow(/never converted/);
    // There is no list of FP8: rule 3 never applies to them.
    const fp8 = new Tensor(t.f8e4m3, [2], new Uint8Array([0x38, 0x30]));
    expect(() => castToDeclared(t.list(t.f8e4m3), fp8, input)).toThrow(/never converted/);
    expect(() => castToDeclared(t.list(t.u8), fp8, input)).toThrow(/never converted/);
    // The same on the receiving side, where it becomes the node's answer.
    expect(() => castToDeclared(t.list(t.f32), f32([2, 2]), input, true)).toThrow(TensorDeclarationError);
  });

  it("converts nothing where no list or tensor is declared (rule 4)", () => {
    const vector = f32([2]);
    expect(castToDeclared(t.f32, vector, input)).toBe(vector);
    expect(castToDeclared(t.dynamic, vector, input)).toBe(vector);
    // A plain array where a list is declared is the list it always was.
    const plain = [1, 2];
    expect(castToDeclared(t.list(t.f32), plain, input)).toBe(plain);
  });
});

describe("castArguments", () => {
  const scale = new FunctionTemplate("Scale", 0, t.tensor(t.f32), [
    new ArgumentTemplate("input", t.tensor(t.f32, [null, 4])),
    new ArgumentTemplate("factor", t.f32),
    new ArgumentTemplate("weights", t.list(t.f32)),
  ]);
  const good = f32([1, 4]);
  const wrong = f32([2, 3]);
  const message =
    "Argument `input` of `Scale` is declared Tensor<Float32>[*,4] and cannot hold Tensor<Float32>[2,3].";

  it("checks an array in declaration order and returns it when nothing changed", () => {
    const args = [good, 2, [1, 2]];
    expect(castArguments(scale, args)).toBe(args);
    expect(() => castArguments(scale, [wrong, 2])).toThrow(message);
    expect(() => castArguments(scale, [wrong, 2], true)).toThrow(message);
  });

  it("casts the arguments that need it, in a copy", () => {
    const args = [good, 2, f32([2], [1, 2])];
    const sent = castArguments(scale, args) as unknown[];
    expect(sent).not.toBe(args);
    expect(sent[0]).toBe(good);
    expect(sent[2]).toBeInstanceOf(TypedList);
    expect(args[2]).toBeInstanceOf(Tensor);
    expect((castArguments(scale, args, true) as unknown[])[2]).toEqual([1, 2]);
  });

  it("checks a map by argument index and a single first argument", () => {
    const indexed = new Map<number, unknown>([
      [1, 2],
      [0, wrong],
    ]);
    expect(() => castArguments(scale, indexed)).toThrow(message);
    const accepted = new Map<number, unknown>([[0, good]]);
    expect(castArguments(scale, accepted)).toBe(accepted);
    const cast = castArguments(scale, new Map<number, unknown>([[2, f32([1], [3])]])) as Map<number, unknown>;
    expect(cast.get(2)).toBeInstanceOf(TypedList);

    expect(() => castArguments(scale, wrong)).toThrow(message);
    expect(castArguments(scale, good)).toBe(good);
    expect(castArguments(scale, null)).toBeNull();
  });

  it("ignores arguments beyond the declared ones and functions that declare no tensor or list", () => {
    expect((castArguments(scale, [good, 2, null, wrong]) as unknown[])[3]).toBe(wrong);
    const plain = new FunctionTemplate("Add", 1, t.i32, [new ArgumentTemplate("a", t.i32)]);
    const args = [wrong];
    expect(castArguments(plain, args)).toBe(args);
  });
});

class Sample extends Record {
  @Export(t.tensor(t.f32, [2])) accessor a: unknown = null;
  @Export(t.list(t.f32)) accessor b: unknown = null;
}

describe("inside other values", () => {
  const two = f32([2], [0.5, 0.25]);

  it("composes a list of numbers as the rank-1 tensor a tensor element declares", () => {
    expect(hex(compose(typedList(t.tensor(t.f32, [2]), [[0.5, 0.25], two])))).toBe(
      hex(compose(typedList(t.tensor(t.f32, [2]), [two, two]))),
    );
    expect(hex(compose(typedList(t.tensor(t.f32), [[0.5, 0.25]])))).toBe(
      hex(compose(typedList(t.tensor(t.f32), [two]))),
    );
    expect(hex(compose(typedTuple([t.i32, t.tensor(t.f32, [2])], [5, [0.5, 0.25]])))).toBe(
      hex(compose(typedTuple([t.i32, t.tensor(t.f32, [2])], [5, two]))),
    );
    expect(hex(compose(typedMap(t.string, t.tensor(t.f32, [2]), [["a", new Float32Array([0.5, 0.25])]])))).toBe(
      hex(compose(typedMap(t.string, t.tensor(t.f32, [2]), [["a", two]]))),
    );
  });

  it("composes a rank-1 tensor as the list a list element declares", () => {
    const one = f32([2], [1, 2]);
    expect(hex(compose(typedList(t.list(t.f32), [two, one])))).toBe(
      hex(compose(typedList(t.list(t.f32), [typedList(t.f32, [0.5, 0.25]), typedList(t.f32, [1, 2])]))),
    );
    // A plain array where a list is declared is composed as it always was.
    expect(hex(compose(typedList(t.list(t.f32), [[1, 2]])))).toBe("8809" + "48480a" + "4a04" + "0901" + "0902");
    expect(hex(compose(typedTuple([t.list(t.f32), t.i32], [two, 5])))).toBe(
      hex(compose(typedTuple([t.list(t.f32), t.i32], [typedList(t.f32, [0.5, 0.25]), 5]))),
    );
  });

  it("refuses a tensor of another element type, naming both", () => {
    const double = new Tensor(t.f64, [2], new Float64Array(2));
    expect(() => compose(typedList(t.tensor(t.f32, [2]), [two, double]))).toThrow(
      "Element 1 of a typed list is declared Tensor<Float32>[2] and cannot hold Tensor<Float64>[2].",
    );
    expect(() => compose(typedTuple([t.i32, t.tensor(t.f32)], [5, double]))).toThrow(
      "Element 1 of a tuple is declared Tensor<Float32> and cannot hold Tensor<Float64>[2].",
    );
    expect(() => compose(typedMap(t.string, t.tensor(t.f32), [["a", double]]))).toThrow(
      "Element 0 of the values of a typed map is declared Tensor<Float32> and cannot hold Tensor<Float64>[2].",
    );
    expect(() => compose(typedList(t.tensor(t.f32), [[1, "2"]]))).toThrow(TensorDeclarationError);
  });

  it("does not validate the shape of a tensor: it is written complete", () => {
    // docs/tensor-type.md, "Inside other values": the codec never drops a shape.
    const three = f32([3]);
    expect(castContained(t.tensor(t.f32, [2]), three, () => "x")).toBe(three);
    expect(() => compose(typedList(t.tensor(t.f32, [2]), [three]))).not.toThrow();
    // A list never changes rank, though.
    expect(() => compose(typedList(t.tensor(t.f32, [null, 2]), [[1, 2]]))).toThrow(
      "Element 0 of a typed list is declared Tensor<Float32>[*,2] and cannot hold Tensor<Float32>[2].",
    );
  });

  it("applies the rules to record fields", () => {
    const warehouse = new Warehouse();
    const cast = new Sample();
    cast.a = [0.5, 0.25];
    cast.b = two;
    const plain = new Sample();
    plain.a = two;
    plain.b = typedList(t.f32, [0.5, 0.25]);
    expect(hex(compose(cast, warehouse))).toBe(hex(compose(plain, warehouse)));

    const bad = new Sample();
    bad.a = new Tensor(t.i8, [2], new Int8Array(2));
    expect(() => compose(bad, warehouse)).toThrow(
      /^Property `a` of record `.*Sample` is declared Tensor<Float32>\[2\] and cannot hold Tensor<Int8>\[2\]\.$/,
    );
  });
});
