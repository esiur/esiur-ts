using Esiur.Data;
using Esiur.Resource;

namespace Esiur.Interop;

// FP8 tensors and the well-known QuantizedTensor record across runtimes
// (docs/tensor-quantized.md, "Conformance", "Live exchange"). The TypeScript side is
// interop/tensor.test.ts; the same functions are hosted by TypeScript for QuantizedClient.
[Resource]
public partial class QuantizedProbe
{
    // 1, -2, 448, NaN, the smallest subnormal and -0.
    [Export]
    Tensor<Float8E4M3> small = new(new byte[] { 0x38, 0xC0, 0x7E, 0x7F, 0x01, 0x80 }.Select(Float8E4M3.FromBits).ToArray(), 6);

    // 1, -2, 57344, +Infinity, NaN and the smallest subnormal.
    [Export]
    Tensor<Float8E5M2> wide = new(new byte[] { 0x3C, 0xC0, 0x7B, 0x7C, 0x7E, 0x01 }.Select(Float8E5M2.FromBits).ToArray(), 6);

    // The first example under "Bytes": per-channel Int8 weights.
    [Export]
    QuantizedTensor weights = new()
    {
        Blocks = QuantizedTensor.PerAxis(2, 0),
        Scale = new Tensor<float>(new[] { 0.5f, 0.25f }, 2),
        Values = new Tensor<sbyte>(new sbyte[] { 1, -2, 3, -4, 5, -6 }, 2, 3),
    };

    [Export]
    public QuantizedTensor NegateAndDouble(QuantizedTensor value) => QuantizedLive.NegateAndDouble(value);

    // A result that breaks rule 3: the node refuses to send it.
    [Export]
    public QuantizedTensor Broken() => new() { Values = new Tensor<sbyte>(new sbyte[] { 1, 2 }, 2) };
}

public static class QuantizedLive
{
    /// <summary>
    /// The record with every FP8 element of <c>Values</c> negated (only the sign bit changes, so
    /// the result is exact) and every scale doubled; any other <c>Values</c> is returned as it is.
    /// </summary>
    public static QuantizedTensor NegateAndDouble(QuantizedTensor value)
    {
        value.Validate();

        Tensor? values = value.Values switch
        {
            Tensor<Float8E4M3> e4m3 => new Tensor<Float8E4M3>(
                e4m3.ToArray().Select(x => Float8E4M3.FromBits((byte)(x.Bits ^ 0x80))).ToArray(), e4m3.Shape.ToArray()),
            Tensor<Float8E5M2> e5m2 => new Tensor<Float8E5M2>(
                e5m2.ToArray().Select(x => Float8E5M2.FromBits((byte)(x.Bits ^ 0x80))).ToArray(), e5m2.Shape.ToArray()),
            var other => other,
        };

        return new QuantizedTensor
        {
            Blocks = value.Blocks,
            Packing = value.Packing,
            Scale = new Tensor<float>(((Tensor<float>)value.Scale!).ToArray().Select(x => x * 2).ToArray(), value.Scale.Shape.ToArray()),
            Values = values,
            Width = value.Width,
            ZeroPoint = value.ZeroPoint,
        };
    }
}
