using Esiur.Data;
using Esiur.Resource;

namespace Esiur.Interop;

// Ragged tensors across runtimes (docs/tensor-ragged.md, "Protocol"). The TypeScript side is
// interop/tensor-ragged.test.ts; the same members are hosted by TypeScript for RaggedClient
// (interop/server.test.ts).
[Resource]
public partial class RaggedProbe
{
    public const int Width = 256;

    // Rows of 2, 3 and 1 entries; element i is i. Small: sent inline.
    [Export, RegionWritable, TensorShape(-1, TensorShapeAttribute.Ragged)]
    RaggedTensor<float> tokens = RaggedLive.Counting(new[] { 2, 3, 1 });

    // 40 entries of 256 Float32: 40 KiB, above the allocation limit of the clients.
    [Export, RegionWritable, TensorShape(-1, TensorShapeAttribute.Ragged, Width)]
    RaggedTensor<float> large = RaggedLive.Counting(new[] { 10, 0, 20, 10 }, Width);

    [Export]
    public double Total(RaggedTensor<float> x) => x.Values.ToArray().Sum(v => (double)v);

    [Export]
    public RaggedTensor<float> Make(int rows)
        => RaggedLive.Counting(Enumerable.Range(0, rows).Select(i => i % 3 * 10).ToArray(), Width);
}

public static class RaggedLive
{
    /// <summary>A ragged value of rows whose lengths are <paramref name="lengths"/>, <paramref name="width"/> elements to an entry; element i is i.</summary>
    public static RaggedTensor<float> Counting(int[] lengths, int? width = null)
    {
        var offsets = new uint[lengths.Length + 1];
        for (var i = 0; i < lengths.Length; i++)
            offsets[i + 1] = offsets[i] + (uint)lengths[i];

        var last = (int)offsets[^1];
        var valuesShape = width == null ? new[] { last } : new[] { last, width.Value };
        var shape = width == null
            ? new[] { lengths.Length, RaggedTensor.RaggedSize }
            : new[] { lengths.Length, RaggedTensor.RaggedSize, width.Value };
        var values = new Tensor<float>(
            Enumerable.Range(0, last * (width ?? 1)).Select(i => (float)i).ToArray(), valuesShape);

        return new RaggedTensor<float>(shape, new[] { offsets }, values);
    }
}
