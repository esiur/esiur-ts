using Esiur.Data;
using Esiur.Resource;

namespace Esiur.Interop;

// Tensors and packed float lists across runtimes (docs/tensor-type.md). The TypeScript side is
// interop/tensor.test.ts.
[Resource]
public partial class TensorProbe
{
    [Export]
    [TensorShape(-1, 4)]
    Tensor<float> embeddings = new Tensor<float>(new float[] { 1, 2, 3, 4, 5, 6, 7, 8 }, 2, 4);

    // Whole numbers, a fraction, a negative zero and an infinity: the packed form keeps them all.
    [Export] float[] weights = new float[] { 1f, 2f, 0.5f, -0f, float.PositiveInfinity };

    [Export]
    public Tensor<float> Scale([TensorShape(-1, 4)] Tensor<float> input, float factor)
    {
        var result = new Tensor<float>(input.Shape.ToArray());
        for (var i = 0; i < input.Length; i++)
            result.Span[i] = input.Span[i] * factor;
        return result;
    }

    // Float64 in, Float16 out: exercises the element type only tensors have.
    [Export]
    public Tensor<Float16> Halve(Tensor<double> input)
    {
        var result = new Tensor<Float16>(input.Shape.ToArray());
        for (var i = 0; i < input.Length; i++)
            result.Span[i] = (Float16)(input.Span[i] / 2);
        return result;
    }

    // BFloat16 both ways (docs/tensor-bfloat16.md): each element doubled through float, a NaN
    // passed back as the bits it came with.
    [Export]
    public Tensor<BFloat16> Twice(Tensor<BFloat16> input)
    {
        var result = new Tensor<BFloat16>(input.Shape.ToArray());
        for (var i = 0; i < input.Length; i++)
            result.Span[i] = input.Span[i].IsNaN ? input.Span[i] : (BFloat16)(2f * input.Span[i]);
        return result;
    }

    [Export]
    public double Sum(float[] values) => values.Sum(x => (double)x);

    [Export]
    public long[] Describe(Tensor<long> input)
        => new long[] { input.Rank, input.Length, input.Span.Length == 0 ? 0 : input.Span[input.Length - 1] };

    // Replaces the property, which sends a PropertyModified notification with the new tensor.
    [Export]
    public void Publish(int rows)
    {
        var next = new Tensor<float>(rows, 4);
        for (var i = 0; i < next.Length; i++)
            next.Span[i] = i + 0.25f;
        Embeddings = next;
    }

    // A tensor that is changed in place and published in parts (docs/tensor-type.md, "Region
    // updates"). Element i of a new grid is i.
    [Export]
    [TensorShape(-1, 4)]
    Tensor<float> grid = NewGrid(3);

    static Tensor<float> NewGrid(int rows)
    {
        var next = new Tensor<float>(rows, 4);
        for (var i = 0; i < next.Length; i++)
            next.Span[i] = i;
        return next;
    }

    // Replaces the grid and publishes it whole, so that a test starts from a known state.
    [Export]
    public void ResetGrid(int rows) => Grid = NewGrid(rows);

    // Changes one row in place and publishes only that row: a PropertyRegionModified notification.
    [Export]
    public void SetRow(int row, float value)
    {
        var cols = grid.Shape[1];
        grid.Span.Slice(row * cols, cols).Fill(value);
        Instance.ModifiedRegion(nameof(Grid), new[] { row, 0 }, new[] { 1, cols });
    }

    // Replaces the grid with one of another shape without publishing it, then publishes its last
    // row. A peer that holds the previous grid has no such row: it has to discard the update and
    // ask for the whole state.
    [Export]
    public void GrowSilently(int rows, float value)
    {
        // The field, not the property: nothing is sent.
        grid = NewGrid(rows);

        var cols = grid.Shape[1];
        grid.Span.Slice((rows - 1) * cols, cols).Fill(value);
        Instance.ModifiedRegion(nameof(Grid), new[] { rows - 1, 0 }, new[] { 1, cols });
    }
}
