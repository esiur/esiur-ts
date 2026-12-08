using Esiur.Core;
using Esiur.Data;
using Esiur.Protocol;
using Esiur.Resource;

namespace Esiur.Interop;

// Tensors above the limits as arguments and return values across runtimes
// (docs/tensor-arguments.md). The TypeScript side is interop/tensor-calls.test.ts.
[Resource]
public partial class LeaseProbe
{
    int calls;

    /// <summary>The calls whose function ran.</summary>
    [Export]
    public int Calls() => Volatile.Read(ref calls);

    [Export]
    public double Total(Tensor<float> x)
    {
        Interlocked.Increment(ref calls);
        var total = 0.0;
        foreach (var value in x.Span)
            total += value;
        return total;
    }

    // Element i of the result is i.
    [Export]
    public Tensor<float> Ramp(int rows, int columns)
    {
        Interlocked.Increment(ref calls);
        var result = new Tensor<float>(rows, columns);
        for (var i = 0; i < result.Length; i++)
            result.Span[i] = i;
        return result;
    }

    // The handle of a leased argument: one region of it is read, the rest never is.
    [Export]
    public async AsyncReply<double> Corner(TensorLease<float> x)
    {
        Interlocked.Increment(ref calls);
        var region = await x.GetRegion(new[] { 1, 1 }, new[] { 1, 2 });
        return region.Span[0] + region.Span[1];
    }

    // Runs of one type: the second and third arguments are written as continuations of the first.
    [Export]
    public double Three(Tensor<float> a, Tensor<float> b, Tensor<float> c)
    {
        Interlocked.Increment(ref calls);
        return Sum(a) + 1000 * Sum(b) + 1_000_000 * Sum(c);
    }

    [Export]
    public int Lengths(int[] a, int[] b, int[] c)
    {
        Interlocked.Increment(ref calls);
        return a.Length + 10 * b.Length + 100 * c.Length;
    }

    static double Sum(Tensor<float> x)
    {
        var total = 0.0;
        foreach (var value in x.Span)
            total += value;
        return total;
    }

    [Export]
    public double Bounded([MaximumBytes(1024)] Tensor<float> x)
    {
        Interlocked.Increment(ref calls);
        return x.Length;
    }
}
