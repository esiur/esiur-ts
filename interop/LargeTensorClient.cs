using Esiur.Core;
using Esiur.Data;
using Esiur.Protocol;

namespace Esiur.Interop;

// The C# client of a TypeScript node that holds a tensor above this client's allocation limit
// (docs/tensor-large.md, docs/tensor-region-writes.md). interop/tensor-large.test.ts starts
// it and reads the lines it prints. Element i of the node's tensor is i / 2.
public static class LargeTensorClient
{
    const int Rows = 64;
    const int Columns = 256;

    public const uint AllocationLimit = 16 * 1024;

    public static async Task RunAsync(EpConnection connection)
    {
        var remote = await connection.Get("sys/large") as EpResource
            ?? throw new InvalidOperationException("The TypeScript resource with the large tensor was not attached.");

        ushort IndexOf(string name) => remote.Instance.Definition.GetPropertyDefByName(name).Index;

        // The tensor came as a head, and the small one with its elements.
        var head = remote.GetTensorHead("weights");
        if (!remote.TryGetPropertyValue(IndexOf("weights"), out var unloaded) || unloaded != null
            || head == null || head.ElementType != TruIdentifier.Float32
            || !head.Shape.SequenceEqual(new[] { Rows, Columns }))
            throw new InvalidOperationException("The large tensor did not attach as a head.");
        if (!remote.TryGetPropertyValue(IndexOf("plain"), out var plain) || plain is not Tensor<float>
            || remote.GetTensorHead("plain") != null)
            throw new InvalidOperationException("The small tensor did not attach with its elements.");
        Console.WriteLine($"ESIUR-DOTNET-LARGE-HEAD {string.Join("x", head.Shape)} {head.ByteLength}");

        // A region of the unloaded tensor.
        var rows = await remote.GetRegion<float>("weights", new[] { 5, 0 }, new[] { 2, Columns });
        if (!rows.Shape.SequenceEqual(new[] { 2, Columns })
            || rows[0, 0] != 5 * Columns * 0.5f || rows[1, Columns - 1] != (6 * Columns + Columns - 1) * 0.5f)
            throw new InvalidOperationException("The region is not what the node holds.");
        Console.WriteLine("ESIUR-DOTNET-LARGE-REGION-OK");

        // The whole tensor, in chunks.
        var loaded = await remote.LoadTensor<float>("weights");
        if (!loaded.Shape.SequenceEqual(new[] { Rows, Columns }))
            throw new InvalidOperationException("The loaded tensor has another shape.");
        for (var i = 0; i < loaded.Length; i++)
            if (loaded.Span[i] != i * 0.5f)
                throw new InvalidOperationException($"Element {i} of the loaded tensor is {loaded.Span[i]}.");
        Console.WriteLine($"ESIUR-DOTNET-LARGE-LOADED {loaded.Length}");

        // A region write: the node applies it and tells every subscriber, this one included.
        var seen = remote.GetAge("weights");
        var revision = await remote.SetRegion("weights", new[] { 7, 0 }, Row(5f));
        await UntilAsync(() => remote.GetAge("weights") == revision, "the notification of the write");
        if (!remote.TryGetPropertyValue(IndexOf("weights"), out var after) || after is not Tensor<float> copy
            || copy[7, 0] != 5f || copy[7, Columns - 1] != 5f || copy[8, 0] != 8 * Columns * 0.5f)
            throw new InvalidOperationException("The copy does not hold the row that was written.");
        Console.WriteLine($"ESIUR-DOTNET-LARGE-WROTE {revision}");

        // A conditional write that builds on a revision the property has left is refused.
        try
        {
            await remote.SetRegion("weights", new[] { 2, 0 }, Row(8f), baseAge: seen);
            throw new InvalidOperationException("The conditional write was not refused.");
        }
        catch (AsyncException conflict) when (conflict.Code == ExceptionCode.RevisionConflict)
        {
            Console.WriteLine($"ESIUR-DOTNET-LARGE-CONFLICT {conflict.Message}");
        }

        // And is applied when it builds on the revision the property has.
        var retried = await remote.SetRegion("weights", new[] { 2, 0 }, Row(8f), baseAge: remote.GetAge("weights"));
        await UntilAsync(() => remote.GetAge("weights") == retried, "the notification of the conditional write");
        Console.WriteLine($"ESIUR-DOTNET-LARGE-CONDITIONAL {retried}");

        // A property that is not region writable.
        try
        {
            await remote.SetRegion("plain", new[] { 0, 0 }, new Tensor<float>(1, 1));
            throw new InvalidOperationException("The write to a property that is not region writable was not refused.");
        }
        catch (AsyncException refused)
        {
            Console.WriteLine($"ESIUR-DOTNET-LARGE-REFUSED {refused.Message}");
        }
    }

    static Tensor<float> Row(float value)
    {
        var row = new Tensor<float>(1, Columns);
        row.Span.Fill(value);
        return row;
    }

    static async Task UntilAsync(Func<bool> condition, string what)
    {
        for (var i = 0; i < 500; i++)
        {
            if (condition())
                return;
            await Task.Delay(10);
        }

        throw new TimeoutException($"Timed out waiting for {what}.");
    }
}
