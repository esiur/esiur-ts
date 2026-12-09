using Esiur.Data;
using Esiur.Protocol;

namespace Esiur.Interop;

// The C# client of a TypeScript node that hosts sys/ragged (interop/server.test.ts): a small
// ragged property sent inline, a large one sent as a head with its offsets, rows read and
// written, and ragged arguments and results inline and leased (docs/tensor-ragged.md). The
// client accepts 16 KiB in one value and leases arguments above 1024 bytes.
public static class RaggedClient
{
    public const uint AllocationLimit = 16 * 1024;

    public static async Task RunAsync(EpConnection connection)
    {
        connection.InlineTensorLimit = 1024;
        var probe = await connection.Get("sys/ragged") as EpResource
            ?? throw new InvalidOperationException("The ragged resource of the node was not attached.");
        var definition = probe.Instance.Definition;
        ushort Function(string name) => definition.GetFunctionDefByName(name).Index;
        object? Property(string name)
        {
            probe.TryGetPropertyValue(definition.GetPropertyDefByName(name).Index, out var value);
            return value;
        }
        static string Offsets(RaggedTensor value) => string.Join("|", value.Offsets.Select(list => string.Join(",", list)));
        static float[] Floats(RaggedTensor value) => ((Tensor<float>)value.Values).ToArray();

        if (definition.GetPropertyDefByName("large").ValueType?.ToString() != $"Ragged<Float32>[*,~,{RaggedProbe.Width}]")
            throw new InvalidOperationException("The node's ragged declaration did not survive the wire.");

        if (Property("tokens") is not RaggedTensor<float> tokens || tokens.ToString() != "Ragged<Float32>[3,~]"
            || Offsets(tokens) != "0,2,5,6" || !Floats(tokens).SequenceEqual(new float[] { 0, 1, 2, 3, 4, 5 }))
            throw new InvalidOperationException("The small ragged property did not arrive inline.");

        var head = probe.GetTensorHead("large");
        if (Property("large") != null || head?.Ragged == null
            || !head.Shape.SequenceEqual(new[] { 40, RaggedProbe.Width })
            || head.Ragged.Offsets[0].Length != 5 || head.Ragged.Offsets[0][3] != 30)
            throw new InvalidOperationException("The large ragged property did not arrive as a head with its offsets.");

        var large = RaggedLive.Counting(new[] { 10, 0, 20, 10 }, RaggedProbe.Width);
        var loaded = await probe.LoadRagged<float>("large");
        if (Offsets(loaded) != "0,10,10,30,40" || !Floats(loaded).SequenceEqual(Floats(large)))
            throw new InvalidOperationException("The large ragged property did not load.");
        probe.UnloadTensor("large");
        Console.WriteLine("ESIUR-DOTNET-RAGGED-PROPERTIES-OK");

        var rows = await probe.GetRows<float>("large", 0, 2);
        if (Offsets(rows) != "0,10,10" || !Floats(rows).SequenceEqual(Floats(large.Rows(0, 2))))
            throw new InvalidOperationException("GetRows did not read the rows of the unloaded property.");

        var tokensIndex = definition.GetPropertyDefByName("tokens").Index;
        var revision = await probe.SetRows("tokens", 1, new List<object>
        {
            new List<object> { 10f, 11f, 12f },
            new List<object> { 13f },
        });
        var deadline = DateTime.UtcNow.AddSeconds(5);
        while ((probe.Instance.GetAge(tokensIndex) ?? 0) < revision)
        {
            if (DateTime.UtcNow > deadline)
                throw new InvalidOperationException("The write of the rows did not come back.");
            await Task.Delay(10);
        }
        if (Property("tokens") is not RaggedTensor<float> written
            || !Floats(written).SequenceEqual(new float[] { 0, 1, 10, 11, 12, 13 }) || Offsets(written) != "0,2,5,6")
            throw new InvalidOperationException("SetRows did not write the rows.");

        try
        {
            probe.SetRows("tokens", 1, new List<object> { new List<object> { 1f }, new List<object> { 2f } });
            throw new InvalidOperationException("SetRows wrote rows of other lengths.");
        }
        catch (ArgumentException error) when (error.Message
            == "Item [0] has 1 entries where the offsets of `tokens` give 3; SetRows keeps the row lengths.")
        {
        }
        Console.WriteLine("ESIUR-DOTNET-RAGGED-ROWS-OK");

        // Inline, then leased: the values of `large` are above the inline limit, its offsets
        // stay inline.
        if (Convert.ToDouble(await probe._Invoke(Function("total"), new object[] { RaggedLive.Counting(new[] { 2, 3, 1 }) })) != 15)
            throw new InvalidOperationException("An inline ragged argument did not arrive.");
        if (Convert.ToDouble(await probe._Invoke(Function("total"), new object[] { large }))
            != Floats(large).Sum(v => (double)v))
            throw new InvalidOperationException("A leased ragged argument did not arrive.");

        // Above this client's allocation limit, the result is leased by the node and loaded.
        if (await probe._Invoke(Function("make"), new object[] { 3 }) is not RaggedTensor<float> made
            || Offsets(made) != "0,0,10,30" || made.Values.Shape[1] != RaggedProbe.Width)
            throw new InvalidOperationException("A leased ragged result did not arrive.");
        Console.WriteLine("ESIUR-DOTNET-RAGGED-CALLS-OK");

        Console.WriteLine("ESIUR-DOTNET-RAGGED-OK");
    }
}
