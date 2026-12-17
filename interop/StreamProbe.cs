using System.Globalization;
using Esiur.Core;
using Esiur.Data;
using Esiur.Data.Types;
using Esiur.Protocol;
using Esiur.Resource;

namespace Esiur.Interop;

[Export]
public class StreamedLabel : IRecord
{
    public string Text { get; set; } = "";
}

// Streams of items of every kind (docs/stream-items.md), for interop/stream-items.test.ts: what is
// no list, what is one, and what looks like the list an item travels in.
[Resource]
public partial class StreamProbe
{
    public const string Expected = "5 'Hello' null [] [1,2] [[1,2]] [null] [[]] [5,null] true <0.5,2> 'last'";

    static object?[] Items() =>
    [
        5, "Hello", null, Array.Empty<object>(), new object[] { 1, 2 }, new object[] { new object[] { 1, 2 } },
        new object?[] { null }, new object[] { Array.Empty<object>() }, new object?[] { 5, null }, true,
        new Tensor<float>(new[] { 0.5f, 2 }, 2), "last",
    ];

    [Export]
    public async IAsyncEnumerable<object?> Pulled()
    {
        foreach (var item in Items())
        {
            await Task.Yield();
            yield return item;
        }
    }

    [Export]
    public IEnumerable<object?> Pushed() => Items();

    /// <summary>Records, whose type the caller has to fetch before it can read the first.</summary>
    [Export]
    public IEnumerable<StreamedLabel> Labels(int count)
        => Enumerable.Range(1, count).Select(i => new StreamedLabel { Text = $"label {i}" });

    /// <summary>A call that is not a stream, with three chunks.</summary>
    [Export]
    public string Chunks(InvocationContext context)
    {
        context.Chunk("part");
        context.Chunk(new object[] { 1, 2 });
        context.Chunk(Array.Empty<object>());
        return "done";
    }
}

// The C# client of a node of another port that hosts sys/stream with the functions above, with
// ESIUR_INTEROP_CLIENT_MODE=streams: a TypeScript node, or a TypeScript relay of the C# one.
static class StreamClient
{
    public static async Task RunAsync(EpConnection connection)
    {
        var probe = await connection.Get("sys/stream") as EpResource
            ?? throw new InvalidOperationException("sys/stream is not an EpResource.");
        ushort Index(string name) => probe.Instance.Definition.Functions
            .First(x => string.Equals(x.Name, name, StringComparison.OrdinalIgnoreCase)).Index;

        foreach (var name in new[] { "Pulled", "Pushed" })
        {
            var items = new List<string>();
            await foreach (var item in probe._InvokeStream<object>(Index(name), Array.Empty<object>()))
                items.Add(Show(item));
            Expect(name, StreamProbe.Expected, string.Join(" ", items));
        }

        var labels = new List<string>();
        await foreach (var label in probe._InvokeStream<object>(Index("Labels"), new object[] { 3 }))
            labels.Add(Show(label));
        Expect("Labels", "{label 1} {label 2} {label 3}", string.Join(" ", labels));

        Console.WriteLine("ESIUR-DOTNET-STREAMS-OK");
    }

    static string Show(object? value) => value switch
    {
        null => "null",
        string text => $"'{text}'",
        bool flag => flag ? "true" : "false",
        Tensor<float> tensor => $"<{string.Join(",", tensor.ToArray().Select(x => x.ToString(CultureInfo.InvariantCulture)))}>",
        Record record => $"{{{string.Join(",", record.Values)}}}",
        System.Collections.IEnumerable list => $"[{string.Join(",", list.Cast<object?>().Select(Show))}]",
        _ => Convert.ToString(value, CultureInfo.InvariantCulture)!,
    };

    static void Expect(string what, string expected, string actual)
    {
        if (expected != actual)
            throw new InvalidOperationException($"{what}: expected {expected}, got {actual}.");
    }
}
