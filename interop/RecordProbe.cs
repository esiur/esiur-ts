using Esiur.Data;
using Esiur.Protocol;
using Esiur.Resource;

namespace Esiur.Interop;

// Records of a C# node through a TypeScript relay (interop/relayed-records.test.ts), in every place
// a member gives one.
[Export]
public enum RecordShade { Light = 10, Dark = 20 }

[Export]
public class RecordItem : IRecord
{
    public int Id { get; set; }
    public long Total { get; set; }
    public string? Label { get; set; }
    public int? Rank { get; set; }
    public int[] Codes { get; set; } = [];
    public RecordShade Shade { get; set; }
    public RecordItem? Child { get; set; }
}

[Resource]
public partial class RecordProbe
{
    public static RecordItem Make(int id, RecordItem? child = null) => new()
    {
        Id = id, Total = 5_000_000_000L + id, Label = $"item {id}", Codes = [id, id + 1], Shade = RecordShade.Dark, Child = child,
    };

    [Export] RecordItem item = Make(1, Make(2));
    [Export] RecordItem[] items = [Make(3), Make(4)];
    [Export] public event ResourceEventHandler<RecordItem>? Made;

    [Export] public RecordItem Next(int id) => Make(id + 1, Make(id));
    [Export] public string Describe(RecordItem value)
        => $"{value.Id}|{value.Total}|{value.Label}|{value.Rank?.ToString() ?? "null"}|{string.Join(",", value.Codes)}|{value.Shade}|{value.Child?.Id.ToString() ?? "null"}";
    [Export] public void Raise(int id) => Made?.Invoke(Make(id));

    [Export]
    public async IAsyncEnumerable<RecordItem> Sequence(int count)
    {
        for (var i = 1; i <= count; i++)
        {
            await Task.Yield();
            yield return Make(i);
        }
    }
}

// The C# client, with ESIUR_INTEROP_CLIENT_MODE=records.
static class RecordClient
{
    public static async Task RunAsync(EpConnection connection)
    {
        var probe = await connection.Get("sys/relay") as EpResource
            ?? throw new InvalidOperationException("sys/relay is not an EpResource.");
        var definition = probe.Instance.Definition;
        object? Property(string name)
        {
            if (!probe.TryGetPropertyValue(definition.GetPropertyDefByName(name).Index, out var value))
                throw new InvalidOperationException($"{name} has no value.");
            return value;
        }
        ushort Index(string name) => definition.GetFunctionDefByName(name).Index;

        Expect("Item", "1,5000000001,item 1,,1+2,20,(2,5000000002,item 2,,2+3,20,)", Show(Property("Item")));
        Expect("Items", "3,5000000003,item 3,,3+4,20,;4,5000000004,item 4,,4+5,20,",
            string.Join(";", ((System.Collections.IEnumerable)Property("Items")!).Cast<object>().Select(Show)));
        Expect("Next", "6,5000000006,item 6,,6+7,20,(5,5000000005,item 5,,5+6,20,)",
            Show(await probe._Invoke(Index("Next"), new object[] { 5 })));

        var ids = new List<string>();
        await foreach (var value in probe._InvokeStream<object>(Index("Sequence"), new object[] { 2 }))
            ids.Add(Show(value));
        Expect("Sequence", "1,5000000001,item 1,,1+2,20,;2,5000000002,item 2,,2+3,20,", string.Join(";", ids));

        Console.WriteLine("ESIUR-DOTNET-RECORDS-OK");
    }

    static string Show(object? value)
    {
        if (value is not Record record)
            return $"not a record: {value?.GetType().Name ?? "null"}";
        if (!record.TypeDef.Name.EndsWith("RecordItem"))
            return $"a record of {record.TypeDef.Name}";
        // A definition lists its members in an order of its own.
        var names = new[] { "Id", "Total", "Label", "Rank", "Codes", "Shade", "Child" };
        return string.Join(",", names.Select(name => record[name] switch
        {
            null => "",
            Record child => $"({Show(child)})",
            string text => text,
            System.Collections.IEnumerable list => string.Join("+", list.Cast<object>()),
            var other => Convert.ToString(other),
        }));
    }

    static void Expect(string what, string expected, string actual)
    {
        if (expected != actual)
            throw new InvalidOperationException($"{what}: expected {expected}, got {actual}.");
    }
}
