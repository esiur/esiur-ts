using Esiur.Core;
using Esiur.Protocol;

namespace Esiur.Interop;

// The C# client of interop/static.test.ts, with ESIUR_INTEROP_CLIENT_MODE=static: calls the static
// functions of StaticProbe through a relay of another port, which also hosts a class of its own
// under the type id that the probe has at its node.
static class StaticClient
{
    public static async Task RunAsync(EpConnection connection)
    {
        // The relay's own class first, so that its definition is the one held under its id.
        var other = await connection.Get("sys/other") as EpResource
            ?? throw new InvalidOperationException("sys/other is not an EpResource.");
        var probe = await connection.Get("sys/relay") as EpResource
            ?? throw new InvalidOperationException("sys/relay is not an EpResource.");

        Expect("the type of sys/other", "Other", other.Instance.Definition.Name.Split('.').Last());
        Expect("the type of sys/relay", "StaticProbe", probe.Instance.Definition.Name.Split('.').Last());

        // _Invoke sends StaticCall for a static function, by the type id the relay gave.
        ushort Index(string name) => probe.Instance.Definition.GetFunctionDefByName(name).Index;
        Expect("Twice", 8, Convert.ToInt32(await probe._Invoke(Index("Twice"), new object[] { 4 })));
        Expect("Plain", 5, Convert.ToInt32(await probe._Invoke(Index("Plain"), new object[] { 4 })));

        var items = new List<int>();
        await foreach (var item in probe._InvokeStream<int>(Index("Count"), new object[] { 3 }))
            items.Add(item);
        Expect("Count", "1,2,3", string.Join(",", items));

        Console.WriteLine("ESIUR-DOTNET-STATIC-OK");
    }

    static void Expect<T>(string what, T expected, T actual)
    {
        if (!Equals(expected, actual))
            throw new InvalidOperationException($"{what}: expected {expected}, got {actual}.");
    }
}
