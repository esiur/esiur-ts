using System.Diagnostics;
using Esiur.Core;
using Esiur.Data;
using Esiur.Protocol;

namespace Esiur.Interop;

// The C# client of a node of another port that hosts sys/deadline (DeadlineProbe.cs says with
// which functions; interop/server.test.ts hosts it in TypeScript), with
// ESIUR_INTEROP_CLIENT_MODE=deadline. A node without streams (Python, Go) has no Ticks, and
// ESIUR-DOTNET-DEADLINE-STREAM-OK is not printed then.
public static class DeadlineClient
{
    public static async Task RunAsync(EpConnection connection)
    {
        var probe = await connection.Get("sys/deadline") as EpResource
            ?? throw new InvalidOperationException("The deadline resource of the node was not attached.");
        ushort Function(string name) => probe.Instance.Definition.Functions
            .First(x => string.Equals(x.Name, name, StringComparison.OrdinalIgnoreCase)).Index;
        static EpCallOptions Within(int ms) => new() { Deadline = TimeSpan.FromMilliseconds(ms) };
        async Task<int> Call(string name, params object[] arguments)
            => Convert.ToInt32(await probe._Invoke(Function(name), arguments));

        async Task Count(string name, int expected)
        {
            var until = DateTime.UtcNow.AddSeconds(5);
            int count;
            while ((count = await Call(name)) < expected && DateTime.UtcNow < until)
                await Task.Delay(20);
            if (count != expected)
                throw new InvalidOperationException($"{name} is {count}, not {expected}.");
        }

        static void Exceeded(AsyncException error, int ms)
        {
            if (error.Type != ErrorType.Management || error.Code != ExceptionCode.DeadlineExceeded
                || !error.Message.Contains($"The deadline of {ms} ms passed."))
                throw new InvalidOperationException("The call did not fail with DeadlineExceeded.", error);
        }

        var started = await Call("started");
        var cancelled = await Call("cancelled");
        var watch = Stopwatch.StartNew();
        try
        {
            await probe._Invoke(Function("slow"), new object[] { 30_000 }, Within(600));
            throw new InvalidOperationException("The slow call did not fail at its deadline.");
        }
        catch (AsyncException ex)
        {
            Exceeded(ex, 600);
        }
        if (watch.ElapsedMilliseconds is < 599 or > 10_000)
            throw new InvalidOperationException($"The slow call failed after {watch.ElapsedMilliseconds} ms.");
        await Count("started", started + 1);
        await Count("cancelled", cancelled + 1);
        Console.WriteLine("ESIUR-DOTNET-DEADLINE-EXCEEDED-OK");

        if (Convert.ToInt32(await probe._Invoke(Function("slow"), new object[] { 50 }, Within(20_000))) != 50
            || Convert.ToInt32(await probe._Invoke(Function("timeleft"), Array.Empty<object>(), Within(60_000))) is < 1 or > 60_000
            || await Call("timeleft") != -1)
            throw new InvalidOperationException("The calls in time did not answer.");
        await Count("started", started + 2);
        await Count("cancelled", cancelled + 1);
        Console.WriteLine("ESIUR-DOTNET-DEADLINE-INTIME-OK");

        if (!probe.Instance.Definition.Functions.Any(x => string.Equals(x.Name, "ticks", StringComparison.OrdinalIgnoreCase)))
        {
            Console.WriteLine("ESIUR-DOTNET-DEADLINE-OK");
            return;
        }

        var ended = await Call("ended");
        var items = 0;
        try
        {
            await foreach (var item in probe._InvokeStream<int>(Function("ticks"), Array.Empty<object>(), Within(1000)))
                if (item != ++items)
                    throw new InvalidOperationException($"Item {items} of the stream is {item}.");
            throw new InvalidOperationException("The stream did not fail at its deadline.");
        }
        catch (AsyncException ex)
        {
            Exceeded(ex, 1000);
        }
        if (items == 0)
            throw new InvalidOperationException("The stream gave no item before its deadline.");
        await Count("ended", ended + 1);
        Console.WriteLine("ESIUR-DOTNET-DEADLINE-STREAM-OK");

        Console.WriteLine("ESIUR-DOTNET-DEADLINE-OK");
    }
}
