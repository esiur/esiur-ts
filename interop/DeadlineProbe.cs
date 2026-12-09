using Esiur.Core;
using Esiur.Data.Types;
using Esiur.Resource;

namespace Esiur.Interop;

// Call deadlines across runtimes (docs/call-deadline.md). A node of any port that is tested hosts
// these functions as sys/deadline, under the names its own language gives them (Slow here, slow
// on a TypeScript node); a client calls them with deadlines, and asks what became of the calls.
// The counters go on for as long as the node runs, so a client compares them before and after.
//
//   Slow(ms: Int32): Int32    Counts in Started, waits ms milliseconds and returns ms. When its
//                             call is cancelled first, at its deadline, it counts in Cancelled.
//   TimeLeft(): Int32         The milliseconds left of the call's deadline; -1 for none.
//   Ticks(): stream of Int32  A pull stream with no end: 1, 2, 3, ..., one each 20 ms. Counts in
//                             Ended when its source ends.
//   Started(): Int32          The calls of Slow that ran.
//   Cancelled(): Int32        Those that were cancelled.
//   Ended(): Int32            The streams of Ticks that ended.
//
// What a client checks (DeadlineClient.cs, and interop/deadline.test.ts for TypeScript): Slow with
// a deadline shorter than its wait fails with Management, 50, "The deadline of N ms passed." no
// sooner than that, and counts once in Started and in Cancelled; with a longer one it returns;
// TimeLeft is above 0 and at most the deadline, and -1 without one; Ticks with a deadline gives
// items and then fails with the same error, and counts in Ended. A node that serves no streams
// has neither Ticks nor Ended.
[Resource]
public partial class DeadlineProbe
{
    int startedCount, cancelledCount, endedCount;

    [Export]
    public async Task<int> Slow(int ms, InvocationContext context)
    {
        Interlocked.Increment(ref startedCount);
        try
        {
            await Task.Delay(ms, context.CancellationToken);
        }
        catch (OperationCanceledException)
        {
            Interlocked.Increment(ref cancelledCount);
        }
        return ms;
    }

    [Export]
    public int TimeLeft(InvocationContext context)
        => context.TimeLeft is { } left ? (int)Math.Ceiling(left.TotalMilliseconds) : -1;

    [Export]
    public async IAsyncEnumerable<int> Ticks(InvocationContext context)
    {
        try
        {
            for (var i = 1; ; i++)
            {
                await Task.Delay(20, context.CancellationToken);
                yield return i;
            }
        }
        finally
        {
            Interlocked.Increment(ref endedCount);
        }
    }

    [Export]
    public int Started() => Volatile.Read(ref startedCount);

    [Export]
    public int Cancelled() => Volatile.Read(ref cancelledCount);

    [Export]
    public int Ended() => Volatile.Read(ref endedCount);
}
