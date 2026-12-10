using Esiur.Core;
using Esiur.Data;
using Esiur.Resource;
using Esiur.Serving;

namespace Esiur.Interop;

// A model served behind a batcher (docs/serving.md). The node hosts it as sys/serving and its
// ServingStatus as sys/serving/status. Clients of other ports call it at once, read the status and
// provoke Busy (52). The batcher is the same for every test while the node runs, so a client
// compares the counters of the status, and Started, before and after.
//
// Options: MaximumBatchSize 4 rows, QueueLimit 2 calls, Concurrency 1, MaximumDelay 0,
// StatusInterval 100 ms.
//
//   Classify(rows: Tensor<Float32>[-1, 4]): Tensor<Float32>[-1, 2]
//                       Priority Normal. For each row: its sum, and the rows of the batch it ran in.
//   ClassifyHigh(rows)  The same, priority High.
//   ClassifyLow(rows)   The same, priority Low.
//   Hold(ms: Int32)     From now on a batch waits before it gives its results, until Release, or
//                       ms milliseconds after this call, whichever comes first.
//   Release()           Lets every batch that waits, and every later one, finish at once.
//   Started(): Int32    The batches the model has started.
//
// What a client can check: calls sent at once while the model is held run in one batch, which
// their second column shows; with one call running and two waiting, a third is refused with an
// Execution error, code 52, "The queue is full: 2 calls are waiting."; a ClassifyHigh then takes
// the place of the newest waiting ClassifyLow, which is refused instead; a call whose deadline
// passes, or that is cancelled, while it waits never starts a batch and counts in cancelled.
[Resource]
public partial class ServingProbe
{
    readonly object gate = new();
    TaskCompletionSource released = Opened();
    int started;

    public ServingProbe()
    {
        Batcher = Esiur.Serving.Batcher.ForTensors<float, float>(Run, new BatcherOptions
        {
            MaximumBatchSize = 4,
            QueueLimit = 2,
            Concurrency = 1,
            StatusInterval = TimeSpan.FromMilliseconds(100),
        });
    }

    internal Batcher<Tensor<float>, Tensor<float>> Batcher { get; }

    async Task<Tensor<float>> Run(Tensor<float> batch, CancellationToken cancellation)
    {
        Interlocked.Increment(ref started);

        Task wait;
        lock (gate)
            wait = released.Task;

        // A batch all of whose calls have ended stops waiting.
        await wait.WaitAsync(cancellation);

        var rows = batch.Shape[0];
        var result = new Tensor<float>(rows, 2);
        for (var row = 0; row < rows; row++)
        {
            float sum = 0;
            for (var i = 0; i < 4; i++)
                sum += batch[row, i];
            result[row, 0] = sum;
            result[row, 1] = rows;
        }

        return result;
    }

    [Export]
    [return: TensorShape(-1, 2)]
    public Task<Tensor<float>> Classify([TensorShape(-1, 4)] Tensor<float> rows, InvocationContext context)
        => Batcher.RunAsync(rows, context);

    [Export]
    [return: TensorShape(-1, 2)]
    public Task<Tensor<float>> ClassifyHigh([TensorShape(-1, 4)] Tensor<float> rows, InvocationContext context)
        => Batcher.RunAsync(rows, context, Priority.High);

    [Export]
    [return: TensorShape(-1, 2)]
    public Task<Tensor<float>> ClassifyLow([TensorShape(-1, 4)] Tensor<float> rows, InvocationContext context)
        => Batcher.RunAsync(rows, context, Priority.Low);

    [Export]
    public void Hold(int ms)
    {
        TaskCompletionSource held;
        lock (gate)
        {
            if (released.Task.IsCompleted)
                released = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            held = released;
        }

        // A client that never releases does not hold the node for ever.
        _ = Task.Delay(Math.Max(ms, 0)).ContinueWith(_ => held.TrySetResult());
    }

    [Export]
    public void Release()
    {
        lock (gate)
            released.TrySetResult();
    }

    [Export]
    public int Started() => Volatile.Read(ref started);

    static TaskCompletionSource Opened()
    {
        var opened = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        opened.SetResult();
        return opened;
    }
}
