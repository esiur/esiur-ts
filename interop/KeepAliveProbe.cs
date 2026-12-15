using Esiur.Resource;

/// <summary>
/// For interop/keep-alive.test.ts: a property and an event to see whether a restored connection
/// still hears them, a call that never ends, and one that holds the thread it is invoked on.
/// </summary>
[Resource]
public partial class KeepAliveProbe
{
    [Export] int ticks;

    [Export] public event ResourceEventHandler<int>? Ticked;

    [Export]
    public int Tick()
    {
        Ticks++;
        Ticked?.Invoke(Ticks);
        return Ticks;
    }

    [Export]
    public async Task<int> Never()
    {
        await Task.Delay(-1);
        return 0;
    }

    /// <summary>Synchronous on purpose: the node reads nothing more of the connection meanwhile.</summary>
    [Export]
    public int Hold(int milliseconds)
    {
        Thread.Sleep(milliseconds);
        return milliseconds;
    }
}
