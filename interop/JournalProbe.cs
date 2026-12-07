using Esiur.Data;
using Esiur.Resource;

namespace Esiur.Interop;

// A tensor property that keeps a history (docs/tensor-type.md, "Journaling region updates"). The
// TypeScript side is interop/tensor-journal.test.ts. The store this resource is put into keeps
// four journal entries of a resource (see Program.cs), so that a test reaches the state before
// the reachable range.
[Resource]
public partial class JournalProbe
{
    // Element i of a new trail is i.
    [Export]
    [Historical]
    [TensorShape(-1, 2)]
    Tensor<float> trail = NewTrail(2);

    // Not historical: its changes take revisions and leave nothing in the journal.
    [Export]
    Tensor<float> scratch = new Tensor<float>(2);

    static Tensor<float> NewTrail(int rows)
    {
        var next = new Tensor<float>(rows, 2);
        for (var i = 0; i < next.Length; i++)
            next.Span[i] = i;
        return next;
    }

    // Replaces the trail and publishes it whole: a whole value in the journal.
    [Export]
    public void ResetTrail(int rows) => Trail = NewTrail(rows);

    // Changes one row in place and publishes only that row: a region in the journal.
    [Export]
    public void SetTrailRow(int row, float value)
    {
        trail.Span.Slice(row * 2, 2).Fill(value);
        Instance.ModifiedRegion(nameof(Trail), new[] { row, 0 }, new[] { 1, 2 });
    }

    // A region of the property that keeps no history.
    [Export]
    public void FillScratch(float value)
    {
        scratch.Span.Fill(value);
        Instance.ModifiedRegion(nameof(Scratch), new[] { 0 }, new[] { 2 });
    }

    [Export, Historical]
    public event ResourceEventHandler<string>? Marked;

    [Export]
    public void Mark(string message) => Marked?.Invoke(message);
}
