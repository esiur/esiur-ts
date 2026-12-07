using Esiur.Data;
using Esiur.Data.Types;
using Esiur.Protocol;
using Esiur.Resource;
using Esiur.Security.Authority;
using Esiur.Security.Permissions;

namespace Esiur.Interop;

// A tensor that does not fit the packets of a peer with small limits, read in regions and
// in chunks and written in regions (docs/tensor-large.md, docs/tensor-region-writes.md). The
// TypeScript side is interop/tensor-large.test.ts.
[Resource]
public partial class LargeTensorProbe
{
    public const int Rows = 64;
    public const int Columns = 256;

    // 65536 bytes: above the allocation limit the test gives its client.
    [Export, RegionWritable]
    Tensor<float> weights = NewWeights();

    // Writable as a whole, and not by regions.
    [Export]
    Tensor<float> plain = new Tensor<float>(2, 3);

    // Element i of new weights is i / 2: every element differs from its neighbours.
    static Tensor<float> NewWeights()
    {
        var next = new Tensor<float>(Rows, Columns);
        for (var i = 0; i < next.Length; i++)
            next.Span[i] = i * 0.5f;
        return next;
    }

    // Replaces the tensor and publishes it whole, so that a test starts from a known state.
    [Export]
    public void Reset() => Weights = NewWeights();

    // Changes rows in place and publishes only them.
    [Export]
    public void FillRows(int row, int count, float value)
    {
        weights.Span.Slice(row * Columns, count * Columns).Fill(value);
        Instance.ModifiedRegion(nameof(Weights), new[] { row, 0 }, new[] { count, Columns });
    }

    // One row as the node holds it: small enough for any peer.
    [Export]
    public float[] Row(int row) => weights.Span.Slice(row * Columns, Columns).ToArray();

    // The sum of row r times (r + 1), over all rows: a tensor that differs in one row gives another.
    [Export]
    public double Checksum()
    {
        var sum = 0d;
        for (var i = 0; i < weights.Length; i++)
            sum += (double)weights.Span[i] * (i / Columns + 1);
        return sum;
    }
}

// Lets a client set properties of the resource it is added to, which a region write needs.
public sealed class AllowPropertySetPermissions : IPermissionsManager
{
    public Map<string, object> Settings { get; } = new();

    public Ruling Applicable(
        IResource resource,
        Session session,
        ActionType action,
        MemberDef member,
        object inquirer = null!)
        => action == ActionType.SetProperty ? Ruling.Allowed : Ruling.DontCare;

    public bool Initialize(Map<string, object> settings, IResource resource) => true;
}
