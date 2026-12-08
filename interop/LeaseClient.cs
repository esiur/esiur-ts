using Esiur.Data;
using Esiur.Protocol;

namespace Esiur.Interop;

// The C# client of a node that hosts sys/lease with total(Tensor<Float32>) and
// ramp(rows, columns), whose element i is i, and leases results above 1024 bytes
// (docs/tensor-arguments.md). This client leases arguments above 1024 bytes. Used by the default
// client mode against esiur-ts (interop/server.test.ts) and by the "lease" mode against the other
// ports (esiur-python tests/test_interop_dotnet.py, esiur-go ep/dotnet_interop_test.go).
public static class LeaseClient
{
    public static async Task RunAsync(EpConnection connection)
    {
        connection.InlineTensorLimit = 1024;
        var lease = await connection.Get("sys/lease") as EpResource
            ?? throw new InvalidOperationException("The lease resource of the node was not attached.");
        ushort LeaseFunction(string name) => lease.Instance.Definition.GetFunctionDefByName(name).Index;
        var counting = new Tensor<float>(Enumerable.Range(0, 64 * 64).Select(i => (float)i).ToArray(), 64, 64);
        const double triangle = 64 * 64 * (64 * 64 - 1) / 2.0;
        if (Convert.ToDouble(await lease._Invoke(LeaseFunction("total"), new object[] { counting })) != triangle)
            throw new InvalidOperationException("The node did not read the leased argument.");
        Console.WriteLine("ESIUR-DOTNET-LEASE-ARGUMENT-OK");
        if (await lease._Invoke(LeaseFunction("ramp"), new object[] { 64, 64 }) is not Tensor<float> ramp
            || !ramp.Shape.SequenceEqual(new[] { 64, 64 }) || !ramp.Span.SequenceEqual(counting.Span))
            throw new InvalidOperationException("The leased result of the node was not loaded.");
        Console.WriteLine("ESIUR-DOTNET-LEASE-RESULT-OK");
        // The handle API: a region read, then the handle returned to its owner, which reads nothing.
        var handle = await lease._InvokeLeased(LeaseFunction("ramp"), new object[] { 64, 64 }) as TensorLease
            ?? throw new InvalidOperationException("The leased result did not come as a handle.");
        var corner = await handle.GetRegion(new[] { 1, 1 }, new[] { 1, 2 }) as Tensor<float>;
        if (corner == null || corner.Span[0] != 65 || corner.Span[1] != 66)
            throw new InvalidOperationException("The region of the handle was not read.");
        if (Convert.ToDouble(await lease._Invoke(LeaseFunction("total"), new object[] { handle })) != triangle
            || handle.IsLoaded)
            throw new InvalidOperationException("The handle was not returned to the node.");
        handle.Release();
        Console.WriteLine("ESIUR-DOTNET-LEASE-OK");
    }
}
