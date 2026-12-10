using Esiur.Data;
using Esiur.Data.Types;
using Esiur.Protocol;

namespace Esiur.Interop;

// The C# client of a TypeScript node that hosts sys/quantized (interop/server.test.ts): FP8 tensor
// properties, a QuantizedTensor property, negateAndDouble(QuantizedTensor) and broken(), whose
// result breaks rule 3 (docs/tensor-quantized.md, "Conformance", "Live exchange"). The node leases
// results above 1024 bytes, and this client leases arguments above 1024 bytes.
public static class QuantizedClient
{
    public static async Task RunAsync(EpConnection connection)
    {
        connection.InlineTensorLimit = 1024;
        var probe = await connection.Get("sys/quantized") as EpResource
            ?? throw new InvalidOperationException("The quantized resource of the node was not attached.");
        var definition = probe.Instance.Definition;
        ushort Function(string name) => definition.GetFunctionDefByName(name).Index;
        object? Property(string name)
        {
            probe.TryGetPropertyValue(definition.GetPropertyDefByName(name).Index, out var value);
            return value;
        }

        // The record is the built-in definition, known without a fetch.
        if (definition.GetPropertyDefByName("weights").ValueType is not TruTypeDef { TypeDef: var declared }
            || !ReferenceEquals(declared, WellKnownTypeDefs.QuantizedTensor)
            || definition.GetFunctionDefByName("negateAndDouble").Arguments[0].Type is not TruTypeDef { TypeDef: var argument }
            || !ReferenceEquals(argument, WellKnownTypeDefs.QuantizedTensor))
            throw new InvalidOperationException("The node's QuantizedTensor members are not the built-in definition.");

        // FP8 properties, as the bits they have.
        if (Property("small") is not Tensor<Float8E4M3> small
            || !small.ToArray().Select(x => x.Bits).SequenceEqual(new byte[] { 0x38, 0xC0, 0x7E, 0x7F, 0x01, 0x80 }))
            throw new InvalidOperationException("The Float8E4M3 property did not arrive as its bits.");
        if (Property("wide") is not Tensor<Float8E5M2> wide
            || !wide.ToArray().Select(x => x.Bits).SequenceEqual(new byte[] { 0x3C, 0xC0, 0x7B, 0x7C, 0x7E, 0x01 }))
            throw new InvalidOperationException("The Float8E5M2 property did not arrive as its bits.");

        // The QuantizedTensor property: the first example under "Bytes".
        if (Property("weights") is not QuantizedTensor weights || weights.Blocks is not [1, 0]
            || !weights.Dequantize().ToArray().SequenceEqual(new[] { 0.5f, -1f, 1.5f, -1f, 1.25f, -1.5f }))
            throw new InvalidOperationException("The QuantizedTensor property did not arrive.");
        Console.WriteLine("ESIUR-DOTNET-QUANTIZED-PROPERTIES-OK");

        // Negated and doubled: 1, NaN, -0, the largest finite value and the smallest subnormal.
        var e4m3 = new QuantizedTensor
        {
            Scale = new Tensor<float>(new[] { 0.25f }, Array.Empty<int>()),
            Values = new Tensor<Float8E4M3>(new byte[] { 0x38, 0x7F, 0x80, 0x7E, 0x01 }.Select(Float8E4M3.FromBits).ToArray(), 5),
        };
        if (await probe._Invoke(Function("negateAndDouble"), new object[] { e4m3 }) is not QuantizedTensor e4m3Result
            || e4m3Result.Values is not Tensor<Float8E4M3> e4m3Values
            || !e4m3Values.ToArray().Select(x => x.Bits).SequenceEqual(new byte[] { 0xB8, 0xFF, 0x00, 0xFE, 0x81 })
            || !((Tensor<float>)e4m3Result.Scale!).ToArray().SequenceEqual(new[] { 0.5f }) || e4m3Result.Blocks != null)
            throw new InvalidOperationException("The Float8E4M3 record did not come back negated and doubled.");

        var e5m2 = new QuantizedTensor
        {
            Blocks = QuantizedTensor.PerAxis(2, 1),
            Scale = new Tensor<float>(new[] { 0.5f, 3f, 0.125f, 7f, 1.5f }, 5),
            Values = new Tensor<Float8E5M2>(new byte[] { 0x3C, 0x7E, 0x80, 0x7B, 0x01 }.Select(Float8E5M2.FromBits).ToArray(), 1, 5),
        };
        if (await probe._Invoke(Function("negateAndDouble"), new object[] { e5m2 }) is not QuantizedTensor e5m2Result
            || e5m2Result.Values is not Tensor<Float8E5M2> e5m2Values
            || !e5m2Values.ToArray().Select(x => x.Bits).SequenceEqual(new byte[] { 0xBC, 0xFE, 0x00, 0xFB, 0x81 })
            || !((Tensor<float>)e5m2Result.Scale!).ToArray().SequenceEqual(new[] { 1f, 6f, 0.25f, 14f, 3f }) || e5m2Result.Blocks is not [0, 1])
            throw new InvalidOperationException("The Float8E5M2 record did not come back negated and doubled.");
        Console.WriteLine("ESIUR-DOTNET-QUANTIZED-FP8-OK");

        // Per-channel Int8 above the inline limit: Values is leased as an argument (position 6)
        // and as a result (position 8), and arrives validated and loaded.
        var rows = 64;
        var columns = 64;
        var perChannel = new QuantizedTensor
        {
            Blocks = QuantizedTensor.PerAxis(2, 0),
            Scale = new Tensor<float>(Enumerable.Range(0, rows).Select(i => 1f / (i + 1)).ToArray(), rows),
            Values = new Tensor<sbyte>(Enumerable.Range(0, rows * columns).Select(i => (sbyte)(i % 255 - 127)).ToArray(), rows, columns),
        };
        // The node reads the argument's Values from this client: its GetLeaseRegion requests are
        // the only requests a node makes of a caller during a call.
        connection.EnableRuntimeMetrics();
        var requestsBefore = connection.GetRuntimeMetrics().ReceivedRequests;
        if (await probe._Invoke(Function("negateAndDouble"), new object[] { perChannel }) is not QuantizedTensor channels
            || channels.Values is not Tensor<sbyte> channelValues
            || !channelValues.Shape.ToArray().SequenceEqual(new[] { rows, columns })
            || !channelValues.ToArray().SequenceEqual(((Tensor<sbyte>)perChannel.Values).ToArray())
            || !((Tensor<float>)channels.Scale!).ToArray().SequenceEqual(((Tensor<float>)perChannel.Scale).ToArray().Select(x => x * 2)))
            throw new InvalidOperationException("The leased per-channel record did not come back.");
        if (connection.GetRuntimeMetrics().ReceivedRequests <= requestsBefore)
            throw new InvalidOperationException("The per-channel argument was not leased: the node read nothing from this client.");

        // The same result under the handle API, made whole by FromLeased.
        if (await probe._InvokeLeased(Function("negateAndDouble"), new object[] { perChannel }) is not LeasedRecord leased
            || leased["Values"] is not TensorLease handle)
            throw new InvalidOperationException("The leased record did not come with a handle.");
        var whole = await QuantizedTensor.FromLeased(leased);
        handle.Release();
        if (whole.Values is not Tensor<sbyte> wholeValues
            || !wholeValues.ToArray().SequenceEqual(((Tensor<sbyte>)perChannel.Values).ToArray()))
            throw new InvalidOperationException("FromLeased did not load the record.");
        Console.WriteLine("ESIUR-DOTNET-QUANTIZED-LEASED-OK");

        // A result that breaks its own rules is answered as an execution error by the node.
        try
        {
            await probe._Invoke(Function("broken"), Array.Empty<object>());
            throw new InvalidOperationException("The node sent a record that breaks rule 3.");
        }
        catch (Esiur.Core.AsyncException error) when (error.Type == Esiur.Core.ErrorType.Exception
            && error.Code == Esiur.Core.ExceptionCode.RuntimeException
            && error.Message == "QuantizedTensor `Scale` must not be null.")
        {
        }

        Console.WriteLine("ESIUR-DOTNET-QUANTIZED-OK");
    }
}
