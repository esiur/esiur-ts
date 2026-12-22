using Esiur.Interop;
using Esiur.Protocol;
using Esiur.Resource;
using Esiur.Stores;
using Esiur.Data;
using Esiur.Data.Types;
using Esiur.Security.Authority.Providers;
using Esiur.Security.Cryptography;

if (Environment.GetEnvironmentVariable("ESIUR_INTEROP_JOURNAL_PORT") is { Length: > 0 } journalPort)
{
    var pageSize = int.TryParse(Environment.GetEnvironmentVariable("ESIUR_INTEROP_JOURNAL_PAGE"), out var size) ? size : 1000;
    await JournalServer.RunAsync(ushort.Parse(journalPort), pageSize);
    return;
}

var clientEndpoint =Environment.GetEnvironmentVariable("ESIUR_INTEROP_CLIENT_ENDPOINT");
if (!string.IsNullOrWhiteSpace(clientEndpoint))
{
    var uri = new Uri(clientEndpoint);
    // interop/encryption.test.ts: an encrypted password session.
    if (Environment.GetEnvironmentVariable("ESIUR_INTEROP_CLIENT_MODE") == "encrypted")
    {
        await EncryptedClient.RunAsync(uri);
        return;
    }
    // interop/ppap.test.ts: a PPAP password session.
    if (Environment.GetEnvironmentVariable("ESIUR_INTEROP_CLIENT_MODE") == "ppap")
    {
        await PpapClient.RunAsync(uri);
        return;
    }
    var clientWarehouse = new Warehouse();
    // interop/tensor-large.test.ts: a client that cannot take the node's tensor in one value.
    var largeTensors = Environment.GetEnvironmentVariable("ESIUR_INTEROP_CLIENT_MODE") == "large";
    if (largeTensors)
        clientWarehouse.Configuration.Parser.MaximumAllocationSize = LargeTensorClient.AllocationLimit;
    // interop/server.test.ts: ragged tensors, with a client that takes 16 KiB in one value.
    var raggedTensors = Environment.GetEnvironmentVariable("ESIUR_INTEROP_CLIENT_MODE") == "ragged";
    if (raggedTensors)
        clientWarehouse.Configuration.Parser.MaximumAllocationSize = RaggedClient.AllocationLimit;
    var context = new EpConnectionContext
    {
        AutoReconnect = false,
        WebSocketUri = uri,
    };
    Console.WriteLine($"ESIUR-DOTNET-CLIENT-CONNECTING {uri}");
    var connection = await clientWarehouse.Get<EpConnection>($"ep://{uri.Authority}", context);
    if (connection is null)
        throw new InvalidOperationException("The dotnet client could not connect to esiur-ts.");

    if (largeTensors)
    {
        await LargeTensorClient.RunAsync(connection);
        connection.Destroy();
        await clientWarehouse.Close();
        return;
    }

    // Ragged tensors only (docs/tensor-ragged.md).
    if (raggedTensors)
    {
        await RaggedClient.RunAsync(connection);
        connection.Destroy();
        await clientWarehouse.Close();
        return;
    }

    // Call deadlines only (docs/call-deadline.md).
    if (Environment.GetEnvironmentVariable("ESIUR_INTEROP_CLIENT_MODE") == "deadline")
    {
        await DeadlineClient.RunAsync(connection);
        connection.Destroy();
        await clientWarehouse.Close();
        return;
    }

    // Records only, through a relay of another port.
    if (Environment.GetEnvironmentVariable("ESIUR_INTEROP_CLIENT_MODE") == "records")
    {
        await RecordClient.RunAsync(connection);
        connection.Destroy();
        await clientWarehouse.Close();
        return;
    }

    // Streams only, of a node of another port or through a relay of one (docs/stream-items.md).
    if (Environment.GetEnvironmentVariable("ESIUR_INTEROP_CLIENT_MODE") == "streams")
    {
        await StreamClient.RunAsync(connection);
        connection.Destroy();
        await clientWarehouse.Close();
        return;
    }

    // Static functions only, through a relay of another port.
    if (Environment.GetEnvironmentVariable("ESIUR_INTEROP_CLIENT_MODE") == "static")
    {
        await StaticClient.RunAsync(connection);
        connection.Destroy();
        await clientWarehouse.Close();
        return;
    }

    // Leased arguments and results only, against a node of another port.
    if (Environment.GetEnvironmentVariable("ESIUR_INTEROP_CLIENT_MODE") == "lease")
    {
        await LeaseClient.RunAsync(connection);
        connection.Destroy();
        await clientWarehouse.Close();
        return;
    }

    // FP8 tensors and the QuantizedTensor record only, against a node of another port.
    if (Environment.GetEnvironmentVariable("ESIUR_INTEROP_CLIENT_MODE") == "quantized")
    {
        await QuantizedClient.RunAsync(connection);
        connection.Destroy();
        await clientWarehouse.Close();
        return;
    }

    Console.WriteLine("ESIUR-DOTNET-CLIENT-QUERYING sys/parent");
    var children = await connection.Query("sys/parent");
    if (children.Length != 1 || (children[0] as EpResource)?.ResourceLink != "sys/parent/kid")
        throw new InvalidOperationException("The dotnet client did not auto-attach the queried TS child.");

    Console.WriteLine($"ESIUR-DOTNET-CLIENT-OK {(children[0] as EpResource).ResourceLink}");

    var metadataResource = await connection.Get("sys/metadata") as EpResource
        ?? throw new InvalidOperationException("The TypeScript metadata resource was not attached.");
    var definition = metadataResource.ResourceDefinition;
    if (definition.Name != "Interop.TypeScript.MetadataResource"
        || definition.Version != 6
        || definition.Usage != "Validate TypeScript hosted metadata"
        || definition.Description != "TS TypeDef fixture"
        || definition.Example?.ToString() != "sys/metadata"
        || definition.Category != "Conformance"
        || definition.Since != "3.1")
        throw new InvalidOperationException("The TypeScript TypeDef metadata did not survive the wire.");

    var property = definition.Properties.Single(x => x.Name == "value");
    if (!property.ReadOnly || !property.Historical || !property.Deprecated
        || property.DeprecationMessage != "Use currentValue"
        || property.Description != "Current test value"
        || property.Usage != "Read this value"
        || property.Unit != "items"
        || Convert.ToInt32(property.Minimum) != 0
        || Convert.ToInt32(property.Maximum) != 10
        || property.Pattern != "^[0-9]+$"
        || property.Format != "N0"
        || property.OrderingControl != OrderingControl.LatestOnly
        || Convert.ToInt32(property.DefaultValue) != 7)
        throw new InvalidOperationException("The TypeScript property metadata did not survive the wire.");

    var function = definition.Functions.Single(x => x.Name == "echo");
    if (!function.ReadOnly || !function.Idempotent || !function.Cancellable
        || !function.Deprecated || function.DeprecationMessage != "Use echoV2"
        || function.Description != "Echo a message"
        || function.Effects != OperationEffects.External
        || function.Arguments.Length != 1
        || !function.Arguments[0].Optional
        || function.Arguments[0].DefaultValue?.ToString() != "hello")
        throw new InvalidOperationException("The TypeScript function metadata did not survive the wire.");

    var eventDefinition = definition.Events.Single(x => x.Name == "changed");
    if (!eventDefinition.AutoDelivered || !eventDefinition.Historical
        || !eventDefinition.Deprecated || eventDefinition.Description != "Value changed"
        || eventDefinition.OrderingControl != OrderingControl.Relaxed)
        throw new InvalidOperationException("The TypeScript event metadata did not survive the wire.");

    Console.WriteLine($"ESIUR-DOTNET-TYPEDEF-OK {definition.Name}");

    // BFloat16 from a TypeScript node, both ways (docs/tensor-bfloat16.md).
    var brain = await connection.Get("sys/brain") as EpResource
        ?? throw new InvalidOperationException("The TypeScript BFloat16 resource was not attached.");
    static ushort[] BitsOf(object value) => value is Tensor<BFloat16> tensor
        ? tensor.Span.ToArray().Select(x => x.Bits).ToArray()
        : throw new InvalidOperationException($"Expected a Tensor<BFloat16>, received {value?.GetType().Name ?? "null"}.");
    if (!brain.TryGetPropertyValue(brain.Instance.Definition.GetPropertyDefByName("weights").Index, out var weights)
        || !BitsOf(weights).SequenceEqual(new ushort[] { 0x3F80, 0x7FC5, 0x8001 }))
        throw new InvalidOperationException("The BFloat16 property did not arrive as its bits.");
    // 1, -2, a NaN with payload, the smallest subnormal, -0 and the largest finite value.
    var input = new Tensor<BFloat16>(
        new ushort[] { 0x3F80, 0xC000, 0x7FC5, 0x0001, 0x8000, 0x7F7F }.Select(BFloat16.FromBits).ToArray(), 2, 3);
    var doubled = await brain._Invoke(brain.Instance.Definition.GetFunctionDefByName("twice").Index, new object[] { input });
    if (doubled is not Tensor<BFloat16> doubledTensor || !doubledTensor.Shape.SequenceEqual(new[] { 2, 3 })
        || !BitsOf(doubled).SequenceEqual(new ushort[] { 0x4000, 0xC080, 0x7FC5, 0x0002, 0x8000, 0x7F80 }))
        throw new InvalidOperationException("The BFloat16 tensor did not come back doubled with its NaN intact.");
    Console.WriteLine("ESIUR-DOTNET-BFLOAT16-OK");

    // FP8 tensors and the QuantizedTensor record with a TypeScript node (docs/tensor-quantized.md).
    await QuantizedClient.RunAsync(connection);

    // Tensors above the limits both ways with a TypeScript node (docs/tensor-arguments.md).
    await LeaseClient.RunAsync(connection);
    connection.Destroy();
    await clientWarehouse.Close();
    return;
}

// A standalone Esiur (C#) server for the TypeScript interop test. It uses the
// Esiur default port unless the caller supplies an isolated test port.
// AllowUnauthorizedAccess lets the TS client complete the anonymous handshake.
var configuredPort = Environment.GetEnvironmentVariable("ESIUR_INTEROP_PORT");
var server = new EpServer
{
    AllowUnauthorizedAccess = true,
    // interop/client-gaps.test.ts signs in with a password (LoginProbeProvider);
    // interop/session-token.test.ts with a password and then a session token.
    // interop/ppap.test.ts with PPAP.
    AllowedAuthenticationProviders = new[]
    {
        LoginProbeProvider.ProtocolName,
        SessionTokenAuthenticationProvider.ProtocolName,
        Esiur.Security.Authority.Providers.Ppap.PpapProtocol.Name,
    },
    // interop/encryption.test.ts and file-transfer.test.ts open encrypted sessions. Allowed,
    // not required: every other client connects in the clear.
    AllowedEncryptionProviders = new[] { AesEncryptionProvider.Name },
};
if (!string.IsNullOrWhiteSpace(configuredPort))
{
    if (!ushort.TryParse(configuredPort, out var port) || port == 0)
        throw new InvalidOperationException("ESIUR_INTEROP_PORT must be from 1 through 65535.");
    server.Port = port;
}

var wh = new Warehouse();
// interop/client-gaps.test.ts: a password account whose Login is refused. Anonymous clients
// still connect, as AllowUnauthorizedAccess allows.
wh.RegisterAuthenticationProvider(new LoginProbeProvider());
wh.RegisterEncryptionProvider(new AesEncryptionProvider());
// interop/ppap.test.ts: a PPAP password account and a static key.
wh.RegisterAuthenticationProvider(PpapClient.Provider());
// interop/session-token.test.ts: session tokens kept in memory, with the default options. The
// main server lists SessionToken; the plain one below does not.
wh.RegisterAuthenticationProvider(new SessionTokenAuthenticationProvider(new InMemorySessionTokenStore()));
// Every interop client connects from 127.0.0.1, and the whole suite opens more than the
// default 120 connections a minute from one address: lift the per-address limits.
wh.Configuration.Connections.MaximumConnectionAttemptsPerIpAddress = 0;
wh.Configuration.Connections.MaximumConnectionsPerIpAddress = 0;
await wh.Put("sys", new MemoryStore());
await wh.Put("sys/server", server);
// A node without session tokens on the same warehouse: its server does not allow token-sha3-v1,
// so it does not list SessionToken and answers Token with NotSupported.
if (Environment.GetEnvironmentVariable("ESIUR_INTEROP_PLAIN_PORT") is { Length: > 0 } plainPort)
    await wh.Put("sys/plain-server", new EpServer
    {
        Port = ushort.Parse(plainPort),
        AllowUnauthorizedAccess = true,
        AllowedAuthenticationProviders = new[] { LoginProbeProvider.ProtocolName },
    });
await wh.Put("sys/session", new SessionProbe());
await wh.Put("sys/hello", new Hello());
await wh.Put("sys/hello/kid", new Hello());
await wh.Put("sys/tensor", new TensorProbe());
// FP8 tensors and QuantizedTensor records: interop/tensor.test.ts.
await wh.Put("sys/quantized", new QuantizedProbe());
// Leased arguments and results: interop/tensor-calls.test.ts.
await wh.Put("sys/lease", new LeaseProbe());
// For interop/deadline.test.ts, which runs beside interop/tensor-calls.test.ts: each counts its own calls.
await wh.Put("sys/cancelled-lease", new LeaseProbe());
// Files as leased UInt8 tensors: interop/file-transfer.test.ts.
await wh.Put("sys/file", new FileLeaseProbe());
// The node of esiur-dotnet docs/file-transfer.md, "Facts for the other libraries": FileProbe.cs is
// that file as it is. It keeps its files in %TEMP%\esiur-file-probe-{guid}; run.mjs removes them.
await wh.Put("sys/files", new FileProbe());
// A tensor above the limits of the client of interop/tensor-large.test.ts, which also writes
// regions of it: a region write needs the permission to set the property.
var large = await wh.Put("sys/large", new LargeTensorProbe());
var allowPropertySet = new AllowPropertySetPermissions();
wh.RegisterManager(allowPropertySet);
large.Instance.Managers.Add(allowPropertySet);
// Ragged tensors: interop/tensor-ragged.test.ts, which also writes rows of them.
var ragged = await wh.Put("sys/ragged", new RaggedProbe());
ragged.Instance.Managers.Add(allowPropertySet);
// Call deadlines: interop/deadline.test.ts.
await wh.Put("sys/deadline", new DeadlineProbe());
// For interop/relay.test.ts, which runs beside interop/deadline.test.ts: each counts its own calls.
await wh.Put("sys/relayed-deadline", new DeadlineProbe());
await wh.Put("sys/static", new StaticProbe());
await wh.Put("sys/records", new RecordProbe());
// Items of every kind: interop/stream-items.test.ts.
await wh.Put("sys/stream", new StreamProbe());
// A connection that dies without closing: interop/keep-alive.test.ts.
await wh.Put("sys/alive", new KeepAliveProbe());
// A model served behind a batcher, and its status: docs/serving.md, ServingProbe.cs.
var serving = await wh.Put("sys/serving", new ServingProbe());
await wh.Put("sys/serving/status", serving.Batcher.Status);
// A second store, which keeps four journal entries of a resource: interop/tensor-journal.test.ts
// reads the state of a tensor before and after the oldest of them.
await wh.Put("hist", new MemoryStore(new ResourceJournalBuffer(4)));
await wh.Put("hist/journal", new JournalProbe());
// Arguments encoded by their declared types, property writes, the error texts of a failed call
// and attach, a property the client may not read, and more references in one reply than the
// pending-attach limit: interop/arguments.test.ts.
var argumentProbe = await wh.Put("sys/args", new ArgumentProbe());
var argumentPermissions = new ArgumentProbePermissions();
wh.RegisterManager(argumentPermissions);
argumentProbe.Instance.Managers.Add(argumentPermissions);
var argumentChildren = new ArgumentChild[200];
for (var i = 0; i < argumentChildren.Length; i++)
    argumentChildren[i] = await wh.Put($"sys/args/children/{i}", new ArgumentChild { Index = i });
// Each even child refers to the odd one after it: an attach within a chain.
for (var i = 0; i + 1 < argumentChildren.Length; i += 2)
    argumentChildren[i].Next = argumentChildren[i + 1];
argumentProbe.SetChildren(argumentChildren);
await wh.Put("sys/broken", new BrokenProbe());
var flowGraph = FlowGraphFixture.Create();
await wh.Put("sys/workspace", flowGraph.Workspace);
foreach (var block in flowGraph.Blocks)
    await wh.Put($"sys/workspace/flows/{block.FlowId}/blocks/{block.BlockId}", block);
await wh.Open();

Console.WriteLine($"ESIUR-INTEROP-READY {server.Port}");

await Task.Delay(-1);
