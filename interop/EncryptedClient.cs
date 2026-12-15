using System.Text;
using Esiur.Protocol;
using Esiur.Resource;
using Esiur.Security;
using Esiur.Security.Authority;
using Esiur.Security.Authority.Providers;
using Esiur.Security.Cryptography;

namespace Esiur.Interop;

/// <summary>
/// The C# client of interop/encryption.test.ts, with ESIUR_INTEROP_CLIENT_MODE=encrypted: signs in
/// to a TypeScript node with a password over AES-GCM and calls `echo` at sys/secure, so the node's
/// protected Established and the records after it are read by the reference implementation.
/// </summary>
public static class EncryptedClient
{
    sealed class Account : PasswordAuthenticationProvider
    {
        public override byte[] GetSelfCredential(string identity, string domain, string hostname)
            => Encoding.UTF8.GetBytes("interop password");
    }

    public static async Task RunAsync(Uri uri)
    {
        var mode = Enum.Parse<EncryptionMode>(
            Environment.GetEnvironmentVariable("ESIUR_INTEROP_ENCRYPTION_MODE") ?? nameof(EncryptionMode.EncryptWithSessionKey));
        var warehouse = new Warehouse();
        warehouse.RegisterAuthenticationProvider(new Account());
        warehouse.RegisterEncryptionProvider(new AesEncryptionProvider());
        var connection = await warehouse.Get<EpConnection>($"ep://{uri.Authority}", new EpConnectionContext
        {
            AutoReconnect = false,
            WebSocketUri = uri,
            AuthenticationMode = AuthenticationMode.InitializerIdentity,
            AuthenticationProtocol = PasswordAuthenticationProvider.ProtocolName,
            Identity = "accepted",
            Domain = "interop",
            EncryptionMode = mode,
            EncryptionProviders = new[] { AesEncryptionProvider.Name },
        }) ?? throw new InvalidOperationException("The dotnet client could not connect to esiur-ts.");

        if (!connection.Session.EncryptionActive || connection.Session.EncryptionMode != mode)
            throw new InvalidOperationException("The session is not encrypted.");
        var secure = await connection.Get("sys/secure") as EpResource
            ?? throw new InvalidOperationException("sys/secure was not attached.");
        var echo = secure.Instance.Definition.Functions.First(x => x.Name == "echo").Index;
        foreach (var length in new[] { 5, 300_000 })
        {
            var text = new string('x', length);
            if (await secure._Invoke(echo, new object[] { text }) as string != text)
                throw new InvalidOperationException($"echo of {length} characters came back different.");
        }
        Console.WriteLine("ESIUR-DOTNET-ENCRYPTED-OK");
        connection.Destroy();
        await warehouse.Close();
    }
}
