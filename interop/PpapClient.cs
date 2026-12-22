using Esiur.Protocol;
using Esiur.Resource;
using Esiur.Security;
using Esiur.Security.Authority;
using Esiur.Security.Authority.Providers.Ppap;
using Esiur.Security.Cryptography;

namespace Esiur.Interop;

/// <summary>
/// The C# side of interop/ppap.test.ts. As a client, with ESIUR_INTEROP_CLIENT_MODE=ppap, it
/// signs in to a TypeScript node with a PPAP password identity, twice, so that the registration
/// the first session left is the one the second is verified against, and calls `echo` at
/// sys/secure. <see cref="Provider"/> is what the C# node verifies TypeScript clients against.
/// </summary>
public static class PpapClient
{
    public const string Domain = "interop";
    public const string Identity = "ppap-user";
    public const string Password = "interop ppap password";
    public const string StaticIdentity = "ppap-device";

    // The least the profile allows, so that a derivation takes a few milliseconds.
    public static readonly PpapKdfProfile Profile =
        new PpapKdfProfile(PpapKdfProfile.Argon2Version13, 8 * 1024, 1, 1);

    /// <summary>The provider of the C# node: one password account, and one static key made from a fixed seed.</summary>
    public static PpapAuthenticationProvider Provider()
    {
        var registrations = new InMemoryPpapRegistrationStore();
        registrations.AddOrUpdate(Domain,
            PpapRegistrationRecord.FromPassword(Domain, Identity, Password, 1, null, Profile));
        // A static identity both tests make from the same seed, bytes 0 to 63. A key for tests only.
        var seed = Enumerable.Range(0, 64).Select(i => (byte)i).ToArray();
        var publicKey = Org.BouncyCastle.Crypto.Parameters.MLKemPrivateKeyParameters
            .FromSeed(Org.BouncyCastle.Crypto.Parameters.MLKemParameters.ml_kem_768, seed)
            .GetPublicKeyEncoded();
        registrations.AddOrUpdate(Domain, new PpapRegistrationRecord(
            1, StaticIdentity, PpapIdentityKind.StaticMlKem, Array.Empty<byte>(), publicKey));
        return new PpapAuthenticationProvider(null, registrations);
    }

    public static async Task RunAsync(Uri uri)
    {
        for (var session = 1; session <= 2; session++)
        {
            var warehouse = new Warehouse();
            using var identity = PpapLocalIdentity.FromPassword(Identity, Password, Profile);
            warehouse.RegisterAuthenticationProvider(new PpapAuthenticationProvider(identity));
            warehouse.RegisterEncryptionProvider(new AesEncryptionProvider());
            var connection = await warehouse.Get<EpConnection>($"ep://{uri.Authority}", new EpConnectionContext
            {
                AutoReconnect = false,
                WebSocketUri = uri,
                AuthenticationMode = AuthenticationMode.InitializerIdentity,
                AuthenticationProtocol = PpapProtocol.Name,
                Identity = Identity,
                Domain = Domain,
                EncryptionMode = EncryptionMode.EncryptWithSessionKey,
                EncryptionProviders = new[] { AesEncryptionProvider.Name },
            }) ?? throw new InvalidOperationException("The dotnet client could not connect to esiur-ts.");

            if (!connection.Session.EncryptionActive)
                throw new InvalidOperationException("The session is not encrypted.");
            var secure = await connection.Get("sys/secure") as EpResource
                ?? throw new InvalidOperationException("sys/secure was not attached.");
            var echo = secure.Instance.Definition.Functions.First(x => x.Name == "echo").Index;
            var text = $"session {session}";
            if (await secure._Invoke(echo, new object[] { text }) as string != text)
                throw new InvalidOperationException("echo came back different.");
            connection.Destroy();
            await warehouse.Close();
        }
        Console.WriteLine("ESIUR-DOTNET-PPAP-OK");
    }
}
