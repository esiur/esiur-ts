using System.Text;
using Esiur.Core;
using Esiur.Security.Authority;
using Esiur.Security.Authority.Providers;

namespace Esiur.Interop;

/// <summary>
/// interop/client-gaps.test.ts: password accounts whose handshake succeeds, where
/// <see cref="Login"/> accepts `accepted` and refuses `refused`, so the TypeScript client can show
/// what a Login refusal looks like.
/// </summary>
public class LoginProbeProvider : PasswordAuthenticationProvider
{
    public static readonly byte[] Password = Encoding.UTF8.GetBytes("interop password");
    static readonly byte[] Salt = { 4, 5, 6 };

    public override PasswordHash GetHostedAccountCredential(string identity, string domain)
    {
        if (identity == "accepted" || identity == "refused")
        {
            var material = new byte[Password.Length + Salt.Length];
            Buffer.BlockCopy(Password, 0, material, 0, Password.Length);
            Buffer.BlockCopy(Salt, 0, material, Password.Length, Salt.Length);
            return new PasswordHash(PasswordAuthenticationHandler.ComputeSha3(material), Salt);
        }
        return base.GetHostedAccountCredential(identity, domain);
    }

    public override AsyncReply<bool> Login(Session session)
        => new AsyncReply<bool>(session.RemoteIdentity != "refused");
}
