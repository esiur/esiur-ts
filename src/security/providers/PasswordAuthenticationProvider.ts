import { AsyncReply } from "../../core/AsyncReply.js";
import { merge } from "../../data/DC.js";
import type { AuthenticationContext } from "../AuthenticationContext.js";
import type { AuthenticationMode } from "../AuthenticationMode.js";
import type { AuthenticationSession } from "../AuthenticationSession.js";
import type { IAuthenticationHandler } from "../IAuthenticationHandler.js";
import type { IAuthenticationProvider } from "../IAuthenticationProvider.js";
import { randomBytes } from "../random.js";
import { IdentityPassword } from "./IdentityPassword.js";
import { PasswordAuthenticationHandler } from "./PasswordAuthenticationHandler.js";
import { PasswordHash } from "./PasswordHash.js";

/** Base provider for Esiur's SHA3 password-hash authentication protocol. */
export class PasswordAuthenticationProvider implements IAuthenticationProvider {
  readonly defaultName: string = "password-sha3-v1";

  /** Derive a storable, salted {@link PasswordHash} from a plaintext password. */
  static createCredential(password: Uint8Array): PasswordHash {
    if (password.length === 0) throw new Error("A password cannot be empty.");
    const salt = randomBytes(32);
    const hash = PasswordAuthenticationHandler.computeSha3(merge(password, salt));
    return new PasswordHash(hash, salt);
  }

  /**
   * Whether a handshake in `mode` may run; one in another mode fails. Every mode of
   * `password-sha3-v1` by default. A protocol that reuses this handshake narrows it.
   */
  supportsMode(_mode: AuthenticationMode): boolean {
    return true;
  }

  /**
   * Whether the credentials this provider hands a handshake are copies it does not keep, so that
   * the handler may overwrite them when the handshake ends. `false` by default: a password
   * provider may hand out the arrays of its own cache.
   */
  get credentialsAreCopies(): boolean {
    return false;
  }

  /**
   * What the side that knows the credential computes from it and the peer's salt:
   * `SHA3-256(credential ‖ salt)` for `password-sha3-v1`. `null` fails the handshake. A protocol
   * that reuses this handshake (`token-sha3-v1`) overrides it.
   */
  proveCredential(credential: Uint8Array | null, salt: Uint8Array | null): Uint8Array | null {
    if (!credential || !salt) return null;
    const material = merge(credential, salt);
    try {
      return PasswordAuthenticationHandler.computeSha3(material);
    } finally {
      material.fill(0);
    }
  }

  createAuthenticationHandler(context: AuthenticationContext): IAuthenticationHandler {
    return new PasswordAuthenticationHandler(
      context.mode,
      context.direction,
      context.initiatorIdentity ?? null,
      context.responderIdentity ?? null,
      context.hostName ?? null,
      context.domain ?? null,
      this,
    );
  }

  getHostedAccountCredential(_identity: string, _domain: string | null): PasswordHash {
    return new PasswordHash();
  }

  /**
   * Length of the salt sent for an account that does not exist, so that the answer to its name
   * is the one a wrong password gets and a peer cannot tell which names exist. Set it to the
   * length of the salts of the real accounts. `0` answers an unknown name with a failure at once.
   */
  decoySaltLength = 16;

  getSelfIdentityAndCredential(_domain: string | null, _hostname: string | null): IdentityPassword {
    return new IdentityPassword();
  }

  getSelfCredential(
    _identity: string,
    _domain: string | null,
    _hostname: string | null,
  ): Uint8Array | null {
    return null;
  }

  /**
   * Whether the session, whose credentials were accepted, may be used. The answer is waited for
   * and a session is refused on false. Accepts by default, as the C# provider does.
   */
  login(_session: AuthenticationSession): AsyncReply<boolean> {
    return AsyncReply.fromResult(true);
  }

  /** Told when an established session ends. The reply is not waited for. */
  logout(_session: AuthenticationSession): AsyncReply<boolean> {
    return AsyncReply.fromResult(true);
  }
}
