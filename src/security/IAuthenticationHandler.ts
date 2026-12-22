import type { AuthenticationResult } from "./AuthenticationResult.js";
import type { IAuthenticationProvider } from "./IAuthenticationProvider.js";

/** Per-connection authentication state machine. */
export interface IAuthenticationHandler {
  readonly provider: IAuthenticationProvider;
  readonly protocol: string;
  process(authData: unknown): AuthenticationResult;
  /** Overwrites what the handshake holds of the credentials; called when the handshake ends. */
  dispose?(): void;
}

/** How one step of a key rotation ended (port of C# `AuthenticationKeyRotationRuling`). */
export enum AuthenticationKeyRotationRuling {
  Failed = 0,
  InProgress = 1,
  Succeeded = 2,
}

/** Result of one key-rotation step, sent only on an encrypted session. */
export interface AuthenticationKeyRotationResult {
  ruling: AuthenticationKeyRotationRuling;
  data?: unknown;
  /** For the local log; the peer is told only that the rotation failed. */
  error?: string;
}

/**
 * What a handler adds when its protocol goes on, once the session is encrypted, to replace the
 * keys it authenticated with (port of C# `IAuthenticationKeyRotationHandler`). A connection
 * calls neither exchange method, and sends none of their data, before the session is
 * encrypted: the data can hold new verifier material.
 */
export interface IAuthenticationKeyRotationHandler extends IAuthenticationHandler {
  readonly requiresKeyRotation: boolean;
  /** Initiator: start the rotation, once the responder's protected Established arrived. */
  beginKeyRotation(): AuthenticationKeyRotationResult;
  /** One protected rotation message of the peer. */
  processKeyRotation(data: unknown): AuthenticationKeyRotationResult;
}

export function isKeyRotationHandler(
  handler: IAuthenticationHandler | null | undefined,
): handler is IAuthenticationKeyRotationHandler {
  const candidate = handler as Partial<IAuthenticationKeyRotationHandler> | null | undefined;
  return (
    typeof candidate?.beginKeyRotation === "function" && typeof candidate.processKeyRotation === "function"
  );
}
