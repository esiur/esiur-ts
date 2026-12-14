import { sha3 } from "../../sha3.js";
import { randomBytes } from "../../random.js";

/**
 * The values of a session token that both sides compute (docs/session-token.md, which points to
 * the specification in esiur-dotnet): the id and its text, the secret and the verifier. They are
 * pinned to the .NET conformance vectors byte for byte.
 */

/** The length, in bytes, of a token id. */
export const SESSION_TOKEN_ID_LENGTH = 16;
/** The length, in characters, of a token id written as unpadded base64url. */
export const SESSION_TOKEN_ID_TEXT_LENGTH = 22;
/** The length, in bytes, of a secret and of a verifier. */
export const SESSION_TOKEN_SECRET_LENGTH = 32;
/** The ASCII label in front of the secret's input. */
export const SESSION_TOKEN_SECRET_LABEL = "esiur-session-token-v1";
/** The ASCII label in front of the verifier's input. */
export const SESSION_TOKEN_VERIFIER_LABEL = "esiur-token-verifier-v1";

const ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
const VALUES = new Int8Array(128).fill(-1);
for (let i = 0; i < 64; i++) VALUES[ALPHABET.charCodeAt(i)] = i;

const ascii = (text: string): Uint8Array => Uint8Array.from(text, (c) => c.charCodeAt(0));
const SECRET_LABEL = ascii(SESSION_TOKEN_SECRET_LABEL);
const VERIFIER_LABEL = ascii(SESSION_TOKEN_VERIFIER_LABEL);

/** 16 random bytes for a new id (a node's; a client never makes one). */
export function newSessionTokenIdBytes(): Uint8Array {
  return randomBytes(SESSION_TOKEN_ID_LENGTH);
}

/**
 * `Secret = SHA3-256("esiur-session-token-v1" ‖ SessionKey ‖ IdBytes)`: `sessionKey` is the key
 * of the session that asked for the token, `idBytes` the 16 bytes of the id (not its text).
 */
export function deriveSessionTokenSecret(sessionKey: Uint8Array, idBytes: Uint8Array): Uint8Array {
  if (!(sessionKey instanceof Uint8Array) || sessionKey.length === 0)
    throw new RangeError("A session key is needed.");
  if (!(idBytes instanceof Uint8Array) || idBytes.length !== SESSION_TOKEN_ID_LENGTH)
    throw new RangeError(`A token id is ${SESSION_TOKEN_ID_LENGTH} bytes.`);
  const input = new Uint8Array(SECRET_LABEL.length + sessionKey.length + idBytes.length);
  input.set(SECRET_LABEL, 0);
  input.set(sessionKey, SECRET_LABEL.length);
  input.set(idBytes, SECRET_LABEL.length + sessionKey.length);
  try {
    return sha3(input, 256);
  } finally {
    input.fill(0);
  }
}

/** `Verifier = SHA3-256("esiur-token-verifier-v1" ‖ Secret)`. */
export function deriveSessionTokenVerifier(secret: Uint8Array): Uint8Array {
  if (!(secret instanceof Uint8Array) || secret.length !== SESSION_TOKEN_SECRET_LENGTH)
    throw new RangeError(`A token secret is ${SESSION_TOKEN_SECRET_LENGTH} bytes.`);
  const input = new Uint8Array(VERIFIER_LABEL.length + secret.length);
  input.set(VERIFIER_LABEL, 0);
  input.set(secret, VERIFIER_LABEL.length);
  try {
    return sha3(input, 256);
  } finally {
    input.fill(0);
  }
}

/** The id as 22 characters of base64url (RFC 4648 §5) without padding. */
export function encodeSessionTokenId(idBytes: Uint8Array): string {
  if (!(idBytes instanceof Uint8Array) || idBytes.length !== SESSION_TOKEN_ID_LENGTH)
    throw new RangeError(`A token id is ${SESSION_TOKEN_ID_LENGTH} bytes.`);
  let text = "";
  let bits = 0;
  let buffer = 0;
  for (const byte of idBytes) {
    buffer = (buffer << 8) | byte;
    bits += 8;
    while (bits >= 6) {
      bits -= 6;
      text += ALPHABET[(buffer >> bits) & 63];
    }
  }
  if (bits > 0) text += ALPHABET[(buffer << (6 - bits)) & 63];
  return text;
}

/**
 * The bytes of an id written by {@link encodeSessionTokenId}, or `null` for anything else. Only
 * the canonical text is an id: 22 characters of the base64url alphabet whose last one carries no
 * bits beyond the 16 bytes (one of `A`, `Q`, `g`, `w`), so that each id has one text.
 */
export function decodeSessionTokenId(text: unknown): Uint8Array | null {
  if (typeof text !== "string" || text.length !== SESSION_TOKEN_ID_TEXT_LENGTH) return null;
  if (!"AQgw".includes(text[SESSION_TOKEN_ID_TEXT_LENGTH - 1])) return null;
  const bytes = new Uint8Array(SESSION_TOKEN_ID_LENGTH);
  let at = 0;
  let bits = 0;
  let buffer = 0;
  for (let i = 0; i < text.length; i++) {
    const code = text.charCodeAt(i);
    const value = code < 128 ? VALUES[code] : -1;
    if (value < 0) return null;
    buffer = ((buffer << 6) | value) & 0xffff;
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      bytes[at++] = (buffer >> bits) & 0xff;
    }
  }
  return at === SESSION_TOKEN_ID_LENGTH ? bytes : null;
}

/** Whether `text` is the canonical text of a token id. */
export function isSessionTokenId(text: unknown): text is string {
  return decodeSessionTokenId(text) != null;
}

/**
 * What `token-sha3-v1` proves where `password-sha3-v1` proves `SHA3(password ‖ salt)`: the
 * verifier of the secret. The responder's salt must be empty; anything else is not this protocol
 * and gives `null`, which fails the handshake.
 */
export function proveSessionTokenSecret(
  secret: Uint8Array | null,
  salt: Uint8Array | null,
): Uint8Array | null {
  if (!secret || secret.length !== SESSION_TOKEN_SECRET_LENGTH || !salt || salt.length !== 0)
    return null;
  return deriveSessionTokenVerifier(secret);
}
