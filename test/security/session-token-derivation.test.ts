import { describe, expect, it } from "vitest";
import {
  decodeSessionTokenId,
  deriveSessionTokenSecret,
  deriveSessionTokenVerifier,
  encodeSessionTokenId,
  proveSessionTokenSecret,
} from "../../src/security/providers/sessionTokens/SessionTokenDerivation.js";

const hex = (bytes: Uint8Array) => Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
const bytes = (text: string) => Uint8Array.from(text.match(/../g)!.map((pair) => parseInt(pair, 16)));

// docs/session-token.md in esiur-dotnet, "Conformance vectors".
const SESSION_KEY = Uint8Array.from({ length: 64 }, (_, i) => i);
const ID_BYTES = bytes("fbffbf00112233445566778899aabbcc");
const ID_TEXT = "-_-_ABEiM0RVZneImaq7zA";
const SECRET = "973db98266eaf86831a7940d5ab4d88698a922bd54fc288e1929e70fc1ab77e6";
const VERIFIER = "c76f38ba14598e10038d709748e9a8b69c8aa6edd1dfd2fb3df6e161102fb4e2";

describe("session token derivations (the .NET conformance vectors)", () => {
  it("writes and reads the id as 22 characters of unpadded base64url", () => {
    expect(encodeSessionTokenId(ID_BYTES)).toBe(ID_TEXT);
    expect(hex(decodeSessionTokenId(ID_TEXT)!)).toBe(hex(ID_BYTES));
  });

  it("derives the secret and the verifier", () => {
    const secret = deriveSessionTokenSecret(SESSION_KEY, ID_BYTES);
    expect(hex(secret)).toBe(SECRET);
    expect(hex(deriveSessionTokenVerifier(secret))).toBe(VERIFIER);
  });

  it("accepts only the canonical text of an id", () => {
    expect(decodeSessionTokenId(ID_TEXT.slice(0, 21))).toBeNull();
    expect(decodeSessionTokenId(`${ID_TEXT}A`)).toBeNull();
    expect(decodeSessionTokenId(`${ID_TEXT.slice(0, 21)}B`)).toBeNull(); // bits beyond 16 bytes
    expect(decodeSessionTokenId(`${ID_TEXT.slice(0, 21)}=`)).toBeNull();
    expect(decodeSessionTokenId(`+${ID_TEXT.slice(1)}`)).toBeNull(); // standard base64
    expect(decodeSessionTokenId(null)).toBeNull();
    for (const last of "AQgw") expect(decodeSessionTokenId(`${ID_TEXT.slice(0, 21)}${last}`)).not.toBeNull();
    for (let i = 0; i < 50; i++) {
      const id = crypto.getRandomValues(new Uint8Array(16));
      expect(hex(decodeSessionTokenId(encodeSessionTokenId(id))!)).toBe(hex(id));
    }
  });

  it("proves a secret only against an empty salt", () => {
    const secret = bytes(SECRET);
    expect(hex(proveSessionTokenSecret(secret, new Uint8Array())!)).toBe(VERIFIER);
    expect(proveSessionTokenSecret(secret, new Uint8Array(1))).toBeNull();
    expect(proveSessionTokenSecret(secret.subarray(1), new Uint8Array())).toBeNull();
  });

  it("refuses inputs of the wrong length", () => {
    expect(() => deriveSessionTokenSecret(new Uint8Array(), ID_BYTES)).toThrow(RangeError);
    expect(() => deriveSessionTokenSecret(SESSION_KEY, ID_BYTES.subarray(1))).toThrow(RangeError);
    expect(() => deriveSessionTokenVerifier(new Uint8Array(31))).toThrow(RangeError);
    expect(() => encodeSessionTokenId(new Uint8Array(15))).toThrow(RangeError);
  });
});
