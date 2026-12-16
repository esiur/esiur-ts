import { describe, expect, it } from "vitest";
import {
  decodeSessionTokenId,
  deriveSessionTokenSecret,
  deriveSessionTokenVerifier,
  encodeSessionTokenId,
  proveSessionTokenSecret,
} from "../../src/security/providers/sessionTokens/SessionTokenDerivation.js";
import { bytes, hex, tokenFixture } from "../conformance/session-token-fixture.js";

// The vectors are in the shared fixture, which test/conformance/session-token-fixtures.test.ts
// checks; this is what the fixture does not say.
const [vector] = tokenFixture.tokenDerivations;
const ID_BYTES = bytes(vector!.idBytes);
const ID_TEXT = vector!.id;
const SESSION_KEY = bytes(vector!.sessionKey);

describe("session token derivations", () => {
  it("accepts only the canonical text of an id", () => {
    expect(decodeSessionTokenId(null)).toBeNull();
    for (const last of "AQgw") expect(decodeSessionTokenId(`${ID_TEXT.slice(0, 21)}${last}`)).not.toBeNull();
    for (let i = 0; i < 50; i++) {
      const id = crypto.getRandomValues(new Uint8Array(16));
      expect(hex(decodeSessionTokenId(encodeSessionTokenId(id))!)).toBe(hex(id));
    }
  });

  it("proves a secret only against an empty salt", () => {
    const secret = bytes(vector!.secret);
    expect(hex(proveSessionTokenSecret(secret, new Uint8Array())!)).toBe(vector!.verifier);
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
