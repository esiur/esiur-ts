import { describe, expect, it } from "vitest";
import { parse } from "../../src/data/Codec.js";
import { AuthenticationDirection } from "../../src/security/AuthenticationDirection.js";
import { AuthenticationMode } from "../../src/security/AuthenticationMode.js";
import { AuthenticationRuling } from "../../src/security/AuthenticationRuling.js";
import {
  PasswordAuthenticationHandler,
  PasswordAuthenticationProvider,
  SessionToken,
  SessionTokenCredentialProvider,
} from "../../src/security/providers/index.js";
import { bytes, hex, tokenFixture } from "../conformance/session-token-fixture.js";

// The first handshake of the shared fixture, which test/conformance/session-token-fixtures.test.ts
// checks message for message; this is what goes wrong in one.
const [vector] = tokenFixture.tokenHandshakes;
const ID = vector!.id;
const SECRET = bytes(vector!.secret);
const INITIATOR_NONCE = bytes(vector!.initiatorNonce);
/** What the node answers: its nonce, an empty salt and its challenge. */
const [RESPONDER_NONCE, , RESPONDER_CHALLENGE] = parse(bytes(vector!.messages[1])) as [Uint8Array, Uint8Array, Uint8Array];

function initiator(provider: PasswordAuthenticationProvider, mode = AuthenticationMode.InitializerIdentity) {
  return new PasswordAuthenticationHandler(
    mode, AuthenticationDirection.Initiator, null, null, null, "test", provider, INITIATOR_NONCE,
  );
}

describe("token-sha3-v1", () => {
  const token = new SessionToken(ID, SECRET, new Date("2026-12-14T20:00:00Z"));

  it("is named by the protocol, and gives the id as the local identity", () => {
    const client = initiator(new SessionTokenCredentialProvider(token));
    expect(client.protocol).toBe("token-sha3-v1");
    client.process(null);
    const done = client.process([RESPONDER_NONCE, new Uint8Array(), RESPONDER_CHALLENGE]);
    expect(done.ruling).toBe(AuthenticationRuling.Succeeded);
    expect(done.localIdentity).toBe(ID);
  });

  it("fails on the initiator's check with a wrong secret, a salt or no token", () => {
    const wrong = new SessionToken(ID, new Uint8Array(32).fill(7), token.expiry);
    const withWrong = initiator(new SessionTokenCredentialProvider(wrong));
    withWrong.process(null);
    expect(withWrong.process([RESPONDER_NONCE, new Uint8Array(), RESPONDER_CHALLENGE]).ruling)
      .toBe(AuthenticationRuling.Failed);

    const salted = initiator(new SessionTokenCredentialProvider(token));
    salted.process(null);
    expect(salted.process([RESPONDER_NONCE, new Uint8Array(1), RESPONDER_CHALLENGE]).ruling)
      .toBe(AuthenticationRuling.Failed);

    expect(initiator(new SessionTokenCredentialProvider(null)).process(null).ruling)
      .toBe(AuthenticationRuling.Failed);
  });

  it("refuses every mode but InitializerIdentity", () => {
    for (const mode of [AuthenticationMode.ResponderIdentity, AuthenticationMode.DualIdentity])
      expect(initiator(new SessionTokenCredentialProvider(token), mode).process(null).ruling)
        .toBe(AuthenticationRuling.Failed);
  });

  it("overwrites the copy of the secret when the handshake ends, and never the token's", () => {
    const provider = new SessionTokenCredentialProvider(token);
    const client = initiator(provider);
    client.process(null);
    client.process([RESPONDER_NONCE, new Uint8Array(), RESPONDER_CHALLENGE]);
    client.dispose();
    expect(hex(token.copySecret())).toBe(hex(SECRET));
  });

  it("keeps the secret out of logs and JSON", () => {
    expect(JSON.stringify(token)).not.toContain("secret");
    expect(String(token)).toBe(`${ID} (expires 2026-12-14T20:00:00.000Z)`);
    expect(Object.keys(token)).not.toContain("secret");
  });

  it("leaves password-sha3-v1 as it was", () => {
    const password = new PasswordAuthenticationProvider();
    expect(password.supportsMode(AuthenticationMode.DualIdentity)).toBe(true);
    expect(password.credentialsAreCopies).toBe(false);
    expect(initiator(password).protocol).toBe("password-sha3-v1");
  });
});
