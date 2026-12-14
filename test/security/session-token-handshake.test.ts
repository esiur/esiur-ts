import { describe, expect, it } from "vitest";
import { AuthenticationDirection } from "../../src/security/AuthenticationDirection.js";
import { AuthenticationMode } from "../../src/security/AuthenticationMode.js";
import { AuthenticationRuling } from "../../src/security/AuthenticationRuling.js";
import {
  PasswordAuthenticationHandler,
  PasswordAuthenticationProvider,
  PasswordHash,
  SessionToken,
  SessionTokenCredentialProvider,
} from "../../src/security/providers/index.js";

const hex = (bytes: Uint8Array) => Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
const bytes = (text: string) => Uint8Array.from(text.match(/../g)!.map((pair) => parseInt(pair, 16)));

// docs/session-token.md in esiur-dotnet, "Conformance vectors": a token-sha3-v1 handshake.
const ID = "-_-_ABEiM0RVZneImaq7zA";
const SECRET = bytes("973db98266eaf86831a7940d5ab4d88698a922bd54fc288e1929e70fc1ab77e6");
const VERIFIER = bytes("c76f38ba14598e10038d709748e9a8b69c8aa6edd1dfd2fb3df6e161102fb4e2");
const INITIATOR_NONCE = bytes("202122232425262728292a2b2c2d2e2f30313233");
const RESPONDER_NONCE = bytes("404142434445464748494a4b4c4d4e4f50515253");
const RESPONDER_CHALLENGE = "d6be480d953384c4723110fb4bf4530a4874ac5317d4faae0b8c095cb3c76e3f";
const INITIATOR_CHALLENGE = "adf63453417c7bc1c68d94bf451c7b9a44d7ba412a9cc30a00663eba075df3ae";
const SESSION_KEY =
  "ae0ff60a6a92a14a71188b86ad05eae59d230ddada9557a1ae82994f3cc30a1e" +
  "2f4cbf8093896e3dfa078657dfb2ad272b90b2841a1176ceacd05ca3b708fa79";

function initiator(provider: PasswordAuthenticationProvider, mode = AuthenticationMode.InitializerIdentity) {
  return new PasswordAuthenticationHandler(
    mode, AuthenticationDirection.Initiator, null, null, null, "test", provider, INITIATOR_NONCE,
  );
}

/** The node's side, with the verifier where the salted password hash goes and an empty salt. */
class Node extends PasswordAuthenticationProvider {
  override readonly defaultName: string = "token-sha3-v1";
  override getHostedAccountCredential(identity: string): PasswordHash {
    return identity === ID ? new PasswordHash(VERIFIER.slice(), new Uint8Array()) : new PasswordHash();
  }
}

describe("token-sha3-v1 (the .NET fixed-nonce handshake vector)", () => {
  const token = new SessionToken(ID, SECRET, new Date("2026-12-14T20:00:00Z"));

  it("runs the initiator's side item for item", () => {
    const client = initiator(new SessionTokenCredentialProvider(token));
    expect(client.protocol).toBe("token-sha3-v1");

    const first = client.process(null);
    expect(first.ruling).toBe(AuthenticationRuling.InProgress);
    const [nonce, id] = first.authenticationData as [Uint8Array, string];
    expect(hex(nonce)).toBe(hex(INITIATOR_NONCE));
    expect(id).toBe(ID);

    const third = client.process([RESPONDER_NONCE, new Uint8Array(), bytes(RESPONDER_CHALLENGE)]);
    expect(third.ruling).toBe(AuthenticationRuling.Succeeded);
    expect(hex((third.authenticationData as Uint8Array[])[0])).toBe(INITIATOR_CHALLENGE);
    expect(hex(third.sessionKey!)).toBe(SESSION_KEY);
    expect(third.localIdentity).toBe(ID);
  });

  it("runs the responder's side of the same messages", () => {
    const node = new PasswordAuthenticationHandler(
      AuthenticationMode.InitializerIdentity, AuthenticationDirection.Responder,
      null, null, null, "test", new Node(), RESPONDER_NONCE,
    );
    const second = node.process([INITIATOR_NONCE, ID]);
    const [nonce, salt, challenge] = second.authenticationData as Uint8Array[];
    expect(hex(nonce)).toBe(hex(RESPONDER_NONCE));
    expect(salt.length).toBe(0);
    expect(hex(challenge)).toBe(RESPONDER_CHALLENGE);
    const done = node.process([bytes(INITIATOR_CHALLENGE)]);
    expect(done.ruling).toBe(AuthenticationRuling.Succeeded);
    expect(hex(done.sessionKey!)).toBe(SESSION_KEY);
  });

  it("fails on the initiator's check with a wrong secret, a salt or no token", () => {
    const wrong = new SessionToken(ID, new Uint8Array(32).fill(7), token.expiry);
    const withWrong = initiator(new SessionTokenCredentialProvider(wrong));
    withWrong.process(null);
    expect(withWrong.process([RESPONDER_NONCE, new Uint8Array(), bytes(RESPONDER_CHALLENGE)]).ruling)
      .toBe(AuthenticationRuling.Failed);

    const salted = initiator(new SessionTokenCredentialProvider(token));
    salted.process(null);
    expect(salted.process([RESPONDER_NONCE, new Uint8Array(1), bytes(RESPONDER_CHALLENGE)]).ruling)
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
    client.process([RESPONDER_NONCE, new Uint8Array(), bytes(RESPONDER_CHALLENGE)]);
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
