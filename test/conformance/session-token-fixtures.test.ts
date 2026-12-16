import { describe, expect, it } from "vitest";
import { compose, parse } from "../../src/data/Codec.js";
import { u8, u32 } from "../../src/data/widths.js";
import { EpPacket } from "../../src/net/packets/EpPacket.js";
import { EpPacketReply } from "../../src/net/packets/EpPacketReply.js";
import { EpPacketRequest } from "../../src/net/packets/EpPacketRequest.js";
import { AuthenticationDirection } from "../../src/security/AuthenticationDirection.js";
import { AuthenticationMode } from "../../src/security/AuthenticationMode.js";
import { AuthenticationRuling } from "../../src/security/AuthenticationRuling.js";
import {
  PasswordAuthenticationHandler,
  PasswordAuthenticationProvider,
  PasswordHash,
  SessionToken,
  SessionTokenCredentialProvider,
  decodeSessionTokenId,
  deriveSessionTokenSecret,
  deriveSessionTokenVerifier,
  encodeSessionTokenId,
} from "../../src/security/providers/index.js";
import { bytes, hex, tokenFixture } from "./session-token-fixture.js";

// The token sections of tensor-v1.json (docs/session-token.md of esiur-dotnet), which esiur-dotnet
// reads in TensorConformanceFixtureTests.SessionTokens.cs. This library is a client of tokens: what
// a node makes of the requests (`error`) is checked there.

/** A node's credentials: the verifier where the salted password hash goes, and an empty salt. */
class Node extends PasswordAuthenticationProvider {
  constructor(private readonly verifier: string) {
    super();
  }
  override readonly defaultName: string = "token-sha3-v1";
  override getHostedAccountCredential(): PasswordHash {
    return new PasswordHash(bytes(this.verifier), new Uint8Array());
  }
}

describe("session token fixtures", () => {
  it.each(tokenFixture.tokenDerivations)("derivation $name", (entry) => {
    expect(encodeSessionTokenId(bytes(entry.idBytes))).toBe(entry.id);
    expect(hex(decodeSessionTokenId(entry.id)!)).toBe(entry.idBytes);
    const secret = deriveSessionTokenSecret(bytes(entry.sessionKey), bytes(entry.idBytes));
    expect(hex(secret)).toBe(entry.secret);
    expect(hex(deriveSessionTokenVerifier(secret))).toBe(entry.verifier);
  });

  it.each(tokenFixture.tokenIdRejects)("no id: $name", ({ text }) => {
    expect(decodeSessionTokenId(text)).toBeNull();
  });

  it.each(tokenFixture.tokenHandshakes)("handshake $name", (entry) => {
    const side = (direction: AuthenticationDirection, provider: PasswordAuthenticationProvider, nonce: string) =>
      new PasswordAuthenticationHandler(
        AuthenticationMode.InitializerIdentity, direction, null, null, null, entry.domain, provider, bytes(nonce),
      );
    const token = new SessionToken(entry.id, bytes(entry.secret), new Date("2026-12-14T20:00:00Z"));
    const initiator = side(
      AuthenticationDirection.Initiator, new SessionTokenCredentialProvider(token), entry.initiatorNonce);
    const responder = side(AuthenticationDirection.Responder, new Node(entry.verifier), entry.responderNonce);

    // Each side gets the message of the fixture, not the one the other side made.
    const first = initiator.process(null);
    expect(hex(compose(first.authenticationData))).toBe(entry.messages[0]);
    const second = responder.process(parse(bytes(entry.messages[0])));
    expect(hex(compose(second.authenticationData))).toBe(entry.messages[1]);
    const third = initiator.process(parse(bytes(entry.messages[1])));
    expect(third.ruling).toBe(AuthenticationRuling.Succeeded);
    expect(hex(compose(third.authenticationData))).toBe(entry.messages[2]);
    expect(hex(third.sessionKey!)).toBe(entry.sessionKey);
    const last = responder.process(parse(bytes(entry.messages[2])));
    expect(last.ruling).toBe(AuthenticationRuling.Succeeded);
    expect(hex(last.sessionKey!)).toBe(entry.sessionKey);
  });

  it.each(tokenFixture.tokenRequests.filter((entry) => entry.composed))("request $name", (entry) => {
    const [action, argument, ...rest] = entry.arguments;
    const values = [u8(action as number), typeof argument === "number" ? u32(argument) : argument, ...rest];
    expect(hex(EpPacket.composeRequest(EpPacketRequest.Token, entry.callbackId, compose(values)))).toBe(entry.packet);
    expect(entry.error).toBeNull();
  });

  it.each(tokenFixture.tokenReplies)("reply $name", (entry) => {
    const packet = new EpPacket();
    const data = bytes(entry.packet);
    expect(packet.parse(data, 0, data.length)).toBe(data.length);
    expect(packet.reply).toBe(EpPacketReply.Completed);
    expect(packet.callbackId).toBe(entry.callbackId);
    const result = parse(data, 5) as unknown[];
    if (entry.count !== undefined) expect(result.map(Number)).toEqual([entry.count]);
    else expect(result).toEqual([entry.id, new Date(entry.expiry!)]);
  });
});
