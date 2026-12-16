import { readFileSync } from "node:fs";

/** The token sections of the shared fixture; tools/gen-tensor-fixture.mjs says what they hold. */
interface SessionTokenFixture {
  tokenDerivations: Array<{
    name: string;
    sessionKey: string;
    idBytes: string;
    id: string;
    secret: string;
    verifier: string;
  }>;
  tokenIdRejects: Array<{ name: string; text: string }>;
  tokenHandshakes: Array<{
    name: string;
    domain: string;
    id: string;
    secret: string;
    verifier: string;
    initiatorNonce: string;
    responderNonce: string;
    /** The AuthenticationData of the three messages, composed. */
    messages: [string, string, string];
    sessionKey: string;
  }>;
  tokenRequests: Array<{
    name: string;
    callbackId: number;
    arguments: Array<number | string | boolean | null>;
    /** Whether a client composes these bytes. */
    composed: boolean;
    /** What a node with a token store answers whatever its state, null when it accepts the arguments. */
    error: string | null;
    packet: string;
  }>;
  tokenReplies: Array<{
    name: string;
    callbackId: number;
    id?: string;
    expiry?: string;
    count?: number;
    packet: string;
  }>;
}

export const tokenFixture = JSON.parse(
  readFileSync(new URL("./fixtures/tensor-v1.json", import.meta.url), "utf8"),
) as SessionTokenFixture;

export const hex = (value: Uint8Array): string =>
  Array.from(value, (b) => b.toString(16).padStart(2, "0")).join("");
export const bytes = (text: string): Uint8Array =>
  Uint8Array.from(text.match(/../g) ?? [], (pair) => parseInt(pair, 16));
