import { afterEach, describe, expect, it, vi } from "vitest";
import type { AsyncException } from "../../src/core/AsyncException.js";
import { merge, stringToBytes } from "../../src/data/DC.js";
import { t } from "../../src/data/descriptors.js";
import { parseIpAddress } from "../../src/net/ipAddress.js";
import { EpAuthPacketHeader } from "../../src/net/packets/EpAuthPacketHeader.js";
import { EpConnection } from "../../src/protocol/EpConnection.js";
import { EpHttpServer } from "../../src/protocol/EpHttpHandler.js";
import { EpServer } from "../../src/protocol/EpServer.js";
import { Export } from "../../src/resource/decorators.js";
import { Resource } from "../../src/resource/Resource.js";
import { Warehouse } from "../../src/resource/Warehouse.js";
import { AuthenticationMode } from "../../src/security/AuthenticationMode.js";
import { EncryptionMode } from "../../src/security/EncryptionMode.js";
import { AesEncryptionProvider } from "../../src/security/cryptography/AesEncryptionProvider.js";
import type { EncryptionContext } from "../../src/security/cryptography/EncryptionContext.js";
import {
  IdentityPassword,
  PasswordAuthenticationHandler,
  PasswordAuthenticationProvider,
  PasswordHash,
} from "../../src/security/providers/index.js";
import { MemoryStore } from "../../src/stores/MemoryStore.js";

const PASSWORD = stringToBytes("address password");
const SALT = Uint8Array.of(1, 2, 3);

class Account extends PasswordAuthenticationProvider {
  override getSelfIdentityAndCredential(): IdentityPassword {
    return new IdentityPassword("alice", PASSWORD);
  }
  override getSelfCredential(): Uint8Array {
    return PASSWORD;
  }
  override getHostedAccountCredential(): PasswordHash {
    return new PasswordHash(PasswordAuthenticationHandler.computeSha3(merge(PASSWORD, SALT)), SALT);
  }
}

class Echo extends Resource {
  @Export(t.string, [t.string])
  echo(text: string): string {
    return text;
  }
}

/** Keeps the context each cipher is made from. */
class RecordingAes extends AesEncryptionProvider {
  readonly contexts: EncryptionContext[] = [];
  override createCipher(context: EncryptionContext) {
    this.contexts.push(context);
    return super.createCipher(context);
  }
}

describe("parseIpAddress", () => {
  it.each([
    ["127.0.0.1", [127, 0, 0, 1]],
    ["255.1.20.0", [255, 1, 20, 0]],
    ["::1", [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]],
    ["[::1]", [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]],
    ["2001:db8::ff00:42:8329", [0x20, 1, 0x0d, 0xb8, 0, 0, 0, 0, 0, 0, 0xff, 0, 0, 0x42, 0x83, 0x29]],
    ["1:2:3:4:5:6:7:8", [0, 1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 6, 0, 7, 0, 8]],
    ["fe80::1%eth0", [0xfe, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]],
    ["::ffff:10.0.0.1", [10, 0, 0, 1]],
    ["::ffff:a00:1", [10, 0, 0, 1]],
  ])("reads %s", (text, bytes) => {
    expect(Array.from(parseIpAddress(text)!)).toEqual(bytes);
  });

  it.each([
    "", "localhost", "example.com", "1.2.3", "1.2.3.4.5", "256.1.1.1", "1.2.3.x", "01.2.3.4", "::1::", "1:2:3",
    "1:2:3:4:5:6:7:8:9", "1:2:3:4:5:6:7::8:9", "12345::", ":1:2:3:4:5:6:7", "g::1", "1.2.3.4::",
  ])("refuses %j", (text) => expect(parseIpAddress(text)).toBeNull());
});

/** Encryption whose keys also depend on the addresses each side sees the other at, as in C#. */
describe("EncryptWithSessionKeyAndAddress", () => {
  const cleanup: Array<() => unknown> = [];
  afterEach(async () => {
    vi.restoreAllMocks();
    for (const fn of cleanup.splice(0).reverse()) await fn();
  });

  async function node(listen: "ws" | "http", host?: string) {
    const warehouse = new Warehouse();
    await warehouse.put("sys", new MemoryStore());
    await warehouse.put("sys/echo", new Echo());
    const aes = new RecordingAes();
    warehouse.registerAuthenticationProvider(new Account());
    warehouse.registerEncryptionProvider(aes);
    await warehouse.open();
    const options = {
      port: 0,
      warehouse,
      host,
      allowUnauthorized: false,
      allowedAuthenticationProviders: ["password-sha3-v1"],
    };
    const server = listen === "ws" ? await EpServer.listen(options) : await EpHttpServer.listen(options);
    cleanup.push(() => server.close());
    return { server, aes };
  }

  async function connect(url: string, mode = EncryptionMode.EncryptWithSessionKeyAndAddress) {
    const warehouse = new Warehouse();
    const aes = new RecordingAes();
    warehouse.registerEncryptionProvider(aes);
    const client = await EpConnection.connect(url, warehouse, {
      authenticationMode: AuthenticationMode.InitializerIdentity,
      authenticationProvider: new Account(),
      identity: "alice",
      encryptionMode: mode,
      authenticationTimeoutMs: 5_000,
    });
    cleanup.push(() => client.close());
    return { client, aes };
  }

  const failure = (attempt: Promise<unknown>): Promise<AsyncException> =>
    attempt.then(
      () => {
        throw new Error("expected a failure");
      },
      (error: unknown) => error as AsyncException,
    );

  async function echo(client: EpConnection, text: string): Promise<string> {
    const proxy = (await client.get("sys/echo")) as unknown as { echo(text: string): PromiseLike<string> };
    return await proxy.echo(text);
  }

  it.each([
    ["ws", "127.0.0.1", [127, 0, 0, 1]],
    ["ws", "[::1]", [...new Array<number>(15).fill(0), 1]],
    ["http", "127.0.0.1", [127, 0, 0, 1]],
  ] as const)("binds both addresses over %s to %s", async (scheme, host, bytes) => {
    const { server, aes } = await node(scheme, host.replace(/[[\]]/g, ""));
    const path = scheme === "http" ? "/esiur" : "";
    const { client, aes: clientAes } = await connect(`${scheme}://${host}:${server.port}${path}`);
    expect(await echo(client, "bound")).toBe("bound");
    for (const { contexts } of [aes, clientAes]) {
      expect(contexts).toHaveLength(1);
      expect(contexts[0].mode).toBe(EncryptionMode.EncryptWithSessionKeyAndAddress);
      expect(Array.from(contexts[0].initiatorAddress!)).toEqual(bytes);
      expect(Array.from(contexts[0].responderAddress!)).toEqual(bytes);
    }
  });

  it("is refused at once by a client that only has a host name, saying what to do", async () => {
    const { server } = await node("ws");
    const error = await failure(connect(`ws://localhost:${server.port}`));
    expect(error.message).toContain("IP address");
    expect(error.message).toContain("localhost");
  });

  it("is refused by a node whose peer states no usable address", async () => {
    const { server } = await node("ws", "127.0.0.1");
    const internals = EpConnection.prototype as unknown as {
      composeAuthHeaders(headers: Map<EpAuthPacketHeader, unknown>): Uint8Array;
    };
    const compose = internals.composeAuthHeaders;
    vi.spyOn(internals, "composeAuthHeaders").mockImplementation(function (this: unknown, headers) {
      headers.set(EpAuthPacketHeader.IPAddress, new Uint8Array(4)); // a C# client given a host name
      return compose.call(this, headers);
    });
    expect((await failure(connect(`ws://127.0.0.1:${server.port}`))).message).toContain("address");
  });

  it("does not open when an address changes on the way", async () => {
    const { server } = await node("ws", "127.0.0.1");
    const internals = EpConnection.prototype as unknown as {
      composeAuthHeaders(headers: Map<EpAuthPacketHeader, unknown>): Uint8Array;
    };
    const compose = internals.composeAuthHeaders;
    vi.spyOn(internals, "composeAuthHeaders").mockImplementation(function (this: unknown, headers) {
      const changed = new Map(headers);
      changed.set(EpAuthPacketHeader.IPAddress, Uint8Array.of(10, 9, 8, 7));
      return compose.call(this, changed);
    });
    await failure(connect(`ws://127.0.0.1:${server.port}`));
  });

  it("leaves the other encryption mode usable with a host name, sending no address", async () => {
    const { server, aes } = await node("ws");
    const { client } = await connect(`ws://localhost:${server.port}`, EncryptionMode.EncryptWithSessionKey);
    expect(await echo(client, "unbound")).toBe("unbound");
    expect(aes.contexts[0].initiatorAddress ?? null).toBeNull();
  });
});
