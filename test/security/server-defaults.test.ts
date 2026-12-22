import { connect } from "node:net";
import { afterEach, describe, expect, it } from "vitest";
import { merge, stringToBytes } from "../../src/data/DC.js";
import { ExceptionCode } from "../../src/core/ExceptionCode.js";
import { EpConnection } from "../../src/protocol/EpConnection.js";
import { t } from "../../src/data/descriptors.js";
import { Export } from "../../src/resource/decorators.js";
import { Resource } from "../../src/resource/Resource.js";
import { EpHttpServer } from "../../src/protocol/EpHttpHandler.js";
import { EpServer, type EpServerOptions } from "../../src/protocol/EpServer.js";
import { Warehouse } from "../../src/resource/Warehouse.js";
import { AuthenticationMode } from "../../src/security/AuthenticationMode.js";
import {
  IdentityPassword,
  PasswordAuthenticationHandler,
  PasswordAuthenticationProvider,
  PasswordHash,
} from "../../src/security/providers/index.js";
import { MemoryStore } from "../../src/stores/MemoryStore.js";

const password = stringToBytes("correct horse battery staple");
const salt = Uint8Array.of(8, 6, 7, 5, 3, 0, 9, 1, 2, 3, 4, 5, 6, 7, 8, 9);

class Accounts extends PasswordAuthenticationProvider {
  override getSelfIdentityAndCredential(): IdentityPassword {
    return new IdentityPassword("alice", password);
  }
  override getSelfCredential(): Uint8Array | null {
    return password;
  }
  override getHostedAccountCredential(identity: string): PasswordHash {
    return identity === "alice"
      ? new PasswordHash(PasswordAuthenticationHandler.computeSha3(merge(password, salt)), salt)
      : new PasswordHash();
  }
}

class Secret extends Resource {
  @Export(t.string, [])
  read(): string {
    return "kept";
  }
}

const cleanup: (() => unknown)[] = [];

const PASSWORD = ["password-sha3-v1"];

async function serve(options: Partial<EpServerOptions> = {}): Promise<string> {
  const warehouse = new Warehouse();
  await warehouse.put("sys", new MemoryStore());
  warehouse.registerAuthenticationProvider(new Accounts());
  await warehouse.open();
  const server = await EpServer.listen({ port: 0, warehouse, ...options });
  cleanup.push(() => server.close());
  return `ws://127.0.0.1:${server.port}`;
}

async function signIn(endpoint: string): Promise<EpConnection> {
  const client = await EpConnection.connect(endpoint, new Warehouse(), {
    authenticationMode: AuthenticationMode.InitializerIdentity,
    identity: "alice",
    authenticationProvider: new Accounts(),
  });
  cleanup.push(() => client.close());
  return client;
}

describe("what a server accepts unless told otherwise", () => {
  it("refuses a peer that does not authenticate", async () => {
    const endpoint = await serve({ allowedAuthenticationProviders: PASSWORD });
    await expect(EpConnection.connect(endpoint, new Warehouse())).rejects.toThrow();
    expect((await signIn(endpoint)).isAuthenticated).toBe(true);
  });

  it("accepts one when allowUnauthorized is set", async () => {
    const client = await EpConnection.connect(await serve({ allowUnauthorized: true }), new Warehouse());
    cleanup.push(() => client.close());
    expect(client).toBeInstanceOf(EpConnection);
  });

  it("refuses an unencrypted session when encryption is required", async () => {
    const endpoint = await serve({
      requireEncryption: true,
      allowUnauthorized: true,
      allowedAuthenticationProviders: PASSWORD,
    });
    await expect(EpConnection.connect(endpoint, new Warehouse())).rejects.toThrow();
    await expect(signIn(endpoint)).rejects.toThrow();
  });

  it("refuses a registered authentication protocol that is not in the allowed list", async () => {
    await expect(signIn(await serve({ allowedAuthenticationProviders: [] }))).rejects.toThrow();
    await expect(signIn(await serve({ allowedAuthenticationProviders: ["another"] }))).rejects.toThrow();
  });

  it("refuses the SHA3 password protocol unless the list names it", async () => {
    await expect(signIn(await serve())).rejects.toThrow();
    expect(new Accounts().defaultName).toBe(PASSWORD[0]);
    expect((await signIn(await serve({ allowedAuthenticationProviders: PASSWORD }))).isAuthenticated).toBe(true);
  });
});

describe("a WebSocket upgrade from a page", () => {
  /** The status a raw upgrade is answered with. */
  function upgrade(port: number, origin: string | null): Promise<string> {
    return new Promise((resolve, reject) => {
      const socket = connect(port, "127.0.0.1", () =>
        socket.write(
          "GET /esiur HTTP/1.1\r\nHost: a\r\nConnection: Upgrade\r\nUpgrade: websocket\r\n" +
            "Sec-WebSocket-Version: 13\r\nSec-WebSocket-Protocol: EP\r\n" +
            "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n" +
            (origin === null ? "" : `Origin: ${origin}\r\n`) +
            "\r\n",
        ),
      );
      let received = "";
      socket.on("data", (chunk) => {
        received += chunk.toString("latin1");
        if (received.includes("\r\n")) {
          socket.destroy();
          resolve(received.split(" ")[1]!);
        }
      });
      socket.on("error", reject);
    });
  }

  it("is refused from an origin that is not allowed, by both servers", async () => {
    const warehouse = new Warehouse();
    await warehouse.put("sys", new MemoryStore());
    await warehouse.open();
    const options = { port: 0, warehouse, allowUnauthorized: true, allowedOrigins: ["https://app.example"] };
    for (const server of [await EpServer.listen(options), await EpHttpServer.listen(options)]) {
      cleanup.push(() => server.close());
      expect(await upgrade(server.port, "https://elsewhere.example")).toBe("403");
      expect(await upgrade(server.port, "https://app.example")).toBe("101");
      expect(await upgrade(server.port, null)).toBe("101");
    }
  });
});

afterEach(async () => {
  for (const close of cleanup.splice(0).reverse()) await close();
});

describe("what a connection a node opened serves", () => {
  async function pair(serveRequests?: boolean): Promise<{ accepted: EpConnection; clientWarehouse: Warehouse }> {
    const warehouse = new Warehouse();
    await warehouse.put("sys", new MemoryStore());
    await warehouse.open();
    const server = await EpServer.listen({ port: 0, warehouse, allowUnauthorized: true });
    cleanup.push(() => server.close());

    const clientWarehouse = new Warehouse();
    await clientWarehouse.put("local", new MemoryStore());
    await clientWarehouse.put("local/secret", new Secret());
    await clientWarehouse.open();
    const client = await EpConnection.connect(`ws://127.0.0.1:${server.port}`, clientWarehouse, { serveRequests });
    cleanup.push(() => client.close());
    await new Promise((resolve) => setTimeout(resolve, 20));
    return { accepted: [...server.connections][0]!, clientWarehouse };
  }

  it("refuses the node it is opened to its resources", async () => {
    const { accepted } = await pair();
    await expect(accepted.get("local/secret")).rejects.toMatchObject({ code: ExceptionCode.NotAllowed });
  });

  it("serves them when it was opened to serve", async () => {
    const { accepted } = await pair(true);
    const secret = (await accepted.get("local/secret")) as unknown as { read(): PromiseLike<string> };
    expect(await secret.read()).toBe("kept");
  });
});
