import { connect } from "node:net";
import { afterEach, describe, expect, it, vi } from "vitest";
import { NetworkBuffer } from "../../src/net/NetworkBuffer.js";
import type { ISocket } from "../../src/net/sockets/ISocket.js";
import { SocketState } from "../../src/net/sockets/SocketState.js";
import { EpConnection } from "../../src/protocol/EpConnection.js";
import { EpHttpServer } from "../../src/protocol/EpHttpHandler.js";
import { RemoteTypeDef } from "../../src/protocol/RemoteTypeDef.js";
import { Warehouse } from "../../src/resource/Warehouse.js";
import { MemoryStore } from "../../src/stores/MemoryStore.js";

const cleanup: (() => unknown)[] = [];
afterEach(async () => {
  while (cleanup.length) await cleanup.pop()!();
});

/** Send raw bytes to a port and resolve with the first line of what comes back. */
function rawRequest(port: number, request: string): Promise<string> {
  return new Promise((resolve, reject) => {
    const socket = connect(port, "127.0.0.1", () => socket.write(request));
    let received = "";
    socket.on("data", (chunk) => {
      received += chunk.toString("latin1");
      if (received.includes("\r\n")) {
        socket.destroy();
        resolve(received.split("\r\n")[0]);
      }
    });
    socket.on("error", reject);
    socket.on("close", () => resolve(received.split("\r\n")[0]));
  });
}

async function listen() {
  const wh = new Warehouse();
  await wh.put("sys", new MemoryStore());
  await wh.open();
  const server = await EpHttpServer.listen({ port: 0, warehouse: wh });
  cleanup.push(() => server.close());
  return server;
}

describe("a request target that is not a URL", () => {
  it("is answered with 400 and leaves the server running", async () => {
    const server = await listen();
    expect(await rawRequest(server.port, "GET //x:y HTTP/1.1\r\nHost: a\r\n\r\n")).toMatch(/^HTTP\/1\.1 400/);
    expect(await rawRequest(server.port, "GET /elsewhere HTTP/1.1\r\nHost: a\r\n\r\n")).toMatch(/^HTTP\/1\.1 404/);
  });

  it("is refused as an upgrade and leaves the server running", async () => {
    const server = await listen();
    const upgrade =
      "GET //x:y HTTP/1.1\r\nHost: a\r\nConnection: Upgrade\r\nUpgrade: websocket\r\n" +
      "Sec-WebSocket-Version: 13\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n" +
      "Sec-WebSocket-Protocol: EP\r\n\r\n";
    expect(await rawRequest(server.port, upgrade)).toMatch(/^HTTP\/1\.1 400/);
    expect(await rawRequest(server.port, "GET /elsewhere HTTP/1.1\r\nHost: a\r\n\r\n")).toMatch(/^HTTP\/1\.1 404/);
  });
});

describe("an error thrown while reading what a peer sent", () => {
  it("closes that connection and is not thrown into the socket", () => {
    const connection = new EpConnection();
    const close = vi.fn();
    const socket = { state: SocketState.Established, send: vi.fn(), close, destroy: vi.fn() } as unknown as ISocket;
    connection.assign(socket);
    vi.spyOn(connection as unknown as { dataReceived(buffer: NetworkBuffer): void }, "dataReceived").mockImplementation(
      () => {
        throw new Error("Truncated encrypted packet.");
      },
    );

    const buffer = new NetworkBuffer();
    buffer.write(Uint8Array.of(1, 2, 3));
    expect(() => connection.networkReceive(socket, buffer)).not.toThrow();
    expect(close).toHaveBeenCalled();
  });
});

describe("a record property the peer named __proto__", () => {
  it("is an ordinary property and does not become the record's prototype", () => {
    const typeDef = new RemoteTypeDef();
    const record = typeDef.createInstance();
    typeDef.setProperty(record, "__proto__", new Map());
    typeDef.setProperty(record, "name", "x");

    expect(record instanceof Map).toBe(false);
    expect(Object.getPrototypeOf(record)).toBe(Object.prototype);
    expect(Object.keys(record)).toEqual(["__proto__", "name"]);
  });
});
