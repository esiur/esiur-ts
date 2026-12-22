import { connect } from "node:net";
import { afterEach, describe, expect, it, vi } from "vitest";
import { parse, parseAsync } from "../../src/data/Codec.js";
import { ParserLimitException } from "../../src/data/ParserGuard.js";
import { Tdu } from "../../src/data/Tdu.js";
import { TduIdentifier } from "../../src/data/TduIdentifier.js";
import { NetworkBuffer } from "../../src/net/NetworkBuffer.js";
import type { ISocket } from "../../src/net/sockets/ISocket.js";
import { SocketState } from "../../src/net/sockets/SocketState.js";
import { EpAuthPacketCommand } from "../../src/net/packets/EpAuthPacketCommand.js";
import { EpConnection } from "../../src/protocol/EpConnection.js";
import { EpHttpServer } from "../../src/protocol/EpHttpHandler.js";
import { AuthenticationMode } from "../../src/security/AuthenticationMode.js";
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
  const server = await EpHttpServer.listen({ allowUnauthorized: true, port: 0, warehouse: wh });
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

describe("a packet that declares more than the host's maximumPacketSize", () => {
  it("closes the connection instead of being waited for", () => {
    function feed(limit: number | undefined) {
      const warehouse = new Warehouse();
      if (limit !== undefined) warehouse.configuration.parser.maximumPacketSize = limit;
      const connection = new EpConnection();
      connection.warehouse = warehouse;
      const close = vi.fn();
      const socket = { state: SocketState.Established, send: vi.fn(), close, destroy: vi.fn() } as unknown as ISocket;
      connection.assign(socket);
      connection.startResponderHandshake();
      cleanup.push(() => connection.close());
      const buffer = new NetworkBuffer();
      // An Initialize whose value declares 1 MiB, of which nothing has come.
      buffer.write(Uint8Array.of(0x20, 0x58, 0x10, 0x00, 0x00));
      connection.networkReceive(socket, buffer);
      return close;
    }
    expect(feed(undefined)).not.toHaveBeenCalled();
    expect(feed(64 * 1024)).toHaveBeenCalled();
  });
});

describe("a second Initialize on one connection", () => {
  it("is refused instead of starting the handshake again", () => {
    const connection = new EpConnection();
    connection.startResponderHandshake();
    cleanup.push(() => connection.close());
    const inner = connection as unknown as {
      failAuthentication(error: unknown): void;
      handleAuthPacket(packet: unknown): void;
    };
    // Kept from closing, so that what the second one meets is seen.
    const failed = vi.spyOn(inner, "failAuthentication").mockImplementation(() => undefined);
    const packet = { command: EpAuthPacketCommand.Initialize, authMode: AuthenticationMode.None };

    inner.handleAuthPacket(packet);
    expect(failed.mock.calls.map(([error]) => String(error)).join()).not.toMatch(/already initialized/);
    inner.handleAuthPacket(packet);
    expect(String(failed.mock.calls.at(-1)![0])).toMatch(/already initialized/);
  });
});

describe("a unit that arrives in many small pieces", () => {
  it("is gathered without copying what is held for every piece", () => {
    const buffer = new NetworkBuffer();
    const piece = new Uint8Array(64).fill(9);
    const total = 4 * 1024 * 1024;
    buffer.holdFor(Uint8Array.of(1), 0, 1, total);
    const started = performance.now();
    for (let held = 1; held < total; held += piece.length) buffer.write(piece);
    expect(performance.now() - started).toBeLessThan(2_000);

    const read = buffer.read()!;
    expect(read.length).toBeGreaterThanOrEqual(total);
    expect(read.buffer.byteLength).toBe(read.length);
    expect([read[0], read[1], read[read.length - 1]]).toEqual([1, 9, 9]);
    expect(buffer.read()).toBeNull();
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

describe("a value nested without bound", () => {
  /** `levels` lists, each holding the next, around a null. */
  function nested(levels: number): Uint8Array {
    let value: Uint8Array = Uint8Array.of(TduIdentifier.Null);
    for (let i = 0; i < levels; i++) value = new Tdu(TduIdentifier.List, value, value.length).composed;
    return value;
  }

  it("is refused past the limit, synchronously and asynchronously", async () => {
    expect(() => parse(nested(100))).not.toThrow();
    expect(() => parse(nested(200))).toThrow(ParserLimitException);
    await expect(parseAsync(nested(200), 0, null, undefined, null)).rejects.toBeInstanceOf(ParserLimitException);
    // Far more levels than a stack holds end the same way, and not in a RangeError.
    expect(() => parse(nested(100_000))).toThrow(ParserLimitException);
  });
});
