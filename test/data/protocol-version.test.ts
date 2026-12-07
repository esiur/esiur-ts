import { afterEach, describe, it, expect } from "vitest";
import {
  EpAuthPacketHeader,
  EP_PROTOCOL_VERSION,
  EP_PROTOCOL_VERSION_UNSTATED,
} from "../../src/net/packets/EpAuthPacketHeader.js";
import { EpConnection } from "../../src/protocol/EpConnection.js";
import { EpServer } from "../../src/protocol/EpServer.js";
import { Warehouse } from "../../src/resource/Warehouse.js";
import { MemoryStore } from "../../src/stores/MemoryStore.js";

/**
 * docs/tensor-type.md, "Compatibility": a peer states the protocol version in
 * the `Version` session header, an absent header means version 1, and a
 * handshake between different versions fails with both versions named.
 *
 * Both ends of these tests are this library, so one end is made to state
 * another version (or none) by wrapping the method that fills the local
 * session headers, for one handshake direction only.
 */

type Direction = "initiator" | "responder";

interface HandshakeInternals {
  direction: Direction | null;
  localHeaders: Map<EpAuthPacketHeader, unknown>;
  populateLocalLimitHeaders(): void;
}

const prototype = EpConnection.prototype as unknown as HandshakeInternals;
const original = prototype.populateLocalLimitHeaders;

/** Make every connection of `direction` state `version`; `undefined` states none. */
function stateVersion(direction: Direction, version: number | undefined): void {
  prototype.populateLocalLimitHeaders = function (this: HandshakeInternals): void {
    original.call(this);
    if (this.direction !== direction) return;
    if (version === undefined) this.localHeaders.delete(EpAuthPacketHeader.Version);
    else this.localHeaders.set(EpAuthPacketHeader.Version, version);
  };
}

async function startServer(): Promise<{ server: EpServer; warehouse: Warehouse }> {
  const warehouse = new Warehouse();
  await warehouse.put("sys", new MemoryStore());
  await warehouse.open();
  const server = await EpServer.listen({ port: 0, warehouse, allowUnauthorized: true });
  return { server, warehouse };
}

async function connectError(server: EpServer): Promise<Error> {
  try {
    const client = await EpConnection.connect(`ws://127.0.0.1:${server.port}`);
    client.close();
  } catch (error) {
    return error as Error;
  }
  throw new Error("The handshake completed.");
}

afterEach(() => {
  prototype.populateLocalLimitHeaders = original;
});

describe("protocol version check", () => {
  it("is version 2, and an unstated version is 1", () => {
    expect(EP_PROTOCOL_VERSION).toBe(2);
    expect(EP_PROTOCOL_VERSION_UNSTATED).toBe(1);
    expect(EpAuthPacketHeader.Version).toBe(0);
  });

  it("states the version in both directions of a handshake", async () => {
    const { server, warehouse } = await startServer();
    try {
      const client = await EpConnection.connect(`ws://127.0.0.1:${server.port}`);
      const serverConnection = [...server.connections][0];

      expect(client.session.localHeaders.get(EpAuthPacketHeader.Version)).toBe(2);
      expect(client.session.remoteHeaders.get(EpAuthPacketHeader.Version)).toBe(2);
      expect(serverConnection.session.localHeaders.get(EpAuthPacketHeader.Version)).toBe(2);
      expect(serverConnection.session.remoteHeaders.get(EpAuthPacketHeader.Version)).toBe(2);

      client.close();
    } finally {
      await server.close();
      await warehouse.close();
    }
  });

  it("responder refuses an initiator that states another version", async () => {
    const { server, warehouse } = await startServer();
    try {
      stateVersion("initiator", 3);
      const error = await connectError(server);
      // The refusal is the responder's, relayed to the initiator.
      expect(error.message).toMatch(/version mismatch/i);
      expect(error.message).toMatch(/remote peer speaks version 3\b/);
      expect(error.message).toMatch(/this peer speaks version 2\b/);
      await expect.poll(() => server.connections.size, { timeout: 1_000 }).toBe(0);
    } finally {
      await server.close();
      await warehouse.close();
    }
  });

  it("responder treats an initiator that states no version as version 1", async () => {
    const { server, warehouse } = await startServer();
    try {
      stateVersion("initiator", undefined); // what a 3.2 peer sends
      const error = await connectError(server);
      expect(error.message).toMatch(/remote peer speaks version 1\b/);
      expect(error.message).toMatch(/this peer speaks version 2\b/);
    } finally {
      await server.close();
      await warehouse.close();
    }
  });

  it("initiator refuses a responder that states another version", async () => {
    const { server, warehouse } = await startServer();
    try {
      stateVersion("responder", 7);
      const error = await connectError(server);
      expect(error.message).toMatch(/remote peer speaks version 7\b/);
      expect(error.message).toMatch(/this peer speaks version 2\b/);
    } finally {
      await server.close();
      await warehouse.close();
    }
  });

  it("initiator treats a responder that states no version as version 1", async () => {
    const { server, warehouse } = await startServer();
    try {
      stateVersion("responder", undefined); // a 3.2 responder ignores the header and answers without it
      const error = await connectError(server);
      expect(error.message).toMatch(/remote peer speaks version 1\b/);
      expect(error.message).toMatch(/this peer speaks version 2\b/);
    } finally {
      await server.close();
      await warehouse.close();
    }
  });
});
