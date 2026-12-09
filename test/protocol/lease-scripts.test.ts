import { readFileSync } from "node:fs";
import { afterEach, describe, expect, it } from "vitest";
import type { AsyncException } from "../../src/core/AsyncException.js";
import { AsyncReply } from "../../src/core/AsyncReply.js";
import { ErrorType } from "../../src/core/ErrorType.js";
import { t } from "../../src/data/descriptors.js";
import { RaggedTensor, type RaggedDimension } from "../../src/data/RaggedTensor.js";
import { Tensor } from "../../src/data/Tensor.js";
import { EpPacket } from "../../src/net/packets/EpPacket.js";
import { EpPacketMethod } from "../../src/net/packets/EpPacketMethod.js";
import { EpConnection } from "../../src/protocol/EpConnection.js";
import { EpServer } from "../../src/protocol/EpServer.js";
import { Export } from "../../src/resource/decorators.js";
import { Resource } from "../../src/resource/Resource.js";
import { Warehouse } from "../../src/resource/Warehouse.js";
import type { IPermissionsManager } from "../../src/security/permissions/IPermissionsManager.js";
import { Ruling } from "../../src/security/permissions/Ruling.js";
import { MemoryStore } from "../../src/stores/MemoryStore.js";

/**
 * The `leaseScripts` section of `tensor-v1.json` (docs/tensor-arguments.md, "Conformance") replayed
 * against the connection: the packets a side receives from its peer, in order, over a WebSocket
 * between two esiur-ts peers, with the outcome the script expects. The peer is made inert to
 * requests so that only the script answers; its packets are written to the socket as they are.
 *
 * An owner and a node are the side that accepted the connection (odd ids), a caller the side that
 * opened it (even ids). A node script calls function 0 of resource 7 with callback 5; a caller
 * script makes that call itself, with every tensor leased.
 */

interface Script {
  name: string;
  side: "owner" | "caller" | "node";
  opened: boolean;
  leases: Array<{ leaseId: number; dtype: string; shape: number[]; offsets?: number[][] }>;
  limits: { maximumAllocationSize: number; maximumPacketSize: number };
  steps: Array<{ from: "peer" | "self"; packet: string }>;
  expect:
    | { kind: "error"; on: "reply" | "call"; errorType: "Management" | "Exception"; code: number; message: string | null }
    | { kind: "reply"; packet: string }
    | { kind: "ownTensor"; leaseId: number }
    | { kind: "ignored" };
}

const fixture = JSON.parse(readFileSync(new URL("../conformance/fixtures/tensor-v1.json", import.meta.url), "utf8")) as {
  leaseScripts: Script[];
};

class AllowAll implements IPermissionsManager {
  readonly managerCategory = "permissions" as const;
  readonly settings = undefined;
  applicable(): Ruling {
    return Ruling.Allowed;
  }
  initialize(): boolean {
    return true;
  }
}

class Probe extends Resource {
  calls = 0;

  @Export(t.f64, [t.tensor(t.f32)])
  take(x: Tensor): number {
    this.calls++;
    return x.shape[0];
  }
}

const open: (() => Promise<void>)[] = [];

afterEach(async () => {
  for (const close of open.splice(0)) await close();
});

function waitFor(predicate: () => boolean, what: string, timeoutMs = 5000): Promise<void> {
  return new Promise((resolve, reject) => {
    const started = Date.now();
    const tick = (): void => {
      if (predicate()) return resolve();
      if (Date.now() - started > timeoutMs) return reject(new Error(`Timed out waiting for ${what}.`));
      setTimeout(tick, 5);
    };
    tick();
  });
}

const sleep = (ms: number): Promise<void> => new Promise((resolve) => setTimeout(resolve, ms));

const hex = (bytes: Uint8Array): string => Buffer.from(bytes).toString("hex");
const bytesOf = (text: string): Uint8Array => new Uint8Array(Buffer.from(text, "hex"));

function failure<T>(reply: PromiseLike<T>): Promise<AsyncException> {
  return new Promise((resolve, reject) => {
    reply.then(
      (value) => reject(new Error(`Expected a failure, got ${String(value)}.`)),
      (error: AsyncException) => resolve(error),
    );
  });
}

interface Internals {
  callbackCounter: number;
  requests: Map<number, AsyncReply>;
  processRequest: (...args: unknown[]) => void;
}
const internals = (connection: EpConnection): Internals => connection as unknown as Internals;

/** Every packet a side sends from now on, whole. */
function capture(connection: EpConnection): Uint8Array[] {
  const sent: Uint8Array[] = [];
  const send = connection.send.bind(connection);
  connection.send = (message: Uint8Array): void => {
    sent.push(message.slice());
    send(message);
  };
  return sent;
}

/** A reply the side waits for under `callbackId`, as if it had sent the request. */
function expectReply(connection: EpConnection, callbackId: number): AsyncReply {
  const reply = new AsyncReply();
  internals(connection).requests.set(callbackId, reply);
  return reply;
}

function callbackOf(packet: Uint8Array): number {
  const parsed = new EpPacket();
  parsed.parse(packet, 0, packet.length);
  return parsed.callbackId;
}

/** A float tensor of `shape` whose element i is i + 0.5, as the owner's leases of the scripts. */
function ownerTensor(shape: number[]): Tensor {
  let length = 1;
  for (const size of shape) length *= size;
  return new Tensor(t.f32, shape, Float32Array.from({ length }, (_, i) => i + 0.5));
}

/** The owner's value of a lease: a tensor, or with `offsets` a ragged value over such a values tensor. */
function ownerValue(shape: number[], offsets?: number[][]): Tensor | RaggedTensor {
  if (!offsets) return ownerTensor(shape);
  const ragged = shape as unknown as RaggedDimension[];
  const values = [offsets[offsets.length - 1].at(-1)!, ...(ragged.slice(ragged.lastIndexOf("~") + 1) as number[])];
  return new RaggedTensor(t.f32, ragged, offsets.map((list) => Uint32Array.from(list)), ownerTensor(values));
}

async function startPair(): Promise<{ warehouse: Warehouse; probe: Probe; client: EpConnection; server: EpConnection }> {
  const warehouse = new Warehouse();
  warehouse.registerManager(new AllowAll(), true);
  await warehouse.put("sys", new MemoryStore());
  const probe = await warehouse.put("sys/probe", new Probe());
  await warehouse.open();
  // The scripts call resource 7.
  const getById = warehouse.getById.bind(warehouse);
  warehouse.getById = ((id: number) => (id === 7 ? probe : getById(id))) as typeof warehouse.getById;

  const listener = await EpServer.listen({ port: 0, warehouse, allowUnauthorized: true });
  const client = await EpConnection.connect(`ws://127.0.0.1:${listener.port}`, new Warehouse());
  open.unshift(async () => {
    client.close();
    await listener.close();
  });
  await waitFor(() => listener.connections.size === 1 && [...listener.connections][0].isAuthenticated, "the node's end");
  return { warehouse, probe, client, server: [...listener.connections][0] };
}

describe("leaseScripts", () => {
  it.each(fixture.leaseScripts)("$name", async (script) => {
    const pair = await startPair();
    const self = script.opened ? pair.client : pair.server;
    const peer = script.opened ? pair.server : pair.client;
    // Only the script answers the side's requests.
    internals(peer).processRequest = () => undefined;

    const parser = pair.warehouse.configuration.parser;
    if (script.limits.maximumAllocationSize > 0) parser.maximumAllocationSize = script.limits.maximumAllocationSize;
    if (script.limits.maximumPacketSize > 0) parser.maximumPacketSize = script.limits.maximumPacketSize;

    for (const lease of script.leases) {
      expect(lease.dtype).toBe("float32");
      (self.leases as unknown as { nextId: number }).nextId = lease.leaseId;
      expect(self.leases.registerOwnedLease(ownerValue(lease.shape, lease.offsets), { idle: true })).toBe(lease.leaseId);
    }

    const sent = capture(self);
    const lastPeerRequest = script.steps
      .filter((step) => step.from === "peer" && bytesOf(step.packet)[0] >> 6 === EpPacketMethod.Request)
      .at(-1);
    const expected = script.expect;
    const reply =
      expected.kind === "error" && expected.on === "reply" ? expectReply(peer, callbackOf(bytesOf(lastPeerRequest!.packet))) : null;
    let call: AsyncReply | null = null;
    let argument: Tensor | null = null;
    // A node script's call is answered under callback 5; its first read uses callback 1.
    if (script.side === "node") {
      call = expectReply(peer, 5);
      internals(self).callbackCounter = 0;
    }

    let compared = 0;
    for (const [i, step] of script.steps.entries()) {
      if (step.from === "self") {
        if (script.side === "caller" && i === 0) {
          // The caller's call: function 0 of resource 7, callback 5, its tensor leased.
          internals(self).callbackCounter = 4;
          self.inlineTensorLimit = 1;
          argument = new Tensor(t.f32, [2, 3], new Float32Array(6));
          call = self.invoke(7, 0, argument);
        }
        await waitFor(() => sent.length > compared, `the side to send step ${i}`);
        expect(hex(sent[compared])).toBe(step.packet);
        compared++;
      } else {
        peer.send(bytesOf(step.packet));
        await sleep(20);
      }
    }

    switch (expected.kind) {
      case "error": {
        const error = await failure(expected.on === "reply" ? reply! : call!);
        expect(error.type).toBe(expected.errorType === "Management" ? ErrorType.Management : ErrorType.Exception);
        expect(error.code).toBe(expected.code);
        if (expected.message !== null) expect(error.message).toBe(expected.message);
        if (script.side === "node") expect(pair.probe.calls).toBe(0);
        break;
      }
      case "reply":
        await waitFor(() => sent.length > compared, "the reply");
        expect(hex(sent[compared])).toBe(expected.packet);
        break;
      case "ownTensor":
        expect(await call!).toBe(argument);
        expect(self.leases.ownedCount).toBe(0);
        break;
      case "ignored":
        await sleep(50);
        expect(sent).toHaveLength(compared);
        expect(self.isConnected).toBe(true);
        expect(self.leases.ownedCount).toBe(script.leases.length);
        break;
    }
  });
});
