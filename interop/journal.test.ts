import { spawn, type ChildProcess } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import net from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { EpConnection } from "../src/protocol/EpConnection.js";
import { Resource } from "../src/resource/Resource.js";
import { Record } from "../src/resource/records.js";
import { Warehouse } from "../src/resource/Warehouse.js";
import { MemoryStore } from "../src/stores/MemoryStore.js";
import { Export, Historical } from "../src/resource/decorators.js";
import { t } from "../src/data/descriptors.js";
import { Uuid } from "../src/data/Uuid.js";
import { FileJournalStore } from "./FileJournalStore.js";

// Phone tracker P0 (Delta docs/phone-tracker-plan.md): a TypeScript "phone"
// dials out to a .NET server that plays Delta Flow. The phone records GPS
// fixes into a historical property while offline; the server reads the
// journal after its saved cursor, acknowledges what it stored, and the phone
// deletes acknowledged entries. Covers reconnect, phone restart and lost
// entries (CursorExpired).

class PositionRecord extends Record {
  @Export(t.i32) accessor seq = 0;
  @Export(t.datetime) accessor fixUtc = new Date(0);
  @Export(t.f64) accessor latitude = 0;
  @Export(t.f64) accessor longitude = 0;
}

class Tracker extends Resource {
  @Export(t.record) @Historical() accessor position: PositionRecord | null = null;

  constructor(private readonly journal: FileJournalStore) {
    super();
  }

  @Export(t.u32, [t.rawData, t.u64])
  acknowledge(generation: Uint8Array, revision: bigint): number {
    return this.journal.acknowledge(this, new Uuid(generation), BigInt(revision));
  }

  record(seq: number): void {
    const fix = new PositionRecord();
    fix.seq = seq;
    fix.fixUtc = fixTime(seq);
    fix.latitude = 33.3 + seq / 10_000;
    fix.longitude = 44.4 + seq / 10_000;
    this.position = fix;
  }
}

function fixTime(seq: number): Date {
  return new Date(Date.UTC(2026, 11, 3, 8, 0, seq));
}

function restorePosition(value: unknown): unknown {
  if (value == null) return value;
  const saved = value as { seq: number; fixUtc: { $date: string }; latitude: number; longitude: number };
  const fix = new PositionRecord();
  fix.seq = saved.seq;
  fix.fixUtc = new Date(saved.fixUtc.$date);
  fix.latitude = saved.latitude;
  fix.longitude = saved.longitude;
  return fix;
}

interface ServerEvent {
  type: string;
  connection?: number;
  source?: string;
  seq?: number;
  revision?: number;
  generation?: string;
  head?: number;
  saved?: number;
  removed?: number;
  fixUtc?: string;
  historical?: boolean;
  valueType?: string;
  message?: string;
}

const events: ServerEvent[] = [];
let server: ChildProcess;
let port = 0;
let directory = "";

beforeAll(async () => {
  directory = mkdtempSync(join(tmpdir(), "esiur-phone-journal-"));
  port = await freePort();
  const assembly = fileURLToPath(new URL("./bin/Release/net10.0/InteropServer.dll", import.meta.url));
  server = spawn("dotnet", [assembly], {
    env: { ...process.env, ESIUR_INTEROP_JOURNAL_PORT: String(port), ESIUR_INTEROP_JOURNAL_PAGE: "2" },
    stdio: ["ignore", "pipe", "inherit"],
  });
  let buffer = "";
  server.stdout!.on("data", (chunk: Buffer) => {
    buffer += chunk.toString();
    let newline: number;
    while ((newline = buffer.indexOf("\n")) >= 0) {
      const line = buffer.slice(0, newline).trim();
      buffer = buffer.slice(newline + 1);
      if (line.startsWith("ESIUR-JOURNAL ")) events.push(JSON.parse(line.slice(14)) as ServerEvent);
    }
  });
  await waitFor(() => events.some((event) => event.type === "ready"), 15_000);
}, 20_000);

afterAll(() => {
  server?.kill();
  rmSync(directory, { recursive: true, force: true });
});

async function startPhone(file: string, maximumEntries = 100_000) {
  const journal = new FileJournalStore(file, restorePosition, maximumEntries);
  const warehouse = new Warehouse();
  await warehouse.put("sys", new MemoryStore(journal));
  const tracker = await warehouse.put("sys/tracker", new Tracker(journal));
  await warehouse.open();
  return { warehouse, tracker, journal };
}

function connect(warehouse: Warehouse) {
  return EpConnection.connect(`ws://127.0.0.1:${port}`, warehouse, { autoReconnect: false, serveRequests: true });
}

function of(connection: number, type?: string) {
  return events.filter((event) => event.connection === connection && (!type || event.type === type));
}

function failOnServerError() {
  const error = events.find((event) => event.type === "error");
  if (error) throw new Error(`.NET reader failed: ${error.message}`);
}

describe("phone tracker journal: TS phone dials a .NET reader", () => {
  it("delivers offline fixes after reconnect, restart and lost entries", async () => {
    const file = join(directory, "tracker-journal.json");

    // 1. Five fixes while offline, then the first connection.
    let phone = await startPhone(file);
    for (let seq = 1; seq <= 5; seq++) phone.tracker.record(seq);
    let client = await connect(phone.warehouse);
    await waitFor(() => { failOnServerError(); return of(1, "caught-up").length === 1; });
    const attached = of(1, "attached")[0];
    expect(attached.historical).toBe(true);
    expect(attached.head).toBe(5);
    expect(of(1, "entry").map((event) => event.seq)).toEqual([1, 2, 3, 4, 5]);
    expect(of(1, "entry").every((event) => event.source === "journal")).toBe(true);
    expect(of(1, "entry").map((event) => event.fixUtc)).toEqual(
      [1, 2, 3, 4, 5].map((seq) => fixTime(seq).toISOString().replace("Z", "0000Z")));
    expect(phone.journal.pending(phone.tracker)).toBe(0);

    // 2. Fixes while connected arrive live and are acknowledged one by one.
    for (let seq = 6; seq <= 8; seq++) phone.tracker.record(seq);
    await waitFor(() => { failOnServerError(); return of(1, "entry").length === 8; });
    expect(of(1, "entry").slice(5).map((event) => [event.source, event.seq])).toEqual([
      ["live", 6], ["live", 7], ["live", 8],
    ]);
    await waitFor(() => phone.journal.pending(phone.tracker) === 0);

    // 3. Connection lost, four fixes, the app restarts, two more fixes.
    client.close();
    for (let seq = 9; seq <= 12; seq++) phone.tracker.record(seq);
    await phone.warehouse.close();
    phone = await startPhone(file);
    expect(phone.journal.pending(phone.tracker)).toBe(4);
    for (let seq = 13; seq <= 14; seq++) phone.tracker.record(seq);
    client = await connect(phone.warehouse);
    await waitFor(() => { failOnServerError(); return of(2, "caught-up").length === 1; });
    expect(of(2, "attached")[0].generation).toBe(attached.generation);
    expect(of(2, "gap")).toEqual([]);
    expect(of(2, "entry").map((event) => event.seq)).toEqual([9, 10, 11, 12, 13, 14]);
    expect(phone.journal.pending(phone.tracker)).toBe(0);

    // 4. A long outage with a retention cap of four: the oldest six are lost
    //    and the reader is told so.
    client.close();
    await phone.warehouse.close();
    phone = await startPhone(file, 4);
    for (let seq = 15; seq <= 24; seq++) phone.tracker.record(seq);
    client = await connect(phone.warehouse);
    await waitFor(() => { failOnServerError(); return of(3, "caught-up").length === 1; });
    expect(of(3, "gap").length).toBe(1);
    expect(of(3, "entry").map((event) => event.seq)).toEqual([21, 22, 23, 24]);

    // Across everything: no duplicates, revisions only move forward.
    const stored = events.filter((event) => event.type === "entry");
    expect(new Set(stored.map((event) => event.seq)).size).toBe(stored.length);
    const revisions = stored.map((event) => event.revision!);
    expect(revisions).toEqual([...revisions].sort((a, b) => a - b));

    client.close();
    await phone.warehouse.close();
  }, 30_000);
});

function freePort(): Promise<number> {
  return new Promise((resolve, reject) => {
    const listener = net.createServer();
    listener.once("error", reject);
    listener.listen(0, "127.0.0.1", () => {
      const address = listener.address();
      const selected = typeof address === "object" && address ? address.port : 0;
      listener.close((error) => (error ? reject(error) : resolve(selected)));
    });
  });
}

function waitFor(predicate: () => boolean, timeoutMs = 10_000): Promise<void> {
  return new Promise((resolve, reject) => {
    const start = Date.now();
    const tick = (): void => {
      try {
        if (predicate()) return resolve();
      } catch (error) {
        return reject(error);
      }
      if (Date.now() - start > timeoutMs)
        return reject(new Error(`waitFor timed out; server events:\n${events.map((e) => JSON.stringify(e)).join("\n")}`));
      setTimeout(tick, 20);
    };
    tick();
  });
}
