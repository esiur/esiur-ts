import { execFile } from "node:child_process";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";
import { afterEach, describe, expect, it } from "vitest";
import { t } from "../src/data/descriptors.js";
import { EpConnection } from "../src/protocol/EpConnection.js";
import type { EpResource } from "../src/protocol/EpResource.js";
import { EpServer } from "../src/protocol/EpServer.js";
import { Export } from "../src/resource/decorators.js";
import { Record } from "../src/resource/records.js";
import { Warehouse } from "../src/resource/Warehouse.js";
import type { IPermissionsManager } from "../src/security/permissions/IPermissionsManager.js";
import { Ruling } from "../src/security/permissions/Ruling.js";
import { MemoryStore } from "../src/stores/MemoryStore.js";

/** Records of the real C# node (interop/RecordProbe.cs) through a TypeScript relay. */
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

const execFileAsync = promisify(execFile);

type Proxy = EpResource & { [key: string]: any };

const item = (id: number, child: unknown = null) => ({
  Id: id,
  Total: 5_000_000_000 + id,
  Label: `item ${id}`,
  Rank: null,
  Codes: [id, id + 1],
  Shade: 20,
  Child: child,
});

/** With every integer as a number, however wide it arrived. */
function plain(value: unknown): unknown {
  if (typeof value === "bigint") return Number(value);
  if (ArrayBuffer.isView(value)) return Array.from(value as unknown as ArrayLike<unknown>, plain);
  if (Array.isArray(value)) return value.map(plain);
  if (value !== null && typeof value === "object")
    return Object.fromEntries(Object.entries(value).map(([key, field]) => [key, plain(field)]));
  return value;
}

describe("records of a C# node through a TypeScript relay", () => {
  const configuredPort = process.env.ESIUR_INTEROP_PORT;
  const endpoint = configuredPort == null ? "ws://127.0.0.1" : `ws://127.0.0.1:${configuredPort}`;
  const cleanup: (() => unknown)[] = [];
  afterEach(async () => {
    for (const end of cleanup.splice(0).reverse()) await end();
  });

  async function relay(): Promise<string> {
    const warehouse = new Warehouse();
    warehouse.registerManager(new AllowAll(), true);
    await warehouse.put("sys", new MemoryStore());
    await warehouse.open();
    const upstream = await EpConnection.connect(endpoint, warehouse);
    cleanup.push(() => upstream.close());
    const held = (await upstream.get("sys/records")) as EpResource;
    // Records of the relay under every id up to that of the probe, which its records are among.
    for (let i = 0n; i <= held.typeDefId! + 5n; i++) {
      class Filler extends Record {
        @Export(t.string) accessor wrong = "";
      }
      warehouse.getLocalTypeDefByType(Filler);
    }
    await warehouse.put("sys/relay", upstream.getAttachedResource(held.instanceId)!);
    const server = await EpServer.listen({ allowUnauthorized: true, port: 0, warehouse });
    cleanup.push(() => server.close());
    return `ws://127.0.0.1:${server.port}`;
  }

  it("are read, passed, returned and sent to a TypeScript client", async () => {
    const client = await EpConnection.connect(await relay(), new Warehouse());
    cleanup.push(() => client.close());
    const probe = (await client.get("sys/relay")) as Proxy;

    expect(plain(probe.Item)).toEqual(item(1, item(2)));
    expect(plain(probe.Items)).toEqual([item(3), item(4)]);
    const next = await probe.Next(5);
    expect(plain(next)).toEqual(item(6, item(5)));
    expect(await probe.Describe(next)).toBe("6|5000000006|item 6|null|6,7|Dark|5");
    expect(await probe.Describe({ Id: 1, Total: 2, Label: "x", Rank: 3, Codes: [4], Shade: 10, Child: null })).toBe(
      "1|2|x|3|4|Light|null",
    );

    const items: unknown[] = [];
    for await (const value of probe.Sequence(2)) items.push(plain(value));
    expect(items).toEqual([item(1), item(2)]);

    const made: unknown[] = [];
    probe.on("Made", (value: unknown) => made.push(plain(value)));
    await expect
      .poll(async () => {
        await probe.Raise(8);
        return made[0];
      })
      .toEqual(item(8));
  });

  it("are read by a C# client", async () => {
    const address = await relay();
    const assembly = fileURLToPath(new URL("./bin/Release/net10.0/InteropServer.dll", import.meta.url));
    const { stdout } = await execFileAsync("dotnet", [assembly], {
      env: { ...process.env, ESIUR_INTEROP_CLIENT_ENDPOINT: address, ESIUR_INTEROP_CLIENT_MODE: "records" },
      timeout: 15_000,
    });
    expect(stdout).toContain("ESIUR-DOTNET-RECORDS-OK");
  }, 20_000);
});
