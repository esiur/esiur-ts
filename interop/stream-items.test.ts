import { execFile } from "node:child_process";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";
import { afterEach, describe, expect, it } from "vitest";
import type { AsyncStreamReply } from "../src/core/AsyncStreamReply.js";
import { t } from "../src/data/descriptors.js";
import { Tensor } from "../src/data/Tensor.js";
import { StreamMode } from "../src/data/types/StreamMode.js";
import { EpConnection } from "../src/protocol/EpConnection.js";
import type { EpResource } from "../src/protocol/EpResource.js";
import { EpServer } from "../src/protocol/EpServer.js";
import { Export } from "../src/resource/decorators.js";
import { Record as EsiurRecord } from "../src/resource/records.js";
import { Resource } from "../src/resource/Resource.js";
import { Warehouse } from "../src/resource/Warehouse.js";
import type { IPermissionsManager } from "../src/security/permissions/IPermissionsManager.js";
import { Ruling } from "../src/security/permissions/Ruling.js";
import { MemoryStore } from "../src/stores/MemoryStore.js";

/**
 * Streams between TypeScript and the real C# library in both directions, and through a relay
 * (docs/stream-items.md): an item is `[Value]` on the wire and is asked for with `[Execution]`,
 * and arrives as the function gave it. interop/StreamProbe.cs is the C# node and the C# client.
 */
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

const items = (): unknown[] => [
  5, "Hello", null, [], [1, 2], [[1, 2]], [null], [[]], [5, null], true, Tensor.fromArray(t.f32, [0.5, 2]), "last",
];

class StreamedLabel extends EsiurRecord {
  @Export(t.string) accessor text = "";
}

/** The functions of interop/StreamProbe.cs. */
class StreamProbe extends Resource {
  @Export(t.dynamic, [], { streamMode: StreamMode.Pull })
  async *pulled(): AsyncGenerator<unknown> {
    yield* items();
  }

  @Export(t.dynamic, [], { streamMode: StreamMode.Push })
  *pushed(): Generator<unknown> {
    yield* items();
  }

  @Export(t.record, [t.i32], { streamMode: StreamMode.Push })
  *labels(count: number): Generator<StreamedLabel> {
    for (let i = 1; i <= count; i++) {
      const label = new StreamedLabel();
      label.text = `label ${i}`;
      yield label;
    }
  }
}

/** With every number as one, however wide it arrived, and a tensor as its elements. */
function plain(value: unknown): unknown {
  if (typeof value === "bigint") return Number(value);
  if (value instanceof Tensor) return { tensor: Array.from(value.data as ArrayLike<number>) };
  return Array.isArray(value) ? value.map(plain) : value;
}

const cleanup: (() => unknown)[] = [];
afterEach(async () => {
  for (const end of cleanup.splice(0).reverse()) await end();
});

const configuredPort = process.env.ESIUR_INTEROP_PORT;
const node = configuredPort == null ? "ws://127.0.0.1" : `ws://127.0.0.1:${configuredPort}`;

/** A TypeScript node that holds `sys/stream`: one of its own, or the one of the C# node. */
async function host(relay: boolean): Promise<string> {
  const warehouse = new Warehouse();
  warehouse.registerManager(new AllowAll(), true);
  await warehouse.put("sys", new MemoryStore());
  await warehouse.open();
  if (relay) {
    const upstream = await EpConnection.connect(node, warehouse);
    cleanup.push(() => upstream.close());
    const held = (await upstream.get("sys/stream")) as EpResource;
    await warehouse.put("sys/stream", upstream.getAttachedResource(held.instanceId)!);
  } else await warehouse.put("sys/stream", new StreamProbe());
  const server = await EpServer.listen({ allowUnauthorized: true, port: 0, warehouse });
  cleanup.push(() => server.close());
  return `ws://127.0.0.1:${server.port}`;
}

describe.each([
  ["a C# node", false],
  ["a TypeScript relay of a C# node", true],
] as const)("a TypeScript client of %s", (_, relay) => {
  async function start() {
    const client = await EpConnection.connect(relay ? await host(true) : node, new Warehouse());
    cleanup.push(() => client.close());
    return (await client.get("sys/stream")) as EpResource;
  }

  it.each(["Pulled", "Pushed"])("gets the items of %s as they are", async (name) => {
    const probe = await start();
    const received: unknown[] = [];
    for await (const item of probe.call(name) as AsyncStreamReply<unknown>) received.push(plain(item));
    expect(received).toEqual(items().map(plain));
  });

  it("gets records in their order", async () => {
    const probe = await start();
    const received: string[] = [];
    for await (const label of probe.call("Labels", 3) as AsyncStreamReply<{ Text: string }>) received.push(label.Text);
    expect(received).toEqual(["label 1", "label 2", "label 3"]);
  });
});

it.each([
  ["directly", false],
  ["through a TypeScript relay", true],
] as const)("a TypeScript client gets the chunks of a C# call that is not a stream, %s", async (_, relay) => {
  const client = await EpConnection.connect(relay ? await host(true) : node, new Warehouse());
  cleanup.push(() => client.close());
  const probe = (await client.get("sys/stream")) as EpResource;
  const received: unknown[] = [];
  const reply = probe.invoke(probe.typeDef.getFunctionByName("Chunks")!.index, []);
  reply.chunk((item) => received.push(plain(item)));
  expect(await reply).toBe("done");
  expect(received).toEqual(["part", [1, 2], []]);
});

describe.each([
  ["a TypeScript node", false],
  ["a TypeScript relay of a C# node", true],
] as const)("a C# client of %s", (_, relay) => {
  it("gets the items as they are", async () => {
    const address = await host(relay);
    const assembly = fileURLToPath(new URL("./bin/Release/net10.0/InteropServer.dll", import.meta.url));
    const { stdout } = await execFileAsync("dotnet", [assembly], {
      env: { ...process.env, ESIUR_INTEROP_CLIENT_ENDPOINT: address, ESIUR_INTEROP_CLIENT_MODE: "streams" },
      timeout: 15_000,
    });
    expect(stdout).toContain("ESIUR-DOTNET-STREAMS-OK");
  }, 20_000);
});
