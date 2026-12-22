import { afterEach, describe, expect, it } from "vitest";
import { t } from "../../src/data/descriptors.js";
import { ResourceId } from "../../src/data/ResourceId.js";
import { EpConnection } from "../../src/protocol/EpConnection.js";
import { EpServer } from "../../src/protocol/EpServer.js";
import { Export } from "../../src/resource/decorators.js";
import { Resource } from "../../src/resource/Resource.js";
import { Warehouse } from "../../src/resource/Warehouse.js";
import type { IPermissionsManager } from "../../src/security/permissions/IPermissionsManager.js";
import { Ruling } from "../../src/security/permissions/Ruling.js";
import { MemoryStore } from "../../src/stores/MemoryStore.js";

class AllowAllPermissionsManager implements IPermissionsManager {
  readonly managerCategory = "permissions" as const;
  readonly settings = undefined;
  applicable(): Ruling {
    return Ruling.Allowed;
  }
  initialize(): boolean {
    return true;
  }
}

let lastStaticArgument: unknown;

class EchoResource extends Resource {
  @Export(t.string) accessor label = "echo";
  @Export(t.resource) accessor partner: unknown = null;

  @Export(t.resource, [t.resource])
  echo(value: unknown): unknown {
    return value;
  }

  @Export(t.bool, [t.resource])
  isSelf(value: unknown): boolean {
    return value === this;
  }

  /** Returns a value the codec cannot serialize. */
  @Export(t.dynamic)
  unserializable(): unknown {
    return new ResourceId(true, 1);
  }

  @Export(t.dynamic)
  async unserializableAsync(): Promise<unknown> {
    return new ResourceId(true, 1);
  }

  @Export(t.bool, [t.resource])
  static isEcho(value: unknown): boolean {
    lastStaticArgument = value;
    return value instanceof EchoResource;
  }
}

const cleanup: Array<() => unknown> = [];
afterEach(async () => {
  for (const fn of cleanup.splice(0).reverse()) await fn();
});

async function setup() {
  const wh = new Warehouse();
  wh.registerManager(new AllowAllPermissionsManager(), true);
  await wh.put("sys", new MemoryStore());
  const echo = await wh.put("sys/echo", new EchoResource());
  await wh.open();
  const server = await EpServer.listen({ allowUnauthorized: true, port: 0, warehouse: wh });
  cleanup.push(() => server.close());
  const client = await EpConnection.connect(`ws://127.0.0.1:${server.port}`);
  cleanup.push(() => client.close());
  const proxy = (await client.attach(echo.instance!.id, wh.getTypeDef(EchoResource))) as Record<
    string,
    any
  >;
  return { wh, echo, client, proxy };
}

/**
 * A client passing one of the server's own resources back as an argument
 * sends a LocalResource reference. The server must resolve it to the real
 * resource (dotnet decodes request arguments with `Codec.ParseAsync`), not
 * hand the method an unresolved `ResourceId` placeholder.
 */
describe("invoke / set-property / static-call with resource arguments", () => {
  it("resolves the server's own resource passed back as an invoke argument", async () => {
    const { proxy } = await setup();

    expect(await proxy.isSelf(proxy)).toBe(true);

    // Echoing it back used to crash the server process: the ResourceId
    // placeholder can't be composed and the throw escaped `sendReply`.
    const echoed = await proxy.echo(proxy);
    expect(echoed).toBeTruthy();
    expect(echoed.label).toBe("echo");
  });

  it("resolves a resource reference written to a property", async () => {
    const { wh, echo, client, proxy } = await setup();
    const partnerIndex = wh.getTypeDef(EchoResource).getPropertyByName("partner")!.index;

    await client.set(echo.instance!.id, partnerIndex, proxy);
    expect((echo as EchoResource).partner).toBe(echo);
  });

  it("resolves a resource reference passed to a static function", async () => {
    const { wh, client, proxy } = await setup();
    const local = wh.getLocalTypeDefByType(EchoResource);
    const index = wh.getTypeDef(EchoResource).getFunctionByName("isEcho")!.index;

    lastStaticArgument = undefined;
    expect(await client.staticCall(local.id, index, proxy)).toBe(true);
    expect(lastStaticArgument).toBeInstanceOf(EchoResource);
  });

  it("turns a reply that can't be serialized into an error instead of crashing", async () => {
    const { proxy } = await setup();

    await expect(Promise.resolve(proxy.unserializable())).rejects.toBeTruthy();
    await expect(Promise.resolve(proxy.unserializableAsync())).rejects.toBeTruthy();

    // The connection is still usable afterwards.
    expect(await proxy.isSelf(proxy)).toBe(true);
  });
});
