import { afterEach, describe, expect, it } from "vitest";
import { WebSocket as WsWebSocket } from "ws";
import { EpHttpHandler, EpHttpServer } from "../../src/protocol/EpHttpHandler.js";
import { EpConnection } from "../../src/protocol/EpConnection.js";
import { HttpPollSocket } from "../../src/net/sockets/HttpPollSocket.js";
import { Warehouse } from "../../src/resource/Warehouse.js";
import { MemoryStore } from "../../src/stores/MemoryStore.js";
import { Resource } from "../../src/resource/Resource.js";
import { Export } from "../../src/resource/decorators.js";
import { t } from "../../src/data/descriptors.js";
import { normalizeEsiurEndpoint } from "../../src/protocol/EpProtocol.js";

class Greeter extends Resource {
  @Export(t.i32) accessor visits = 0;

  @Export(t.string, [t.string])
  greet(name: string): string {
    this.visits++;
    return `Hi ${name}`;
  }
}

async function makeWarehouse() {
  const wh = new Warehouse();
  await wh.put("sys", new MemoryStore());
  const greeter = await wh.put("sys/greeter", new Greeter());
  await wh.open();
  return { wh, greeter, typeDef: wh.getTypeDef(Greeter), id: greeter.instance!.id };
}

type GreeterProxy = Record<string, unknown> & {
  visits: number;
  greet: (n: string) => PromiseLike<string>;
};

const cleanup: (() => unknown)[] = [];
afterEach(async () => {
  while (cleanup.length) await cleanup.pop()!();
});

describe("EP over HTTP long polling", () => {
  it("serves a client that connects with an http:// endpoint", async () => {
    const { wh, greeter, typeDef, id } = await makeWarehouse();
    const server = await EpHttpServer.listen({ allowUnauthorized: true, port: 0, warehouse: wh });
    cleanup.push(() => server.close());

    const client = await EpConnection.connect(`http://127.0.0.1:${server.port}/esiur`);
    cleanup.push(() => client.close());
    const res = (await client.attach(id, typeDef)) as GreeterProxy;

    expect(await res.greet("Sam")).toBe("Hi Sam");
    await waitFor(() => res.visits === 1);
    expect(greeter.visits).toBe(1);
    expect(server.handler.sessionCount).toBe(1);
    expect(server.handler.host.connections.size).toBe(1);
  });

  it("pushes server-side property changes to the poller", async () => {
    const { wh, greeter, typeDef, id } = await makeWarehouse();
    const server = await EpHttpServer.listen({ allowUnauthorized: true, port: 0, warehouse: wh });
    cleanup.push(() => server.close());

    const client = await EpConnection.connect(`http://127.0.0.1:${server.port}/esiur`);
    cleanup.push(() => client.close());
    const res = (await client.attach(id, typeDef)) as GreeterProxy;

    greeter.visits = 41;
    await waitFor(() => res.visits === 41);
    expect(res.visits).toBe(41);
  });

  it("ends the session on both sides when the client closes", async () => {
    const { wh, typeDef, id } = await makeWarehouse();
    const server = await EpHttpServer.listen({ allowUnauthorized: true, port: 0, warehouse: wh });
    cleanup.push(() => server.close());

    const client = await EpConnection.connect(`http://127.0.0.1:${server.port}/esiur`);
    await client.attach(id, typeDef);
    expect(server.handler.sessionCount).toBe(1);

    client.close();
    await waitFor(() => server.handler.sessionCount === 0);
    await waitFor(() => server.handler.host.connections.size === 0);
  });

  it("honours a custom base path and does not add the native port to http endpoints", async () => {
    expect(normalizeEsiurEndpoint("https://example.com/esiur")).toBe("https://example.com/esiur");
    expect(normalizeEsiurEndpoint("http://example.com/x")).toBe("http://example.com/x");

    const { wh, typeDef, id } = await makeWarehouse();
    const server = await EpHttpServer.listen({ allowUnauthorized: true, port: 0, warehouse: wh, basePath: "/apps/ep" });
    cleanup.push(() => server.close());

    const client = await EpConnection.connect(`http://127.0.0.1:${server.port}/apps/ep`);
    cleanup.push(() => client.close());
    const res = (await client.attach(id, typeDef)) as GreeterProxy;
    expect(await res.greet("Base")).toBe("Hi Base");
  });

  it("rejects new sessions past the connection limit", async () => {
    const { wh } = await makeWarehouse();
    wh.configuration.connections.maximumConnections = 1;
    const handler = new EpHttpHandler({ allowUnauthorized: true, warehouse: wh });
    cleanup.push(() => handler.close());

    expect((await post(handler, "/esiur/open")).status).toBe(200);
    expect((await post(handler, "/esiur/open")).status).toBe(503);
  });

  it("drops sessions that stop polling", async () => {
    const { wh } = await makeWarehouse();
    const handler = new EpHttpHandler({ allowUnauthorized: true, warehouse: wh, sessionIdleTimeoutMs: 40 });
    cleanup.push(() => handler.close());

    const { session } = await (await post(handler, "/esiur/open")).json();
    expect(handler.sessionCount).toBe(1);
    await waitFor(() => handler.sessionCount === 0);
    expect((await post(handler, `/esiur/${session}/send`, new Uint8Array([1]), { "x-ep-seq": "1" })).status).toBe(410);
  });
});

describe("EpHttpHandler request protocol", () => {
  it("ignores paths outside its base", async () => {
    const { wh } = await makeWarehouse();
    const handler = new EpHttpHandler({ allowUnauthorized: true, warehouse: wh });
    expect(handler.matches("/esiur")).toBe(true);
    expect(handler.matches("/esiur/open")).toBe(true);
    expect(handler.matches("/esiurx")).toBe(false);
    expect(handler.matches("/other")).toBe(false);
    expect((await handler.fetch(new Request("http://h/other"))).status).toBe(404);
    expect(await (await handler.fetch(new Request("http://h/esiur"))).json()).toEqual({
      protocol: "EP",
      transports: ["websocket", "http-poll"],
    });
  });

  it("treats a repeated sequence number as a retry and refuses a gap", async () => {
    const { wh } = await makeWarehouse();
    const handler = new EpHttpHandler({ allowUnauthorized: true, warehouse: wh });
    cleanup.push(() => handler.close());
    const { session } = await (await post(handler, "/esiur/open")).json();
    const send = (seq: string) =>
      post(handler, `/esiur/${session}/send`, new Uint8Array(0), { "x-ep-seq": seq });

    expect((await send("1")).status).toBe(204);
    expect((await send("1")).status).toBe(204); // duplicate retry
    expect((await send("3")).status).toBe(409); // request 2 was lost
    expect((await send("2")).status).toBe(204);
    expect((await send("nope")).status).toBe(400);
  });

  it("rejects oversized bodies and unknown sessions", async () => {
    const { wh } = await makeWarehouse();
    const handler = new EpHttpHandler({ allowUnauthorized: true, warehouse: wh, maximumRequestBytes: 8 });
    cleanup.push(() => handler.close());
    const { session } = await (await post(handler, "/esiur/open")).json();

    expect(
      (await post(handler, `/esiur/${session}/send`, new Uint8Array(9), { "x-ep-seq": "1" })).status,
    ).toBe(413);
    expect((await post(handler, `/esiur/${"0".repeat(32)}/send`, new Uint8Array(1), { "x-ep-seq": "1" })).status).toBe(410);
    expect((await post(handler, "/esiur/not-a-session/send")).status).toBe(404);
  });

  it("answers an empty poll with 204 after the poll timeout", async () => {
    const { wh } = await makeWarehouse();
    const handler = new EpHttpHandler({ allowUnauthorized: true, warehouse: wh, pollTimeoutMs: 30 });
    cleanup.push(() => handler.close());
    const { session } = await (await post(handler, "/esiur/open")).json();

    const response = await handler.fetch(new Request(`http://h/esiur/${session}/poll?ack=0`));
    expect(response.status).toBe(204);
  });

  it("redelivers output until the poller acknowledges it", async () => {
    const { wh } = await makeWarehouse();
    const handler = new EpHttpHandler({ allowUnauthorized: true, warehouse: wh, pollTimeoutMs: 30 });
    cleanup.push(() => handler.close());
    const { session } = await (await post(handler, "/esiur/open")).json();

    // The node speaks first only after Initialize; feed it garbage-free silence by
    // sending output directly through the connection.
    const [connection] = [...handler.host.connections];
    connection!.send(new Uint8Array([1, 2, 3]));
    connection!.send(new Uint8Array([4, 5]));

    const poll = (ack: number) => handler.fetch(new Request(`http://h/esiur/${session}/poll?ack=${ack}`));
    const first = await poll(0);
    expect(first.status).toBe(200);
    expect(first.headers.get("x-ep-last")).toBe("2");
    expect([...new Uint8Array(await first.arrayBuffer())]).toEqual([1, 2, 3, 4, 5]);

    const retry = await poll(0); // the first response was "lost"
    expect([...new Uint8Array(await retry.arrayBuffer())]).toEqual([1, 2, 3, 4, 5]);

    expect((await poll(2)).status).toBe(204); // acknowledged: nothing left
  });

  it("answers CORS preflights only for allowed origins", async () => {
    const { wh } = await makeWarehouse();
    const handler = new EpHttpHandler({ allowUnauthorized: true, warehouse: wh, corsOrigins: ["https://app.example"] });
    const preflight = (origin: string) =>
      handler.fetch(
        new Request("http://h/esiur/open", {
          method: "OPTIONS",
          headers: { origin, "access-control-request-headers": "x-ep-seq" },
        }),
      );

    const allowed = await preflight("https://app.example");
    expect(allowed.status).toBe(204);
    expect(allowed.headers.get("access-control-allow-origin")).toBe("https://app.example");
    expect(allowed.headers.get("access-control-allow-headers")).toBe("x-ep-seq");
    expect((await preflight("https://evil.example")).headers.get("access-control-allow-origin")).toBeNull();
  });

  it("takes the client address from proxy headers only when trusted", async () => {
    const { wh } = await makeWarehouse();
    wh.configuration.connections.maximumConnectionsPerIpAddress = 1;
    const trusting = new EpHttpHandler({ allowUnauthorized: true, warehouse: wh, trustProxy: true });
    cleanup.push(() => trusting.close());
    const open = (ip: string) => post(trusting, "/esiur/open", undefined, { "x-forwarded-for": ip });

    expect((await open("203.0.113.1")).status).toBe(200);
    expect((await open("203.0.113.2")).status).toBe(200);
    expect((await open("203.0.113.1")).status).toBe(503);
    // What a client wrote ahead of the entry the proxy added does not make it another client.
    expect((await open("198.51.100.7, 203.0.113.2")).status).toBe(503);
  });

  it("takes the client address from the header it is told to, and no other", async () => {
    const { wh } = await makeWarehouse();
    wh.configuration.connections.maximumConnectionsPerIpAddress = 1;
    const handler = new EpHttpHandler({ allowUnauthorized: true, warehouse: wh, trustProxy: "X-Real-IP" });
    cleanup.push(() => handler.close());
    const open = (headers: Record<string, string>) => post(handler, "/esiur/open", undefined, headers);

    expect((await open({ "x-real-ip": "203.0.113.1" })).status).toBe(200);
    expect((await open({ "x-real-ip": "203.0.113.1", "x-forwarded-for": "198.51.100.7" })).status).toBe(503);
    expect((await open({ "x-real-ip": "203.0.113.1", "cf-connecting-ip": "198.51.100.7" })).status).toBe(503);
  });
});

describe("EP over WebSocket through the same endpoint", () => {
  it("accepts upgrades on the HTTP server's port", async () => {
    const { wh, typeDef, id } = await makeWarehouse();
    const server = await EpHttpServer.listen({ allowUnauthorized: true, port: 0, warehouse: wh });
    cleanup.push(() => server.close());

    const client = await EpConnection.connect(`ws://127.0.0.1:${server.port}/esiur`);
    cleanup.push(() => client.close());
    const res = (await client.attach(id, typeDef)) as GreeterProxy;
    expect(await res.greet("Ws")).toBe("Hi Ws");
    expect(server.handler.host.connections.size).toBe(1);
    expect(server.handler.sessionCount).toBe(0);
  });

  it("refuses an upgrade that does not request the EP subprotocol", async () => {
    const { wh } = await makeWarehouse();
    const server = await EpHttpServer.listen({ allowUnauthorized: true, port: 0, warehouse: wh });
    cleanup.push(() => server.close());

    const status = await new Promise<number>((resolve) => {
      const ws = new WsWebSocket(`ws://127.0.0.1:${server.port}/esiur`);
      ws.on("unexpected-response", (_req, res) => resolve(res.statusCode ?? 0));
      ws.on("error", () => {});
    });
    expect(status).toBe(400);
  });

  it("refuses upgrades for other paths", async () => {
    const { wh } = await makeWarehouse();
    const server = await EpHttpServer.listen({ allowUnauthorized: true, port: 0, warehouse: wh });
    cleanup.push(() => server.close());

    const status = await new Promise<number>((resolve) => {
      const ws = new WsWebSocket(`ws://127.0.0.1:${server.port}/elsewhere`, "EP");
      ws.on("unexpected-response", (_req, res) => resolve(res.statusCode ?? 0));
      ws.on("error", () => {});
    });
    expect(status).toBe(404);
  });
});

describe("Cloudflare Workers WebSocketPair", () => {
  it("accepts an upgrade and hosts the connection", async () => {
    const { wh } = await makeWarehouse();
    const handler = new EpHttpHandler({ allowUnauthorized: true, warehouse: wh });
    cleanup.push(() => handler.close());

    const accepted: string[] = [];
    class FakeSocket {
      readyState = 0;
      binaryType = "blob";
      accept() {
        accepted.push("accept");
        this.readyState = 1;
      }
      addEventListener() {}
      send() {}
      close() {}
    }
    (globalThis as Record<string, unknown>).WebSocketPair = class {
      0 = new FakeSocket();
      1 = new FakeSocket();
    };
    cleanup.push(() => delete (globalThis as Record<string, unknown>).WebSocketPair);

    const upgrade = (protocol?: string) =>
      handler.fetch(
        new Request("http://h/esiur", {
          headers: { upgrade: "websocket", ...(protocol ? { "sec-websocket-protocol": protocol } : {}) },
        }),
      );

    expect((await upgrade()).status).toBe(400);
    expect(handler.host.connections.size).toBe(0);

    // Node's Response rejects status 101, so the handler's own Response may fail to
    // construct here; Workers allows it. Assert on the observable side effects.
    await upgrade("EP").catch(() => {});
    expect(accepted).toEqual(["accept"]);
    expect(handler.host.connections.size).toBe(1);
  });
});

describe("HttpPollSocket", () => {
  it("fails to connect when the endpoint refuses the session", async () => {
    const socket = new HttpPollSocket({
      fetch: async () => new Response("no", { status: 503 }),
    });
    await expect(
      new Promise((resolve, reject) => socket.connect("http://h/esiur").then(resolve, reject)),
    ).rejects.toThrow(/503/);
  });
});

function post(
  handler: EpHttpHandler,
  path: string,
  body?: Uint8Array,
  headers: Record<string, string> = {},
): Promise<Response> {
  return handler.fetch(
    new Request(`http://h${path}`, { method: "POST", body: body as BodyInit | undefined, headers }),
  );
}

async function waitFor(predicate: () => boolean, timeoutMs = 3_000): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (predicate()) return;
    await new Promise((resolve) => setTimeout(resolve, 10));
  }
  expect(predicate()).toBe(true);
}
