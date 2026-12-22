# Hosting Esiur inside an HTTP pipeline

`EpServer` owns a TCP port. That is not available on shared hosting (Plesk, cPanel),
behind reverse proxies, or on Cloudflare. `EpHttpHandler` serves the same warehouse from
an ordinary HTTP endpoint (default `/esiur`) and speaks two transports on it:

| Transport | Client endpoint | When |
| --- | --- | --- |
| WebSocket (subprotocol `EP`) | `ws://` / `wss://` / `ep://` / `eps://` | Host lets upgrades through. Lowest latency. Wire-identical to `EpServer`, so esiur-dotnet clients work too. |
| HTTP long polling | `http://` / `https://` | Host or proxy blocks WebSocket. Only needs request/response. |

HTTP long polling carries the same EP bytes in numbered, acknowledged requests
(`POST {base}/open`, `POST {base}/{id}/send`, `GET {base}/{id}/poll?ack=n`,
`DELETE {base}/{id}`). Retries are idempotent, so a dropped request neither loses nor repeats
data. It is a TypeScript-to-TypeScript transport; esiur-dotnet does not implement it.

```ts
// client: just pick the scheme
const conn = await EpConnection.connect("https://example.com/esiur");
```

## Plesk / cPanel (Node.js app, Passenger)

Passenger runs your startup file and supplies the port, so use `EpHttpServer`:

```ts
// app.mjs  (set as the "Application startup file")
import { Warehouse, MemoryStore, EpHttpServer } from "esiur";

const warehouse = new Warehouse();
await warehouse.put("sys", new MemoryStore());
// ... put your resources ...
await warehouse.open();

await EpHttpServer.listen({
  warehouse,
  port: process.env.PORT ?? 3000,
  trustProxy: true, // Passenger/nginx sit in front: take client IPs from X-Forwarded-For
});
```

These servers refuse a peer that does not authenticate. Register an authentication provider in
the warehouse, or pass `allowUnauthorized: true` to serve anyone; `requireEncryption: true` also
refuses a session that is not encrypted.

Install `ws` (`npm install esiur ws`) to also accept WebSocket. If the panel's proxy does not
forward upgrades, clients using `ws://` fail and `https://` keeps working, which is why the
HTTP transport exists. Keep `pollTimeoutMs` (default 25 s) below the proxy's read timeout.

State lives in the Node process, so run one instance (Passenger's default for a single app).

## Existing Express / Connect / `http.Server`

```ts
import { EpHttpHandler } from "esiur";

const ep = new EpHttpHandler({ warehouse, basePath: "/esiur" });
app.use("/esiur", ep.nodeListener()); // keep basePath equal to the mount path
const server = app.listen(port);
await ep.attachWebSocket(server);     // optional: WebSocket on the same port
```

## Cloudflare Workers

`fetch` takes a Web `Request`, so it drops into a Worker. WebSocket upgrades use
`WebSocketPair`; plain requests use HTTP long polling.

```ts
import { Warehouse, MemoryStore, EpHttpHandler } from "esiur";

const warehouse = new Warehouse();
await warehouse.put("sys", new MemoryStore());
await warehouse.open();
const ep = new EpHttpHandler({ warehouse, trustProxy: true, corsOrigins: ["https://app.example"] });

export default {
  fetch(request: Request) {
    return ep.matches(new URL(request.url).pathname)
      ? ep.fetch(request)
      : new Response("Not found", { status: 404 });
  },
};
```

Limits to plan around:

- Module state is per isolate. WebSocket connections stay on the isolate that accepted them,
  but HTTP long-poll sessions are plain in-memory objects, and consecutive requests may land
  on different isolates. On Workers prefer WebSocket; for HTTP sessions or shared resources
  across clients, run the handler and warehouse inside one Durable Object and forward
  requests to it.
- Free-plan CPU and request-duration limits apply to long polls; lower `pollTimeoutMs`
  if needed.
- Use `trustProxy: "cf-connecting-ip"` on Cloudflare so per-IP limits use the address Cloudflare saw.

## Security notes

- Session ids are 128-bit random values; treat them like bearer tokens and use HTTPS.
- Authentication, encryption and admission limits (`warehouse.configuration.connections`)
  apply as with `EpServer`; `/open` counts as a connection attempt.
- `trustProxy` takes the client address from a header, so enable it only behind a proxy.
  `true` reads the last entry of `X-Forwarded-For`, the one your proxy added; give the number
  of proxies when there is more than one, or the name of a header your proxy overwrites
  (`"cf-connecting-ip"`, `"x-real-ip"`). Entries a client put in `X-Forwarded-For` itself are
  not believed.
- A page on any site can open a WebSocket to a server its visitor can reach. Where peers are
  accepted without authentication, list the pages that may in `allowedOrigins`.
- Cross-origin browser clients need `corsOrigins`.
- Request bodies are capped (`maximumRequestBytes`), idle sessions are closed
  (`sessionIdleTimeoutMs`, 60 s) and output queued for a slow poller is bounded
  (`maximumQueuedBytes`, 8 MiB).
