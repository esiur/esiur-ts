# Esiur for TypeScript

TypeScript implementation of Esiur 4, a distributed resource framework for
real-time properties, asynchronous function invocation, and events over the
Esiur EP protocol. Wire-compatible with [esiur-dotnet](https://github.com/esiur/esiur-dotnet).

This package targets browser and Node.js clients, and includes Node.js server
support (hosting your own resources) through the optional `ws` package.

## Install

```bash
npm install esiur@beta
```

Esiur 4 is in beta. Without `@beta`, npm installs the latest stable version.

For Node.js 18-20 clients or Node.js servers, install the optional WebSocket
peer dependency as well:

```bash
npm install esiur@beta ws
```

Node.js 21+ and browsers can use the native `WebSocket` implementation for
clients. `EpServer` is Node-only and always uses `ws`.

## Connect to a remote resource

```ts
import { Warehouse } from "esiur";

const resource = await Warehouse.default.get("ep://127.0.0.1/sys/counter");

console.log(resource.count);
resource.on("changed", () => console.log("updated:", resource.count));
await resource.increment();
```

`Warehouse.get` accepts local paths and EP URLs. `ep://` is transported as
`ws://`; `eps://` is transported as `wss://`. Port `51018` is used when the
endpoint omits a port; include a port only to override that default. A bare EP
URL (no path) returns just the connection:

```ts
const connection = await Warehouse.default.get("ep://127.0.0.1");
```

A path can be resolved without knowing the remote type ahead of time — the
server answers a `TypeDef` query on demand and the client builds a dynamic
proxy (`EpResource`) from it. If you have a decorated resource class or
`TypeDef` for the remote type, passing it skips that round trip and gives you
a typed reference instead:

```ts
const resource = await Warehouse.default.get(
  "ep://127.0.0.1/sys/counter",
  Counter,
);
```

## Host behind HTTP (shared hosting, Cloudflare)

`EpHttpHandler` serves a warehouse from an ordinary HTTP endpoint, over WebSocket or plain
HTTP long polling, so Esiur runs on Plesk/cPanel Node.js apps, behind reverse proxies and on
Cloudflare Workers. Connect with an `https://` endpoint to use long polling. See
[docs/http-hosting.md](docs/http-hosting.md).

## Host resources

Define a resource by extending `Resource` and exporting properties, events,
and functions; put it in a `Warehouse` backed by a store; serve the warehouse
with `EpServer`:

```ts
import { Resource, Export, Warehouse, MemoryStore, EpServer, t } from "esiur";

class Greeter extends Resource {
  @Export(t.i32) accessor visits = 0;

  @Export(t.string, [t.string])
  greet(name: string): string {
    this.visits++;
    return `Hi ${name}`;
  }
}

const warehouse = new Warehouse();
await warehouse.put("sys", new MemoryStore());
await warehouse.put("sys/greeter", new Greeter());
await warehouse.open();

// Listens on 51018. A server refuses peers that do not authenticate unless it says otherwise;
// `allowUnauthorized` opens this one to anyone, which suits a first run and little else.
const server = await EpServer.listen({ warehouse, allowUnauthorized: true });
```

Any client — TypeScript, JavaScript, or a .NET Esiur client — can then attach
to `ep://host/sys/greeter`, read/write `visits`, call `greet()`, and
receive property-change notifications, all without any code generation step.

`examples/infer` is a runnable server and client for a function that takes several tensors:
`npm run example:infer:server` and `npm run example:infer:client`.

### Events

```ts
import { Resource, Export, event, type EventSource } from "esiur";

class Counter extends Resource {
  @Export(t.i32) accessor count = 0;
  @Export(t.string) changed: EventSource<string> = event<string>();

  @Export(t.i32)
  increment(): number {
    this.count++;
    this.changed.emit(`now ${this.count}`);
    return this.count;
  }
}
```

### Historical properties and events

Esiur (since 3.1) gives every resource one ordered `(generation, revision)` stream
shared by property modifications and event occurrences. Mark only the members
that must survive disconnects with `@Historical()`:

```ts
import { Historical } from "esiur";

class Meter extends Resource {
  @Export(t.f64) @Historical() accessor level = 0;
  @Export(t.f64) @Historical() reading: EventSource<number> = event<number>();
}

const attachedAt = meter.cursor;
const page = await meter.queryJournal({ after: attachedAt, limit: 1000 });

await meter.onFromAsync("reading", attachedAt, (value) => {
  console.log(value);
});
```

Ordinary events remain live-only and do not grow the replay queue. Persist the
last successfully processed `ResourceCursor` in the consuming application;
reattach and historical subscriptions use it to replay exactly the missing
range. A bounded store reports `cursorExpired` when that range has already
been discarded.

## Federation and relay

A resource fetched from one node can be handed to another node's own
`Warehouse` and re-served from there — attaching, property access, function
calls, and events all forward transparently through the relaying node:

```ts
// Node B fetches a resource from node A, without a local TypeDef.
const fromA = await connectionToA.get("sys/counter");
const raw = connectionToA.getAttachedResource(fromA.instanceId)!;

// Put it into B's own warehouse — it's now a first-class member there too.
await warehouseB.put("sys/relay", raw);
```

A third node connecting only to B can now attach `sys/relay` and use it
exactly as if it were local to B, including calls and events that round-trip
back through B to the original resource on A.

B passes on only resources it has put in its own warehouse. A call whose
result refers to another resource of A fails with an error that says so; a
property or an event holds `null` for it.

## Resource lifecycle, static calls, and streaming

Beyond property/function/event access, a server built with `EpServer`
answers the full EP resource-management surface:

```ts
// Create a resource of a registered type, with initial property values.
const id = await client.createResource("sys/counter", typeDefId, new Map([[0, 42]]));

// Static/class-level calls — by type id, no resource instance required.
const sum = await client.staticCall(typeDefId, addFunctionIndex, 3, 4);

// The same by name, on any resource of the type the client holds.
const calculator = await client.get("sys/calculator");
const same = await calculator.add(3, 4);

// Rename, detach (stop this connection's subscription), or delete.
await client.moveResource(id, "renamed");
await client.detach(id);
await client.deleteResource(id);
```

Exported functions can also be async generators, streamed back to the caller
chunk by chunk and pausable mid-stream:

```ts
import { StreamMode } from "esiur";

class Counter extends Resource {
  @Export(t.i32, [t.i32], { streamMode: StreamMode.Pull, pausable: true })
  async *countTo(n: number): AsyncGenerator<number> {
    for (let i = 1; i <= n; i++) yield i;
  }
}
```

The client calls it by name like any other function. The call returns an
`AsyncStreamReply` — an async iterable, so you can consume it with `for await`,
or drive it manually with `.pull()`/`.halt()`/`.resume()`/`.terminate()`:

```ts
const counter = await client.get("sys/counter");
for await (const n of counter.countTo(5)) {
  console.log(n);
}
```

`counter.call("countTo", 5)` does the same, and `counter.callWith("countTo", [5], { deadline: 1000 })`
takes call options; TypeScript sees an `AsyncReply` from both, so cast it to
`AsyncStreamReply<number>`. By index it is
`client.invokeStream(streamMode, instanceId, index, ...args)`.

A `static` function can stream too. By name it is called like the others; by type
id use `client.staticStreamCall(streamMode, typeDefId, index, ...args)`, or
`staticStreamCallWith(streamMode, typeDefId, index, args, options)` for call
options. `staticCall` gives a plain `AsyncReply`, which cannot be iterated.

Iterate the call rather than awaiting it: `await` gives no items, only the end of
the stream, and a pull stream that nobody pulls never ends.

## Files

A file travels as a `UInt8` tensor read through a lease: pass a `File` or `Blob`
where the node declares a `UInt8` tensor (it is read a region at a time, with
`onLeaseProgress` and a `signal`), and copy a leased result out with
`lease.toBlob()` or `lease.toStream()`. See
[docs/file-transfer.md](docs/file-transfer.md) and "Files" in
[docs/react.md](docs/react.md).

## Authentication

Passwords are proved with PPAP (`ppap-mlkem768-v1`), as in Esiur for .NET. A password never
leaves the node that knows it: it stands for an ML-KEM-768 key, the server keeps the public
half, and every session replaces both. A recorded handshake gives nothing to guess the password
against. The session must be encrypted.

PPAP is its own entry point, `esiur/ppap`, because it needs three packages the core does not:
`npm install @noble/post-quantum @noble/hashes @noble/ciphers`.

```ts
import { AesEncryptionProvider, AuthenticationMode, EncryptionMode, EpConnection, EpServer, Warehouse } from "esiur";
import {
  InMemoryPpapRegistrationStore, PpapAuthenticationProvider, PpapLocalIdentity, PpapRegistrationRecord,
} from "esiur/ppap";

// Server: one registration for each account, made once from its password.
const registrations = new InMemoryPpapRegistrationStore();
registrations.addOrUpdate("test", PpapRegistrationRecord.fromPassword("test", "alice", password));
warehouse.registerAuthenticationProvider(new PpapAuthenticationProvider({ registrations }));
warehouse.registerEncryptionProvider(new AesEncryptionProvider());
await EpServer.listen({ warehouse });

// Client.
const clientWarehouse = new Warehouse();
clientWarehouse.registerEncryptionProvider(new AesEncryptionProvider());
const connection = await EpConnection.connect("ws://localhost", clientWarehouse, {
  authenticationMode: AuthenticationMode.InitializerIdentity,
  authenticationProvider: new PpapAuthenticationProvider({
    localIdentity: PpapLocalIdentity.fromPassword("alice", password),
  }),
  encryptionMode: EncryptionMode.EncryptWithSessionKey,
  domain: "test",
});
```

A registration changes with every session, so a store that outlives the process implements
`IPpapRegistrationStore` with an atomic `tryRotate`. `PpapLocalIdentity.createStatic` makes an
identity from a key instead of a password, for a device.

The older `password-sha3-v1` (`PasswordAuthenticationProvider`) is still there for peers that
have nothing else. Whoever records one of its handshakes, or starts one, can guess the password
offline, so a server accepts it only when it is named:
`EpServer.listen({ warehouse, allowedAuthenticationProviders: ["password-sha3-v1"] })`.

A client can trade the password for a **session token** once, keep the token,
and sign in with it on every reconnect and page load (`requestToken`,
`renewToken`, `revokeToken`, `SessionTokenCredentialProvider`,
`SessionTokenSignIn`); see [docs/session-token.md](docs/session-token.md) and
"Signing in with a session token" in [docs/react.md](docs/react.md). The node
side is esiur-dotnet's; a TypeScript node answers `Token` with `NotSupported`.

`EpConnectionContext` and `Warehouse`'s auth methods also accept the
PascalCase field/method names used by Esiur for .NET
(`RegisterAuthenticationProvider`, `new EpConnectionContext({ AuthenticationMode, Identity, Domain })`)
as aliases, for convenience when porting code between the two platforms.

## React bindings

Optional hooks, importable from `esiur/react` (has no effect on the core
bundle — `react` is only touched if you import this entry point):

```tsx
import { useProperty, useResource, useResourceEvent } from "esiur/react";

function CounterView({ counter }: { counter: unknown }) {
  const count = useProperty<number>(counter, "count");
  return <div>{count}</div>;
}
```

`EsiurProvider` owns one connection for the app, `useConnectionState` follows it
(connecting, ready, offline and retrying, auth failed), and
`useRemoteResource(path)` attaches a resource by path. The guide,
[docs/react.md](docs/react.md), covers a same-origin `webSocketUri`, records
versus attached resources, PascalCase member names and the pitfalls.

## CLI

`esiur` installs a `bin/esiur` command that forwards to
[`Esiur.CLI`](https://www.nuget.org/packages/Esiur.CLI), a .NET global tool
used for tasks like generating typed client stubs from resource definitions.
If the tool isn't installed yet, running `npx esiur` prints install
instructions (`dotnet tool install -g Esiur.CLI`); otherwise it forwards
argv/stdio straight through and propagates the exit code.

## Build

```bash
npm install
npm run check
npm run build
```

`npm run check` runs type checking, ESLint, and the test suite.

### A local tarball

To try an unpublished build in an app, pack it and install the tarball:

```bash
npm pack                      # runs the build (prepack), writes esiur-<version>.tgz
cd ../my-app
npm install ../esiur-ts/esiur-4.0.0-beta.1.tgz
```

`dist/` is not tracked; `npm pack` rebuilds it, so the tarball never ships a
stale one. Repack and reinstall after each change (a bundler such as Vite
caches dependencies: restart it, or delete `node_modules/.vite`).
`npm run test:package` checks the packed package the way an app uses it: from
the tarball, through each entry point, in Node and in a Vite bundle. The runtime
package supports Node.js 18+. Use Node.js 22.12+ for the development and
release toolchain (CI runs Node.js 22).

The test toolchain stays on Vite 7 to preserve the TC39 decorator transform.
The esbuild override pins the patched build tool until upstream dependency
ranges include it; it is not a runtime dependency of the published package.

Protocol compatibility is tracked against the .NET reference implementation
in [docs/dotnet-parity-matrix.md](docs/dotnet-parity-matrix.md). The normative
TypeDef rules and the shared cross-runtime fixture are described in
[docs/typedef-parity.md](docs/typedef-parity.md).

## Status

This TypeScript port implements the full EP wire protocol: attach/reattach
(including cursor-based reconnect replay), unified property/event journals,
historical subscriptions and journal queries, property read/write with change
notifications, function invocation, ref-counted event subscription (`.on()`/
`.off()`), server-side TypeDef answering (so clients can attach without a
predeclared type), resource lifecycle (create/delete/move/detach), static
calls, streaming function replies (pull/push, pausable, terminable), AES
transport encryption, and the permissions/rate-limiting/auditing manager
layer. `EpResource` implements `IResource`, so a resource fetched from one
node can be relayed through another node's warehouse to a third.

Known gaps: only an in-memory store ships in this package (other backends
are separate packages by design); direct raw TCP transport is client-only
(no raw-TCP server).

## License

MIT
