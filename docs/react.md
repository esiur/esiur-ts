# Using Esiur from React

`esiur/react` holds the React bindings; the core (`esiur`) has no React dependency. This guide
is for a browser app (React 18 or 19, Vite, possibly inside Electron) talking to an Esiur node,
for example a .NET node in ASP.NET Core with `app.MapEsiur("/esiur")`.

## One connection for the app

```tsx
import { EsiurProvider, sameOriginWebSocketUrl } from "esiur/react";

createRoot(root).render(
  <EsiurProvider url="ep://mail" options={{ webSocketUri: sameOriginWebSocketUrl("/esiur") }}>
    <App />
  </EsiurProvider>,
);
```

- `EsiurProvider` opens one `EpConnection` when it mounts and closes it when it unmounts.
  `autoReconnect` is on by default here, with exponential backoff (`docs/connection-state.md`). To
  share a connection the app made itself, pass `connection={...}` instead: the provider never
  closes one it was given.
- `useConnection()` returns that connection (it throws outside a provider).
- The connection is made once. To point it elsewhere, remount the provider (`key={url}`).
- Under `<StrictMode>` React runs the provider's effect twice. The first close is deferred and the
  second run cancels it, so one connection is opened, once.

### Same-origin `webSocketUri`

`webSocketUri` is the transport and is used as given. `url` is then only the connection's name.
`sameOriginWebSocketUrl(path)` builds `wss://<host><path>` on an `https:` page and `ws://` otherwise,
so the socket goes to the server that served the app, and its cookies, proxy and TLS apply.

- **Vite in development**: proxy the path to the ASP.NET Core port, with WebSockets on:
  `server: { proxy: { "/esiur": { target: "http://localhost:5000", ws: true } } }`.
- **Electron** loading `file://`: there is no origin to reuse. Pass the node's URL itself
  (`webSocketUri: "wss://mail.example.com/esiur"`).

## Connection state

```tsx
const { state, ready, error, attempt, nextAttemptAt, reconnectCount } = useConnectionState();
```

`state` is one of:
- `idle`;
- `connecting`;
- `ready`;
- `offline` (lost, and retrying: `attempt` counts failures, `nextAttemptAt` says when the next try starts);
- `closed`;
- `authFailed`: the node refused the credentials or its `Login` refused the session. It is not retried.

`reconnectCount` goes up with each completed reconnect. Put it in the dependencies of an effect that
must reload what a subscription could have missed while offline. The same state is on the
connection itself (`connection.state`, `onStateChange`, `untilReady()`, `reconnect()`).

## Resources by path

```tsx
function Folder({ path }: { path: string }) {
  const { resource, loading, error } = useRemoteResource(path);
  const name = useProperty<string>(resource, "Name");
  useResourceEvent(resource, "MessageArrived", (message) => notify(message));
  if (loading) return <Spinner />;
  if (error) return <Failure error={error} />;
  return <h1>{name}</h1>;
}
```

- `useRemoteResource(path)` resolves the path through the provider's connection and attaches the
  resource. Every component using the same path shares one attachment. It is detached after the
  last one unmounts, and only if the hook attached it.
- After a reconnect the path is resolved again, so `resource` can become a new proxy.
- `useProperty(resource, name)` and `useResource(resource)` re-render on changes. They take
  `undefined` while loading.
- `useResourceEvent(resource, event, handler)` subscribes once per resource and event. An inline
  handler does not resubscribe on each render: the latest one is called.

## Signing in with a session token

A browser should not keep the user's password. A node that lists `SessionToken` (esiur-dotnet
with `UseSessionTokens`) issues a token on a password session. The app keeps the token and signs
in with it on every reconnect and page load (docs/session-token.md).

```tsx
import { LocalStorageSessionTokenStorage, SessionTokenSignIn } from "esiur";
import { EsiurProvider, sameOriginWebSocketUrl, useSignIn } from "esiur/react";

const signIn = new SessionTokenSignIn({
  url: "ep://mail",
  storage: new LocalStorageSessionTokenStorage("mail.session"),
  connectionOptions: { webSocketUri: sameOriginWebSocketUrl("/esiur") },
  lifetimeSeconds: remember ? 14 * 86400 : 8 * 3600,
  label: "Mail in the browser",
  autoRenew: true,
});

function App() {
  const { state, connection, error } = useSignIn(signIn);
  useEffect(() => void signIn.restore(), []); // StrictMode-safe: one restore at a time
  if (state === "restoring") return <Splash />;
  if (connection)
    return (
      <EsiurProvider connection={connection}>
        <Mail onSignOut={() => signIn.signOut()} />
      </EsiurProvider>
    );
  return <Login error={error} busy={state === "signingIn"} onSubmit={(user, password) => signIn.signIn(user, password)} />;
}
```

- **Sign in**: `signIn(user, password)` opens a connection with the password, asks for a token,
  stores it, and makes the connection reconnect with the token. The password is not kept. It
  fails with `AccessDenied` for a wrong password and with `NotSupported` for a node without
  tokens. A node that cannot be reached fails it at once; nothing retries a password.
- **On load**: `restore()` signs in with the stored token. While the node cannot be reached the
  state stays `restoring` and the connection keeps retrying, so `useConnectionState` can show
  "offline". A token the node refuses is deleted and the state becomes `signedOut`. That is
  `AccessDenied`, the same as a wrong password: expired, revoked, or renewed by a tab whose
  storage this one does not share.
- **Several tabs** share `localStorage`. When one tab renews the token, the others' copies stop
  working. A tab whose token is refused reads the storage again before it gives up, and goes on
  with the renewed token.
- **Sign out**: `signOut()` revokes the token on the node, deletes it and closes the connection.
  The node closes the other sessions of that token too (other tabs), which then come to
  `signedOut`.
- **Renewal**: with `autoRenew`, a session opened with the token renews it when less than a fifth
  of its lifetime is left. Without it the token ends at its expiry, and the user signs in again.
- The token in `localStorage` can be read by any script in the page, as a JWT kept there can.
  Its expiry, revocation and the node's idle timeout bound the damage. Serve the page with a
  strict Content Security Policy, and over `https:`/`wss:`, since nothing here encrypts traffic.
- `EsiurProvider` with a `connection` never closes it: the sign-in object owns it.

## Records and attached resources

Two kinds of values come back from a node:

- **Records** (a .NET `IRecord`, a TS `@Export` record) are plain data. They arrive as plain objects
  and can be stored in React state, compared, or serialized. A record argument is a plain object
  too: it is encoded by the declared record type (`docs/declared-types.md`).
- **Resources** arrive as attached proxies (`EpResource`). They are live: properties update, events
  fire, and calls go to the node. Do not copy one into state as data. Keep the proxy and read it
  through `useProperty`/`useResource`.

## Member names are the node's names

A .NET node exports `PascalCase` names: `folder.Name`, `folder.MoveTo(target)`, and record fields
such as `{ Id: 5, Label: "x" }`. Record fields are matched by exact name. `{ id: 5 }` for a record
with `Id` throws a `DeclaredTypeError` that names the field it expected. It does not silently
send a record without it.

### Members shadowed by `EpResource`

A remote member named like an `EpResource` member (`on`, `get`, `link`, `attached`, `invoke`, ...)
resolves to the `EpResource` member on the proxy. Reach the remote one by name:

```ts
folder.getProperty("Link");
await folder.setProperty("Link", value);
await folder.call("Get", 5);
```

## Arguments and writes

- Arguments and property writes are encoded by the types the node declares. `int` gets an Int32,
  `long` an Int64, and so on. A value that does not fit (a fraction for an `int`, an out-of-range
  number, `null` for a non-nullable) throws a `DeclaredTypeError` **synchronously** and nothing is
  sent. Without it, .NET truncates a fraction sent to an `int` (2.7 becomes 2).
- A 64-bit value beyond 2^53 must be a `bigint` (a smaller one may be a number). A value the node
  sends as a 64-bit integer (a .NET `long`) arrives as a `bigint`, whatever its size, so render it
  with `String(value)` and mind `===` against numbers.
- `proxy.Name = value` writes optimistically. A refused write is rolled back and reported through
  `propertyWriteFailed`. `await proxy.setProperty("Name", value)` waits for the node
  (`docs/property-writes.md`).

## JSON

`JSON.stringify` refuses a `bigint`. Use the replacer:

```ts
import { esiurJsonReplacer } from "esiur";
JSON.stringify(record, esiurJsonReplacer);
```

It writes a `bigint` as decimal text, a `Map` as an object (or `[key, value]` pairs when keys are
neither strings nor numbers) and a `Set` as an array. `Uuid`, `Decimal128`, `Int128`, `UInt128` and
`ResourceLink` write their text by themselves (`toJSON`).

## Pitfalls

- **`NaN`** sent where the declared type is dynamic (`object`) goes out as the Infinity value
  (a known defect). Declared numeric parameters refuse it.
- **A proxy in state**: `setState(resource)` is fine (it is the same object). A spread copy
  (`{...resource}`) is not: it loses the connection.
- **Unreadable properties**: a property the session may not read arrives as `null`.
- **Error texts** come from the node and depend on its `ExceptionLevel`. ASP.NET Core's default
  sends codes only, so `error.message` may be empty: branch on `error.code`.
- **One provider per node**: each `EsiurProvider` with a `url` opens its own connection.
