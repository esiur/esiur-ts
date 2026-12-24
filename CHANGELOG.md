# Release notes

## 4.0.0-beta.2 (2026-12-24)

Fixes from a security review, and one for older browsers. The wire encoding is unchanged.

- **`ep://` and `eps://` addresses work on Chrome and Android WebView before 130.** Their `URL`
  gives no host for a scheme it does not know, and connecting failed with `Invalid EP endpoint`.
  These addresses, and `tcp://`, are no longer parsed with it.
- **Security, breaking: `BurstRatePolicy` counts an account, not a connection.** A peer had a
  full allowance on each connection it opened, and a new one by reconnecting. `partition` is
  `"peer"` by default: the account on however many connections, or the address of a peer that
  did not authenticate. `"address"` and `"connection"` are the others; `maximumPartitions`
  (65536) bounds the table.
- **Security: `allowedOrigins`.** A page on any site can open a WebSocket to a server its
  visitor can reach. `EpServer`, `EpHttpServer` and `EpHttpHandler` take the origins that may,
  and answer the others 403. Any origin by default; a client that sends none is accepted.
- **Security, breaking: `trustProxy` no longer believes what a client sent.** It took the first
  entry of `X-Forwarded-For`, which is the client's own, and `CF-Connecting-IP` or `X-Real-IP`
  from anyone. `true` now reads the last entry, the one the proxy added; a number is how many
  proxies stand in front; a header name (`"cf-connecting-ip"`, `"x-real-ip"`) reads that
  header alone.
- **Security: `parser.maximumPacketSize` applies to the packets a connection reads.** A packet
  was held to the default 8 MiB whatever the warehouse said.
- **PPAP (`ppap-mlkem768-v1`), as in esiur-dotnet.** `esiur/ppap` has `PpapAuthenticationProvider`,
  `PpapLocalIdentity`, `PpapRegistrationRecord` and `InMemoryPpapRegistrationStore`: password and
  static-key identities, in initiator, responder and dual mode, with the protected phase that
  replaces a password registration in every session. Both libraries sign in to each other. It is
  its own entry point because it needs `@noble/post-quantum`, `@noble/hashes` and
  `@noble/ciphers`, optional peer dependencies the core never loads. A connection now runs a
  handler's key rotation (`IAuthenticationKeyRotationHandler`, the auth methods `KeyRotation`
  and `KeyRotationEstablished`) before it publishes the session.
- **Security, breaking: a server accepts `password-sha3-v1` only when it is named.** Whoever
  records one of its handshakes, or starts one, can guess the password offline. Pass
  `allowedAuthenticationProviders: ["password-sha3-v1"]` to keep accepting it, and move
  passwords to PPAP. A client that chooses it is unchanged.

- **Security, breaking: a server refuses peers that do not authenticate.** `allowUnauthorized` is
  false unless set, on `EpServer`, `EpHttpServer`, `EpHttpHandler` and `EpHost`; it was true. A
  server meant to be open to anyone passes `allowUnauthorized: true`.
- **Security: a server can require encryption and name the protocols it accepts.**
  `requireEncryption` refuses a session that is not encrypted. `allowedAuthenticationProviders`
  and `allowedEncryptionProviders` limit a peer to the listed ones of those registered; left
  out, every registered one is allowed, as before.
- **Security, breaking: a connection a node opens serves nothing unless asked to.** The node it
  is opened to could attach to whatever the connecting warehouse holds, the resources of its
  other connections included, by trying ids in turn. Requests that concern resources are now
  answered `NotAllowed` on such a connection; type definitions, the leases of the node's own
  calls, stream control and keep-alives are served as before. The connection option
  `serveRequests: true` turns serving on for a peer that is meant to call back. Connections a
  server accepts are unchanged.
- **Security: a request target that is not a URL no longer ends the process.** `EpHttpHandler`
  answers it with 400, as a request and as a WebSocket upgrade.
- **Security: an error raised while reading what a peer sent closes that connection only.** It was
  thrown into the socket's data event, where a Node host has no handler for it.
- **Security, breaking: the provider's `login` decides.** A node asks it once the credentials are
  accepted and opens the session only when it answers true; the answer was ignored. It is told
  that the session is open only after that. `PasswordAuthenticationProvider.login` and `logout`
  now answer true by default, as the C# provider does; a provider that overrides `login` to
  return false refuses every session.
- **Security: attaching is not reading.** A property a permissions manager denies `GetProperty` on
  is sent as null with age 0 in an attach, is left out of a reattach, and its changes are not
  sent. An event it denies `ReceiveEvent` on is not sent. Both were sent to every attached peer.
- **Security: the managers of a class guard its static functions and its type definition.** A
  static call and a request for a type definition asked the default managers only.
- **Security: a resource a peer may not attach is not found by its link**, and its children are not
  listed.
- **Security: a record property named `__proto__` is an ordinary property.**
- A detach ends the event subscriptions of the attachment.
- **Security: a value nested too deeply is refused.** A list inside a list, and so on, cost a
  frame for every level and ended the parser with a stack overflow. `parser.maximumValueDepth`
  limits it, at 128 by default as in esiur-dotnet; `0` turns the limit off.
- **Security: a request on a stream asks the managers of its resource.** `PullStream`,
  `TerminateExecution`, `HaltExecution` and `ResumeExecution` asked the default managers only, so
  a manager of the resource or of its class that denies one of them was never asked.
- **Security: a handshake has one Initialize.** A second one on the same connection, or one sent
  to the side that opened it, ends the handshake.
- **Security: a name that has no account is challenged as one that has.** `password-sha3-v1`
  answered an unknown name with a failure at once and a known one with a challenge, which told a
  peer which names exist. An unknown name now gets a salt of its own and fails where a wrong
  password fails. `decoySaltLength` of the provider is the length of that salt, 16 by default: set it to
  the length of the salts of the real accounts. The salt lasts as long as the process does.
- **Security: a connection may have 1,024 calls in progress.** One past that is answered
  `RateLimitExceeded`. `connections.maximumCallsPerConnection` sets the limit; `0` turns it off.
- **Security: bytes that arrive in small pieces are not copied again for every piece.** A large
  packet sent a few bytes at a time kept a node busy copying what it already held.
- **Security: a typed value whose type runs past its declared length is refused.**

## 4.0.0-beta.1 (2026-12-21)

The first 4.0 version on npm, under the tag `beta`. It is 4.0.0-preview.3 with one security fix, and
the wire encoding is unchanged. Coming from 3.2, read the sections of the 4.0 previews below as
well: they hold what is new in 4.0, and "Migration notes" at the end of the one of 4.0.0-preview.2
says what an application has to change. A version range sorts `beta` before `preview`, so an
application on a 4.0 preview has to name this version.

- **Security: a peer cannot write a read-only property.** A node ignored `readOnly` in a property's
  definition, which a relay serves for a property its upstream node declares read-only. It now
  answers a write to one, whole or of a region, with `ReadOnlyProperty` (29), after the permission
  check. No decorator declares such a property yet.

## 4.0.0-preview.3 (2026-12-17)

Stream messages in the form 4.0.0 keeps, relays that pass on what a call sends, and a faster restore
after a reconnect. Streams do not work between this version and 4.0.0-preview.2: upgrade a node and
its clients together.

- **Breaking for 4.0 previews.** Two messages of a stream are lists now (`docs/stream-items.md`), so
  that they can be given more items later without another break: the reply `Chunk` is `[Value]`
  instead of the bare item, and the request `PullStream` is `[Execution]` instead of the bare
  callback id. It stays protocol version 2, so a connection with 4.0.0-preview.2 or earlier is **not**
  refused, but its streams fail: a client of the other version gets a `ParseError`, a cast error, or,
  where the item is itself a list or its type is dynamic, a wrong value with no error at all.
  Upgrade a node and its clients together. Calls that do not stream are not affected, unless
  the function of a .NET node sends chunks of its own. An application changes nothing: the same
  functions, generators and `for await`.
- **A `Chunk` that is no such list ends its request** with `ParseError` ("A stream item must be a list
  that starts with its value."), and a `PullStream` that is none is answered `ParseError` ("PullStream
  must be a list that starts with the callback id of the stream."). The connection stays open. Items
  after the first are ignored.
- An item costs 2 to 4 bytes more, so one within 4 bytes of the peer's packet limit, which passed
  before, now ends its stream with `ParserLimitExceeded`.
- **The shared conformance fixture has stream vectors**: `streamItems`, `streamItemRejects`, `pulls`
  and `pullRejects`, 25 entries.
- **A relay passes on the chunks of a call that is not a stream**, which a function of a .NET node
  sends with `InvocationContext.Chunk`. They were dropped at the relay, and only the result arrived.
- **A stream whose item the caller cannot read is stopped at the node.** Only the caller's end failed
  before, so the function stayed open at the node until the connection closed. The caller now
  sends `TerminateExecution` for it, as it does when it leaves a stream early.
- **A relay no longer answers `null` for a resource it does not hold.** A result, stream item or chunk
  that refers to a resource of another node, which the relay has not put in its warehouse, now fails
  with Execution `RuntimeException` ("A resource of another node cannot be passed on: this node has
  not put it in its warehouse."). A property or an event still holds `null` for it, so that the
  resource it belongs to can be attached.
- **A reconnect restores resources many at a time** (docs/connection-state.md, "Restoring"): up to 64
  reattaches wait for their answer at once, where each waited for the one before it. On a link with a
  long round trip this was most of the time a reconnect took. No wire change.
- **One resource that cannot be restored no longer fails the reconnect.** A refused attach, for
  instance, made every attempt fail, so the connection never became `ready` again. It counts in
  `lastReconnectMetrics.failedResources` now, its `attached` is false, and the next reconnect asks for
  it again.
- **A reconnect to a node that was restarted works when resources refer to one another.** With the new
  ids a reference could lead to another resource, or start an attach the node refused as a duplicate.
- **A change that arrives while its resource is restored is kept.** The older state of the restore
  could overwrite it.
- **A .NET node of the same version has its port to itself on Windows**, where a second one could
  listen on the same port without an error. Nothing changes in this library: an `EpServer` or
  `EpHttpServer` on a taken port and address was refused already (`EADDRINUSE`).

## 4.0.0-preview.2 (2026-12-16)

Files, session tokens, call deadlines and cancellation, ragged and quantized tensors, React
bindings over a connection with a state, and connections that notice when their peer is gone. The
wire encoding is meant to be the one of 4.0.0. "Migration notes" at the end of this section says
what an application has to change.

- **A stream function called by name returns an `AsyncStreamReply`.** `proxy.Numbers(4)`,
  `call("Numbers", 4)` and `callWith("Numbers", [4], options)` on a remote proxy returned a plain
  `AsyncReply`, so `for await` over one threw "not async iterable" and only `invokeStream` by index
  worked. The declared type of `call` and `callWith` stays `AsyncReply<T>`, of which
  `AsyncStreamReply<T>` is a subtype: cast it to iterate. `invoke(index, ...)` is unchanged, and
  there is no wire change. Awaiting such a call does what it did: it gives no items, resolves with
  `undefined` when a push stream ends, and waits for ever for a pull stream that nobody pulls. What
  changes for code that read a push stream with `.chunk()` alone: the reply now also keeps the items
  for an iteration, so use `for await` for a long one, or `invoke(index, ...)` to keep none.
- **Streams work through a relay** (`docs/call-deadline.md`, "Streams through a relay"). A call of a
  stream function of a relayed resource was answered `NotSupported`. The relay now passes the items,
  the end and an error of the next node on as they come, and `PullStream`, `HaltExecution`,
  `ResumeExecution` and `TerminateExecution` to it. `EpResource.invokeStream` is new, the stream
  form of `invoke`.
- **A static function can be called by name.** `proxy.twice(3)`, `call("twice", 3)` and
  `callWith("twice", [3], options)` on a remote proxy failed on a TypeScript node with
  `TypeError: resource[ft.name] is not a function`. They now send `StaticCall` with the id of the
  type, as the .NET proxy does. No message changes its form.
  - A TypeScript relay of 4.0.0-preview.1 reports no id for a type it relays; a resource of one
    gets `InvokeFunction`.
  - A C# relay of 4.0.0-preview.1 answers `StaticCall` for a type it relays with
    `MethodNotFound`; a later one sends the call on. With the older one call the function by index:
    `resource.invoke(index, args)`, or `invokeStream` for one that streams.
- **New: `connection.staticStreamCall(streamMode, typeId, index, ...args)`** and
  `staticStreamCallWith(streamMode, typeId, index, args, options)`, the stream form of a static
  call (.NET's `StaticStreamCall`). `staticCall` of a static stream function returned a reply that
  cannot be iterated. A static stream function called by name returns an `AsyncStreamReply`.
- **Fixed: a C# client could not attach a resource through a TypeScript relay.** The relay reported
  type id 0 for it, and the client failed with `TypeDefNotFound`. The relay now gives the type an id
  of its own, reports it, and answers `TypeDefById` for it, as a C# relay does. No message changes
  its form.
- **Fixed: a C# client could not read a definition with annotated members.** A TypeScript node sent
  the annotations of a member as an untyped map, which C# does not read. They are now sent as
  `TypedMap<String, String>`, as .NET sends them. A C# node annotates every function, so a relay of
  one always met this.
- **Fixed: records of another node did not pass a TypeScript relay.** A resource with a property that
  held one could not be attached through the relay (`serialization for Object is not supported`),
  and neither could such a record be an argument, a result, an event or an item of a stream. The
  relay now writes a record it received as the type it arrived as. It gives the record and enum
  types that a relayed definition refers to ids of its own, as it does for the resource, and answers
  `TypeDefById` and `SyncTypeDefs` for them; until now they went out under the ids of the next node.
  A received record can also be sent back where any value is declared. No message changes its form.
- **Fixed: a TypeScript relay could run, or show, the wrong class.** The definition of a relayed
  resource carried the type id of the next node, which can be the id of a class of the relay. A
  `StaticCall` by it ran a function of that class, and a client that used both resources could take
  one definition for the other. A `StaticCall` by the relay's id is now sent on to the next node,
  streams included; the managers of the relayed resource judge it.
- **A TypeScript node takes `InvokeFunction` for a static function**, as a C# node does, so
  `invoke(index, args)` works for one, also through a relay.
- **A rate-controlled request is answered `RateLimitExceeded` (41), as the C# node answers it**,
  instead of `InvokeDenied` (8) or the denial code of the request. **A connection that is denied too
  often is closed**: five denials within 60 s by default, set with
  `warehouse.configuration.rateControl` (`denialsBeforeConnectionBlock`, 0 for never;
  `denialWindowMs`; `connectionBlockDelayMs`). It applies only where a rate policy is in use.
- **Fixed: the last items of a push stream could be dropped when it ended with an error.** Items
  that had arrived and were still being decoded are now given before the error.
- **The shared conformance fixture has session token vectors** (`tokenDerivations`,
  `tokenIdRejects`, `tokenHandshakes`, `tokenRequests`, `tokenReplies`), which both libraries read
  in place of hand-copied ones.

- **Clients find a connection that died without closing, and recover** (`docs/connection-state.md`,
  "Keep-alive"). After the laptop slept, Wi-Fi roamed or the node was suspended, a client stayed
  `ready` for good while events just stopped. It now sends `KeepAlive` every `keepAliveInterval`
  (30 s) and, when nothing at all arrives for `keepAliveTime` (30 s) after one, ends the session as
  any lost connection: pending requests fail and automatic reconnect follows. **On by default**;
  `keepAliveInterval: 0` turns it off. A node whose synchronous functions run for 30 s or more needs
  a longer `keepAliveTime`, since it does not answer meanwhile. No wire change: every library
  already answers `KeepAlive`.
- **Fixed: closing a socket whose peer was gone settled nothing.** The connection waited for the
  transport's close event, which Chrome raises for a dead peer only after 60 s. `close()`,
  `reconnect()` and a missed keep-alive now end the session before they return, and what the old
  socket still raises is ignored. So `onClose` is raised, and pending requests fail, during the
  call to `close()` instead of some time after it.
- **Fixed: `reconnect()` while `ready`** left the old socket open and its pending requests waiting
  for ever. It now ends that session first. During the first open it waits for that open.
- **Fixed: a reconnect attempt could hang for ever**, and the automatic reconnect with it, when the
  transport never opened (a suspended node, a network that drops everything).
  `authenticationTimeoutMs` now covers that too. An attempt whose connection was lost at its very
  end is also no longer reported as `ready`, and a `close()` while an attempt was making its
  transport no longer lets it connect.
- **Fixed: encrypted sessions with the C# node, in both directions.** The responder's
  `Established` is the first protected packet of an encrypted session and confirms that both sides
  derived the same key. This library sent and expected it in plaintext, so a client here failed
  against a C# node with "Protocol version mismatch", and a C# client never finished its open
  against a node here. Two TypeScript peers agreed with each other, which hid it. The initiator now
  reads records from its final handshake on, and the responder protects `Established`.
  **An encrypted session needs this version, or C#, on both sides**: an earlier 4.0 preview of this
  library does not interoperate with it. Plaintext sessions are unchanged.
- **Fixed: `EncryptionMode.EncryptWithSessionKeyAndAddress` never opened.** The connection did not
  exchange the addresses that mode derives its keys from. Each side now states the IP address it
  sees the other at, in the `IPAddress` header, as C# does. A WebSocket or HTTP client needs a URL
  with a literal IP address and fails at once with that advice for a host name; `tcp://` takes
  either. Custom transports can give `ISocket.remoteAddress`. A node uses the address its host
  knows for the peer, so behind a proxy with `trustProxy` the forwarded one.
- **Fixed: an encrypted connection could not reconnect.** The cipher of the lost session was kept,
  so the next handshake was read as encrypted. Each handshake now starts in plaintext and derives
  its own. Both are checked against the C# node in `interop/encryption.test.ts`.

- **Fixed: decorated classes read as undecorated from the packed package.** The build of
  4.0.0-preview.1 dropped the module that installs `Symbol.metadata` where the runtime has none
  (Chrome, Node 22), because the package was `"sideEffects": false` and esbuild applies that to the
  package's own source while bundling it. Classes the library declares kept their metadata under
  `Symbol.for("Symbol.metadata")`, which nothing read, so every TypeDef a node sent decoded without
  members ("has no function"); classes an application compiled with TypeScript got no metadata.
  The shim is now the key every reader of class metadata uses, so no bundler can drop it alone,
  and `sideEffects` is gone (it saved 279 bytes of a 751 KB browser bundle). `npm run check` now
  runs `test/package/run.mjs` before the unit tests, which packs the package, unpacks it into a scratch project and
  serves, fetches and calls a decorated resource through `esiur` and `esiur/react` as Node ESM,
  Node CommonJS, a Vite server bundle and a Vite browser bundle. An application that carried its
  own `Symbol.metadata` shim for this can remove it.

- **Files over leases, client and node** (`docs/file-transfer.md`; the specification is
  esiur-dotnet's). `TensorSource.fromBlob(blob)` is a rank-1 `UInt8` tensor read on demand: sent
  as a head whatever its size, served with `blob.slice` as the holder reads, never copied, counted
  as no leased bytes; a `Blob` or `File` given where a `UInt8` tensor is declared becomes one.
  `EpCallOptions.onLeaseProgress` reports the bytes of a call's leased arguments served so far.
  `TensorLease.toBlob()` and `toStream()` copy a lease out without one contiguous buffer and
  release it; `streamToBlob()` collects a stream of byte chunks. `EpResource.callWith(name, args,
  options)` calls a function by name with call options. A source anywhere a head is not valid is
  refused before anything is sent.
  A source given back to its owner is read whole where the parameter declares a tensor, and a
  read failure is answered "Lease N could not be read at its source.", as in .NET. Checked both
  ways against the .NET `FileProbe` node (`sys/files` in the interop server).
- **Fixed: a parameter's `maximumBytes` held only for a leased argument.** A tensor small enough
  to travel inline reached a parameter declared at most 1 KiB at up to 4 MiB. The node now checks
  every bound argument, inline or returned to it, and answers `ParserLimitExceeded` before the
  function runs, as esiur-dotnet does since the same fix.
- **Session tokens, client side** (`docs/session-token.md`; the specification is esiur-dotnet's).
  `EpConnection.requestToken({ lifetimeSeconds, label })`, `renewToken()` and `revokeToken(id?)`,
  sent only to a node that lists `SessionToken` (feature 5), and `token-sha3-v1` through
  `SessionTokenCredentialProvider`, on the `password-sha3-v1` handshake. The derivations are
  exported and pinned to the .NET conformance vectors. `SessionTokenStorage` (with `localStorage`
  and in-memory implementations): a renewed token is saved, a revoked one deleted, and a refused
  one read again from the storage once before the connection gives up in `authFailed`. Optional
  renewal at a fifth of the lifetime. `SessionTokenSignIn` and `useSignIn` (`esiur/react`): sign
  in with the password once, then with the token (`docs/react.md`).
- **A TypeScript node answers `Token` with `NotSupported`**, with or without arguments, even when
  an `onRequest` hook is set, and does not list `SessionToken`.
- **Authentication.** A provider with no credential to offer fails the open with `AccessDenied`
  "Authentication initialization failed." (was "Authentication failed."). `PasswordAuthenticationProvider`
  has `supportsMode`, `proveCredential` and `credentialsAreCopies`, and the handler's `protocol` is
  its provider's name.
- **Breaking: `EpConnection.authenticationSessionKey` is removed.** A session's key derives the
  secrets of the session tokens issued in it, so code that reads it could sign in as the account.
  Nothing in the library needs a caller to have it; check `isAuthenticated` instead.

- **Packaging.** Each entry point is one bundled file, which a build test keeps so. The README
  describes Esiur 4, links the React guide and shows how to install a local tarball from `npm pack`.

- **Interop with the C# node's client-visible changes** (`interop/client-gaps.test.ts`). Checked
  against esiur-dotnet: a property the session may not read arrives as `null` in an attach; a
  resource's `link` is the node's link (`sys/args`); a failed call's error is the node's text
  without the arguments; an attach whose getter throws fails with `GeneralFailure` and "Property
  `X` of `link` could not be read."; a call returning 200 resources and 200 parallel attaches work
  past the pending limit; refused writes roll back; a session the node's `Login` refuses ends in
  `authFailed` with `AccessDenied` and is not retried, as wrong credentials are.

- **Attaches beyond the pending limit wait instead of failing.** A top-level attach asked for while
  `maximumPendingAttachmentsPerConnection` attaches are in flight is queued and starts, in order,
  when one finishes, as the .NET client does; it fails with the connection if that closes first. An
  attach within a chain (a resource a pending attach refers to) still goes ahead, so the queue
  cannot deadlock. Queued attaches count toward `maximumAttachedResourcesPerConnection`, whose check
  reads map sizes and does not walk the attached resources.

- **JSON of received values.** `Uuid`, `Decimal128`, `Int128`, `UInt128` and `ResourceLink` have a
  `toJSON` that writes their text, so `JSON.stringify` of a record holding one no longer writes
  their internals. The new `esiurJsonReplacer` writes a `bigint` (an `Int64`/`UInt64` beyond what a
  number holds exactly, which `JSON.stringify` refuses) as its decimal text, a `Map` as an object
  (or `[key, value]` pairs when a key is neither a string nor a number) and a `Set` as an array.

- **Property writes can be awaited, and a refused write is rolled back** (`docs/property-writes.md`).
  `EpResource.setProperty(name, value, { optimistic })` resolves when the node accepted the write
  and rejects with its error. `proxy.Name = value` still writes optimistically, but its answer is no
  longer discarded: when the node refuses or fails the write, the previous value is restored
  (unless a newer one arrived since), `propertyModified` fires with `local: "rollback"`, and the new
  `propertyWriteFailed` event reports the error. The optimistic value now fires `propertyModified`
  with `local: "write"`, so React hooks show it at once.
- **Members shadowed by `EpResource`.** A remote member named like an `EpResource` member (`on`,
  `get`, `link`, `attached`, `invoke`, ...) resolves to the `EpResource` member on the proxy. The new
  `getProperty(name)`, `setProperty(name, value)` and `call(name, ...args)` reach the remote member
  by name whatever it is called (`docs/react.md`).

- **React: provider, connection state and path-based resources** (`esiur/react`, `docs/react.md`).
  `EsiurProvider` owns one `EpConnection` (from `url` and `options`, `autoReconnect` on by
  default) or shares one it is given, and `useConnection` reads it; `sameOriginWebSocketUrl`
  builds the `ws(s)://` URL of a path on the page's origin. `useConnectionState` re-renders on the
  connection's state (`connecting`, `ready`, `offline`, `closed`, `authFailed`) with its error,
  attempt and `reconnectCount`. `useRemoteResource(path)` resolves and attaches through the
  provider's connection and returns `{ resource, loading, error }`: one attachment per path for
  all its users, resolved again after each reconnect, detached after the last user unmounts (only
  when it attached it), and safe under StrictMode's double effects. `useProperty`, `useResource`
  and `useResourceEvent` keep working as they did.
- **`useResourceEvent` receives subscribable events.** On a remote proxy it listened to
  `eventOccurred` and never called `on()`, so an event that needs a `Subscribe` request (any event
  not marked `AutoDelivered`, and every historical one) never arrived. It now listens with
  `on(name)`/`off(name)`, which subscribe on the wire and resubscribe after a reconnect. An inline
  handler no longer subscribes again on every render: the latest handler is called through a ref.

- **Connection state** (`docs/connection-state.md`). A client `EpConnection` has `state`
  (`idle`, `connecting`, `ready`, `offline`, `closed`, `authFailed`), `lastError`,
  `reconnectCount`, `reconnectAttempt`, the events `onStateChange`, `onReady`, `onReconnected` and
  `onReconnectFailed`, and `untilReady()`. `onConnect` still fires when the transport opens, before
  authentication; `ready` means the session can be used, and after a reconnect that the attached
  resources were restored. The result of an automatic reconnect attempt, which was swallowed, is
  reported. A refused authentication (wrong credentials, a node's `Login` refusing the session)
  ends in `authFailed` and stops retrying; a handshake that times out is retried instead of closing
  for good. The new `EpConnection.open(url, ...)` returns the connection at once and, with
  `autoReconnect`, retries a first open that fails; `connect` keeps its contract, and a connection
  whose first `connect` failed no longer retries in the background.
- **Reconnect backoff.** Automatic reconnect waits with exponential backoff, jitter and a cap
  (`reconnectBackoff`: `initialDelay` 1 s, `multiplier` 2, `maximumDelay` 30 s, `jitter` 0.5,
  `maximumAttempts` unlimited) instead of a fixed 5 s. `reconnectBackoff: false`, or a
  `reconnectInterval` given on its own, keeps the fixed interval.

- **Arguments and property writes are encoded by their declared types** (`docs/declared-types.md`).
  A call through a remote proxy (`proxy.Name(...)`, `invoke`, `invokeLeased`, generated stubs), a
  property write, and a `staticCall` whose TypeDef the connection holds now encode each value by
  the type the node declares: a `number` or `bigint` becomes the declared integer width after a
  range and integer check, a number where `Float32` or `Decimal` is declared becomes one, a plain
  object becomes the declared record (fields matched by exact name, recursively), an array becomes
  the declared typed list or tuple, a `Map` or string-keyed object the declared typed map, and
  `null` for a non-nullable number, boolean or date is refused. A value the declaration refuses
  throws the new `DeclaredTypeError` before anything is sent; .NET used to truncate a fraction
  bound to an `int` silently, and a plain object could not be sent at all. `Dynamic` members and
  the raw `EpConnection.invoke`, `invokeWith` and `set` send values as before. No wire change.

- **React Native and Expo apps bundle again.** Metro resolves every `import()` at build time and
  allows a missing module only inside a `try`, so 4.0.0-preview.1 failed with "Unable to resolve
  module http" even in an app that only uses the client. The server-side imports of `ws`,
  `node:http` and `node:crypto` are now guarded, and the package's `react-native` field leaves `ws`
  out of the bundle, so apps no longer need to alias it. A server class used where its module is
  missing now says which one it needs. Metro must allow optional dependencies, as Expo's and React
  Native's own configurations do.
- **`BFloat16` tensor elements** (`docs/tensor-bfloat16.md`). A new element type, TRU `0x19`, two
  bytes: the upper half of a `Float32` bit pattern. The data of such a tensor is a `Uint16Array`
  of bit patterns; `t.bf16` is the descriptor, and `toBFloat16Bits`, `fromBFloat16Bits`,
  `bfloat16FromFloat32` and `bfloat16ToFloat32` convert (round to nearest even, once). Like
  `Float16` it is valid only as a tensor element; its JSON `dtype` is `bfloat16`. Part of the
  protocol version 2 baseline: a peer from an earlier 4.0 preview rejects it.
- **Tensors above the limits as arguments and return values** (`docs/tensor-arguments.md`). A
  tensor argument or return value that the peer's limits refuse, or that passes
  `inlineTensorLimit`, travels as a head and is served by a *lease*: the receiver reads it in
  chunks with the new request `GetLeaseRegion` (0x7), and either side ends it with the new
  notification `LeaseEnded` (0xC). A result that holds a head is answered with the new ending
  reply `Leased` (0x3). New exception codes `LeaseNotFound` (48) and `TransferFailed` (49). A head
  may be an argument, the result, or a field or element of a record or tuple that is one; anywhere
  else it is answered `ParseError` and never closes the connection (a head in `Completed` used to
  fail with no code).
- **Call requests.** `InvokeFunction`, `StaticCall` and `ProcedureCall` end in a new item,
  `Leases`: the lease ids of the heads in the arguments, or `Null`. The arguments are a positional
  list or a `TypedMap<UInt8, Dynamic>` by argument index, which a JS `Map` of arguments now
  composes; a bare value or a dynamic `Map` is answered `ParseError`. An inline argument above the
  allocation limit is answered `ParserLimitExceeded` instead of `ParseError`.
- **Loading and handles.** A node loads leased arguments before the function runs, and a caller
  loads a leased result, both in chunks within `leaseReadWindow`. The handle API takes the lease
  instead: `@Export(..., { arguments: [{ lease: true }] })` on a parameter,
  `connection.invokeLeased`, `staticCallLeased`, `resource.invokeLeased(index, args)`, or the call
  option `leased`. `TensorLease` has `head`, `getRegion(offset, size)`, `load({ onProgress })` and
  `release()`; a handle the garbage collector finalizes is released too, and a handle sent back to
  its owner moves no elements. `maximumBytes` in the same argument options refuses a larger leased
  argument before any read.
- **Settings**, connection options and properties: `maximumArgumentLoad`, `maximumResultLoad` and
  `maximumLeasedBytes` (256 MiB each), `maximumLeases` (1024), `leaseIdleTimeout` (60,000 ms),
  `maximumPendingLeaseReads` (64), `leaseCopies` (`"results"`), `leaseReadWindow` (4) and
  `leaseStallTimeout` (30,000 ms); `WarehouseConfiguration.maximumLeasedBytes` (1 GiB) bounds the
  process. 0 is no bound, or never for a timeout. `inlineTensorLimit` is a setting of every
  connection; a server's value is the default of its connections, and a client sets its own.
- **Events above the limits are refused on the sender.** An event argument the peer's limits
  refuse skips that connection, live or replayed from the journal, and is reported by
  `onEventRefused` and the `refusedEvents` metric; the other subscribers receive it and nothing is
  thrown into the code that raised it. A stream stops after an item that cannot be composed.
- **Breaking for 4.0 previews.** Calls do not cross between this release and an earlier 4.0
  preview: a node of this release answers a call request without `Leases` with `ParseError`, and an
  earlier preview answers a leased argument with `ParseError`, fails a `Leased` reply with
  `NotSupported` and answers `GetLeaseRegion` with `NotSupported`.
- **`Float8E4M3` and `Float8E5M2` tensor elements** (`docs/tensor-quantized.md`). Two new element
  types, one byte each: TRU `0x1A` is OCP E4M3 (bias 7, no infinities, largest finite 448; JSON
  `dtype` `float8_e4m3fn`) and `0x1B` is OCP E5M2 (`float8_e5m2`). The data of such a tensor is a
  `Uint8Array` of bit patterns, told apart from `UInt8` by its element; `t.f8e4m3` and `t.f8e5m2`
  are the descriptors. `float8E4M3FromNumber(x, saturate = false)` and `float8E5M2FromNumber`
  round to nearest even, once, from the `number` itself; by default an overflow or an infinity
  becomes NaN in E4M3 and an infinity in E5M2, and `saturate` clamps to the largest finite value.
  `float8E4M3ToNumber(bits)` and `float8E5M2ToNumber` widen exactly (a NaN comes back without its
  sign). Like `Float16` and `BFloat16` they are valid only as tensor elements (`isTensorOnly`).
  `Tensor.fromJSON` with nested arrays and a list of numbers given for a declared FP8 tensor narrow
  by the default rule, so `1000` reads as NaN in E4M3; a `Uint8Array` given for one is taken as
  its bits.
- **The well-known record `Esiur.QuantizedTensor`.** TypeDef ids `0xFFFFFFFFFFFFFF00` to
  `0xFFFFFFFFFFFFFFFF` are reserved for definitions built into every library
  (`isWellKnownTypeDefId`, `wellKnownTypeDefById`); `QuantizedTensor`, exported from the package
  root, is `0xFFFFFFFFFFFFFF01` (`QUANTIZED_TENSOR_TYPEDEF_ID`), a record of the quantized values
  and their parameters with the fields `Blocks` (one block size per dimension, or `null`),
  `Packing` (`QuantizedPacking.Int4`, `UInt4`, `Float4E2M1`), `Scale` (a tensor of `Float16`,
  `BFloat16`, `Float32` or `Float64`), `Values`, `Width` and `ZeroPoint`, named as
  on the wire. It covers per-tensor, per-axis and blocked quantization, blocks in several
  dimensions, and 4-bit values packed two to a byte; `QuantizedTensor.perAxis` and
  `QuantizedTensor.blocked` give the `Blocks` of the common forms. `t.quantizedTensor` declares a member of it. It is written as `LocalType64` on a
  connection too, with its integer fields as `UInt8` and `UInt32`, and a client without a
  warehouse composes and leases it. It is never fetched, cached or synced, `LinkTypeDefs` leaves it
  out, and `TypeDefById` answers it with a fixed `TypeDefInfo`. A definition a peer sends for an id
  in the range is refused (`TypeDef 18446744073709551361 is well-known and is never taken from a
  peer.`), and so are `RemoteType64` with such an id and an id with no built-in definition. A class
  or enum named `Esiur.QuantizedTensor` is refused.
- **Rule 0 of `QuantizedTensor` validation.** `Packing`, `Width` and `Blocks` are judged before
  the other rules, by the type they were sent as and then by value: any integer type in its
  declared range passes (for `Blocks`, a typed list of one), an integer out of range is refused
  with ``QuantizedTensor `Packing` must be an integer from 0 to 255, not 300.``, and a float, a
  decimal, a `Bool`, a string or `Null` with ``QuantizedTensor `Packing` must be an integer from 0
  to 255.`` A record built in code is judged by value. The fixture section `quantizedFields` has
  29 entries, and a record decoded and sent on keeps a refused field as it was received.
- **The pre-freeze changes of 2026-12-10** (`docs/pre-freeze-changes.md`), breaking for earlier
  4.0 previews: `QuantizedTensor` has six fields instead of seven (`Blocks` replaces `Axis` and
  `BlockSize`; a per-axis record on axis 0 of rank 2 is `Blocks: [1, 0]`), with a new fixed
  `TypeDefInfo` and signature under the same id; and `leaseCopies` is `"none"`, `"results"` or
  `"all"` (`LeaseCopies`), default `"results"`: a leased result is copied when it is leased, so a
  caller reads the bytes it had then, and a node that returns only fresh tensors can set
  `"none"`. The boolean is still taken in the options (`true` is `"all"`, `false` is `"none"`).
- **Validation at the member boundary.** `validate()` checks the shapes and element types of the
  fields, never the elements, and throws `QuantizedTensorError` (a `TensorDeclarationError`) with
  the rule's message. It runs on a top-level record when a property is set, an event is emitted, a
  call is composed or a remote property is written, all before anything is stored or sent; a
  return value that fails is answered Execution `RuntimeException`. On receipt an argument or a
  written property is answered the same, a reply fails locally and releases its leases, an attach
  fails, and a `PropertyModified` or an event is dropped. Leased fields are checked from their
  heads before any load; a relay checks nothing. `dequantize()` gives the `Float32` tensor in one
  evaluation order (binary64, rounded once), and `QuantizedTensor.fromLeased(record)` loads the
  `TensorLease` fields of a record taken under the handle API.
- The journal's byte bound counts the tensors inside a `QuantizedTensor`.
- **Breaking for 4.0 previews.** An earlier 4.0 preview rejects a tensor of `0x1A` or `0x1B` and
  fails to resolve TypeDef `0xFFFFFFFFFFFFFF01`.
- **Ragged tensors** (`docs/tensor-ragged.md`). A batch whose rows have different lengths is one
  value: a new TRU `0x4A`, `TruRagged`, written `Ragged<Int32>[*,~,768]`, whose ragged dimensions
  (`~`, any but dimension 0) have no size. `RaggedTensor` holds the `shape` (`"~"`, `RAGGED`, for
  a ragged dimension), one `Uint32Array` of `offsets` per ragged dimension and the `values` tensor
  of all elements, in the layout of Arrow, TensorFlow and `torch.nested`; `rows(first, count)`,
  `copyRegion`, `assignRegion`, `compose` and `RaggedTensor.parse`. `t.ragged(t.i32, [null, "~",
  768])` declares one. Offsets are checked when a value is read (start at 0, never decrease, at
  most `0xFFFFFFFE`), with messages that every library gives alike. The parser copies the content
  once, aligning the elements to 8 bytes, so a `Float64Array` can view them.
- **Ragged values everywhere a tensor goes.** A ragged property or argument above the limits
  travels as a head that carries its offsets (not as the value of `PropertyRegionModified`), and
  regions, chunks, leases, reattach deltas and journal regions address its values tensor.
  `resource.loadTensor(name)` loads one; `resource.getRows(name, first, count)` reads rows as one
  region and `resource.setRows(name, first, rows)` writes rows of the same lengths, conditional on
  the age the proxy holds. A leased ragged argument's handle is a `TensorLease` whose `load()`
  gives the ragged value. A ragged head whose offsets pass the peer's limits makes the property
  unfit on that connection, and fails an attach or reattach reply with `ParserLimitExceeded`; a
  call whose offsets alone do not fit is refused by the new sender rule 6. A ragged value as the
  `Value` of a region is refused with `ParseError`.
- **A lost attachment is reported.** When the node gives up a proxy's attachment to resynchronize
  it (a node without reattach is asked by detach and attach) and then refuses to attach it again,
  the new `connection.onResourceLost({ resource, error })` is called and the new
  `resource.attached` becomes false; the proxy used to stop updating in silence. `attach` makes a
  new proxy.
- **Casting.** A list of lists of numbers, typed arrays of the element type or a list of tensors is
  accepted where a ragged tensor is declared and becomes the ragged value (rule 2r,
  `RaggedTensor.fromList`); a dense tensor for a ragged declaration, a ragged value for a tensor
  declaration and a ragged value for a list are refused.
- **JSON and the journal.** `raggedTensor.toJSON()` writes
  `{"dtype":"int32","shape":[2,null],"offsets":[[0,3,4]],"data":"..."}`, and
  `RaggedTensor.fromJSON(value, declared)` reads it and nested arrays against a declaration. The
  journal copies ragged values and counts their content bytes. The fixture has 1146 entries.
- **Breaking for 4.0 previews.** An earlier 4.0 preview misreads TRU `0x4A` as a composite and
  fails to parse a type definition or a value that holds a ragged tensor.
- **Call deadlines** (`docs/call-deadline.md`). A call can carry the time it may take:
  `EpCallOptions.deadline`, in milliseconds. The request ends in a new optional item, `Deadline`,
  which an earlier peer ignores, and a call that passes it fails with the new exception code
  `DeadlineExceeded` (50): at the caller, loading a leased result and every item of a stream
  included, and at the node, which does not run a call whose deadline has passed, ends a stream at
  it and drops a late result with no lease. 0 fails the call at once, and there is no default.
  `connection.invokeWith`, the new `staticCallWith` and `invokeStreamWith`, and `resource.invoke`
  take it, and so do `connection.invokeWithArguments` and `resource.invokeLeased`, which gain an
  `options` argument. A relay sends on what is left. The fixture gains `callDeadlines` (20 entries, 1166 in all).
- **A function can ask for its context.** `@Export(type, args, { context: true })` gives it an
  `InvocationContext` as the argument after the declared ones: `signal`, aborted at the deadline and
  when a stream is terminated, and `timeLeft`, in milliseconds. The arguments have to be declared,
  `[]` for none. Peers do not see the option.
- **Streams.** A stream that is terminated is answered exactly once, and at once, even if its
  source's `return()` rejects or never settles. A stream that fails before it starts no longer
  raises an unhandled rejection.
- **A `QuantizedTensor` inside another value is checked on receipt** (`docs/review-follow-ups.md`,
  the follow-ups of 2026-12-10), breaking for earlier 4.0 previews, which accepted it. A record
  in a list, a map value, a tuple or a field of another record, at any depth, is validated with the rules and messages of a top-level one: an argument
  or a written property is answered Execution `RuntimeException`, a reply fails locally, an
  attach fails, and a `PropertyModified` or an event is dropped. A stream item that is a record
  or holds one ends the stream with that error. The first invalid record in the order of the
  bytes gives the message. Sending is unchanged (the top level only) and a relay checks nothing.
  A message in which the parser decoded no well-known record is not walked
  (`wellKnownRecordsDecoded()`); `validateQuantizedDeep(value)` is the walk. The fixture gains
  three entries in `quantizedRejects` (32, and 1200 in all), and `nested-in-list` now carries
  the message.
- **A process bound on argument loads.** `WarehouseConfiguration.maximumArgumentLoad`, 1 GiB by
  default, bounds the leased arguments being loaded or held by the calls in progress on every
  connection of a warehouse, beside `maximumArgumentLoad` of each connection: a call above it
  alone is answered Management `ParserLimitExceeded` before any read, and one that fits alone
  but not beside the others waits, first come first served, and is answered Management
  `Timeout` after `leaseStallTimeout`. `WarehouseConfiguration.maximumLeasedBytes` is 1 GiB by
  default too; it was 0 (unset). 0 is still no bound.
- **Stated and tested, with no change of behaviour.** A region may be empty: a read of one
  answers `[Age, Value]` with a tensor of no elements, and a write of one is a write, which
  takes a revision and is notified. `LeaseEnded` from a holder ends an argument lease, or a
  lease the holder is still reading: waiting and later reads are answered `LeaseNotFound`, and
  the call goes on.
- **Reserved.** The item after `Size` of `GetPropertyRegion` and `GetLeaseRegion` is reserved as
  `Component`, and a ragged head with no offset list as a head whose offsets are loaded
  (`docs/protocol-compatibility.md`). Nothing is implemented.
- **Cancel any call** (`docs/call-deadline.md`, "Cancel"). `EpCallOptions.signal`, an
  `AbortSignal`, cancels a call: aborted before the call is answered, it fails the call at once
  with the new exception code `Cancelled` (51, Management, "The call was cancelled."), ends its
  argument leases as giving up does, and sends `TerminateExecution` for it, whose answer is not
  waited for. A signal that is already aborted sends nothing. A node now accepts
  `TerminateExecution` for any call in progress, not only a stream: the call ends as at its
  deadline, answered `Cancelled` once, its argument reads stopped and its function's
  `InvocationContext.signal` aborted, and is not run if it still waits for admission or loads its
  arguments; then the request is answered `Completed`. A running stream still ends `Completed`.
  A relay cancels the call it sent on. An older node answers `NotAllowed`, which is ignored.
- **`ExceptionCode.Busy` (52)** (`docs/serving.md`): a node too busy to take a call, a full
  queue of a served model or one that is stopping, answers an Execution error with this code.
  TypeScript nodes do not serve models. The interop suite calls the model the C# node serves
  behind a batcher, reads its `ServingStatus` and is told `Busy` (`interop/serving.test.ts`).

### Migration notes

Coming from 3.2, read the notes of 4.0.0-preview.1 below as well.

- Upgrade a node and its clients together, also from 4.0.0-preview.1. Both previews speak protocol
  version 2, so they accept each other's connection, and then calls between them fail with
  `ParseError`. An encrypted session does not open between them.
- A client of a node whose synchronous functions run for 30 s or longer raises `keepAliveTime`, or
  sets `keepAliveInterval: 0`; otherwise the client takes the connection for lost while such a
  function runs.
- Automatic reconnect backs off from 1 s to 30 s instead of every 5 s. `reconnectBackoff: false`
  keeps the fixed interval.
- `onClose` is raised, and pending requests fail, during the call to `close()`, not after it.
- A value that does not fit the type a node declares throws `DeclaredTypeError` before it is sent: a
  fraction for an integer, a number out of range, `null` for a number.
- A property write that the node refuses is rolled back, and reported by `propertyWriteFailed`. Use
  `setProperty` to wait for the answer.
- Code that looked for `InvokeDenied` (8) to see a rate limit looks for `RateLimitExceeded` (41). A
  node with a rate policy now closes a connection after five denials within 60 s; set
  `warehouse.configuration.rateControl.denialsBeforeConnectionBlock` to 0 to keep it open.
- `EpConnection.authenticationSessionKey` is gone; check `isAuthenticated`.
- A parameter's `maximumBytes` now also refuses an argument sent inline. Check the limits that are
  below 4 MiB.
- An application that carried its own `Symbol.metadata` shim for 4.0.0-preview.1, or an alias for
  `ws` in Metro, can remove it.

## 4.0.0-preview.1

Tensor values and region updates. The design, the wire vectors and the benchmark are in
`docs/tensor-type.md`.

- **Breaking protocol change: protocol version 2.** A peer states its protocol version in the
  session header `version` (index 0) and refuses a handshake whose version differs from its own;
  an absent header means version 1, which is what 3.2 and earlier speak. The refusal names both
  versions (`Protocol version mismatch: this peer speaks version 2 and the remote peer speaks
  version 1.`). Nothing is negotiated and there is no fallback encoding. `EP_PROTOCOL_VERSION` is
  the constant.
- **Tensors.** `Tensor` (`shape: number[]`, `data` a typed array) is a block of numbers with a
  shape, sent as one descriptor and the raw little-endian elements, with no per-element header.
  Element types are `Bool`, the 8 to 64-bit integers (`BigInt64Array`/`BigUint64Array` for the
  64-bit ones), `Float32`, `Float64` and the new `Float16`, which exists as a tensor element only
  (`Float16Array` where the runtime has it). A member declares its type with
  `t.tensor(t.f32, [null, 768])`, `null` for a free size; without a shape the rank is free. The
  shape is checked where a value enters or leaves a member (property, argument, return value,
  event), and a mismatch names the member: ``Property `X` is declared Tensor<Float32>[*,4] and
  cannot hold Tensor<Float32>[2,3].`` A tensor is bounded by the allocation and packet limits, not
  by the collection-item limit.
- **Packed float lists.** A list declared `t.f32` or `t.f64` carries its elements raw instead of
  one TDU per element. NaN and the infinities now survive in a list; a `number[]` cannot keep the
  payload of a NaN, so every NaN is written as the one quiet NaN. A nullable element type keeps the
  per-element encoding.
- **Region updates.** `instance.modifiedRegion(name, offset, size)` publishes a part of a tensor
  property that was changed in place. Subscribers receive the new notification
  `PropertyRegionModified` (0x2) with the region and the revision it builds on; a proxy applies it
  only to a copy at that revision and otherwise takes the whole state by reattach. A modification
  carries `region` and `baseAge` beside the whole value. `tensor.copyRegion` and
  `tensor.assignRegion` are public.
- **Tensors beyond one packet** (`docs/tensor-large.md`). A node sends a tensor that is too large
  for the peer as a *head*: the descriptor and no elements. That is one over the peer's allocation
  limit or the node's `inlineTensorLimit`, and in an attach or reattach reply the largest ones
  until the tensors sent whole are at most half of the peer's packet limit. A proxy property that
  holds a head is unloaded and reads as `undefined`: `resource.getTensorHead(name)` gives the
  element type and shape, `loadTensor(name, { onProgress })` fetches the elements in chunks with
  the new request `GetPropertyRegion` (0x6) while region updates keep arriving,
  `getRegion(name, offset, size)` fetches one box without loading, and `unloadTensor(name)` gives
  the memory back. The connection options `maximumTensorSize` (load up to that size without being
  asked), `tensorChunkSize` and `tensorFetchWindow` tune it. A modification carries `head`.
- **Region writes from a client** (`docs/tensor-region-writes.md`). `@RegionWritable()` on a
  tensor property lets a peer change a box of it with the new request `SetPropertyRegion` (0x5):
  `resource.setRegion(name, offset, value, { baseAge })` returns the new revision. With `baseAge`
  the write is refused with the new `ExceptionCode.RevisionConflict` unless the node is still at
  that revision (`resource.getAge(name)`). A resource refuses a write in
  `onRegionWriting(name, region, sender)` (`IRegionWriteHandler`). The proxy does not change its
  own copy: the change comes back as a region update, in order with everyone else's.
- **Regions on reattach** (`docs/tensor-reattach.md`). A reattach names the age of each tensor the
  proxy holds, and the node answers a tensor that changed in part with the boxes that changed
  instead of the whole value, from a change log it keeps for each tensor property
  (`instance.maximumRegionLogEntries`, 64; `connection.maximumRegionDeltaBoxes`, 16).
  `reattachWithAges` names the age of every property. A modification raised by a reattach carries
  `regions`.
- A request whose code a node does not handle is answered with the error `NotSupported` instead
  of silence.
- **Compatibility contract** (`docs/protocol-compatibility.md`). Protocol version 2 is meant to
  be the last version two peers have to share exactly. A peer lists what it answers in the new
  session header `Features` (23): `EpFeature`, `connection.remoteFeatures` and
  `connection.supports(feature)`. A proxy reattaches only to a node that lists `Reattach` and
  otherwise attaches again and merges the whole state. An unknown reply code ends its request
  instead of leaving it pending; a notification whose value cannot be decoded is dropped and the
  property resynchronized, and the connection stays open; every request is answered, with
  `ParseError` when its arguments cannot be read. `KeepAlive` is answered.
- Permission denials now use the codes of esiur-dotnet: a denied `SetProperty` is
  `Exception`/`SetPropertyDenied` and a denied call `Management`/`InvokeDenied` (both were
  `AccessDenied`).
- **Delivery.** A property notification whose value is a tensor or a region is composed once and
  shared by every connection. A connection whose socket buffer passes the high mark stops queueing
  property notifications: the property becomes stale on that connection and is sent once, whole
  and current, when the buffer drains, so a slow subscriber costs bounded memory and never holds a
  wrong value. This holds for properties of every type. `EpConnectionMetrics` gains
  `conflatedNotifications`, `outstandingStateBytes` and `staleProperties`.
- **Journal.** A region of a historical property is a journal entry of the new kind
  `PropertyRegionModified` (2). `ResourceJournalBuffer` copies the tensors it retains and is bounded
  by bytes as well as by entries (`maximumBytesPerResource`, 64 MiB). `QueryResourceJournal` gains
  the argument `state`: the whole value of one property as of a revision. A relaying proxy
  forwards state queries to the origin as it forwards the others.
- **Stores.** A stored tensor is its composed TDU (`tensor.compose()`, `Tensor.parse(bytes)`). A
  store can implement `IRegionStore` (`isRegionStore`) to receive regions through `modifyRegion`.
- **Tooling.** `t.f16` and `t.tensor` join the descriptor helpers. `esiur generate typescript`
  types a tensor member `Tensor` and puts the declared element type and shape in its
  documentation comment. `tensor.toJSON()` and `Tensor.fromJSON(value, element)` read and write
  the JSON form shared with .NET (`{"dtype":"float32","shape":[2,3],"data":"<base64>"}`).
- **Casting.** The element type of a tensor is never converted. A list of numbers is accepted
  where a tensor is declared, as a rank-1 tensor, and a rank-1 tensor where a list of the same
  element type is declared. A client applies this before it sends, and a node to what it emits
  and returns.
- **Member indexes** are sent in the fewest bytes, `UInt8` up to 255 and `UInt16` above, which is
  what esiur-dotnet now reads and writes; a type can have 65,536 properties, functions and events
  each and at most 256 constants, and one with more is refused when its definition is built. The
  properties of a create request are a typed map with `UInt16` keys (it was an untyped map).

### Migration notes

- Upgrade a node and its clients together. A peer of this release and a 3.2 peer refuse each
  other at connection time with the version message above. esiur-dotnet, esiur-python and
  esiur-go speak version 2 from their matching releases; esiur-dart does not.
- The content of a list declared `t.f32` or `t.f64` has changed on the wire. Anything that keeps
  composed values outside a connection has to be read with the library that wrote it and written
  again.
- A store or a journal store of your own that keeps a reference to a value it is given has to
  copy a tensor: the application changes it in place afterwards.
- A journal reader that follows one property filters by kind `PropertyModified`, which selects
  whole values and regions. `PropertyRegionModified` is refused as a filter.
- Regenerate the interfaces of a node that declares tensors, so that the members are typed
  `Tensor`.
- A tensor property of a remote resource can be `undefined` while it is unloaded. Code that reads
  large tensors calls `loadTensor` or sets `maximumTensorSize` on the connection; the default
  loads nothing by itself.
- A tensor too large for a subscriber no longer makes the property stale on its connection: the
  subscriber receives a head.
- The ages of an attach and a reattach reply, and the ids of a reattach, are now sent as `UInt64`
  and `UInt32` whatever their value, as esiur-dotnet sends them.

## 3.2.0 (2026-11-10)

- **Host Esiur inside an HTTP pipeline** (`docs/http-hosting.md`). New `EpHttpHandler` serves a
  warehouse from an HTTP endpoint instead of a port of its own, for Plesk/cPanel (Passenger),
  reverse proxies, Express/Connect and Cloudflare Workers. One endpoint speaks WebSocket (`EP`
  subprotocol) and a new HTTP long-polling transport that needs nothing but request/response.
  Clients select it with an `http://`/`https://` endpoint (`HttpPollSocket`). Adapters:
  `fetch(Request)`, `nodeListener()`, `attachWebSocket(server)`, and the ready-made
  `EpHttpServer`. Connection admission moved into a shared `EpHost`, which `EpServer` now uses.
- **Breaking protocol change: TypeDef cache synchronization.** The `Warehouse` keeps remote
  definitions by domain and class name, and `EpConnection` validates them during connection
  establishment (also after an automatic reconnect, before resources are reattached) with the
  new `SyncTypeDefs` request (0xF). Cached definitions are updated in place, attached resources
  rebind by member name, and the connection starts with its type-id map built, saving a
  `TypeDefById` round trip per type. `TypeDefInfo.signature` (index 0x0A) is an id-independent
  hash of the definition. A TypeScript node answers `SyncTypeDefs` too. See
  `docs/typedef-sync.md`.
- Attaching without a contract attaches first and takes the definition from the connection's map
  by the type id in the attach reply, asking the node (`TypeDefById`) only on a miss, which is the
  order the .NET client always used. It used to ask for the definition through the resource
  (`TypeDefByResourceId`) before every attach, so a cache validated by `SyncTypeDefs` saved
  nothing and every attach of a service downloaded its definition again. Five service attaches
  over 80 ms round trips take 0.92 s instead of 1.37 s on a validated connection (10 requests
  instead of 15); a cold connection is unchanged. A node that does not serve the type by id is
  asked through the resource, and a TypeScript node reports type id 0 for a resource it relays
  (which has no type id of its own), so the client asks through the resource there too.
- Compiled stubs and templates bind by name: `EpResource` gains `_FunctionIndex`,
  `_PropertyIndex`, `_EventIndex`, `_PropertyValue` and the `_EmitEventByName` override point.
  Attaching with a template or stub class fetches the node's current definition (once per type
  per connection, in the same flight as the attach request) and keeps the template as
  `expectedTypeDef`; a member the node removed fails
  with `EpMemberUnavailableError` (function call, property get/set, event subscription).
- Connection establishment waits at most `EpConnection.typeDefSyncTimeoutMs` (15 s) for a node
  that predates `SyncTypeDefs`, then drops the cache and carries on.
- Add a dependency-free synchronous SHA-256 (`src/data/sha256.ts`) for the signature.

### Migration notes

- Use matching 3.2 runtimes on both ends to benefit from the cache; an older node ignores the
  request and the cache is dropped after the timeout.
- Attaching with a template (`attach(id, template)` or a stub class) now also asks for the node's
  definition once per type and connection. The request travels together with the attach request,
  so it adds no round trip, and it is skipped when the connection already holds the definition.

## 3.1.0

- Preserve complete TypeDef/member metadata and exact 64-bit identifiers.
- Decode resource-valued replies, notifications, and stream chunks in order;
  coalesce attachments and handle cyclic and concurrent resource/type graphs.
- Add resource journals, generation/revision cursors, history queries, and
  reconnect replay; restore active event subscriptions after reconnecting.
- Bound parser allocations, collection sizes, metadata depth, authentication
  handshakes, encrypted records, connections, and resource attachments.
- Yield during large notification bursts and fail pending work promptly when
  a WebSocket closes.
- Add opt-in connection diagnostics and EP endpoint normalization.
- Add .NET interoperability, browser, conformance, and parser fuzz tests.
- Update and audit the development toolchain; it is not included as runtime
  dependencies in the published package.

### Migration notes

- TypeDef identifiers (including `ITypeDef.id`, `TypeDefInfo.id`, and parent
  identifiers) are now `bigint`, not `number`. Use bigint literals/comparisons
  and convert IDs to strings when serializing application JSON. Do not convert
  arbitrary 64-bit IDs to JavaScript numbers.
- An EP endpoint without an explicit port now uses 51018. Specify a port or a
  WebSocket URI explicitly for deployments using a different endpoint.
- Parser and connection budgets are enabled by default. Configure the
  warehouse limits deliberately for workloads with larger payloads.
- The distributed package still targets ES2022 and Node.js 18+. Development
  and release checks use Node.js 22.12+ and the sibling `esiur-dotnet` checkout.

Run `npm ci`, `npm run check:release`, and `npm audit` before packaging.
The release checks build the .NET interop fixture; they do not publish either
NuGet or npm packages.
