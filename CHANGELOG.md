# Release notes

## Unreleased (the release after 3.2)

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

## Unreleased (3.2.0)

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
