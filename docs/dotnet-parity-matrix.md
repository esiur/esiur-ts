# esiur-dotnet / esiur-ts parity matrix

This matrix is the implementation checklist for Esiur 3.1. A row is only
`Complete` when behavior is covered by a TypeScript test and, for wire-visible
behavior, a reciprocal dotnet fixture or interoperability test.

The rows from "Protocol version" on belong to the release after 3.2, which is
designed in [`tensor-type.md`](./tensor-type.md).

| Surface | Status | Evidence / remaining work |
| --- | --- | --- |
| Primitive and dynamic TDU wire values | Complete | `wire-golden`, `decode-roundtrip`, and dotnet interop tests. |
| Gvwie typed integer arrays | Complete | All signed/unsigned widths plus decoded-count and allocation guards. |
| TRU primitives, composites, and local references | Complete | Golden vectors, nullable/composite tests, depth limit. |
| Remote TypeDef references | Complete | Shared fetches, placeholder cycles, wait graph, malformed cleanup tests. |
| TypeDef top-level metadata | Complete | Canonical indexed fixture produced/consumed by both runtimes. |
| TypeDef 64-bit identifiers | Complete | TypeScript uses `bigint`; fixture test covers values beyond `Number.MAX_SAFE_INTEGER`. |
| TypeDef member metadata | Complete | Reciprocal fixtures cover function/property/event/constant annotations, argument metadata, control flags, and related-member links. |
| Parser packet/depth budgets | Complete | Matches dotnet defaults: 8 MiB and depth 64. |
| Parser allocation/collection budgets | Complete | Matches dotnet defaults: 4 MiB and 65,536 items; sync/async and compressed arrays covered. |
| Resource-reference encoding/decoding | Complete | Local/remote references and homogeneous resource lists compose in both directions; async packet decoding attaches references through the active connection; cyclic graphs and reciprocal dotnet↔TypeScript Query/invocation tests are covered. |
| Attach/detach/reattach | Complete | Canonical proxy reuse, duplicate attach coalescing, same-chain and cross-chain cycle detection, failure cleanup, explicit detach, and reconnect restoration are covered. |
| Property/event cursors and journal replay | Complete | Generation/revision cursor, query, replay, and reconnect tests. |
| Event subscribe/unsubscribe | Complete | Ref-counted subscription and reconnect resubscription tests. |
| Streaming invocation lifecycle | Complete | Stream start/chunk/pull/halt/resume/terminate/completion tests, including ordered resolver-aware resource chunks. |
| Authentication and encryption | Complete for implemented providers | Anonymous/password and AES transport suites pass; stalled handshakes and oversized encrypted records are bounded. Provider-by-provider fixture expansion remains release work. |
| Connection/resource admission limits | Complete | Global/per-IP connection and attempt windows, pending/attached resource budgets, duplicate rejection, and release-on-close are covered. |
| HTTP/WebSocket parser limits | Complete for applicable surface | Upgrade headers, header count, WebSocket payloads, EP packets, encryption records, and decoded allocations are bounded. TypeScript does not host dotnet's form/multipart HTTP application stack. |
| Failure/cancellation cleanup | Complete | Request, resource, TypeDef, stream, notification, and decode queues settle or clear on failure/disconnect; replay and public-call ordering are covered. |
| Protocol version | Complete | Both set the `Version` header to 2, read its absence as 1 and refuse another version with the same message; `protocol-version` tests in both libraries. Every process-level interop test passes the check. |
| Tensor descriptor and value | Complete | `tensor-v1.json` (1010 entries) is produced by esiur-ts and checked in both directions by `TensorConformanceFixtureTests`: every element type including `Float16`, `BFloat16` (`tensor-bfloat16.md`) and the two FP8 types (`tensor-quantized.md`), ranks 0 to 8, free sizes and free rank, special float values, rejections, and the allocation limit from the shape. `interop/tensor.test.ts` moves tensors to and from a C# node. |
| Packed `Float32`/`Float64` lists | Complete | Fixture vectors (regenerated), `float-lists` tests, and the interop test in both directions. A TypeScript `number[]` writes one quiet NaN; a payload needs a tensor. |
| Tensors inside other values | Complete | Fixture vectors for lists of tensors, record fields, tuple items and map values, with `TypeOfTarget` only for a fixed, equal descriptor. |
| Shape validation at member boundaries | Complete | Property, argument, return value and event, on the sending and the receiving side, with the same message; `tensor-boundaries` tests and the interop refusal test. |
| Casting between lists and tensors | Complete | `tensor-cast` tests and the interop test against a C# node that declares the other form. Inside containers esiur-ts casts every item; .NET casts list items and record fields only. |
| Tensor JSON form | Complete | Fixture sections `json`, `jsonNested`, `jsonReads` and `jsonRejects`, read and written by both. |
| Region updates (`PropertyRegionModified`) | Complete | Fixture sections `regions`, `regionRejects` and `notifications` (same bytes from both); `tensor-regions` tests; interop tests for a region from a C# node and for the base check with recovery by reattach. |
| Shared packet and slow subscribers | Complete for applicable surface | Same rule, not wire-visible. .NET counts its own outstanding state bytes; esiur-ts uses the socket's `bufferedAmount`, polls every 50 ms while a property is stale, and has no per-notification `GetProperty` check and no log. Covered by each library's own tests, not by an interop test. |
| Region journaling and state queries | Complete | Fixture sections `journalReplies`, `journalScripts` and `journalRejects`; `journal-regions` tests; `interop/tensor-journal.test.ts` in both directions. A journal query through a relay is forwarded by esiur-ts and answered from an empty local journal by esiur-dotnet, as before. |
| Tensors beyond one packet (heads, `GetPropertyRegion`) | Complete | Fixture sections `heads`, `headRejects`, `chunkPlans` and `regionReads`; `tensor-large` tests; `interop/tensor-large.test.ts` in both directions: head on attach, a region of an unloaded tensor, and a chunked load while the node writes. esiur-ts still makes a property stale when its value passes the peer's item or depth limits. |
| Region writes (`SetPropertyRegion`) | Complete | Fixture section `regionWrites`; `tensor-large` tests; interop in both directions: a write seen by two clients, a conditional write refused with `RevisionConflict` and retried, a refusal for a property that is not region-writable. Options objects in esiur-ts where .NET has parameters. |
| Regions on reattach | Complete | Fixture sections `regionLogs` and `reattach`; `tensor-large` tests; the interop test of a reattach that brings one box after a dropped transport. esiur-ts starts the loads of wanted heads again after a reconnect. |
| Leased arguments and results (`tensor-arguments.md`) | Complete | Fixture sections `leasedCalls`, `leasedReplies`, `leaseChoices` and `leaseRejects` (refusal texts word for word); `tensor-calls` and `tensor-leases` tests. `interop/tensor-calls.test.ts` against a C# node: an 8 MiB argument and a 16 MiB result at the default limits, a `TensorLease` parameter reading one region, a result handle returned to the C# node with no read, a declared maximum refused before any read; the C# client of `interop/LeaseClient.cs` leases to an esiur-ts node in the other direction. Both relay leases (forwarding leases, upstream errors passed down). The handle API is `invokeLeased`/`staticCallLeased` and `EpCallOptions.leased` where .NET has `InvokeLeased`/`StaticCallLeased` and `EpCallOptions.Leased`; esiur-ts also releases a collected handle through `FinalizationRegistry`. Only .NET serves `ProcedureCall`. |
| `GetLeaseRegion` (0x7) and `LeaseEnded` (0xC) | Complete | Fixture sections `leaseReads` and `leaseScripts`; answered at the connection level, before any warehouse lookup, behind the sender guard (`bufferedAmount` here, `PendingSendBytes` in .NET). `LeaseNotFound` (48) and `TransferFailed` (49) in both `ExceptionCode`s. Covered by `lease-scripts` tests here and `LeaseScriptIntegrationTests` and `LeaseWireIntegrationTests` in .NET, and by every interop load above. |
| `Float8E4M3` and `Float8E5M2` tensor elements (`tensor-quantized.md`) | Complete | TRU `0x1A` and `0x1B`, one byte, tensor-only by the shared `isTensorOnly` set (`TruIdentifier.IsTensorOnly` in .NET). Every per-element fixture entry, the FP8 `jsonNested` vectors, `rejects` and `jsonRejects`, and the `float8Narrowing` section: the narrowing helpers (`float8E4M3FromNumber`, `float8E5M2FromNumber`, with `saturate`) against .NET's `FromDouble`, and the Casting rule 2 entry on both sides. esiur-ts skips the `signVisible` NaN entries, since a JavaScript `NaN` carries no sign, and widens E5M2 by its fields where .NET goes through `Float16`. `interop/tensor.test.ts` reads FP8 tensor properties from a C# node. |
| Well-known `Esiur.QuantizedTensor` record (`tensor-quantized.md`) | Complete | Fixture sections `wellKnown` (the fixed `TypeDefInfo`, its signature and the references), `quantized`, `quantizedAccepts` and `quantizedRejects` (messages word for word), and the two `quantized-*-leased` entries of `leasedCalls` and `leasedReplies`. Both hold the fixed `TypeDefInfo` as the bytes of the fixture, write `LocalType64`, never fetch, cache or sync an id in the reserved range and refuse it in `RemoteType64`. `validate()` runs at the member boundary on send and on receipt as `Validate()` does in .NET; `fromLeased` where .NET has `FromLeased(LeasedRecord)`. `interop/tensor.test.ts` against a C# node (a record property, E4M3 and E5M2 records negated and doubled, per-channel `Int8` leased in both positions, the handle API with `fromLeased`, a refused record on both sides), and the C# client of `interop/QuantizedClient.cs` against an esiur-ts node. .NET's stores refuse a resource with a record property; esiur-ts has no such store. |
| Oversized events refused on the sender | Complete for applicable surface | An event argument the peer's limits refuse skips that connection only, with `onEventRefused` and the `refusedEvents` metric here and `OnEventRefused` and `EpConnectionMetrics.RefusedEvents` in .NET; the other subscribers receive it and nothing is thrown into the emitter. Covered for live and replayed historical events by each library's own tests, not by an interop test. |
| Compatibility contract (features header, unknown codes) | Complete | `protocol-compatibility.md`. The features header is the same bytes; unknown reply codes, undecodable notification values and short requests are handled by the same rules, with `compatibility` tests here and `ProtocolCompatibilityIntegrationTests` in .NET. Neither library sends `KeepAlive`; both answer it. |
| Stored tensor form and region stores | Complete for applicable surface | `Tensor.compose`/`Tensor.parse` on the fixture's `hex`, and `IRegionStore` with `region-store` tests. esiur-ts has `MemoryStore` alone; the `EntityStore` and `MongoDBStore` mappings are .NET only. A relayed modification reaches the proxy's store in esiur-ts and no store in esiur-dotnet. |
| 16-bit member indexes | Complete | Narrowing unsigned index wherever one is sent, `UInt16` keys in a create request, the 65,536-member and 256-constant limits; fixture packets `wide-index-*` and `wide-index` tests. |
| Generated code for tensors | Complete for applicable surface | .NET proxies carry `Tensor<T>` and `[TensorShape]`. `esiur generate typescript` emits interfaces, so a member is typed `Tensor` with the declared type in its documentation comment. Rectangular arrays are a .NET mapping with no TypeScript counterpart. |

## Merge gate

Every parity change must pass:

1. Type checking and lint
2. the complete TypeScript unit/conformance/fuzz suite
3. reciprocal dotnet conformance fixtures
4. the TypeScript↔dotnet process-level transport suite
5. the distributable package build

Run the complete release gate with `npm run check:release`, or only the
reciprocal transport suite with `npm run test:interop`.

The canonical contract and required cycle/failure scenarios are defined in
[`typedef-parity.md`](./typedef-parity.md).
