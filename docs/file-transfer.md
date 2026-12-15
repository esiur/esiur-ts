# Files as arguments and return values in esiur-ts

The specification is `docs/file-transfer.md` in esiur-dotnet, whose eight decisions the owner
accepted on 2026-12-14. Its API names are suggestions; this page records what esiur-ts chose and
why. **No wire change**: a file is a rank-1 `UInt8` tensor moved by a lease
(`docs/tensor-arguments.md`). How to use it from React is in `docs/react.md`, "Files: upload and
download".

## What worked before any change

Checked against a .NET node (`interop/file-transfer.test.ts`, `interop/FileLeaseProbe.cs` at `sys/file`) with the
library as it was:

* A 50 MiB `Uint8Array`, `UInt8` tensor or plain number array given where the node declares a
  `TensorLease<byte>` parameter goes out as a `UInt8` tensor head and arrives intact. The
  declaration is `Tensor<UInt8>` in the type definition, and casting rule 2 makes a typed array
  or a number array the rank-1 tensor of the declared element; a `Uint8Array` is wrapped, not
  copied. It is never a list.
* One byte over `[MaximumBytes]` is refused with `ParserLimitExceeded` before any region is
  served, and the function does not run.
* A caller that gives up half way (an aborted `signal`) ends its leases and sends `LeaseEnded`;
  the node's next read fails with `TransferFailed`, and no lease is left on either side.
* A 50 MiB leased result is read whole and in part with `invokeLeased`.

What was missing is decisions 3 and 6: an owned lease could only serve a tensor in memory, so a
browser had to read the whole `File` first, and nothing copied a lease to a `Blob`.

## API

| | |
|---|---|
| `TensorSource`, `TensorSource.fromBlob(blob)` | a tensor whose elements are read on demand (decision 3) |
| a `Blob` or `File` where a `UInt8` tensor is declared | becomes `TensorSource.fromBlob` of it |
| `EpCallOptions.onLeaseProgress(sent, total)` | progress of a call's leased arguments |
| `EpResource.callWith(name, args, options)` | a call by name with call options |
| `TensorLease.toBlob({ type, onProgress, signal, release })` | a lease as a `Blob` (decision 6) |
| `TensorLease.toStream({ release })` | a lease as a `ReadableStream<Uint8Array>` |
| `streamToBlob(stream, { type, onProgress, signal, totalBytes })` | a stream of byte chunks as a `Blob` |

## Decisions particular to esiur-ts

1. **A source is a type of its own, not a lazy `Tensor`.** The draft's `Tensor.fromBlob`, a tensor
   whose `data` throws, would put a tensor that cannot be read into every place that takes one
   (casting, codecs, regions, `copyRegion`, properties). `TensorSource` is a separate abstract
   class: an element type, a shape and an async `read(offset, size)`. `BlobTensorSource` is the
   one this library makes; an application can subclass it for another store (IndexedDB, a
   decrypting reader). Anything that reads `data` never sees one.
2. **One path for every owned lease.** `registerOwnedLeases` takes a source beside a tensor and a
   handle. The guard, the pending bound, the region checks and the reply are the same code; only
   where the region comes from differs: `copyRegion` for a tensor, `await source.read` for a
   source. A source is read once the guard admits the read, never before, so a waiting read holds
   no bytes. While a source read runs, the read is in flight (the lease is not idle) but no longer
   counted against `maximumPendingLeaseReads`; the holder's read window bounds how many run at once.
3. **Always a head**, whatever the size, because composing a message cannot wait for a read. A
   source of no elements (an empty `Blob`) has no head and is sent as an empty inline tensor.
4. **Snapshot and accounting** (decision 4). A source is never copied, whatever `leaseCopies` says;
   a `Blob` cannot change. It counts 0 bytes against `maximumLeasedBytes` and the process bound,
   and, as a result lease, one against `maximumLeases`. An argument source is not counted against
   `maximumLeases`, as an argument tensor is not.
5. **A read that fails** (the `Blob` was revoked, a custom source threw) is answered Management
   `TransferFailed` with `Lease N could not be read at its source.` (the .NET words), and the lease ends with `LeaseEnded` and code
   `TransferFailed`. The source's own error is not sent: it may name a path. A read that gives a
   tensor of the wrong element or shape fails the same way.
6. **Where a head is not valid** (an event argument, a stream item, a list item or map value, a
   property write, a field two records deep) a source is refused before anything is sent, as a
   tensor above the limits is: the codec throws the parser-limit error, so an event is skipped for
   that connection (`onEventRefused`), a stream ends with `ParserLimitExceeded`, a call or a write
   fails locally. The message says why: ``TensorSource<UInt8>[10] is read on demand and is sent
   only as a call argument or a result, ...``. A raw `Blob` that no declaration turned into a
   source is refused with a `TypeError` instead of being composed as an empty record.
7. **A `Blob` converts only where a tensor is declared** whose element is `UInt8` (casting, as a
   typed array does), at an argument and a return value. A node function that returns a `Blob`
   where `Tensor<UInt8>` is declared serves it as a result lease.
8. **A source returned to its owner** (a handle sent back on its own connection) is read whole from
   the source where the parameter declares a tensor, a load admitted against `maximumArgumentLoad`
   with the others, as .NET does (its decision 10). Where the parameter declares a lease, the
   function gets the source itself, as it gets its own tensor; .NET gives a `TensorLease` with no
   lease over it. Before this, a `Tensor<UInt8>` parameter received the `TensorSource` object.
9. **Progress is per call**, an option of the call, not of the connection, so two uploads at once
   report separately. It counts the bytes up to the highest offset served of each lease, in
   row-major order, added over the call's leased arguments, and reports after each reply is
   queued. It never goes back when a region is read twice, and a holder that reads the end first
   reaches the total at once. It is not called when every argument went inline.
10. **Node file source: none in the library.** In Node, `TensorSource.fromBlob(await
    fs.openAsBlob(path))` serves a file from disk, and the test measures it: a 50 MiB upload raised
    `arrayBuffers` by 8 MiB at the peak. A `fromFile` would only wrap that line and would pull
    `node:fs` into a library that is also a browser bundle.
11. **`toBlob`** plans chunks with the connection's `chunkBytes`, keeps `leaseReadWindow` reads of
    its own in flight (they share the connection's window with every other load), and puts each
    chunk in a `Blob` part as soon as the ones before it are in place, so out-of-order replies wait
    and the whole is never one buffer. Progress is reported in order. It releases the lease when it
    ends, whatever the end, unless `release: false`. An aborted `signal` fails it with Management
    `Cancelled`. A handle already loaded is copied from the loaded tensor without reading. A ragged
    lease is refused: its offsets are not bytes of a file.
12. **`toStream`** is pull-driven (`highWaterMark` 0): nothing is read until the consumer reads,
    and at most `leaseReadWindow` chunks are read ahead, so a slow consumer holds a few chunks,
    never the file. Cancelling it aborts the reads in flight and releases the lease.
13. **`streamToBlob`** takes any async iterable of byte items (`Uint8Array`, `ArrayBuffer`, a
    `UInt8` tensor, a number array), so a pull stream is pulled one item at a time. An abort
    terminates the stream at the node.
14. **`callWith(name, args, options)`** was added to `EpResource` because a proxy's function call
    has no place for call options, and an upload needs `signal` and `onLeaseProgress`.
15. **A parameter's `maximumBytes` holds for every argument**, not only a head. A tensor under the
    allocation limit travels inline, so a parameter declared at most 1 KiB received up to 4 MiB
    from a peer that did not lease it: the same gap .NET closed (its decision 11). The node checks
    the bound arguments before the function runs and answers Management `ParserLimitExceeded` in
    the head check's words, for an inline tensor and for a tensor or source of its own returned to
    it. Node-side only; the wire is unchanged.

## Measured

Node 22, Windows 11, loopback to the .NET interop node, one run each, 50 MiB:

| | Time | Throughput | Peak memory |
|---|---|---|---|
| `Uint8Array` upload (in memory) | 0.64–0.75 s | 67–79 MiB/s | |
| file-backed `Blob` upload (`fs.openAsBlob`) | 0.97 s | 52 MiB/s | +8.0 MiB `arrayBuffers`, +8.2 MiB RSS |
| leased result `load()` | 0.15–0.17 s | 290–340 MiB/s | |
| leased result `toBlob()` | 0.50 s (machine under load) | 100 MiB/s | |
| a small call during two uploads | 22–44 ms | | |

Uploads are slower than downloads because the .NET node in the test reads one region at a time
(`GetRegion` in a loop), while a TypeScript load keeps four in flight.

Against the .NET node of its document (`FileProbe` at `sys/files`, esiur-dotnet `9cb8b83`), 50 MiB,
two runs of the whole interop suite with its 14 files in parallel, so lower than one transfer alone
(the same in-memory upload above ran at 13–24 MiB/s in those runs):

| | Time | Throughput | Peak memory held |
|---|---|---|---|
| `Upload` from a file-backed `Blob` (node writes with `CopyToAsync`) | 1.1–2.7 s | 18–44 MiB/s | +10–11 MiB `arrayBuffers` |
| `Download` loaded whole by a plain call | 0.7–0.9 s | 54–72 MiB/s | the file |
| `Download` leased, into a `Blob` (`toBlob`) | 0.35–0.44 s | 115–141 MiB/s | the `Blob`, which Node keeps in memory |
| `DownloadStream` pulled, 256 KiB items | 1.1–2.8 s | 18–44 MiB/s | under 4 MiB |
| small calls during an upload and a download at once | 28–142 ms | | |

Memory is sampled after a forced collection every 20 ms, so it is what was held, not garbage
waiting. A pull stream asks for one item at a time, a round trip each, so it is slower here than
a lease read four regions ahead; .NET measured 142 MiB/s for it between two .NET peers.

## Interop with the .NET node

`interop/file-transfer.test.ts`, "TS client ↔ C# FileProbe (sys/files)", checks what that
document says to expect: `Upload` answers `sha256:length` and `Exists` is then true; `SmallUpload`
of 1025 bytes is refused `ParserLimitExceeded` inline and leased, before the function runs, with
`LastError` unchanged; `Download(50 MiB)` whole, the region `[250, 3)` as `250, 0, 1`, into a
`Blob`; `Download(0)` an empty tensor, inline; `DownloadStream(1 MiB + 5)` as four items of 262144
and one of 5; a file lease given back to `Upload`, read at its source; an upload and a download
at once with small calls answered meanwhile; an upload given up half way (`LastError`
`TransferFailed`, no file) and one whose connection is lost half way (no file); a download whose
connection is lost half way, after which the node has closed the file (a writer can open it
again). The node's lease tables of the caller's connection are read through `sys/file`'s
`Leases()` and are `0:0` after each.

Where the two libraries differ, none of it on the wire:

* A source returned to its owner where the parameter is a lease: TypeScript gives the source
  itself, .NET a `TensorLease` with no lease over it (decision 8).
* A source where a head is not valid: TypeScript refuses it on the sending side before anything
  is sent and holds nothing to close (a `Blob` has no handle); .NET leaves the source to its
  finaliser there.
* Not checked: an encrypted connection. An encrypted password session between this client and
  the .NET node fails in the handshake, before any call: the client reports "Protocol version
  mismatch ... the remote peer speaks version 1", having parsed a record as a plaintext
  `Initialize`. No interop test covered encryption before; the test is skipped until that is
  resolved.

## Tests

* `test/protocol/tensor-source.test.ts`: the source's region arithmetic; uploads from a `Blob`,
  small, empty, above the maximum, failing, read out of order and twice, two at once; abort before
  sending, before any read, half way and after the reply, each leaving both lease tables empty;
  results served from a `Blob`; refusals where a head is not valid; `toBlob`, `toStream` and
  `streamToBlob` against a TypeScript node.
* `test/protocol/lease-transfers.test.ts`: `toBlob` ordering with replies arriving backwards, the
  window, failure, abort and release; `toStream` backpressure and cancel; `streamToBlob`.
* `interop/file-transfer.test.ts`: the above against the .NET node.
