# Connection state and reconnecting

A client `EpConnection` says where it is in `state`, and raises an event on every change, so an
application can show "connecting", "offline" or "signed out" and re-sync after a reconnect without
guessing from transport events. No wire change.

## States

| `state` | Meaning |
| --- | --- |
| `idle` | Made, never opened. |
| `connecting` | Opening the transport and authenticating: the first open, or a manual `reconnect()` from `closed` or `authFailed`. |
| `ready` | Authenticated. After a reconnect, also every attached resource restored. |
| `offline` | The transport was lost and the connection is retrying automatically; an attempt may be in progress. Calls fail while offline. |
| `closed` | Closed by `close()`, lost without `autoReconnect`, or out of attempts (`maximumAttempts`). |
| `authFailed` | The peer refused the credentials or the session. No retry follows. |

`authFailed` covers wrong credentials, a missing authentication provider, and a node whose
authentication provider refuses the session in `Login` (esiur-dotnet answers that with
`ErrorTerminate` "Authentication error.", as for a wrong password). The error is an
`AsyncException` with code `AccessDenied`. A handshake that runs out of
`authenticationTimeoutMs` is not a refusal: it is retried like a lost connection.

`onConnect` (from `NetworkConnection`) fires when the transport opens, **before** authentication;
use `onReady` or `state === "ready"` to know the session can be used.

## Members

| Member | |
| --- | --- |
| `state` | The current state. |
| `lastError` | Why the connection last failed or left `ready`; cleared when it is ready again. |
| `reconnectCount` | Reconnects that completed since the connection was made: re-sync when it grows. |
| `reconnectAttempt` | Failed attempts since the connection was lost; 0 while ready. |
| `onStateChange` | Every change: `{ state, previous, error, attempt, nextAttemptAt, reconnectCount }`. While `offline` it is raised again for each scheduled attempt. |
| `onReady` | Each time the connection becomes ready: after the first open and after every reconnect. |
| `onReconnected` | A reconnect completed; carries `lastReconnectMetrics`. |
| `onReconnectFailed` | An attempt failed: `{ error, attempt, nextDelay }`, `nextDelay` undefined when none follows. |
| `untilReady()` | A promise of the connection once it is ready; rejects when it is `closed` or `authFailed` first. |
| `EpConnection.open(url, warehouse?, options?)` | Makes the connection and starts opening it, returning at once. With `autoReconnect` a first open that fails is retried. |

`EpConnection.connect(...)` keeps its contract: it resolves with a ready connection or rejects, and
a connection whose first open failed never retries.

A manual `reconnect()` is reflected too: from `closed` or `authFailed` the state goes
`connecting`, then `ready` (counted in `reconnectCount`) or back to where a failure leads; from
`offline` it stays `offline` until the connection is back. From `ready` it replaces the session:
the old transport is closed and its pending requests fail, with the state `connecting`, before the
new one is opened. During the first open it waits for that open instead of starting another.

## Keep-alive

A connection can die without closing: the laptop slept, Wi-Fi roamed, a NAT dropped the mapping,
the node was suspended. The transport then still looks open, and nothing arrives any more. A client
finds this out by asking: it sends `KeepAlive` (`protocol-compatibility.md`) every
`keepAliveInterval` and takes the connection for lost when **nothing at all** arrives for
`keepAliveTime` after that.

| Option and property | Default | |
| --- | --- | --- |
| `keepAliveInterval` | 30,000 ms | From an answer to the next request. 0 turns keep-alive off, from the next session on. |
| `keepAliveTime` | 30,000 ms | The silence after a request that counts as a lost connection. |

`KeepAliveInterval` and `KeepAliveTime` are accepted as options too. All are in milliseconds, as
every time in this library; .NET's are in seconds.

It is **on by default**, because without it a dead connection is indistinguishable from a quiet
one, and an application learns of it from its users. The cost is one small request and answer per
interval. With the defaults a dead connection is found within about a minute.

- It is a lost connection like any other: pending requests fail with `HostNotReachable`, leases and
  streams end, `lastError` says that nothing came from the node, and automatic reconnect follows.
- It runs on the client, from the end of the handshake: also while a reconnect restores its
  resources, which would otherwise wait for a node that died meanwhile. Before that,
  `authenticationTimeoutMs` covers the handshake, including a transport that never opens.
- Only a node that lists the `KeepAlive` feature is asked. Every current library does.
- Everything received counts, not only the answer, and so does the transport writing out data that
  was queued: a long transfer in either direction does not end the connection.
- A deadline that fires more than 2 s late (the machine slept, or the browser throttled a hidden
  page) says nothing about the node, whose answer may be waiting behind the timer. The node is asked
  once more. In a page hidden for long, where browsers run timers once a minute, a dead connection
  can take a few minutes to be found.
- In a browser the node is also asked at once when the page becomes visible or the network returns
  (`online`), so after waking a dead connection is found within `keepAliveTime`.
- Its timers do not keep a Node process running.

**`keepAliveTime` must be longer than the node can be silent while it is well.** A .NET node runs a
synchronous function on the thread that reads the connection, and a Node.js one blocks altogether,
so neither answers a keep-alive until such a function returns. Raise it, or make the function
asynchronous, if one can take 30 s. This is why the default is 30 s and not shorter; a .NET client
has the same default.

## Closing

`close()`, `reconnect()` and a missed keep-alive end the session at once: requests fail, the state
changes and `onClose` is raised before the call returns. They do not wait for the transport, which
reports the end of a close only when the peer answers it or it gives up (Chrome 156 raises `close`
for a dead peer 60 s later). Whatever the abandoned transport still delivers or raises is ignored.
`close()` is the only one that turns automatic reconnect off.

A custom `ISocket` may have `terminate()`, to drop a connection whose peer is gone without waiting
for it; without it `close()` is used.

## Reconnecting

With `autoReconnect: true`, a lost connection is retried with exponential backoff, jitter and a cap:

```ts
EpConnection.open("wss://mail.example.com/esiur", {
  autoReconnect: true,
  reconnectBackoff: {
    initialDelay: 1000, // before the first attempt
    maximumDelay: 30_000, // the cap
    multiplier: 2, // per failed attempt
    jitter: 0.5, // a delay d becomes a random value from d * (1 - jitter) to d
    maximumAttempts: Infinity, // then closed
  },
});
```

Those are the defaults. The delay before attempt `n` (0 for the first after the loss) is
`min(maximumDelay, initialDelay * multiplier^n)`, less up to `jitter` of it.

The fixed interval used before (5 s by default) is still available: `reconnectBackoff: false` uses
`reconnectInterval`, and giving `reconnectInterval` (or .NET's `ReconnectInterval`) without
`reconnectBackoff` keeps that behaviour, as before this change.

## Restoring

After a reconnect the client reattaches every resource the application still holds, and the node
answers each with what changed meanwhile. The state becomes `ready` when all of them are done.

- **Up to 64 requests wait for their answer at once**, or `resourceAttachments.maximumPendingAttachmentsPerConnection`
  if that is lower. A round trip is therefore paid once per 64 resources and not once per resource.
- **One that fails costs itself and not the others.** It counts in `lastReconnectMetrics.failedResources`,
  the connection becomes `ready` without it, and the next reconnect asks for it again. The exception is
  one whose state holds a record that breaks its rules (`tensor-quantized.md`).
- **A node with a lower limit** answers some with `AttachmentLimitExceeded`. Those are asked for
  again, one at a time, once the others are answered.
- **A reference to a resource that is being restored is the proxy the application holds**, also when
  the node was restarted and gives every resource another id. A value that refers to an id waits
  until the ids of all of them are known, and so do notifications and an attach the application asks
  for meanwhile.

Nothing of this changes the wire: it is `ReattachResource`, or `AttachResource` for a node without
the `Reattach` feature, as before.
