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
`offline` it stays `offline` until the connection is back.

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
