# Session tokens in esiur-ts

The specification is `docs/session-token.md` in esiur-dotnet, including its sections "Decisions
made in the .NET implementation" and "Conformance vectors". esiur-ts follows it and those
decisions. This page records what is particular to TypeScript. It was written against esiur-dotnet
`8596381` (branch `claude/session-tokens-814a19`).

esiur-ts is a **client** of session tokens. A TypeScript node keeps no tokens: it answers `Token`
with `NotSupported` ("Session tokens are not supported."), with or without arguments, and does not
list feature 5 (`SessionToken`). A token store and responder in TypeScript were left out. They
would mean the store, its policy and the request's checks (decisions 5 to 22), which is not small.

## Using it

```ts
import {
  EpConnection,
  LocalStorageSessionTokenStorage,
  SessionTokenCredentialProvider,
  SessionTokenSignIn,
} from "esiur";

// The flow an application wants, in one object (docs/react.md):
const signIn = new SessionTokenSignIn({
  url: "ep://mail",
  storage: new LocalStorageSessionTokenStorage(),
  connectionOptions: { webSocketUri: "wss://mail.example.com/esiur" },
  lifetimeSeconds: 8 * 3600,
  label: navigator.userAgent.slice(0, 128),
  autoRenew: true,
});
await signIn.restore();                 // page load: a stored token, if any
await signIn.signIn("alice", password); // once: the password, then a token
await signIn.signOut();                 // Revoke, delete, close

// Or by hand:
const token = await passwordConnection.requestToken({ lifetimeSeconds: 28800, label: "Chrome" });
const provider = new SessionTokenCredentialProvider(token, { storage, autoRenew: true });
const connection = EpConnection.open(url, { autoReconnect: true, authenticationProvider: provider });
await connection.renewToken();
await connection.revokeToken();         // no id: this session's own token
```

| | |
|---|---|
| `deriveSessionTokenSecret`, `deriveSessionTokenVerifier`, `encodeSessionTokenId`, `decodeSessionTokenId`, `proveSessionTokenSecret` | the derivations, pinned to the .NET vectors |
| `SessionToken` | id, secret, expiry, and `received` (when the client got it) |
| `SessionTokenCredentialProvider` | `token-sha3-v1` for an initiator, on `PasswordAuthenticationHandler` |
| `SessionTokenStorage`, `LocalStorageSessionTokenStorage`, `MemorySessionTokenStorage` | where a token is kept |
| `EpConnection.requestToken`, `renewToken`, `revokeToken`, `useSessionToken` | the `Token` request |
| `SessionTokenSignIn`, `useSignIn` (`esiur/react`) | the application flow |

## Decisions particular to esiur-ts

1. **The handshake.** `PasswordAuthenticationProvider` has the three hooks .NET added (decision 27):
   `supportsMode`, `proveCredential` and `credentialsAreCopies`. The handler's `protocol` is its
   provider's `defaultName`, and its `dispose()` overwrites the credential copies. The connection
   calls `dispose()` when the handshake succeeds or fails. The handler takes an optional fixed
   nonce, which only the conformance test uses.
2. **The identity a token connection names** is the id of the token its provider holds when the
   handshake starts. The `identity` option is ignored for it. Passing a
   `SessionTokenCredentialProvider` as `authenticationProvider` also sets the protocol to
   `token-sha3-v1` and the mode to `InitializerIdentity`, unless a mode is given (any other mode
   fails the handshake, decision 3).
3. **No credential to offer** (a provider without a token or password) fails the open with
   `AccessDenied`, "Authentication initialization failed.", and does not retry (decision 24). This
   applies to password providers too. Before, the message was "Authentication failed.".
4. **A refused token login** (wrong secret, unknown, expired, renewed or revoked id, or a refused
   `Login`) is reported locally by the initiator as `AccessDenied` "Authentication failed.", the same
   as a wrong password. .NET reports "Connection closed before session establishment completed."
   for the same case. Then:
   * With a provider that has a storage, the storage is read once more. If it holds a different
     token (another tab renewed it, or signed in again), that token is tried at once, still in
     `connecting` or `offline`, without passing through `authFailed`. If that fails too, or there
     is no other token, the token is deleted from the storage and the provider, and the
     connection ends in `authFailed` and stops retrying. The storage is cleared only if it still
     holds the token that failed, so a newer token another tab stored meanwhile survives.
   * Without a storage, the connection ends in `authFailed` and the provider keeps the token, as
     in .NET (decision 25).
5. **Renew** gives the new token to the connection's provider and saves it in the provider's
   storage before `renewToken()` resolves (decision 23). Renew sends `[1, Null]`, as .NET does.
6. **Revoke of the session's own token** (no id, or its id, on a session opened with it) clears
   the provider's token, deletes it from storage and closes the connection on the client side
   (state `closed`). It does not wait for the node's close 100 ms later (decision 21), so signing
   out never looks like a failed login. Revoking the provider's token by id from a password
   session clears the provider and the storage but leaves that session open.
7. **Automatic renewal** is an option of the provider (`autoRenew`, off by default). It runs only
   on a session opened with the token, while it is `ready`, once four fifths of the lifetime have
   passed. The lifetime is counted from `received`, the client's clock at issue or renewal, to
   `expiry`, because the node sends no issue time. A renewal that fails leaves the token as it is.
   Waits longer than `setTimeout` allows are taken in steps.
8. **Validation.** `requestToken` throws a `RangeError` at once for a lifetime that is not a
   positive number or a label over 128 UTF-16 code units, and sends nothing (as .NET throws).
   Fractional seconds are rounded up, and the lifetime is capped at 2³²−1. The lifetime goes out
   as a width wrapper (`u32`), which the composer narrows, so 28800 is a `UInt16` as in the
   vector. The action goes out as a `UInt8`.
9. **Secrets.** `SessionToken` keeps the secret in a private field. `console.log`,
   `JSON.stringify` and `toString()` show only the id and the expiry. `copySecret()` gives a copy.
   The storage form (`serializeSessionToken`) is the only one that holds the secret: `{ id, secret
   (base64), expiry, received }` as JSON under `esiur.sessionToken`. The library logs nothing about
   tokens. `requestToken` and `renewToken` copy the session key, derive, and overwrite the copy
   and the derived secret. The session key is not public: `EpConnection.authenticationSessionKey`
   was removed in 4.0.
10. **Storage** methods may answer at once or with a promise, so an IndexedDB or encrypted store
    fits the same interface.
11. **`useSessionToken(provider)`** switches the credentials of a connection opened with a password
    to a token, for its next handshake. The session stays as it is. The connection keeps no
    reference to the password provider. `SessionTokenSignIn` uses it, and its password provider
    hands out copies and overwrites its own bytes once the token is issued. A password given as a
    JavaScript string cannot be overwritten; give a `Uint8Array` to control that.
12. **`SessionTokenSignIn.signIn`** opens the password connection without automatic reconnection,
    so an unreachable node fails the sign-in at once. It turns reconnection on once the token is
    in place. A node without feature 5 fails the sign-in with `NotSupported` and closes the
    connection: the helper never keeps a password for reconnects.

## Tests

* `test/conformance/session-token-fixtures.test.ts`: the token sections of the shared fixture
  (`tensor-v1.json`): the derivations, the fixed-nonce handshake on both sides, the requests a client
  composes and the replies.
* `test/security/session-token-derivation.test.ts` and `session-token-handshake.test.ts`: what is no
  id, secret or key, and the handshakes that fail.
* `test/protocol/session-token-client.test.ts`: the `Token` packets and replies of the vectors
  byte for byte, and token logins, reconnects and the storage re-read against a TypeScript node
  that accepts `token-sha3-v1` logins in the test.
* `test/protocol/session-token-signin.test.ts`: `SessionTokenSignIn` and `useSignIn`.
* `interop/session-token.test.ts`: against the C# node.
