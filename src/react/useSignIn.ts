import { useSyncExternalStore } from "react";
import type { SessionTokenSignIn, SignInSnapshot } from "esiur";

/**
 * Renders a {@link SessionTokenSignIn}: `signedOut`, `restoring`, `signingIn` or `signedIn`, with
 * the connection while there is one. Give the connection to an `EsiurProvider` when signed in
 * (docs/react.md, "Signing in with a session token").
 *
 * @example
 * ```tsx
 * const signIn = new SessionTokenSignIn({ url: "ep://mail", storage: new LocalStorageSessionTokenStorage(), ... });
 *
 * function App() {
 *   const { state, connection } = useSignIn(signIn);
 *   useEffect(() => void signIn.restore(), []);
 *   if (connection) return <EsiurProvider connection={connection}><Mail /></EsiurProvider>;
 *   return <Login onSubmit={(user, password) => signIn.signIn(user, password)} busy={state === "signingIn"} />;
 * }
 * ```
 */
export function useSignIn(signIn: SessionTokenSignIn): SignInSnapshot {
  return useSyncExternalStore(signIn.subscribe, signIn.getSnapshot, signIn.getSnapshot);
}
