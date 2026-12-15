import type { IDestructible } from "../../core/IDestructible.js";
import type { AsyncReply } from "../../core/AsyncReply.js";
import type { INetworkReceiver } from "../INetworkReceiver.js";
import type { SocketState } from "./SocketState.js";

/**
 * Transport abstraction (port of C# `ISocket`, trimmed to the isomorphic
 * surface). Implementations wrap a WebSocket or TCP socket and push inbound
 * bytes to their {@link receiver}.
 */
export interface ISocket extends IDestructible {
  readonly state: SocketState;
  receiver?: INetworkReceiver<ISocket>;

  /**
   * Bytes handed to {@link send} that the transport has not written yet, where
   * the transport can tell. A connection reads it to keep property
   * notifications from piling up for a slow peer (docs/tensor-type.md, "Slow
   * subscribers"); a transport without it counts as having nothing unsent.
   */
  readonly bufferedAmount?: number;

  /**
   * The IP address of the peer, where the transport knows it. Address-bound encryption
   * (`EncryptionMode.EncryptWithSessionKeyAndAddress`) needs it. A transport that is not told
   * which address it connected to gives it only for a URL with a literal IP address, and does
   * not resolve a name a second time, which could select another address.
   */
  readonly remoteAddress?: string | null;

  /** Send bytes to the peer. */
  send(message: Uint8Array): void;
  /**
   * Close the connection: what was sent is still delivered. `networkClose` may be raised at once,
   * later, or never, when the peer does not answer; a connection does not wait for it.
   */
  close(): void;
  /** Drop the connection without waiting for the peer, where the transport can; else {@link close}. */
  terminate?(): void;
  /** Connect to a remote endpoint (client sockets); resolves once established. */
  connect(url: string): AsyncReply<boolean>;
}
