/** Transport encryption mode (port of C# `EncryptionMode`). */
export enum EncryptionMode {
  None = 0,
  /** Keys from the session key of the sign-in and a fresh nonce of each side. */
  EncryptWithSessionKey = 1,
  /**
   * The same, with the IP address each side sees the other at mixed into the keys. Both state what
   * they see in the handshake, so a session does not open if either is changed on the way.
   * Neither compares it with an address of its own, so it does not tell that a proxy or a NAT is
   * between them.
   *
   * A client needs the node's address: over WebSocket or HTTP the URL must have a literal IP
   * address, since those transports do not tell where a host name led; over `tcp://` either does.
   */
  EncryptWithSessionKeyAndAddress = 2,
}
