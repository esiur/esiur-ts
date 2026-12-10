/**
 * Helpers shared by every server that accepts EP over a WebSocket upgrade
 * (`EpServer`, `EpHttpHandler`).
 */

/**
 * The WebSocket subprotocol a connecting peer must request (matches
 * `WSocket`'s `EP_SUBPROTOCOL` and esiur-dotnet's `FrameworkWebSocket.SubProtocol`).
 */
export const EP_WEBSOCKET_SUBPROTOCOL = "EP";
export const DEFAULT_MAXIMUM_HEADER_LENGTH = 64 * 1024;
export const DEFAULT_MAXIMUM_HEADER_COUNT = 100;

const textEncoder = new TextEncoder();

/** Always negotiate "EP" itself, regardless of what else the client offered. */
export function selectEpSubprotocol(protocols: Set<string>): string | false {
  return protocols.has(EP_WEBSOCKET_SUBPROTOCOL) ? EP_WEBSOCKET_SUBPROTOCOL : false;
}

/** Split a raw `Sec-WebSocket-Protocol` header value into its comma-separated tokens. */
export function requestedProtocols(header: string | string[] | null | undefined): string[] {
  const raw = Array.isArray(header) ? header.join(",") : header;
  if (!raw) return [];
  return raw
    .split(",")
    .map((protocol) => protocol.trim())
    .filter((protocol) => protocol.length > 0);
}

/** Count an HTTP/1 upgrade header block as serialized on the wire. */
export function upgradeHeaderLength(rawHeaders: string[]): number {
  let length = 2; // final CRLF after the last header
  for (let index = 0; index < rawHeaders.length; index += 2) {
    const name = rawHeaders[index] ?? "";
    const value = rawHeaders[index + 1] ?? "";
    length += textEncoder.encode(`${name}: ${value}\r\n`).length;
  }
  return length;
}

/**
 * Load `WebSocketServer` from the optional `ws` package for a server class,
 * named in the error when it is missing. The `import()` must stay directly
 * inside the `try`: React Native's bundler resolves every import at build time
 * and tolerates a missing module only there. Where that bundler does find `ws`,
 * package.json's `react-native` field replaces it with an empty module.
 */
export async function getWebSocketServer(
  owner: string,
): Promise<typeof import("ws").WebSocketServer> {
  let cause: unknown;
  try {
    const ws = await import("ws");
    if (typeof ws.WebSocketServer === "function") return ws.WebSocketServer;
  } catch (error) {
    cause = error;
  }
  throw new Error(
    `${owner} requires Node.js and the optional peer dependency 'ws', which is unavailable in this environment.`,
    { cause },
  );
}

export function normalizeAddress(address: string | undefined | null): string | null {
  if (!address) return null;
  return address.startsWith("::ffff:") ? address.slice(7) : address;
}
