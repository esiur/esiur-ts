/** The parts of an endpoint address, named and written as in the platform's `URL`. */
export interface EndpointUrl {
  /** The scheme in lower case, with its colon. */
  readonly protocol: string;
  /** The host, an IPv6 address in brackets; empty when the address has none. */
  readonly hostname: string;
  /** The port as text; empty when it is not written, or is the default of an http or ws scheme. */
  readonly port: string;
  readonly pathname: string;
  /** The whole address with this port. */
  withPort(port: number): string;
}

/** The schemes whose host, port and path every engine's `URL` parses. */
const PLATFORM_SCHEMES = /^(?:https?|wss?|ftp|file):$/;

/**
 * Parse an endpoint address; throws a `TypeError` when it is malformed, as `new URL` does.
 *
 * `URL` is not used for `ep:`, `eps:` and `tcp:`: an engine without support for the authority of
 * schemes it does not know (Chrome and Android WebView before 130) gives them an empty `hostname`
 * and `port`, and a `pathname` that holds the whole rest of the address. This gives on every
 * engine what a current `URL` does.
 */
export function parseEndpointUrl(value: string): EndpointUrl {
  // As in a URL: no control characters or spaces around it, no tabs or line breaks anywhere.
  const text = value.replace(/^[\0- ]+|[\0- ]+$/g, "").replace(/[\t\n\r]/g, "");
  const parts = /^([a-z][a-z\d+.-]*:)(?:\/\/([^/?#]*))?([^?#]*)(\?[^#]*)?(#.*)?$/is.exec(text);
  if (!parts) throw invalid(value);

  const protocol = parts[1].toLowerCase();
  if (PLATFORM_SCHEMES.test(protocol)) {
    const url = new URL(text);
    return {
      protocol,
      hostname: url.hostname,
      port: url.port,
      pathname: url.pathname,
      withPort(port) {
        const changed = new URL(url);
        changed.port = String(port);
        return changed.href;
      },
    };
  }

  const authority = parts[2] ?? "";
  const at = authority.lastIndexOf("@");
  const hostAndPort = /^(\[[^\]]*\]|[^:]*)(?::(\d*))?$/.exec(authority.slice(at + 1));
  if (!hostAndPort) throw invalid(value);
  const hostname = parseHost(hostAndPort[1], value);
  const port = hostAndPort[2] ? String(Number(hostAndPort[2])) : "";
  // Only a wholly empty authority may lack a host.
  if (Number(port) > 65535 || (!hostname && authority)) throw invalid(value);

  const credentials = formatCredentials(authority.slice(0, Math.max(at, 0)));
  const pathname = removeDotSegments(percentEncode(parts[3], /["<>`{}]/));
  const search = percentEncode(parts[4] ?? "", /["<>]/);
  const hash = percentEncode(parts[5] ?? "", /["<>`]/);
  return {
    protocol,
    hostname,
    port,
    pathname,
    withPort: (newPort) => `${protocol}//${credentials}${hostname}:${newPort}${pathname}${search}${hash}`,
  };
}

function invalid(value: string): TypeError {
  return new TypeError(`Invalid endpoint address: ${value}`);
}

function parseHost(host: string, value: string): string {
  // An IPv6 address is written the same under every scheme, so the platform can check and shorten it.
  if (host.startsWith("[")) return new URL(`http://${host}/`).hostname;
  if (/[\0 <>[\\\]^|]/.test(host)) throw invalid(value);
  return percentEncode(host);
}

function formatCredentials(text: string): string {
  const colon = text.indexOf(":");
  const [user, password] = (colon < 0 ? [text, ""] : [text.slice(0, colon), text.slice(colon + 1)]).map(
    (part) => percentEncode(part, /["<>`{}/:;=@[\\\]^|]/),
  );
  return user || password ? `${user}${password && `:${password}`}@` : "";
}

/** Encode what is not printable ASCII, and the characters in `also`; an existing `%` is kept. */
function percentEncode(text: string, also?: RegExp): string {
  return Array.from(text, (character) => {
    const code = character.codePointAt(0)!;
    // Half of a surrogate pair stands for no character.
    if (code >= 0xd800 && code <= 0xdfff) return "%EF%BF%BD";
    if (code > 0x7e) return encodeURIComponent(character);
    // A space is legal in no part this is used for: a host with one is refused before.
    return code <= 0x20 || also?.test(character)
      ? `%${code.toString(16).toUpperCase().padStart(2, "0")}`
      : character;
  }).join("");
}

function removeDotSegments(path: string): string {
  if (!path.startsWith("/")) return path;
  const kept: string[] = [];
  const segments = path.slice(1).split("/");
  segments.forEach((segment, i) => {
    const plain = segment.replace(/%2e/gi, ".");
    if (plain === "..") kept.pop();
    if (plain !== "." && plain !== "..") kept.push(segment);
    // A dot segment at the end leaves the directory it names.
    else if (i === segments.length - 1) kept.push("");
  });
  return `/${kept.join("/")}`;
}
