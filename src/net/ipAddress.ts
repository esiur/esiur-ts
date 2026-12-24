import { parseEndpointUrl } from "./endpointUrl.js";

/** Strict dotted-decimal IPv4: four numbers up to 255, without leading zeros. */
function parseIPv4(text: string): number[] | null {
  const parts = text.split(".");
  if (parts.length !== 4) return null;
  const bytes: number[] = [];
  for (const part of parts) {
    if (!/^(0|[1-9]\d{0,2})$/.test(part) || Number(part) > 255) return null;
    bytes.push(Number(part));
  }
  return bytes;
}

/**
 * The bytes of a literal IP address in network order: 4 for IPv4, 16 for IPv6. Brackets, as in a
 * URL, and a zone (`%eth0`) are dropped, and an IPv4 address mapped into IPv6, which a dual-stack
 * socket reports for an IPv4 peer, is given as the IPv4 address. `null` for anything else, a host
 * name included: nothing is resolved. Needs no Node module, so it is safe in a browser bundle.
 */
export function parseIpAddress(text: string | null | undefined): Uint8Array | null {
  if (!text) return null;
  const literal = (text.startsWith("[") && text.endsWith("]") ? text.slice(1, -1) : text).replace(/%.*$/, "");
  if (!literal.includes(":")) {
    const bytes = parseIPv4(literal);
    return bytes && Uint8Array.from(bytes);
  }

  const halves = literal.split("::");
  if (halves.length > 2) return null;
  const groups = halves.map((half, i): number[] | null => {
    if (half === "") return [];
    const bytes: number[] = [];
    const parts = half.split(":");
    for (let j = 0; j < parts.length; j++) {
      const part = parts[j];
      // An embedded IPv4 address may only end the whole address.
      if (part.includes(".")) {
        const embedded = i === halves.length - 1 && j === parts.length - 1 ? parseIPv4(part) : null;
        if (!embedded) return null;
        bytes.push(...embedded);
      } else {
        if (!/^[0-9a-f]{1,4}$/i.test(part)) return null;
        const value = parseInt(part, 16);
        bytes.push(value >> 8, value & 0xff);
      }
    }
    return bytes;
  });
  const [head, tail = []] = groups;
  if (!head || !tail) return null;
  const missing = 16 - head.length - tail.length;
  // "::" stands for at least one group; without it all eight are written.
  if (halves.length === 2 ? missing < 2 : missing !== 0) return null;
  const bytes = Uint8Array.from([...head, ...new Array<number>(missing).fill(0), ...tail]);
  const mapped = bytes.subarray(0, 10).every((b) => b === 0) && bytes[10] === 0xff && bytes[11] === 0xff;
  return mapped ? bytes.slice(12) : bytes;
}

/** The literal IP address in a URL's host; `null` when the host is a name. */
export function literalAddressOf(url: string): string | null {
  try {
    const { hostname } = parseEndpointUrl(url);
    return parseIpAddress(hostname) ? hostname : null;
  } catch {
    return null;
  }
}
