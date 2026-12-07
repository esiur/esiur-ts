/**
 * Standard base64 (RFC 4648 section 4: `+`, `/` and `=` padding) over byte
 * arrays. Written out here because the package runs in browsers and in Node
 * and must not need `Buffer`, and `btoa`/`atob` work on binary strings and
 * accept input this codec has to refuse.
 */

const ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
const PAD = 0x3d; // "="

/** Six-bit value to the character code that writes it. */
const ENCODE = new Uint8Array(64);
/** Character code to its six-bit value, or -1 outside the alphabet. */
const DECODE = new Int8Array(128).fill(-1);
for (let i = 0; i < 64; i++) {
  ENCODE[i] = ALPHABET.charCodeAt(i);
  DECODE[ALPHABET.charCodeAt(i)] = i;
}

/** Encode `bytes` as base64 with padding. An empty array gives `""`. */
export function toBase64(bytes: Uint8Array): string {
  const out = new Uint8Array(Math.ceil(bytes.length / 3) * 4);
  let at = 0;
  let i = 0;

  for (; i + 2 < bytes.length; i += 3) {
    const group = (bytes[i] << 16) | (bytes[i + 1] << 8) | bytes[i + 2];
    out[at++] = ENCODE[group >>> 18];
    out[at++] = ENCODE[(group >>> 12) & 63];
    out[at++] = ENCODE[(group >>> 6) & 63];
    out[at++] = ENCODE[group & 63];
  }

  const rest = bytes.length - i;
  if (rest === 1) {
    const group = bytes[i] << 16;
    out[at++] = ENCODE[group >>> 18];
    out[at++] = ENCODE[(group >>> 12) & 63];
    out[at++] = PAD;
    out[at++] = PAD;
  } else if (rest === 2) {
    const group = (bytes[i] << 16) | (bytes[i + 1] << 8);
    out[at++] = ENCODE[group >>> 18];
    out[at++] = ENCODE[(group >>> 12) & 63];
    out[at++] = ENCODE[(group >>> 6) & 63];
    out[at++] = PAD;
  }

  // Built in pieces: one call with every code as an argument overflows the stack.
  let text = "";
  for (let start = 0; start < out.length; start += 0x8000)
    text += String.fromCharCode.apply(
      null,
      out.subarray(start, start + 0x8000) as unknown as number[],
    );
  return text;
}

/**
 * Decode base64, strictly: the length is a multiple of four, every character
 * is in the alphabet, and padding is one or two `=` at the very end. White
 * space, the URL-safe alphabet and a missing or misplaced `=` are errors. The
 * bits of the last character that no byte uses are not checked.
 */
export function fromBase64(text: string): Uint8Array {
  const length = text.length;
  if (length % 4 !== 0)
    throw new RangeError(
      `Invalid base64: the length ${length} is not a multiple of 4 (padding with "=" is required).`,
    );
  if (length === 0) return new Uint8Array(0);

  let padding = 0;
  if (text.charCodeAt(length - 1) === PAD) padding = text.charCodeAt(length - 2) === PAD ? 2 : 1;

  const digits = length - padding;
  const out = new Uint8Array((length / 4) * 3 - padding);
  let at = 0;
  let pending = 0;
  let bits = 0;

  for (let i = 0; i < digits; i++) {
    const code = text.charCodeAt(i);
    const value = code < 128 ? DECODE[code] : -1;
    if (value < 0)
      throw new RangeError(
        code === PAD
          ? `Invalid base64: "=" at position ${i} is not final padding.`
          : `Invalid base64: character ${JSON.stringify(text[i])} at position ${i} is outside the alphabet.`,
      );
    pending = ((pending << 6) | value) & 0xfff;
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out[at++] = (pending >>> bits) & 0xff;
    }
  }
  return out;
}
