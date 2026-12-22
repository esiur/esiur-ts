import { combine } from "../data/DC.js";

/**
 * Accumulating receive buffer (port of C# `NetworkBuffer`). The protocol parser
 * drains it with {@link read}; when a partial unit remains, it calls
 * {@link protect}/{@link holdFor} to push the unparsed tail back so it is
 * prepended to the next {@link write}. {@link protected_} is true while waiting
 * for more bytes.
 */
export class NetworkBuffer {
  // The bytes held are the first `length` of `store`, which grows by doubling: a unit that
  // arrives in many small pieces is then copied a few times, and not once for every piece.
  private store: Uint8Array = new Uint8Array(0);
  private length = 0;
  private neededDataLength = 0;

  private get data(): Uint8Array {
    return this.store.subarray(0, this.length);
  }

  private set data(value: Uint8Array) {
    this.store = value;
    this.length = value.length;
  }

  /** The bytes held, as an array of their own that the caller keeps. */
  private take(): Uint8Array {
    const rt = this.length === this.store.length ? this.store : this.store.slice(0, this.length);
    this.data = new Uint8Array(0);
    return rt;
  }

  /** True while more bytes are required before the held data can be read. */
  get protected_(): boolean {
    return this.neededDataLength > this.length;
  }

  /** Number of buffered bytes. */
  get available(): number {
    return this.length;
  }

  /** Hold the next write, expecting at least `src.length + 1` bytes total. */
  holdForNextWrite(src: Uint8Array): void {
    this.holdFor(src, 0, src.length, src.length + 1);
  }

  /** Prepend `src[offset..offset+size]` to the buffer and wait for `needed` bytes. */
  holdFor(src: Uint8Array, offset: number, size: number, needed: number): void {
    if (size >= needed) throw new Error("Size >= Needed!");
    this.data = combine(src, offset, size, this.data, 0, this.length);
    this.neededDataLength = needed;
  }

  /**
   * If `src` from `offset` has fewer than `needed` bytes, hold the remainder and
   * return true (caller should stop and wait); otherwise return false.
   */
  protect(src: Uint8Array, offset: number, needed: number): boolean {
    const dataLength = src.length - offset;
    if (dataLength < needed) {
      this.holdFor(src, offset, dataLength, needed);
      return true;
    }
    return false;
  }

  /** Append bytes to the buffer. */
  write(src: Uint8Array, offset = 0, length = src.length - offset): void {
    const end = this.length + length;
    if (end > this.store.length) {
      const grown = new Uint8Array(this.length === 0 ? end : Math.max(end, this.store.length * 2));
      grown.set(this.store.subarray(0, this.length), 0);
      this.store = grown;
    }
    this.store.set(src.subarray(offset, offset + length), this.length);
    this.length = end;
  }

  /** True if a full held unit (or any data, when not holding) is available. */
  get canRead(): boolean {
    return this.length > 0 && this.length >= this.neededDataLength;
  }

  /** Take all buffered bytes if available (respecting any hold), else null. */
  read(): Uint8Array | null {
    if (this.length === 0) return null;

    if (this.neededDataLength === 0) return this.take();

    if (this.length >= this.neededDataLength) {
      this.neededDataLength = 0;
      return this.take();
    }

    return null;
  }
}
