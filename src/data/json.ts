/**
 * A replacer for `JSON.stringify` of values received from Esiur (docs/react.md, "JSON"):
 *
 * - a `bigint` (an `Int64` or `UInt64` beyond what a number holds exactly, which `JSON.stringify`
 *   refuses) becomes its decimal text;
 * - a `Map` becomes an object when every key is a string or a number, and an array of
 *   `[key, value]` pairs otherwise;
 * - a `Set` becomes an array.
 *
 * `Uuid`, `Decimal128`, `Int128`, `UInt128` and `ResourceLink` write their text by themselves
 * (`toJSON`), and a `Date` its ISO text. Resource proxies are not data: stringify a snapshot of
 * their properties instead.
 *
 * ```ts
 * JSON.stringify(record, esiurJsonReplacer);
 * ```
 */
export function esiurJsonReplacer(_key: string, value: unknown): unknown {
  if (typeof value === "bigint") return value.toString();
  if (value instanceof Map) {
    const entries = [...value.entries()];
    return entries.every(([key]) => typeof key === "string" || typeof key === "number")
      ? Object.fromEntries(entries)
      : entries;
  }
  if (value instanceof Set) return [...value];
  return value;
}
