import { describe, expect, it } from "vitest";
import { esiurJsonReplacer } from "../../src/data/json.js";
import { Uuid } from "../../src/data/Uuid.js";
import { Decimal128 } from "../../src/data/Decimal128.js";
import { Int128 } from "../../src/data/Int128.js";
import { UInt128 } from "../../src/data/UInt128.js";
import { ResourceLink } from "../../src/data/ResourceLink.js";

describe("JSON of received values", () => {
  it("writes the text of a Uuid, Decimal128, Int128, UInt128 and ResourceLink", () => {
    const uuid = new Uuid(Uint8Array.from({ length: 16 }, (_, i) => i));
    expect(JSON.stringify({ uuid })).toBe(`{"uuid":"${uuid.toString()}"}`);
    expect(JSON.stringify(Decimal128.parse("12.50"))).toBe('"12.50"');
    expect(JSON.stringify(new Int128(-(2n ** 100n)))).toBe(`"${-(2n ** 100n)}"`);
    expect(JSON.stringify(new UInt128(2n ** 100n))).toBe(`"${2n ** 100n}"`);
    expect(JSON.stringify(new ResourceLink("mail/inbox"))).toBe('"mail/inbox"');
  });

  it("writes a bigint as text and a Map as an object or pairs with esiurJsonReplacer", () => {
    expect(() => JSON.stringify({ total: 2n ** 62n })).toThrow(TypeError);
    const value = {
      total: 2n ** 62n,
      byName: new Map<string, number>([["a", 1]]),
      byId: new Map<number, string>([[7, "x"]]),
      byDate: new Map([[new Date(0), 1]]),
      tags: new Set(["x"]),
    };
    expect(JSON.parse(JSON.stringify(value, esiurJsonReplacer))).toEqual({
      total: String(2n ** 62n),
      byName: { a: 1 },
      byId: { 7: "x" },
      byDate: [["1970-01-01T00:00:00.000Z", 1]],
      tags: ["x"],
    });
  });
});
