import { describe, expect, it } from "vitest";
import { EpConnection } from "../src/protocol/EpConnection.js";
import type { EpResource } from "../src/protocol/EpResource.js";
import { Warehouse } from "../src/resource/Warehouse.js";
import { DeclaredTypeError } from "../src/resource/declaredEncoding.js";

/**
 * Arguments encoded by the types the C# node declares (docs/declared-types.md). The node's
 * `ArgumentProbe` (interop/ArgumentProbe.cs) answers each call with the value as it bound it.
 */
describe("cross-language declared argument types: TS client → C# Esiur server", () => {
  const configuredPort = process.env.ESIUR_INTEROP_PORT;
  const endpoint = configuredPort == null ? "ws://127.0.0.1" : `ws://127.0.0.1:${configuredPort}`;

  type Probe = EpResource & { [name: string]: (...args: unknown[]) => PromiseLike<string> };

  async function attach(): Promise<{ client: EpConnection; probe: Probe }> {
    const client = await EpConnection.connect(endpoint, new Warehouse());
    const probe = (await client.get("sys/args")) as unknown as Probe;
    return { client, probe };
  }

  const raw = async (client: EpConnection, probe: Probe, name: string, value: unknown): Promise<string> =>
    String(await client.invokeWith(probe.instanceId, probe.typeDef.getFunctionByName(name)!.index, [value], {}));

  it("shows what the node does with a number sent without its declared type", async () => {
    // EpConnection.invokeWith sends values as they are, without the declaration.
    const { client, probe } = await attach();
    try {
      // A number is written in the fewest bytes: an integer as Int8/16/32, a fraction as
      // Float32 or Float64. The node converts it with C#'s checked numeric conversion, which
      // truncates a fraction towards zero and refuses only an overflow.
      expect(await raw(client, probe, "TakeInt", 3)).toBe("Int32:3");
      expect(await raw(client, probe, "TakeInt", 2.7)).toBe("Int32:2");
      expect(await raw(client, probe, "TakeInt", -2.7)).toBe("Int32:-2");
      await expect(raw(client, probe, "TakeInt", 2 ** 31)).rejects.toMatchObject({
        message: expect.stringContaining("overflow"),
      });
      expect(await raw(client, probe, "TakeDynamic", 2.7)).toBe("Double:2.7");
    } finally {
      client.close();
    }
  });

  it("sends an int, a 64-bit integer and a nullable as declared", async () => {
    const { client, probe } = await attach();
    try {
      expect(await probe.TakeInt(5)).toBe("Int32:5");
      expect(await probe.TakeInt(-2147483648)).toBe("Int32:-2147483648");
      expect(() => probe.TakeInt(2.7)).toThrow(DeclaredTypeError);
      expect(() => probe.TakeInt(2 ** 31)).toThrow(/out of the range/);
      expect(await probe.TakeLong(2n ** 62n)).toBe(`Int64:${2n ** 62n}`);
      expect(await probe.TakeLong(2 ** 40 + 1)).toBe(`Int64:${2 ** 40 + 1}`);
      expect(() => probe.TakeLong(2 ** 53 + 2)).toThrow(/pass a bigint/);
      expect(await probe.TakeULong(2n ** 64n - 1n)).toBe(`UInt64:${2n ** 64n - 1n}`);
      expect(await probe.TakeByte(255)).toBe("Byte:255");
      expect(() => probe.TakeByte(256)).toThrow(DeclaredTypeError);
      expect(await probe.TakeShort(-300)).toBe("Int16:-300");
      expect(await probe.TakeFloat(1.5)).toBe("Single:1.5");
      expect(await probe.TakeDouble(0.1)).toBe("Double:0.1");
      expect(await probe.TakeNullable(null)).toBe("null");
      expect(await probe.TakeNullable(7)).toBe("Int32:7");
      expect(() => probe.TakeInt(null)).toThrow(/not nullable/);
      expect(await probe.TakeDate(new Date("2026-12-14T10:20:30.000Z"))).toBe(
        "DateTime:2026-12-14T10:20:30.0000000Z",
      );
    } finally {
      client.close();
    }
  });

  it("sends lists as the declared typed lists", async () => {
    const { client, probe } = await attach();
    try {
      expect(await probe.TakeList([1, -2, 300, 70000])).toBe("Int32[]:1,-2,300,70000");
      expect(await probe.TakeLongList([1, 2n ** 40n])).toBe(`List<Int64>:1,${2n ** 40n}`);
      expect(await probe.TakeNames(["a", "b"])).toBe("String[]:a,b");
      expect(() => probe.TakeList([1, 1.5])).toThrow(/Element 1 of Argument `values` of `TakeList`/);
    } finally {
      client.close();
    }
  });

  it("sends a plain object as the declared record, a nested record included", async () => {
    const { client, probe } = await attach();
    try {
      const when = new Date("2026-01-02T03:04:05.000Z");
      const item = {
        Id: 1,
        Total: 2n ** 40n,
        Label: "top",
        Rank: 3,
        Codes: [4, 5],
        When: when,
        Child: { Id: 2, Total: 0, Codes: [], When: when },
      };
      const child = "Item(Id=2,Total=0,Label=null,Rank=null,Codes=[],When=2026-01-02T03:04:05.0000000Z,Child=null)";
      const top =
        `Item(Id=1,Total=${2n ** 40n},Label=top,Rank=3,Codes=[4,5],When=2026-01-02T03:04:05.0000000Z,Child=${child})`;
      expect(await probe.TakeItem(item)).toBe(top);
      expect(await probe.TakeItems([item, item.Child])).toBe(`${top};${child}`);
      expect(await probe.TakeMany(7, 2n ** 33n, null, [9], item)).toBe(`7|${2n ** 33n}|null|9|${top}`);
      expect(() => probe.TakeItem({ id: 1 })).toThrow(/has no field `id` \(fields are matched by exact name: did you mean `Id`\?\)/);
    } finally {
      client.close();
    }
  });
});
