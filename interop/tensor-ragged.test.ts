import { describe, expect, it } from "vitest";
import { t } from "../src/data/descriptors.js";
import { RaggedTensor } from "../src/data/RaggedTensor.js";
import { Tensor } from "../src/data/Tensor.js";
import { TruIdentifier } from "../src/data/TruIdentifier.js";
import { EpConnection } from "../src/protocol/EpConnection.js";
import type { EpResource } from "../src/protocol/EpResource.js";
import { Warehouse } from "../src/resource/Warehouse.js";

/**
 * Ragged tensors between the TypeScript client and the real C# node (docs/tensor-ragged.md,
 * "Protocol"). The node's `RaggedProbe` (interop/RaggedProbe.cs) holds a small ragged property and
 * a 40 KiB one; the client accepts 16 KiB in one value, so the large one attaches as a head with
 * its offsets, and leases arguments above 1024 bytes.
 */

const Width = 256;
const AllocationLimit = 16 * 1024;

/** A ragged value of rows whose lengths are `lengths`, `width` elements to an entry; element i is i. */
function counting(lengths: number[], width?: number): RaggedTensor {
  const offsets = [0];
  for (const length of lengths) offsets.push(offsets[offsets.length - 1] + length);
  const last = offsets[offsets.length - 1];
  const tail = width === undefined ? [] : [width];
  const values = new Tensor(t.f32, [last, ...tail], Float32Array.from({ length: last * (width ?? 1) }, (_, i) => i));
  return new RaggedTensor(t.f32, [lengths.length, "~", ...tail], [Uint32Array.from(offsets)], values);
}

const floats = (value: RaggedTensor): number[] => Array.from(value.values.data as Float32Array);
const offsetsOf = (value: RaggedTensor): number[][] => value.offsets.map((list) => Array.from(list));

function waitFor(predicate: () => boolean, what: string, timeoutMs = 5000): Promise<void> {
  return new Promise((resolve, reject) => {
    const started = Date.now();
    const tick = (): void => {
      if (predicate()) return resolve();
      if (Date.now() - started > timeoutMs) return reject(new Error(`Timed out waiting for ${what}.`));
      setTimeout(tick, 5);
    };
    tick();
  });
}

describe("cross-language ragged tensors: TS client ↔ C# Esiur server", () => {
  const configuredPort = process.env.ESIUR_INTEROP_PORT;
  const endpoint = configuredPort == null ? "ws://127.0.0.1" : `ws://127.0.0.1:${configuredPort}`;

  async function attach() {
    const warehouse = new Warehouse();
    warehouse.configuration.parser.maximumAllocationSize = AllocationLimit;
    const client = await EpConnection.connect(endpoint, warehouse, { inlineTensorLimit: 1024 });
    const probe = (await client.get("sys/ragged")) as EpResource;
    const index = (name: string): number => {
      const fn = probe.typeDef.getFunctionByName(name);
      if (!fn) throw new Error(`The C# node has no function ${name}.`);
      return fn.index;
    };
    const property = (name: string): unknown =>
      probe.getResourceProperty(probe.typeDef.getPropertyByName(name)!.index);
    return { client, probe, index, property };
  }

  it("reads a ragged property inline and one above the limit as a head with its offsets", async () => {
    const { client, probe, property } = await attach();
    try {
      expect(probe.typeDef.getPropertyByName("Large")!.valueType.toString()).toBe(`Ragged<Float32>[*,~,${Width}]`);

      const tokens = property("Tokens") as RaggedTensor;
      expect(tokens).toBeInstanceOf(RaggedTensor);
      expect(tokens.toString()).toBe("Ragged<Float32>[3,~]");
      expect(offsetsOf(tokens)).toEqual([[0, 2, 5, 6]]);
      expect(floats(tokens)).toEqual([0, 1, 2, 3, 4, 5]);

      // Not loaded: the property holds the head.
      expect(property("Large")).not.toBeInstanceOf(RaggedTensor);
      const head = probe.getTensorHead("Large")!;
      expect(head.element).toBe(TruIdentifier.Float32);
      expect(head.shape).toEqual([40, Width]);
      expect(head.ragged!.descriptor.toString()).toBe(`Ragged<Float32>[4,~,${Width}]`);
      expect(head.ragged!.offsets.map((list) => Array.from(list))).toEqual([[0, 10, 10, 30, 40]]);

      const loaded = await probe.loadTensor<RaggedTensor>("Large");
      expect(loaded).toBeInstanceOf(RaggedTensor);
      expect(offsetsOf(loaded)).toEqual([[0, 10, 10, 30, 40]]);
      expect(floats(loaded)).toEqual(floats(counting([10, 0, 20, 10], Width)));
    } finally {
      client.close();
    }
  });

  it("reads rows of an unloaded property and writes rows of the same lengths", async () => {
    const { client, probe, property } = await attach();
    try {
      const rows = await probe.getRows("Large", 0, 2);
      expect(rows.toString()).toBe(`Ragged<Float32>[2,~,${Width}]`);
      expect(offsetsOf(rows)).toEqual([[0, 10, 10]]);
      expect(floats(rows)).toEqual(floats(counting([10, 0, 20, 10], Width).rows(0, 2)));

      const index = probe.typeDef.getPropertyByName("Tokens")!.index;
      const before = floats(property("Tokens") as RaggedTensor);
      const revision = await probe.setRows("Tokens", 1, [[20, 21, 22], [23]]);
      await waitFor(() => probe.getAge(index) >= Number(revision), "the write of the rows");
      expect(floats(property("Tokens") as RaggedTensor)).toEqual([before[0], before[1], 20, 21, 22, 23]);

      expect(() => probe.setRows("Tokens", 1, [[1], [2]])).toThrow(
        "Item [0] has 1 entries where the offsets of `Tokens` give 3; SetRows keeps the row lengths.",
      );
    } finally {
      client.close();
    }
  });

  it("passes ragged arguments and results inline and leased", async () => {
    const { client, probe, index } = await attach();
    try {
      const small = counting([2, 3, 1]);
      expect(await probe.invoke(index("Total"), [small])).toBe(15);

      // The values are above the inline limit: leased, the offsets inline.
      const large = counting([10, 0, 20, 10], Width);
      const sum = floats(large).reduce((a, b) => a + b, 0);
      expect(await probe.invoke(index("Total"), [large])).toBe(sum);

      // Above the client's allocation limit, the node leases the result.
      const made = (await probe.invoke(index("Make"), [3])) as RaggedTensor;
      expect(made).toBeInstanceOf(RaggedTensor);
      expect(offsetsOf(made)).toEqual([[0, 0, 10, 30]]);
      expect(made.values.shape).toEqual([30, Width]);
    } finally {
      client.close();
    }
  });
});
