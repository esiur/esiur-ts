import { execFile } from "node:child_process";
import { setTimeout as delay } from "node:timers/promises";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";
import { describe, expect, it } from "vitest";
import { EpServer } from "../src/protocol/EpServer.js";
import { Resource } from "../src/resource/Resource.js";
import { Warehouse } from "../src/resource/Warehouse.js";
import { MemoryStore } from "../src/stores/MemoryStore.js";
import { Export, event, type EventSource } from "../src/resource/decorators.js";
import { t } from "../src/data/descriptors.js";
import { OrderingControl } from "../src/data/OrderingControl.js";
import { OperationEffects } from "../src/data/types/OperationEffects.js";
import { StreamMode } from "../src/data/types/StreamMode.js";
import { Tensor, fromBFloat16Bits, toBFloat16Bits } from "../src/data/Tensor.js";
import { TruIdentifier } from "../src/data/TruIdentifier.js";
import { QuantizedTensor } from "../src/resource/QuantizedTensor.js";
import { RaggedTensor } from "../src/data/RaggedTensor.js";
import { RegionWritable } from "../src/resource/decorators.js";
import type { IPermissionsManager } from "../src/security/permissions/IPermissionsManager.js";
import { Ruling } from "../src/security/permissions/Ruling.js";
import type { InvocationContext } from "../src/protocol/CallDeadline.js";

class MetadataResource extends Resource {
  @Export(t.i32) accessor value = 7;
  @Export(t.string, [t.string], { streamMode: StreamMode.None })
  echo(message: string): string { return message; }
  @Export(t.string) changed: EventSource<string> = event<string>();
}

// BFloat16 hosted by TypeScript for the C# client (docs/tensor-bfloat16.md): a property it reads,
// and a function that doubles each element through binary64 and passes a NaN back as its bits.
class BrainResource extends Resource {
  @Export(t.tensor(t.bf16)) accessor weights: Tensor = new Tensor(
    t.bf16,
    [3],
    new Uint16Array([0x3f80, 0x7fc5, 0x8001]),
  );
  @Export(t.tensor(t.bf16), [t.tensor(t.bf16)]) twice(input: Tensor): Tensor {
    const bits = input.data as Uint16Array;
    const out = new Uint16Array(bits.length);
    for (let i = 0; i < bits.length; i++) {
      const value = fromBFloat16Bits(bits[i]);
      out[i] = Number.isNaN(value) ? bits[i] : toBFloat16Bits(2 * value);
    }
    return new Tensor(t.bf16, input.shape, out);
  }
}

// Tensors above the limits as arguments and results, hosted by TypeScript for the C# client
// (docs/tensor-arguments.md): the node leases results above 1024 bytes.
class LeaseResource extends Resource {
  @Export(t.f64, [t.tensor(t.f32)]) total(x: Tensor): number {
    let total = 0;
    for (const value of x.data as Float32Array) total += value;
    return total;
  }
  @Export(t.tensor(t.f32), [t.i32, t.i32]) ramp(rows: number, columns: number): Tensor {
    return new Tensor(t.f32, [rows, columns], Float32Array.from({ length: rows * columns }, (_, i) => i));
  }
}

// FP8 tensors and the well-known QuantizedTensor record hosted by TypeScript for the C# client
// (docs/tensor-quantized.md, "Live exchange"; interop/QuantizedClient.cs): two FP8 properties, a
// record property, a function that negates every FP8 value and doubles the scale, and one whose
// result breaks rule 3. The node leases results above 1024 bytes.
class QuantizedResource extends Resource {
  // 1, -2, 448, NaN, the smallest subnormal and -0.
  @Export(t.tensor(t.f8e4m3)) accessor small: Tensor = new Tensor(
    t.f8e4m3,
    [6],
    new Uint8Array([0x38, 0xc0, 0x7e, 0x7f, 0x01, 0x80]),
  );
  // 1, -2, 57344, +Infinity, NaN and the smallest subnormal.
  @Export(t.tensor(t.f8e5m2)) accessor wide: Tensor = new Tensor(
    t.f8e5m2,
    [6],
    new Uint8Array([0x3c, 0xc0, 0x7b, 0x7c, 0x7e, 0x01]),
  );
  // The first example under "Bytes": per-channel Int8 weights.
  @Export(t.quantizedTensor) accessor weights: QuantizedTensor = new QuantizedTensor({
    Blocks: [1, 0],
    Scale: new Tensor(t.f32, [2], new Float32Array([0.5, 0.25])),
    Values: new Tensor(t.i8, [2, 3], new Int8Array([1, -2, 3, -4, 5, -6])),
  });
  @Export(t.quantizedTensor, [t.quantizedTensor]) negateAndDouble(value: QuantizedTensor): QuantizedTensor {
    value.validate();
    const values = value.Values as Tensor;
    const fp8 = values.element === TruIdentifier.Float8E4M3 || values.element === TruIdentifier.Float8E5M2;
    const scale = value.Scale as Tensor;
    return new QuantizedTensor({
      Blocks: value.Blocks,
      Packing: value.Packing,
      Scale: new Tensor(t.f32, scale.shape, (scale.data as Float32Array).map((x) => x * 2)),
      Values: fp8
        ? new Tensor(values.element, values.shape, (values.data as Uint8Array).map((bits) => bits ^ 0x80))
        : values,
      Width: value.Width,
      ZeroPoint: value.ZeroPoint,
    });
  }
  @Export(t.quantizedTensor, []) broken(): QuantizedTensor {
    return new QuantizedTensor({ Values: new Tensor(t.i8, [2], new Int8Array([1, 2])) });
  }
}

// Ragged tensors hosted by TypeScript for the C# client (docs/tensor-ragged.md; interop/RaggedClient.cs):
// a small ragged property, a 40 KiB one above the client's limit, the sum of a ragged argument
// and a ragged result. The node leases results above the client's allocation limit.
const RaggedWidth = 256;

function counting(lengths: number[], width?: number): RaggedTensor {
  const offsets = [0];
  for (const length of lengths) offsets.push(offsets[offsets.length - 1] + length);
  const last = offsets[offsets.length - 1];
  const tail = width === undefined ? [] : [width];
  const values = new Tensor(t.f32, [last, ...tail], Float32Array.from({ length: last * (width ?? 1) }, (_, i) => i));
  return new RaggedTensor(t.f32, [lengths.length, "~", ...tail], [Uint32Array.from(offsets)], values);
}

class RaggedResource extends Resource {
  @Export(t.ragged(t.f32, [null, "~"])) @RegionWritable() accessor tokens: RaggedTensor | null = counting([2, 3, 1]);
  @Export(t.ragged(t.f32, [null, "~", RaggedWidth])) @RegionWritable() accessor large: RaggedTensor | null = counting(
    [10, 0, 20, 10],
    RaggedWidth,
  );
  @Export(t.f64, [t.ragged(t.f32)]) total(x: RaggedTensor): number {
    let total = 0;
    for (const value of x.values.data as Float32Array) total += value;
    return total;
  }
  @Export(t.ragged(t.f32), [t.i32]) make(rows: number): RaggedTensor {
    return counting(Array.from({ length: rows }, (_, i) => (i % 3) * 10), RaggedWidth);
  }
}

// Call deadlines hosted by TypeScript for the C# client (docs/call-deadline.md;
// interop/DeadlineClient.cs): the functions of interop/DeadlineProbe.cs, without
// its streams as a Python or Go node has them, and with.
class DeadlineResource extends Resource {
  protected counts = { started: 0, cancelled: 0, ended: 0 };

  @Export(t.i32, [t.i32], { context: true })
  async slow(ms: number, { signal }: InvocationContext): Promise<number> {
    this.counts.started++;
    await delay(ms, undefined, { signal }).catch(() => this.counts.cancelled++);
    return ms;
  }
  @Export(t.i32, [], { context: true }) timeLeft({ timeLeft }: InvocationContext): number {
    return timeLeft === undefined ? -1 : Math.ceil(timeLeft);
  }

  @Export(t.i32, []) started(): number {
    return this.counts.started;
  }
  @Export(t.i32, []) cancelled(): number {
    return this.counts.cancelled;
  }
}

class StreamingDeadlineResource extends DeadlineResource {
  @Export(t.i32, [], { context: true, streamMode: StreamMode.Pull })
  async *ticks({ signal }: InvocationContext): AsyncGenerator<number> {
    try {
      for (let i = 1; !signal.aborted; i++) {
        await delay(20);
        yield i;
      }
    } finally {
      this.counts.ended++;
    }
  }
  @Export(t.i32, []) ended(): number {
    return this.counts.ended;
  }
}

class AllowAll implements IPermissionsManager {
  readonly managerCategory = "permissions" as const;
  readonly settings = undefined;
  applicable(): Ruling {
    return Ruling.Allowed;
  }
  initialize(): boolean {
    return true;
  }
}

const execFileAsync = promisify(execFile);

describe("cross-language: C# Esiur client ↔ TS server", () => {
  it("queries and auto-attaches a TypeScript child resource", async () => {
    const warehouse = new Warehouse();
    await warehouse.put("sys", new MemoryStore());
    await warehouse.put("sys/parent", new Resource());
    await warehouse.put("sys/parent/kid", new Resource());
    const metadataType = warehouse.getTypeDef(MetadataResource);
    Object.assign(metadataType, {
      version: 6,
      namespace: "Interop.TypeScript",
      usage: "Validate TypeScript hosted metadata",
      description: "TS TypeDef fixture",
      example: "sys/metadata",
      category: "Conformance",
      since: "3.1",
    });
    Object.assign(metadataType.properties[0], {
      readOnly: true,
      historical: true,
      deprecated: true,
      deprecationMessage: "Use currentValue",
      description: "Current test value",
      usage: "Read this value",
      examples: [7],
      tags: ["interop", "property"],
      unit: "items",
      minimum: 0,
      maximum: 10,
      allowedValues: [7, 8],
      pattern: "^[0-9]+$",
      format: "N0",
      warnings: ["Fixture only"],
      relatedMembers: [0],
      orderingControl: OrderingControl.LatestOnly,
      historyControl: 3,
      defaultValue: 7,
    });
    Object.assign(metadataType.functions[0], {
      readOnly: true,
      idempotent: true,
      cancellable: true,
      deprecated: true,
      deprecationMessage: "Use echoV2",
      description: "Echo a message",
      preconditions: ["connected"],
      postconditions: ["message returned"],
      effects: OperationEffects.External,
    });
    Object.assign(metadataType.functions[0].args[0], {
      optional: true,
      variadic: true,
      defaultValue: "hello",
    });
    Object.assign(metadataType.events[0], {
      historical: true,
      subscribable: false,
      deprecated: true,
      description: "Value changed",
      argumentName: "message",
      orderingControl: OrderingControl.Relaxed,
      historyControl: 4,
    });
    await warehouse.put("sys/metadata", new MetadataResource());
    await warehouse.put("sys/brain", new BrainResource());
    await warehouse.put("sys/lease", new LeaseResource());
    await warehouse.put("sys/quantized", new QuantizedResource());
    await warehouse.open();
    const server = await EpServer.listen({ allowUnauthorized: true, port: 0, warehouse, inlineTensorLimit: 1024 });

    try {
      const assembly = fileURLToPath(
        new URL("./bin/Release/net10.0/InteropServer.dll", import.meta.url),
      );
      let stdout: string;
      try {
        ({ stdout } = await execFileAsync("dotnet", [assembly], {
          env: {
            ...process.env,
            ESIUR_INTEROP_CLIENT_ENDPOINT: `ws://127.0.0.1:${server.port}`,
          },
          timeout: 15_000,
        }));
      } catch (error) {
        const details = error as Error & { stdout?: string; stderr?: string };
        throw new Error(
          `${details.message}\nstdout:\n${details.stdout ?? ""}\nstderr:\n${details.stderr ?? ""}`,
        );
      }
      expect(stdout).toContain("ESIUR-DOTNET-CLIENT-OK sys/parent/kid");
      expect(stdout).toContain("ESIUR-DOTNET-TYPEDEF-OK Interop.TypeScript.MetadataResource");
      expect(stdout).toContain("ESIUR-DOTNET-BFLOAT16-OK");
      expect(stdout).toContain("ESIUR-DOTNET-QUANTIZED-PROPERTIES-OK");
      expect(stdout).toContain("ESIUR-DOTNET-QUANTIZED-FP8-OK");
      expect(stdout).toContain("ESIUR-DOTNET-QUANTIZED-LEASED-OK");
      expect(stdout).toContain("ESIUR-DOTNET-QUANTIZED-OK");
      expect(stdout).toContain("ESIUR-DOTNET-LEASE-OK");
    } finally {
      await server.close();
      await warehouse.close();
    }
  }, 20_000);

  it("exchanges ragged tensors with a C# client", async () => {
    const warehouse = new Warehouse();
    warehouse.registerManager(new AllowAll(), true);
    await warehouse.put("sys", new MemoryStore());
    await warehouse.put("sys/ragged", new RaggedResource());
    await warehouse.open();
    const server = await EpServer.listen({ allowUnauthorized: true, port: 0, warehouse });

    try {
      const assembly = fileURLToPath(new URL("./bin/Release/net10.0/InteropServer.dll", import.meta.url));
      let stdout: string;
      try {
        ({ stdout } = await execFileAsync("dotnet", [assembly], {
          env: {
            ...process.env,
            ESIUR_INTEROP_CLIENT_ENDPOINT: `ws://127.0.0.1:${server.port}`,
            ESIUR_INTEROP_CLIENT_MODE: "ragged",
          },
          timeout: 15_000,
        }));
      } catch (error) {
        const details = error as Error & { stdout?: string; stderr?: string };
        throw new Error(`${details.message}\nstdout:\n${details.stdout ?? ""}\nstderr:\n${details.stderr ?? ""}`);
      }
      expect(stdout).toContain("ESIUR-DOTNET-RAGGED-PROPERTIES-OK");
      expect(stdout).toContain("ESIUR-DOTNET-RAGGED-ROWS-OK");
      expect(stdout).toContain("ESIUR-DOTNET-RAGGED-CALLS-OK");
      expect(stdout).toContain("ESIUR-DOTNET-RAGGED-OK");
    } finally {
      await server.close();
      await warehouse.close();
    }
  }, 20_000);

  it.each([
    ["", StreamingDeadlineResource, true],
    [", of a node without streams", DeadlineResource, false],
  ])("ends the calls of a C# client at their deadlines%s", async (_, Probe, streams) => {
    const warehouse = new Warehouse();
    warehouse.registerManager(new AllowAll(), true);
    await warehouse.put("sys", new MemoryStore());
    await warehouse.put("sys/deadline", new Probe());
    await warehouse.open();
    const server = await EpServer.listen({ allowUnauthorized: true, port: 0, warehouse });

    try {
      const assembly = fileURLToPath(new URL("./bin/Release/net10.0/InteropServer.dll", import.meta.url));
      let stdout: string;
      try {
        ({ stdout } = await execFileAsync("dotnet", [assembly], {
          env: {
            ...process.env,
            ESIUR_INTEROP_CLIENT_ENDPOINT: `ws://127.0.0.1:${server.port}`,
            ESIUR_INTEROP_CLIENT_MODE: "deadline",
          },
          timeout: 15_000,
        }));
      } catch (error) {
        const details = error as Error & { stdout?: string; stderr?: string };
        throw new Error(`${details.message}\nstdout:\n${details.stdout ?? ""}\nstderr:\n${details.stderr ?? ""}`);
      }
      expect(stdout).toContain("ESIUR-DOTNET-DEADLINE-EXCEEDED-OK");
      expect(stdout).toContain("ESIUR-DOTNET-DEADLINE-INTIME-OK");
      expect(stdout.includes("ESIUR-DOTNET-DEADLINE-STREAM-OK")).toBe(streams);
      expect(stdout).toContain("ESIUR-DOTNET-DEADLINE-OK");
    } finally {
      await server.close();
      await warehouse.close();
    }
  }, 20_000);
});
