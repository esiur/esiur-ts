import { describe, expect, it } from "vitest";
import { ExceptionCode } from "../src/core/ExceptionCode.js";
import { stringToBytes } from "../src/data/DC.js";
import { EpConnection } from "../src/protocol/EpConnection.js";
import type { EpResource, PropertyWriteFailure } from "../src/protocol/EpResource.js";
import { Warehouse } from "../src/resource/Warehouse.js";
import { AuthenticationMode } from "../src/security/AuthenticationMode.js";
import {
  IdentityPassword,
  PasswordAuthenticationProvider,
} from "../src/security/providers/index.js";

/**
 * What a TypeScript client sees of the C# node's behaviour on the mail-port branch: a property it
 * may not read, the texts of failed calls and attaches, many references at once, refused writes,
 * links and a refused Login (interop/ArgumentProbe.cs, interop/LoginProbe.cs).
 */
describe("client-visible behaviour of the C# node: TS client → C# Esiur server", () => {
  const configuredPort = process.env.ESIUR_INTEROP_PORT;
  const endpoint = configuredPort == null ? "ws://127.0.0.1" : `ws://127.0.0.1:${configuredPort}`;

  type Probe = EpResource & Record<string, any>;

  async function attach(path = "sys/args"): Promise<{ client: EpConnection; probe: Probe }> {
    const client = await EpConnection.connect(endpoint, new Warehouse());
    const probe = (await client.get(path)) as unknown as Probe;
    return { client, probe };
  }

  it("receives null for a property the session may not read", async () => {
    const { client, probe } = await attach();
    try {
      expect(probe.Secret).toBeNull();
      expect(probe.Locked).toBe(1);
    } finally {
      client.close();
    }
  });

  it("reports the link the node gives a resource", async () => {
    const { client, probe } = await attach();
    try {
      // The node's link starts with the store name, once.
      expect(probe.link).toBe("sys/args");
      const children = (await probe.Children()) as Probe[];
      expect(children[3]!.link).toBe("sys/args/children/3");
    } finally {
      client.close();
    }
  });

  it("surfaces the text of a failed call without the arguments", async () => {
    const { client, probe } = await attach();
    try {
      const error = await Promise.resolve(probe.Fail("no mailbox")).then(
        () => undefined,
        (reason: unknown) => reason as { message: string; code: number },
      );
      expect(error).toBeDefined();
      expect(error!.message).not.toMatch(/^Arguments:/);
      expect(error!.message).toContain("no mailbox");
    } finally {
      client.close();
    }
  });

  it("fails the attach of a resource whose getter throws, with the node's text", async () => {
    const client = await EpConnection.connect(endpoint, new Warehouse());
    try {
      await expect(Promise.resolve(client.get("sys/broken"))).rejects.toMatchObject({
        code: ExceptionCode.GeneralFailure,
        message: expect.stringContaining("Property `Value` of `sys/broken` could not be read."),
      });
    } finally {
      client.close();
    }
  });

  it("takes more references in one reply than the pending attach limit", async () => {
    const { client, probe } = await attach();
    try {
      const children = (await probe.Children()) as Probe[];
      expect(children).toHaveLength(200);
      expect(children.map((child) => child.Index)).toEqual([...Array(200).keys()]);
      expect(children[0]!.Next.Index).toBe(1);
      // Attached one by one, in parallel, beyond the limit of 128 pending.
      const again = await Promise.all(children.map((child) => client.attach(child.instanceId)));
      expect(again).toHaveLength(200);
    } finally {
      client.close();
    }
  });

  it("rolls back a write the node refuses and reports why", async () => {
    const { client, probe } = await attach();
    try {
      const failures: PropertyWriteFailure[] = [];
      probe.propertyWriteFailed.add((failure: PropertyWriteFailure) => failures.push(failure));

      await probe.setProperty("Level", 7);
      expect(probe.Level).toBe(7);

      await expect(probe.setProperty("Locked", 5)).rejects.toBeDefined();
      expect(probe.Locked).toBe(1);

      await probe.setProperty("Guarded", 3);
      probe.Guarded = -1; // optimistic: shows -1 until the node's answer
      expect(probe.Guarded).toBe(-1);
      await waitFor(() => failures.length === 2);
      expect(probe.Guarded).toBe(3);
      expect(failures.map((failure) => failure.name)).toEqual(["Locked", "Guarded"]);
    } finally {
      client.close();
    }
  });

  describe("a Login the node refuses", () => {
    class Account extends PasswordAuthenticationProvider {
      constructor(private readonly identity: string) {
        super();
      }
      override getSelfIdentityAndCredential(): IdentityPassword {
        return new IdentityPassword(this.identity, stringToBytes("interop password"));
      }
      override getSelfCredential(): Uint8Array {
        return stringToBytes("interop password");
      }
    }

    const open = (identity: string) =>
      EpConnection.open(endpoint, {
        autoReconnect: true,
        reconnectBackoff: { initialDelay: 20, jitter: 0 },
        authenticationMode: AuthenticationMode.InitializerIdentity,
        identity,
        authenticationProvider: new Account(identity),
      });

    it("accepts an account whose Login is accepted", async () => {
      const client = open("accepted");
      try {
        await client.untilReady();
        expect(client.state).toBe("ready");
      } finally {
        client.close();
      }
    });

    it("ends in authFailed, as wrong credentials do, and does not retry", async () => {
      const client = open("refused");
      try {
        await expect(client.untilReady()).rejects.toMatchObject({
          code: ExceptionCode.AccessDenied,
        });
        expect(client.state).toBe("authFailed");
        await new Promise((resolve) => setTimeout(resolve, 200));
        expect(client.state).toBe("authFailed");
        expect(client.reconnectAttempt).toBe(0);
      } finally {
        client.close();
      }
    });
  });
});

async function waitFor(predicate: () => boolean, timeoutMs = 3_000): Promise<void> {
  const startedAt = Date.now();
  while (!predicate()) {
    if (Date.now() - startedAt >= timeoutMs) throw new Error("waitFor timed out");
    await new Promise((resolve) => setTimeout(resolve, 10));
  }
}
