import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { parseEndpointUrl } from "../../src/net/endpointUrl.js";
import { literalAddressOf } from "../../src/net/ipAddress.js";
import { TcpSocket } from "../../src/net/sockets/TcpSocket.js";
import { EpConnection } from "../../src/protocol/EpConnection.js";
import { EpServer } from "../../src/protocol/EpServer.js";
import { normalizeEsiurEndpoint } from "../../src/protocol/EpProtocol.js";
import { Warehouse } from "../../src/resource/Warehouse.js";

const PlatformURL = globalThis.URL;

/** `URL` as Chrome had it before 130: a scheme it does not know has a path, and no host or port. */
class OlderURL extends PlatformURL {
  private get opaque(): boolean {
    return !/^(?:https?|wss?|ftp|file):$/.test(super.protocol);
  }
  override get hostname(): string {
    return this.opaque ? "" : super.hostname;
  }
  override get host(): string {
    return this.opaque ? "" : super.host;
  }
  override get port(): string {
    return this.opaque ? "" : super.port;
  }
  override set port(value: string) {
    if (!this.opaque) super.port = value;
  }
  override get pathname(): string {
    return this.opaque ? super.href.slice(super.protocol.length).replace(/[?#].*$/s, "") : super.pathname;
  }
}

/** What `URL` says of an address: its parts, and the whole with port 51018. */
function byPlatform(value: string): unknown {
  try {
    const url = new PlatformURL(value);
    const { protocol, hostname, port, pathname } = url;
    url.port = "51018";
    return { protocol, hostname, port, pathname, href: hostname && url.href };
  } catch {
    return "invalid";
  }
}

function byParser(value: string): unknown {
  try {
    const { protocol, hostname, port, pathname, withPort } = parseEndpointUrl(value);
    return { protocol, hostname, port, pathname, href: hostname && withPort(51018) };
  } catch {
    return "invalid";
  }
}

const REST = [
  "//127.0.0.1:5197", "//127.0.0.1:5197/", "//Host.example/sys/a b", "//h", "//h?x=1", "//h#f", "//h/?", "//h/#",
  "//h/a?q r'#z `", "//[::1]", "//[::1]:5/a", "//[2001:DB8:0::1]:80/x", "//[::ffff:1.2.3.4]:1/", "//[zz]/",
  "//[::1", "//[::1]x", "//[]", "//[fe80::1%25eth0]:1/", "//::1/", "//u:p@h:1/x", "//u@v@h/", "//u:@h", "//:p@h",
  "//:@h", "//@h/", "//u@/", "//@", "//:80/", "//h:/x", "//h:0/x", "//h:0080/", "//h:65535", "//h:65536", "//h:-1",
  "//h:a/x", "//h:1:2", "//", "///x", "x", "/h/x", "", "//a b/", "//a^b/", "//a|b", "//a<b", "//a%zz", "//%41b/",
  "//\u00e9.com/\u00e9/\ud83d\ude00", "//h/\ud800", "//h/%zz", "//h/a/../b", "//h/a/..", "//h/.",
  "//h/./%2e%2E/b/", "//h/a//../b", "//h\\x", "//h/a\\b", "//h/a\tb", "//h\n:1", "//h/\"<>`{}|",
];

describe("parseEndpointUrl", () => {
  it.each(["ep:", "eps:", "tcp:", "EP:", " ep:", "ws:", "wss:", "http:", "https:"])(
    "reads %s addresses as a current URL does",
    (scheme) => {
      for (const rest of REST) {
        const value = `${scheme}${rest}`;
        expect({ value, parsed: byParser(value) }).toEqual({ value, parsed: byPlatform(value) });
      }
    },
  );

  it("keeps the root for a dot segment that leaves it, where Node gives an empty path", () => {
    expect(parseEndpointUrl("ep://h/..").pathname).toBe("/");
  });

  it.each(["", "sys/greeter", "/sys", "127.0.0.1:80", "1ep://h", "://h"])("refuses %j", (value) => {
    expect(() => parseEndpointUrl(value)).toThrow(TypeError);
  });
});

describe("on an engine whose URL has no host for schemes it does not know", () => {
  beforeEach(() => void vi.stubGlobal("URL", OlderURL));
  afterEach(() => void vi.unstubAllGlobals());

  it("is simulated", () => {
    const url = new URL("eps://host:1/path");
    expect([url.hostname, url.port, url.pathname]).toEqual(["", "", "//host:1/path"]);
    expect(new URL("ws://host:1/path").hostname).toBe("host");
  });

  it("parses the same parts", () => {
    for (const rest of REST) expect(byParser(`ep:${rest}`)).toEqual(byPlatform(`ep:${rest}`));
  });

  it("normalizes endpoints", () => {
    expect(normalizeEsiurEndpoint("ep://127.0.0.1:5197")).toBe("ep://127.0.0.1:5197");
    expect(normalizeEsiurEndpoint("eps://host/sys/a")).toBe("eps://host:51018/sys/a");
    expect(normalizeEsiurEndpoint("ep://[::1]/sys/a")).toBe("ep://[::1]:51018/sys/a");
    expect(normalizeEsiurEndpoint("wss://host/a")).toBe("wss://host:51018/a");
    for (const value of ["ep://", "ep:///a", "ep:a", "ep://:80", "ep://a b", "ep://h:70000", "a"])
      expect(() => normalizeEsiurEndpoint(value)).toThrow(/Invalid EP endpoint/);
    expect(() => normalizeEsiurEndpoint("ep://h:0")).toThrow(/1 through 65535/);
  });

  it("finds the literal address of a host", () => {
    expect(literalAddressOf("ep://10.0.0.1:1/a")).toBe("10.0.0.1");
    expect(literalAddressOf("eps://[::1]:1")).toBe("[::1]");
    expect(literalAddressOf("ep://host:1")).toBeNull();
  });

  it.each([
    ["ep://127.0.0.1:5197/sys/a%20b", "ws://127.0.0.1:5197"],
    ["eps://host/sys", "wss://host:51018"],
    ["ep://[::1]:9", "ws://[::1]:9"],
    ["tcp://host:9", "tcp://host:9"],
  ])("Warehouse.get dials %s at %s", async (address, socketUrl) => {
    const connect = vi.spyOn(EpConnection, "connect").mockRejectedValue(new Error("not dialled"));
    try {
      await expect(new Warehouse().get(address)).rejects.toThrow("not dialled");
      expect(connect.mock.calls[0][0]).toBe(socketUrl);
    } finally {
      connect.mockRestore();
    }
  });

  it("connects to a server by its ep address", async () => {
    const server = await EpServer.listen({ allowUnauthorized: true, port: 0, warehouse: new Warehouse() });
    try {
      const client = await new Warehouse().get(`ep://127.0.0.1:${server.port}`);
      expect(client).toBeInstanceOf(EpConnection);
      (client as EpConnection).close();
    } finally {
      await server.close();
    }
  });

  it("dials tcp addresses", async () => {
    const { createServer } = await import("node:net");
    const server = createServer((peer) => peer.destroy());
    await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
    const socket = new TcpSocket();
    try {
      expect(await socket.connect(`tcp://127.0.0.1:${(server.address() as { port: number }).port}`)).toBe(true);
      await expect(new TcpSocket().connect("tcp://127.0.0.1")).rejects.toThrow(/Invalid TCP URL/);
    } finally {
      socket.destroy();
      server.close();
    }
  });
});
