// Checks the package as a consumer gets it, not the source the other tests import: `npm pack`
// (which builds), the tarball unpacked into a scratch project, and the package used from there
// through every entry point, as Node ESM, as Node CommonJS, and bundled by Vite (Rollup) for the
// server and for the browser, so the consumer's own tree-shaking is exercised too.
//
// The scenario is the one a bundler or a `sideEffects` mistake breaks first: a resource class
// declared with the package's decorators in consumer code (compiled by TypeScript, as an
// application compiles it), served by a node, fetched over a connection, and its TypeDef
// decoded with its functions and properties. It caught the Symbol.metadata shim that the
// 4.0.0-preview.1 build dropped, which made every class read as undecorated.
//
// Offline: dependencies are linked from this repository's node_modules. Run with
// `npm run test:package`; `npm run check` runs it before the unit tests.

import { spawn, spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { gunzipSync } from "node:zlib";
import ts from "typescript";

const repo = resolve(dirname(fileURLToPath(import.meta.url)), "..", "..");
const scratch = mkdtempSync(join(tmpdir(), "esiur-packed-"));
const consumer = join(scratch, "consumer");
const failures = [];

function step(name) {
  process.stdout.write(`- ${name}\n`);
}

function check(condition, message) {
  if (!condition) failures.push(message);
}

/** Unpacks a .tgz written by npm pack: a gzipped ustar archive whose paths start with `package/`. */
function unpack(tarball, into) {
  const archive = gunzipSync(readFileSync(tarball));
  let offset = 0;
  while (offset + 512 <= archive.length) {
    const header = archive.subarray(offset, offset + 512);
    if (header.every((byte) => byte === 0)) break;
    const field = (start, length) => header.subarray(start, start + length).toString("utf8").replace(/\0.*$/s, "");
    const name = (field(345, 155) ? `${field(345, 155)}/` : "") + field(0, 100);
    const size = parseInt(field(124, 12).trim() || "0", 8);
    const type = field(156, 1) || "0";
    const body = archive.subarray(offset + 512, offset + 512 + size);
    offset += 512 + Math.ceil(size / 512) * 512;
    if (type !== "0") continue;
    const path = join(into, name.replace(/^package\//, ""));
    mkdirSync(dirname(path), { recursive: true });
    writeFileSync(path, body);
  }
}

function link(name) {
  const target = join(repo, "node_modules", name);
  const path = join(consumer, "node_modules", name);
  mkdirSync(dirname(path), { recursive: true });
  symlinkSync(target, path, "junction");
}

/** The consumer's code, compiled by TypeScript as an application would: standard decorators. */
function compile(source, module) {
  return ts.transpileModule(source, {
    compilerOptions: {
      target: ts.ScriptTarget.ES2022,
      module,
      useDefineForClassFields: true,
      esModuleInterop: true,
    },
  }).outputText;
}

const RESOURCE = `
import { Export, Record, Resource, t } from "esiur";

export class Badge extends Record {
  @Export(t.string) accessor label: unknown = null;
  @Export(t.i32) accessor level: unknown = null;
}

export class Greeter extends Resource {
  @Export(t.string) accessor greeting: string = "packed";

  @Export(t.string, [t.string])
  hello(who: string): string {
    return \`\${this.greeting} \${who}\`;
  }

  @Export(t.record, [t.i32])
  badge(level: number): Badge {
    const badge = new Badge();
    badge.label = this.greeting;
    badge.level = level;
    return badge;
  }
}
`;

const SERVER = `
import { EpServer, MemoryStore, Warehouse } from "esiur";
import { Badge, Greeter } from "./resource.js";

const warehouse = new Warehouse();
warehouse.getLocalTypeDefByType(Badge);
await warehouse.put("sys", new MemoryStore());
await warehouse.put("sys/greeter", new Greeter());
await warehouse.open();
const listener = await EpServer.listen({ port: 0, warehouse, allowUnauthorized: true });
console.log("PORT " + listener.port);
process.stdin.on("end", () => listener.close().then(() => process.exit(0)));
process.stdin.resume();
`;

// The checks every variant runs against the node, as a client.
const CLIENT = `
import { EpConnection, Warehouse } from "esiur";
import { EsiurProvider, useConnection } from "esiur/react";
import { Greeter } from "./resource.js";

export async function scenario(label: string, port: number): Promise<string[]> {
  const problems: string[] = [];
  const expect = (ok: boolean, what: string) => ok || problems.push(label + ": " + what);
  expect(typeof (Symbol as { metadata?: symbol }).metadata === "symbol", "Symbol.metadata is not installed");
  expect(typeof EsiurProvider === "function" && typeof useConnection === "function", "esiur/react has no EsiurProvider or useConnection");

  // The consumer's own decorated class, read locally.
  const local = new Warehouse().getTypeDef(Greeter);
  expect(local?.getFunctionByName("hello") != null, "the local TypeDef of a decorated class has no function hello");

  // The node's TypeDef, decoded on this side, and a call and a property through it.
  const client = await EpConnection.connect("ws://127.0.0.1:" + port, new Warehouse());
  try {
    const remote = (await client.get("sys/greeter")) as unknown as {
      typeDef: { getFunctionByName(name: string): unknown; getPropertyByName(name: string): unknown };
      call(name: string, ...args: unknown[]): PromiseLike<unknown>;
      getProperty(name: string): unknown;
    };
    expect(remote.typeDef.getFunctionByName("hello") != null, "the remote TypeDef has no function hello");
    expect(remote.typeDef.getPropertyByName("greeting") != null, "the remote TypeDef has no property greeting");
    expect((await remote.call("hello", "world")) === "packed world", "hello did not answer 'packed world'");
    expect(remote.getProperty("greeting") === "packed", "greeting did not read 'packed'");
    // A record comes back through the codec's record registration, with its fields.
    const badge = (await remote.call("badge", 3)) as { label?: unknown; level?: unknown } | null;
    expect(badge?.label === "packed" && Number(badge?.level) === 3, "the record came back without its fields");
  } catch (error) {
    problems.push(label + ": " + (error instanceof Error ? error.message : String(error)));
  } finally {
    client.close();
  }
  return problems;
}
`;

const RUN = (label) => `
import { scenario } from "./client.js";
scenario(${JSON.stringify(label)}, Number(process.env.ESIUR_PACKED_PORT)).then(
  (problems) => {
    for (const problem of problems) console.log("PROBLEM " + problem);
    process.exit(problems.length ? 1 : 0);
  },
  (error) => {
    console.log("PROBLEM ${label}: " + (error && error.stack || error));
    process.exit(1);
  },
);
`;

function runNode(file, port) {
  const result = spawnSync(process.execPath, [file], {
    cwd: consumer,
    env: { ...process.env, ESIUR_PACKED_PORT: String(port) },
    encoding: "utf8",
    timeout: 60_000,
  });
  const out = `${result.stdout ?? ""}${result.stderr ?? ""}`;
  for (const line of out.split(/\r?\n/)) if (line.startsWith("PROBLEM ")) failures.push(line.slice(8));
  if (result.status !== 0 && !/PROBLEM /.test(out)) failures.push(`${file} exited with ${result.status}:\n${out}`);
}

/** Occurrences of a string in a text. */
function count(text, literal) {
  return text.split(literal).length - 1;
}

let server;
try {
  step(`packing into ${scratch}`);
  const pack = spawnSync("npm", ["pack", "--pack-destination", scratch, "--silent"], {
    cwd: repo,
    encoding: "utf8",
    shell: process.platform === "win32",
  });
  if (pack.status !== 0) throw new Error(`npm pack failed:\n${pack.stdout}${pack.stderr}`);
  const tarball = join(scratch, readdirSync(scratch).find((name) => name.endsWith(".tgz")));

  step("unpacking into a scratch project");
  unpack(tarball, join(consumer, "node_modules", "esiur"));
  for (const name of ["ws", "react", "vite"]) link(name);
  writeFileSync(join(consumer, "package.json"), JSON.stringify({ name: "consumer", private: true, type: "module" }));

  // ESM, compiled by TypeScript.
  const esm = join(consumer, "esm");
  mkdirSync(esm);
  writeFileSync(join(esm, "resource.js"), compile(RESOURCE, ts.ModuleKind.ESNext));
  writeFileSync(join(esm, "server.js"), compile(SERVER, ts.ModuleKind.ESNext));
  writeFileSync(join(esm, "client.js"), compile(CLIENT, ts.ModuleKind.ESNext));
  writeFileSync(join(esm, "run.js"), RUN("Node ESM"));

  // CommonJS, compiled by TypeScript.
  const cjs = join(consumer, "cjs");
  mkdirSync(cjs);
  writeFileSync(join(cjs, "package.json"), JSON.stringify({ type: "commonjs" }));
  writeFileSync(join(cjs, "resource.js"), compile(RESOURCE, ts.ModuleKind.CommonJS));
  writeFileSync(join(cjs, "client.js"), compile(CLIENT, ts.ModuleKind.CommonJS));
  writeFileSync(join(cjs, "run.js"), compile(RUN("Node CommonJS"), ts.ModuleKind.CommonJS));

  // TypeScript sources for Vite, which transforms and bundles them itself.
  const src = join(consumer, "src");
  mkdirSync(src);
  writeFileSync(join(src, "resource.ts"), RESOURCE);
  writeFileSync(join(src, "client.ts"), CLIENT);
  writeFileSync(join(src, "ssr.ts"), RUN("Vite SSR bundle"));
  writeFileSync(join(src, "web.ts"), RUN("Vite browser bundle"));

  step("type-checking the consumer's code against the package's declarations");
  const program = ts.createProgram([join(src, "client.ts"), join(src, "resource.ts")], {
    target: ts.ScriptTarget.ES2022,
    module: ts.ModuleKind.ESNext,
    moduleResolution: ts.ModuleResolutionKind.Bundler,
    strict: true,
    noEmit: true,
    skipLibCheck: true,
    types: [],
    typeRoots: [join(repo, "node_modules", "@types")],
  });
  for (const diagnostic of ts.getPreEmitDiagnostics(program))
    failures.push(`types: ${ts.flattenDiagnosticMessageText(diagnostic.messageText, "\n")}`);

  step("starting a node from the package (Node ESM)");
  server = spawn(process.execPath, [join(esm, "server.js")], { cwd: consumer, stdio: ["pipe", "pipe", "inherit"] });
  const port = await new Promise((resolvePort, reject) => {
    let text = "";
    server.stdout.on("data", (chunk) => {
      text += chunk;
      const match = /PORT (\d+)/.exec(text);
      if (match) resolvePort(Number(match[1]));
    });
    server.on("exit", (code) => reject(new Error(`The node exited with ${code} before it listened:\n${text}`)));
  });

  step("Node ESM");
  runNode(join(esm, "run.js"), port);
  step("Node CommonJS");
  runNode(join(cjs, "run.js"), port);

  const { build } = await import(new URL(`file:///${join(consumer, "node_modules", "vite", "dist", "node", "index.js").replace(/\\/g, "/")}`).href);
  const quiet = { root: consumer, logLevel: "error", configFile: false };

  step("Vite SSR bundle, the package bundled and tree-shaken");
  await build({
    ...quiet,
    ssr: { noExternal: ["esiur"], external: ["ws"] },
    build: { ssr: "src/ssr.ts", outDir: "dist-ssr", minify: false },
  });
  runNode(join(consumer, "dist-ssr", "ssr.js"), port);

  step("Vite browser bundle");
  await build({
    ...quiet,
    build: {
      outDir: "dist-web",
      minify: true,
      lib: { entry: "src/web.ts", formats: ["es"], fileName: "web" },
      rollupOptions: { external: ["ws"] },
    },
  });
  // By name: Vite also writes a chunk for Node's built-in modules, which Linux lists first.
  const web = "web.js";
  const bundle = readFileSync(join(consumer, "dist-web", web), "utf8");
  step(`  ${web}: ${bundle.length} bytes`);
  check(bundle.includes('"metadata"') && bundle.includes("Symbol.metadata"), "Vite browser bundle: the Symbol.metadata shim was tree-shaken away");
  // A literal of the core, as often in the bundle as in the package's own core: one copy.
  const marker = "Connection is not available while the transport reconnects.";
  const inCore = count(readFileSync(join(consumer, "node_modules", "esiur", "dist", "index.js"), "utf8"), marker);
  const inBundle = count(bundle, marker);
  check(
    inCore > 0 && inBundle === inCore,
    `Vite browser bundle: the core is in it ${inBundle / Math.max(inCore, 1)} times, not once (esiur/react must use the same copy)`,
  );
  // Node 22 has a WebSocket global, as a browser has: the browser bundle runs here as it is.
  if (typeof WebSocket === "function") runNode(join(consumer, "dist-web", web), port);
  else step("  (not run: this Node has no WebSocket global)");
} catch (error) {
  failures.push(error instanceof Error ? error.stack ?? error.message : String(error));
} finally {
  if (server) {
    server.stdin.end();
    await new Promise((resolveExit) => {
      const timer = setTimeout(() => {
        server.kill();
        resolveExit();
      }, 5_000);
      server.on("exit", () => {
        clearTimeout(timer);
        resolveExit();
      });
    });
  }
  rmSync(scratch, { recursive: true, force: true });
}

if (failures.length > 0) {
  console.error(`\nThe packed package failed ${failures.length} check(s):`);
  for (const failure of failures) console.error(`  ${failure}`);
  process.exit(1);
}
console.log("\nThe packed package passed every check.");
