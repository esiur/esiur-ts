import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { builtinModules } from "node:module";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { build } from "tsup";
import ts from "typescript";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import tsupConfig from "../../tsup.config.js";

// React Native's bundler, Metro, resolves every `import()` and `require()` of a
// literal at build time, reached or not. It tolerates a missing module only
// where the call is inside a `try` (with `allowOptionalDependencies`, which
// Expo sets). One unguarded import of a Node module breaks every React Native
// app that imports esiur, so this checks what the real build ships.

interface Load {
  specifier: string;
  kind: "import()" | "require()" | "static";
  guarded: boolean;
  line: number;
}

const builtins = new Set(builtinModules);

function isNodeOnly(specifier: string): boolean {
  return specifier === "ws" || specifier.startsWith("node:") || builtins.has(specifier);
}

/**
 * Metro's own rule (`isOptionalDependency` in its collectDependencies): the
 * innermost block around the call, at most three statements up, is the `try`
 * block. A nested block or function body inside the `try` does not count, and
 * neither does `catch` or `finally`.
 */
function isGuarded(node: ts.Node): boolean {
  let statements = 0;
  for (let current = node; current && statements < 3; current = current.parent) {
    if (ts.isBlock(current))
      return ts.isTryStatement(current.parent) && current.parent.tryBlock === current;
    if (ts.isStatement(current)) statements++;
  }
  return false;
}

function nodeOnlyLoads(fileName: string, code: string): Load[] {
  const file = ts.createSourceFile(fileName, code, ts.ScriptTarget.ES2022, true, ts.ScriptKind.JS);
  const loads: Load[] = [];
  const add = (node: ts.Node, argument: ts.Node | undefined, kind: Load["kind"]) => {
    if (!argument || !ts.isStringLiteralLike(argument) || !isNodeOnly(argument.text)) return;
    loads.push({
      specifier: argument.text.replace(/^node:/, ""),
      kind,
      guarded: kind !== "static" && isGuarded(node),
      line: file.getLineAndCharacterOfPosition(node.getStart()).line + 1,
    });
  };
  const visit = (node: ts.Node): void => {
    if (ts.isCallExpression(node)) {
      if (node.expression.kind === ts.SyntaxKind.ImportKeyword)
        add(node, node.arguments[0], "import()");
      else if (ts.isIdentifier(node.expression) && node.expression.text === "require")
        add(node, node.arguments[0], "require()");
    } else if (ts.isImportDeclaration(node) || ts.isExportDeclaration(node)) {
      add(node, node.moduleSpecifier, "static");
    }
    ts.forEachChild(node, visit);
  };
  visit(file);
  return loads;
}

describe("the import check", () => {
  const guarded = (code: string) => nodeOnlyLoads("x.js", code).map((load) => load.guarded);

  it("accepts only a call directly inside a try block", () => {
    expect(guarded(`async () => { try { return await import("node:net"); } catch {} }`)).toEqual([true]);
    expect(guarded(`async () => { try { const a = await import("ws"); } finally {} }`)).toEqual([true]);
    expect(guarded(`try { require("http"); } catch {}`)).toEqual([true]);
  });

  it("rejects everything else", () => {
    expect(guarded(`import("ws").catch(() => {});`)).toEqual([false]);
    expect(guarded(`try {} catch { import("ws"); }`)).toEqual([false]);
    expect(guarded(`try {} catch {} finally { import("ws"); }`)).toEqual([false]);
    expect(guarded(`try { if (x) { import("ws"); } } catch {}`)).toEqual([false]);
    expect(guarded(`try { (() => { import("ws"); })(); } catch {}`)).toEqual([false]);
    expect(guarded(`import http from "http";`)).toEqual([false]);
    expect(guarded(`export * from "node:http";`)).toEqual([false]);
    expect(guarded(`const http = require("http");`)).toEqual([false]);
  });

  it("ignores modules that are not Node-only", () => {
    expect(guarded(`import react from "react"; import("./local.js");`)).toEqual([]);
  });
});

describe("the built package", () => {
  let outDir: string;

  // Build into a temporary directory with the package's own configuration, so a
  // stale or missing dist/ cannot hide a problem.
  beforeAll(async () => {
    outDir = mkdtempSync(join(tmpdir(), "esiur-build-"));
    await build({
      ...(tsupConfig as object),
      config: false,
      outDir,
      dts: false,
      sourcemap: false,
      silent: true,
    });
  }, 120_000);

  afterAll(() => rmSync(outDir, { recursive: true, force: true }));

  it.each(["index.js", "index.cjs"])("guards every Node-only import in %s", (name) => {
    const loads = nodeOnlyLoads(name, readFileSync(join(outDir, name), "utf8"));

    // Not vacuous: the four modules are still loaded somewhere.
    expect([...new Set(loads.map((load) => load.specifier))].sort()).toEqual([
      "crypto", "http", "net", "ws",
    ]);
    expect(
      loads
        .filter((load) => !load.guarded)
        .map((load) => `${name}:${load.line} ${load.kind} of "${load.specifier}" is outside a try block`),
    ).toEqual([]);
  });

  // An app often has the Node build of `ws` installed, if only because npm puts
  // it there for our optional peer. A guard does not help then: Metro finds it
  // and fails inside it, so the package tells Metro to leave `ws` out.
  it("leaves ws out of React Native bundles", () => {
    const manifest = JSON.parse(readFileSync(new URL("../../package.json", import.meta.url), "utf8"));
    expect(manifest["react-native"]).toEqual({ ws: false });
  });

  // The package is not `"sideEffects": false`. esbuild applies a package's `sideEffects` to the
  // package's own source while it bundles it, and with `false` it dropped the side-effect-only
  // import that installs Symbol.metadata: every decorated class of 4.0.0-preview.1 read as
  // undecorated once packed (test/package/run.mjs checks the tarball itself). Each entry stays one
  // file all the same, so no registration sits in a shared chunk a consumer's bundler could skip.
  it("is not marked free of side effects", () => {
    const manifest = JSON.parse(readFileSync(new URL("../../package.json", import.meta.url), "utf8"));
    expect(manifest.sideEffects).toBeUndefined();
  });

  it.each(["index.js", "index.cjs"])("installs Symbol.metadata in %s", (name) => {
    expect(readFileSync(join(outDir, name), "utf8")).toContain('defineProperty(Symbol, "metadata"');
  });

  it.each(["index.js", "react.js"])("keeps %s in one file", (name) => {
    const file = ts.createSourceFile(name, readFileSync(join(outDir, name), "utf8"), ts.ScriptTarget.ES2022, true, ts.ScriptKind.JS);
    const relative: string[] = [];
    const visit = (node: ts.Node): void => {
      const specifier =
        ts.isImportDeclaration(node) || ts.isExportDeclaration(node) ? node.moduleSpecifier
        : ts.isCallExpression(node) && node.expression.kind === ts.SyntaxKind.ImportKeyword ? node.arguments[0]
        : undefined;
      if (specifier && ts.isStringLiteralLike(specifier) && specifier.text.startsWith(".")) relative.push(specifier.text);
      ts.forEachChild(node, visit);
    };
    visit(file);
    expect(relative).toEqual([]);
  });

  it.each(["react.js", "react.cjs"])("loads no Node-only module in %s", (name) => {
    expect(nodeOnlyLoads(name, readFileSync(join(outDir, name), "utf8"))).toEqual([]);
  });
});
