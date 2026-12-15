import { execFile, spawn } from "node:child_process";
import { readdirSync, rmSync } from "node:fs";
import net from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";

const execFileAsync = promisify(execFile);
const port = await freePort();
// A second node on the same warehouse without session tokens (interop/session-token.test.ts).
const plainPort = await freePort();

await execFileAsync("dotnet", ["build", "interop/InteropServer.csproj", "-c", "Release"], {
  cwd: process.cwd(),
  maxBuffer: 10 * 1024 * 1024,
});

// FileProbe (interop/FileProbe.cs) keeps its files in a folder of its own under the temporary
// directory and leaves it; the folders this run's node made are removed when it exits.
const probeFolders = () => new Set(readdirSync(tmpdir()).filter((name) => name.startsWith("esiur-file-probe-")));
const foldersBefore = probeFolders();

const server = spawn("dotnet", ["interop/bin/Release/net10.0/InteropServer.dll"], {
  cwd: process.cwd(),
  env: { ...process.env, ESIUR_INTEROP_PORT: String(port), ESIUR_INTEROP_PLAIN_PORT: String(plainPort) },
  stdio: ["ignore", "pipe", "inherit"],
});

try {
  await waitForReady(server, port);
  const tests = spawn(
    process.execPath,
    ["node_modules/vitest/vitest.mjs", "run", "--config", "interop/vitest.config.ts"],
    {
    cwd: process.cwd(),
    env: { ...process.env, ESIUR_INTEROP_PORT: String(port), ESIUR_INTEROP_PLAIN_PORT: String(plainPort) },
    stdio: "inherit",
    },
  );
  const code = await new Promise((resolve) => tests.once("exit", resolve));
  if (code !== 0) process.exitCode = Number(code ?? 1);
} finally {
  const exited = new Promise((resolve) => server.once("exit", resolve));
  server.kill();
  await Promise.race([exited, new Promise((resolve) => setTimeout(resolve, 5000))]);
  for (const name of probeFolders())
    if (!foldersBefore.has(name)) rmSync(join(tmpdir(), name), { recursive: true, force: true });
}

function freePort() {
  return new Promise((resolve, reject) => {
    const listener = net.createServer();
    listener.once("error", reject);
    listener.listen(0, "127.0.0.1", () => {
      const address = listener.address();
      const selected = typeof address === "object" && address ? address.port : 0;
      listener.close((error) => error ? reject(error) : resolve(selected));
    });
  });
}

function waitForReady(process, expectedPort) {
  return new Promise((resolve, reject) => {
    let output = "";
    const timeout = setTimeout(() => reject(new Error("dotnet interop server did not start")), 15_000);
    process.once("exit", (code) => {
      clearTimeout(timeout);
      reject(new Error(`dotnet interop server exited with ${code}: ${output}`));
    });
    process.stdout.on("data", (chunk) => {
      output += chunk.toString();
      if (output.includes(`ESIUR-INTEROP-READY ${expectedPort}`)) {
        clearTimeout(timeout);
        resolve();
      }
    });
  });
}
