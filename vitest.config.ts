import { fileURLToPath } from "node:url";
import { defineConfig } from "vitest/config";

export default defineConfig({
  // `esiur/react` imports the core by the package's name (see tsup.config.ts).
  resolve: {
    alias: [{ find: /^esiur$/, replacement: fileURLToPath(new URL("./src/index.ts", import.meta.url)) }],
  },
  esbuild: {
    target: "es2022",
  },
  test: {
    include: ["test/**/*.test.ts", "src/**/*.test.ts"],
    environment: "node",
  },
});
