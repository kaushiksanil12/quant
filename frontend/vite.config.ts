import { defineConfig } from "vitest/config";
import { loadEnv } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, ".", "");
  const apiTarget = env.VITE_API_TARGET ?? "http://127.0.0.1:8000";
  const coverageMin = Number(env.COVERAGE_MIN ?? "45");

  return {
    plugins: [react()],
    server: {
      host: "127.0.0.1",
      port: 5173,
      strictPort: true,
      proxy: {
        "/api": {
          target: apiTarget,
          changeOrigin: true,
          rewrite: (path) => path.replace(/^\/api/, ""),
        },
      },
    },
    test: {
      environment: "jsdom",
      globals: true,
      setupFiles: ["./src/test/setup.ts"],
      include: ["src/**/*.test.{ts,tsx}"],
      css: true,
      coverage: {
        provider: "v8",
        reporter: ["text", "json-summary"],
        include: ["src/utils/**", "src/store/**", "src/components/**"],
        exclude: ["src/**/*.test.{ts,tsx}", "src/test/**"],
        thresholds: {
          lines: coverageMin,
          functions: coverageMin,
          statements: coverageMin,
          branches: Math.max(0, coverageMin - 10),
        },
      },
    },
  };
});
