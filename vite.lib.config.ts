import { defineConfig } from "vite";

export default defineConfig({ publicDir: false, build: { outDir: "dist/lib", emptyOutDir: true, lib: { entry: "src/index.ts", formats: ["es"], fileName: "gpu-pii" }, target: "es2022" } });
