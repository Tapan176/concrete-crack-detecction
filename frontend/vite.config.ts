import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// The build lands in ../web, which the FastAPI app serves.
export default defineConfig(({ command }) => ({
  base: command === "build" ? "/static/" : "/",
  plugins: [react()],
  build: { outDir: "../web", emptyOutDir: true },
  server: {
    // changeOrigin must stay false: the API refuses writes whose Origin and Host differ
    proxy: { "/api": { target: "http://127.0.0.1:8000", changeOrigin: false } },
  },
}));
