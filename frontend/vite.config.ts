import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// The UI talks to the FastAPI backend through /api (and /api/voice for the
// WebSocket), so the browser only ever sees one origin and no CORS is needed.
const API = process.env.VOICEGRAPH_API ?? "http://127.0.0.1:8000";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": {
        target: API,
        changeOrigin: true,
        ws: true,
        rewrite: (path) => path.replace(/^\/api/, ""),
      },
    },
  },
  test: {
    environment: "jsdom",
  },
});
