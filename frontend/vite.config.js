import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      // Forward API calls to the FastAPI backend
      "/api": {
        target: "http://localhost:8000",
        changeOrigin: true,
      },
      // HLS segments/playlist come straight from MediaMTX
      "/hls": {
        target: "http://localhost:8888",
        changeOrigin: true,
        rewrite: (p) => p.replace(/^\/hls/, ""),
      },
    },
  },
});
