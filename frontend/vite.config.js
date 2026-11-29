import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      // Forward API calls to the FastAPI backend.
      // Defaults target localhost (running `npm run dev` on the host);
      // inside docker-compose override with API_TARGET / HLS_TARGET.
      "/api": {
        target: process.env.API_TARGET || "http://localhost:8000",
        changeOrigin: true,
      },
      // HLS segments/playlist come straight from MediaMTX.
      // MediaMTX answers /hls/cam/index.m3u8 with a 302 to
      // /cam/index.m3u8?cookieCheck=1 — the "/cam" rule below makes sure
      // that redirect target is also proxied correctly.
      "/hls": {
        target: process.env.HLS_TARGET || "http://localhost:8888",
        changeOrigin: true,
        rewrite: (p) => p.replace(/^\/hls/, ""),
      },
      "/cam": {
        target: process.env.HLS_TARGET || "http://localhost:8888",
        changeOrigin: true,
      },
    },
  },
});
