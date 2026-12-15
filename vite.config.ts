import path from "node:path";
import { defineConfig, type Plugin } from "vite";

function overlayRewritePlugin(): Plugin {
  return {
    name: "overlay-clean-url",
    configureServer(server) {
      server.middlewares.use((req, _res, next) => {
        if (req.url === "/overlay" || req.url?.startsWith("/overlay?")) {
          req.url = req.url.replace(/^\/overlay/, "/overlay.html");
        }
        next();
      });
    },
  };
}

export default defineConfig({
  root: "src/client",
  plugins: [overlayRewritePlugin()],
  build: {
    outDir: "../../dist/client",
    emptyOutDir: true,
    rollupOptions: {
      input: {
        main: path.resolve(__dirname, "src/client/index.html"),
        overlay: path.resolve(__dirname, "src/client/overlay.html"),
      },
    },
  },
  server: {
    host: true,
    port: 5173,
    proxy: {
      "/api": {
        target: "http://127.0.0.1:3000",
        timeout: 300_000,
        proxyTimeout: 300_000,
      },
      "/auth": {
        target: "http://127.0.0.1:3000",
      },
      "/login": {
        target: "http://127.0.0.1:3000",
      },
    },
  },
});
