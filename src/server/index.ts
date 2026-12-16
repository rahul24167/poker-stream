import { createApp } from "./app.js";

const PORT = Number(process.env.PORT ?? 3000);
const HOST = process.env.HOST?.trim() || "0.0.0.0";
const app = createApp();

const server = app.listen(PORT, HOST, () => {
  console.log(`[poker-stream V0] Express server listening on http://${HOST}:${PORT}`);
});
server.on("error", (err) => {
  console.error("[poker-stream V0] Server startup error:", err);
  process.exit(1);
});
server.requestTimeout = 300_000;
server.headersTimeout = 60_000;

for (const sig of ["SIGTERM", "SIGINT"] as const) {
  process.on(sig, () => {
    server.close(() => process.exit(0));
    setTimeout(() => process.exit(0), 1500).unref();
  });
}
