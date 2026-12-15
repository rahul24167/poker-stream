import { createApp } from "./app.js";

const PORT = Number(process.env.PORT ?? 3000);
const app = createApp();

const server = app.listen(PORT, () => {
  console.log(`[poker-stream V0] Express server listening on http://localhost:${PORT}`);
});
server.requestTimeout = 300_000;
server.headersTimeout = 60_000;
