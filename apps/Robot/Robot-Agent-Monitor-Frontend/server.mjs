// Production server for `npm run start`. `next start` keeps Node's default
// requestTimeout of 300 s, which answers 408 to any request whose body takes
// longer to arrive: an 11 GB VLA bundle over a 100 Mbps link needs ~16 min, so
// web uploads to /backend/api/vla/bundles could never finish. This server runs
// the same Next app with that timeout lifted (FRONTEND_REQUEST_TIMEOUT_MS, 0 = no
// limit). Header and keep-alive timeouts keep Node's defaults.
import { createServer } from "node:http";
import { readFileSync } from "node:fs";

process.env.NODE_ENV ??= "production";
const { default: next } = await import("next");

const settings = JSON.parse(
  readFileSync(new URL("./appsettings.json", import.meta.url), "utf8"),
);

function arg(name) {
  const i = process.argv.indexOf(`--${name}`);
  if (i >= 0 && i + 1 < process.argv.length) return process.argv[i + 1];
  const eq = process.argv.find((a) => a.startsWith(`--${name}=`));
  return eq ? eq.slice(name.length + 3) : undefined;
}

const hostname =
  arg("hostname") ?? process.env.FRONTEND_HOST ?? settings.FRONTEND_HOST;
const port = Number(
  arg("port") ?? process.env.FRONTEND_PORT ?? settings.FRONTEND_PORT,
);
const requestTimeout = Number(process.env.FRONTEND_REQUEST_TIMEOUT_MS ?? 0);
if (!Number.isSafeInteger(port) || port <= 0) {
  throw new Error(`invalid port: ${port}`);
}
if (!Number.isSafeInteger(requestTimeout) || requestTimeout < 0) {
  throw new Error("FRONTEND_REQUEST_TIMEOUT_MS must be an integer >= 0");
}

const app = next({ dev: false, hostname, port });
const handle = app.getRequestHandler();
await app.prepare();

// The timeout must be a createServer option: assigning server.requestTimeout
// afterwards leaves Node's 300 s check in place (Node 20).
const server = createServer({ requestTimeout }, (req, res) => handle(req, res));
server.listen(port, hostname, () => {
  console.log(
    `> Ready on http://${hostname}:${port} (requestTimeout ${requestTimeout || "off"})`,
  );
});
