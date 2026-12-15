// Streams VLA bundle uploads to the agent. The `/backend/:path*` rewrite in
// next.config.ts clones request bodies through memory and cuts them at 10 MB,
// which breaks multi-GB bundles; this static route is matched before that rewrite
// and pipes the body straight through. Other `/backend/api/vla/bundles/{id}`
// requests still use the rewrite.
import { request as httpRequest } from "node:http";
import { request as httpsRequest } from "node:https";
import { Readable } from "node:stream";
import { pipeline } from "node:stream/promises";
import settings from "../../../../../../appsettings.json";

export const dynamic = "force-dynamic";
export const runtime = "nodejs";

const target = (process.env.BACKEND_URL ?? settings.BACKEND_URL).replace(
  /\/$/,
  "",
);
const forwarded = ["content-type", "content-length", "authorization", "origin"];

function headers(request: Request) {
  const out = new Headers();
  for (const name of forwarded) {
    const value = request.headers.get(name);
    if (value) out.set(name, value);
  }
  return out;
}

async function relay(response: Response) {
  return new Response(response.body, {
    status: response.status,
    headers: {
      "content-type":
        response.headers.get("content-type") ?? "application/json",
      "cache-control": "no-store",
    },
  });
}

function unavailable() {
  return Response.json(
    { message: "Robot agent backend is unreachable" },
    { status: 502 },
  );
}

export async function GET(request: Request) {
  try {
    return await relay(
      await fetch(`${target}/api/vla/bundles`, {
        headers: headers(request),
        cache: "no-store",
      }),
    );
  } catch {
    return unavailable();
  }
}

export async function POST(request: Request) {
  if (!request.body) {
    return Response.json({ message: "Missing upload body" }, { status: 400 });
  }
  const url = new URL(`${target}/api/vla/bundles`);
  const send = url.protocol === "https:" ? httpsRequest : httpRequest;
  const body = Readable.fromWeb(
    request.body as Parameters<typeof Readable.fromWeb>[0],
  );
  try {
    // The framework's fetch wrapper can retain the upload under development
    // instrumentation. Pipe directly to the backend with backpressure.
    return await new Promise<Response>((resolve, reject) => {
      const upstream = send(
        url,
        {
          method: "POST",
          headers: Object.fromEntries(headers(request)),
          signal: request.signal,
        },
        (response) => {
          resolve(
            new Response(Readable.toWeb(response) as ReadableStream, {
              status: response.statusCode ?? 502,
              headers: {
                "content-type":
                  response.headers["content-type"] ?? "application/json",
                "cache-control": "no-store",
              },
            }),
          );
        },
      );
      pipeline(body, upstream).catch(reject);
    });
  } catch {
    return unavailable();
  }
}
