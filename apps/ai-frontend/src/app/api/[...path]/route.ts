/**
 * Runtime proxy `/api/:path*` -> `${BACKEND_URL}/api/:path*`.
 *
 * Dùng Route Handler thay cho `rewrites()` trong `next.config.ts` vì `rewrites()`
 * bị Next.js cố định `BACKEND_URL` ngay lúc `pnpm build`, khiến cùng 1 Docker image
 * không thể đổi `BACKEND_URL` qua biến môi trường khi deploy (Render, Railway...).
 */

export const dynamic = "force-dynamic";

const HOP_BY_HOP_REQ = new Set([
  "host",
  "connection",
  "keep-alive",
  "proxy-authenticate",
  "proxy-authorization",
  "te",
  "trailer",
  "transfer-encoding",
  "upgrade",
]);

const HOP_BY_HOP_RES = new Set([
  "connection",
  "keep-alive",
  "proxy-authenticate",
  "proxy-authorization",
  "te",
  "trailer",
  "transfer-encoding",
  "upgrade",
  "content-encoding",
  "content-length",
]);

async function proxy(
  request: Request,
  context: { params: Promise<{ path: string[] }> },
): Promise<Response> {
  const { path } = await context.params;
  const backendBase = (process.env.BACKEND_URL ?? "http://localhost:8000").replace(/\/+$/, "");
  const reqUrl = new URL(request.url);
  const targetUrl = `${backendBase}/api/${path.join("/")}${reqUrl.search}`;

  const reqHeaders = new Headers();
  request.headers.forEach((value, key) => {
    if (!HOP_BY_HOP_REQ.has(key.toLowerCase())) {
      reqHeaders.set(key, value);
    }
  });

  const hasBody = request.method !== "GET" && request.method !== "HEAD";
  const init: RequestInit & { duplex?: "half" } = {
    method: request.method,
    headers: reqHeaders,
    redirect: "manual",
  };
  if (hasBody && request.body) {
    init.body = request.body;
    init.duplex = "half";
  }

  let upstream: Response;
  try {
    upstream = await fetch(targetUrl, init);
  } catch {
    return Response.json({ detail: "Không kết nối được backend" }, { status: 502 });
  }

  const resHeaders = new Headers();
  upstream.headers.forEach((value, key) => {
    const lower = key.toLowerCase();
    if (!HOP_BY_HOP_RES.has(lower) && lower !== "set-cookie") {
      resHeaders.set(key, value);
    }
  });
  const setCookies =
    typeof upstream.headers.getSetCookie === "function" ? upstream.headers.getSetCookie() : [];
  for (const cookie of setCookies) {
    resHeaders.append("set-cookie", cookie);
  }

  return new Response(upstream.body, {
    status: upstream.status,
    statusText: upstream.statusText,
    headers: resHeaders,
  });
}

export const GET = proxy;
export const POST = proxy;
export const PUT = proxy;
export const PATCH = proxy;
export const DELETE = proxy;
export const HEAD = proxy;
export const OPTIONS = proxy;

