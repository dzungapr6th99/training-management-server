/**
 * Chuyển một request tải lên (body là file) sang backend theo dòng, không đọc body vào bộ nhớ.
 *
 * Vì sao cần: proxy của rewrite `/api/:path*` (next.config.ts) chỉ giữ 10 MB đầu của body, còn gói tải lên lớn hơn nhiều
 * (checkpoint ~200 MB–1 GB, gói mô tả robot có mesh). Chuyển cả header đăng nhập Cloudflare và mã request để backend
 * biết ai gửi và nối được nhật ký.
 */
const backendUrl = process.env.BACKEND_URL ?? "http://localhost:8000";
const FORWARD = ["content-type", "content-length", "cf-access-jwt-assertion", "cookie", "x-request-id", "cf-ray", "x-role"];

export async function streamUpload(request: Request, backendPath: string): Promise<Response> {
  const url = new URL(request.url);
  const headers = new Headers();
  for (const h of FORWARD) {
    const v = request.headers.get(h);
    if (v) headers.set(h, v);
  }
  try {
    const res = await fetch(`${backendUrl}${backendPath}${url.search}`, {
      method: request.method,
      headers,
      body: request.body,
      duplex: "half", // Node fetch cần khi body là stream
    } as RequestInit & { duplex: "half" });
    return new Response(res.body, {
      status: res.status,
      headers: {
        "content-type": res.headers.get("content-type") ?? "application/json",
        "x-request-id": res.headers.get("x-request-id") ?? "",
      },
    });
  } catch {
    return Response.json({ detail: "Không gửi được file tới backend" }, { status: 502 });
  }
}
