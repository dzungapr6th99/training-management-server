import createClient from "openapi-fetch";

import type { components, paths } from "./schema";

/**
 * Client API có type, sinh từ openapi.json của backend (`npm run gen:api`).
 *
 * - Server Component: gọi thẳng backend (BACKEND_URL).
 * - Client Component (trình duyệt): gọi /api/... cùng origin, next.config.ts chuyển tiếp.
 *
 * Không tự viết type cho response: dùng `Schema<"...">` bên dưới, để đổi hợp đồng
 * ở backend là TypeScript báo lỗi ngay chỗ dùng.
 */
const baseUrl =
  typeof window === "undefined" ? (process.env.BACKEND_URL ?? "http://localhost:8000") : "";

export const api = createClient<paths>({ baseUrl });

// Server Component gọi thẳng backend nên không có cookie đăng nhập của người xem: gắn cookie của request đang render, để
// backend biết ai đang xem và chỉ trả dữ liệu người đó được thấy (spec 010). Trình duyệt tự gửi cookie qua proxy /api.
if (typeof window === "undefined") {
  api.use({
    async onRequest({ request }) {
      if (request.headers.has("cookie")) return request;
      try {
        const { cookies } = await import("next/headers");
        const header = (await cookies())
          .getAll()
          .map((c) => `${c.name}=${c.value}`)
          .join("; ");
        if (header) request.headers.set("cookie", header);
      } catch {
        // Ngoài một request (lúc build, script): không có cookie để gắn.
      }
      return request;
    },
  });
}

export type Schema<Name extends keyof components["schemas"]> = components["schemas"][Name];

/**
 * Lỗi backend trả về ({"detail": ...}) → câu để hiện cho người dùng.
 * `detail` có thể là chuỗi (400 / 404 / 409 / 503), danh sách lỗi kiểm dữ liệu của FastAPI (422:
 * `[{loc, msg}]`), hoặc object `{message, problems}` (409 không tương thích của app cũ).
 */
export function errorMessage(error: unknown, fallback = "Không gọi được backend"): string {
  if (!error || typeof error !== "object" || !("detail" in error)) return fallback;
  const detail = (error as { detail: unknown }).detail;
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    const parts = detail
      .map((d) => {
        if (!d || typeof d !== "object") return null;
        const { loc, msg } = d as { loc?: unknown; msg?: unknown };
        const field = Array.isArray(loc) ? loc.filter((p) => p !== "body").join(".") : "";
        return typeof msg === "string" ? (field ? `${field}: ${msg}` : msg) : null;
      })
      .filter((p): p is string => !!p);
    return parts.length > 0 ? `Dữ liệu không hợp lệ: ${parts.join("; ")}` : fallback;
  }
  if (detail && typeof detail === "object") {
    const { message, problems } = detail as { message?: unknown; problems?: unknown };
    const list = Array.isArray(problems) ? problems.filter((p): p is string => typeof p === "string") : [];
    if (typeof message === "string") return list.length > 0 ? `${message}: ${list.join("; ")}` : message;
  }
  return fallback;
}
