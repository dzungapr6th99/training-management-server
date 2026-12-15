import type { NextConfig } from "next";

// Backend Python (src/main.py) được proxy động lúc runtime qua `src/app/api/[...path]/route.ts`
// bằng biến môi trường `BACKEND_URL` (tránh cố định URL lúc `pnpm build` trong Docker image).

const nextConfig: NextConfig = {
  // Xuất gói standalone tối gọn để stage runtime trong Dockerfile không cần mang theo toàn bộ node_modules/pnpm.
  // Windows chạy next start trực tiếp, không cần tạo symlink cho Docker.
  output: process.platform === "win32" ? undefined : "standalone",
  // Proxy mặc định cắt sau 30 s (socket hang up -> 500). Copilot gọi LLM (/api/v1/chat, /chat/resume) có lúc lâu hơn
  // (Gemini lúc tải cao: 50-70 s), nên nới lên 3 phút.
  experimental: { proxyTimeout: 180_000 },
};

export default nextConfig;
