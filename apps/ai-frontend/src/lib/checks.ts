import type { Schema } from "@/lib/api/client";
import type { TagTone } from "@/components/app/Tag";

/**
 * Cổng vào: nhãn và tone của kết luận / từng bước. Kết luận do backend tính (`src/services/verdict.py`) từ quy trình kiểm tra đã
 * chọn; ở đây chỉ chọn chữ và màu để hiện.
 */
export type TestFlow = Schema<"TestFlow">;
export type CheckRun = Schema<"CheckRun">;

export const VERDICT: Record<string, { label: string; tone: TagTone }> = {
  running: { label: "Đang kiểm", tone: "info" },
  ready: { label: "Sẵn sàng thử thật", tone: "pass" },
  not_ready: { label: "Chưa sẵn sàng", tone: "fail" },
  needs_evidence: { label: "Cần thêm bằng chứng", tone: "warn" },
};

export const STEP: Record<string, { label: string; tone: TagTone }> = {
  pass: { label: "Đạt", tone: "pass" },
  warn: { label: "Cảnh báo", tone: "warn" },
  fail: { label: "Không đạt", tone: "fail" },
  running: { label: "Đang chạy", tone: "info" },
  not_run: { label: "Chưa chạy", tone: "neutral" },
  unavailable: { label: "Chưa chạy được", tone: "warn" },
};

export function checkHref(id: string): string {
  return `/checks/${encodeURIComponent(id)}`;
}

/** Từng bước của một quy trình kiểm tra, đúng số backend dùng, để người dùng đọc trước khi bấm kiểm. */
export function flowSteps(r: TestFlow): { name: string; text: string; required: boolean }[] {
  const sim = r.sim;
  const g2 = r.gate2;
  const maxFails = sim.episodes - sim.min_pass;
  return [
    { name: "Kiểm tra tĩnh", text: "các kiểm cấu hình triển khai, vài giây, không sim", required: true },
    {
      name: "Test sim",
      text:
        `${sim.episodes} seed cố định từ ${sim.seed_start ?? 100000}, cần đạt ≥ ${sim.min_pass}/${sim.episodes}` +
        (sim.early_stop ? ` · dừng sớm ở lần hỏng thứ ${maxFails + 1}` : " · chạy hết"),
      required: true,
    },
    g2.required
      ? {
          name: "Kiểm tra trên thiết bị",
          text: `bản ONNX trên Jetson, ${g2.episodes} seed: đạt ≥ ${Math.round((g2.min_rate ?? 0.8) * 100)}% và p95 ≤ ${g2.max_p95_ms ?? 200} ms`,
          required: true,
        }
      : { name: "Kiểm tra trên thiết bị", text: "quy trình này không có bước này", required: false },
    {
      name: "Kết luận",
      text: r.can_be_ready === false ? "tốt nhất là “cần thêm bằng chứng” (quy trình thử nhanh)" : "sẵn sàng / chưa / cần thêm bằng chứng",
      required: true,
    },
  ];
}
