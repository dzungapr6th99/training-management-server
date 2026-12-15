import type { TagTone } from "@/components/app";

/**
 * Nhãn hiển thị cho protocol đánh giá theo nhiễu và báo cáo FR3 (spec 003, `src/models/eval_protocol.py`).
 * Chỉ đổi mã sang chữ; mọi số (tỉ lệ, Wilson, mức sụt so với suite chuẩn, trung bình nhóm) lấy nguyên từ backend.
 */

export const SUITE_KIND: Record<string, string> = {
  nominal: "Chuẩn",
  in_range: "Trong dải train",
  ood: "Ngoài dải, một yếu tố",
  categorical: "Tập giữ lại",
  language: "Câu lệnh",
  combo: "Tổ hợp 3 yếu tố",
  all: "Mọi yếu tố",
};

export const FACTOR_GROUP: Record<string, string> = {
  visual: "Thị giác",
  control: "Điều khiển",
  physics: "Vật lý",
  layout: "Bố cục",
};

export const FACTOR_WHERE: Record<string, string> = {
  proxy: "Giữa sim và model · xấp xỉ 2D",
  sim: "Trong sim",
};

export const REPORT_STATUS: Record<string, { label: string; tone: TagTone }> = {
  complete: { label: "Xong", tone: "pass" },
  running: { label: "Đang chạy", tone: "info" },
  partial: { label: "Dở dang", tone: "warn" },
};

/** Loại sim chạy báo cáo: sim gốc của task hoặc bản sao minh họa (số minh họa phải ghi rõ). */
export const SIM_KIND: Record<string, string> = {
  original: "sim gốc của tác vụ",
  demo: "sim minh họa",
};

export const PROTOCOL_LEVEL: Record<string, string> = {
  screening: "Sàng lọc",
  confirm: "Xác nhận",
};

export function label(map: Record<string, string>, key: string | null | undefined): string {
  if (!key) return "—";
  return map[key] ?? key;
}

export function reportStatus(status: string | null | undefined) {
  return REPORT_STATUS[status ?? ""] ?? { label: status ?? "—", tone: "neutral" as TagTone };
}

/** Khoảng giá trị dạng [[a, b], …] của dải train / đệm / OOD (backend đã đổi ra giá trị thật). */
export function formatRanges(ranges: number[][] | null | undefined, unit = ""): string {
  if (!ranges || ranges.length === 0) return "—";
  const fmt = new Intl.NumberFormat("vi-VN", { maximumSignificantDigits: 4 });
  const text = ranges.map(([a, b]) => `[${fmt.format(a)}; ${fmt.format(b)}]`).join(" ∪ ");
  return unit ? `${text} ${unit}` : text;
}

export function reportHref(reportId: string): string {
  return `/evals/reports/${encodeURIComponent(reportId)}`;
}

export function protocolHref(taskId: string): string {
  return `/evals/protocols/${encodeURIComponent(taskId)}`;
}
