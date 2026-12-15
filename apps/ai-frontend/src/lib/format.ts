import type { TagTone } from "@/components/app";

/** Định dạng hiển thị (không tính số nghiệp vụ). */

export function formatDateTime(value: string | null | undefined): string {
  if (!value) return "—";
  // Backend ghi giờ máy chạy dạng "2026-11-16T09:00:00": hiện nguyên, bỏ chữ T.
  return value.replace("T", " ").slice(0, 16);
}

export function formatInt(value: number | null | undefined): string {
  return value === null || value === undefined ? "—" : value.toLocaleString("vi-VN");
}

export function formatNumber(value: number | null | undefined, digits = 1): string {
  return value === null || value === undefined
    ? "—"
    : value.toLocaleString("vi-VN", { minimumFractionDigits: digits, maximumFractionDigits: digits });
}

export function formatBytes(bytes: number | null | undefined): string {
  if (!bytes) return "—";
  const gb = bytes / 1024 ** 3;
  return gb >= 1 ? `${gb.toFixed(1)} GB` : `${(bytes / 1024 ** 2).toFixed(0)} MB`;
}

/** Id model có dấu `/` (run-0715/ckpt-15): mỗi phần thành một đoạn đường dẫn của /models/[...id]. */
/** Trang một checkpoint (id dạng `run/checkpoint`). Model = dòng huấn luyện nằm ở `lineageHref` (ADR-016). */
export function modelHref(modelId: string): string {
  return `/checkpoints/${modelId.split("/").map(encodeURIComponent).join("/")}`;
}

/** Trang một model (dòng huấn luyện): id run gốc, hoặc id model đăng ký tay (có `/`, mã hóa thành một đoạn). */
export function lineageHref(lineageId: string): string {
  return `/models/${encodeURIComponent(lineageId)}`;
}

/** Trạng thái job của Training app (`jobs.py`): nhãn tiếng Việt + tone. */
export const JOB_STATUS: Record<string, { label: string; tone: TagTone }> = {
  queued: { label: "Đang chờ", tone: "neutral" },
  running: { label: "Đang chạy", tone: "info" },
  succeeded: { label: "Xong", tone: "pass" },
  failed: { label: "Lỗi", tone: "fail" },
  cancelled: { label: "Đã hủy", tone: "neutral" },
  interrupted: { label: "Bị ngắt (server dừng)", tone: "warn" },
};

export function jobStatus(status: string | null | undefined) {
  return JOB_STATUS[status ?? ""] ?? { label: status ?? "—", tone: "neutral" as TagTone };
}

export function isJobActive(status: string | null | undefined): boolean {
  return status === "queued" || status === "running";
}

/** Lấy một tham số dạng chữ / số từ `params` của job (dict tự do do backend ghi). */
export function param(params: Record<string, unknown> | undefined, key: string): string {
  const value = params?.[key];
  return value === null || value === undefined ? "—" : String(value);
}

/** Nhãn tiếng Việt cho trạng thái dạng mã của backend (model, robot, tác vụ, dataset); mã lạ hiện nguyên văn. */
const STATUS_LABEL: Record<string, string> = {
  final: "cuối",
  intermediate: "trung gian",
  custom: "đăng ký tay",
  active: "đang dùng",
  deprecated: "ngừng dùng",
  design: "đang thiết kế",
  component: "linh kiện",
  ok: "ổn",
};

export function statusLabel(status: string | null | undefined): string {
  if (!status) return "—";
  return STATUS_LABEL[status] ?? status;
}

/** Loại lượt đánh giá: policy đã train, hay lời giải kịch bản (expert) làm mốc trên cùng seed. */
export const EVAL_KIND: Record<string, string> = { eval: "Model", expert: "Expert (mốc kịch bản)" };
