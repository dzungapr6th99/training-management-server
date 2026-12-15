import type { TagTone } from "@/components/app";

/** Nhãn hiển thị cho cổng 1 và quyết định duyệt (hợp đồng D3, `src/models/review.py`). */

export const CHECK_STATUS: Record<string, { label: string; tone: TagTone }> = {
  pass: { label: "Đạt", tone: "pass" },
  fail: { label: "Không đạt", tone: "fail" },
  warn: { label: "Cảnh báo", tone: "warn" },
  skip: { label: "Chưa kiểm", tone: "neutral" },
};

export const DECISION: Record<string, { label: string; tone: TagTone }> = {
  approve: { label: "Đồng ý", tone: "pass" },
  reject: { label: "Từ chối", tone: "fail" },
  override: { label: "Vượt cảnh báo", tone: "warn" },
};

export function checkStatus(status: string) {
  return CHECK_STATUS[status] ?? { label: status, tone: "neutral" as TagTone };
}

/** Kiểm tra dữ liệu nằm ở bước Dữ liệu của thanh tiến trình, không thuộc bước Cổng 1 (`DATA_CHECK_PREFIX`, pipeline_service). */
const DATA_CHECK_PREFIX = "dataset_";

type Gate1Status = "pass" | "warn" | "fail" | "incomplete" | "not_run";

/**
 * Trạng thái bước Cổng 1 của màn chi tiết, đúng như `gate1_status` của backend (`src/services/pipeline_service.py`):
 * dữ liệu không đạt → cổng 1 không được chạy; còn lại xét các kiểm tra của model theo thứ tự không đạt → cảnh báo → chưa
 * kiểm → đạt. Màn danh sách dùng thẳng `gate1_status` backend trả trong hàng chờ duyệt.
 */
export function gate1Status(passed: boolean, checks: { name: string; status: string }[]): Gate1Status {
  const data = checks.filter((c) => c.name.startsWith(DATA_CHECK_PREFIX));
  const model = checks.filter((c) => !c.name.startsWith(DATA_CHECK_PREFIX));
  if (data.some((c) => c.status === "fail")) return "not_run";
  if (!passed || model.some((c) => c.status === "fail")) return "fail";
  if (model.some((c) => c.status === "warn")) return "warn";
  if (model.some((c) => c.status === "skip")) return "incomplete";
  return "pass";
}

/** Đồng ý thẳng chỉ khi cổng 1 đạt hoặc đạt có cảnh báo (luật của backend, `review_service.decide`). */
export function gate1AllowsApprove(status: string): boolean {
  return status === "pass" || status === "warn";
}

const GATE1_LOOK: Record<Gate1Status, { label: string; tone: TagTone }> = {
  not_run: { label: "Không được chạy: dữ liệu không đạt", tone: "fail" },
  fail: { label: "Không đạt", tone: "fail" },
  warn: { label: "Đạt, có cảnh báo", tone: "warn" },
  incomplete: { label: "Chưa kiểm đủ", tone: "neutral" },
  pass: { label: "Đạt", tone: "pass" },
};

/** Nhãn của bước Cổng 1 trên màn Duyệt / Model, khớp bước Cổng 1 của thanh tiến trình. */
export function gate1Look(passed: boolean, checks: { name: string; status: string }[]): { label: string; tone: TagTone } {
  return GATE1_LOOK[gate1Status(passed, checks)];
}

/** Nhãn cổng 1 ở các màn danh sách (Tổng quan, Model, Duyệt), từ `gate1_status` của hàng chờ duyệt; số lấy từ backend. */
export function gate1SummaryLook(item: { gate1_status: string; gate1_failed: number; gate1_warnings: number }): {
  label: string;
  tone: TagTone;
} {
  switch (item.gate1_status) {
    case "not_run":
      return { label: "Không chạy: dữ liệu không đạt", tone: "fail" };
    case "fail":
      return { label: `Không đạt · ${item.gate1_failed} lỗi`, tone: "fail" };
    case "warn":
      return { label: `Đạt · ${item.gate1_warnings} cảnh báo`, tone: "warn" };
    case "incomplete":
      return { label: "Chưa kiểm đủ", tone: "neutral" };
    default:
      return { label: "Đạt", tone: "pass" };
  }
}

export function decisionLabel(decision: string) {
  return DECISION[decision] ?? { label: decision, tone: "neutral" as TagTone };
}

/** Id model có dấu `/` (run-0715/ckpt-15): mỗi phần thành một đoạn đường dẫn của /review/[...model]. */
export function reviewHref(modelId: string): string {
  return `/review/${modelId.split("/").map(encodeURIComponent).join("/")}`;
}

/** Trạng thái một bước của pipeline (`PipelineStep.status`, `src/models/review.py`). */
export const PIPELINE_STATUS: Record<string, { label: string; tone: TagTone }> = {
  pass: { label: "Đạt", tone: "pass" },
  fail: { label: "Không đạt", tone: "fail" },
  warn: { label: "Cảnh báo", tone: "warn" },
  incomplete: { label: "Chưa kiểm đủ", tone: "neutral" },
  not_run: { label: "Không được chạy", tone: "neutral" },
  unavailable: { label: "Chưa có", tone: "neutral" },
  pending: { label: "Chờ quyết định", tone: "review" },
  done: { label: "Có báo cáo", tone: "info" },
};

export function pipelineStatus(status: string) {
  return PIPELINE_STATUS[status] ?? { label: status, tone: "neutral" as TagTone };
}

/** Pipeline là trang con của checkpoint: /checkpoints/run-0715/ckpt-15/pipeline (wireframe T7). */
export const PIPELINE_SEGMENT = "pipeline";

export function pipelineHref(modelId: string): string {
  return `/checkpoints/${modelId.split("/").map(encodeURIComponent).join("/")}/${PIPELINE_SEGMENT}`;
}
