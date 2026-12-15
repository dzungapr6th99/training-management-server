import type { TagTone } from "@/components/app";
import { jobStatus } from "@/lib/format";

/**
 * Kết cục của job theo hợp đồng của feature 002 (`specs/002-gpu-budget-preflight/data-model.md` §3):
 * job bị chặn trước khi train thật có `status = failed` và mã thoát riêng; lý do nằm ở `result.error`.
 * Frontend chỉ đổi mã sang nhãn, không tự ước lượng GPU-giờ (constitution III).
 */

/** `result.preflight` (data-model §2): ước lượng đo từ lần chạy thử, mọi số do backend tính. */
export type Preflight = {
  estimate_hours?: number;
  budget_hours?: number;
  step_seconds?: number;
  method?: string;
  measured_steps?: number;
  preflight_steps?: number;
  safety?: number;
  preflight_seconds?: number;
};

/** `result` của job: JSON tự do; các khóa dưới đây là những khóa backend hiện ghi. */
export type JobResult = {
  final_loss?: number;
  finished?: boolean;
  checkpoints?: string[];
  error?: string;
  error_hint?: string;
  bundle?: string;
  stage?: string;
  preflight?: Preflight;
  report?: string;
  suites_done?: number;
  suites_total?: number;
  complete?: boolean;
} | null;

export const GPU_BUSY_EXIT = 3;
export const OVER_BUDGET_EXIT = 4;
export const PREFLIGHT_TIMEOUT_EXIT = 5;

export type JobOutcome = { label: string; tone: TagTone; blocked: boolean };

export function jobResult(result: unknown): JobResult {
  return result && typeof result === "object" ? (result as JobResult) : null;
}

/** Nhãn trạng thái: phân biệt "bị chặn trước khi train" với "lỗi" thật. */
export function jobOutcome(job: { status?: string | null; exit_code?: number | null; result?: unknown }): JobOutcome {
  const result = jobResult(job.result);
  if (job.status === "failed") {
    if (job.exit_code === OVER_BUDGET_EXIT) return { label: "Bị chặn: vượt ngân sách GPU-giờ", tone: "fail", blocked: true };
    if (job.exit_code === PREFLIGHT_TIMEOUT_EXIT) return { label: "Bị chặn: chạy thử quá giờ", tone: "fail", blocked: true };
    if (job.exit_code === GPU_BUSY_EXIT && !result) return { label: "Bị chặn: GPU đang bận", tone: "warn", blocked: true };
    if (result?.stage === "preflight") return { label: "Bị chặn: chạy thử lỗi", tone: "fail", blocked: true };
  }
  const base = jobStatus(job.status);
  return { ...base, blocked: false };
}

export function isEvalJob(job: { type?: string | null }): boolean {
  return job.type === "eval";
}

/** Mã request và người bấm của job (spec 006, `params._trace`); null với job cũ hoặc job tạo ngoài web. */
export function jobTrace(params: unknown): { request_id: string | null; actor: string | null } | null {
  if (!params || typeof params !== "object") return null;
  const t = (params as { _trace?: unknown })._trace;
  if (!t || typeof t !== "object") return null;
  const { request_id, actor } = t as { request_id?: unknown; actor?: unknown };
  return {
    request_id: typeof request_id === "string" ? request_id : null,
    actor: typeof actor === "string" ? actor : null,
  };
}

export function auditHref(requestId: string): string {
  return `/audit?request_id=${encodeURIComponent(requestId)}`;
}

/** Nhãn GPU đã gán cho job trong DB (`params.selected_gpu`), hoặc GPU chỉ định khi đang chờ (`params.gpu_id`). */
export function jobGpu(job: { gpu?: boolean | null; params?: unknown }): string | null {
  if (job.gpu === false) return "CPU";
  if (!job.params || typeof job.params !== "object") return null;
  const p = job.params as { selected_gpu?: unknown; gpu_id?: unknown };
  if (p.selected_gpu !== undefined && p.selected_gpu !== null && String(p.selected_gpu) !== "") {
    return `GPU #${p.selected_gpu}`;
  }
  if (p.gpu_id !== undefined && p.gpu_id !== null && String(p.gpu_id) !== "" && String(p.gpu_id) !== "auto") {
    return `GPU #${p.gpu_id}`;
  }
  return null;
}
