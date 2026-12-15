import type { TagTone } from "@/components/app";
import { api, type Schema } from "@/lib/api/client";
import { decisionLabel, reviewHref } from "@/lib/review";
import { modelHref } from "@/lib/format";

/**
 * Checkpoint đang ở bước nào của chuỗi kiểm tra, và kết quả các bước trước. Dùng chung cho Tổng quan, Duyệt, Model,
 * Huấn luyện và khay trạng thái, để mọi màn nói cùng một câu với màn Pipeline: thứ tự Static Check → Noise Check →
 * Jetson Check → Final Test → Duyệt, và trạng thái mỗi bước lấy nguyên từ bằng chứng duyệt của backend
 * (`GET /api/reviews/evidence-all`, cùng hàm với nút Duyệt). Ở đây chỉ đổi sang nhãn và chọn bước hiện tại.
 *
 * Trạng thái một bước: `pass` → done, `warn` → warn, `fail` / `stopped` → fail, `running` → running / queued,
 * `not_required` → skip (không áp dụng cho tác vụ / model này, không chặn), `missing` → todo (Static Check còn mục chưa
 * kiểm → incomplete). Bước hiện tại = bước đầu tiên chưa xong (không phải done / warn / skip).
 */

type Job = Schema<"JobSummary">;
type ReviewItem = Schema<"ReviewQueueItem">;
type Evidence = Schema<"ApprovalEvidence">;
type EvidenceStage = Schema<"EvidenceStage">;

export type StepKey = "static" | "noise_dev" | "jetson" | "final" | "review";
export type StepState = "done" | "warn" | "fail" | "incomplete" | "running" | "queued" | "skip" | "todo";

export type StepInfo = {
  key: StepKey;
  label: string;
  state: StepState;
  /** Nhãn ngắn của kết quả / trạng thái, vd "Không đạt · 0/8 suite đạt", "Đang chạy", "Chờ #2". */
  text: string;
  tone: TagTone;
  href: string;
  /** Chi tiết cho tooltip. */
  title?: string;
  /** Kết quả này lấy từ đâu (bộ thử, job): hiện khi mở chi tiết một dòng. */
  source?: string;
};

export type Progress = {
  model: string;
  steps: StepInfo[];
  /** Bước đầu tiên chưa xong; null khi mọi bước đã xong (đã có quyết định duyệt). */
  current: StepInfo | null;
  /** Kết luận ngắn cho người đọc: "Đang chạy: Noise Check", "Dừng ở Static Check", "Xong, chờ duyệt"… */
  headline: string;
  headlineTone: TagTone;
  task: string | null;
  /** Lý do backend chưa cho Đồng ý (rỗng = Đồng ý được). */
  blockers: string[];
  /** Lần gần nhất có job của checkpoint này hoặc có quyết định duyệt. */
  lastActivity: string | null;
};

export const STEP_LABEL: Record<StepKey, string> = {
  static: "Static Check",
  noise_dev: "Noise Check",
  jetson: "Jetson Check",
  final: "Final Test",
  review: "Duyệt",
};

/** Bước của modal Pipeline (`/validate?open=…&stage=…`). */
const MODAL_STAGE: Record<StepKey, string> = { static: "s1", noise_dev: "s2", jetson: "s3", final: "s4", review: "s5" };

/** Mở thẳng modal Pipeline của một checkpoint ở một bước. */
export function pipelineHref(modelId: string, step: StepKey = "noise_dev"): string {
  return `/validate?open=${encodeURIComponent(modelId)}&stage=${MODAL_STAGE[step]}`;
}

const DONE: StepState[] = ["done", "warn", "skip"];
const offline = { detail: "Không kết nối được backend: kiểm tra BACKEND_URL và backend đang chạy" };

export type EvalData = {
  jobs: Job[];
  queue: ReviewItem[];
  evidence: Evidence[];
  error: unknown;
};

/**
 * Gọi backend một lần cho cả trang: hàng chờ duyệt, job, rồi bằng chứng của mọi checkpoint trong hàng chờ và mọi
 * checkpoint đã đánh giá (các dòng của Pipeline). Lỗi của một nguồn không làm mất các nguồn khác.
 */
export async function loadEvalData(): Promise<EvalData> {
  const [jobs, queue, evaluated] = await Promise.all([
    api.GET("/api/jobs").catch(() => ({ data: undefined, error: offline })),
    api.GET("/api/reviews").catch(() => ({ data: undefined, error: offline })),
    api.GET("/api/reviews/evidence-models").catch(() => ({ data: undefined, error: offline })),
  ]);
  const ids = [...new Set([...(queue.data ?? []).map((q) => q.model_id), ...(evaluated.data ?? [])])];
  const evidence = ids.length
    ? await api
        .GET("/api/reviews/evidence-all", { params: { query: { model_id: ids } } })
        .catch(() => ({ data: undefined, error: offline }))
    : { data: [], error: undefined };
  return {
    jobs: jobs.data ?? [],
    queue: queue.data ?? [],
    evidence: evidence.data ?? [],
    error: queue.error ?? evidence.error ?? jobs.error ?? evaluated.error ?? null,
  };
}

/** Model mà một job đánh giá chạy trên: `params.model_id` hoặc `params.models`. */
export function jobModels(job: Job): string[] {
  const p = job.params ?? {};
  if (typeof p.model_id === "string") return [p.model_id];
  const models = p.models;
  if (models && typeof models === "object") {
    return Object.values(models as Record<string, unknown>).filter((m): m is string => typeof m === "string");
  }
  return [];
}

export function pct(rate: number | null | undefined): string {
  return rate == null ? "—" : `${Math.round(rate * 100)}%`;
}

const STAGE_KEY: Record<EvidenceStage["key"], StepKey> = {
  static: "static",
  noise_dev: "noise_dev",
  jetson: "jetson",
  final: "final",
};

function stepOf(model: string, s: EvidenceStage, queuePos: Map<number, number>): StepInfo {
  const key = STAGE_KEY[s.key];
  const href = key === "static" ? modelHref(model) : pipelineHref(model, key);
  const base = { key, label: STEP_LABEL[key], href, source: s.benchmark ? `Bộ thử ${s.benchmark}` : undefined };
  switch (s.status) {
    case "pass":
      return { ...base, state: "done", tone: "pass", text: s.summary || "Đạt", title: s.warning ?? undefined };
    case "warn":
      return { ...base, state: "warn", tone: "warn", text: s.summary || "Đạt, có cảnh báo", title: s.warning ?? undefined };
    case "fail":
    case "stopped":
      return { ...base, state: "fail", tone: "fail", text: s.summary || "Không đạt" };
    case "running": {
      const queued = s.job_status === "queued";
      const pos = s.job_id != null ? queuePos.get(s.job_id) : undefined;
      return {
        ...base,
        state: queued ? "queued" : "running",
        tone: "info",
        text: queued ? `Chờ${pos ? ` #${pos}` : ""}` : "Đang chạy",
        href: s.job_id != null ? `/jobs/${s.job_id}` : href,
      };
    }
    case "not_required":
      return { ...base, state: "skip", tone: "neutral", text: "Không áp dụng", title: s.summary || undefined };
    default:
      if (key === "static" && s.summary.startsWith("Chưa kiểm đủ")) {
        return { ...base, state: "incomplete", tone: "neutral", text: "Chưa kiểm đủ", title: s.summary };
      }
      return { ...base, state: "todo", tone: "neutral", text: "Chưa chạy" };
  }
}

/** Tiến trình của mọi checkpoint có trong hàng chờ duyệt hoặc đã đánh giá. */
export function buildProgress(d: EvalData): Map<string, Progress> {
  const queued = d.jobs.filter((j) => j.status === "queued").sort((a, b) => a.id - b.id);
  const queuePos = new Map(queued.map((j, i) => [j.id, i + 1]));
  const review = new Map(d.queue.map((i) => [i.model_id, i]));
  const lastJob = new Map<string, string>();
  for (const j of d.jobs) {
    const at = j.ended ?? j.started ?? j.created;
    if (!at) continue;
    for (const m of jobModels(j)) if ((lastJob.get(m) ?? "") < at) lastJob.set(m, at);
  }
  const out = new Map<string, Progress>();
  for (const ev of d.evidence) {
    const m = ev.model_id;
    const order: StepKey[] = ["static", "noise_dev", "jetson", "final"];
    const steps = order.map((k) => {
      const s = ev.stages.find((x) => STAGE_KEY[x.key] === k);
      return s
        ? stepOf(m, s, queuePos)
        : { key: k, label: STEP_LABEL[k], state: "todo" as const, tone: "neutral" as const, text: "Chưa chạy", href: pipelineHref(m, k) };
    });
    const latest = review.get(m)?.latest;
    const dec = latest ? decisionLabel(latest.decision) : null;
    const reviewStep: StepInfo = dec
      ? { key: "review", label: STEP_LABEL.review, state: "done", tone: dec.tone, text: dec.label, href: reviewHref(m) }
      : {
          key: "review",
          label: STEP_LABEL.review,
          state: "todo",
          tone: "review",
          text: ev.can_approve ? "Chờ duyệt" : "Chưa duyệt được",
          href: reviewHref(m),
        };
    steps.push(reviewStep);

    // Job đang chạy / chờ của một bước sau là "đang ở" bước đó, kể cả khi bước trước còn thiếu kết quả.
    const active = steps.find((x) => x.state === "running" || x.state === "queued");
    const current = active ?? steps.find((x) => !DONE.includes(x.state)) ?? null;

    let headline: string;
    let headlineTone: TagTone;
    if (!current) {
      headline = `Đã quyết định: ${reviewStep.text.toLowerCase()}`;
      headlineTone = reviewStep.tone;
    } else if (current.state === "running" || current.state === "queued") {
      headline = `${current.state === "running" ? "Đang chạy" : current.text}: ${current.label}`;
      headlineTone = "info";
    } else if (current.state === "fail") {
      headline = `Dừng ở ${current.label}`;
      headlineTone = "fail";
    } else if (current.state === "incomplete") {
      headline = `${current.label} chưa kiểm đủ`;
      headlineTone = "warn";
    } else if (current.key === "review") {
      headline = "Xong các bước, chờ duyệt";
      headlineTone = "review";
    } else {
      headline = `Tiếp theo: ${current.label}`;
      headlineTone = "neutral";
    }

    out.set(m, {
      model: m,
      steps,
      current,
      headline,
      headlineTone,
      task: ev.task_name ?? ev.task_id ?? null,
      blockers: ev.blockers ?? [],
      lastActivity: [lastJob.get(m), latest?.at].filter((t): t is string => Boolean(t)).sort().at(-1) ?? null,
    });
  }
  return out;
}

/** Checkpoint có ít nhất một bước sau Static Check đã chạy / đang chạy. */
export function hasEvaluation(p: Progress): boolean {
  return p.steps.some((s) => s.key !== "static" && s.key !== "review" && s.state !== "todo" && s.state !== "skip");
}
