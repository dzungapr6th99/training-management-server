import {
  AlertTriangle,
  Ban,
  Check,
  CircleDashed,
  Clock,
  FileBarChart,
  Loader,
  X,
  type LucideIcon,
} from "lucide-react";
import Link from "next/link";

import { api } from "@/lib/api/client";
import { reportHref } from "@/lib/evalReport";
import { pipelineHref, pipelineStatus, reviewHref } from "@/lib/review";
import { cn } from "@/lib/utils";

/**
 * Thanh tiến trình của một checkpoint qua các bước trước robot thật: dữ liệu → cổng 1 → FR3 → cổng 2 → duyệt.
 * Đặt ở đầu mọi màn về một checkpoint để người dùng thấy mình đang ở bước nào và đi tiếp bằng một lần bấm.
 * Trạng thái, tóm tắt và luật dừng lấy nguyên từ `GET /api/pipeline`; màn này chỉ đổi mã sang hình và nhãn.
 */

export type StepKey = "data" | "gate1" | "fr3" | "gate2" | "review";

/** Tên bước theo PROJECT_CONTEXT §0.3 (đổi 23/11); key trong code giữ `gate1` / `gate2` tới sau Gate 3. */
const SHORT: Record<string, string> = {
  data: "Dữ liệu",
  gate1: "Kiểm tra tĩnh",
  fr3: "Kiểm tra độ bền",
  gate2: "Kiểm tra trên thiết bị",
  review: "Duyệt",
};
const HINT: Record<string, string> = {
  data: "Thống kê chuẩn hóa",
  gate1: "Không cần sim, vài giây",
  fr3: "Chạy lại trong sim có nhiễu",
  gate2: "Sim trên máy chủ, model trên Jetson",
  review: "Người duyệt quyết định",
};

/** Hình của mỗi trạng thái: nhận ra được không cần đọc chữ, và không chỉ dựa vào màu. */
export const STEP_LOOK: Record<string, { icon: LucideIcon; dot: string; done: boolean }> = {
  pass: { icon: Check, dot: "bg-success text-white", done: true },
  warn: { icon: AlertTriangle, dot: "bg-warning text-white", done: true },
  done: { icon: FileBarChart, dot: "bg-info text-white", done: true },
  fail: { icon: X, dot: "bg-danger text-white", done: false },
  incomplete: { icon: Loader, dot: "bg-card text-info ring-2 ring-info ring-inset", done: false },
  pending: { icon: Clock, dot: "bg-card text-review ring-2 ring-review ring-inset", done: false },
  not_run: { icon: Ban, dot: "bg-muted text-muted-foreground", done: false },
  unavailable: { icon: CircleDashed, dot: "bg-muted text-muted-foreground", done: false },
};

function stepHref(key: string, modelId: string, reportId: string | null | undefined): string | null {
  switch (key) {
    case "data":
      return pipelineHref(modelId);
    case "gate1":
      return `${reviewHref(modelId)}#gate1`;
    case "fr3":
      return reportId ? reportHref(reportId) : `/evals/reports?model=${encodeURIComponent(modelId)}`;
    case "review":
      return `${reviewHref(modelId)}#decision`;
    default:
      return null; // cổng 2 chưa có màn trong app Training
  }
}

export async function PipelineStepper({ modelId, current }: { modelId: string; current?: StepKey }) {
  const res = await api
    .GET("/api/pipeline", { params: { query: { model_id: modelId } } })
    .catch(() => ({ data: undefined, error: undefined }));
  const pipeline = res.data;
  if (!pipeline) return null; // màn chính tự báo lỗi kết nối

  const steps = pipeline.steps;
  return (
    <nav aria-label={`Các bước trước robot thật của ${modelId}`} className="mb-6 rounded-xl border bg-card p-4 shadow-xs md:p-5">
      <div className="mb-4 flex flex-wrap items-baseline justify-between gap-2">
        <p className="text-xs font-medium tracking-wide text-muted-foreground uppercase">Chuỗi kiểm tra của checkpoint</p>
        <p className="font-mono text-xs text-muted-foreground">{modelId}</p>
      </div>
      <ol className="grid gap-0 md:grid-cols-5">
        {steps.map((step, i) => {
          const look = STEP_LOOK[step.status] ?? STEP_LOOK.unavailable;
          const status = pipelineStatus(step.status);
          const href = stepHref(step.key, modelId, step.report_id);
          const isCurrent = step.key === current;
          const stopped = step.key === pipeline.stopped_at;
          const nextDone = i < steps.length - 1 && look.done;
          const Icon = look.icon;
          const body = (
            <>
              {/* Vòng trạng thái + đường nối sang bước sau (ngang trên màn rộng, dọc trên màn hẹp) */}
              <div className="relative flex items-center md:mb-3">
                <span
                  className={cn(
                    "relative z-10 grid size-9 shrink-0 place-items-center rounded-full transition-shadow",
                    look.dot,
                    isCurrent && "ring-4 ring-primary/25 ring-offset-2 ring-offset-card",
                    stopped && "ring-4 ring-danger/25 ring-offset-2 ring-offset-card",
                  )}
                >
                  <Icon className="size-4.5" strokeWidth={2.5} aria-hidden />
                </span>
                {i < steps.length - 1 ? (
                  <span
                    aria-hidden
                    className={cn(
                      "absolute top-1/2 left-9 hidden h-0.5 w-[calc(100%-2.25rem)] -translate-y-1/2 md:block",
                      nextDone ? "bg-success/60" : "border-t-2 border-dashed border-border bg-transparent",
                    )}
                  />
                ) : null}
              </div>
              <div className="min-w-0 pr-3">
                <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5">
                  <span className="text-xs font-mono text-muted-foreground">{i + 1}</span>
                  <span className={cn("font-semibold", isCurrent && "text-primary")}>{SHORT[step.key] ?? step.label}</span>
                  <span className={cn("text-xs font-medium", toneText(status.tone))}>{status.label}</span>
                </div>
                <p className="text-xs text-muted-foreground">{HINT[step.key] ?? step.label}</p>
                <p className="mt-1.5 line-clamp-3 text-xs leading-relaxed text-foreground/80" title={step.summary}>
                  {step.summary}
                </p>
                {isCurrent ? <p className="mt-1.5 text-xs font-medium text-primary">● Đang xem bước này</p> : null}
              </div>
            </>
          );
          const cls = cn(
            "group flex gap-3 rounded-lg p-2 md:block md:p-1.5",
            i < steps.length - 1 && "border-l-2 border-transparent md:border-l-0",
          );
          return (
            <li key={step.key} aria-current={isCurrent ? "step" : undefined} className="relative">
              {/* đường nối dọc trên màn hẹp */}
              {i < steps.length - 1 ? (
                <span
                  aria-hidden
                  className={cn(
                    "absolute top-11 bottom-0 left-[1.6rem] w-0.5 md:hidden",
                    nextDone ? "bg-success/60" : "border-l-2 border-dashed border-border",
                  )}
                />
              ) : null}
              {href && !isCurrent ? (
                <Link href={href} className={cn(cls, "text-foreground hover:bg-muted/60 hover:no-underline")} title={step.label}>
                  {body}
                </Link>
              ) : (
                <div className={cls} title={step.label}>
                  {body}
                </div>
              )}
            </li>
          );
        })}
      </ol>
    </nav>
  );
}

function toneText(tone: string): string {
  return (
    {
      pass: "text-success",
      warn: "text-warning",
      fail: "text-danger",
      info: "text-info",
      review: "text-review",
    }[tone] ?? "text-muted-foreground"
  );
}
