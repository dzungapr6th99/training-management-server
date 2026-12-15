import { Check, Loader2, X } from "lucide-react";

import { jobResult } from "@/lib/jobs";
import { cn } from "@/lib/utils";

/**
 * Các bước của job chạy cả luồng (vd kiểm tra trên thiết bị), từ `result.steps`: trong lúc chạy backend đọc từ file
 * trạng thái mà runner ghi sau mỗi bước (`live: true`), khi xong là kết quả cuối. Dùng ở hộp Hàng chờ và thẻ
 * "Đang chạy" của Tổng quan.
 */
export type FlowStep = { name: string; state: string };

export function flowSteps(job: { result?: unknown }): FlowStep[] {
  const steps = (jobResult(job.result) as { steps?: unknown } | null)?.steps;
  if (!Array.isArray(steps)) return [];
  return steps.filter(
    (x): x is FlowStep => !!x && typeof x === "object" && typeof (x as FlowStep).name === "string",
  );
}

const STEP_WORD: Record<string, string> = { done: "xong", failed: "lỗi", running: "đang chạy" };

/** `drawFrom`: bước xong có chỉ số từ đây trở đi là vừa xong ở lần cập nhật này, dấu tick tự vẽ ra. */
export function JobSteps({
  steps,
  drawFrom,
  className,
}: {
  steps: FlowStep[];
  drawFrom?: number;
  className?: string;
}) {
  return (
    <ol className={cn("mt-1 grid gap-0.5 text-xs text-muted-foreground", className)}>
      {steps.map((st, i) => (
        <li key={i} className={cn("flex items-center gap-1.5", st.state === "running" && "text-foreground")}>
          {st.state === "done" ? (
            <Check
              aria-hidden
              className={cn("chain-check size-3 shrink-0 text-success", drawFrom != null && i >= drawFrom && "check-draw")}
              strokeWidth={3}
            />
          ) : st.state === "failed" ? (
            <X aria-hidden className="size-3 shrink-0 text-danger" strokeWidth={3} />
          ) : st.state === "running" ? (
            <Loader2 aria-hidden className="size-3 shrink-0 animate-spin text-info motion-reduce:animate-none" />
          ) : (
            <span aria-hidden className="size-3 shrink-0 text-center">
              ·
            </span>
          )}
          <span className={cn("truncate", st.state === "failed" && "text-danger")}>{st.name}</span>
          <span className="sr-only">{STEP_WORD[st.state] ?? "chưa chạy"}</span>
        </li>
      ))}
    </ol>
  );
}
