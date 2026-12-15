import type { TagTone } from "@/components/app";
import type { Schema } from "@/lib/api/client";

export type Gate2Run = Schema<"Gate2Run">;

/** Kết luận cổng 2 do backend tính theo ngưỡng PRD (success ≥ 80%, p95 trong ngưỡng theo kế hoạch chunk, ADR-026); ở đây chỉ đổi sang nhãn. */
export const GATE2_VERDICT: Record<string, { tone: TagTone; label: string }> = {
  pass: { tone: "pass", label: "Đạt" },
  warn: { tone: "warn", label: "Đạt, chưa chắc" },
  fail: { tone: "fail", label: "Không đạt" },
};

export const GATE2_HREF = "/evals/gate2";

/** Lượt mới nhất của mỗi model (backend trả mới nhất trước). */
export function latestByModel(runs: Gate2Run[]): Map<string, Gate2Run> {
  const out = new Map<string, Gate2Run>();
  for (const r of runs) if (!out.has(r.model_id)) out.set(r.model_id, r);
  return out;
}
