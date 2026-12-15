import type { Schema } from "@/lib/api/client";
import { type RunLineage, runIdOf } from "@/lib/runLineage";

import type { PipelineCandidate } from "./StartPipelineModal";

/**
 * Checkpoint chọn được trong form "Bắt đầu đánh giá" (trang Pipeline, Model, Kịch bản): tác vụ suy từ dataset đã train.
 * Có `lineage` (`runLineageFrom` / `loadRunLineage`) thì bộ chọn gom theo dòng model và vẽ cây "Lần N".
 */
export function pipelineCandidates(
  models: Schema<"ModelSummary">[] | undefined,
  datasets: Schema<"DatasetSummary">[] | undefined,
  lineage?: RunLineage,
): PipelineCandidate[] {
  const dsTaskMap = new Map((datasets ?? []).map((d) => [d.id, d.task_id ?? null]));
  return (models ?? [])
    .map((m) => ({
      id: m.id,
      model_type: m.model_type ?? "?",
      robot_id: m.robot_id ?? null,
      task_id: m.dataset_id ? (dsTaskMap.get(m.dataset_id) ?? null) : null,
      val_loss: m.val_loss ?? null,
      run_id: m.run_id ?? null,
      checkpoint: m.checkpoint ?? null,
      dataset_id: m.dataset_id ?? null,
      name: m.name ?? null,
      ...lineage?.[runIdOf(m)],
    }))
    .sort((a, b) => b.id.localeCompare(a.id));
}
