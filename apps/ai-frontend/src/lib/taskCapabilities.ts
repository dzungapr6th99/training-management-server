import { type Schema } from "@/lib/api/client";

export type TaskCapabilities = Schema<"TaskCapabilities">;

const NONE: TaskCapabilities = {
  eval_kind: "none",
  supports_noise_set: false,
  supports_early_stop_e01: false,
  supports_dr_filter: false,
  supports_jetson: false,
};

/**
 * Năng lực đánh giá của một tác vụ, do backend khai báo (`TASK_CAPABILITIES` trong `studio_registry.py`, trả trong
 * `GET /api/tasks`). Frontend không suy ra theo task id: tác vụ backend không khai báo thì không có năng lực nào.
 */
export function taskCapabilities(task?: { capabilities?: TaskCapabilities | null } | null): TaskCapabilities {
  return task?.capabilities ?? NONE;
}
