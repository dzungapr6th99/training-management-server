export function isTrainContinuationPatch(patch: Record<string, unknown>): boolean {
  return patch.copilot_mode === "train" &&
    typeof patch.init_model_id === "string" && patch.init_model_id.trim() !== "" &&
    typeof patch.dataset_id === "string" && patch.dataset_id.trim() !== "" &&
    typeof patch.steps === "number" && Number.isSafeInteger(patch.steps) && patch.steps > 0 &&
    typeof patch.batch_size === "number" && Number.isSafeInteger(patch.batch_size) && patch.batch_size > 0;
}
