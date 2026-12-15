import type { TagTone } from "@/components/app/Tag";
import { type Schema } from "@/lib/api/client";

/**
 * Kết quả đánh giá shelf picking như backend trả (`/api/shelf/...`): kết luận từng bộ thử, Wilson 95% và số đo đều do
 * backend tính; ở đây chỉ có kiểu, nhãn và vài hàm định dạng.
 */
export type ShelfSummary = Schema<"ShelfEvalSummary">;
export type ShelfSuiteResult = Schema<"ShelfSuiteResult">;
export type ShelfStatus = Schema<"ShelfStatus">;
export type ShelfBenchmark = Schema<"ShelfBenchmark">;
export type ShelfCompareResponse = Schema<"ShelfCompareResponse">;
export type ShelfCompareRow = Schema<"ShelfCompareRow">;
export type ShelfAnnotationsResponse = Schema<"ShelfAnnotationsResponse">;
export type RolloutAnnotation = Schema<"RolloutAnnotation">;

export const FAILURE_LABEL: Record<string, string> = {
  grasp_missed: "Kẹp hụt",
  dropped: "Rơi vật",
  wrong_item: "Gắp nhầm",
  neighbor_dragged: "Kéo lệch vật cạnh",
  timeout: "Quá giờ",
  unreachable: "Ngoài tầm / chặn",
  release_failed: "Lỗi thả",
  other: "Khác",
};

export const PRIORITY_LABEL: Record<string, string> = {
  success: "Độ tin cậy",
  speed: "Tốc độ (ms)",
  memory: "Bộ nhớ (VRAM)",
  cost: "Chi phí (GPU-s)",
};

export const SHELF_ROBOT = "franka_fr3";

export const OUTCOME: Record<string, { label: string; tone: TagTone; text: string }> = {
  pass: { label: "Đạt trong sim", tone: "pass", text: "Mọi bộ thử sim hỗ trợ đều đạt ngưỡng" },
  pass_partial: {
    label: "Đạt, thiếu bằng chứng",
    tone: "info",
    text: "Đạt trên các bộ sim hỗ trợ; các bộ sim chưa hỗ trợ chưa có bằng chứng",
  },
  fail: { label: "Không đạt", tone: "fail", text: "Ít nhất một bộ thử có tỉ lệ đo dưới ngưỡng" },
  inconclusive: { label: "Cảnh báo", tone: "warn", text: "Đạt, nhưng còn bộ thử có khoảng Wilson chạm ngưỡng hoặc thiếu lượt" },
};

/** Nhãn ID / OOD của từng kịch bản so với khoảng huấn luyện của checkpoint (backend gắn). */
export const LABEL: Record<string, string> = {
  id: "trong khoảng huấn luyện",
  ood: "ngoài khoảng huấn luyện",
  test: "vùng kiểm tra cuối",
  unknown: "không rõ khoảng huấn luyện",
};

export function pct(x: number | null | undefined): string {
  return x == null ? "—" : `${Math.round(Math.abs(x) * 100)}%`;
}

/** Tên hiện cho một lượt: checkpoint, hoặc expert (mốc so sánh). */
export function runName(label: string | null | undefined): string {
  return !label || label === "expert" ? "Expert (mốc)" : label;
}
