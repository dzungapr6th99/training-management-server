import { api } from "@/lib/api/client";
import { SHELF_TASK } from "@/lib/shelfScope";

import { FlowStepsBar } from "./FlowStepsBar";

/**
 * Thanh bước của luồng shelf picking, đầu mỗi trang trong luồng: 1 Chuẩn bị → 5 Kết quả. Một bước chỉ được đánh dấu xong
 * khi backend có bằng chứng: Chuẩn bị khi đã có dataset shelf picking; Huấn luyện khi đã có lượt huấn luyện trên một dataset
 * đó; Đánh giá khi một checkpoint đã chạy phần phát triển của bộ thử; Quyết định khi đã có bản cam kết; Kết quả khi một lần
 * kiểm tra cuối đã có kết quả. Backend lỗi thì thanh chỉ còn là điều hướng, không đoán.
 */
export async function FlowSteps({ current }: { current: string }) {
  const [datasets, runs, status] = await Promise.all([
    api.GET("/api/datasets", { params: { query: { include_old: false } } }).catch(() => ({ data: undefined })),
    api.GET("/api/runs").catch(() => ({ data: undefined })),
    api.GET("/api/shelf/status").catch(() => ({ data: undefined })),
  ]);
  const shelf = new Set((datasets.data ?? []).filter((d) => d.task_id === SHELF_TASK).map((d) => d.id));
  const evaluated = status.data?.evaluated ?? [];
  const done: string[] = [];
  if (shelf.size > 0) done.push("/datasets");
  if ((runs.data ?? []).some((r) => r.dataset_id && shelf.has(r.dataset_id))) done.push("/train");
  const devRuns = evaluated.filter((e) => e.split === "dev" && e.records > 0);
  if (devRuns.some((e) => e.model_id)) done.push("/validate");
  if (new Set(devRuns.map((e) => e.model_id ?? "expert")).size >= 2) done.push("/compare");
  if ((status.data?.frozen ?? []).length > 0) done.push("/decide");
  if (evaluated.some((e) => e.split === "test" && e.records > 0)) done.push("/results");
  return <FlowStepsBar current={current} done={done} />;
}
