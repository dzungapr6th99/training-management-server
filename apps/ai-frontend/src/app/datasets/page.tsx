import { EmptyState, Notice, PageHeader } from "@/components/app";
import { api, errorMessage } from "@/lib/api/client";
import { HfImportDialog } from "@/components/hf-import/HfImportDialog";
import { importsById } from "@/components/hf-import/HfSource";
import { DEMO_OFF, isDemo } from "@/lib/features";
import { FLOW_TASK_LABEL } from "@/lib/flow";
import { SHELF_TASK } from "@/lib/shelfScope";
import { offeredRobots } from "@/lib/trainOptions";

import { DatasetsClient } from "./DatasetsClient";
import { GenerateDatasetModal } from "./GenerateDatasetModal";
import { type PrepareTask } from "./PrepareForm";

/**
 * Màn mẫu (ADR-012): Datasets — wireframe T6. Các màn khác làm theo đúng khuôn này:
 * 1. Server Component gọi `api.GET(...)` (type sinh từ openapi.json, không tự viết).
 * 2. Lỗi backend → hộp thông báo kèm lý do; rỗng → câu hướng dẫn; có dữ liệu → bảng.
 * 3. Không tính toán nghiệp vụ ở frontend; số nào cũng lấy từ backend.
 * 4. Dùng component chung ở `@/components/app` (PageHeader, Notice, Tag, SuccessRate, Button) và component của chuỗi
 *    kiểm tra (xem README).
 *
 * Bảng gọn còn 6 cột (26/11): robot và tác vụ gộp vào ô tên; episode, frame, FPS thành ô "Kích thước"; trạng thái và
 * kiểm tra dữ liệu chung một ô. Bản cũ (superseded / deprecated) gập lại ở dưới để danh sách dataset đang dùng ngắn.
 */
export const dynamic = "force-dynamic"; // dữ liệu đổi theo lần lập chỉ mục, không build tĩnh

export default async function DatasetsPage({
  searchParams,
}: {
  searchParams: Promise<Record<string, string | string[] | undefined>>;
}) {
  const sp = await searchParams;
  const [{ data, error }, device, robots, taskList, demo, estimates, imports] = await Promise.all([
    api.GET("/api/datasets").catch(() => ({
      data: undefined,
      error: { detail: "Không kết nối được backend: kiểm tra BACKEND_URL và backend đang chạy" },
    })),
    api.GET("/api/device", {}).catch(() => ({ data: undefined })),
    api.GET("/api/robots", {}).catch(() => ({ data: undefined })),
    api.GET("/api/tasks", {}).catch(() => ({ data: undefined })),
    isDemo(),
    api.GET("/api/estimates", {}).catch(() => ({ data: undefined })),
    api.GET("/api/imports", { params: { query: { kind: "dataset" } } }).catch(() => ({ data: undefined })),
  ]);
  const offered = offeredRobots(robots.data ?? []);
  const tasks: PrepareTask[] = (taskList.data ?? []).map((t) => ({
    id: t.id,
    name: t.name ?? t.id,
    description: t.description,
    robot_id: t.robot_id,
    status: t.status,
    can_generate: t.id === SHELF_TASK || t.id in FLOW_TASK_LABEL,
  }));
  const active = (data ?? []).filter((d) => d.status === "ok" || !d.status);
  const old = (data ?? []).filter((d) => d.status && d.status !== "ok");
  const blocked = active.filter((d) => d.data_check?.status === "fail");

  return (
    <section>
      <PageHeader
        title="Bộ dữ liệu"
        subtitle="Split train để huấn luyện, validation để chọn checkpoint. Bộ test của lab không phải dataset."
        actions={
          <>
            <HfImportDialog
              kind="dataset"
              tasks={(taskList.data ?? []).map((t) => ({ id: t.id, name: t.name ?? t.id, robot_id: t.robot_id }))}
              demoOff={demo ? DEMO_OFF : null}
              defaultOpen={sp.import === "1"}
              initialLink={typeof sp.task === "string" ? sp.task : undefined}
            />
            <GenerateDatasetModal
              canGenerate={device.data?.can_generate ?? false}
              robots={offered}
              tasks={tasks}
              estimates={estimates.data}
              defaultOpen={sp.generate === "1" && !demo}
              disabled={demo}
            />
          </>
        }
      />

      {error ? (
        <Notice tone="error">{errorMessage(error)}</Notice>
      ) : !data || data.length === 0 ? (
        <EmptyState>Chưa có dataset. Thêm dataset vào datasets/lerobot rồi lập chỉ mục lại.</EmptyState>
      ) : (
        <>
          {blocked.map((d) => (
            <Notice key={d.id} tone="error">
              <span className="block max-w-[75ch] text-pretty">
                <strong className="mono">{d.id}</strong> bị chặn: {d.data_check?.reason}. Job huấn luyện trên dataset này
                bị từ chối. Bước nên làm: {d.data_check?.next_step}.
              </span>
            </Notice>
          ))}
          <div data-tour="list"><DatasetsClient active={active} old={old} demo={demo} sources={Object.fromEntries(importsById(imports.data))} /></div>
        </>
      )}
    </section>
  );
}
