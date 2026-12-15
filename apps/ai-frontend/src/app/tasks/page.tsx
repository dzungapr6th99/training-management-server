import { EmptyState, Notice, PageHeader } from "@/components/app";
import { api, errorMessage } from "@/lib/api/client";
import { DEMO_OFF, isDemo } from "@/lib/features";
import { offeredRobots } from "@/lib/trainOptions";

import { CreateTaskModal } from "./CreateTaskModal";
import { TasksTable } from "./TasksTable";

/**
 * Tasks (wireframe T10, roadmap Giai đoạn 2): tác vụ theo robot, mô tả, số dataset / eval.
 * Tác vụ có sẵn khai trong registry của Training app; tác vụ thêm từ web (ADR-015) chưa có sim (`sim_script` rỗng).
 */
export const dynamic = "force-dynamic";

export default async function TasksPage() {
  const [demo, tasksRes, robotsRes] = await Promise.all([
    isDemo(),
    api.GET("/api/tasks").catch(() => ({
      data: undefined,
      error: { detail: "Không kết nối được backend: kiểm tra BACKEND_URL và backend đang chạy" },
    })),
    api.GET("/api/robots").catch(() => ({
      data: undefined,
      error: undefined,
    })),
  ]);
  const { data, error } = tasksRes;
  const robots = offeredRobots(robotsRes.data ?? []);

  return (
    <section>
      <PageHeader
        title="Tác vụ"
        subtitle="Danh sách tác vụ theo từng robot và mô tả nhiệm vụ trong sim."
        crumbs={[{ label: "Tác vụ" }]}
        actions={<CreateTaskModal robots={robots} demoOff={demo ? DEMO_OFF : null} />}
      />

      {error ? (
        <Notice tone="error">{errorMessage(error)}</Notice>
      ) : !data || data.length === 0 ? (
        <EmptyState>Chưa có tác vụ. Thêm tác vụ ở nút bên trên, hoặc khai trong registry của Training app.</EmptyState>
      ) : (
        <div data-tour="list"><TasksTable tasks={data} /></div>
      )}
    </section>
  );
}
