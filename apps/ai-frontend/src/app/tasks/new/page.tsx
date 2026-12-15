import { Notice, PageHeader } from "@/components/app";
import { api, errorMessage } from "@/lib/api/client";
import { DEMO_OFF, isDemo } from "@/lib/features";
import { offeredRobots } from "@/lib/trainOptions";

import { TaskCreateForm } from "./TaskCreateForm";

/** Thêm tác vụ từ web (ADR-015): để dataset tải lên có tác vụ của lab mình. `?robot=` chọn sẵn robot (từ cổng vào). */
export const dynamic = "force-dynamic";

export default async function NewTaskPage({ searchParams }: { searchParams: Promise<{ robot?: string }> }) {
  const { robot } = await searchParams;
  const demo = await isDemo();
  // Chỉ admin thêm tác vụ (ADR-023); backend cũng chặn (403). Chế độ dev không kiểm.
  const me = (await api.GET("/api/me").catch(() => ({ data: undefined }))).data;
  const allowed = me ? me.mode === "dev" || !!me.admin : false;
  const { data, error } = await api.GET("/api/robots").catch(() => ({
    data: undefined,
    error: { detail: "Không kết nối được backend: kiểm tra BACKEND_URL và backend đang chạy" },
  }));
  return (
    <section>
      <PageHeader
        title="Thêm tác vụ"
        subtitle="Khai tác vụ của lab bạn để tải dataset lên cho tác vụ đó."
        crumbs={[{ label: "Tác vụ", href: "/tasks" }, { label: "Thêm tác vụ" }]}
      />
      {demo ? (
        <Notice tone="warn">{DEMO_OFF}.</Notice>
      ) : !allowed ? (
        <Notice>Chỉ admin thêm được tác vụ. Nhờ admin thêm tác vụ cho robot của bạn.</Notice>
      ) : error ? (
        <Notice tone="error">{errorMessage(error)}</Notice>
      ) : (
        <TaskCreateForm robots={offeredRobots(data ?? [])} initialRobot={robot} />
      )}
    </section>
  );
}
