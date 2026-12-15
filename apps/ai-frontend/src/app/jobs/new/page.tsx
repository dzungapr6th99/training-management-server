import { Notice, PageHeader } from "@/components/app";
import { api, errorMessage } from "@/lib/api/client";

import { TrainJobForm } from "./TrainJobForm";

/**
 * Chạy huấn luyện mới (wireframe T5, bản showcase). Form chỉ có những gì backend nhận:
 * dataset, ACT / SmolVLA / TurboVLA, số bước, batch, tên run. OpenVLA / GR00T, mode LoRA, chọn vật thể,
 * domain randomization, ước lượng GPU-giờ: sau MVP (roadmap mục 4).
 */
export const dynamic = "force-dynamic";

export default async function NewJobPage({ searchParams }: { searchParams: Promise<{ init?: string; robot?: string; dataset?: string }> }) {
  const { init, robot, dataset } = await searchParams;
  const [{ data, error }, models] = await Promise.all([
    api.GET("/api/datasets", { params: { query: { include_old: false } } }).catch(() => ({
      data: undefined,
      error: { detail: "Không kết nối được backend: kiểm tra BACKEND_URL và backend đang chạy" },
    })),
    api.GET("/api/models").catch(() => ({ data: undefined })),
  ]);

  return (
    <section>
      <PageHeader
        title="Chạy huấn luyện mới"
        subtitle="Đưa một job huấn luyện vào hàng chờ. Backend kiểm dataset, tên run và môi trường trước khi nhận."
        crumbs={[{ label: "Hàng chờ", href: "/jobs" }, { label: "Chạy huấn luyện mới" }]}
      />
      {error ? (
        <Notice tone="error">{errorMessage(error)}</Notice>
      ) : !data || data.length === 0 ? (
        <Notice>Chưa có dataset đang dùng (ok). Thêm dataset ở Datasets trước.</Notice>
      ) : (
        <TrainJobForm
          datasets={data.map((d) => ({
            id: d.id,
            robot: d.robot_id,
            episodes: d.episodes,
            features: d.features,
            blocked: d.data_check?.status === "fail" ? d.data_check.label : null,
            split: d.split,
            state_dim: d.state_dim,
            action_dim: d.action_dim,
          }))}
          checkpoints={(models.data ?? [])
            .filter((m) => ["act", "smolvla", "turbovla", "groot"].includes(m.model_type ?? ""))
            .map((m) => ({
              id: m.id,
              model_type: m.model_type as "act" | "smolvla" | "turbovla" | "groot",
              robot: m.robot_id,
              state_dim: m.state_dim,
              action_dim: m.action_dim,
              status: m.status,
            }))}
          initialInit={init}
          initialRobot={robot}
          initialDataset={dataset}
        />
      )}
    </section>
  );
}
