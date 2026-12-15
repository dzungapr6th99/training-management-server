import Link from "next/link";

import { Notice, PageHeader, Tag } from "@/components/app";
import { api, errorMessage } from "@/lib/api/client";
import { FLOW_TASK_LABEL } from "@/lib/flow";
import { demoLimits } from "@/lib/estimates";
import { formatInt } from "@/lib/format";
import { GROUPS, type GroupId, type Range } from "@/lib/shelfScope";
import { loadRunLineage } from "@/lib/runLineage";
import { checkpointOptions, datasetOptions, offeredRobots } from "@/lib/trainOptions";

import { type TaskInfo } from "../GatewayPickers";
import { GatewayTrainForm } from "../GatewayTrainForm";

/**
 * Bước 2 của luồng: form huấn luyện của cổng vào (ACT, SmolVLA, TurboVLA; preset Thử nhanh / Tiêu chuẩn), và các lượt
 * gần đây để theo dõi. Dữ liệu nạp giống nhánh Huấn luyện ở cổng vào.
 */
export const dynamic = "force-dynamic";

const offline = { detail: "Không kết nối được backend: kiểm tra BACKEND_URL và backend đang chạy" };

/** `?ranges={"visual":[lo,hi],...}` (bước Cải thiện): bộ lọc DR điền sẵn; sai định dạng thì bỏ qua. */
function parseRanges(raw: string | undefined): Partial<Record<GroupId, Range>> | undefined {
  if (!raw) return undefined;
  try {
    const obj = JSON.parse(raw) as Record<string, [number, number]>;
    const out: Partial<Record<GroupId, Range>> = {};
    for (const g of GROUPS) if (Array.isArray(obj[g.id])) out[g.id] = { lo: Number(obj[g.id][0]), hi: Number(obj[g.id][1]) };
    return Object.keys(out).length ? out : undefined;
  } catch {
    return undefined;
  }
}

const one = (v: string | string[] | undefined) => (typeof v === "string" ? v : undefined);

export default async function TrainPage({
  searchParams,
}: {
  searchParams: Promise<Record<string, string | string[] | undefined>>;
}) {
  const sp = await searchParams;
  const [runLineage, models, checks, device, datasets, robots, taskList, features, estimates, runs] = await Promise.all([
    loadRunLineage(),
    api.GET("/api/models").catch(() => ({ data: undefined, error: offline })),
    api.GET("/api/checks", { params: { query: { limit: 100 } } }).catch(() => ({ data: undefined, error: offline })),
    api.GET("/api/device", {}).catch(() => ({ data: undefined, error: offline })),
    api.GET("/api/datasets", { params: { query: { include_old: false } } }).catch(() => ({ data: undefined, error: offline })),
    api.GET("/api/robots", {}).catch(() => ({ data: undefined })),
    api.GET("/api/tasks", {}).catch(() => ({ data: undefined })),
    api.GET("/api/features", {}).catch(() => ({ data: undefined })),
    api.GET("/api/estimates", {}).catch(() => ({ data: undefined })),
    api.GET("/api/runs").catch(() => ({ data: undefined, error: offline })),
  ]);
  const tasks: Record<string, TaskInfo> = {};
  for (const t of taskList.data ?? [])
    tasks[t.id] = {
      name: t.name ?? t.id,
      description: t.description,
      robot_id: t.robot_id,
      status: t.status,
      can_generate: t.id in FLOW_TASK_LABEL,
    };
  const offered = offeredRobots(robots.data ?? []);
  const latestVerdicts: Record<string, string> = {};
  for (const c of checks.data ?? []) latestVerdicts[c.model_id] ??= c.status;
  const recent = (runs.data ?? []).slice(0, 5);

  return (
    <section>
      <PageHeader
        title="Huấn luyện"
        subtitle="Chọn điểm bắt đầu, model và số bước. Loss giảm chưa có nghĩa robot làm được: candidate vẫn phải qua bước Đánh giá."
      />

      {datasets.error ? (
        <Notice tone="error">{errorMessage(datasets.error)}</Notice>
      ) : !datasets.data || datasets.data.length === 0 ? (
        <Notice>
          Chưa có dataset đang dùng. Sinh ở <Link href="/datasets?generate=1">Bộ dữ liệu</Link> hoặc{" "}
          <Link href="/datasets">xem danh sách</Link>.
        </Notice>
      ) : (
        <div className="max-w-3xl rounded-2xl border bg-card p-5 shadow-sm md:p-7">
          <GatewayTrainForm
            acceptTrainProposal
            robots={offered}
            datasets={datasetOptions(datasets.data)}
            checkpoints={checkpointOptions(models.data ?? [], runLineage)}
            verdicts={latestVerdicts}
            tasks={tasks}
            demo={features.data?.demo ?? false}
            limits={demoLimits(features.data)}
            estimates={estimates.data}
            canGenerate={device.data?.can_generate ?? true}
            initialRobot={one(sp.robot)}
            initialModelType={one(sp.type)}
            initialDataset={one(sp.dataset)}
            initialInit={one(sp.init)}
            initialFilter={parseRanges(one(sp.ranges))}
            lockContinue={one(sp.lock) === "1"}
          />
        </div>
      )}

      <div className="mt-10 mb-3 flex items-baseline justify-between gap-3">
        <h2 className="m-0 text-sm font-semibold text-muted-foreground">Lượt huấn luyện gần đây</h2>
        <Link href="/training" className="text-sm">
          Xem tất cả
        </Link>
      </div>
      {runs.error ? (
        <Notice tone="error">{errorMessage(runs.error)}</Notice>
      ) : recent.length === 0 ? (
        <Notice>Chưa có lượt huấn luyện nào.</Notice>
      ) : (
        <ul className="grid max-w-3xl gap-2">
          {recent.map((run) => {
            return (
              <li key={run.id}>
                <Link
                  href={`/training/${encodeURIComponent(run.id)}`}
                  className="flex flex-wrap items-center gap-x-4 gap-y-1 rounded-xl border bg-card px-4 py-3 text-sm hover:bg-accent/50 hover:no-underline"
                >
                  <span className="min-w-0 flex-1 truncate font-mono text-foreground">{run.id}</span>
                  <Tag tone="neutral">{run.model_type}</Tag>
                  <span className="text-muted-foreground tabular-nums">
                    {run.steps != null ? `${formatInt(run.steps)} bước` : ""} · {run.dataset_id}
                  </span>
                </Link>
              </li>
            );
          })}
        </ul>
      )}
    </section>
  );
}
