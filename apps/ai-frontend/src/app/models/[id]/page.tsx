import { CircleHelp } from "lucide-react";
import Link from "next/link";
import { notFound } from "next/navigation";

import { Notice, PageHeader } from "@/components/app";
import { RobotPicture } from "@/components/robot/RobotPicture";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { api, errorMessage } from "@/lib/api/client";
import { buildProgress, loadEvalData } from "@/lib/evalProgress";
import { formatDateTime } from "@/lib/format";
import { demoLimits } from "@/lib/estimates";
import { loadRunLineage } from "@/lib/runLineage";
import { checkpointOptions, datasetOptions, offeredRobots } from "@/lib/trainOptions";

import { LineageTree } from "./LineageTree";

/**
 * Trang một model (dòng huấn luyện, ADR-016): khung thông tin chung, rồi cây huấn luyện. Mỗi lần huấn luyện là một hàng
 * checkpoint; lần huấn luyện tiếp rẽ nhánh từ checkpoint cha, nên huấn luyện tiếp nhiều lần từ cùng một checkpoint vẫn
 * vẽ đúng. Bấm một checkpoint để xem kết quả huấn luyện, chuỗi kiểm tra và thao tác của nó.
 */
export const dynamic = "force-dynamic";

export default async function ModelLineagePage({ params }: { params: Promise<{ id: string }> }) {
  const { id: raw } = await params;
  const id = decodeURIComponent(raw);
  const [line, evalData, datasetsRes, runOwners, tasksRes, robotsRes, shelfRes, estimatesRes, deviceRes, modelsRes, trainDatasetsRes, checksRes, featuresRes, runLineage] =
    await Promise.all([
    api
      .GET("/api/lineage", { params: { query: { id } } })
      .catch(() => ({ data: undefined, error: { detail: "Không kết nối được backend" }, response: undefined })),
    loadEvalData(),
    api.GET("/api/datasets").catch(() => ({ data: undefined })),
    api.GET("/api/access/summary", { params: { query: { kind: "run" } } }).catch(() => ({ data: undefined })),
    api.GET("/api/tasks").catch(() => ({ data: undefined })),
    api.GET("/api/robots").catch(() => ({ data: undefined })),
    api.GET("/api/shelf/status").catch(() => ({ data: undefined })),
    api.GET("/api/estimates", {}).catch(() => ({ data: undefined })),
    api.GET("/api/device", {}).catch(() => ({ data: undefined })),
    // Modal huấn luyện tiếp (như trang /models).
    api.GET("/api/models").catch(() => ({ data: undefined })),
    api.GET("/api/datasets", { params: { query: { include_old: false } } }).catch(() => ({ data: undefined })),
    api.GET("/api/checks", { params: { query: { limit: 100 } } }).catch(() => ({ data: undefined })),
    api.GET("/api/features", {}).catch(() => ({ data: undefined })),
    loadRunLineage(),
  ]);
  if (line.response?.status === 404) notFound();
  const crumbs = [{ label: "Model", href: "/models" }, { label: id }];
  if (line.error || !line.data) {
    return (
      <section>
        <PageHeader title={id} crumbs={crumbs} />
        <Notice tone="error">{errorMessage(line.error)}</Notice>
      </section>
    );
  }
  const l = {
    ...line.data,
    runs: (line.data.runs ?? []).map((r) => ({ ...r, checkpoints: r.checkpoints ?? [] })),
  };
  const progress = buildProgress(evalData);
  const verdicts: Record<string, string> = {};
  for (const ch of checksRes.data ?? []) verdicts[ch.model_id] ??= ch.status;
  const own = new Set(l.runs.flatMap((r) => r.checkpoints.map((c) => c.model_id)));

  const taskByDataset = new Map(
    (datasetsRes.data ?? []).filter((d) => Boolean(d.task_id)).map((d) => [d.id, d.task_id as string]),
  );
  const taskMeta = new Map(
    (tasksRes.data ?? []).map((t) => [t.id, { name: t.name ?? null, description: t.description ?? null }]),
  );
  const robotMeta = l.robot_id ? (robotsRes.data ?? []).find((r) => r.id === l.robot_id) : undefined;
  const byRun = new Map((runOwners.data ?? []).map((o) => [o.id, o]));
  const tasks = Array.from(
    new Set(l.runs.map((r) => (r.dataset_id ? taskByDataset.get(r.dataset_id) : undefined)).filter((v): v is string => Boolean(v))),
  );
  const runIds = l.runs.map((r) => r.run_id).filter((v): v is string => Boolean(v));
  const owner = runIds[0] ? (byRun.get(runIds[0])?.owner ?? null) : null;
  const lastUpdated =
    runIds
      .flatMap((r) => [byRun.get(r)?.last_change, byRun.get(r)?.created])
      .filter((v): v is string => Boolean(v))
      .sort()
      .at(-1) ?? null;

  return (
    <section>
      <PageHeader title={l.name ?? l.id} crumbs={[{ label: "Model", href: "/models" }, { label: l.name ?? l.id }]} />

      <div className="mb-6 flex flex-col gap-5 rounded-xl border bg-card p-4 sm:flex-row sm:items-start">
        {l.robot_id ? (
          <Link
            href={`/robots/${encodeURIComponent(l.robot_id)}`}
            className="gt-edge group flex w-full shrink-0 items-center gap-3 rounded-lg border bg-muted/20 p-2 hover:bg-muted/50 sm:w-48 sm:flex-col sm:items-stretch sm:gap-2"
          >
            <RobotPicture
              robotId={l.robot_id}
              urdf={robotMeta?.urdf}
              kind={robotMeta?.kind}
              className="aspect-[4/3] w-24 shrink-0 rounded-md border sm:w-full"
            />
            <div className="grid min-w-0 gap-0.5 px-1">
              <span className="truncate text-sm font-medium group-hover:underline">
                {robotMeta?.name ?? l.robot_id}
              </span>
              <span className="mono truncate text-xs text-muted-foreground">{l.robot_id}</span>
            </div>
          </Link>
        ) : null}

        <dl className="grid flex-1 gap-2.5 text-sm">
          <div className="grid gap-1 sm:grid-cols-[10rem_minmax(0,1fr)] sm:items-baseline">
            <dt className="text-xs text-muted-foreground">Kiến trúc</dt>
            <dd className="mono font-medium">{l.model_type ?? "—"}</dd>
          </div>
          <div className="grid gap-1 sm:grid-cols-[10rem_minmax(0,1fr)] sm:items-baseline">
            <dt className="text-xs text-muted-foreground">Tác vụ</dt>
            <dd className="flex flex-wrap items-center gap-x-2 gap-y-1">
              {tasks.length === 0 ? (
                <span className="mono font-medium">—</span>
              ) : (
                tasks.map((taskId) => {
                  const info = taskMeta.get(taskId);
                  const tip = [info?.name, info?.description].filter(Boolean).join(": ");
                  return (
                    <span key={taskId} className="inline-flex items-center gap-1">
                      <span className="mono font-medium">{taskId}</span>
                      {tip ? (
                        <Tooltip>
                          <TooltipTrigger asChild>
                            <button
                              type="button"
                              aria-label={`Mô tả tác vụ ${taskId}`}
                              className="inline-flex text-muted-foreground hover:text-foreground"
                            >
                              <CircleHelp className="size-3.5" aria-hidden />
                            </button>
                          </TooltipTrigger>
                          <TooltipContent className="max-w-xs">{tip}</TooltipContent>
                        </Tooltip>
                      ) : null}
                    </span>
                  );
                })
              )}
            </dd>
          </div>
          <div className="grid gap-1 sm:grid-cols-[10rem_minmax(0,1fr)] sm:items-baseline">
            <dt className="text-xs text-muted-foreground">Số lần huấn luyện</dt>
            <dd className="font-medium tabular-nums">
              {l.runs.length} lần · {l.n_checkpoints} checkpoint
            </dd>
          </div>
          <div className="grid gap-1 sm:grid-cols-[10rem_minmax(0,1fr)] sm:items-baseline">
            <dt className="text-xs text-muted-foreground">Người tạo · cập nhật</dt>
            <dd className="flex flex-wrap items-baseline gap-x-2 gap-y-0.5">
              <span className={owner ? "mono font-medium" : "text-muted-foreground"}>{owner ?? (runIds.length ? "Kỹ sư" : "Có sẵn")}</span>
              {lastUpdated ? (
                <span className="text-xs text-muted-foreground tabular-nums">{formatDateTime(lastUpdated)}</span>
              ) : null}
            </dd>
          </div>
        </dl>
      </div>

      <LineageTree
        runs={l.runs}
        latestModelId={l.latest_model_id}
        progress={Object.fromEntries([...own].flatMap((m) => (progress.has(m) ? [[m, progress.get(m)!]] : [])))}
        modelType={l.model_type}
        robotId={l.robot_id}
        taskOf={Object.fromEntries(taskByDataset)}
        train={{
          robots: offeredRobots(robotsRes.data ?? []),
          datasets: datasetOptions(trainDatasetsRes.data ?? []),
          checkpoints: checkpointOptions(modelsRes.data ?? [], runLineage),
          verdicts,
          tasks: Object.fromEntries(
            (tasksRes.data ?? []).map((t) => [
              t.id,
              { name: t.name ?? t.id, description: t.description, robot_id: t.robot_id, status: t.status },
            ]),
          ),
          demo: featuresRes.data?.demo ?? false,
          limits: demoLimits(featuresRes.data),
          estimates: estimatesRes.data,
          canGenerate: deviceRes.data?.can_generate ?? true,
        }}
        evalForm={{
          // Như form "Bắt đầu đánh giá" của trang checkpoint.
          devBenchmarks: (shelfRes.data?.benchmarks ?? []).filter((b) => b.splits.dev).map((b) => b.version),
          scenesPerRun: Object.fromEntries(
            (shelfRes.data?.benchmarks ?? []).map((b) => [
              b.version,
              Object.values((b.splits.dev?.feasible_by_suite ?? {}) as Record<string, number>).reduce((a, n) => a + n, 0),
            ]),
          ),
          robots: offeredRobots(robotsRes.data ?? []),
          tasks: (tasksRes.data ?? []).map((t) => ({
            id: t.id,
            name: t.name ?? t.id,
            robot_id: t.robot_id ?? null,
            status: t.status ?? null,
            capabilities: t.capabilities ?? null,
          })),
          estimates: estimatesRes.data,
          jetsonReady: Boolean(deviceRes.data?.jetson_configured),
        }}
      />

    </section>
  );
}
