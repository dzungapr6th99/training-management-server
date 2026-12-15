import { redirect } from "next/navigation";

import { HfImportDialog } from "@/components/hf-import/HfImportDialog";
import { api } from "@/lib/api/client";
import { demoLimits } from "@/lib/estimates";
import { DEMO_OFF } from "@/lib/features";
import { modelHref } from "@/lib/format";
import { mockWorkflowRows } from "@/lib/workflowMock";
import { runLineageFrom } from "@/lib/runLineage";
import { taskCapabilities } from "@/lib/taskCapabilities";
import { checkpointOptions, datasetOptions, offeredRobots } from "@/lib/trainOptions";

import DatasetsPage from "../datasets/page";
import { type TaskInfo } from "../GatewayPickers";
import RobotsPage from "../robots/page";
import ScenariosPage from "../scenarios/page";
import TasksPage from "../tasks/page";
import { type TrainModalData } from "../models/TrainModelModal";
import { type PhasePresetId } from "../train/DrFilterPanel";
import { type ActiveJobRef, type PipelineRow } from "../validate/PipelineListAndModal";
import { pipelineCandidates } from "../validate/pipelineCandidates";
import { type PrepCounts, type PrepKey, type TrainingJob, WorkflowBoard, type WorkflowStage } from "./WorkflowBoard";

/**
 * Màn Workflow: gộp Chuẩn bị (4 trang con), Model và Pipeline thành một sơ đồ. Chuẩn bị → Huấn luyện → Static →
 * Noise Dev → Jetson → Final → Duyệt → Lên robot thật; badge trên mỗi bước lọc danh sách checkpoint bên dưới (model →
 * checkpoint, mỗi checkpoint một hàng). Thay cho bảng ở /validate và /models (hai đường dẫn đó chuyển về đây).
 */
export const dynamic = "force-dynamic";

const str = (v: string | string[] | undefined) => (typeof v === "string" ? v : undefined);
const STAGE_PARAMS: WorkflowStage[] = ["train", "static", "noise", "jetson", "final", "review", "done"];
const PREP_PARAMS: PrepKey[] = ["tasks", "datasets", "scenarios", "robots"];
const PREP_JOB_TYPES = new Set(["generate", "generate-shelf", "combine", "prepare_groot"]);
const PHASES: PhasePresetId[] = ["squeeze", "both", "equal", "sqrt"];

export default async function WorkflowPage({
  searchParams,
}: {
  searchParams: Promise<Record<string, string | string[] | undefined>>;
}) {
  const sp = await searchParams;
  // Liên kết cũ /validate?open=<checkpoint> mở modal của một checkpoint: giờ là trang chi tiết checkpoint.
  const open = str(sp.open);
  if (open) redirect(modelHref(open));
  const threshold = Math.min(99, Math.max(1, Number(str(sp.thr)) || 80));

  const [
    status,
    models,
    reviewsRes,
    robotsRes,
    tasksRes,
    datasetsRes,
    estimatesRes,
    deviceRes,
    idsRes,
    lineagesRes,
    jobsRes,
    checksRes,
    featuresRes,
    scenariosRes,
  ] = await Promise.all([
    api.GET("/api/shelf/status").catch(() => ({ data: undefined })),
    api.GET("/api/models").catch(() => ({ data: undefined })),
    api.GET("/api/reviews").catch(() => ({ data: undefined })),
    api.GET("/api/robots", {}).catch(() => ({ data: undefined })),
    api.GET("/api/tasks", {}).catch(() => ({ data: undefined })),
    api.GET("/api/datasets", { params: { query: { include_old: false } } }).catch(() => ({ data: undefined })),
    api.GET("/api/estimates", {}).catch(() => ({ data: undefined })),
    api.GET("/api/device", {}).catch(() => ({ data: undefined })),
    api.GET("/api/reviews/evidence-models").catch(() => ({ data: undefined })),
    api.GET("/api/lineages").catch(() => ({ data: undefined })),
    api.GET("/api/jobs").catch(() => ({ data: undefined })),
    api.GET("/api/checks", { params: { query: { limit: 100 } } }).catch(() => ({ data: undefined })),
    api.GET("/api/features", {}).catch(() => ({ data: undefined })),
    api.GET("/api/shelf-local/benchmarks").catch(() => ({ data: undefined })),
  ]);

  // Dòng model (ADR-016) gồm run gốc và các run huấn luyện tiếp: gộp checkpoint theo dòng, "Lần N" đánh số run trong dòng.
  const runLineageMap = new Map<string, { id: string; name: string; runNo: number }>();
  for (const l of lineagesRes.data ?? []) {
    (l.run_ids ?? []).forEach((rid, i) => runLineageMap.set(rid, { id: l.id, name: l.name || l.id, runNo: i + 1 }));
  }
  const runLineage = await runLineageFrom(lineagesRes.data);

  const st = status.data;
  const devBenchmarks = (st?.benchmarks ?? []).filter((b) => b.splits.dev).map((b) => b.version);
  const scenesPerRun = Object.fromEntries(
    (st?.benchmarks ?? []).map((b) => {
      const counts = (b.splits.dev?.feasible_by_suite ?? {}) as Record<string, number>;
      return [b.version, Object.values(counts).reduce((a, n) => a + n, 0)];
    }),
  );

  const robots = offeredRobots(robotsRes.data ?? []);
  const evalTasks = (tasksRes.data ?? []).map((t) => ({
    id: t.id,
    name: t.name ?? t.id,
    robot_id: t.robot_id ?? null,
    status: t.status ?? null,
    capabilities: t.capabilities ?? null,
  }));
  const trainTasks: Record<string, TaskInfo> = {};
  for (const t of tasksRes.data ?? []) {
    trainTasks[t.id] = { name: t.name ?? t.id, description: t.description, robot_id: t.robot_id, status: t.status };
  }
  const latestVerdicts: Record<string, string> = {};
  for (const ch of checksRes.data ?? []) latestVerdicts[ch.model_id] ??= ch.status;
  const candidates = pipelineCandidates(models.data, datasetsRes.data, runLineage);

  const modelTypeMap = new Map((models.data ?? []).map((m) => [m.id, m.model_type ?? "?"]));
  const reviewMap = new Map((reviewsRes.data ?? []).map((r) => [r.model_id, r]));

  // DB-first: lấy danh sách checkpoint từ bảng `model` (GET /api/models) làm nguồn chính, không lấy ID mồ côi trên đĩa.
  const dbModelIds = (models.data ?? []).map((m) => m.id);
  const rawIds = dbModelIds.length > 0 ? dbModelIds : (idsRes.data ?? []);
  const ids = rawIds.filter((id) => id !== "expert" && id !== "classic_bt" && id !== "hybrid_bt");

  const rows: PipelineRow[] = await Promise.all(
    ids.map(async (runId) => {
      const [evRes, evalRes] = await Promise.all([
        api
          .GET("/api/reviews/evidence", { params: { query: { model_id: runId, threshold } } })
          .catch(() => ({ data: undefined })),
        api.GET("/api/shelf/evals", { params: { query: { model_id: runId, threshold } } }).catch(() => ({ data: undefined })),
      ]);
      const ev = evRes.data;
      const list = evalRes.data ?? [];
      const bench = ev?.benchmark ?? list.filter((s) => s.split === "dev").at(-1)?.benchmark;
      const cand = candidates.find((c) => c.id === runId);
      const taskId = ev?.task_id ?? cand?.task_id ?? null;
      const caps = taskCapabilities(evalTasks.find((t) => t.id === taskId));
      const isShelf = caps.eval_kind === "noise_set" || (caps.eval_kind === "local_fc" && ev?.benchmark != null);
      const job = (key: string): ActiveJobRef | undefined => {
        const s = ev?.stages.find((x) => x.key === key);
        return s?.job_id != null && (s.job_status === "queued" || s.job_status === "running")
          ? { id: s.job_id, status: s.job_status }
          : undefined;
      };
      const rev = reviewMap.get(runId);
      const lin = runLineageMap.get(runId.split("/")[0]);
      return {
        runId,
        modelType: modelTypeMap.get(runId) ?? "?",
        robotId: cand?.robot_id ?? null,
        taskId,
        taskName: ev?.task_name ?? null,
        datasetId: cand?.dataset_id ?? null,
        evalKind: caps.eval_kind,
        lineageId: lin?.id ?? runId.split("/")[0],
        lineageName: lin?.name ?? null,
        runNo: lin?.runNo ?? null,
        benchmark: bench ?? "—",
        gate1Overall: rev?.gate1_status ?? null,
        gate1Warnings: rev?.gate1_warnings ?? 0,
        gate1Failed: rev?.gate1_failed ?? 0,
        gate2Verdict: rev?.gate2_verdict ?? null,
        reviewDecision: rev?.latest?.decision ?? null,
        devSummary: isShelf ? list.find((s) => s.split === "dev" && s.benchmark === bench) : undefined,
        testSummary: isShelf ? list.find((s) => s.split === "test" && s.benchmark === bench) : undefined,
        devJob: job("noise_dev"),
        testJob: job("final"),
        jetsonJob: job("jetson"),
        evidence: ev,
      };
    }),
  );

  // ?mock=1 (chỉ khi chạy dev): thêm checkpoint mẫu ở các bước sau để xem giao diện; không ghi DB.
  if (str(sp.mock) === "1" && process.env.NODE_ENV !== "production") rows.push(...mockWorkflowRows());

  const jobs = jobsRes.data ?? [];
  const active = (j: (typeof jobs)[number]) => j.status === "queued" || j.status === "running";
  const param = (p: Record<string, unknown> | undefined, k: string) => {
    const v = p?.[k];
    return typeof v === "string" || typeof v === "number" ? String(v) : null;
  };
  const training: TrainingJob[] = jobs
    .filter((j) => j.type === "train" && active(j))
    .map((j) => ({
      id: j.id,
      name: j.name ?? null,
      status: j.status ?? "queued",
      started: j.started ?? j.created ?? null,
      model: param(j.params, "model"),
      dataset: param(j.params, "dataset"),
      steps: param(j.params, "steps"),
      lastCheckpoint: j.last_checkpoint ?? null,
    }));

  const prep: PrepCounts = {
    tasks: tasksRes.data?.length ?? null,
    datasets: datasetsRes.data?.length ?? null,
    scenarios: scenariosRes.data?.length ?? null,
    robots: robots.length,
    datasetJobs: jobs.filter((j) => PREP_JOB_TYPES.has(j.type ?? "") && active(j)).length,
  };

  // Bấm một mục Chuẩn bị: danh sách của trang đó hiện ngay dưới sơ đồ (render trang đó ở đây, server lấy dữ liệu).
  const view = str(sp.view) ?? str(sp.stage);
  const prepView = PREP_PARAMS.find((k) => k === view);
  const subParams = Promise.resolve(sp);
  const prepPanel =
    prepView === "tasks" ? (
      <TasksPage />
    ) : prepView === "datasets" ? (
      <DatasetsPage searchParams={subParams} />
    ) : prepView === "scenarios" ? (
      <ScenariosPage searchParams={subParams} />
    ) : prepView === "robots" ? (
      <RobotsPage searchParams={subParams} />
    ) : null;

  const phase = str(sp.phase) as PhasePresetId | undefined;
  const trainData: TrainModalData = {
    robots,
    datasets: datasetOptions(datasetsRes.data ?? []),
    checkpoints: checkpointOptions(models.data ?? [], runLineage),
    verdicts: latestVerdicts,
    tasks: trainTasks,
    demo: featuresRes.data?.demo ?? false,
    limits: demoLimits(featuresRes.data),
    estimates: estimatesRes.data,
    canGenerate: deviceRes.data?.can_generate ?? true,
  };

  return (
    <section>
      <WorkflowBoard
        rows={rows}
        training={training}
        prep={prep}
        trainData={trainData}
        loadError={!models.data && !idsRes.data}
        initialView={prepView ?? STAGE_PARAMS.find((s) => s === view)}
        prepView={prepView ?? null}
        prepPanel={prepPanel}
        importAction={
          <HfImportDialog
            key="hf"
            kind="checkpoint"
            tasks={evalTasks.map((t) => ({ id: t.id, name: t.name, robot_id: t.robot_id }))}
            demoOff={featuresRes.data?.demo ? DEMO_OFF : null}
            defaultOpen={view === "static" && str(sp.import) === "1"}
          />
        }
        quickEval={{ devBenchmarks, scenesPerRun, tasks: evalTasks }}
        trainInitial={{
          initialRobot: str(sp.robot),
          initialModelType: str(sp.type),
          initialDataset: str(sp.dataset),
          initialInit: str(sp.init),
          initialPhasePreset: phase && PHASES.includes(phase) ? phase : undefined,
          lockContinue: str(sp.lock) === "1",
          defaultOpen: str(sp.train) === "1" || Boolean(str(sp.init)),
        }}
      />
    </section>
  );
}
