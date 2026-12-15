import { type CopilotFormsProps } from "@/app/GatewayAgent";
import { pipelineCandidates } from "@/app/validate/pipelineCandidates";
import { type TaskInfo } from "@/app/GatewayPickers";
import { api, type Schema } from "@/lib/api/client";
import type { paths } from "@/lib/api/schema";
import { demoLimits, type Estimates } from "@/lib/estimates";
import { FLOW_TASK_LABEL, type FlowTask } from "@/lib/flow";
import { SHELF_TASK } from "@/lib/shelfScope";
import { loadRunLineage, type RunLineage } from "@/lib/runLineage";
import { checkpointOptions, datasetOptions, offeredRobots } from "@/lib/trainOptions";

type Get200<P extends keyof paths> = paths[P] extends {
  get: { responses: { 200: { content: { "application/json": infer R } } } };
}
  ? R
  : never;

export type CopilotFormInputs = {
  models?: Schema<"ModelSummary">[];
  checks?: Schema<"CheckSummary">[];
  device?: Get200<"/api/device">;
  datasets?: Schema<"DatasetSummary">[];
  robots?: Schema<"RobotSummary">[];
  tasks?: Schema<"TaskSummary">[];
  features?: Get200<"/api/features">;
  estimates?: Estimates;
  shelfStatus?: Get200<"/api/shelf/status">;
  /** Dòng model của mỗi run (`loadRunLineage`): bộ chọn checkpoint gom theo dòng, vẽ cây "Lần N". */
  runLineage?: RunLineage;
};

export function buildCopilotForms({
  models = [],
  checks = [],
  device,
  datasets = [],
  robots = [],
  tasks: taskList = [],
  features,
  estimates,
  shelfStatus,
  runLineage,
}: CopilotFormInputs): CopilotFormsProps {
  const demo = features?.demo ?? false;
  const limits = demoLimits(features);
  const offered = offeredRobots(robots);

  const tasks: Record<string, TaskInfo> = {};
  for (const t of taskList) {
    tasks[t.id] = {
      name: t.name ?? t.id,
      description: t.description,
      robot_id: t.robot_id,
      status: t.status,
      can_generate: t.id in FLOW_TASK_LABEL,
    };
  }

  const latestVerdicts: Record<string, string> = {};
  for (const c of checks) latestVerdicts[c.model_id] ??= c.status;

  const benchList = shelfStatus?.benchmarks ?? [];
  const existingSplits: Record<string, { dev: boolean; test: boolean }> = {};
  for (const b of benchList) existingSplits[b.version] = { dev: Boolean(b.splits.dev), test: Boolean(b.splits.test) };

  const scenesPerRun = Object.fromEntries(
    benchList.map((b) => {
      const counts = (b.splits.dev?.feasible_by_suite ?? {}) as Record<string, number>;
      return [b.version, Object.values(counts).reduce((a, n) => a + n, 0)];
    }),
  );

  return {
    prepare: {
      canGenerate: device?.can_generate ?? true,
      robots: offered,
      tasks: taskList.map((t) => ({
        id: t.id,
        name: t.name ?? t.id,
        description: t.description,
        robot_id: t.robot_id,
        status: t.status,
        can_generate: t.id === SHELF_TASK || t.id in FLOW_TASK_LABEL,
      })),
      estimates,
    },
    noiseSet: {
      canGenerate: device?.can_generate ?? true,
      nextVersion: `v${benchList.length + 1}`,
      existingSplits,
      robots: offered,
      tasks: taskList.map((t) => ({
        id: t.id,
        name: t.name ?? t.id,
        description: t.description ?? null,
        robot_id: t.robot_id ?? null,
        status: t.status ?? null,
      })),
    },
    train: {
      robots: offered,
      datasets: datasetOptions(datasets),
      checkpoints: checkpointOptions(models, runLineage),
      verdicts: latestVerdicts,
      tasks,
      demo,
      limits,
      estimates,
      canGenerate: device?.can_generate ?? true,
    },
    check: {
      devBenchmarks: benchList.filter((b) => b.splits.dev).map((b) => b.version),
      scenesPerRun,
      candidates: pipelineCandidates(models, datasets, runLineage),
      robots: offered,
      tasks: taskList.map((t) => ({
        id: t.id,
        name: t.name ?? t.id,
        robot_id: t.robot_id ?? null,
        status: t.status ?? null,
        capabilities: t.capabilities ?? null,
      })),
      estimates,
      jetsonReady: device?.jetson_configured ?? false,
    },
  };
}

export async function fetchCopilotForms(): Promise<CopilotFormsProps> {
  const [runLineage, models, checks, device, datasets, robots, tasks, features, estimates, shelfStatus] = await Promise.all([
    loadRunLineage(),
    api.GET("/api/models").catch(() => ({ data: undefined })),
    api.GET("/api/checks", { params: { query: { limit: 100 } } }).catch(() => ({ data: undefined })),
    api.GET("/api/device", {}).catch(() => ({ data: undefined })),
    api.GET("/api/datasets", { params: { query: { include_old: false } } }).catch(() => ({ data: undefined })),
    api.GET("/api/robots", {}).catch(() => ({ data: undefined })),
    api.GET("/api/tasks", {}).catch(() => ({ data: undefined })),
    api.GET("/api/features", {}).catch(() => ({ data: undefined })),
    api.GET("/api/estimates", {}).catch(() => ({ data: undefined })),
    api.GET("/api/shelf/status").catch(() => ({ data: undefined })),
  ]);

  return buildCopilotForms({
    models: models.data,
    checks: checks.data,
    device: device.data,
    datasets: datasets.data,
    robots: robots.data,
    tasks: tasks.data,
    features: features.data,
    estimates: estimates.data,
    shelfStatus: shelfStatus.data,
    runLineage,
  });
}

export function buildGatewayTaskMap(taskList: Schema<"TaskSummary">[] = []): Record<string, TaskInfo> {
  const tasks: Record<string, TaskInfo> = {};
  for (const t of taskList) {
    tasks[t.id] = {
      name: t.name ?? t.id,
      description: t.description,
      robot_id: t.robot_id,
      status: t.status,
      can_generate: t.id in FLOW_TASK_LABEL,
    };
  }
  return tasks;
}

export type { FlowTask };
