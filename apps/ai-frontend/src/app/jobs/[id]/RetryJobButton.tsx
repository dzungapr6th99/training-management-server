"use client";

import { RotateCcw } from "lucide-react";
import { useRouter } from "next/navigation";
import { useState } from "react";

import { Button } from "@/components/app";
import { deniedReason, useAccess } from "@/lib/access";
import { api, errorMessage, type Schema } from "@/lib/api/client";
import { type FlowTask } from "@/lib/flow";

type TrainReq = Schema<"TrainJobRequest">;
type GenReq = Schema<"GenerateJobRequest">;
type ShelfReq = Schema<"ShelfGenerateJobRequest">;

/**
 * Job test sim / cổng 2 ghi checkpoint trong `params.models` (khóa "model" = một checkpoint, khóa khác = món của tác vụ
 * shop → checkpoint), không có `params.model_id`: dựng lại `model_id` / `routes` của request từ đó.
 */
function modelsToRequest(params: Record<string, unknown>): { model_id: string | null; routes: Record<string, string> } {
  const models = (params.models && typeof params.models === "object" ? params.models : {}) as Record<string, unknown>;
  const routes: Record<string, string> = {};
  let single: string | null = typeof params.model_id === "string" ? params.model_id : null;
  for (const [k, v] of Object.entries(models)) {
    if (typeof v !== "string") continue;
    if (k === "model") single = v;
    else routes[k] = v;
  }
  return Object.keys(routes).length ? { model_id: null, routes } : { model_id: single, routes: {} };
}

/** Gửi lại một job đã dừng / bị chặn (train, generate, generate-shelf, đánh giá) với cùng tham số. */
export function RetryJobButton({
  jobId,
  jobType,
  params,
  canResume,
}: {
  jobId: number;
  jobType: string;
  params: Record<string, unknown> | null | undefined;
  canResume?: boolean;
}) {
  const router = useRouter();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const { access } = useAccess("job", String(jobId));
  const blocked = access?.enforced && !access.can_change ? deniedReason(access, "change") : null;

  async function retry() {
    if (!params || busy) return;
    setBusy(true);
    setError(null);
    let newId: number | undefined;
    let errObj: unknown = null;

    if (jobType === "train") {
      if (canResume) {
        const result = await api.POST("/api/jobs/{jid}/resume", { params: { path: { jid: jobId } } })
          .catch(() => ({ data: undefined, error: { detail: "Mất kết nối tới backend" } }));
        const resumed = result.data as { id?: number } | undefined;
        setBusy(false);
        if (resumed?.id) router.push(`/jobs/${resumed.id}`);
        else setError(errorMessage(result.error, "Không tiếp tục được job"));
        return;
      }
      const val = (params.validation as { id?: string; holdout?: number } | undefined) ?? undefined;
      const body: TrainReq & { target?: "runner" | "colab" } = {
        dataset_id: String(params.dataset ?? params.dataset_id ?? ""),
        model_type: String(params.model ?? params.model_type ?? "act") as TrainReq["model_type"],
        steps: Number(params.steps ?? 10000),
        batch_size: Number(params.batch_size ?? 8),
        run_name: String(params.run ?? params.run_name ?? ""),
        init_model_id:
          typeof params.init_model_id === "string"
            ? params.init_model_id
            : typeof params.init_model === "string"
              ? params.init_model
              : null,
        validation_dataset_id: val?.holdout ? null : (val?.id ?? null),
        validation_holdout: val?.holdout ?? null,
        target: params.target === "colab" ? "colab" : "runner",
        mode_id: typeof params.mode === "string" ? params.mode : null,
        modules: params.modules as TrainReq["modules"],
        params: params.hyperparams as TrainReq["params"],
        gpu_id: typeof params.gpu_id === "string" ? params.gpu_id : null,
      };
      const res = await api
        .POST("/api/jobs/train", { body })
        .catch(() => ({ data: undefined, error: { detail: "Mất kết nối tới backend" } }));
      newId = res.data?.id;
      errObj = res.error;
    } else if (
      jobType === "generate-shelf" ||
      (jobType === "generate" && (params.task_id === "franka_shelf_pick" || params.demos != null || params.ranges != null))
    ) {
      const body: ShelfReq = {
        name: String(params.set ?? params.name ?? "v1"),
        demos: Number(params.episodes ?? params.demos ?? 300),
        seed_range: (params.seed_range === "validation" ? "validation" : "train") as ShelfReq["seed_range"],
        preset: typeof params.preset === "string" ? params.preset : null,
        ranges: params.ranges as ShelfReq["ranges"],
      };
      let res = await api
        .POST("/api/jobs/generate-shelf", { body })
        .catch(() => ({ data: undefined, error: { detail: "Mất kết nối tới backend" }, response: undefined }));
      if (res.response?.status === 409) {
        const suffix = `${Date.now().toString().slice(-4)}`;
        res = await api
          .POST("/api/jobs/generate-shelf", { body: { ...body, name: `${body.name}_r${suffix}` } })
          .catch(() => ({ data: undefined, error: { detail: "Mất kết nối tới backend" }, response: undefined }));
      }
      newId = res.data?.id;
      errObj = res.error;
    } else if (jobType === "shelfeval" && params.final) {
      errObj = { detail: "Final Test không gửi lại được bằng job này (một lần mỗi checkpoint): xem ở màn Pipeline" };
    } else if (jobType === "shelfeval") {
      const res = await api
        .POST("/api/shelf/evals", {
          body: {
            benchmark: String(params.benchmark ?? "v1"),
            model_id: typeof params.model_id === "string" ? params.model_id : null,
            suites: Array.isArray(params.suites) ? (params.suites as string[]) : [],
            early_stop_e01: Boolean(params.early_stop_e01),
          },
        })
        .catch(() => ({ data: undefined, error: { detail: "Mất kết nối tới backend" } }));
      newId = res.data?.id;
      errObj = res.error;
    } else if (jobType === "simtest") {
      const rawEp = Number(params.episodes ?? 20);
      const ep: 10 | 20 | 50 = rawEp === 50 ? 50 : rawEp === 10 ? 10 : 20;
      const target = modelsToRequest(params);
      const routed = Object.keys(target.routes).length > 0;
      const res = await api
        .POST("/api/jobs/simtest", {
          body: {
            task_id: String(params.task_id ?? "dual_orca_pick") as "dual_orca_pick" | "dual_orca_shop",
            ...target,
            episodes: ep,
            max_fails: typeof params.max_fails === "number" ? params.max_fails : null,
            label: routed && typeof params.label === "string" ? params.label : null,
            temporal_ensemble: Number(params.temporal_ensemble ?? 0),
          },
        })
        .catch(() => ({ data: undefined, error: { detail: "Mất kết nối tới backend" } }));
      newId = res.data?.id;
      errObj = res.error;
    } else if (jobType === "gate2") {
      const ep: 20 | 50 = Number(params.episodes ?? 20) === 50 ? 50 : 20;
      const target = modelsToRequest(params);
      const routed = Object.keys(target.routes).length > 0;
      const res = await api
        .POST("/api/jobs/gate2", {
          body: {
            task_id: String(params.task_id ?? "dual_orca_pick") as "dual_orca_pick" | "dual_orca_shop",
            ...target,
            episodes: ep,
            label: routed && typeof params.label === "string" ? params.label : null,
          },
        })
        .catch(() => ({ data: undefined, error: { detail: "Mất kết nối tới backend" } }));
      newId = res.data?.id;
      errObj = res.error;
    } else if (jobType === "generate") {
      const ep = Number(params.episodes ?? 200);
      const clean = params.clean != null ? Number(params.clean) : Math.max(0, Math.round((ep / 2) * 0.7));
      const dart = params.dart != null ? Number(params.dart) : Math.max(0, Math.round(ep / 2) - clean);
      const body: GenReq = {
        task_id: String(params.task_id ?? "dual_orca_pick") as FlowTask,
        set_name: String(params.set ?? params.set_name ?? "v1"),
        clean,
        dart,
        seed_range: (params.seed_range === "validation" ? "validation" : "train") as GenReq["seed_range"],
        randomize: Boolean(params.randomize),
      };
      const res = await api
        .POST("/api/jobs/generate", { body })
        .catch(() => ({ data: undefined, error: { detail: "Mất kết nối tới backend" } }));
      newId = res.data?.id;
      errObj = res.error;
    }

    setBusy(false);
    if (!newId) {
      setError(errorMessage(errObj, "Không gửi lại được job"));
      return;
    }
    router.push(`/jobs/${newId}`);
  }

  return (
    <span className="inline-action">
      <Button kind="primary" onClick={retry} disabled={busy || !!blocked || !params} title={blocked ?? undefined}>
        <RotateCcw className="size-3.5" aria-hidden />
        {busy ? "Đang gửi…" : canResume ? "Tiếp tục từ checkpoint" : "Gửi lại job"}
      </Button>
      {blocked ? <span className="muted text-xs">{blocked}</span> : null}
      {error ? <span className="inline-error">{error}</span> : null}
    </span>
  );
}
