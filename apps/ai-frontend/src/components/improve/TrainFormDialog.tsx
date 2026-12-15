"use client";

import { Loader2 } from "lucide-react";
import { useEffect, useState } from "react";

import { type TaskInfo } from "@/app/GatewayPickers";
import { GatewayTrainForm } from "@/app/GatewayTrainForm";
import { Notice } from "@/components/app";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog";
import { api, errorMessage } from "@/lib/api/client";
import { demoLimits, type Estimates } from "@/lib/estimates";
import { FLOW_TASK_LABEL } from "@/lib/flow";
import { loadRunLineage } from "@/lib/runLineage";
import { GROUPS, type GroupId, type Range } from "@/lib/shelfScope";
import {
  type CheckpointOption,
  checkpointOptions,
  type DatasetOption,
  datasetOptions,
  offeredRobots,
  type RobotOption,
} from "@/lib/trainOptions";

type Options = {
  robots: RobotOption[];
  datasets: DatasetOption[];
  checkpoints: CheckpointOption[];
  verdicts: Record<string, string>;
  tasks: Record<string, TaskInfo>;
  demo: boolean;
  limits: ReturnType<typeof demoLimits>;
  estimates?: Estimates;
  canGenerate: boolean;
};

/** Cùng dữ liệu trang /train nạp cho form, đọc phía client khi modal mở. */
async function loadOptions(): Promise<{ data?: Options; error?: string }> {
  const [runLineage, models, checks, device, datasets, robots, taskList, features, estimates] = await Promise.all([
    loadRunLineage(),
    api.GET("/api/models").catch(() => ({ data: undefined, error: undefined })),
    api.GET("/api/checks", { params: { query: { limit: 100 } } }).catch(() => ({ data: undefined })),
    api.GET("/api/device", {}).catch(() => ({ data: undefined })),
    api.GET("/api/datasets", { params: { query: { include_old: false } } }).catch(() => ({
      data: undefined,
      error: { detail: "Không gọi được backend" },
    })),
    api.GET("/api/robots", {}).catch(() => ({ data: undefined })),
    api.GET("/api/tasks", {}).catch(() => ({ data: undefined })),
    api.GET("/api/features", {}).catch(() => ({ data: undefined })),
    api.GET("/api/estimates", {}).catch(() => ({ data: undefined })),
  ]);
  if (!datasets.data) return { error: errorMessage("error" in datasets ? datasets.error : undefined) };
  const tasks: Record<string, TaskInfo> = {};
  for (const t of taskList.data ?? [])
    tasks[t.id] = {
      name: t.name ?? t.id,
      description: t.description,
      robot_id: t.robot_id,
      status: t.status,
      can_generate: t.id in FLOW_TASK_LABEL,
    };
  const verdicts: Record<string, string> = {};
  for (const c of checks.data ?? []) verdicts[c.model_id] ??= c.status;
  return {
    data: {
      robots: offeredRobots(robots.data ?? []),
      datasets: datasetOptions(datasets.data),
      checkpoints: checkpointOptions(models.data ?? [], runLineage),
      verdicts,
      tasks,
      demo: features.data?.demo ?? false,
      limits: demoLimits(features.data),
      estimates: estimates.data,
      canGenerate: device.data?.can_generate ?? true,
    },
  };
}

/** `{"visual":[lo,hi],…}` của backend → bộ lọc DR điền sẵn của form. */
function toFilter(ranges: Record<string, number[]> | undefined): Partial<Record<GroupId, Range>> | undefined {
  if (!ranges) return undefined;
  const out: Partial<Record<GroupId, Range>> = {};
  for (const g of GROUPS) {
    const r = ranges[g.id];
    if (Array.isArray(r) && r.length >= 2) out[g.id] = { lo: Number(r[0]), hi: Number(r[1]) };
  }
  return Object.keys(out).length ? out : undefined;
}

/**
 * Form huấn luyện tiếp (cùng form của trang /train) trong modal: train tiếp từ `initModel`, dataset gợi ý và bộ lọc DR
 * điền sẵn; gửi xong form tự chuyển sang trang job như ở /train.
 */
export function TrainFormDialog({
  open,
  onOpenChange,
  initModel,
  datasetId,
  ranges,
}: {
  open: boolean;
  onOpenChange: (o: boolean) => void;
  initModel: string;
  datasetId?: string | null;
  ranges?: Record<string, number[]>;
}) {
  const [opts, setOpts] = useState<{ data?: Options; error?: string } | null>(null);

  useEffect(() => {
    if (!open || opts?.data) return;
    let alive = true;
    void loadOptions().then((r) => alive && setOpts(r));
    return () => {
      alive = false;
    };
  }, [open, opts?.data]);

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-w-4xl grid-rows-[auto_minmax(0,1fr)] gap-3">
        <div className="grid gap-1 pr-6">
          <DialogTitle>Train tiếp từ {initModel}</DialogTitle>
          <DialogDescription>
            Bộ lọc DR điền sẵn theo khoảng đề xuất; đổi dataset, số bước hay khoảng lọc ngay trong form.
          </DialogDescription>
        </div>
        <div className="min-h-0 overflow-y-auto pr-1">
          {!opts ? (
            <p className="flex items-center gap-2 text-sm text-muted-foreground">
              <Loader2 className="size-4 animate-spin" aria-hidden /> Đang tải dataset và checkpoint…
            </p>
          ) : !opts.data ? (
            <Notice tone="error">{opts.error ?? "Không tải được dữ liệu cho form"}</Notice>
          ) : (
            <GatewayTrainForm
              {...opts.data}
              initialInit={initModel}
              initialDataset={datasetId ?? undefined}
              initialFilter={toFilter(ranges)}
              inlineEstimate
            />
          )}
        </div>
      </DialogContent>
    </Dialog>
  );
}
