"use client";

import Link from "next/link";
import { useEffect, useState } from "react";

import { Button, Notice } from "@/components/app";
import { api, errorMessage, type Schema } from "@/lib/api/client";
import { type FlowTask } from "@/lib/flow";
import { generationHours, GROUPS, type Ranges } from "@/lib/shelfScope";

type ShelfReq = Schema<"ShelfGenerateJobRequest">;
type FlowReq = Schema<"GenerateJobRequest">;

/**
 * Nút & xác nhận "Sinh dataset" dùng chung cho cả shelf picking (`/api/jobs/generate-shelf`) lẫn
 * dual_orca_* (`/api/jobs/generate`).
 */
export function GeneratePanel({
  canGenerate,
  taskId,
  name,
  seedRange,
  ranges,
  demos,
  preset,
  dartPct = 30,
  randomize = false,
  hoursOverride,
  blocked,
  formId,
  onSubmitState,
}: {
  canGenerate: boolean;
  taskId: string;
  name: string;
  seedRange: ShelfReq["seed_range"];
  ranges: Ranges;
  demos: number;
  preset: string;
  dartPct?: number;
  randomize?: boolean;
  hoursOverride?: number;
  blocked: boolean;
  formId?: string;
  onSubmitState?: (s: { disabled: boolean; busy: boolean }) => void;
}) {
  const [confirmed, setConfirmed] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [job, setJob] = useState<{ id: number; result: string } | null>(null);
  const hours = hoursOverride ?? generationHours(demos);
  const nameOk = /^[A-Za-z0-9][A-Za-z0-9_-]{0,39}$/.test(name);
  const submitDisabled = busy || !confirmed || blocked || !nameOk;

  useEffect(() => {
    onSubmitState?.({ disabled: submitDisabled, busy });
  }, [onSubmitState, submitDisabled, busy]);

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError(null);
    const isFlow = taskId === "dual_orca_pick" || taskId === "dual_orca_shop";
    const { data, error: err } = isFlow
      ? await api
          .POST("/api/jobs/generate", {
            body: {
              task_id: taskId as FlowTask,
              set_name: name,
              clean: Math.max(1, Math.round((demos / 2) * (1 - dartPct / 100))),
              dart: Math.max(0, Math.round((demos / 2) * (dartPct / 100))),
              seed_range: seedRange,
              randomize: taskId === "dual_orca_shop" ? randomize : false,
            } satisfies FlowReq,
          })
          .catch(() => ({ data: undefined, error: { detail: "Mất kết nối tới backend" } }))
      : await api
          .POST("/api/jobs/generate-shelf", {
            body: {
              name,
              demos,
              seed_range: seedRange,
              preset,
              ranges: Object.fromEntries(GROUPS.map((g) => [g.id, [ranges[g.id].lo, ranges[g.id].hi]])) as ShelfReq["ranges"],
            } satisfies ShelfReq,
          })
          .catch(() => ({ data: undefined, error: { detail: "Mất kết nối tới backend" } }));
    setBusy(false);
    if (err || !data) {
      setError(errorMessage(err, "Backend không nhận job"));
      return;
    }
    setJob({ id: data.id, result: data.result });
    setConfirmed(false);
  }

  if (!canGenerate)
    return <Notice>Máy này chưa có Isaac Sim hoặc môi trường train (STUDIO_ISAAC_PYTHON, STUDIO_TRAIN_PYTHON).</Notice>;

  return (
    <form id={formId} className="grid gap-4" onSubmit={submit}>
      <label className="flex cursor-pointer gap-3 rounded-lg border border-warning/40 bg-warning-soft p-3 text-sm">
        <input type="checkbox" checked={confirmed} onChange={(e) => setConfirmed(e.target.checked)} className="mt-0.5" />
        <span>
          Tôi xác nhận job dùng GPU của lab khoảng {hours < 1 ? `${Math.round(hours * 60)} phút` : `${hours.toFixed(1)} giờ`}{" "}
          để sinh {demos} demo (bộ điều khiển mẫu trong Isaac Sim, dữ liệu tổng hợp, không có người).
        </span>
      </label>

      {error ? <Notice tone="error">{error}</Notice> : null}
      {job ? (
        <Notice tone="info">
          Đã xếp job <Link href={`/jobs/${job.id}`}>#{job.id}</Link>. Xong thì dataset{" "}
          <span className="mono">{job.result.split("/").at(-1)}</span> hiện ở đây và ở bước Huấn luyện, kèm độ phủ thực tế
          của từng nhóm.
        </Notice>
      ) : null}

      {!formId ? (
        <div className="flex flex-wrap gap-2">
          <Button kind="primary" type="submit" disabled={submitDisabled}>
            {busy ? "Đang gửi…" : "Sinh dataset"}
          </Button>
        </div>
      ) : null}
    </form>
  );
}
