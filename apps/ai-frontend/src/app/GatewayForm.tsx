"use client";

import { useRouter } from "next/navigation";
import { useState } from "react";

import { Button, Notice } from "@/components/app";
import { useUseDenied } from "@/lib/access";
import { api, errorMessage } from "@/lib/api/client";
import { checkHref, flowSteps, type TestFlow } from "@/lib/checks";
import type { FlowTask } from "@/lib/flow";
import { checkEstimate, type DemoLimits, type Estimates } from "@/lib/estimates";
import type { CheckpointOption } from "@/lib/trainOptions";
import { cn } from "@/lib/utils";

import { GatewayEstimate } from "./GatewayEstimate";
import { CheckpointPicker } from "./GatewayPickers";

export type ModelOption = { id: string; task: FlowTask; taskLabel: string };

type Filter = { robot: string | null; type: string | null; task: string | null };

const MODEL_LABEL: Record<string, string> = { act: "ACT", smolvla: "SmolVLA", turbovla: "TurboVLA" };

const chip = (on: boolean) =>
  cn(
    "inline-flex h-7 items-center gap-1.5 rounded-full border px-2.5 text-xs font-medium transition-colors",
    on ? "border-foreground bg-foreground text-background" : "bg-background hover:bg-muted/60",
  );

/** Một hàng lọc: "Tất cả" + mỗi giá trị kèm số checkpoint. */
function FilterRow({
  title,
  total,
  value,
  values,
  onPick,
}: {
  title: string;
  total: number;
  value: string | null;
  values: { v: string; n: number; label: string }[];
  onPick: (v: string | null) => void;
}) {
  return (
    <>
      <span className="text-xs font-medium text-muted-foreground">{title}</span>
      <div role="radiogroup" aria-label={`Lọc theo ${title.toLowerCase()}`} className="flex flex-wrap gap-1.5">
        <button type="button" role="radio" aria-checked={value == null} onClick={() => onPick(null)} className={chip(value == null)}>
          Tất cả <span className="tabular-nums opacity-60">{total}</span>
        </button>
        {values.map(({ v, n, label }) => (
          <button
            key={v}
            type="button"
            role="radio"
            aria-checked={value === v}
            onClick={() => onPick(value === v ? null : v)}
            className={chip(value === v)}
          >
            {label} <span className="tabular-nums opacity-60">{n}</span>
          </button>
        ))}
      </div>
    </>
  );
}

/**
 * Ô duy nhất của cổng vào: checkpoint (bộ chọn theo lượt huấn luyện, như form huấn luyện) + quy trình kiểm tra, từng bước và ngưỡng hiện ra trước khi bấm (không nằm ẩn trong code).
 * Phải tick xác nhận dùng GPU trước khi gửi (HITL, constitution I), như các form chạy job khác.
 */
export function GatewayForm({
  models,
  checkpoints,
  robotNames = {},
  verdicts,
  testFlows,
  initialModel,
  initialFlow,
  limits = null,
  estimates,
}: {
  models: ModelOption[];
  /** Cùng các checkpoint với `models`, kèm lượt, bước, val loss cho bộ chọn. */
  checkpoints: CheckpointOption[];
  /** Tên robot (thiết kế) theo id, cho bộ lọc. */
  robotNames?: Record<string, string>;
  /** Kết luận lần kiểm gần nhất theo checkpoint. */
  verdicts: Record<string, string>;
  testFlows: TestFlow[];
  initialModel?: string;
  initialFlow?: string;
  /** Bản demo: chỉ quy trình nhẹ, mỗi job GPU tối đa `gpuMinutes` phút. */
  limits?: DemoLimits;
  /** Số đo các lần chạy trước, cho ô ước lượng. */
  estimates?: Estimates;
}) {
  const router = useRouter();
  const [modelId, setModelId] = useState(initialModel ?? models[0]?.id ?? "");
  const allowed = (f: TestFlow) => !limits || f.light;
  const [flowId, setFlowId] = useState(
    testFlows.find((f) => f.id === initialFlow && allowed(f))?.id ?? testFlows.find(allowed)?.id ?? "standard",
  );
  const [confirmed, setConfirmed] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [filter, setFilter] = useState<Filter>({ robot: null, type: null, task: null });
  const model = models.find((m) => m.id === modelId);
  const taskOf = new Map(models.map((m) => [m.id, m]));
  const keyOf = (c: CheckpointOption, k: keyof Filter) =>
    k === "robot" ? (c.robot_id ?? "?") : k === "type" ? c.model_type : (taskOf.get(c.id)?.task ?? "?");
  const matches = (c: CheckpointOption, f: Filter) =>
    (Object.keys(f) as (keyof Filter)[]).every((k) => f[k] == null || keyOf(c, k) === f[k]);
  const shown = checkpoints.filter((c) => matches(c, filter));
  // Một nhóm lọc: các giá trị có trong danh sách khi giữ nguyên hai bộ lọc kia, kèm số checkpoint.
  const groupOf = (k: keyof Filter, label: (v: string) => string) => {
    const rest = checkpoints.filter((c) => matches(c, { ...filter, [k]: null }));
    const counts = new Map<string, number>();
    for (const c of rest) counts.set(keyOf(c, k), (counts.get(keyOf(c, k)) ?? 0) + 1);
    return { key: k, total: rest.length, values: [...counts].map(([v, n]) => ({ v, n, label: label(v) })) };
  };
  const groups = [
    { title: "Robot", ...groupOf("robot", (v) => robotNames[v] ?? v) },
    { title: "Kiến trúc", ...groupOf("type", (v) => MODEL_LABEL[v] ?? v.toUpperCase()) },
    { title: "Tác vụ", ...groupOf("task", (v) => models.find((m) => m.task === v)?.taskLabel ?? v) },
  ];
  function pick(k: keyof Filter, v: string | null) {
    const next = { ...filter, [k]: v };
    setFilter(next);
    const left = checkpoints.filter((c) => matches(c, next));
    if (!left.some((c) => c.id === modelId)) {
      const newest = [...left].sort((a, b) => Number(b.checkpoint ?? 0) - Number(a.checkpoint ?? 0))[0];
      setModelId(newest?.id ?? "");
    }
  }
  const flow = testFlows.find((r) => r.id === flowId) ?? testFlows[0];
  const denied = useUseDenied("model", [modelId]);

  async function submit() {
    if (!model || !flow) return;
    setBusy(true);
    setError(null);
    const { data, error: err } = await api
      .POST("/api/checks", { body: { model_id: model.id, task_id: model.task, test_flow_id: flow.id } })
      .catch(() => ({ data: undefined, error: { detail: "Mất kết nối tới backend" } }));
    setBusy(false);
    if (err || !data) {
      setError(errorMessage(err, "Backend không nhận lần kiểm"));
      return;
    }
    router.push(checkHref(data.id));
  }

  return (
    <form
      className="grid gap-5 rounded-2xl border bg-card p-5 shadow-sm md:p-7"
      onSubmit={(e) => {
        e.preventDefault();
        void submit();
      }}
    >
      <div className="grid gap-1.5">
        <span id="gw-model" className="text-sm font-medium">
          Checkpoint
        </span>
        <div className="grid gap-2 rounded-xl border bg-muted/30 p-2.5 sm:grid-cols-[auto_1fr] sm:items-center sm:gap-x-3">
          {groups.map((g) => (
            <FilterRow
              key={g.key}
              title={g.title}
              total={g.total}
              value={filter[g.key]}
              values={g.values}
              onPick={(v) => pick(g.key, v)}
            />
          ))}
        </div>
        <div role="group" aria-labelledby="gw-model">
          {shown.length ? (
            <CheckpointPicker
              checkpoints={shown}
              value={modelId || null}
              onChange={(c) => setModelId(c.id)}
              verdicts={verdicts}
            />
          ) : (
            <p className="rounded-xl border px-3 py-6 text-center text-sm text-muted-foreground">
              Không có checkpoint nào khớp bộ lọc.
            </p>
          )}
        </div>
        {model ? (
          <span className="text-xs text-muted-foreground">
            Kiểm trên tác vụ <span className="font-medium text-foreground">{model.taskLabel}</span>
          </span>
        ) : null}
      </div>

      <fieldset className="grid gap-2">
        <legend className="mb-1.5 text-sm font-medium">Quy trình kiểm tra</legend>
        <div className="grid gap-2 sm:grid-cols-2">
          {testFlows.map((r) => {
            const off = !allowed(r);
            return (
              <label
                key={r.id}
                title={off ? "Bản demo chỉ chạy quy trình nhẹ" : undefined}
                className={cn(
                  "flex flex-col gap-1 rounded-xl border p-3.5 text-sm",
                  off ? "cursor-not-allowed opacity-50" : "cursor-pointer",
                  r.id === flowId ? "border-foreground ring-1 ring-foreground" : !off && "hover:bg-accent/40",
                )}
              >
                <span className="flex items-center gap-2 font-semibold">
                  <input
                    type="radio"
                    name="gw-flow"
                    value={r.id}
                    checked={r.id === flowId}
                    disabled={off}
                    onChange={() => setFlowId(r.id)}
                  />
                  {r.name}
                </span>
                <span className="text-muted-foreground">{r.description}</span>
                {off ? <span className="text-xs">Bản demo chỉ chạy quy trình nhẹ</span> : null}
              </label>
            );
          })}
        </div>
      </fieldset>

      {flow ? (
        <div className="rounded-xl bg-muted/50 p-4">
          <p className="mb-2 text-sm font-medium">
            Quy trình “{flow.name}” (phiên bản {flow.version}): khóa khi đang chạy, ghi kèm kết luận
          </p>
          <ul className="grid gap-1.5 text-sm">
            {flowSteps(flow).map((l) => (
              <li key={l.name} className={cn("flex flex-wrap gap-x-2", !l.required && "text-muted-foreground")}>
                <span className="min-w-32 font-medium">{l.name}</span>
                <span>{l.text}</span>
              </li>
            ))}
          </ul>
        </div>
      ) : null}

      <GatewayEstimate lines={checkEstimate(estimates, model?.task, flow)} limitMinutes={limits?.gpuMinutes} />

      <label className="flex items-start gap-2.5 text-sm leading-relaxed">
        <input type="checkbox" className="mt-1" checked={confirmed} onChange={(e) => setConfirmed(e.target.checked)} />
        <span>
          {limits
            ? `Dùng GPU của bản demo cho test sim (tối đa ${flow?.sim.episodes ?? 0} lượt), tối đa ${limits.gpuMinutes} phút: quá giờ thì job tự dừng.`
            : `Dùng GPU của máy này cho test sim (tối đa ${flow?.sim.episodes ?? 0} lượt) và, nếu tới lượt, Jetson cho kiểm tra trên thiết bị.`}{" "}
          Không có lệnh nào gửi tới robot thật.
        </span>
      </label>

      {denied ? <Notice tone="warn">{denied}</Notice> : null}
      {error ? <Notice tone="error">{error}</Notice> : null}

      <Button kind="primary" type="submit" disabled={busy || !confirmed || !model || !!denied} className="h-11 text-base">
        {busy ? "Đang gửi…" : "Kiểm tra"}
      </Button>
    </form>
  );
}
