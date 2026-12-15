"use client";

import { Star } from "lucide-react";
import Link from "next/link";
import { Fragment, useEffect, useMemo, useState } from "react";

import { TAG_DOT, Tag } from "@/components/app";
import { bucketOf, headlineClass, MiniChain, NextAction } from "@/components/CheckChain";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { api, type Schema } from "@/lib/api/client";
import { pipelineHref, type Progress } from "@/lib/evalProgress";
import { formatNumber } from "@/lib/format";
import { cn } from "@/lib/utils";

import { TrainModelModal, type TrainModalData } from "../TrainModelModal";
import { CheckpointActions, type EvalFormData } from "./CheckpointActions";

/**
 * Đã đánh giá thật: có bước sau Static Check đã chạy / đang chạy, hoặc đã có quyết định duyệt. Static Check tự chạy với mọi
 * checkpoint nên không tính (cùng luật với thẻ Pipeline của trang checkpoint).
 */
function isEvaluated(p: Progress | undefined): p is Progress {
  return Boolean(p?.steps.some((s) => s.key !== "static" && s.state !== "todo" && s.state !== "skip"));
}

type Run = Schema<"LineageRun">;
type Ckpt = Schema<"LineageCheckpoint">;

/** Kích thước lưới (px): mỗi lần huấn luyện một hàng, mỗi checkpoint một cột. */
const COL_W = 104;
const ROW_H = 60;
const NODE_W = 84;
const NODE_H = 30;
const GUTTER = 64;

type Node = { ckpt: Ckpt | null; col: number };
/** `num`: số thứ tự "Lần N" theo thứ tự backend trả (cùng thứ tự `run_ids` của bảng Model), không theo vị trí hàng. */
type Row = { run: Run; row: number; num: number; nodes: Node[]; parentId: string | null };

/**
 * Xếp các lần huấn luyện thành cây: lần huấn luyện tiếp bắt đầu ở cột ngay sau checkpoint cha, mỗi lần một hàng. Nhánh rẽ
 * từ checkpoint muộn hơn xếp trước, nên đường dọc từ checkpoint cha xuống hàng con không đi qua node nào.
 */
function layout(runs: Run[]): Row[] {
  const owner = new Map<string, number>();
  runs.forEach((r, i) => (r.checkpoints ?? []).forEach((c) => owner.set(c.model_id, i)));
  const children = new Map<string, number[]>();
  const roots: number[] = [];
  runs.forEach((r, i) => {
    const p = r.parent_model_id;
    if (p && owner.has(p) && owner.get(p) !== i) children.set(p, [...(children.get(p) ?? []), i]);
    else roots.push(i);
  });
  const rows: Row[] = [];
  const seen = new Set<number>();
  const place = (i: number, col0: number) => {
    if (seen.has(i)) return;
    seen.add(i);
    const run = runs[i];
    const ck = run.checkpoints ?? [];
    const nodes: Node[] = ck.length ? ck.map((c, k) => ({ ckpt: c, col: col0 + k })) : [{ ckpt: null, col: col0 }];
    const parentId = run.parent_model_id && owner.has(run.parent_model_id) ? run.parent_model_id : null;
    rows.push({ run, row: rows.length, num: i + 1, nodes, parentId });
    for (const n of [...nodes].reverse()) {
      if (!n.ckpt) continue;
      const kids = [...(children.get(n.ckpt.model_id) ?? [])].sort((a, b) =>
        (runs[a].run_id ?? "").localeCompare(runs[b].run_id ?? ""),
      );
      for (const k of kids) place(k, n.col + 1);
    }
  };
  roots.forEach((i) => place(i, 0));
  runs.forEach((_, i) => place(i, 0)); // vòng cha–con (không nên có): vẫn hiện
  return rows;
}

const cx = (col: number) => GUTTER + col * COL_W + COL_W / 2;
const cy = (row: number) => row * ROW_H + ROW_H / 2;

/** Cây dòng huấn luyện của một model: bấm một checkpoint để xem kết quả và thao tác của nó ở khung bên dưới. */
export function LineageTree({
  runs,
  latestModelId,
  progress,
  modelType,
  robotId,
  taskOf,
  evalForm,
  train,
}: {
  runs: Run[];
  latestModelId?: string | null;
  progress: Record<string, Progress>;
  modelType?: string | null;
  robotId?: string | null;
  /** dataset → tác vụ, để form đánh giá khóa đúng tác vụ của checkpoint. */
  taskOf: Record<string, string>;
  evalForm: EvalFormData;
  /** Dữ liệu của modal huấn luyện: nút huấn luyện tiếp của checkpoint mở modal này thay vì sang `/jobs/new`. */
  train: TrainModalData;
}) {
  const [continueFrom, setContinueFrom] = useState<{ id: string; datasetId: string | null } | null>(null);
  const rows = useMemo(() => layout(runs), [runs]);
  const pos = useMemo(() => {
    const m = new Map<string, { row: number; col: number }>();
    rows.forEach((r) => r.nodes.forEach((n) => n.ckpt && m.set(n.ckpt.model_id, { row: r.row, col: n.col })));
    return m;
  }, [rows]);
  /** Tên checkpoint cha kèm lần huấn luyện của nó: các lần đều đánh số 010000, 020000… nên tên trơn dễ nhầm. */
  const label = useMemo(() => {
    const m = new Map<string, string>();
    rows.forEach((r) =>
      r.nodes.forEach((n) => n.ckpt && m.set(n.ckpt.model_id, `${n.ckpt.checkpoint ?? n.ckpt.model_id} (lần ${r.num})`)),
    );
    return m;
  }, [rows]);
  const first = latestModelId && pos.has(latestModelId) ? latestModelId : ([...pos.keys()].at(-1) ?? null);
  const [selected, setSelected] = useState<string | null>(first);

  const maxCol = Math.max(0, ...rows.flatMap((r) => r.nodes.map((n) => n.col)));
  const width = GUTTER + (maxCol + 1) * COL_W;
  const height = rows.length * ROW_H;
  const sel = rows.flatMap((r) => r.nodes.map((n) => ({ r, n }))).find((x) => x.n.ckpt?.model_id === selected);

  return (
    <div className="grid gap-4">
      <div className="overflow-x-auto rounded-xl border bg-card p-3 shadow-xs">
        <div className="relative" style={{ width, height }}>
          <svg
            className="pointer-events-none absolute inset-0 text-border"
            width={width}
            height={height}
            role="img"
            aria-label="Cây huấn luyện: mỗi hàng một lần huấn luyện, nhánh rẽ ra từ checkpoint được huấn luyện tiếp"
          >
            {rows.map((r) => (
              <g key={r.row} fill="none" stroke="currentColor" strokeWidth={1.5}>
                {r.nodes.slice(1).map((n, k) => (
                  <line
                    key={k}
                    x1={cx(r.nodes[k].col) + NODE_W / 2}
                    x2={cx(n.col) - NODE_W / 2}
                    y1={cy(r.row)}
                    y2={cy(r.row)}
                  />
                ))}
                {r.parentId && pos.has(r.parentId) ? (() => {
                  const p = pos.get(r.parentId)!;
                  const px = cx(p.col);
                  const y = cy(r.row);
                  const x = cx(r.nodes[0].col) - NODE_W / 2;
                  return <path d={`M ${px} ${cy(p.row) + NODE_H / 2} V ${y - 10} Q ${px} ${y} ${px + 10} ${y} H ${x}`} />;
                })() : null}
              </g>
            ))}
          </svg>

          {rows.map((r) => (
            <div key={r.row}>
              <RunLabel run={r.run} row={r.row} num={r.num} parent={r.parentId ? label.get(r.parentId) : undefined} />
              {r.nodes.map((n) => {
                const style = { left: cx(n.col) - NODE_W / 2, top: cy(r.row) - NODE_H / 2, width: NODE_W, height: NODE_H };
                if (!n.ckpt) {
                  return (
                    <span
                      key="empty"
                      style={style}
                      className="absolute grid place-items-center rounded-full border border-dashed text-xs text-muted-foreground"
                    >
                      chưa có
                    </span>
                  );
                }
                const id = n.ckpt.model_id;
                const p = progress[id];
                const active = id === selected;
                return (
                  <Tooltip key={id}>
                    <TooltipTrigger asChild>
                      <button
                        type="button"
                        style={style}
                        onClick={() => setSelected(id)}
                        aria-pressed={active}
                        className={cn(
                          "gt-edge absolute flex items-center justify-center gap-1.5 rounded-full border bg-background px-2 text-xs font-medium hover:bg-muted",
                          active && "border-primary bg-primary/10 ring-2 ring-primary/30 hover:bg-primary/10",
                        )}
                      >
                        <span className={cn("size-2 shrink-0 rounded-full", isEvaluated(p) ? TAG_DOT[p.headlineTone] : "bg-border")} />
                        <span className="mono truncate">{n.ckpt.checkpoint ?? id}</span>
                        {id === latestModelId ? (
                          <Star
                            aria-label="mới nhất"
                            className="absolute -top-1.5 -right-1.5 size-3.5 fill-warning text-warning"
                          />
                        ) : null}
                      </button>
                    </TooltipTrigger>
                    <TooltipContent>{isEvaluated(p) ? p.headline : "Chưa đánh giá"}</TooltipContent>
                  </Tooltip>
                );
              })}
            </div>
          ))}
        </div>
      </div>

      {sel?.n.ckpt ? (
        <CheckpointDetail
          key={sel.n.ckpt.model_id}
          ckpt={sel.n.ckpt}
          run={sel.r.run}
          latest={sel.n.ckpt.model_id === latestModelId}
          progress={progress[sel.n.ckpt.model_id]}
          modelType={modelType}
          robotId={robotId}
          taskId={sel.r.run.dataset_id ? (taskOf[sel.r.run.dataset_id] ?? null) : null}
          evalForm={evalForm}
          onContinue={() => setContinueFrom({ id: sel.n.ckpt!.model_id, datasetId: sel.r.run.dataset_id ?? null })}
        />
      ) : null}

      {continueFrom ? (
        <TrainModelModal
          key={continueFrom.id}
          {...train}
          hideTrigger
          open
          onOpenChange={(o) => {
            if (!o) setContinueFrom(null);
          }}
          initialInit={continueFrom.id}
          initialDataset={continueFrom.datasetId ?? undefined}
          initialRobot={robotId ?? undefined}
          initialModelType={modelType ?? undefined}
          lockContinue
        />
      ) : null}
    </div>
  );
}

function RunLabel({ run, row, num, parent }: { run: Run; row: number; num: number; parent?: string }) {
  const style = { left: 0, top: cy(row) - 10, width: GUTTER - 12 };
  const text = `Lần ${num}`;
  const rows = (
    [
      ["Bắt đầu", startText(run, parent), false],
      ["Dataset", run.dataset_id, true],
      ["Số bước", run.steps != null ? `${run.steps} · batch ${run.batch_size ?? "—"}` : null, false],
      ["Loss cuối", run.final_loss != null ? formatNumber(run.final_loss, 4) : null, false],
      ["Thời gian", run.wall_hours != null ? `${formatNumber(run.wall_hours, 1)} giờ` : null, false],
    ] as const
  ).filter(([, v]) => v != null && v !== "");
  if (!run.run_id) {
    return (
      <span style={style} className="absolute text-xs text-muted-foreground">
        Thêm tay
      </span>
    );
  }
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <Link
          href={`/training/${encodeURIComponent(run.run_id)}`}
          style={style}
          className="absolute text-xs text-muted-foreground hover:text-foreground"
        >
          {text}
        </Link>
      </TooltipTrigger>
      <TooltipContent
        side="right"
        align="start"
        sideOffset={6}
        // Dạng thẻ (nền popover, viền) thay cho nền tối mặc định; ẩn mũi tên tối của tooltip gốc.
        className="max-w-md border bg-popover px-3 py-2.5 text-popover-foreground shadow-md [&>span]:hidden"
      >
        <div className="grid gap-2 tabular-nums">
          <span className="mono font-medium text-primary">{run.run_id}</span>
          <dl className="m-0 grid grid-cols-[auto_minmax(0,1fr)] gap-x-3 gap-y-1">
            {rows.map(([k, v, mono]) => (
              <Fragment key={k}>
                <dt className="text-muted-foreground">{k}</dt>
                <dd className={cn("m-0", mono && "mono")}>{v}</dd>
              </Fragment>
            ))}
          </dl>
        </div>
      </TooltipContent>
    </Tooltip>
  );
}

function startText(run: Run, parent?: string): string {
  if (run.parent_model_id) return `tiếp từ ${parent ?? run.parent_model_id}`;
  const init = (run.init ?? "").toLowerCase();
  if (!init || init.startsWith("scratch")) return "từ đầu";
  // `init` có khi là đường dẫn base, có khi là câu mô tả (TurboVLA): chỉ ghi kèm khi là đường dẫn.
  return /[\\/]/.test(run.init ?? "") && !/\s/.test(run.init ?? "") ? `từ base ${run.init}` : "từ base";
}

function CheckpointDetail({
  ckpt,
  run,
  latest,
  progress,
  modelType,
  robotId,
  taskId,
  evalForm,
  onContinue,
}: {
  ckpt: Ckpt;
  run: Run;
  latest: boolean;
  progress?: Progress;
  modelType?: string | null;
  robotId?: string | null;
  taskId: string | null;
  evalForm: EvalFormData;
  onContinue: () => void;
}) {
  const evaluated = isEvaluated(progress);
  const step = ckpt.checkpoint && /^\d+$/.test(ckpt.checkpoint) ? Number(ckpt.checkpoint) : null;
  const [finding, setFinding] = useState<string | null>(null);
  useEffect(() => {
    if (!run.run_id || step === null) return;
    let live = true;
    api
      .GET("/api/runs/{run_id}/metrics", { params: { path: { run_id: run.run_id }, query: { checkpoint: step } } })
      .then((res) => {
        if (live) setFinding(res.data?.findings?.find((f) => f.key === "checkpoint")?.text ?? null);
      })
      .catch(() => undefined);
    return () => {
      live = false;
    };
  }, [run.run_id, step]);

  return (
    <div className="relative grid gap-3 rounded-xl border bg-card p-4 shadow-xs">
      {latest ? (
        <Tag tone="warn" className="absolute -top-2.5 left-4 gap-1 [&>span:first-child]:hidden">
          <Star aria-hidden className="size-3 fill-current" />
          mới nhất
        </Tag>
      ) : null}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex min-w-0 flex-wrap items-center gap-x-3 gap-y-1">
          <span className="mono font-medium">{ckpt.checkpoint ?? ckpt.model_id}</span>
          {evaluated ? (
            <>
              <MiniChain progress={progress} />
              <span className={cn("text-xs font-medium", headlineClass(progress))}>{progress.headline}</span>
              <NextAction progress={progress} bucket={bucketOf(progress)} />
            </>
          ) : (
            <span className="text-xs text-muted-foreground">Chưa đánh giá</span>
          )}
        </div>
        <CheckpointActions
          modelId={ckpt.model_id}
          modelType={modelType}
          robotId={robotId}
          datasetId={run.dataset_id}
          onContinue={onContinue}
          evaluate={{
            evaluated,
            href: pipelineHref(ckpt.model_id, evaluated ? (progress.current?.key ?? "noise_dev") : "noise_dev"),
            candidate: {
              id: ckpt.model_id,
              model_type: modelType ?? "?",
              robot_id: robotId ?? null,
              task_id: taskId,
              val_loss: null,
            },
            form: evalForm,
          }}
        />
      </div>

      {finding ? <p className="m-0 text-sm">{finding}</p> : null}
    </div>
  );
}
