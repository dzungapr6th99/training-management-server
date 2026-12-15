"use client";

import { Check, CircleHelp, Film, Lock, MessageSquareText, Plus, Search, Sparkles, Star, Timer } from "lucide-react";
import { Fragment, useEffect, useRef, useState } from "react";

import { TAG_DOT, Tag } from "@/components/app";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { VERDICT } from "@/lib/checks";
import { type CheckpointOption, type DatasetOption, HOLDOUT, holdoutCount, validationFor } from "@/lib/trainOptions";
import { DEMO_OFF } from "@/lib/features";
import { cn } from "@/lib/utils";
import { canAddTask, useIdentity } from "@/lib/identity";

/**
 * Bộ chọn của form huấn luyện ở cổng vào, thay cho danh sách thả xuống dài:
 * - Checkpoint: lượt huấn luyện (run) ở cột trái; checkpoint của run đang chọn trên một đường theo bước, mỗi nút ghi bước
 *   và val loss, val loss thấp nhất có dấu sao; chọn nhanh mới nhất / val loss thấp nhất; kết luận lần kiểm gần nhất.
 * - Dataset: tác vụ ở cột trái, dataset của tác vụ đó là thẻ bên phải (ảnh bìa từ video của dataset,
 *   rê chuột thì phát; số episode, thời lượng, số câu lệnh). Mỗi thẻ là một cặp bộ huấn luyện + bộ validation đi cùng
 *   (`validationFor`) hoặc giữ lại 10%; chi tiết cặp đó và mã dataset ở dải dưới thẻ đang chọn. Bộ validation không chọn
 *   riêng được.
 * Cả hai có ô tìm, danh sách cuộn trong khung để form không dài ra.
 */

function SearchBox({ value, onChange, label }: { value: string; onChange: (v: string) => void; label: string }) {
  return (
    <div className="relative min-w-0 flex-1">
      <Search className="pointer-events-none absolute top-1/2 left-2.5 size-3.5 -translate-y-1/2 text-muted-foreground" />
      <input
        value={value}
        onChange={(e) => onChange(e.target.value)}
        placeholder={label}
        aria-label={label}
        className="h-8 w-full min-w-0 rounded-md border bg-background pr-2 pl-8 text-sm outline-none focus-visible:ring-2 focus-visible:ring-ring"
      />
    </div>
  );
}

const frame = "grid overflow-hidden rounded-xl border";

/** Một nhóm ở cột trái: dòng model (nếu checkpoint có `lineage_id`) hoặc một lượt huấn luyện. */
type Run = { id: string; steps: CheckpointOption[]; lineage: boolean; runs: number };

function stepOf(c: CheckpointOption): number {
  const n = Number(c.checkpoint ?? c.id.split("/").pop());
  return Number.isFinite(n) ? n : -1;
}

/** Tên kiến trúc hiển thị trên thẻ dòng model / lượt huấn luyện. */
const ARCH_LABEL: Record<string, string> = { act: "ACT", smolvla: "SmolVLA", turbovla: "TurboVLA" };

function runOf(c: CheckpointOption): string {
  return c.run_id ?? c.id.split("/").slice(0, -1).join("/");
}

/** Gom theo dòng model khi có (run gốc + các lần train tiếp, ADR-016), không thì theo lượt huấn luyện. Trong nhóm: mới
 * nhất trước (lần train sau, rồi bước lớn). */
function runsOf(checkpoints: CheckpointOption[]): Run[] {
  const by = new Map<string, CheckpointOption[]>();
  for (const c of checkpoints) {
    const key = c.lineage_id ?? runOf(c);
    by.set(key, [...(by.get(key) ?? []), c]);
  }
  return [...by.entries()]
    .map(([id, steps]) => ({
      id,
      steps: steps.sort((a, b) => (b.run_no ?? 0) - (a.run_no ?? 0) || stepOf(b) - stepOf(a)),
      lineage: steps.some((c) => c.lineage_id),
      runs: new Set(steps.map(runOf)).size,
    }))
    .sort((a, b) => stepOf(b.steps[0]) - stepOf(a.steps[0]) || a.id.localeCompare(b.id));
}

/** "30.000" → "30k" cho nhãn ngắn trên đường checkpoint. */
function shortStep(n: number): string {
  if (n < 0) return "?";
  return n >= 1000 && n % 1000 === 0 ? `${n / 1000}k` : n.toLocaleString("vi-VN");
}

/** Số chữ số thập phân đủ để các val loss khác nhau không hiện giống nhau (3, tối đa 5). */
function lossDigits(values: (number | null | undefined)[]): number {
  const v = [...new Set(values.filter((x): x is number => x != null))];
  for (let d = 3; d < 5; d++) if (new Set(v.map((x) => x.toFixed(d))).size === v.length) return d;
  return 5;
}

/**
 * Chọn checkpoint (train tiếp, hoặc kiểm ở tab Kiểm tra): lượt huấn luyện (run) ở cột trái như tác vụ ở bộ chọn dataset; bên phải là các checkpoint
 * của run đang chọn trên một đường theo bước (trái → phải), mỗi nút ghi bước và val loss (nếu job validate đã chấm), nút
 * val loss thấp nhất có dấu sao, checkpoint đã kiểm có chấm màu theo kết luận lần gần nhất. Hai nút chọn nhanh: mới nhất,
 * val loss thấp nhất. Dải dưới ghi chi tiết checkpoint đang chọn.
 */
export function CheckpointPicker({
  checkpoints,
  value,
  onChange,
  verdicts,
  locked = false,
  lockedLabel = "Đang train tiếp một checkpoint",
}: {
  checkpoints: CheckpointOption[];
  value: string | null;
  onChange: (c: CheckpointOption) => void;
  /** Kết luận lần kiểm gần nhất theo checkpoint (ready / not_ready / needs_evidence / running). */
  verdicts: Record<string, string>;
  /** Khóa chọn lượt huấn luyện và checkpoint (chỉ hiện lượt liên quan + "..."). */
  locked?: boolean;
  /** Nhãn trên lớp phủ khi khóa (mặc định: đang train tiếp). */
  lockedLabel?: string;
}) {
  const [query, setQuery] = useState("");
  const runs = runsOf(checkpoints);
  const q = query.trim().toLowerCase();
  const shown = runs.filter((r) => !q || `${r.id} ${r.steps[0].dataset_id ?? ""}`.toLowerCase().includes(q));
  const chosenRun = runs.find((r) => r.steps.some((c) => c.id === value));
  const displayedRuns = locked && chosenRun ? [chosenRun] : shown;
  const chosen = chosenRun?.steps.find((c) => c.id === value);
  const verdict = chosen && verdicts[chosen.id] ? VERDICT[verdicts[chosen.id]] : undefined;
  const bestOf = (r: Run) =>
    r.steps.reduce<CheckpointOption | null>(
      (b, c) => (c.val_loss != null && (b?.val_loss == null || c.val_loss < b.val_loss) ? c : b),
      null,
    );
  const best = chosenRun ? bestOf(chosenRun) : null;
  const road = chosenRun ? [...chosenRun.steps].reverse() : []; // bước tăng dần, trái → phải
  const digits = lossDigits(road.map((c) => c.val_loss));
  const runIds = runs.map((r) => r.id);
  const byLineage = runs.some((r) => r.lineage);
  // Run dài (vd. 20 checkpoint): cuộn đường tới nút đang chọn.
  const roadRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    roadRef.current
      ?.querySelector<HTMLElement>('[aria-pressed="true"]')
      ?.scrollIntoView({ block: "nearest", inline: "center" });
  }, [value]);

  return (
    <div className={cn(frame, locked && "relative select-none")}>
      {locked ? (
        <div
          aria-hidden
          className="absolute inset-0 z-10 flex cursor-not-allowed items-center justify-center rounded-xl bg-background/45 backdrop-blur-[1px]"
        >
          <span className="rounded-full border bg-background/95 px-3 py-1 text-xs font-medium shadow-xs">
            {lockedLabel}
          </span>
        </div>
      ) : null}
      <div className="grid md:grid-cols-[15rem_1fr]">
        {/* Lượt huấn luyện */}
        <div className="min-w-0 border-b md:border-r md:border-b-0">
          {!locked ? (
            <div className="border-b p-2">
              <SearchBox
                value={query}
                onChange={setQuery}
                label={`Tìm ${byLineage ? "dòng model" : "lượt huấn luyện"} (${runs.length})…`}
              />
            </div>
          ) : null}
          <div
            role="radiogroup"
            aria-label={byLineage ? "Dòng model" : "Lượt huấn luyện"}
            className="flex gap-1 overflow-x-auto p-2 md:max-h-[22rem] md:flex-col md:overflow-x-visible md:overflow-y-auto"
          >
            {displayedRuns.map((r) => {
              const on = r === chosenRun;
              const newest = r.steps[0];
              return (
                <button
                  key={r.id}
                  type="button"
                  role="radio"
                  aria-checked={on}
                  disabled={locked}
                  onClick={() => {
                    if (!locked) onChange(newest);
                  }}
                  className={cn(
                    "grid shrink-0 gap-0.5 rounded-lg px-3 py-2 text-left transition-colors md:shrink",
                    on ? "bg-primary/10 ring-1 ring-primary/40" : "hover:bg-muted/60",
                  )}
                >
                  <span className="truncate text-sm font-semibold" title={r.id}>
                    {r.lineage ? (newest.lineage_name ?? r.id) : newest.name || stageName(r.id, runIds)}
                  </span>
                  {/* Chỉ kiến trúc: số lần train, số checkpoint, val loss đã thấy ở cây bên phải khi chọn. */}
                  <span className="text-xs text-muted-foreground">{ARCH_LABEL[newest.model_type] ?? newest.model_type}</span>
                </button>
              );
            })}
            {locked ? (
              <div
                aria-hidden
                className="grid shrink-0 place-items-center rounded-lg border border-dashed bg-muted/30 px-3 py-2 text-sm font-medium text-muted-foreground md:shrink"
              >
                …
              </div>
            ) : null}
            {!locked && shown.length === 0 ? (
              <p className="px-2 py-3 text-sm text-muted-foreground">Không có lượt nào khớp “{query.trim()}”.</p>
            ) : null}
          </div>
        </div>

        {/* Checkpoint của run đang chọn */}
        <div className="grid min-w-0 content-start gap-3 p-3">
          {chosenRun && chosen ? (
            <>
              <div className="flex flex-wrap items-center gap-2">
                <span className="min-w-0 flex-1 truncate text-sm text-muted-foreground">
                  {chosen.dataset_id ? (
                    <>
                      Đã học trên <span className="font-mono">{chosen.dataset_id}</span>
                    </>
                  ) : (
                    "Checkpoint theo bước huấn luyện"
                  )}
                </span>
                <button
                  type="button"
                  onClick={() => onChange(chosenRun.steps[0])}
                  disabled={chosen.id === chosenRun.steps[0].id}
                  className="rounded-md border px-2 py-1 text-xs font-medium hover:bg-muted/60 disabled:opacity-50"
                >
                  Mới nhất
                </button>
                {best ? (
                  <button
                    type="button"
                    onClick={() => onChange(best)}
                    disabled={chosen.id === best.id}
                    className="rounded-md border px-2 py-1 text-xs font-medium hover:bg-muted/60 disabled:opacity-50"
                  >
                    Val loss thấp nhất
                  </button>
                ) : null}
              </div>

              <div ref={roadRef} className="overflow-x-auto pb-1">
                {chosenRun.runs > 1 ? (
                  // Dòng nhiều lần train: mỗi lần một hàng, Lần 1 ở dưới, nhánh rẽ lên từ checkpoint được train tiếp.
                  <LineageBranches
                    steps={chosenRun.steps}
                    chosenId={chosen.id}
                    bestId={best?.id ?? null}
                    verdicts={verdicts}
                    digits={digits}
                    onChange={onChange}
                  />
                ) : (
                  <ol aria-label={`Checkpoint của ${chosenRun.id}`} className="relative flex min-w-max items-start px-2 pt-1">
                    {/* đường nối các checkpoint, qua tâm các nút */}
                    <span aria-hidden className="absolute top-[0.9rem] right-8 left-8 h-0.5 bg-border" />
                    {road.map((c) => {
                      const on = c.id === chosen.id;
                      const v = verdicts[c.id] ? VERDICT[verdicts[c.id]] : undefined;
                      return (
                        <li key={c.id} className="relative grid w-[4.75rem] justify-items-center gap-1">
                          <CheckpointDot c={c} on={on} isBest={best?.id === c.id} v={v} onChange={onChange} />
                          <span className={cn("text-xs tabular-nums", on ? "font-semibold" : "text-muted-foreground")}>
                            {shortStep(stepOf(c))}
                          </span>
                          <span className="text-[11px] text-muted-foreground tabular-nums">
                            {c.val_loss != null ? c.val_loss.toFixed(digits) : "—"}
                          </span>
                          <span className="grid h-2 place-items-center">
                            {v ? (
                              <span className={cn("size-1.5 rounded-full", TAG_DOT[v.tone])}>
                                <span className="sr-only">Đã kiểm: {v.label}</span>
                              </span>
                            ) : null}
                          </span>
                        </li>
                      );
                    })}
                  </ol>
                )}
              </div>

              <div className="flex flex-wrap items-center gap-x-3 gap-y-1 rounded-lg bg-muted/40 px-3 py-2 text-sm">
                <span className="font-mono text-[12.5px]">{chosen.id}</span>
                {chosenRun.runs > 1 && chosen.run_no != null ? (
                  <span className="text-muted-foreground">Lần {chosen.run_no}</span>
                ) : null}
                <span className="text-muted-foreground tabular-nums">
                  {stepOf(chosen).toLocaleString("vi-VN")} bước
                  {chosen.val_loss != null ? ` · val loss ${chosen.val_loss.toFixed(digits)}` : " · chưa chấm val loss"}
                </span>
                {verdict ? <Tag tone={verdict.tone}>Lần kiểm gần nhất: {verdict.label}</Tag> : null}
              </div>
            </>
          ) : (
            <p className="px-1 py-6 text-center text-sm text-muted-foreground">
              Chọn một lượt huấn luyện bên trái để xem các checkpoint của nó.
            </p>
          )}
        </div>
      </div>
    </div>
  );
}

type Verdict = (typeof VERDICT)[string];

/** Nút một checkpoint trên đường / cây: chọn khi bấm, sao ở checkpoint val loss thấp nhất. */
function CheckpointDot({
  c,
  on,
  isBest,
  v,
  onChange,
  style,
}: {
  c: CheckpointOption;
  on: boolean;
  isBest: boolean;
  v?: Verdict;
  onChange: (c: CheckpointOption) => void;
  /** Có thì đặt tuyệt đối (trong cây). */
  style?: React.CSSProperties;
}) {
  return (
    <button
      type="button"
      onClick={() => onChange(c)}
      aria-pressed={on}
      style={style}
      title={`${c.run_no != null ? `Lần ${c.run_no} · ` : ""}${stepOf(c).toLocaleString("vi-VN")} bước${c.val_loss != null ? ` · val loss ${c.val_loss}` : ""}${v ? ` · đã kiểm: ${v.label}` : ""}`}
      className={cn(
        "grid size-6 place-items-center rounded-full border-2 bg-background transition",
        style && "absolute",
        on ? "border-primary bg-primary text-primary-foreground" : "hover:border-primary/60",
        isBest && !on && "border-amber-400",
      )}
    >
      {isBest ? <Star className={cn("size-3", on ? "fill-current" : "fill-amber-400 text-amber-400")} aria-hidden /> : null}
    </button>
  );
}

/** Lưới cây (px): mỗi lần train một hàng, mỗi checkpoint một cột; cột trái ghi "Lần N". */
const BR_COL = 56;
const BR_ROW = 60;
const BR_GUTTER = 44;
const BR_DOT = 12; // bán kính nút

/**
 * Cây một dòng model nhiều lần train (như cây ở trang Model, lật dọc): Lần 1 ở dưới cùng, lần train tiếp nằm hàng trên và
 * bắt đầu ở cột ngay sau checkpoint cha, nhánh rẽ lên từ checkpoint đó. Nhánh rẽ từ checkpoint muộn hơn xếp gần hàng cha
 * hơn, nên đường dọc không đi qua nút nào.
 */
function LineageBranches({
  steps,
  chosenId,
  bestId,
  verdicts,
  digits,
  onChange,
}: {
  steps: CheckpointOption[];
  chosenId: string;
  bestId: string | null;
  verdicts: Record<string, string>;
  digits: number;
  onChange: (c: CheckpointOption) => void;
}) {
  const byRun = new Map<string, CheckpointOption[]>();
  for (const c of steps) byRun.set(runOf(c), [...(byRun.get(runOf(c)) ?? []), c]);
  const runs = [...byRun.entries()]
    .map(([id, cs]) => ({
      id,
      cs: [...cs].sort((a, b) => stepOf(a) - stepOf(b)),
      no: cs[0].run_no ?? 0,
      parent: cs[0].parent_model_id ?? null,
    }))
    .sort((a, b) => a.no - b.no || a.id.localeCompare(b.id));

  const owner = new Map<string, number>();
  runs.forEach((r, i) => r.cs.forEach((c) => owner.set(c.id, i)));
  const children = new Map<string, number[]>();
  const roots: number[] = [];
  runs.forEach((r, i) => {
    if (r.parent && owner.has(r.parent) && owner.get(r.parent) !== i) {
      children.set(r.parent, [...(children.get(r.parent) ?? []), i]);
    } else roots.push(i);
  });
  const rows: { run: (typeof runs)[number]; row: number; col0: number }[] = [];
  const seen = new Set<number>();
  const place = (i: number, col0: number) => {
    if (seen.has(i)) return;
    seen.add(i);
    rows.push({ run: runs[i], row: rows.length, col0 });
    const cs = runs[i].cs;
    for (let k = cs.length - 1; k >= 0; k--) {
      for (const kid of children.get(cs[k].id) ?? []) place(kid, col0 + k + 1);
    }
  };
  roots.forEach((i) => place(i, 0));
  runs.forEach((_, i) => place(i, 0)); // vòng cha–con (không nên có): vẫn hiện

  const cx = (col: number) => BR_GUTTER + col * BR_COL + BR_COL / 2;
  const cy = (row: number) => (rows.length - 1 - row) * BR_ROW + BR_DOT + 4; // Lần 1 (hàng 0) ở dưới cùng
  const pos = new Map<string, { x: number; y: number }>();
  rows.forEach((r) => r.run.cs.forEach((c, k) => pos.set(c.id, { x: cx(r.col0 + k), y: cy(r.row) })));
  const maxCol = Math.max(0, ...rows.map((r) => r.col0 + r.run.cs.length - 1));
  const width = BR_GUTTER + (maxCol + 1) * BR_COL;
  const height = rows.length * BR_ROW;

  return (
    <div className="relative" style={{ width, height }}>
      <svg
        className="pointer-events-none absolute inset-0 text-border"
        width={width}
        height={height}
        role="img"
        aria-label="Cây dòng model: mỗi hàng một lần train, Lần 1 ở dưới, nhánh rẽ lên từ checkpoint được train tiếp"
      >
        {rows.map((r) => {
          const y = cy(r.row);
          const first = pos.get(r.run.cs[0].id)!;
          const last = pos.get(r.run.cs[r.run.cs.length - 1].id)!;
          const p = r.run.parent ? pos.get(r.run.parent) : undefined;
          return (
            <g key={r.run.id} fill="none" stroke="currentColor" strokeWidth={2}>
              {r.run.cs.length > 1 ? <line x1={first.x} x2={last.x} y1={y} y2={y} /> : null}
              {p ? <path d={`M ${p.x} ${p.y - BR_DOT} V ${y + 10} Q ${p.x} ${y} ${p.x + 10} ${y} H ${first.x - BR_DOT}`} /> : null}
            </g>
          );
        })}
      </svg>
      {rows.map((r) => {
        const y = cy(r.row);
        return (
          <div key={r.run.id}>
            <span
              className="absolute truncate text-[11px] font-medium text-muted-foreground"
              style={{ left: 0, top: y - 8, width: BR_GUTTER - 8 }}
              title={r.run.id}
            >
              {r.run.no ? `Lần ${r.run.no}` : stageName(r.run.id, [])}
            </span>
            {r.run.cs.map((c) => {
              const { x } = pos.get(c.id)!;
              const on = c.id === chosenId;
              const v = verdicts[c.id] ? VERDICT[verdicts[c.id]] : undefined;
              return (
                <Fragment key={c.id}>
                  <CheckpointDot
                    c={c}
                    on={on}
                    isBest={c.id === bestId}
                    v={v}
                    onChange={onChange}
                    style={{ left: x - BR_DOT, top: y - BR_DOT }}
                  />
                  <span
                    className="pointer-events-none absolute grid justify-items-center leading-tight tabular-nums"
                    style={{ left: x - BR_COL / 2, top: y + BR_DOT + 3, width: BR_COL }}
                  >
                    <span className={cn("text-xs", on ? "font-semibold" : "text-muted-foreground")}>
                      {shortStep(stepOf(c))}
                      {v ? <span className={cn("ml-1 inline-block size-1.5 rounded-full align-middle", TAG_DOT[v.tone])} /> : null}
                    </span>
                    <span className="text-[11px] text-muted-foreground">
                      {c.val_loss != null ? c.val_loss.toFixed(digits) : "—"}
                    </span>
                  </span>
                </Fragment>
              );
            })}
          </div>
        );
      })}
    </div>
  );
}

/** Tác vụ (registry, `GET /api/tasks`): tên, mô tả cho cổng vào; robot để hiện cả tác vụ chưa có dataset của robot đang
 * chọn; `can_generate` khi lab có script chuyên gia sinh dataset cho tác vụ đó. */
export type TaskInfo = {
  name: string;
  description?: string | null;
  robot_id?: string | null;
  status?: string | null;
  can_generate?: boolean;
};


/** Việc tạo mới mở từ bộ chọn dataset (hộp thoại ở form huấn luyện). */
export type CreateKind = "task" | "generate" | "upload";

/** Nút tạo mới (thêm tác vụ, sinh / tải dataset): mở hộp thoại, hoặc mờ kèm lý do trên bản demo. */
function CreateButton({ onClick, demo, children }: { onClick?: () => void; demo: boolean; children: React.ReactNode }) {
  const off = demo || !onClick;
  return (
    <button
      type="button"
      onClick={off ? undefined : onClick}
      disabled={off}
      title={demo ? DEMO_OFF : undefined}
      className={cn(
        "inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1.5 text-sm font-medium whitespace-nowrap",
        off ? "cursor-not-allowed border-dashed text-muted-foreground opacity-70" : "hover:bg-muted/60",
      )}
    >
      {children}
    </button>
  );
}

/** Cách thêm dataset cho một tác vụ: sinh bằng script chuyên gia nếu lab có, hoặc tải dataset LeRobot lên. */
function NewStageActions({
  task,
  canGenerate,
  demo,
  onCreate,
}: {
  task: string;
  canGenerate: boolean;
  demo: boolean;
  onCreate?: (kind: CreateKind, task?: string) => void;
}) {
  return (
    <span className="grid justify-items-center gap-2">
      <span className="flex flex-wrap justify-center gap-2">
        {canGenerate ? (
          <CreateButton demo={demo} onClick={onCreate && (() => onCreate("generate", task))}>
            <Sparkles className="size-4" aria-hidden />
            Sinh dataset
          </CreateButton>
        ) : null}
        <CreateButton demo={demo} onClick={onCreate && (() => onCreate("upload", task))}>
          <span aria-hidden className="text-sm leading-none">🤗</span>
          Nhập từ Hugging Face
        </CreateButton>
      </span>
      {demo ? <span className="text-xs text-muted-foreground">{DEMO_OFF}</span> : null}
    </span>
  );
}

/** Giây trong video đầu tiên của dataset dùng làm ảnh bìa (sau lúc robot đứng yên đầu episode). */
const COVER_T = 3;

/** Camera làm ảnh bìa: camera nhìn toàn cảnh nếu đoán được theo tên, không thì camera đầu tiên. */
function coverCamera(cams: string[] | null | undefined): string | null {
  if (!cams?.length) return null;
  return cams.find((c) => /front|top|scene|head|camera1/i.test(c)) ?? cams[0];
}

/** Tên ngắn của dataset trong tác vụ: bỏ phần đầu chung của các dataset cùng tác vụ, "_" thành " · ". */
function stageName(id: string, siblings: string[]): string {
  let k = 0;
  if (siblings.length > 1) {
    const [a, ...rest] = siblings;
    while (k < a.length && rest.every((b) => b[k] === a[k])) k++;
    k = a.lastIndexOf("_", k - 1) + 1;
  }
  const short = id.slice(k) || id;
  return short.split("_").filter(Boolean).join(" · ");
}

function duration(d: DatasetOption): string | null {
  if (!d.frames || !d.fps) return null;
  const m = Math.round(d.frames / d.fps / 60);
  return m >= 60 ? `${Math.floor(m / 60)} h ${String(m % 60).padStart(2, "0")} m` : `${m} m`;
}

function size(bytes: number | null | undefined): string | null {
  if (!bytes) return null;
  return bytes >= 1e9 ? `${(bytes / 1e9).toFixed(1)} GB` : `${Math.round(bytes / 1e6)} MB`;
}

/** Ảnh bìa của thẻ: khung hình của video dataset ở giây COVER_T; rê chuột thì phát (không tiếng). Không có video thì ô trơn. */
function StageCover({ id, camera, playing }: { id: string; camera: string | null; playing: boolean }) {
  const ref = useRef<HTMLVideoElement>(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    if (playing) {
      el.play().catch(() => {});
    } else {
      el.pause();
      if (el.readyState >= 1) el.currentTime = COVER_T;
    }
  }, [playing]);

  if (!camera || failed) {
    return (
      <div className="grid aspect-video place-items-center bg-muted text-muted-foreground">
        <Film className="size-6" aria-hidden />
      </div>
    );
  }
  return (
    <video
      ref={ref}
      src={`/api/media/${encodeURIComponent(id)}/${encodeURIComponent(camera)}/0/0#t=${COVER_T}`}
      muted
      loop
      playsInline
      preload="metadata"
      onError={() => setFailed(true)}
      className="aspect-video w-full bg-black object-cover"
    />
  );
}

/**
 * Sao của thẻ theo val loss, so với dataset tốt nhất cùng tác vụ: 3 = thấp nhất, 2 = trong khoảng 15% của nó, 1 = kém hơn.
 * Chỉ tương đối: mỗi dataset chấm trên bộ validation (hoặc phần giữ lại) riêng của nó.
 */
function stars(loss: number, best: number): number {
  if (loss <= best) return 3;
  return best / loss >= 0.85 ? 2 : 1;
}

const MODEL_LABEL: Record<string, string> = { act: "ACT", smolvla: "SmolVLA", turbovla: "TurboVLA" };
const modelLabel = (t: string) => MODEL_LABEL[t] ?? t;

/** Các loại model đã chấm val loss trên dataset, loại đang chọn trước. */
function scoredTypes(d: DatasetOption, modelType: string): string[] {
  return Object.keys(d.best_validation ?? {}).sort((a, b) => Number(b === modelType) - Number(a === modelType) || a.localeCompare(b));
}

function Stars({ n }: { n: number }) {
  return (
    <span className="inline-flex" aria-label={`${n}/3 sao`}>
      {[0, 1, 2].map((i) => (
        <Star key={i} className={cn("size-3.5", i < n ? "fill-amber-400 text-amber-400" : "text-white/50")} aria-hidden />
      ))}
    </span>
  );
}

function Stat({ icon: Icon, title, children }: { icon: typeof Film; title: string; children: React.ReactNode }) {
  return (
    <span className="inline-flex items-center gap-1" title={title}>
      <Icon className="size-3.5" aria-hidden />
      {children}
    </span>
  );
}

/**
 * Chọn dataset theo tác vụ: tác vụ ở cột trái, các dataset của tác vụ đó là thẻ bên phải, ảnh
 * bìa lấy từ chính video của dataset. Thẻ bị khóa (dữ liệu không đạt, lệch số chiều với checkpoint) hiện lý do. Chữ chi
 * tiết (cặp train + validation, mã dataset) chỉ hiện cho thẻ đang chọn, ở dải bên dưới.
 */
export function DatasetPicker({
  datasets,
  validations,
  value,
  onChange,
  validationValue = "auto",
  onValidationChange,
  disabledReason,
  modelsOn,
  learnedByCheckpoint,
  tasks = {},
  robot = "",
  demo = false,
  onCreate,
  initialTask,
  modelType = "act",
}: {
  /** Loại model đang chọn ở form: sao chỉ so val loss của loại này (ACT và SmolVLA tính val loss khác nhau). */
  modelType?: string;
  /** Bộ huấn luyện (chọn được). */
  datasets: DatasetOption[];
  /** Bộ validation của robot: chỉ để ghép cặp, không chọn riêng. */
  validations: DatasetOption[];
  value: string;
  onChange: (id: string) => void;
  /** Dual select: "auto" (tự ghép cặp hoặc 10% holdout), "" (ép holdout 10%), hoặc id bộ validation. */
  validationValue?: string;
  onValidationChange?: (v: string) => void;
  /** Lý do không chọn được (bị chặn, lệch số chiều với checkpoint), null nếu chọn được. */
  disabledReason: (d: DatasetOption) => string | null;
  /** Số lượt huấn luyện đã học trên dataset này. */
  modelsOn: (id: string) => number;
  /** Checkpoint gốc đang chọn đã từng học dataset này chưa (undefined nếu đang train model mới). */
  learnedByCheckpoint?: (id: string) => boolean;
  /** Tác vụ theo id (registry). */
  tasks?: Record<string, TaskInfo>;
  /** Robot đang chọn: hiện cả tác vụ chưa có dataset của robot này, và để thêm tác vụ cho nó. */
  robot?: string;
  /** Bản demo: thêm tác vụ, sinh / tải dataset làm mờ. */
  demo?: boolean;
  /** Mở hộp thoại thêm tác vụ / sinh / tải dataset (form huấn luyện giữ hộp thoại). */
  onCreate?: (kind: CreateKind, task?: string) => void;
  /** Tác vụ mở sẵn (vd. tác vụ vừa thêm); không có thì tác vụ của dataset đang chọn. */
  initialTask?: string;
}) {
  const NONE = "__none__";
  const keyOf = (d: DatasetOption) => d.task_id ?? NONE;
  const nameOf = (k: string) => (k === NONE ? "Chưa gắn tác vụ" : (tasks[k]?.name ?? k));
  const descOf = (k: string) => (k === NONE ? null : (tasks[k]?.description ?? null));
  const usable = (d: DatasetOption) => !disabledReason(d);
  const order = (a: DatasetOption, b: DatasetOption) =>
    Number(usable(b)) - Number(usable(a)) || (b.episodes ?? 0) - (a.episodes ?? 0);

  // Tác vụ: tác vụ có dataset chọn được lên trước, rồi theo tổng số episode.
  const byTask = new Map<string, DatasetOption[]>();
  for (const d of datasets) byTask.set(keyOf(d), [...(byTask.get(keyOf(d)) ?? []), d]);
  // Tác vụ của robot chưa có dataset nào vẫn hiện (cuối danh sách): chọn rồi sinh / tải dataset cho nó.
  for (const [id, t] of Object.entries(tasks)) {
    if (robot && t.robot_id === robot && t.status !== "deprecated" && !byTask.has(id)) byTask.set(id, []);
  }
  const total = (k: string) => byTask.get(k)!.reduce((s, d) => s + (d.episodes ?? 0), 0);
  const taskKeys = [...byTask.keys()].sort(
    (a, b) =>
      Number(byTask.get(b)!.some(usable)) - Number(byTask.get(a)!.some(usable)) ||
      total(b) - total(a) ||
      nameOf(a).localeCompare(nameOf(b)),
  );

  const current = datasets.find((d) => d.id === value);
  const [open, setOpen] = useState<string | null>(
    initialTask && byTask.has(initialTask) ? initialTask : current ? keyOf(current) : (taskKeys[0] ?? null),
  );
  const me = useIdentity();
  const [query, setQuery] = useState("");
  const [hover, setHover] = useState<string | null>(null);
  const [tab, setTab] = useState<"train" | "val">("train");
  const q = query.trim().toLowerCase();
  const shownTasks = taskKeys.filter((k) => !q || `${nameOf(k)} ${descOf(k) ?? ""} ${k}`.toLowerCase().includes(q));
  const openKey = open && byTask.has(open) ? open : (shownTasks[0] ?? null);
  const stages = openKey ? [...byTask.get(openKey)!].sort(order) : [];
  const ids = stages.map((d) => d.id);
  const lossOf = (d: DatasetOption) => d.best_validation?.[modelType]?.val_loss ?? null;
  const scored = stages.flatMap((d) => (lossOf(d) !== null ? [lossOf(d)!] : []));
  const bestLoss = scored.length ? Math.min(...scored) : null;

  const pickTask = (k: string) => {
    setOpen(k);
    // Sang tác vụ khác: chọn sẵn dataset lớn nhất chọn được của tác vụ đó.
    const items = [...byTask.get(k)!].sort(order);
    if (!items.some((d) => d.id === value)) onChange(items.find(usable)?.id ?? ""); // tác vụ chưa có dataset: bỏ chọn
  };

  const chosen = stages.find((d) => d.id === value);
  const compatibleVals = validations.filter(
    (v) =>
      (!chosen?.state_dim || !v.state_dim || v.state_dim === chosen.state_dim) &&
      (!chosen?.action_dim || !v.action_dim || v.action_dim === chosen.action_dim),
  );
  const autoVal = chosen ? validationFor(chosen, compatibleVals) : null;
  const chosenVal =
    validationValue === "auto"
      ? autoVal
      : (compatibleVals.find((v) => v.id === validationValue) ?? null);
  const held = chosen ? holdoutCount(chosen.episodes) : 0;

  // Chỉ admin thêm tác vụ (ADR-023); người khác thấy câu nhờ admin.
  const addTask = canAddTask(me) ? (
    <CreateButton demo={demo} onClick={onCreate && (() => onCreate("task"))}>
      <Plus className="size-4" aria-hidden />
      Thêm tác vụ
    </CreateButton>
  ) : null;

  if (taskKeys.length === 0) {
    return (
      <div className={cn(frame, "justify-items-center gap-3 px-3 py-8 text-center text-sm text-muted-foreground")}>
        <span>
          {canAddTask(me)
            ? "Robot này chưa có tác vụ nào. Thêm tác vụ, rồi sinh hoặc tải dataset cho tác vụ đó."
            : "Robot này chưa có tác vụ nào. Nhờ admin thêm tác vụ, rồi sinh hoặc tải dataset cho tác vụ đó."}
        </span>
        {addTask}
        {demo ? <span className="text-xs">{DEMO_OFF}</span> : null}
      </div>
    );
  }

  return (
    <div className={frame}>
      <div className="grid md:grid-cols-[13rem_1fr]">
        {/* Tác vụ */}
        <div className="min-w-0 border-b md:border-r md:border-b-0">
          <div className="border-b p-2">
            <SearchBox value={query} onChange={setQuery} label={`Tìm tác vụ (${taskKeys.length})…`} />
          </div>
          <div
            role="tablist"
            aria-label="Tác vụ"
            className="flex gap-1 overflow-x-auto p-2 md:max-h-[28rem] md:flex-col md:overflow-x-visible md:overflow-y-auto"
          >
            {shownTasks.map((k) => {
              const on = k === openKey;
              const desc = descOf(k);
              return (
                <button
                  key={k}
                  type="button"
                  role="tab"
                  aria-selected={on}
                  onClick={() => pickTask(k)}
                  className={cn(
                    "grid shrink-0 gap-0.5 rounded-lg px-3 py-2 text-left transition-colors md:shrink",
                    on ? "bg-primary/10 ring-1 ring-primary/40" : "hover:bg-muted/60",
                  )}
                >
                  <span className="flex items-start justify-between gap-1.5 text-sm font-semibold">
                    <span>{nameOf(k)}</span>
                    {desc ? (
                      <Tooltip>
                        <TooltipTrigger asChild>
                          <span
                            role="img"
                            aria-label="Mô tả tác vụ"
                            onClick={(e) => e.stopPropagation()}
                            className="mt-0.5 inline-flex shrink-0 text-muted-foreground hover:text-foreground"
                          >
                            <CircleHelp className="size-3.5" aria-hidden />
                          </span>
                        </TooltipTrigger>
                        <TooltipContent className="max-w-xs text-xs font-normal leading-relaxed">
                          {desc}
                        </TooltipContent>
                      </Tooltip>
                    ) : null}
                  </span>
                  <span className="text-xs text-muted-foreground">
                    {byTask.get(k)!.length
                      ? `${byTask.get(k)!.length} dataset · ${total(k).toLocaleString("vi-VN")} episode`
                      : "Chưa có dataset"}
                  </span>
                </button>
              );
            })}
            {shownTasks.length === 0 ? (
              <p className="px-2 py-3 text-sm text-muted-foreground">Không có tác vụ nào khớp “{query.trim()}”.</p>
            ) : null}
            <span className="shrink-0 px-1 pt-1" title={demo ? DEMO_OFF : undefined}>
              {addTask}
            </span>
          </div>
        </div>

        {/* Màn: dataset của tác vụ */}
        <div className="grid min-w-0 content-start gap-3 p-3">
          {onValidationChange ? (
            <div className="grid grid-cols-2 gap-1 rounded-md border bg-muted/30 p-0.5 text-xs">
              <button
                type="button"
                onClick={() => setTab("train")}
                className={cn(
                  "flex min-w-0 items-center justify-center gap-1 rounded-[5px] px-2.5 py-1.5 font-medium transition-colors",
                  tab === "train" ? "bg-primary text-primary-foreground shadow-xs" : "text-muted-foreground hover:text-foreground",
                )}
              >
                <span className="shrink-0">Bộ Train</span>
                {chosen ? <span className="truncate opacity-80">· {stageName(chosen.id, ids)}</span> : null}
              </button>
              <button
                type="button"
                onClick={() => setTab("val")}
                className={cn(
                  "flex min-w-0 items-center justify-center gap-1 rounded-[5px] px-2.5 py-1.5 font-medium transition-colors",
                  tab === "val"
                    ? "bg-emerald-600 text-white shadow-xs"
                    : "text-muted-foreground hover:text-foreground",
                )}
              >
                <span className="shrink-0">Validation</span>
                <span className="truncate opacity-85">
                  · {chosenVal ? stageName(chosenVal.id, compatibleVals.map((v) => v.id)) : "Holdout 10%"}
                </span>
              </button>
            </div>
          ) : null}
          {tab === "val" && onValidationChange ? (
            <div
              role="radiogroup"
              aria-label="Chọn bộ validation"
              className="grid max-h-[30rem] auto-rows-max gap-3 overflow-y-auto p-0.5 sm:grid-cols-2 xl:grid-cols-3"
            >
              <label
                className={cn(
                  "relative grid min-h-36 cursor-pointer content-center gap-1.5 rounded-xl border border-dashed bg-card p-3.5 text-center transition hover:shadow-md",
                  !chosenVal && "border-solid ring-2 ring-emerald-500",
                )}
              >
                <input
                  type="radio"
                  name="validation-dataset"
                  checked={!chosenVal}
                  onChange={() => onValidationChange(autoVal ? "" : "auto")}
                  className="sr-only"
                />
                {!chosenVal ? (
                  <span className="absolute top-2 right-2 grid size-6 place-items-center rounded-full bg-emerald-600 text-white">
                    <Check className="size-4" aria-hidden />
                  </span>
                ) : null}
                <span className="text-sm font-semibold">Tự tách 10% holdout</span>
                <span className="text-xs text-muted-foreground">
                  {held ? `Giữ ${held} episode từ bộ Train làm validation` : "Tự tách khi bộ Train đủ episode"}
                </span>
              </label>
              {compatibleVals.map((v) => {
                const on = chosenVal?.id === v.id;
                const time = duration(v);
                return (
                  <label
                    key={v.id}
                    onMouseEnter={() => setHover(v.id)}
                    onMouseLeave={() => setHover((h) => (h === v.id ? null : h))}
                    className={cn(
                      "relative grid cursor-pointer content-start overflow-hidden rounded-xl border bg-card transition hover:shadow-md",
                      on && "ring-2 ring-emerald-500",
                    )}
                  >
                    <input
                      type="radio"
                      name="validation-dataset"
                      value={v.id}
                      checked={on}
                      onChange={() => onValidationChange(v.id)}
                      className="sr-only"
                    />
                    <div className="relative">
                      <StageCover id={v.id} camera={coverCamera(v.cameras)} playing={hover === v.id} />
                      <span className="absolute top-2 left-2 rounded-md bg-emerald-700/90 px-1.5 py-0.5 text-[11px] font-semibold text-white">
                        VAL
                      </span>
                      {on ? (
                        <span className="absolute top-2 right-2 grid size-6 place-items-center rounded-full bg-emerald-600 text-white">
                          <Check className="size-4" aria-hidden />
                        </span>
                      ) : null}
                    </div>
                    <span className="grid gap-1 px-3 py-2.5">
                      <span className="truncate text-sm font-semibold" title={v.id}>
                        {stageName(
                          v.id,
                          compatibleVals.map((x) => x.id),
                        )}
                      </span>
                      <span className="flex flex-wrap gap-x-3 gap-y-1 text-xs text-muted-foreground tabular-nums">
                        <Stat icon={Film} title="Số episode">
                          {v.episodes ?? "?"} ep
                        </Stat>
                        {time ? (
                          <Stat icon={Timer} title="Thời lượng dữ liệu">
                            {time}
                          </Stat>
                        ) : null}
                        {v.randomize ? <span title="Domain randomization">DR</span> : null}
                      </span>
                    </span>
                  </label>
                );
              })}
            </div>
          ) : (
          <div
            role="radiogroup"
            aria-label={`Dataset của ${openKey ? nameOf(openKey) : ""}`}
            className="grid max-h-[30rem] auto-rows-max gap-3 overflow-y-auto p-0.5 sm:grid-cols-2 xl:grid-cols-3"
          >
            {stages.map((d) => {
              const why = disabledReason(d);
              const on = d.id === value;
              const n = modelsOn(d.id);
              const learned = Boolean(learnedByCheckpoint?.(d.id));
              const time = duration(d);
              return (
                <label
                  key={d.id}
                  title={learned ? "Checkpoint đang chọn đã từng học trên dataset này" : undefined}
                  onMouseEnter={() => setHover(d.id)}
                  onMouseLeave={() => setHover((h) => (h === d.id ? null : h))}
                  className={cn(
                    "relative grid content-start overflow-hidden rounded-xl border bg-card transition",
                    why ? "cursor-not-allowed" : "cursor-pointer hover:shadow-md",
                    learned && "border-emerald-500/80 bg-emerald-500/5 ring-1 ring-emerald-500/50",
                    on && "ring-2 ring-primary",
                  )}
                >
                  <input
                    type="radio"
                    name="dataset"
                    value={d.id}
                    checked={on}
                    disabled={Boolean(why)}
                    onChange={() => onChange(d.id)}
                    className="sr-only"
                  />
                  <div className={cn("relative", why && "opacity-40 grayscale")}>
                    <StageCover id={d.id} camera={coverCamera(d.cameras)} playing={hover === d.id && !why} />
                    <span className="absolute top-2 left-2 rounded-md bg-black/60 px-1.5 py-0.5 text-[11px] font-medium text-white">
                      {n > 0 ? `Đã train ${n} lượt` : "Chưa train"}
                    </span>
                    {on ? (
                      <span className="absolute top-2 right-2 grid size-6 place-items-center rounded-full bg-primary text-primary-foreground">
                        <Check className="size-4" aria-hidden />
                      </span>
                    ) : null}
                  </div>
                  {why ? (
                    <span className="absolute inset-x-0 top-0 grid aspect-video place-items-center p-3 text-center">
                      <span className="inline-flex items-center gap-1.5 rounded-md bg-background/90 px-2 py-1 text-xs font-medium">
                        <Lock className="size-3.5 shrink-0" aria-hidden />
                        {why}
                      </span>
                    </span>
                  ) : null}
                  <span className="grid gap-1 px-3 py-2.5">
                    <span className="truncate text-sm font-semibold" title={d.id}>
                      {stageName(d.id, ids)}
                    </span>
                    <span className="flex flex-wrap gap-x-3 gap-y-1 text-xs text-muted-foreground tabular-nums">
                      <Stat icon={Film} title="Số episode">
                        {d.episodes ?? "?"} ep
                      </Stat>
                      {time ? (
                        <Stat icon={Timer} title="Thời lượng dữ liệu">
                          {time}
                        </Stat>
                      ) : null}
                      {d.n_tasks ? (
                        <Stat icon={MessageSquareText} title="Số câu lệnh khác nhau">
                          {d.n_tasks}
                        </Stat>
                      ) : null}
                      {d.randomize ? <span title="Domain randomization">DR</span> : null}
                      {learned ? <span className="font-medium text-emerald-500">· Đã học</span> : null}
                    </span>
                  </span>
                </label>
              );
            })}
            {openKey && openKey !== NONE ? (
              <div
                className={cn(
                  "grid place-items-center rounded-xl border border-dashed p-4 text-center",
                  stages.length ? "min-h-40" : "min-h-56 sm:col-span-2 xl:col-span-3",
                )}
              >
                <span className="grid justify-items-center gap-3">
                  <span className="text-sm text-muted-foreground">
                    {stages.length ? "Thêm dataset cho tác vụ này" : "Tác vụ này chưa có dataset nào"}
                  </span>
                  <NewStageActions
                    task={openKey}
                    canGenerate={Boolean(tasks[openKey]?.can_generate)}
                    demo={demo}
                    onCreate={onCreate}
                  />
                </span>
              </div>
            ) : null}
          </div>
          )}

          {/* Dải chi tiết của dataset đang chọn */}
          {chosen ? (
            <div className="grid gap-0.5 rounded-lg bg-muted/40 px-3 py-2 text-sm">
              <span>
                {chosenVal ? (
                  <>
                    {chosen.episodes ?? "?"} episode train + {chosenVal.episodes ?? "?"} validation ({chosenVal.id})
                  </>
                ) : held ? (
                  <>
                    {(chosen.episodes ?? 0) - held} episode train + {held} giữ lại làm validation ({HOLDOUT * 100}%)
                  </>
                ) : (
                  `${chosen.episodes ?? "?"} episode train · quá ít episode để giữ lại làm validation`
                )}
                {onValidationChange ? (
                  <>
                    {" · "}
                    <button
                      type="button"
                      onClick={() => setTab(tab === "train" ? "val" : "train")}
                      className="text-xs text-primary underline hover:opacity-80"
                    >
                      {tab === "train" ? "Đổi bộ validation" : "Quay lại chọn bộ train"}
                    </button>
                  </>
                ) : null}
              </span>
              <span className="truncate font-mono text-[11.5px] text-muted-foreground" title={chosen.id}>
                {chosen.id}
                {chosen.randomize ? " · domain randomization" : ""}
                {size(chosen.size_bytes) ? ` · ${size(chosen.size_bytes)}` : ""}
                {chosen.fps ? ` · ${chosen.fps} fps` : ""}
                {chosen.cameras?.length ? ` · camera ${chosen.cameras.join(", ")}` : ""}
              </span>
              {scoredTypes(chosen, modelType).map((t) => {
                const b = chosen.best_validation![t];
                return (
                  <span key={t} className="text-xs text-muted-foreground">
                    {modelLabel(t)} tốt nhất đến giờ: <span className="font-mono">{b.run}</span> bước {b.checkpoint ?? "?"},
                    val loss {b.val_loss.toFixed(3)} (chấm trên{" "}
                    {b.holdout ? `${Math.round(b.holdout * 100)}% giữ lại` : b.validation})
                  </span>
                );
              })}
            </div>
          ) : null}
        </div>
      </div>
    </div>
  );
}
