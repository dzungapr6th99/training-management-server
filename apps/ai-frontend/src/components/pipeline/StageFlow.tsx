import { Check, Cpu, FileCheck2, Flag, Loader2, Minus, Package, Shuffle, TriangleAlert, UserCheck, X } from "lucide-react";
import { type ReactNode } from "react";

import { cn } from "@/lib/utils";

/**
 * Hình "5 nút nối nhau" của Pipeline (Static → Noise Dev → Jetson → Final → Duyệt), dùng ở ba chỗ cùng một quy tắc:
 * sơ đồ luồng đầu trang (`StageFlow`), đường tiến trình mỗi lượt (`StageTrack`), thanh bước có số trong chi tiết lượt
 * (`StageStepper`). Đoạn đã qua: liền (xanh nếu bước sau đạt, đỏ nếu rớt); chưa tới: nét đứt; bước sau đang chạy: chấm
 * sáng chạy dọc đoạn nối. Chấm chỉ chạy ở việc đang chạy thật (sơ đồ đầu trang là phần giải thích nên chạy liên tục);
 * giảm chuyển động thì chấm ẩn, đường nối vẫn còn (`globals.css`, khối `.pf-*`).
 */

export type StageTone = "neutral" | "pass" | "fail" | "warn" | "info";
export type StageItem = { tone: StageTone; label: string; running?: boolean };

export const STAGE_NAMES = ["Static", "Noise Dev", "Jetson", "Final", "Duyệt"] as const;
export const STAGE_TITLES = ["Static Check", "Noise Dev", "Jetson", "Final Test", "Duyệt"] as const;
const STAGE_ICONS = [FileCheck2, Shuffle, Cpu, Flag, UserCheck] as const;

const TONE: Record<StageTone, string> = {
  pass: "bg-success-soft text-success",
  fail: "bg-danger-soft text-danger",
  warn: "bg-warning-soft text-warning",
  info: "bg-info-soft text-info",
  neutral: "bg-muted text-muted-foreground",
};

type Segment = "done" | "fail" | "run" | "todo";

/** Đoạn nối từ bước i sang bước i + 1. */
function segment(items: StageItem[], i: number): Segment {
  const a = items[i];
  const b = items[i + 1];
  if (b.running) return "run";
  if (a.tone === "fail" || b.tone === "neutral") return "todo";
  return b.tone === "fail" ? "fail" : "done";
}

const SEG_CLASS: Record<Segment, string> = {
  done: "border-success",
  fail: "border-danger",
  run: "border-info",
  todo: "border-dashed border-muted-foreground/40",
};

/** Hai chấm sáng chạy dọc một đoạn nối ngang (đoạn là khối `relative`). */
function Stream() {
  return (
    <span className="pf-stream" aria-hidden>
      <i />
      <i />
    </span>
  );
}

function NodeGlyph({ item }: { item: StageItem }) {
  if (item.running) return <Loader2 className="size-3.5 animate-spin motion-reduce:animate-none" aria-hidden />;
  const Icon = item.tone === "pass" ? Check : item.tone === "fail" ? X : item.tone === "warn" ? TriangleAlert : Minus;
  return <Icon className="size-3.5" aria-hidden />;
}

/** Đường 5 nút trên một dòng lượt đánh giá. Nhãn tên bước nằm ở hàng tiêu đề của danh sách, không lặp ở từng dòng. */
export function StageTrack({ items, names = false }: { items: StageItem[]; names?: boolean }) {
  return (
    <ol className="relative m-0 grid list-none grid-cols-[repeat(5,minmax(0,1fr))] p-0" aria-label="Tiến trình 5 bước">
      {items.map((it, i) => (
        <li key={STAGE_NAMES[i]} className="relative grid justify-items-center gap-1.5 text-center">
          {i < items.length - 1 ? (
            <span
              className={cn("absolute top-[13px] left-1/2 h-0 w-full border-t-2", SEG_CLASS[segment(items, i)])}
              aria-hidden
            >
              {segment(items, i) === "run" ? <Stream /> : null}
            </span>
          ) : null}
          <span
            className={cn(
              "relative z-10 grid size-7 place-items-center rounded-full ring-2 ring-card",
              TONE[it.running ? "info" : it.tone],
              it.running && "pf-pulse",
            )}
          >
            <NodeGlyph item={it} />
          </span>
          {names ? <span className="text-xs text-muted-foreground max-sm:hidden">{STAGE_NAMES[i]}</span> : null}
          <span
            className={cn(
              "max-w-full text-xs font-medium tabular-nums [overflow-wrap:anywhere] sm:whitespace-nowrap",
              it.tone === "neutral" && !it.running && "text-muted-foreground",
            )}
          >
            <span className="sr-only">{STAGE_NAMES[i]}: </span>
            {it.label}
          </span>
        </li>
      ))}
    </ol>
  );
}

/** Thanh bước có số 01–05 trong chi tiết một lượt; bấm số để xem kết quả bước đó. */
export function StageStepper<K extends string>({
  items,
  keys,
  active,
  onSelect,
}: {
  items: (StageItem & { sub?: ReactNode })[];
  keys: readonly K[];
  active: K;
  onSelect: (key: K) => void;
}) {
  return (
    <div className="grid gap-2">
      <ol className="relative m-0 grid list-none grid-cols-[repeat(5,minmax(0,1fr))] gap-1 p-0" role="tablist">
        {items.map((it, i) => {
          const on = keys[i] === active;
          const seg = i < items.length - 1 ? segment(items, i) : null;
          return (
            <li key={keys[i]} className="relative">
              {seg ? (
                <span className={cn("absolute top-[22px] left-1/2 h-0 w-full border-t-2", SEG_CLASS[seg])} aria-hidden>
                  {seg === "done" || seg === "run" ? <Stream /> : null}
                </span>
              ) : null}
              <button
                type="button"
                role="tab"
                aria-selected={on}
                onClick={() => onSelect(keys[i])}
                className="group relative grid w-full justify-items-center gap-1.5 rounded-xl px-1 py-0.5 text-center"
              >
                <span
                  className={cn(
                    "relative z-10 grid size-11 place-items-center rounded-xl font-mono text-sm font-semibold ring-4 ring-background transition-colors",
                    on ? "bg-foreground text-background" : cn(TONE[it.running ? "info" : it.tone], "group-hover:brightness-95"),
                    it.running && !on && "pf-pulse",
                  )}
                >
                  {`0${i + 1}`}
                </span>
                <span
                  className={cn(
                    "text-sm text-foreground max-sm:hidden",
                    on ? "font-semibold underline decoration-2 underline-offset-4" : "font-medium",
                  )}
                >
                  {STAGE_TITLES[i]}
                </span>
                <span
                  className={cn(
                    "inline-flex h-6 max-w-full items-center truncate rounded-full px-2 text-xs font-medium max-sm:hidden",
                    TONE[it.tone],
                  )}
                >
                  {it.label}
                </span>
              </button>
            </li>
          );
        })}
      </ol>
      {/* Màn hẹp: nhãn dưới từng số bị cắt, nên chỉ ghi bước đang chọn kèm trạng thái đầy đủ. */}
      {(() => {
        const i = keys.indexOf(active);
        const it = items[i];
        return it ? (
          <p className="m-0 flex items-center justify-center gap-2 text-sm sm:hidden">
            <span className="font-medium">{`0${i + 1} · ${STAGE_TITLES[i]}`}</span>
            <span className={cn("inline-flex h-6 items-center rounded-full px-2 text-xs font-medium", TONE[it.tone])}>
              {it.label}
            </span>
          </p>
        ) : null;
      })()}
    </div>
  );
}

/**
 * Sơ đồ luồng đầu trang Pipeline: Checkpoint → 5 bước → Lên robot thật / Huấn luyện lại, chấm sáng chạy dọc đường nối
 * (phần giải thích, chạy liên tục). Màn hẹp: danh sách dọc các bước.
 */
export function StageFlow() {
  const X = [65, 215, 365, 515, 665, 815];
  const W = 110;
  const Y = 100;
  const nodes = [{ label: "Checkpoint", Icon: Package }, ...STAGE_NAMES.map((label, i) => ({ label, Icon: STAGE_ICONS[i] }))];
  const segs = X.slice(0, -1).map((x, i) => `M ${x + W / 2} ${Y} L ${X[i + 1] - W / 2} ${Y}`);
  const outs = [`M ${815 + W / 2} ${Y} C 905 ${Y}, 895 55, 935 55`, `M ${815 + W / 2} ${Y} C 905 ${Y}, 895 145, 935 145`];
  const pct = (v: number, t: number) => `${(v / t) * 100}%`;
  return (
    <>
      <div className="relative hidden aspect-[1100/200] w-full md:block" aria-hidden>
        <svg viewBox="0 0 1100 200" className="absolute inset-0 h-full w-full">
          {[...segs, ...outs].map((d) => (
            <path key={d} d={d} className="pf-line" />
          ))}
          {[...segs, ...outs].flatMap((d) =>
            [0, 1].map((k) => (
              <circle key={`${d}-${k}`} r="3.5" className="pf-dot">
                <animateMotion dur="1.6s" repeatCount="indefinite" begin={`${-k * 0.8}s`} path={d} />
              </circle>
            )),
          )}
        </svg>
        {nodes.map(({ label, Icon }, i) => (
          <div
            key={label}
            className={cn(
              "absolute grid -translate-x-1/2 -translate-y-1/2 place-items-center gap-1 rounded-2xl px-2 py-2.5 text-center shadow-[0_10px_24px_-16px_rgb(11_20_36/0.5)]",
              i === 0 ? "bg-foreground text-background" : "bg-card text-foreground ring-1 ring-border",
            )}
            style={{ left: pct(X[i], 1100), top: pct(Y, 200), width: pct(W, 1100) }}
          >
            <Icon className="size-4" />
            <span className="text-[13px] leading-tight font-medium">{label}</span>
          </div>
        ))}
        {[
          { y: 55, label: "Lên robot thật", cls: "bg-success-soft text-success" },
          { y: 145, label: "Huấn luyện lại", cls: "bg-danger-soft text-danger" },
        ].map((o) => (
          <div
            key={o.label}
            className={cn("absolute -translate-y-1/2 rounded-full px-4 py-2 text-sm font-medium whitespace-nowrap", o.cls)}
            style={{ left: pct(938, 1100), top: pct(o.y, 200) }}
          >
            {o.label}
          </div>
        ))}
      </div>
      <ol className="m-0 grid list-none p-0 md:hidden" aria-label="Các bước của Pipeline">
        {nodes.map(({ label, Icon }, i) => (
          <li key={label} className="relative flex items-center gap-3 py-1.5 pl-1">
            {i < nodes.length - 1 ? <span className="absolute top-8 bottom-[-6px] left-[19px] w-0.5 bg-border" aria-hidden /> : null}
            <span
              className={cn(
                "relative grid size-9 shrink-0 place-items-center rounded-full",
                i === 0 ? "bg-foreground text-background" : "bg-card ring-1 ring-border",
              )}
            >
              <Icon className="size-4" aria-hidden />
            </span>
            <span className="text-sm font-medium">{label}</span>
          </li>
        ))}
      </ol>
    </>
  );
}
