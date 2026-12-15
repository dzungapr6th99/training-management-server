import { Check, Clock, Loader, LoaderCircle, Minus, TriangleAlert, X } from "lucide-react";
import Link from "next/link";

import { Tag } from "@/components/app";
import type { Progress, StepInfo, StepState } from "@/lib/evalProgress";
import { STEP_LABEL } from "@/lib/evalProgress";
import { modelHref } from "@/lib/format";
import { reviewHref } from "@/lib/review";
import { cn } from "@/lib/utils";

/**
 * Chuỗi kiểm tra vẽ thành 5 nút nối nhau cho mỗi checkpoint. Dữ liệu lấy nguyên từ
 * `lib/evalProgress` (chung với màn Lượt đánh giá và Model), ở đây chỉ đổi cách hiện.
 */

export type Bucket = "decide" | "blocked" | "running" | "next" | "done";

export const BUCKET: Record<Bucket, { label: string; order: number }> = {
  decide: { label: "Chờ quyết định", order: 0 },
  blocked: { label: "Bị chặn", order: 1 },
  running: { label: "Đang chạy", order: 2 },
  next: { label: "Chưa chạy hết", order: 3 },
  done: { label: "Đã quyết định", order: 4 },
};

export function bucketOf(p: Progress): Bucket {
  const c = p.current;
  if (!c) return "done";
  if (c.state === "running" || c.state === "queued") return "running";
  // Kiểm tra tĩnh chưa kiểm đủ cũng chặn Đồng ý thẳng (backend), nên xếp cùng "Bị chặn".
  if (c.state === "fail" || c.state === "incomplete") return "blocked";
  if (c.key === "review") return "decide";
  return "next";
}

const REACHED: StepState[] = ["done", "warn", "skip"];

/** Màu chữ của câu kết luận theo tone backend chọn: không đạt đỏ, chưa kiểm đủ / cảnh báo vàng, chờ duyệt tím. */
export function headlineClass(p: Progress): string {
  return p.headlineTone === "fail"
    ? "text-danger"
    : p.headlineTone === "warn"
      ? "text-warning"
      : p.headlineTone === "review"
        ? "text-review"
        : "";
}

const NODE: Record<StepState, string> = {
  done: "bg-success-soft text-success ring-success/35",
  warn: "bg-warning-soft text-warning ring-warning/40",
  fail: "bg-danger text-background ring-danger",
  // Cùng hình với bước "Chưa kiểm đủ" của thanh tiến trình (PipelineStepper) để hai thanh nói một kiểu.
  incomplete: "bg-card text-info ring-info/60",
  running: "bg-info-soft text-info ring-info/40",
  queued: "bg-info-soft text-info ring-info/30",
  skip: "bg-muted text-muted-foreground ring-border",
  todo: "bg-background text-muted-foreground ring-border",
};

const STATE_WORD: Record<StepState, string> = {
  done: "xong",
  warn: "xong, có cảnh báo",
  fail: "không đạt",
  incomplete: "chưa kiểm đủ",
  running: "đang chạy",
  queued: "đang chờ",
  skip: "không áp dụng",
  todo: "chưa chạy",
};

function NodeIcon({ state }: { state: StepState }) {
  const cls = "size-3.5";
  switch (state) {
    case "done":
      return <Check className={cn(cls, "chain-check")} strokeWidth={2.75} />;
    case "warn":
      return <TriangleAlert className={cls} strokeWidth={2.25} />;
    case "fail":
      return <X className={cls} strokeWidth={3} />;
    case "incomplete":
      return <Loader className={cls} strokeWidth={2.5} />;
    case "running":
      return <LoaderCircle className={cn(cls, "animate-spin motion-reduce:animate-none")} strokeWidth={2.5} />;
    case "queued":
      return <Clock className={cls} strokeWidth={2.5} />;
    case "skip":
      return <Minus className={cls} strokeWidth={2.5} />;
    default:
      return <span className="size-1.5 rounded-full bg-muted-foreground/50" />;
  }
}

function Node({ step, isCurrent }: { step: StepInfo; isCurrent: boolean }) {
  return (
    <span
      className={cn(
        "relative z-10 grid size-6 shrink-0 place-items-center rounded-full ring-1 ring-inset",
        NODE[step.state],
        isCurrent && step.state !== "fail" ? "outline-2 outline-offset-2 outline-foreground/50" : "",
      )}
    >
      <NodeIcon state={step.state} />
    </span>
  );
}

/**
 * Đoạn nối giữa hai nút: liền màu khi bước trước đã qua, nhạt khi chưa tới. `flow`: bước ở phía sau đang chạy, nên
 * có một chấm chạy dọc đoạn nối (CSS `.flow-dot`, tắt khi giảm chuyển động).
 */
function Connector({ on, hidden, flow }: { on: boolean; hidden?: boolean; flow?: boolean }) {
  return (
    <span
      aria-hidden
      className={cn("flow-track h-0.5 flex-1", hidden ? "invisible" : on ? "bg-success/60" : "bg-border")}
    >
      {flow && !hidden ? <span className="flow-dot" /> : null}
    </span>
  );
}

function stepTitle(s: StepInfo): string {
  const word = s.key === "review" && s.state === "todo" ? "chưa quyết định" : STATE_WORD[s.state];
  return `${s.label}: ${s.text}${s.title ? ` (${s.title})` : ""} · ${word}`;
}

/** Ô một bước trong bảng (màn rộng): nút + đoạn nối hai bên + kết quả ngắn bên dưới. */
export function StepCell({ progress, index }: { progress: Progress; index: number }) {
  const step = progress.steps[index];
  const last = progress.steps.length - 1;
  const isCurrent = progress.current === step;
  const prevReached = index > 0 && REACHED.includes(progress.steps[index - 1].state);
  const reached = REACHED.includes(step.state);
  return (
    <div className="grid gap-1.5">
      <div className="flex items-center" aria-hidden>
        <Connector on={prevReached} hidden={index === 0} flow={step.state === "running"} />
        <Node step={step} isCurrent={isCurrent} />
        <Connector on={reached} hidden={index === last} />
      </div>
      <Link
        href={step.href}
        title={stepTitle(step)}
        className={cn(
          "mx-auto line-clamp-2 max-w-[15ch] text-center text-xs leading-snug tabular-nums hover:underline",
          isCurrent || step.state === "fail" ? "font-medium text-foreground" : "text-muted-foreground",
        )}
      >
        <span className="sr-only">{step.label}: </span>
        {step.text}
      </Link>
    </div>
  );
}

/** Hành động ngắn cho nút của một dòng (bảng Tổng quan): cùng đích với `NextAction`, chữ ngắn hơn. */
export function actionFor(progress: Progress, bucket: Bucket): { href: string; label: string } {
  const c = progress.current;
  if (!c) return { href: reviewHref(progress.model), label: "Xem quyết định" };
  if (bucket === "decide") return { href: c.href, label: "Mở để duyệt" };
  if (bucket === "running") return { href: c.href, label: "Xem job" };
  if (bucket === "blocked" && c.key === "static")
    return {
      href: `${reviewHref(progress.model)}#gate1`,
      label: c.state === "incomplete" ? "Xem kiểm tra còn thiếu" : "Xem lỗi kiểm tra tĩnh",
    };
  if (bucket === "blocked") return { href: c.href, label: `Xem ${c.label.toLowerCase()}` };
  return { href: c.href, label: `Chạy ${c.label.toLowerCase()}` };
}

/** Câu "việc tiếp theo" của một dòng: nói cái gì chặn, hoặc mở đúng chỗ cần làm. */
export function NextAction({ progress, bucket }: { progress: Progress; bucket: Bucket }) {
  const c = progress.current;
  const cls = "text-xs font-medium text-primary hover:underline";
  if (!c) {
    return (
      <Link href={reviewHref(progress.model)} className={cls}>
        Xem quyết định
      </Link>
    );
  }
  // Kiểm tra tĩnh bị chặn: mở thẳng danh sách kiểm tra trên trang duyệt (anchor #gate1).
  const href = bucket === "blocked" && c.key === "static" ? `${reviewHref(progress.model)}#gate1` : c.href;
  const text =
    bucket === "blocked"
      ? `Xem ${c.label.toLowerCase()}: ${c.text}`
      : bucket === "decide"
        ? "Mở để duyệt"
        : bucket === "running"
          ? "Xem job"
          : `Cần chạy ${c.label.toLowerCase()}`;
  return (
    <Link href={href} className={cls}>
      {text}
    </Link>
  );
}

/** Thẻ một checkpoint cho màn hẹp: chuỗi 5 nút có nhãn bước ngắn, kết luận và việc tiếp theo. */
export function ChainCard({
  model,
  sub,
  progress,
  changed = false,
}: {
  model: string;
  sub?: string | null;
  progress: Progress;
  /** Đổi trạng thái kể từ lần xem trước: sáng lên một lần, có nhãn "vừa đổi". */
  changed?: boolean;
}) {
  const bucket = bucketOf(progress);
  const last = progress.steps.length - 1;
  return (
    <li className={cn("rounded-xl border bg-card p-4 shadow-xs", changed && "row-changed")}>
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="min-w-0">
          <Link href={modelHref(model)} className="mono font-medium break-all">
            {model}
          </Link>
          {sub ? <div className="muted-inline">{sub}</div> : null}
          {changed ? (
            <span className="changed-tag mt-1 inline-block rounded-full bg-info-soft px-1.5 py-px text-[11px] font-medium text-info">
              vừa đổi
            </span>
          ) : null}
        </div>
        <Tag tone={progress.headlineTone}>{progress.headline}</Tag>
      </div>
      <ol className="mt-4 grid grid-cols-5" aria-label="Chuỗi kiểm tra">
        {progress.steps.map((s, i) => (
          <li key={s.key} title={stepTitle(s)}>
            <Link href={s.href} className="grid content-start justify-items-center gap-1 hover:no-underline">
              <span className="flex w-full items-center" aria-hidden>
                <Connector
                  on={i > 0 && REACHED.includes(progress.steps[i - 1].state)}
                  hidden={i === 0}
                  flow={s.state === "running"}
                />
                <Node step={s} isCurrent={progress.current === s} />
                <Connector on={REACHED.includes(s.state)} hidden={i === last} />
              </span>
              <span
                aria-hidden
                className={cn(
                  "text-center text-[11px] leading-tight",
                  progress.current === s ? "font-medium text-foreground" : "text-muted-foreground",
                )}
              >
                {STEP_LABEL[s.key]}
              </span>
              <span className="sr-only">{stepTitle(s)}</span>
            </Link>
          </li>
        ))}
      </ol>
      <div className="mt-3 border-t pt-3">
        <NextAction progress={progress} bucket={bucket} />
      </div>
    </li>
  );
}

/** Dải chuỗi thu gọn (5 nút nhỏ, không chữ) cho các bảng dày; chữ của từng bước nằm trong nhãn cho trình đọc màn hình. */
export function MiniChain({ progress }: { progress: Progress }) {
  const last = progress.steps.length - 1;
  return (
    <ol className="flex w-36 items-center" aria-label="Chuỗi kiểm tra">
      {progress.steps.map((s, i) => (
        <li key={s.key} className={cn("flex items-center", i < last ? "flex-1" : "")} title={stepTitle(s)}>
          <Link href={s.href} className="hover:no-underline">
            <MiniNode state={s.state} isCurrent={progress.current === s} />
            <span className="sr-only">{stepTitle(s)}</span>
          </Link>
          {i < last ? (
            <span
              aria-hidden
              className={cn("flow-track mx-0.5 h-0.5 flex-1", REACHED.includes(s.state) ? "bg-success/60" : "bg-border")}
            >
              {progress.steps[i + 1].state === "running" ? <span className="flow-dot" /> : null}
            </span>
          ) : null}
        </li>
      ))}
    </ol>
  );
}

function MiniNode({ state, isCurrent }: { state: StepState; isCurrent: boolean }) {
  return (
    <span
      className={cn(
        "grid size-4 place-items-center rounded-full ring-1 ring-inset [&_svg]:size-2.5",
        NODE[state],
        isCurrent && state !== "fail" ? "outline-2 outline-offset-1 outline-foreground/50" : "",
      )}
    >
      <NodeIcon state={state} />
    </span>
  );
}

/** Chú giải trạng thái của dải chuỗi (trang Hướng dẫn). */
export function ChainLegend() {
  const states: StepState[] = ["done", "warn", "incomplete", "fail", "running", "queued", "todo"];
  return (
    <ul className="grid gap-2 sm:grid-cols-2">
      {states.map((s) => (
        <li key={s} className="flex items-center gap-3 text-sm">
          <span
            className={cn("grid size-6 shrink-0 place-items-center rounded-full ring-1 ring-inset", NODE[s])}
            aria-hidden
          >
            <NodeIcon state={s} />
          </span>
          <span className="first-letter:uppercase">{STATE_WORD[s]}</span>
        </li>
      ))}
    </ul>
  );
}
