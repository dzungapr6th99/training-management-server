"use client";

import { ChevronRight, Film, RotateCw, Shuffle } from "lucide-react";
import { Fragment, type ReactNode, useState } from "react";

import { Notice, Tag, type TagTone } from "@/components/app";
import {
  BaselineCompare,
  type BaselineRes,
  baselineTotals,
  Delta,
  useBaselineCompare,
} from "@/components/improve/ImproveDialogs";
import { type Schema } from "@/lib/api/client";
import { fcName, suiteName } from "@/lib/shelfSuites";
import { cn } from "@/lib/utils";

import { MediaPanel } from "./MediaPanel";
import { OutOfRangeTable } from "./OutOfRangeTable";
import { PoseStressTable } from "./PoseStressTable";
import { FUNNEL_LABEL } from "./ProgressFunnel";

type Result = Schema<"ShelfLocalResult">;
type Suite = Result["suites"][number];

/**
 * Báo cáo Noise Check (Dev) theo thứ tự câu hỏi của người duyệt (phương án A, 12/12): ① đạt chưa và hơn hai mốc BT không,
 * ② policy rơi ở khâu nào, ③ kịch bản nào dưới ngưỡng và vì lỗi gì, ④ chi phí chạy, ⑤ phần đào sâu thu gọn. Ô chưa đo
 * thì không hiện. Mọi số do backend tính.
 */
export function NoiseReport({
  data,
  version,
  model,
  thr,
  outcome,
  baseline,
  split = "dev",
  refBars = [],
}: {
  data: Result;
  version: string;
  model: string;
  thr: number;
  outcome: { tone: TagTone; label: string } | null;
  baseline?: BaselineRes | null;
  /** "test" = Final Test trên phần giữ riêng: video lấy split test, vùng ngoài khoảng là vùng giữ lại. */
  split?: "dev" | "test";
  /** Thanh so thêm ở dòng đầu, vd. kết quả Đánh giá kịch bản (dev) khi xem Final Test. */
  refBars?: { label: string; k: number; n: number }[];
}) {
  const own = useBaselineCompare(version, model, thr, baseline === undefined);
  const bt = baseline === undefined ? own : baseline;
  const oldScoring = (data.excluded_runs ?? []).filter((r) => r.reason === "khác phiên bản chấm");
  return (
    <div className="grid grid-cols-[minmax(0,1fr)] gap-4">
      {oldScoring.length ? (
        <Notice tone="warn">
          {oldScoring.length} lượt chấm theo luật cũ chưa được gộp. Chấm lại (không cần chạy sim) để gộp.
        </Notice>
      ) : null}
      <Headline data={data} thr={thr} outcome={outcome} baseline={bt} version={version} model={model} refBars={refBars} me={split === "test" ? "Final Test" : "Checkpoint"} />
      <Funnel data={data} />
      <SuiteTable data={data} thr={thr} />
      <CostRow m={data.metrics} />
      <div className="grid gap-2">
        <MoreRow icon={<Film />} title="Video lượt thử">
          <MediaPanel version={version} model={model} split={split} embedded />
        </MoreRow>
        <MoreRow icon={<Shuffle />} title={split === "test" ? "Vùng giữ lại (0–10 / 90–100)" : "Ngoài khoảng huấn luyện"} empty={!(data.out_suites ?? []).length}>
          <OutOfRangeTable data={data} title="" note="" bare />
        </MoreRow>
        <MoreRow icon={<RotateCw />} title="Tư thế vật nghiêng" empty={!(data.pose_suites ?? []).length}>
          <PoseStressTable data={data} note="" bare />
        </MoreRow>
      </div>
    </div>
  );
}

const pct = (k: number, n: number) => (n ? `${Math.round((k / n) * 100)}%` : "—");

/** Vạch ngưỡng dọc trên một thanh 0–100%. */
function ThresholdMark({ thr }: { thr: number }) {
  return <div className="absolute -inset-y-1 w-px bg-foreground/60" style={{ left: `${thr * 100}%` }} aria-hidden />;
}

function Headline({
  data,
  thr,
  outcome,
  baseline,
  version,
  model,
  refBars,
  me,
}: {
  data: Result;
  thr: number;
  outcome: { tone: TagTone; label: string } | null;
  baseline: BaselineRes | null;
  version: string;
  model: string;
  refBars: { label: string; k: number; n: number }[];
  me: string;
}) {
  const [detail, setDetail] = useState(false);
  const used = data.suites.filter((s) => s.n > 0);
  const passed = used.filter((s) => s.state === "strong").length;
  const h = data.handover?.n
    ? data.handover
    : { k: data.metrics?.overall_k ?? 0, n: data.metrics?.overall_n ?? 0, lo: data.metrics?.overall_lo, hi: data.metrics?.overall_hi };
  const bt = baselineTotals(baseline);
  const bars = [
    { label: me, k: h.k, n: h.n, me: true },
    ...refBars.map((b) => ({ ...b, me: false })),
    ...bt.map((b) => ({ ...b, me: false })),
  ];
  return (
    <section className="rounded-xl border p-4">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
        {outcome ? <Tag tone={outcome.tone}>{outcome.label}</Tag> : null}
        <span className="text-xs text-muted-foreground">
          {passed}/{used.length} kịch bản Đạt · cần ≥ {Math.round(thr * 100)}% ở mọi kịch bản
        </span>
        {bt.length ? (
          <button
            type="button"
            onClick={() => setDetail((o) => !o)}
            aria-expanded={detail}
            className="ml-auto inline-flex items-center gap-1 text-xs font-medium text-primary"
          >
            So theo kịch bản
            <ChevronRight className={cn("size-3.5 transition-transform", detail && "rotate-90")} aria-hidden />
          </button>
        ) : null}
      </div>
      <div className="@container mt-3">
        <div className="grid grid-cols-1 items-end gap-4 @md:grid-cols-[auto_minmax(0,1fr)]">
          <div>
            <div className="text-xs text-muted-foreground">{data.handover?.n ? "Bàn giao thành công" : "Thành công"}</div>
            <div className="flex items-baseline gap-2 whitespace-nowrap">
              <span className="text-3xl font-semibold tabular-nums">{pct(h.k, h.n)}</span>
              <span className="font-mono text-xs text-muted-foreground tabular-nums">
                {h.k}/{h.n}
                {h.lo != null && h.hi != null ? ` · ${Math.round(h.lo * 100)}–${Math.round(h.hi * 100)}%` : ""}
              </span>
            </div>
          </div>
          {bars.length > 1 ? (
            <div className="grid grid-cols-[minmax(0,1fr)_36px_44px] items-center gap-x-2 gap-y-1 text-xs @sm:grid-cols-[auto_minmax(0,1fr)_36px_44px] @sm:gap-y-1.5">
              {bars.map((b) => (
                <Fragment key={b.label}>
                  <span className={cn("col-span-3 whitespace-nowrap @sm:col-span-1", b.me ? "font-medium" : "text-muted-foreground")}>
                    {b.label}
                  </span>
                  <div className="relative h-2 rounded-full bg-muted">
                    <div
                      className={cn("absolute inset-y-0 left-0 rounded-full", b.me ? "bg-primary" : "bg-muted-foreground/40")}
                      style={{ width: `${b.n ? (b.k / b.n) * 100 : 0}%` }}
                    />
                    <ThresholdMark thr={thr} />
                  </div>
                  <span className="text-right font-mono tabular-nums">{pct(b.k, b.n)}</span>
                  <span className="text-right">
                    {b.me || !b.n || !h.n ? null : <Delta d={Math.round((h.k / h.n - b.k / b.n) * 100)} />}
                  </span>
                </Fragment>
              ))}
            </div>
          ) : null}
        </div>
      </div>
      {detail ? (
        <div className="mt-4 border-t pt-3">
          <BaselineCompare version={version} model={model} threshold={thr} data={baseline} />
        </div>
      ) : null}
    </section>
  );
}

/** Phễu 5 khâu: cột cao theo số lượt còn lại, khâu có lượt rơi tô đỏ kèm "−x". */
function Funnel({ data }: { data: Result }) {
  const steps = data.funnel?.length
    ? data.funnel.map((s) => ({ key: s.key, label: FUNNEL_LABEL[s.key], k: s.k, n: s.n }))
    : (data.progress?.steps ?? []);
  const shown = steps.filter((s) => s.n > 0);
  if (!shown.length) return null;
  const total = shown[0].n;
  const rows = shown.map((s, i) => ({ ...s, drop: (i ? shown[i - 1].k : total) - s.k }));
  const worst = rows.reduce<(typeof rows)[number] | null>((w, r) => (r.drop > 0 && (!w || r.drop > w.drop) ? r : w), null);
  return (
    <section className="rounded-xl border p-4">
      <h3 className="mb-3 text-sm font-semibold">Rơi ở khâu nào</h3>
      <div className="@container">
        {/* Rộng: chuỗi mũi tên ngang; hẹp: danh sách dọc */}
        <ol className="m-0 hidden list-none gap-0 p-0 @lg:flex">
          {rows.map((s, i) => (
            <li key={s.key} className="relative min-w-0 flex-1" style={{ marginLeft: i ? -6 : 0 }}>
              <svg viewBox="0 0 100 100" preserveAspectRatio="none" className="absolute inset-0 size-full" aria-hidden>
                <polygon
                  points={i ? "0,0 90,0 100,50 90,100 0,100 8,50" : "0,0 90,0 100,50 90,100 0,100"}
                  className={s.drop > 0 ? "fill-danger-soft stroke-danger" : "fill-muted stroke-border"}
                  strokeWidth={1.5}
                  vectorEffect="non-scaling-stroke"
                  strokeLinejoin="round"
                />
              </svg>
              <div className={cn("relative grid h-14 content-center py-1 pr-4", i ? "pl-5" : "pl-3")}>
                <span
                  className={cn("truncate text-xs", s.drop > 0 ? "font-medium text-danger" : "text-muted-foreground")}
                  title={s.label}
                >
                  {s.label}
                </span>
                <span className="font-mono text-sm tabular-nums">
                  {s.k}
                  <span className="text-xs text-muted-foreground">/{total}</span>
                </span>
              </div>
            </li>
          ))}
        </ol>
        <ol className="m-0 grid list-none gap-1 p-0 @lg:hidden">
          {rows.map((s, i) => (
            <li key={s.key} className="grid grid-cols-[16px_minmax(0,1fr)_auto] items-center gap-2">
              <svg viewBox="0 0 16 16" className={cn("size-4", s.drop > 0 ? "text-danger" : "text-muted-foreground")} aria-hidden>
                {i ? <path d="M8 1v11M4 8l4 4 4-4" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" /> : <circle cx="8" cy="8" r="3" fill="currentColor" />}
              </svg>
              <span className={cn("truncate text-xs", s.drop > 0 ? "font-medium text-danger" : "text-muted-foreground")}>{s.label}</span>
              <span className="font-mono text-xs whitespace-nowrap tabular-nums">
                {s.k}/{total}
              </span>
            </li>
          ))}
        </ol>
        {worst ? (
          <p className="m-0 mt-3 flex flex-wrap items-center gap-1.5 text-xs">
            <span
              className="inline-flex rounded-full bg-danger-soft px-1.5 py-0.5 font-mono text-[11px] font-medium text-danger tabular-nums ring-1 ring-danger/20 ring-inset"
            >
              −{worst.drop} lượt
            </span>
            <span className="text-muted-foreground">
              rơi ở khâu <span className="font-medium text-foreground">{worst.label}</span>
            </span>
          </p>
        ) : null}
      </div>
    </section>
  );
}

const STATE_TAG: Record<string, { tone: TagTone; label: string }> = {
  strong: { tone: "pass", label: "Đạt" },
  weak: { tone: "fail", label: "Không đạt" },
  needs_more: { tone: "warn", label: "Cảnh báo" },
  incomplete: { tone: "info", label: "Thiếu lượt thử" },
};

function WilsonBar({ s, thr }: { s: Suite; thr: number }) {
  const lo = s.lo ?? 0;
  const hi = s.hi ?? 0;
  const tone = lo >= thr ? "bg-success" : hi < thr || (s.n && s.k / s.n < thr) ? "bg-danger" : "bg-warning";
  return (
    <div
      className="relative h-2 w-full rounded-full bg-muted"
      title={`Khoảng Wilson 95%: ${Math.round(lo * 100)}–${Math.round(hi * 100)}%`}
    >
      <div
        className={cn("absolute inset-y-0 rounded-full opacity-35", tone)}
        style={{ left: `${lo * 100}%`, right: `${100 - hi * 100}%` }}
      />
      <div
        className={cn("absolute top-1/2 size-2.5 -translate-x-1/2 -translate-y-1/2 rounded-full ring-2 ring-card", tone)}
        style={{ left: `${s.n ? (s.k / s.n) * 100 : 0}%` }}
      />
      <ThresholdMark thr={thr} />
    </div>
  );
}

function SuiteTable({ data, thr }: { data: Result; thr: number }) {
  const rows = data.suites.filter((s) => s.n > 0);
  const stopped = Object.fromEntries((data.stopped_suites ?? []).map((x) => [x.suite, x]));
  if (!rows.length) return null;
  return (
    <section className="rounded-xl border">
      <div className="flex items-center justify-between gap-2 px-4 pt-3">
        <h3 className="text-sm font-semibold">Theo kịch bản</h3>
        <span className="flex items-center gap-1.5 text-xs text-muted-foreground">
          <span className="h-3 w-px bg-foreground/60" aria-hidden />
          ngưỡng {Math.round(thr * 100)}%
        </span>
      </div>
      <div className="overflow-x-auto">
        <table className="w-full min-w-[520px] text-sm">
          <thead className="text-left text-xs text-muted-foreground">
            <tr>
              <th className="px-4 py-2 font-medium">Kịch bản</th>
              <th className="w-[34%] py-2 pr-3 font-medium">Tỉ lệ (Wilson 95%)</th>
              <th className="py-2 pr-3 font-medium">Lỗi chính</th>
              <th className="py-2 pr-4 text-right font-medium">Kết luận</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((s) => {
              const fcN = s.top_fc ? (s.fc[s.top_fc]?.count ?? 0) : 0;
              const st = stopped[s.suite];
              const tag = st ? { tone: "fail" as const, label: "Dừng sớm" } : STATE_TAG[s.state];
              return (
                <tr key={s.suite} className={cn("border-t", s.weakest && "bg-danger-soft/40")}>
                  <td className="px-4 py-2.5">
                    <span className={cn("whitespace-nowrap", s.weakest && "font-medium")} title={s.suite}>
                      {suiteName(s.suite)}
                    </span>
                  </td>
                  <td className="min-w-[150px] py-2.5 pr-3">
                    <div className="grid grid-cols-[minmax(0,1fr)_44px] items-center gap-2">
                      <WilsonBar s={s} thr={thr} />
                      <span className="text-right font-mono text-xs tabular-nums">
                        {s.k}/{s.n}
                      </span>
                    </div>
                  </td>
                  <td className="py-2.5 pr-3 text-xs" title={s.top_fc ?? undefined}>
                    {s.top_fc ? (
                      <span className="whitespace-nowrap">
                        {fcName(s.top_fc)} <span className="text-muted-foreground">×{fcN}</span>
                      </span>
                    ) : (
                      <span className="text-muted-foreground">—</span>
                    )}
                  </td>
                  <td className="py-2.5 pr-4 text-right" title={st?.note}>
                    <Tag tone={tag?.tone ?? "neutral"}>{tag?.label ?? s.state}</Tag>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function CostRow({ m }: { m: Result["metrics"] }) {
  const num = (x: number | null | undefined, unit: string, d = 0) =>
    x == null ? null : `${x.toLocaleString("vi-VN", { maximumFractionDigits: d })} ${unit}`;
  const items = [
    ["Suy luận TB", num(m?.infer_ms_mean, "ms")],
    ["Suy luận p95", num(m?.infer_ms_p95, "ms")],
    ["VRAM đỉnh", num(m?.vram_peak_gib, "GiB", 2)],
    ["GPU-giây / thành công", num(m?.gpu_s_per_success, "s")],
  ].filter((x): x is [string, string] => x[1] != null);
  if (!items.length) return null;
  return (
    <section className="@container rounded-xl border p-4">
      <div className="grid grid-cols-2 gap-3 @lg:grid-cols-4">
        {items.map(([l, v]) => (
          <div key={l} className="min-w-0">
            <div className="truncate text-xs text-muted-foreground">{l}</div>
            <div className="font-mono text-sm whitespace-nowrap tabular-nums">{v}</div>
          </div>
        ))}
      </div>
    </section>
  );
}

/** Mục đào sâu, đóng sẵn; chưa có dữ liệu thì mờ và không mở được. */
function MoreRow({ icon, title, empty = false, children }: { icon: ReactNode; title: string; empty?: boolean; children: ReactNode }) {
  const [open, setOpen] = useState(false);
  return (
    <div className={cn("overflow-hidden rounded-xl border", empty && "opacity-60")}>
      <button
        type="button"
        disabled={empty}
        onClick={() => setOpen((o) => !o)}
        aria-expanded={open}
        className="flex w-full items-center gap-3 px-4 py-3 text-left enabled:hover:bg-muted/40 [&_svg]:size-4 [&_svg]:text-muted-foreground"
      >
        <ChevronRight className={cn("transition-transform", open && "rotate-90")} aria-hidden />
        {icon}
        <span className="text-sm font-medium">{title}</span>
        {empty ? <span className="ml-auto text-xs whitespace-nowrap text-muted-foreground">chưa chạy</span> : null}
      </button>
      {open && !empty ? <div className="grid grid-cols-[minmax(0,1fr)] border-t p-4">{children}</div> : null}
    </div>
  );
}
