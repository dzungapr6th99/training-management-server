"use client";

/**
 * Biểu đồ huấn luyện (chuyển từ app Training cũ của Dũng, PR #62): dải tóm tắt, bốn biểu đồ nhỏ (loss, accuracy / mức giảm
 * loss + eval trong sim, grad norm, learning rate hoặc VRAM ghi trong log) và GPU trực tiếp khi job đang train.
 * Chỉ vẽ số backend trả (`/api/runs/{id}/metrics`, `/api/jobs/{id}/metrics`, `/api/gpu-live`), không tính số nghiệp vụ.
 * Mỗi biểu đồ một trục y (bản cũ vẽ VRAM và % compute chung một khung hai trục: tách làm hai). Màu: --chart-1 cho
 * chuỗi chính, --chart-2 cho điểm eval trong sim (đã kiểm CVD / tương phản trên nền sáng và tối), chuỗi phụ dùng màu chữ
 * nhạt. Chữ luôn dùng màu chữ, không dùng màu của chuỗi.
 */
import { useEffect, useMemo, useRef, useState } from "react";

import { Notice, TAG_DOT, type TagTone } from "@/components/app";
import { api, errorMessage, type Schema } from "@/lib/api/client";

type Metrics = Schema<"TrainMetrics">;
type Point = Schema<"TrainPoint">;
type Gpu = Schema<"GpuStat">;
type Finding = Schema<"TrainFinding">;

const FINDING_TONE: Record<Finding["tone"], { tone: TagTone; label: string }> = {
  good: { tone: "pass", label: "Tốt" },
  info: { tone: "neutral", label: "Thông tin" },
  warn: { tone: "warn", label: "Lưu ý" },
};

/** Nhận định tóm tắt biểu đồ (luật cố định ở backend, `train_metrics.summarize`), mỗi dòng một chấm trạng thái. */
export function TrainingFindings({ findings }: { findings: Finding[] }) {
  if (!findings.length) return null;
  return (
    <ul className="m-0 grid list-none gap-1.5 p-0 text-sm">
      {findings.map((f) => {
        const t = FINDING_TONE[f.tone];
        return (
          <li key={f.key} className="flex items-start gap-2">
            <span className={`mt-1.5 size-2 shrink-0 rounded-full ${TAG_DOT[t.tone]}`} aria-hidden />
            <span>
              <span className="sr-only">{t.label}: </span>
              {f.text}
            </span>
          </li>
        );
      })}
    </ul>
  );
}
type Axis = "step" | "episode" | "epoch";

const METRICS_REFRESH_MS = 5000;
const GPU_REFRESH_MS = 2000;
const GPU_SAMPLES = 60;
const AXIS_LABEL: Record<Axis, string> = { step: "Bước", episode: "Episode đã duyệt", epoch: "Epoch" };

const nf = (v: number | null | undefined, digits = 3) =>
  v == null || !Number.isFinite(v) ? "—" : v.toLocaleString("vi-VN", { maximumFractionDigits: digits });
const compact = (v: number) =>
  Math.abs(v) >= 1000 ? `${(v / 1000).toLocaleString("vi-VN", { maximumFractionDigits: 1 })}K` : nf(v, 2);
const sci = (v: number) => (v !== 0 && (Math.abs(v) < 1e-3 || Math.abs(v) >= 1e5) ? v.toExponential(1) : nf(v, 4));

// ------------------------------------------------------------------------------------------------ biểu đồ nhỏ
type Series = {
  key: string;
  label: string;
  color: string;
  width?: number;
  opacity?: number;
  dots?: boolean; // điểm rời (eval trong sim), không nối
  data: { x: number; y: number }[];
};

// viewBox close to the rendered width (two columns of ~600 px), so 11 px labels stay 11 px
type Marker = { x: number; label: string; current: boolean };

const W = 600;
const H = 230;
const PAD = { left: 64, right: 14, top: 10, bottom: 26 };

function SmallChart({
  title,
  sub,
  series,
  xLabel,
  yFormat = (v: number) => nf(v),
  xFormat = compact,
  yDomain,
  log = false,
  emptyText,
  legend = true,
  markers = [],
}: {
  title: string;
  sub?: string;
  series: Series[];
  xLabel: string;
  yFormat?: (v: number) => string;
  xFormat?: (v: number) => string;
  yDomain?: [number, number];
  log?: boolean;
  emptyText: string;
  legend?: boolean;
  /** Vạch dọc tại bước lưu checkpoint (đã quy đổi sang trục đang chọn); `current` = checkpoint đang xem. */
  markers?: Marker[];
}) {
  const [hover, setHover] = useState<number | null>(null);
  const svgRef = useRef<SVGSVGElement>(null);
  const shown = series.map((s) => ({ ...s, data: log ? s.data.filter((p) => p.y > 0) : s.data }));
  const xs = Array.from(new Set(shown.flatMap((s) => s.data.map((p) => p.x)))).sort((a, b) => a - b);
  const ys = shown.flatMap((s) => s.data.map((p) => (log ? Math.log10(p.y) : p.y)));
  const has = xs.length >= 2 && ys.length > 0;
  // the axis also covers the checkpoint marks, so a checkpoint saved just after the last log line still shows
  const mx = has ? markers.map((m) => m.x) : [];
  const [x0, x1] = has ? [Math.min(xs[0], ...mx), Math.max(xs[xs.length - 1], ...mx)] : [0, 1];
  let [y0, y1] = yDomain ?? (has ? [Math.min(...ys), Math.max(...ys)] : [0, 1]);
  if (!yDomain && y1 - y0 <= Math.abs(y1) * 1e-9) {
    const half = Math.abs(y0) * 0.5 || 1; // a flat series (constant learning rate): pad by its own size
    [y0, y1] = [y0 - half, y1 + half];
  }
  else if (!yDomain) {
    const pad = (y1 - y0) * 0.05;
    [y0, y1] = [log || y0 < 0 ? y0 - pad : Math.max(0, y0 - pad), y1 + pad]; // loss, grad norm, LR are never negative
  }
  const sx = (x: number) => PAD.left + ((x - x0) / (x1 - x0 || 1)) * (W - PAD.left - PAD.right);
  const sy = (y: number) => PAD.top + (1 - ((log ? Math.log10(y) : y) - y0) / (y1 - y0 || 1)) * (H - PAD.top - PAD.bottom);
  const yVal = (t: number) => (log ? 10 ** t : t);
  const ticks = [y0, (y0 + y1) / 2, y1];
  const hx = hover != null ? xs[hover] : null;

  function pick(clientX: number) {
    const svg = svgRef.current;
    if (!svg || !has) return;
    const box = svg.getBoundingClientRect();
    const px = ((clientX - box.left) / box.width) * W;
    const x = x0 + ((px - PAD.left) / (W - PAD.left - PAD.right)) * (x1 - x0);
    let best = 0;
    for (let i = 1; i < xs.length; i++) if (Math.abs(xs[i] - x) < Math.abs(xs[best] - x)) best = i;
    setHover(best);
  }

  const atHover = (s: Series) => (hx == null ? undefined : s.data.find((p) => p.x === hx));
  const showLegend = legend && shown.length >= 2;

  return (
    <figure className="chart relative m-0 grid gap-1">
      <figcaption className="flex flex-wrap items-baseline gap-x-2 text-sm">
        <b>{title}</b>
        {sub ? <span className="text-xs text-muted-foreground">{sub}</span> : null}
      </figcaption>
      {showLegend ? (
        <div className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted-foreground">
          {shown.map((s) => (
            <span key={s.key} className="inline-flex items-center gap-1.5">
              {s.dots ? (
                <svg width="10" height="10" aria-hidden>
                  <circle cx="5" cy="5" r="4" fill={s.color} />
                </svg>
              ) : (
                <svg width="16" height="6" aria-hidden>
                  <line x1="0" y1="3" x2="16" y2="3" stroke={s.color} strokeWidth={2} strokeOpacity={s.opacity ?? 1} />
                </svg>
              )}
              {s.label}
            </span>
          ))}
        </div>
      ) : null}
      <div className="relative">
        <svg
          ref={svgRef}
          viewBox={`0 0 ${W} ${H}`}
          role="img"
          aria-label={has ? `${title}: ${xs.length} điểm theo ${xLabel.toLowerCase()}` : `${title}: chưa có dữ liệu`}
          tabIndex={has ? 0 : -1}
          className="block w-full outline-none focus-visible:ring-2 focus-visible:ring-ring rounded"
          onPointerMove={(e) => pick(e.clientX)}
          onPointerLeave={() => setHover(null)}
          onFocus={() => has && setHover(xs.length - 1)}
          onBlur={() => setHover(null)}
          onKeyDown={(e) => {
            if (!has) return;
            if (e.key === "ArrowLeft") setHover((h) => Math.max(0, (h ?? xs.length - 1) - 1));
            if (e.key === "ArrowRight") setHover((h) => Math.min(xs.length - 1, (h ?? 0) + 1));
          }}
        >
          {ticks.map((t, i) => (
            <g key={i}>
              <line className="chart-axis" x1={PAD.left} x2={W - PAD.right} y1={sy(yVal(t))} y2={sy(yVal(t))} strokeWidth={1} />
              <text className="chart-label" x={PAD.left - 6} y={sy(yVal(t)) + 4} textAnchor="end">
                {has ? yFormat(yVal(t)) : ""}
              </text>
            </g>
          ))}
          {has ? (
            <>
              <text className="chart-label" x={PAD.left} y={H - 6}>
                {xFormat(x0)}
              </text>
              <text className="chart-label" x={(PAD.left + W - PAD.right) / 2} y={H - 6} textAnchor="middle">
                {xLabel}
              </text>
              <text className="chart-label" x={W - PAD.right} y={H - 6} textAnchor="end">
                {xFormat(x1)}
              </text>
            </>
          ) : null}
          {markers.map((m) => (
            <g key={`m-${m.label}`}>
              <line
                x1={sx(m.x)}
                x2={sx(m.x)}
                y1={PAD.top}
                y2={H - PAD.bottom}
                stroke={m.current ? "var(--foreground)" : "var(--muted-foreground)"}
                strokeOpacity={m.current ? 0.9 : 0.45}
                strokeWidth={m.current ? 1.5 : 1}
              />
              {m.current ? (
                <text className="chart-label" x={sx(m.x) + (sx(m.x) > W - 90 ? -4 : 4)} y={PAD.top + 10}
                  textAnchor={sx(m.x) > W - 90 ? "end" : "start"} style={{ fill: "var(--foreground)", fontWeight: 600 }}>
                  {m.label}
                </text>
              ) : null}
            </g>
          ))}
          {shown.map((s) =>
            s.dots ? (
              s.data.map((p, i) => (
                <circle key={`${s.key}-${i}`} cx={sx(p.x)} cy={sy(p.y)} r={4} fill={s.color} stroke="var(--card)" strokeWidth={2} />
              ))
            ) : s.data.length >= 2 ? (
              <path
                key={s.key}
                d={s.data.map((p, i) => `${i ? "L" : "M"}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(" ")}
                fill="none"
                stroke={s.color}
                strokeOpacity={s.opacity ?? 1}
                strokeWidth={s.width ?? 2}
                strokeLinejoin="round"
                strokeLinecap="round"
              />
            ) : null,
          )}
          {hx != null ? (
            <>
              <line x1={sx(hx)} x2={sx(hx)} y1={PAD.top} y2={H - PAD.bottom} stroke="var(--muted-foreground)" strokeWidth={1} />
              {shown.map((s) => {
                const p = atHover(s);
                return p ? (
                  <circle key={`h-${s.key}`} cx={sx(p.x)} cy={sy(p.y)} r={4} fill={s.color} stroke="var(--card)" strokeWidth={2} />
                ) : null;
              })}
            </>
          ) : null}
        </svg>
        {!has ? (
          <div className="pointer-events-none absolute inset-0 grid place-items-center p-4 text-center text-xs text-muted-foreground">
            <span className="rounded-md border border-dashed bg-card/90 px-3 py-1.5">{emptyText}</span>
          </div>
        ) : null}
        {hx != null ? (
          <div
            role="status"
            className="pointer-events-none absolute top-1 z-10 min-w-36 rounded-md border bg-popover px-2.5 py-1.5 text-xs shadow-md"
            style={sx(hx) > W / 2 ? { right: `${((W - sx(hx)) / W) * 100 + 2}%` } : { left: `${(sx(hx) / W) * 100 + 2}%` }}
          >
            <div className="mb-1 text-muted-foreground">
              {xLabel} {xFormat(hx)}
            </div>
            {shown.map((s) => {
              const p = atHover(s);
              return p ? (
                <div key={s.key} className="flex items-center gap-1.5 tabular-nums">
                  <svg width="12" height="6" aria-hidden>
                    <line x1="0" y1="3" x2="12" y2="3" stroke={s.color} strokeWidth={2} />
                  </svg>
                  <b className="text-foreground">{yFormat(p.y)}</b>
                  <span className="text-muted-foreground">{s.label}</span>
                </div>
              ) : null;
            })}
          </div>
        ) : null}
      </div>
    </figure>
  );
}

// ------------------------------------------------------------------------------------------------ GPU trực tiếp
function LiveGpu({ active }: { active: boolean }) {
  const [samples, setSamples] = useState<{ t: number; vram: number; util: number | null }[]>([]);
  const [latest, setLatest] = useState<Gpu | null>(null);
  const [gpus, setGpus] = useState<Gpu[]>([]);
  const [pick, setPick] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const tick = useRef(0);

  useEffect(() => setSamples([]), [pick]);
  useEffect(() => {
    let stopped = false;
    async function poll() {
      const { data, error: err } = await api.GET("/api/gpu-live").catch(() => ({ data: undefined, error: { detail: "Mất kết nối tới backend" } }));
      if (stopped) return;
      if (err || !data) return setError(errorMessage(err));
      setError(null);
      const all = data.gpus ?? [];
      setGpus(all);
      const g = pick != null ? all.find((x) => x.index === pick) : [...all].sort((a, b) => b.used_gib - a.used_gib)[0];
      if (!g) return;
      setLatest(g);
      tick.current += 1;
      setSamples((prev) => [...prev.slice(-(GPU_SAMPLES - 1)), { t: tick.current, vram: g.used_gib, util: g.util_pct ?? null }]);
    }
    poll();
    const timer = active ? setInterval(poll, GPU_REFRESH_MS) : undefined;
    return () => {
      stopped = true;
      if (timer) clearInterval(timer);
    };
  }, [active, pick]);

  if (error) return <Notice tone="error">GPU: {error}</Notice>;
  if (latest == null && gpus.length === 0) return null;
  const secs = (t: number) => `${Math.round(((t - (samples[0]?.t ?? t)) * GPU_REFRESH_MS) / 1000)} s`;
  return (
    <div className="grid gap-2">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-sm">
        <b>GPU trực tiếp</b>
        {active ? <span className="text-xs text-muted-foreground">cập nhật mỗi {GPU_REFRESH_MS / 1000} s</span> : null}
        {gpus.length > 1 ? (
          <select
            className="h-8 rounded-md border bg-background px-2 text-xs"
            value={pick ?? ""}
            onChange={(e) => setPick(e.target.value === "" ? null : Number(e.target.value))}
          >
            <option value="">GPU đang dùng nhiều nhất</option>
            {gpus.map((g) => (
              <option key={g.index} value={g.index}>
                GPU #{g.index} · {g.name}
              </option>
            ))}
          </select>
        ) : null}
        {latest ? (
          <span className="text-xs text-muted-foreground tabular-nums">
            {latest.name} · VRAM <b className="text-foreground">{nf(latest.used_gib, 1)}</b> / {nf(latest.total_gib, 1)} GiB · compute{" "}
            <b className="text-foreground">{nf(latest.util_pct, 0)}%</b> · {nf(latest.temp_c, 0)}°C · {nf(latest.power_w, 0)} W
          </span>
        ) : null}
      </div>
      <div className="grid gap-3 md:grid-cols-2">
        <SmallChart
          title="VRAM đang dùng"
          sub="GiB, cả máy (mọi tiến trình)"
          xLabel="Thời gian"
          xFormat={secs}
          yFormat={(v) => nf(v, 1)}
          yDomain={[0, latest?.total_gib ?? 12]}
          series={[{ key: "vram", label: "VRAM (GiB)", color: "var(--chart-1)", data: samples.map((s) => ({ x: s.t, y: s.vram })) }]}
          emptyText="Đang lấy mẫu…"
        />
        <SmallChart
          title="GPU compute"
          sub="%"
          xLabel="Thời gian"
          xFormat={secs}
          yFormat={(v) => `${nf(v, 0)}%`}
          yDomain={[0, 100]}
          series={[
            {
              key: "util",
              label: "Compute (%)",
              color: "var(--chart-1)",
              data: samples.filter((s) => s.util != null).map((s) => ({ x: s.t, y: s.util as number })),
            },
          ]}
          emptyText="Đang lấy mẫu…"
        />
      </div>
    </div>
  );
}

// ------------------------------------------------------------------------------------------------ bộ biểu đồ
export function TrainingCharts({
  initial = null,
  runId,
  jobId,
  live = false,
  showGpu = false,
  checkpoints = [],
  checkpointStep,
}: {
  initial?: Metrics | null;
  runId?: string;
  jobId?: number;
  live?: boolean;
  showGpu?: boolean;
  /** Checkpoint của run để đánh dấu trên biểu đồ (bước lưu); `current` = checkpoint đang xem. */
  checkpoints?: { step: number; label: string; current?: boolean }[];
  /** Bước lưu của checkpoint đang xem: backend thêm nhận định về nó (khi tải lại số liệu). */
  checkpointStep?: number;
}) {
  const [m, setM] = useState<Metrics | null>(initial);
  const [error, setError] = useState<string | null>(null);
  const [axis, setAxis] = useState<Axis>("step");
  const [logLoss, setLogLoss] = useState(false);

  useEffect(() => {
    if (initial && !live) return;
    let stopped = false;
    async function load() {
      const res =
        jobId != null
          ? await api.GET("/api/jobs/{job_id}/metrics", { params: { path: { job_id: jobId } } }).catch(() => ({ data: undefined, error: { detail: "Mất kết nối tới backend" } }))
          : runId
            ? await api.GET("/api/runs/{run_id}/metrics", { params: { path: { run_id: runId }, query: { checkpoint: checkpointStep } } }).catch(() => ({ data: undefined, error: { detail: "Mất kết nối tới backend" } }))
            : { data: undefined, error: undefined };
      if (stopped) return;
      if (res.error) setError(errorMessage(res.error));
      else if (res.data) {
        setError(null);
        setM(res.data);
      }
    }
    load();
    const timer = live ? setInterval(load, METRICS_REFRESH_MS) : undefined;
    return () => {
      stopped = true;
      if (timer) clearInterval(timer);
    };
  }, [initial, runId, jobId, live, checkpointStep]);

  const pts = useMemo(() => m?.points ?? [], [m]);
  const hasEpoch = pts.some((p) => p.epoch != null);
  const xOf = (p: { step?: number | null; episode?: number | null; epoch?: number | null }) =>
    axis === "step" ? p.step : axis === "episode" ? p.episode : p.epoch;
  const line = (f: (p: Point) => number | null | undefined) =>
    pts.flatMap((p) => {
      const x = xOf(p);
      const y = f(p);
      return x != null && y != null && Number.isFinite(y) ? [{ x, y }] : [];
    });

  if (error && !m) return <Notice tone="error">{error}</Notice>;
  if (!m) return <p className="muted">Đang tải số liệu huấn luyện…</p>;

  const s: Schema<"TrainMetricsSummary"> = m.summary ?? {};
  const maxSteps = m.max_steps ?? 0;
  const pct = maxSteps && s.current_step ? Math.min(100, Math.round((s.current_step / maxSteps) * 100)) : null;
  const hasAcc = pts.some((p) => p.accuracy != null);
  const hasLr = pts.some((p) => p.lr != null);
  const hasMem = pts.some((p) => p.mem_gb != null);
  const evals = (m.eval_points ?? []).filter((e) => xOf(e) != null);
  const check = m.policy_check as
    | { heldout?: { error_pct?: number }; train?: { error_pct?: number; hold_pct?: number }; prompt_effect?: number }
    | null
    | undefined;
  const empty = "Log huấn luyện chưa có dòng nào cho số này";

  // Bước lưu checkpoint -> trục đang chọn: nội suy giữa các dòng log (episode / epoch tăng theo bước), sau dòng cuối thì
  // theo tỉ lệ của dòng cuối.
  const toAxis = (step: number): number | null => {
    if (axis === "step") return step;
    const known = pts.flatMap((p) => (p[axis] != null ? [[p.step, p[axis] as number] as const] : []));
    if (!known.length) return null;
    for (let i = 1; i < known.length; i++) {
      const [s0, v0] = known[i - 1];
      const [s1, v1] = known[i];
      if (step <= s1) return s1 === s0 ? v1 : v0 + ((step - s0) / (s1 - s0)) * (v1 - v0);
    }
    const [sl, vl] = known[known.length - 1];
    return sl ? (vl / sl) * step : null;
  };
  const marks: Marker[] = pts.length
    ? checkpoints.flatMap((c) => {
        const x = toAxis(c.step);
        return x == null ? [] : [{ x, label: c.label, current: Boolean(c.current) }];
      })
    : [];
  // Checkpoint đang xem: loss ở dòng log gần bước lưu nhất (log ghi theo chu kỳ, không trùng hẳn bước lưu)
  const cur = checkpoints.find((c) => c.current);
  const atCur = cur
    ? pts
        .filter((p) => p.loss != null)
        .reduce<Point | null>((b, p) => (b == null || Math.abs(p.step - cur.step) < Math.abs(b.step - cur.step) ? p : b), null)
    : null;
  const xLabel = AXIS_LABEL[axis];

  return (
    <div className="grid gap-3">
      {showGpu ? <LiveGpu active={live} /> : null}

      <TrainingFindings findings={m.findings ?? []} />

      <div className="rounded-xl border bg-card px-4 py-3 text-sm">
        <div className="flex flex-wrap items-center gap-x-5 gap-y-1.5 tabular-nums">
          <span>
            <span className="text-muted-foreground">Tiến độ </span>
            <b>{nf(s.current_step, 0)}</b>
            {maxSteps ? ` / ${nf(maxSteps, 0)} bước (${pct ?? 0}%)` : " bước"}
          </span>
          <span>
            <span className="text-muted-foreground">Episode đã duyệt </span>
            <b>{nf(s.current_episode, 1)}</b>
            {m.total_episodes ? ` (dataset ${nf(m.total_episodes, 0)})` : ""}
          </span>
          <span>
            <span className="text-muted-foreground">Loss </span>
            <b>{nf(s.last_loss, 4)}</b>
            {s.min_loss != null ? <span className="text-muted-foreground"> (thấp nhất {nf(s.min_loss, 4)})</span> : null}
          </span>
          {cur ? (
            <span>
              <span className="text-muted-foreground">Checkpoint đang xem </span>
              <b>{cur.label}</b>
              {atCur ? (
                <>
                  {" "}· loss <b>{nf(atCur.loss, 4)}</b>
                  <span className="text-muted-foreground"> (dòng log bước {nf(atCur.step, 0)})</span>
                </>
              ) : null}
            </span>
          ) : null}
          {s.last_accuracy != null ? (
            <span>
              <span className="text-muted-foreground">Train accuracy </span>
              <b>{nf(s.last_accuracy, 1)}%</b>
            </span>
          ) : null}
          {s.best_eval_pct != null ? (
            <span>
              <span className="text-muted-foreground">Eval trong sim tốt nhất </span>
              <b>{nf(s.best_eval_pct, 1)}%</b>
            </span>
          ) : null}
          {check ? (
            <span title="Đo trên khung hình thật của dataset, không phải tỉ lệ thành công trong sim. Nghe lệnh gần ×1: model bỏ qua câu lệnh.">
              <span className="text-muted-foreground">Kiểm tra policy </span>
              {check.heldout?.error_pct != null ? <>sai số ep giữ riêng <b>{nf(check.heldout.error_pct, 1)}%</b> · </> : null}
              {check.train?.error_pct != null ? <>ep train <b>{nf(check.train.error_pct, 1)}%</b></> : null}
              {check.train?.hold_pct != null ? <> · đứng yên <b>{nf(check.train.hold_pct, 1)}%</b></> : null}
              {check.prompt_effect != null ? <> · nghe lệnh <b>×{nf(check.prompt_effect, 2)}</b></> : null}
            </span>
          ) : null}
          <span className="ml-auto inline-flex items-center gap-1 text-xs">
            <span className="text-muted-foreground">Trục ngang</span>
            {(["step", "episode", ...(hasEpoch ? ["epoch"] : [])] as Axis[]).map((k) => (
              <button
                key={k}
                type="button"
                aria-pressed={axis === k}
                onClick={() => setAxis(k)}
                className={`rounded-md border px-2 py-0.5 ${axis === k ? "border-primary bg-primary text-primary-foreground" : "bg-background hover:bg-muted"}`}
              >
                {k === "step" ? "Bước" : k === "episode" ? "Episode" : "Epoch"}
              </button>
            ))}
          </span>
        </div>
        {pct != null ? (
          <div className="mt-2 h-1.5 overflow-hidden rounded-full bg-muted" aria-hidden>
            <div className="h-full rounded-full bg-primary" style={{ width: `${pct}%` }} />
          </div>
        ) : null}
        {marks.length ? (
          <p className="mt-1.5 mb-0 text-xs text-muted-foreground">
            Vạch dọc: bước lưu checkpoint của run{cur ? " (đậm, có nhãn: checkpoint đang xem)" : ""}.
          </p>
        ) : null}
        {live ? <p className="mt-1.5 mb-0 text-xs text-muted-foreground">Job đang chạy: số liệu tự cập nhật mỗi {METRICS_REFRESH_MS / 1000} s.</p> : null}
      </div>

      <div className="grid gap-3 md:grid-cols-2">
        <div className="grid gap-1">
          <SmallChart
            title="Loss"
            sub={logLoss ? "thang log" : undefined}
            xLabel={xLabel}
            log={logLoss}
            yFormat={(v) => nf(v, 4)}
            series={[
              { key: "raw", label: "Loss thô", color: "var(--muted-foreground)", width: 1, opacity: 0.55, data: line((p) => p.loss) },
              { key: "ema", label: "Loss làm mượt (EMA)", color: "var(--chart-1)", data: line((p) => p.loss_ema) },
            ]}
            emptyText={empty}
            markers={marks}
          />
          <label className="inline-flex items-center gap-1.5 justify-self-end text-xs text-muted-foreground">
            <input type="checkbox" checked={logLoss} onChange={(e) => setLogLoss(e.target.checked)} /> Thang log
          </label>
        </div>
        <SmallChart
          title={hasAcc ? "Train accuracy" : "Mức giảm loss"}
          sub={hasAcc ? "% · không phải tỉ lệ thành công của robot" : "% so với dòng log đầu · không phải tỉ lệ thành công"}
          xLabel={xLabel}
          yDomain={[0, 100]}
          yFormat={(v) => `${nf(v, 1)}%`}
          series={[
            {
              key: "train",
              label: hasAcc ? "Train accuracy" : "Mức giảm loss",
              color: "var(--chart-1)",
              data: line((p) => (hasAcc ? p.accuracy : p.convergence)),
            },
            ...(evals.length
              ? [
                  {
                    key: "eval",
                    label: "Thành công trong sim (checkpoint)",
                    color: "var(--chart-2)",
                    dots: true,
                    data: evals.map((e) => ({ x: xOf(e) as number, y: e.rate_pct })),
                  },
                ]
              : []),
          ]}
          emptyText={empty}
          markers={marks}
        />
        <SmallChart
          title="Gradient norm"
          sub="độ ổn định khi train"
          xLabel={xLabel}
          series={[{ key: "grad", label: "grad norm", color: "var(--chart-1)", data: line((p) => p.grad_norm) }]}
          emptyText={empty}
          markers={marks}
        />
        <SmallChart
          title={hasLr || !hasMem ? "Learning rate" : "VRAM ghi trong log"}
          sub={hasLr || !hasMem ? "lịch warmup / decay" : "GB, do trainer ghi"}
          xLabel={xLabel}
          yFormat={hasLr || !hasMem ? sci : (v) => nf(v, 1)}
          series={[
            hasLr || !hasMem
              ? { key: "lr", label: "learning rate", color: "var(--chart-1)", data: line((p) => p.lr) }
              : { key: "mem", label: "VRAM (GB)", color: "var(--chart-1)", data: line((p) => p.mem_gb) },
          ]}
          emptyText={empty}
          markers={marks}
        />
      </div>

      {pts.length ? (
        <details className="text-sm">
          <summary className="cursor-pointer text-muted-foreground">Xem dạng bảng ({pts.length} dòng)</summary>
          <div className="mt-2 max-h-72 overflow-auto rounded-lg border">
            <table className="w-full text-xs tabular-nums">
              <thead className="sticky top-0 bg-muted text-left">
                <tr>
                  {["Bước", "Episode", "Epoch", "Loss", "Loss EMA", hasAcc ? "Accuracy %" : "Giảm loss %", "Grad norm", "LR", "VRAM GB"].map((h) => (
                    <th key={h} className="px-2 py-1 font-medium">
                      {h}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {pts.map((p) => (
                  <tr key={p.step} className="border-t">
                    <td className="px-2 py-0.5">{nf(p.step, 0)}</td>
                    <td className="px-2 py-0.5">{nf(p.episode, 1)}</td>
                    <td className="px-2 py-0.5">{nf(p.epoch, 3)}</td>
                    <td className="px-2 py-0.5">{nf(p.loss, 4)}</td>
                    <td className="px-2 py-0.5">{nf(p.loss_ema, 4)}</td>
                    <td className="px-2 py-0.5">{nf(hasAcc ? p.accuracy : p.convergence, 1)}</td>
                    <td className="px-2 py-0.5">{nf(p.grad_norm, 3)}</td>
                    <td className="px-2 py-0.5">{p.lr != null ? sci(p.lr) : "—"}</td>
                    <td className="px-2 py-0.5">{nf(p.mem_gb, 1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </details>
      ) : null}
      <p className="footnote">
        Loss giảm hay accuracy tăng không có nghĩa robot sẽ làm được: checkpoint vẫn phải qua chuỗi kiểm tra và người duyệt.
      </p>
    </div>
  );
}
