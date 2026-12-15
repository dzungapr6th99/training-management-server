"use client";

import { ChevronRight, Cpu } from "lucide-react";
import { useEffect, useState } from "react";

import { Notice, Tag } from "@/components/app";
import { Gate2Table } from "@/components/Gate2Table";
import { api, errorMessage } from "@/lib/api/client";
import { formatDateTime } from "@/lib/format";
import { GATE2_VERDICT, type Gate2Run } from "@/lib/gate2";
import { cn } from "@/lib/utils";

/** Ngưỡng mà backend dùng để kết luận (services/gate2_service.py): chỉ để vẽ vạch, không tự kết luận ở đây. Ngưỡng độ trễ
 * theo kế hoạch chunk của từng bundle (ADR-026), backend gửi trong `latency_budget_ms`; 200 ms chỉ là mặc định cũ. */
const RATE_THR = 0.8;
const LEGACY_P95_MS = 200;

/**
 * Báo cáo bước Nén & Jetson trong modal Chi tiết: lượt mới nhất thành hai ô số (thành công trên Jetson, độ trễ p95), mỗi
 * ô một thanh có vạch ngưỡng; lý do chưa đạt thành tag; các lượt trước thu gọn. Mọi số và kết luận do backend tính.
 */
export function JetsonReport({ modelId, mockRuns, fallback }: { modelId: string; mockRuns?: Gate2Run[]; fallback: React.ReactNode }) {
  const [res, setRes] = useState<{ runs?: Gate2Run[]; error?: string } | null>(mockRuns ? { runs: mockRuns } : null);
  useEffect(() => {
    if (mockRuns) return;
    let alive = true;
    void api
      .GET("/api/gate2", { params: { query: { model_id: modelId } } })
      .catch(() => ({ data: undefined, error: { detail: "Không gọi được backend" } }))
      .then((r) => {
        if (alive) setRes(r.data ? { runs: r.data } : { error: errorMessage("error" in r ? r.error : undefined) });
      });
    return () => {
      alive = false;
    };
  }, [modelId, mockRuns]);

  if (!res) return <p className="m-0 text-xs text-muted-foreground">Đang đọc kết quả Jetson…</p>;
  if (res.error) return <Notice tone="error">{res.error}</Notice>;
  const [last, ...older] = res.runs ?? [];
  if (!last) return <>{fallback}</>;
  return (
    <div className="grid min-w-0 grid-cols-[minmax(0,1fr)] gap-3">
      <LatestRun r={last} />
      {older.length ? <OlderRuns runs={older} /> : null}
    </div>
  );
}

function LatestRun({ r }: { r: Gate2Run }) {
  const v = GATE2_VERDICT[r.verdict] ?? { tone: "neutral" as const, label: r.verdict };
  const p95 = r.react_ms_p95 ?? r.infer_ms_p95 ?? null;
  const failed = r.failed_seeds ?? [];
  const maxP95 = r.latency_budget_ms ?? LEGACY_P95_MS;
  return (
    <section className="min-w-0 rounded-xl border p-4">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
        <Tag tone={v.tone}>{v.label}</Tag>
        <span className="inline-flex min-w-0 items-center gap-1.5 text-xs text-muted-foreground">
          <Cpu className="size-3.5 shrink-0" aria-hidden />
          <span className="truncate" title={r.sim_host ? `Sim chạy trên: ${r.sim_host}` : undefined}>
            {[r.device, r.ros_distro ? `ROS 2 ${r.ros_distro}` : null, r.ran_at ? formatDateTime(r.ran_at) : null]
              .filter(Boolean)
              .join(" · ")}
          </span>
        </span>
      </div>

      <div className="@container mt-3">
        <div className="grid gap-3 @md:grid-cols-2">
          <Metric
            label="Thành công trên Jetson"
            value={`${Math.round(r.rate * 100)}%`}
            sub={`${r.k}/${r.n} · ${Math.round(r.lo * 100)}–${Math.round(r.hi * 100)}%`}
            bad={r.hi < RATE_THR || r.rate < RATE_THR}
            unsure={r.lo < RATE_THR && r.rate >= RATE_THR}
            fill={r.rate}
            band={[r.lo, r.hi]}
            mark={RATE_THR}
            markLabel={`ngưỡng ${Math.round(RATE_THR * 100)}%`}
          />
          {p95 != null ? (
            <Metric
              label={r.react_ms_p95 != null ? "Độ trễ p95 (robot chờ)" : "Độ trễ suy luận p95"}
              value={`${Math.round(p95)} ms`}
              sub={r.infer_ms_median != null ? `trung vị ${Math.round(r.infer_ms_median)} ms` : undefined}
              bad={p95 > maxP95}
              // thanh 0 … 2 × ngưỡng, vạch ở giữa; vượt khung thì kẹp ở mép
              fill={Math.min(1, p95 / (maxP95 * 2))}
              mark={0.5}
              markLabel={`ngưỡng ${Math.round(maxP95)} ms`}
            />
          ) : (
            <div className="grid content-center rounded-lg bg-muted/50 p-3 text-xs text-muted-foreground">
              <span className="font-medium text-foreground">Độ trễ p95</span>
              lượt này không ghi độ trễ
            </div>
          )}
        </div>
      </div>

      {(r.reasons ?? []).length || (failed.length > 0 && failed.length < r.n) ? (
        <div className="mt-3 flex flex-wrap gap-1.5 border-t pt-3">
          {(r.reasons ?? []).map((x) => (
            <Tag key={x} tone={r.verdict === "fail" ? "fail" : "warn"}>
              {x}
            </Tag>
          ))}
          {failed.length > 0 && failed.length < r.n ? (
            <span className="text-xs text-muted-foreground" title={`Seed hỏng: ${failed.join(", ")}`}>
              {failed.length} lượt hỏng
            </span>
          ) : null}
        </div>
      ) : null}
      {r.notes ? (
        <p className="m-0 mt-2 line-clamp-2 text-xs text-muted-foreground" title={r.notes}>
          {r.notes}
        </p>
      ) : null}
    </section>
  );
}

function Metric({
  label,
  value,
  sub,
  bad,
  unsure = false,
  fill,
  band,
  mark,
  markLabel,
}: {
  label: string;
  value: string;
  sub?: string;
  bad: boolean;
  unsure?: boolean;
  /** 0–1: vị trí chấm trên thanh. */
  fill: number;
  /** Khoảng Wilson (0–1), nếu có. */
  band?: [number, number];
  mark: number;
  markLabel: string;
}) {
  const tone = bad ? "bg-danger" : unsure ? "bg-warning" : "bg-success";
  return (
    <div className="grid gap-2 rounded-lg bg-muted/40 p-3">
      <div className="text-xs text-muted-foreground">{label}</div>
      <div className="flex items-baseline gap-2 whitespace-nowrap">
        <span className={cn("text-2xl font-semibold tabular-nums", bad && "text-danger")}>{value}</span>
        {sub ? <span className="font-mono text-xs text-muted-foreground tabular-nums">{sub}</span> : null}
      </div>
      <div className="relative h-2 rounded-full bg-muted" title={markLabel}>
        {band ? (
          <div
            className={cn("absolute inset-y-0 rounded-full opacity-35", tone)}
            style={{ left: `${band[0] * 100}%`, right: `${100 - band[1] * 100}%` }}
          />
        ) : (
          <div className={cn("absolute inset-y-0 left-0 rounded-full opacity-35", tone)} style={{ width: `${fill * 100}%` }} />
        )}
        <div
          className={cn("absolute top-1/2 size-2.5 -translate-x-1/2 -translate-y-1/2 rounded-full ring-2 ring-card", tone)}
          style={{ left: `${fill * 100}%` }}
        />
        <div className="absolute -inset-y-1 w-px bg-foreground/60" style={{ left: `${mark * 100}%` }} aria-hidden />
      </div>
      <div className="text-[11px] text-muted-foreground">{markLabel}</div>
    </div>
  );
}

function OlderRuns({ runs }: { runs: Gate2Run[] }) {
  const [open, setOpen] = useState(false);
  return (
    <section className="min-w-0 rounded-xl border">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        aria-expanded={open}
        className="flex w-full items-center gap-2 px-4 py-3 text-left text-sm font-medium"
      >
        <ChevronRight className={cn("size-4 text-muted-foreground transition-transform", open && "rotate-90")} aria-hidden />
        Các lượt trước
        <span className="text-xs font-normal text-muted-foreground">{runs.length}</span>
      </button>
      {open ? (
        <div className="min-w-0 overflow-x-auto border-t p-3">
          <Gate2Table runs={runs} showModel={false} countFirst />
        </div>
      ) : null}
    </section>
  );
}
