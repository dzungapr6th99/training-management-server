"use client";

import { Lock } from "lucide-react";
import Link from "next/link";
import { useEffect, useState } from "react";

import { Notice, Tag } from "@/components/app";
import { BASELINES, type BaselineRes, useBaselineCompare } from "@/components/improve/ImproveDialogs";
import { api, errorMessage, type Schema } from "@/lib/api/client";
import { formatDateTime } from "@/lib/format";
import { cn } from "@/lib/utils";

import { NoiseReport } from "../validate/noise-dev/NoiseReport";
import { loadNoiseDev, noiseOutcome } from "../validate/noise-dev/NoiseDevResults";

type FinalTest = Schema<"ShelfLocalFinalTest">;

/**
 * Báo cáo bước Final Test trong modal Chi tiết (tác vụ lấy hàng và bàn giao): cùng bố cục với báo cáo Đánh giá kịch bản
 * nhưng trên phần giữ riêng (split test), thanh so là kết quả Đánh giá kịch bản của chính checkpoint. Mọi số do backend tính.
 */
export function FinalReport({
  model,
  version,
  thr,
  mock,
  fallback,
}: {
  model: string;
  version: string;
  thr: number;
  /** Dòng mẫu (/workflow?mock=1): dữ liệu dựng sẵn, không gọi backend. null = dòng mẫu chưa chạy Final. */
  mock?: { ft: FinalTest; dev: { k: number; n: number } } | null;
  fallback: React.ReactNode;
}) {
  const [res, setRes] = useState<{ ft?: FinalTest | null; dev?: { k: number; n: number } | null; error?: string } | null>(
    mock !== undefined ? { ft: mock?.ft ?? null, dev: mock?.dev ?? null } : null,
  );
  useEffect(() => {
    if (mock !== undefined) return;
    let alive = true;
    void Promise.all([
      api
        .GET("/api/shelf-local/final-test", { params: { query: { version, model_id: model } } })
        .catch(() => ({ data: undefined, error: { detail: "Không gọi được backend" } })),
      loadNoiseDev(version, model, thr),
    ]).then(([f, d]) => {
      if (!alive) return;
      const h = d.data?.handover?.n ? d.data.handover : null;
      if ("error" in f && f.error && !f.data) setRes({ error: errorMessage(f.error) });
      else setRes({ ft: f.data ?? null, dev: h ? { k: h.k, n: h.n } : null });
    });
    return () => {
      alive = false;
    };
  }, [model, version, thr, mock]);

  const bt = useBaselineCompare(version, model, thr, mock === undefined && Boolean(res?.ft?.result), "test");
  if (!res) return <p className="m-0 text-xs text-muted-foreground">Đang đọc kết quả Final Test…</p>;
  if (res.error) return <Notice tone="error">{res.error}</Notice>;
  const ft = res.ft;
  if (!ft?.result) return <>{fallback}</>;
  const running = ft.job_status === "queued" || ft.job_status === "running";
  const frozenAt = typeof ft.freeze.frozen_at === "string" ? ft.freeze.frozen_at : null;
  return (
    <div className="grid min-w-0 grid-cols-[minmax(0,1fr)] gap-3">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-muted-foreground">
        <Tag tone="info">
          <Lock className="size-3" aria-hidden />
          đã đóng băng
        </Tag>
        {frozenAt ? <span>{formatDateTime(frozenAt)}</span> : null}
        <span>{ft.trials} trial đã ghi</span>
        {ft.job_id != null ? (
          <Link href={`/jobs/${ft.job_id}`} className="font-mono underline">
            job #{ft.job_id}
          </Link>
        ) : null}
      </div>
      {running ? <Notice tone="info">Final Test đang chạy: số dưới đây là các trial đã ghi tới giờ.</Notice> : null}
      {ft.can_rerun ? (
        <Notice tone="warn">
          Lượt trước dừng hoặc luật chấm đã đổi: xác nhận chạy lại ở{" "}
          <Link href={`/validate/final-test?version=${version}&model=${encodeURIComponent(model)}&thr=${thr}`} className="underline">
            trang Final Test
          </Link>
          .
        </Notice>
      ) : null}
      <VsBaseline bt={bt} />
      <NoiseReport
        data={ft.result}
        version={version}
        model={model}
        thr={thr}
        outcome={running ? { tone: "info", label: "Đang chạy" } : noiseOutcome(ft.result)}
        baseline={null}
        split="test"
        refBars={res.dev ? [{ label: "Đánh giá kịch bản", ...res.dev }] : []}
      />
    </div>
  );
}

type Bar = { label: string; k: number; n: number; me?: boolean };

/**
 * Final Test so với Behaviour Tree trên **cùng trial**: chỉ các bộ cảnh cả hai bên đều chạy (bộ lỗi cài chỉ checkpoint
 * chạy được nên bỏ ra), thanh của checkpoint tính lại trên đúng các bộ đó. Behaviour Tree chạy ngoài app trên danh sách
 * trial của lượt Final (scripts/import_baseline_final.py). Chưa có lượt baseline nào thì không hiện.
 */
function VsBaseline({ bt }: { bt: BaselineRes | null }) {
  if (!bt) return null;
  const have = BASELINES.filter((b) => bt[b.id]?.data?.rows.some((r) => r.base?.n && r.cand?.n));
  if (!have.length) return null;
  const shared = (rows: NonNullable<BaselineRes[string]["data"]>["rows"]) => rows.filter((r) => r.base?.n && r.cand?.n);
  const sum = (rows: ReturnType<typeof shared>, side: "base" | "cand") =>
    rows.reduce((a, r) => ({ k: a.k + (r[side]?.k ?? 0), n: a.n + (r[side]?.n ?? 0) }), { k: 0, n: 0 });
  const first = shared(bt[have[0].id]!.data!.rows);
  const bars: Bar[] = [
    { label: "Checkpoint", ...sum(first, "cand"), me: true },
    ...have.map((b) => ({ label: b.label, ...sum(shared(bt[b.id]!.data!.rows), "base") })),
  ];
  const onlyMe = bt[have[0].id]!.data!.rows.filter((r) => r.cand?.n && !r.base?.n).length;
  return (
    <section className="rounded-xl border p-4">
      <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
        <span className="text-sm font-medium">So với Behaviour Tree trên cùng trial</span>
        <span className="text-xs text-muted-foreground">
          {first.length} kịch bản · {bars[0].n} trial{onlyMe ? ` · ${onlyMe} kịch bản lỗi cài chỉ checkpoint chạy` : ""}
        </span>
      </div>
      <div className="mt-3 grid grid-cols-[auto_minmax(0,1fr)_44px_52px] items-center gap-x-2 gap-y-1.5 text-xs">
        {bars.map((b) => (
          <div key={b.label} className="contents">
            <span className={cn("whitespace-nowrap", b.me ? "font-medium" : "text-muted-foreground")}>{b.label}</span>
            <div className="relative h-2 rounded-full bg-muted">
              <div
                className={cn("absolute inset-y-0 left-0 rounded-full", b.me ? "bg-primary" : "bg-muted-foreground/40")}
                style={{ width: `${b.n ? (b.k / b.n) * 100 : 0}%` }}
              />
            </div>
            <span className="text-right font-mono tabular-nums">{b.n ? Math.round((b.k / b.n) * 100) : 0}%</span>
            <span className="text-right font-mono text-muted-foreground tabular-nums">
              {b.k}/{b.n}
            </span>
          </div>
        ))}
      </div>
    </section>
  );
}
