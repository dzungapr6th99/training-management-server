"use client";

import { useState } from "react";

import { Tag } from "@/components/app";
import { cn } from "@/lib/utils";

export type DatasetCoverage = {
  environment?: {
    active_axes: { id: string; label: string }[];
    summary: {
      total_episodes: number;
      full_covered: number;
      full_total: number;
      full_pct: number;
      pairwise_covered: number;
      pairwise_total: number;
      pairwise_pct: number;
      uniformity_pct: number;
    };
    difficulty: { label: string; count: number; pct: number }[];
    top_combinations: { tags: { axis: string; label: string; bucket: string }[]; count: number; pct: number }[];
    missing_combinations: { tags: { axis: string; label: string; bucket: string }[]; count: number }[];
  } | null;
  objects?: { name: string; task_count: number; bins: string[] }[];
};

export function DatasetCoverageSection({ coverage }: { coverage: DatasetCoverage }) {
  const [tab, setTab] = useState<"missing" | "top">("missing");
  const [objQuery, setObjQuery] = useState("");
  const env = coverage.environment;
  const objects = (coverage.objects ?? []).filter((o) =>
    !objQuery.trim() ? true : o.name.toLowerCase().includes(objQuery.trim().toLowerCase()),
  );

  return (
    <div className="grid gap-6">
      {env ? (
        <div className="grid gap-4 rounded-xl border bg-card p-5 shadow-xs">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="m-0 text-base font-semibold">Độ phủ yếu tố môi trường</h3>
              <p className="mt-0.5 text-xs text-muted-foreground">
                Phân tích {env.summary.total_episodes} episode trên {env.active_axes.length} trục đang biến thiên (
                {env.active_axes.map((a) => a.label).join(", ")}).
              </p>
            </div>
          </div>

          <div className="grid gap-3 sm:grid-cols-3">
            <div className="rounded-lg border bg-muted/20 p-3">
              <div className="text-xs text-muted-foreground">Độ phủ tổ hợp ({env.active_axes.length}-wise)</div>
              <div className="mt-1 text-xl font-semibold tabular-nums">
                {env.summary.full_pct}%{" "}
                <span className="text-xs font-normal text-muted-foreground">
                  ({env.summary.full_covered}/{env.summary.full_total} tổ hợp)
                </span>
              </div>
            </div>
            <div className="rounded-lg border bg-muted/20 p-3">
              <div className="text-xs text-muted-foreground">Độ phủ cặp (2-wise)</div>
              <div className="mt-1 text-xl font-semibold tabular-nums">
                {env.summary.pairwise_pct}%{" "}
                <span className="text-xs font-normal text-muted-foreground">
                  ({env.summary.pairwise_covered}/{env.summary.pairwise_total} cặp)
                </span>
              </div>
            </div>
            <div className="rounded-lg border bg-muted/20 p-3">
              <div className="text-xs text-muted-foreground">Độ đồng đều phân phối</div>
              <div className="mt-1 text-xl font-semibold tabular-nums">{env.summary.uniformity_pct}%</div>
            </div>
          </div>

          <div className="grid gap-2">
            <div className="text-xs font-medium text-muted-foreground">Phân tầng độ khó tổ hợp</div>
            <div className="grid gap-2 sm:grid-cols-4">
              {env.difficulty.map((d) => (
                <div key={d.label} className="flex items-center justify-between rounded-lg border px-3 py-2 text-xs">
                  <span>{d.label}</span>
                  <span className="font-mono font-medium tabular-nums">
                    {d.count} ({d.pct}%)
                  </span>
                </div>
              ))}
            </div>
          </div>

          <div className="grid gap-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="text-xs font-medium text-muted-foreground">Bảng thưa tổ hợp</div>
              <div className="flex items-center gap-1 rounded-lg border bg-muted/30 p-0.5 text-xs">
                <button
                  type="button"
                  onClick={() => setTab("missing")}
                  className={cn(
                    "rounded-md px-2.5 py-1",
                    tab === "missing" ? "bg-background font-medium text-foreground shadow-xs" : "text-muted-foreground",
                  )}
                >
                  Bị hổng / Ít mẫu ({env.missing_combinations.length})
                </button>
                <button
                  type="button"
                  onClick={() => setTab("top")}
                  className={cn(
                    "rounded-md px-2.5 py-1",
                    tab === "top" ? "bg-background font-medium text-foreground shadow-xs" : "text-muted-foreground",
                  )}
                >
                  Phủ nhiều nhất ({env.top_combinations.length})
                </button>
              </div>
            </div>

            <div className="grid gap-1.5">
              {(tab === "missing" ? env.missing_combinations : env.top_combinations).map((c, idx) => (
                <div
                  key={idx}
                  className="flex flex-wrap items-center justify-between gap-2 rounded-lg border bg-muted/15 px-3 py-2 text-xs"
                >
                  <div className="flex flex-wrap items-center gap-1.5">
                    {c.tags.map((t) => (
                      <Tag key={t.axis} tone={t.bucket.startsWith("Chuẩn") ? "neutral" : "info"}>
                        {t.label}: {t.bucket}
                      </Tag>
                    ))}
                  </div>
                  <div className="font-mono font-medium tabular-nums">
                    {"pct" in c && typeof c.pct === "number" ? (
                      <span>
                        {c.count} ep ({c.pct}%)
                      </span>
                    ) : (
                      <Tag tone={c.count === 0 ? "fail" : "warn"}>{c.count} ep</Tag>
                    )}
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      ) : null}

      {(coverage.objects ?? []).length > 0 ? (
        <div className="grid gap-3 rounded-xl border bg-card p-5 shadow-xs">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="m-0 text-base font-semibold">Danh sách đối tượng ({coverage.objects?.length ?? 0})</h3>
              <p className="mt-0.5 text-xs text-muted-foreground">
                Các món hàng trích từ câu lệnh tác vụ và danh sách ô kệ xuất hiện.
              </p>
            </div>
            <input
              type="search"
              value={objQuery}
              onChange={(e) => setObjQuery(e.target.value)}
              placeholder="Tìm đối tượng…"
              className="h-8 w-48 rounded-md border bg-background px-2.5 text-xs"
            />
          </div>
          <div className="divide-y rounded-lg border">
            {objects.map((o) => (
              <div key={o.name} className="flex flex-wrap items-center justify-between gap-2 px-3 py-2 text-xs">
                <span className="mono font-medium">{o.name}</span>
                <div className="flex flex-wrap items-center gap-2 text-muted-foreground">
                  <Tag tone="neutral">{o.task_count} biến thể ô</Tag>
                  <span className="mono text-[11px]">{o.bins.join(" · ")}</span>
                </div>
              </div>
            ))}
          </div>
        </div>
      ) : null}
    </div>
  );
}
