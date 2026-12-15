"use client";

import { useState } from "react";

import type { ShelfCompareRow } from "@/lib/shelfEval";

type Axis = "speed" | "memory";

/**
 * Biểu đồ Pareto SVG: trục ngang = độ trễ suy luận (ms) hoặc VRAM đỉnh (GiB) (trái hơn = nhẹ/nhanh hơn);
 * trục dọc = cận dưới Wilson 95% (cao hơn = chắc chắn hơn). Nối các điểm trên biên Pareto.
 */
export function ParetoChart({ rows, recommended }: { rows: ShelfCompareRow[]; recommended: string | null }) {
  const [axis, setAxis] = useState<Axis>("speed");
  const key = axis === "speed" ? "infer_ms_mean" : "vram_peak_gib";
  const paretoFlag = axis === "speed" ? "pareto_speed" : "pareto_vram";
  const pts = rows.filter((r) => r.overall_lo != null && r[key] != null);

  if (pts.length === 0) {
    return (
      <div className="rounded-xl border bg-card p-6 text-sm text-muted-foreground">
        Chưa có số đo {axis === "speed" ? "độ trễ (ms/lần suy luận)" : "VRAM đỉnh (GiB)"} từ các lượt đánh giá policy.
      </div>
    );
  }

  const xs = pts.map((p) => p[key] as number);
  const minX = Math.min(...xs) * 0.85;
  const maxX = Math.max(...xs) * 1.1 + 0.01;
  const W = 560;
  const H = 240;
  const PAD = { l: 48, r: 20, t: 18, b: 36 };
  const iw = W - PAD.l - PAD.r;
  const ih = H - PAD.t - PAD.b;

  const toX = (v: number) => PAD.l + ((v - minX) / (maxX - minX)) * iw;
  const toY = (lo: number) => PAD.t + (1 - Math.max(0, Math.min(1, lo))) * ih;

  const frontier = pts
    .filter((p) => p[paretoFlag])
    .sort((a, b) => (a[key] as number) - (b[key] as number));
  const poly = frontier.map((p) => `${toX(p[key] as number).toFixed(1)},${toY(p.overall_lo!).toFixed(1)}`).join(" ");

  return (
    <div className="rounded-xl border bg-card p-4">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div className="text-sm font-medium">Biên Pareto: Độ tin cậy (Wilson 95% cận dưới) theo {axis === "speed" ? "ms/lần suy luận" : "VRAM đỉnh"}</div>
        <div className="flex gap-1 text-xs">
          <button
            type="button"
            onClick={() => setAxis("speed")}
            className={`rounded-md border px-2.5 py-1 ${axis === "speed" ? "border-primary bg-primary/10 font-semibold" : "text-muted-foreground"}`}
          >
            Tốc độ (ms)
          </button>
          <button
            type="button"
            onClick={() => setAxis("memory")}
            className={`rounded-md border px-2.5 py-1 ${axis === "memory" ? "border-primary bg-primary/10 font-semibold" : "text-muted-foreground"}`}
          >
            VRAM (GiB)
          </button>
        </div>
      </div>

      <svg viewBox={`0 0 ${W} ${H}`} className="w-full max-w-[680px] overflow-visible text-xs">
        {[0, 0.25, 0.5, 0.75, 1].map((t) => {
          const y = toY(t);
          return (
            <g key={t}>
              <line x1={PAD.l} x2={W - PAD.r} y1={y} y2={y} className="stroke-border" strokeDasharray="3 3" />
              <text x={PAD.l - 8} y={y + 4} textAnchor="end" className="fill-muted-foreground text-[10px]">
                {Math.round(t * 100)}%
              </text>
            </g>
          );
        })}
        <text x={PAD.l + iw / 2} y={H - 6} textAnchor="middle" className="fill-muted-foreground text-[10px]">
          {axis === "speed" ? "Độ trễ suy luận (ms — nhỏ hơn là nhanh hơn)" : "VRAM đỉnh (GiB — nhỏ hơn là nhẹ hơn)"}
        </text>
        {frontier.length >= 2 ? (
          <polyline fill="none" stroke="currentColor" strokeWidth={2} className="text-primary/70" points={poly} />
        ) : null}
        {pts.map((p) => {
          const x = toX(p[key] as number);
          const y = toY(p.overall_lo!);
          const isRec = p.label === recommended;
          const onFront = p[paretoFlag];
          return (
            <g key={p.label}>
              <circle
                cx={x}
                cy={y}
                r={isRec ? 7 : onFront ? 5.5 : 4.5}
                className={
                  isRec
                    ? "fill-primary stroke-background stroke-2"
                    : onFront
                      ? "fill-success stroke-background stroke-2"
                      : "fill-muted-foreground/60"
                }
              />
              <text x={x + 8} y={y + 3} className="fill-foreground text-[10px] font-mono">
                {p.label.split("/")[0]}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}
