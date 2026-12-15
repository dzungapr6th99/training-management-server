import Link from "next/link";

import { Notice, Tag, type TagTone } from "@/components/app";
import { ModalLink } from "@/components/improve/ImproveDialogs";
import { api, errorMessage, type Schema } from "@/lib/api/client";
import { PRIORITY_LABEL } from "@/lib/shelfEval";
import { cn } from "@/lib/utils";

import { MiniFunnel } from "../validate/noise-dev/ProgressFunnel";

type Progress = Schema<"Progress">;
/** Tỉ lệ một bước của phễu tiến độ (k/n trên trial có đo cờ đó); "—" khi bản ghi chưa có cờ. */
const stepPct = (p: Progress | null | undefined, key: string) => {
  const s = p?.steps.find((x) => x.key === key);
  return s && s.n ? `${Math.round((s.k / s.n) * 100)}%` : "—";
};

const OUT: Record<string, [TagTone, string]> = {
  pass: ["pass", "Đạt"],
  fail: ["fail", "Không đạt"],
  inconclusive: ["warn", "Cảnh báo"],
};
const pct = (x: number | null | undefined) => (x == null ? "—" : `${Math.round(x * 100)}%`);
const deltaPct = (x: number | null | undefined) => {
  if (x == null) return "—";
  const v = Math.round(x * 100);
  return v > 0 ? `+${v}đ` : `${v}đ`;
};
const PRIORITIES = ["success", "speed", "memory", "cost"] as const;

type CompareRowExt = Schema<"ShelfLocalCompare">["rows"][number] & {
  is_baseline?: boolean;
  vs_classic_bt?: Record<string, number | null> | null;
  vs_hybrid_bt?: Record<string, number | null> | null;
};

/**
 * So sánh các checkpoint của tác vụ telemetry lỗi trên kịch bản dev (spec 008 + ADR-017): chỉ số nghiệp vụ, biên
 * Pareto (tốc độ, VRAM), đề xuất theo ưu tiên, và lối sang bảng chênh điểm từng suite so với checkpoint cha.
 */
export async function ShelfLocalCompare({ priority, threshold }: { priority: string; threshold: number }) {
  const benches = await api.GET("/api/shelf-local/benchmarks").catch(() => ({ data: undefined }));
  const version = (benches.data ?? []).filter((b) => b.split === "dev" && !b.illustrative).at(-1)?.version;
  if (!benches.data) return <Notice tone="error">Không đọc được kịch bản của tác vụ từ backend.</Notice>;
  if (!version) return <Notice>Chưa có kịch bản dev của tác vụ này.</Notice>;
  const res = await api
    .GET("/api/shelf-local/compare", { params: { query: { version, threshold, priority } } })
    .catch(() => ({ data: undefined, error: { detail: "Không gọi được backend" } }));
  if (!res.data) return <Notice tone="error">{errorMessage("error" in res ? res.error : undefined)}</Notice>;
  const data = res.data;
  const q = (id: string) => `version=${version}&model=${encodeURIComponent(id)}&thr=${threshold}`;
  return (
    <>
      <div className="mb-4 flex flex-wrap items-center gap-1.5 text-xs">
        <span className="font-semibold text-muted-foreground">Ưu tiên:</span>
        {PRIORITIES.map((p) => (
          <Link
            key={p}
            href={`/compare?task=local&priority=${p}`}
            className={cn(
              "rounded-full border px-3 py-1 hover:bg-muted hover:no-underline",
              p === priority && "border-primary/40 bg-primary/8 font-semibold text-foreground",
            )}
          >
            {PRIORITY_LABEL[p] ?? p}
          </Link>
        ))}
        <span className="ml-2 text-muted-foreground">
          bộ {version} / dev · ngưỡng {Math.round(threshold * 100)}%
        </span>
      </div>
      {data.recommended ? (
        <Notice tone="info">
          Đề xuất: <strong className="font-mono">{data.recommended}</strong>. {data.rule} Đây chỉ là gợi ý từ số liệu dev; Final
          Test và Người duyệt vẫn quyết định.
        </Notice>
      ) : null}
      {data.rows.length === 0 ? (
        <Notice>Chưa có checkpoint nào chạy Noise Check (Dev) trên {version}.</Notice>
      ) : (
        <div className="overflow-x-auto rounded-xl border">
          <table className="w-full min-w-[980px] text-sm">
            <thead>
              <tr className="border-b text-left text-xs text-muted-foreground">
                <th className="px-3 py-2 font-medium">Checkpoint</th>
                <th className="px-3 py-2 font-medium">Kết luận dev</th>
                <th className="px-3 py-2 font-medium">Suite đạt</th>
                <th className="px-3 py-2 font-medium">Tổng (Wilson 95%)</th>
                <th className="px-3 py-2 font-medium" title="Tỉ lệ trial kẹp đúng món trong ô / kéo được ra khỏi kệ">
                  Giữ đúng · kéo ra
                </th>
                <th className="px-3 py-2 font-medium">Chuẩn / nhiễu / tụt</th>
                <th className="px-3 py-2 font-medium" title="Chênh điểm phần trăm (cảnh chuẩn · tổng) của VLA so với Behaviour Tree và Behaviour Tree + VLM">
                  So với Behaviour Tree
                </th>
                <th className="px-3 py-2 font-medium">ms suy luận (tb · p95)</th>
                <th className="px-3 py-2 font-medium">VRAM</th>
                <th className="px-3 py-2 font-medium">GPU-s / thành công</th>
                <th className="px-3 py-2 font-medium" />
              </tr>
            </thead>
            <tbody>
              {(data.rows as CompareRowExt[]).map((r) => {
                const m = r.metrics;
                const out = OUT[r.outcome] ?? ["neutral", r.outcome];
                const isBase = Boolean(r.is_baseline || r.model_id === "classic_bt" || r.model_id === "hybrid_bt");
                return (
                  <tr
                    key={r.model_id}
                    className={cn(
                      "border-b last:border-0",
                      r.model_id === data.recommended && "bg-primary/5",
                      isBase && "bg-muted/30",
                    )}
                  >
                    <td className="px-3 py-2">
                      <div className="flex items-center gap-1.5 font-mono text-xs">
                        <span>{r.model_id}</span>
                        {isBase ? <Tag tone="info">Mốc đối chứng</Tag> : null}
                      </div>
                      <div className="text-[11px] text-muted-foreground">
                        {r.model_type ?? "?"}
                        {r.parent_model_id ? ` · từ ${r.parent_model_id}` : ""}
                        {r.pareto_speed ? " · Pareto tốc độ" : ""}
                        {r.pareto_vram ? " · Pareto VRAM" : ""}
                      </div>
                    </td>
                    <td className="px-3 py-2">
                      <Tag tone={out[0]}>{out[1]}</Tag>
                    </td>
                    <td className="px-3 py-2 font-mono text-xs">
                      {r.passed}/{r.supported}
                    </td>
                    <td className="px-3 py-2 font-mono text-xs">
                      {m.overall_k}/{m.overall_n} · {pct(m.overall_lo)}–{pct(m.overall_hi)}
                    </td>
                    <td className="px-3 py-2 font-mono text-xs">
                      <span className="inline-flex items-center gap-2">
                        <MiniFunnel p={r.progress} />
                        {stepPct(r.progress, "held_target_in_shelf")} · {stepPct(r.progress, "extracted_target")}
                      </span>
                    </td>
                    <td className="px-3 py-2 font-mono text-xs">
                      {pct(m.nominal_rate)} / {pct(m.perturbed_rate)} /{" "}
                      {m.robustness_delta == null ? "—" : `${Math.round(m.robustness_delta * 100)} điểm`}
                    </td>
                    <td className="px-3 py-2 font-mono text-[11px]">
                      {isBase ? (
                        <span className="text-muted-foreground">Mốc chuẩn</span>
                      ) : (
                        <div className="flex flex-col gap-0.5">
                          <span>
                            BT: {deltaPct(r.vs_classic_bt?.nominal_rate)} · {deltaPct(r.vs_classic_bt?.overall_rate)}
                          </span>
                          <span>
                            BT + VLM: {deltaPct(r.vs_hybrid_bt?.nominal_rate)} · {deltaPct(r.vs_hybrid_bt?.overall_rate)}
                          </span>
                        </div>
                      )}
                    </td>
                    <td className="px-3 py-2 font-mono text-xs">
                      {m.infer_ms_mean ?? "—"} · {m.infer_ms_p95 ?? "—"}
                    </td>
                    <td className="px-3 py-2 font-mono text-xs">{m.vram_peak_gib != null ? `${m.vram_peak_gib} GiB` : "—"}</td>
                    <td className="px-3 py-2 font-mono text-xs">{m.gpu_s_per_success != null ? `${m.gpu_s_per_success} s` : "—"}</td>
                    <td className="px-3 py-2 text-xs">
                      <div className="flex flex-col gap-1">
                        <Link href={`/validate/noise-dev?${q(r.model_id)}`}>Noise Check</Link>
                        {r.parent_model_id ? (
                          <ModalLink kind="regression" version={version} model={r.model_id} threshold={threshold}>
                            Chênh với bản trước
                          </ModalLink>
                        ) : null}
                        {!isBase ? (
                          <ModalLink kind="improve" version={version} model={r.model_id}>
                            Cải thiện
                          </ModalLink>
                        ) : null}
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
      <p className="mt-1 text-xs text-muted-foreground">
        GPU-s / thành công trống khi checkpoint chưa có lượt thành công. Độ tụt = tỉ lệ cảnh chuẩn trừ tỉ lệ gộp các suite
        có nhiễu.
      </p>
    </>
  );
}
