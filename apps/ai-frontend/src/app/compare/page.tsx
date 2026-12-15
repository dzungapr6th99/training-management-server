import Link from "next/link";

import { Notice, PageHeader, Tag } from "@/components/app";
import { ModalLink } from "@/components/improve/ImproveDialogs";
import { api } from "@/lib/api/client";
import { OUTCOME, PRIORITY_LABEL, pct, runName } from "@/lib/shelfEval";
import { cn } from "@/lib/utils";

import { ShelfLocalCompare } from "./ShelfLocalCompare";
import { TaskSwitch } from "./TaskSwitch";
import { ParetoChart } from "./ParetoChart";

export const dynamic = "force-dynamic";

const str = (v: string | string[] | undefined) => (typeof v === "string" ? v : undefined);

/**
 * Bước 4: So sánh các checkpoint trên cùng benchmark (chỉ dùng split dev), vẽ biên Pareto và đề xuất theo ưu tiên.
 */
export default async function ComparePage({
  searchParams,
}: {
  searchParams: Promise<Record<string, string | string[] | undefined>>;
}) {
  const sp = await searchParams;
  const priority = (["success", "speed", "memory", "cost"].includes(str(sp.priority) ?? "")
    ? str(sp.priority)
    : "success") as "success" | "speed" | "memory" | "cost";

  if (str(sp.task) === "local")
    return (
      <section>
        <PageHeader
          title="So sánh"
          subtitle="Đối chiếu các checkpoint trên split phát triển (dev): chỉ số nghiệp vụ, biên Pareto, chênh điểm với bản trước."
        />
        <div data-tour="switch"><TaskSwitch base="/compare" local /></div>
        <div data-tour="list"><ShelfLocalCompare priority={priority} threshold={(Number(str(sp.thr)) || 80) / 100} /></div>
      </section>
    );
  const status = await api.GET("/api/shelf/status").catch(() => ({ data: undefined }));
  const benches = (status.data?.benchmarks ?? []).filter((b) => b.splits.dev).map((b) => b.version);
  const benchmark = str(sp.bench) ?? benches.at(-1);

  const cmp = benchmark
    ? await api
        .GET("/api/shelf/compare", { params: { query: { benchmark, priority } } })
        .catch(() => ({ data: undefined }))
    : { data: undefined };
  const data = cmp.data;

  return (
    <section>
      <PageHeader
        title="So sánh"
        subtitle="Đối chiếu các checkpoint trên split phát triển (dev): biên Pareto giữa độ tin cậy, tốc độ suy luận, VRAM và chi phí GPU."
      />
      <div data-tour="switch"><TaskSwitch base="/compare" local={false} /></div>

      {!status.data ? (
        <Notice tone="error">Không đọc được trạng thái đánh giá từ backend (/api/shelf/status).</Notice>
      ) : benches.length === 0 ? (
        <Notice tone="info">
          Chưa có benchmark dev nào. Vào <Link href="/validate">Đánh giá</Link> để sinh benchmark và chạy thử trước.
        </Notice>
      ) : (
        <>
          <div className="mb-4 flex flex-wrap items-center gap-3">
            <div className="flex items-center gap-1.5 text-xs">
              <span className="font-semibold text-muted-foreground">Bộ thử:</span>
              {benches.map((b) => (
                <Link
                  key={b}
                  href={`/compare?bench=${encodeURIComponent(b)}&priority=${priority}`}
                  className={cn(
                    "rounded-full border px-3 py-1 font-mono hover:bg-muted hover:no-underline",
                    b === benchmark && "border-primary/40 bg-primary/8 font-semibold text-foreground",
                  )}
                >
                  {b}
                </Link>
              ))}
            </div>
            <div className="flex items-center gap-1.5 text-xs">
              <span className="font-semibold text-muted-foreground">Ưu tiên đề xuất:</span>
              {Object.entries(PRIORITY_LABEL).map(([k, label]) => (
                <Link
                  key={k}
                  href={`/compare?bench=${encodeURIComponent(benchmark ?? "")}&priority=${k}`}
                  className={cn(
                    "rounded-full border px-3 py-1 hover:bg-muted hover:no-underline",
                    k === priority && "border-primary/40 bg-primary/8 font-semibold text-foreground",
                  )}
                >
                  {label}
                </Link>
              ))}
            </div>
          </div>

          {data?.recommended ? (
            <div className="mb-5">
              <Notice tone="info">
                <strong>Đề xuất ({PRIORITY_LABEL[priority]}):</strong>{" "}
                <span className="font-mono">{data.recommended}</span> — {data.rule}{" "}
                <span className="text-muted-foreground">(Chỉ là gợi ý trên split dev; Người duyệt vẫn quyết định cuối.)</span>
              </Notice>
            </div>
          ) : data?.rule ? (
            <div className="mb-5">
              <Notice tone="warn">{data.rule}</Notice>
            </div>
          ) : null}

          {data && data.rows.length > 0 ? (
            <div className="space-y-6">
              <div data-tour="chart"><ParetoChart rows={data.rows} recommended={data.recommended ?? null} /></div>

              <div data-tour="list" className="overflow-x-auto rounded-xl border">
                <table className="w-full border-collapse text-left text-sm">
                  <thead className="border-b bg-muted/40 text-xs text-muted-foreground">
                    <tr>
                      <th className="px-3 py-2.5">Checkpoint</th>
                      <th className="px-3 py-2.5">Kết luận</th>
                      <th className="px-3 py-2.5">Suite đạt</th>
                      <th className="px-3 py-2.5">Thành công (Wilson 95%)</th>
                      <th className="px-3 py-2.5">Độ bền Δ</th>
                      <th className="px-3 py-2.5">ms / suy luận</th>
                      <th className="px-3 py-2.5">VRAM đỉnh</th>
                      <th className="px-3 py-2.5">GPU-s / đạt</th>
                      <th className="px-3 py-2.5">Hành động</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y">
                    {data.rows.map((r) => {
                      const out = OUTCOME[r.outcome];
                      const isRec = r.label === data.recommended;
                      return (
                        <tr key={r.label} className={isRec ? "bg-primary/5" : undefined}>
                          <td className="px-3 py-2.5 font-mono text-xs">
                            <div className="flex flex-wrap items-center gap-1.5">
                              <span>{runName(r.label)}</span>
                              {r.is_baseline ? <Tag tone="neutral">Mốc</Tag> : null}
                              {isRec ? <Tag tone="pass">Đề xuất</Tag> : null}
                              {r.pareto_speed || r.pareto_vram ? <Tag tone="info">Pareto</Tag> : null}
                            </div>
                            {r.model_type ? (
                              <div className="text-[11px] text-muted-foreground">{r.model_type}</div>
                            ) : null}
                          </td>
                          <td className="px-3 py-2.5">{out ? <Tag tone={out.tone}>{out.label}</Tag> : r.outcome}</td>
                          <td className="px-3 py-2.5 tabular-nums">
                            {r.passed}/{r.supported}
                          </td>
                          <td className="px-3 py-2.5 tabular-nums">
                            {pct(r.overall_rate)}{" "}
                            {r.overall_lo != null && r.overall_hi != null ? (
                              <span className="text-xs text-muted-foreground">
                                [{pct(r.overall_lo)}–{pct(r.overall_hi)}]
                              </span>
                            ) : null}
                          </td>
                          <td className="px-3 py-2.5 tabular-nums">
                            {r.robustness_delta != null ? `${Math.round(r.robustness_delta * 100)} điểm %` : "—"}
                          </td>
                          <td className="px-3 py-2.5 tabular-nums">
                            {r.infer_ms_mean != null ? `${r.infer_ms_mean} ms` : "—"}
                          </td>
                          <td className="px-3 py-2.5 tabular-nums">
                            {r.vram_peak_gib != null ? `${r.vram_peak_gib} GiB` : "—"}
                          </td>
                          <td className="px-3 py-2.5 tabular-nums">
                            {r.gpu_s_per_success != null ? `${r.gpu_s_per_success} s` : "—"}
                          </td>
                          <td className="px-3 py-2.5 text-xs">
                            {!r.is_baseline ? (
                              <div className="flex flex-col gap-1">
                                <ModalLink kind="legacy-improve" benchmark={benchmark ?? ""} model={r.label}>
                                  Phân tích lỗi
                                </ModalLink>
                                <Link href={`/decide`}>Chọn Final Test</Link>
                              </div>
                            ) : (
                              <span className="text-muted-foreground">—</span>
                            )}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          ) : (
            <Notice tone="info">
              Chưa có lượt đánh giá dev nào trên {benchmark}. Chạy ít nhất 1–2 checkpoint ở <Link href="/validate">Đánh giá</Link> để so sánh.
            </Notice>
          )}
        </>
      )}
    </section>
  );
}
