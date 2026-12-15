import Link from "next/link";
import { notFound } from "next/navigation";

import { Notice, PageHeader, Tag } from "@/components/app";
import { headlineClass, MiniChain } from "@/components/CheckChain";
import { EpisodeSamples } from "@/components/EpisodeSamples";
import { Section } from "@/components/EvidenceSection";
import { TrainingCharts } from "@/components/TrainingCharts";
import { OwnerPanel } from "@/components/OwnerPanel";
import { SplitTable } from "@/components/SplitTable";
import { api, errorMessage } from "@/lib/api/client";
import { buildProgress, loadEvalData } from "@/lib/evalProgress";
import { formatInt, formatNumber, modelHref, statusLabel } from "@/lib/format";
import { cn } from "@/lib/utils";

/**
 * Trang một lượt huấn luyện. Thông số chính gọn thành một dòng dưới tiêu đề; đường loss lên đầu; checkpoint
 * hiện dải chuỗi + kết luận; đánh giá của run đặt train cạnh unseen theo từng checkpoint. Mẫu dữ liệu huấn luyện và
 * thông số phụ (khởi tạo, bộ nhớ, log) dời xuống cuối.
 */
export const dynamic = "force-dynamic";

const offline = { detail: "Không kết nối được backend: kiểm tra BACKEND_URL và backend đang chạy" };

export default async function RunDetailPage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  const runId = decodeURIComponent(id);
  const [run, metrics, evalData] = await Promise.all([
    api
      .GET("/api/runs/{run_id}", { params: { path: { run_id: runId } } })
      .catch(() => ({ data: undefined, error: offline, response: undefined })),
    api
      .GET("/api/runs/{run_id}/metrics", { params: { path: { run_id: runId } } })
      .catch(() => ({ data: undefined, error: offline })),
    loadEvalData(),
  ]);
  if (run.response?.status === 404) notFound();

  const crumbs = [{ label: "Lượt huấn luyện", href: "/training" }, { label: runId }];
  if (run.error || !run.data) {
    return (
      <section>
        <PageHeader title={runId} crumbs={crumbs} />
        <Notice tone="error">{errorMessage(run.error)}</Notice>
      </section>
    );
  }
  const r = run.data;
  const models = r.models ?? [];
  const evals = r.evals ?? [];
  const progress = buildProgress(evalData);

  return (
    <section>
      <PageHeader title={r.id} subtitle={`${r.model_type ?? "—"} trên ${r.dataset_id ?? "—"}`} crumbs={crumbs} />
      <p className="-mt-3 mb-5 flex flex-wrap items-center gap-x-4 gap-y-1 text-sm text-muted-foreground tabular-nums">
        {r.finished ? <Tag tone="pass">Xong</Tag> : <Tag tone="info">Chưa xong</Tag>}
        <span>
          <span className="font-medium text-foreground">{formatInt(r.steps)}</span> bước · batch {r.batch_size ?? "—"}
        </span>
        <span>
          Loss <span className="font-medium text-foreground">{formatNumber(r.loss_first, 3)}</span> →{" "}
          <span className="font-medium text-foreground">{formatNumber(r.final_loss, 3)}</span>
        </span>
        <span>{r.wall_hours != null ? `${formatNumber(r.wall_hours)} giờ` : "—"}</span>
      </p>
      <OwnerPanel kind="run" id={r.id} />

      <Section title="Số liệu huấn luyện">
        {metrics.error ? (
          <Notice tone="error">{errorMessage(metrics.error)}</Notice>
        ) : (
          <TrainingCharts
            initial={metrics.data ?? null}
            runId={runId}
            checkpoints={models.flatMap((m) =>
              m.checkpoint && /^\d+$/.test(m.checkpoint) ? [{ step: Number(m.checkpoint), label: m.checkpoint }] : [],
            )}
          />
        )}
      </Section>

      <Section title="Checkpoint">
        {models.length === 0 ? (
          <p className="text-sm text-muted-foreground">Run chưa có checkpoint trong chỉ mục.</p>
        ) : (
          <ul className="divide-y rounded-xl border bg-card shadow-xs">
            {models.map((m) => {
              const p = progress.get(m.id);
              return (
                <li
                  key={m.id}
                  className="grid gap-x-6 gap-y-2 px-4 py-3 sm:grid-cols-[minmax(10rem,14rem)_minmax(0,1fr)_auto] sm:items-center"
                >
                  <div className="min-w-0">
                    <Link href={modelHref(m.id)} className="mono font-medium break-all">
                      {m.id}
                    </Link>
                    <div className="muted-inline">
                      {statusLabel(m.status)} · {m.n_evals} lần đánh giá
                      {m.assigned_to?.length ? ` · robot ${m.assigned_to.join(", ")}` : ""}
                    </div>
                  </div>
                  {p ? (
                    <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
                      <MiniChain progress={p} />
                      <span
                        className={cn(
                          "text-xs font-medium",
                          headlineClass(p),
                        )}
                      >
                        {p.headline}
                      </span>
                    </div>
                  ) : (
                    <span className="text-xs text-muted-foreground">Chưa vào chuỗi kiểm tra</span>
                  )}
                  <Link
                    href={`/jobs/new?init=${encodeURIComponent(m.id)}`}
                    className="text-sm font-medium text-primary hover:underline sm:justify-self-end"
                  >
                    Huấn luyện tiếp từ đây
                  </Link>
                </li>
              );
            })}
          </ul>
        )}
      </Section>

      <Section title="Đánh giá của run" meta="Success trong sim, không phải success ngoài robot thật.">
        {evals.length === 0 ? (
          <p className="text-sm text-muted-foreground">Run chưa có kết quả đánh giá.</p>
        ) : (
          <SplitTable label="Checkpoint · level" rows={evals.map((e) => ({ ...e, task_id: e.checkpoint ?? null }))} />
        )}
      </Section>

      {r.dataset_id ? (
        <Section
          title="Dữ liệu huấn luyện"
          meta={`Vài episode của ${r.dataset_id}, rải đều trong dataset: model học bắt chước các chuyển động này.`}
        >
          <EpisodeSamples datasetId={r.dataset_id} />
          <p className="mt-2 text-sm">
            <Link href={`/datasets/${encodeURIComponent(r.dataset_id)}#episodes`}>Xem tất cả episode, kèm state và action</Link>
          </p>
        </Section>
      ) : null}

      <Section title="Thông số khác">
        <dl className="facts">
          <div>
            <dt>Khởi tạo từ</dt>
            <dd className="mono">{r.init ?? "—"}</dd>
          </div>
          <div>
            <dt>Bộ nhớ đỉnh</dt>
            <dd className="mono">{r.peak_mem_gb != null ? `${formatNumber(r.peak_mem_gb)} GB` : "—"}</dd>
          </div>
          <div className="sm:col-span-2">
            <dt>Log</dt>
            <dd className="mono break-all">{r.log ?? "—"}</dd>
          </div>
        </dl>
      </Section>
    </section>
  );
}
