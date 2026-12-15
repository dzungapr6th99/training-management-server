import Link from "next/link";

import { Notice, PageHeader, Tag } from "@/components/app";
import { BucketFilter } from "@/components/BucketFilter";
import { BUCKET, type Bucket, bucketOf, headlineClass, MiniChain } from "@/components/CheckChain";
import { EvalDataNotice } from "@/components/EvalDataNotice";
import type { Schema } from "@/lib/api/client";
import { buildProgress, loadEvalData, type Progress } from "@/lib/evalProgress";
import { formatDateTime } from "@/lib/format";
import { decisionLabel, reviewHref } from "@/lib/review";
import { cn } from "@/lib/utils";

/**
 * Màn Duyệt: hàng việc của Reviewer. Checkpoint quyết được lên trước, rồi bị chặn, rồi còn thiếu bước. Mỗi dòng
 * có dải chuỗi thu gọn, câu kết luận và quyết định gần nhất. Dữ liệu từ `lib/evalProgress`, không thêm API.
 */
export const dynamic = "force-dynamic";

const BASE = "/review";

export default async function ReviewQueuePage({
  searchParams,
}: {
  searchParams: Promise<Record<string, string | string[] | undefined>>;
}) {
  const sp = await searchParams;
  const want = typeof sp.loc === "string" && sp.loc in BUCKET ? (sp.loc as Bucket) : null;
  const data = await loadEvalData();
  const progress = buildProgress(data);

  const rows = data.queue
    .map((item) => {
      const p = progress.get(item.model_id);
      return p ? { item, p, bucket: bucketOf(p) } : null;
    })
    .filter((r): r is NonNullable<typeof r> => r !== null)
    .sort(
      (a, b) =>
        BUCKET[a.bucket].order - BUCKET[b.bucket].order ||
        (b.p.lastActivity ?? "").localeCompare(a.p.lastActivity ?? ""),
    );
  const counts = new Map<Bucket, number>();
  for (const r of rows) counts.set(r.bucket, (counts.get(r.bucket) ?? 0) + 1);
  const shown = want ? rows.filter((r) => r.bucket === want) : rows;
  const toDecide = counts.get("decide") ?? 0;
  // Người duyệt thấy trước việc của mình (chờ quyết định, đã quyết định); checkpoint còn đang kiểm tra thì gập lại.
  const ready = rows.filter((r) => r.bucket === "decide" || r.bucket === "done");
  const inProgress = rows.filter((r) => r.bucket !== "decide" && r.bucket !== "done");

  return (
    <section>
      <PageHeader
        title="Duyệt"
        subtitle="Quyết định checkpoint nào được thử trên robot thật. Duyệt chỉ ghi quyết định, không gửi lệnh tới robot."
      />

      {rows.length > 0 ? (
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <p className="text-sm text-pretty text-muted-foreground">
            {toDecide > 0 ? (
              <>
                <span className="font-semibold text-foreground tabular-nums">{toDecide}</span> checkpoint đã qua đủ các
                bước, đang chờ bạn quyết định.
              </>
            ) : counts.get("done") === rows.length ? (
              "Mọi checkpoint đều đã có quyết định."
            ) : (
              "Chưa có checkpoint nào qua đủ các bước. Các checkpoint dưới đây vẫn mở được để xem bằng chứng."
            )}
          </p>
          <div data-tour="filter"><BucketFilter base={BASE} active={want} total={rows.length} counts={counts} /></div>
        </div>
      ) : null}

      <EvalDataNotice error={data.error} />
      {rows.length === 0 ? (
        data.error ? null : <Notice>Chưa có checkpoint. Checkpoint xuất hiện ở đây sau khi job huấn luyện tạo ra nó.</Notice>
      ) : shown.length === 0 ? (
        <Notice>
          Không còn checkpoint nào ở mục này. <Link href={BASE}>Xem tất cả</Link>
        </Notice>
      ) : (
        <div data-tour="list">
          {want ? (
            <QueueList rows={shown} />
          ) : ready.length > 0 ? (
            <QueueList rows={ready} />
          ) : null}
          {!want && inProgress.length > 0 ? (
            <details className="group mt-4 rounded-xl border bg-card shadow-xs" open={ready.length === 0 && inProgress.length <= 3}>
              <summary className="cursor-pointer list-none px-4 py-2.5 text-sm font-medium text-muted-foreground select-none hover:text-foreground">
                <span className="mr-1.5 inline-block transition-transform group-open:rotate-90">›</span>
                {inProgress.length} checkpoint còn đang kiểm tra, chưa tới lượt duyệt
              </summary>
              <div className="border-t p-2">
                <QueueList rows={inProgress} />
              </div>
            </details>
          ) : null}
        </div>
      )}
    </section>
  );
}

type QueueRow = { item: Schema<"ReviewQueueItem">; p: Progress; bucket: Bucket };

function QueueList({ rows }: { rows: QueueRow[] }) {
  return (
    <ul className="divide-y rounded-xl border bg-card shadow-xs">
      {rows.map(({ item, p, bucket }) => {
        const latest = item.latest ? decisionLabel(item.latest.decision) : null;
        return (
          <li
            key={item.model_id}
            className="grid gap-x-6 gap-y-3 px-4 py-3.5 md:grid-cols-[minmax(12rem,1.2fr)_auto_minmax(12rem,1fr)_auto] md:items-center"
          >
            <div className="min-w-0">
              <Link href={reviewHref(item.model_id)} className="mono font-medium break-all">
                {item.model_id}
              </Link>
              <div className="muted-inline">
                {[item.robot_id, item.dataset_id].filter(Boolean).join(" · ") || "—"}
              </div>
            </div>
            <MiniChain progress={p} />
            <div className="min-w-0 text-sm">
              <div
                className={cn(
                  "font-medium",
                  headlineClass(p),
                )}
              >
                {p.headline}
              </div>
              {latest && item.latest ? (
                <div className="mt-0.5 flex flex-wrap items-center gap-1.5 text-xs text-muted-foreground">
                  <Tag tone={latest.tone}>{latest.label}</Tag>
                  {item.latest.reviewer} · {formatDateTime(item.latest.at)}
                </div>
              ) : (
                <div className="mt-0.5 text-xs text-muted-foreground">Chưa có quyết định</div>
              )}
            </div>
            <Link
              href={reviewHref(item.model_id)}
              className={cn(
                "justify-self-start rounded-md px-3 py-1.5 text-sm font-medium hover:no-underline md:justify-self-end",
                bucket === "decide"
                  ? "bg-primary text-primary-foreground hover:bg-primary/90"
                  : "text-primary hover:bg-muted max-md:-ml-3",
              )}
            >
              {bucket === "decide" ? "Quyết định" : "Xem bằng chứng"}
            </Link>
          </li>
        );
      })}
    </ul>
  );
}
