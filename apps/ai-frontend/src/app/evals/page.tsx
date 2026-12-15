import Link from "next/link";

import { Button, Notice, PageHeader } from "@/components/app";
import { BucketFilter } from "@/components/BucketFilter";
import { ChainTable } from "@/components/ChainTable";
import { EvalDataNotice } from "@/components/EvalDataNotice";
import { LiveRefresh } from "@/components/LiveRefresh";
import { BUCKET, type Bucket, bucketOf } from "@/components/CheckChain";
import { buildProgress, hasEvaluation, loadEvalData } from "@/lib/evalProgress";
import { isJobActive } from "@/lib/format";
import { GATE2_HREF } from "@/lib/gate2";

/**
 * Màn Lượt đánh giá: cùng bảng chuỗi với Tổng quan, chỉ gồm checkpoint đã có ít nhất một bước đánh giá. Đoạn
 * giải thích thứ tự dài ở màn cũ được thay bằng chính tiêu đề cột của chuỗi; mới nhất lên trước, lọc theo trạng thái.
 */
export const dynamic = "force-dynamic";

const BASE = "/evals";

export default async function EvalRunsPage({
  searchParams,
}: {
  searchParams: Promise<Record<string, string | string[] | undefined>>;
}) {
  const sp = await searchParams;
  const want = typeof sp.loc === "string" && sp.loc in BUCKET ? (sp.loc as Bucket) : null;
  const data = await loadEvalData();
  const rows = [...buildProgress(data).values()]
    .filter(hasEvaluation)
    .sort((a, b) => (b.lastActivity ?? "").localeCompare(a.lastActivity ?? ""))
    .map((p) => ({ model: p.model, sub: p.task, progress: p, bucket: bucketOf(p) }));
  const counts = new Map<Bucket, number>();
  for (const r of rows) counts.set(r.bucket, (counts.get(r.bucket) ?? 0) + 1);
  const shown = want ? rows.filter((r) => r.bucket === want) : rows;

  return (
    <section>
      <LiveRefresh active={data.jobs.some((j) => isJobActive(j.status))} />
      <PageHeader
        title="Lượt đánh giá"
        subtitle="Checkpoint đã vào chuỗi đánh giá, mỗi bước một cột theo đúng thứ tự chạy. Mới nhất lên trước."
        actions={<Button href="/models">Chọn checkpoint để đánh giá</Button>}
      />

      {rows.length > 0 ? (
        <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
          <p className="text-sm text-pretty text-muted-foreground">
            Kiểm tra tĩnh không đạt thì các bước sau không chạy. Kết quả đều trong sim hoặc trên Jetson, không phải robot
            thật.
          </p>
          <BucketFilter base={BASE} active={want} total={rows.length} counts={counts} />
        </div>
      ) : null}

      <EvalDataNotice error={data.error} />
      {rows.length === 0 ? (
        data.error ? null : <Notice>
          Chưa có lượt đánh giá nào. Mở một checkpoint từ màn <Link href="/models">Model</Link> rồi bấm &quot;Chạy test
          sim&quot;.
        </Notice>
      ) : shown.length === 0 ? (
        <Notice>
          Không còn checkpoint nào ở mục này. <Link href={BASE}>Xem tất cả</Link>
        </Notice>
      ) : (
        <ChainTable rows={shown} showActivity />
      )}

      <p className="mt-4 text-sm text-muted-foreground">
        Xem riêng từng bước: <Link href="/evals/sim">trong sim</Link> · <Link href="/evals/reports">độ bền</Link> ·{" "}
        <Link href={GATE2_HREF}>trên thiết bị</Link> · <Link href="/evals/shopkeeper">FR2 Shopkeeper U8</Link> ·{" "}
        <Link href="/evals/manage">Quản lý eval</Link>.
      </p>
    </section>
  );
}
