import Link from "next/link";

import { Button, Notice, PageHeader, Tag } from "@/components/app";
import { MiniChain } from "@/components/CheckChain";
import { api, errorMessage } from "@/lib/api/client";
import { buildProgress, loadEvalData } from "@/lib/evalProgress";
import { formatInt, formatNumber, modelHref } from "@/lib/format";

/**
 * Màn Lượt huấn luyện: 9 cột gọn còn 6. Số bước, batch, giờ chạy gộp một ô; ô
 * checkpoint hiện checkpoint cuối của run cùng dải chuỗi thu gọn, để thấy run này đã ra được gì qua chuỗi kiểm tra.
 */
export const dynamic = "force-dynamic";

export default async function TrainingRunsPage() {
  const [runs, evalData, modelList] = await Promise.all([
    api.GET("/api/runs").catch(() => ({
      data: undefined,
      error: { detail: "Không kết nối được backend: kiểm tra BACKEND_URL và backend đang chạy" },
    })),
    loadEvalData(),
    api.GET("/api/models").catch(() => ({ data: undefined })),
  ]);
  const progress = buildProgress(evalData);
  // Không lấy được danh sách model thì vẫn dẫn link như trước (null = không biết).
  const models = modelList.data ? new Set(modelList.data.map((m) => m.id)) : null;

  return (
    <section>
      <PageHeader
        title="Lượt huấn luyện"
        subtitle="Loss giảm chưa có nghĩa robot làm được: mỗi checkpoint vẫn phải qua chuỗi kiểm tra và người duyệt."
        actions={
          <Button kind="primary" href="/jobs/new">
            Chạy huấn luyện mới
          </Button>
        }
      />

      {runs.error ? (
        <Notice tone="error">{errorMessage(runs.error)}</Notice>
      ) : !runs.data || runs.data.length === 0 ? (
        <Notice>Chưa có lần huấn luyện nào. Chạy job ở Hàng chờ; lượt mới hiện ở đây sau khi lập chỉ mục.</Notice>
      ) : (
        <div className="table-wrap">
          <table className="table">
            <thead>
              <tr>
                <th>Run</th>
                <th>Dataset</th>
                <th>Bước · batch · giờ</th>
                <th>Loss đầu → cuối</th>
                <th>Checkpoint cuối</th>
                <th>Trạng thái</th>
              </tr>
            </thead>
            <tbody>
              {runs.data.map((run) => {
                const ckpts = run.checkpoints ?? [];
                const last = run.last_checkpoint ?? ckpts.at(-1);
                const lastId = last ? `${run.id}/${last}` : null;
                // Chỉ dẫn link khi checkpoint đã thành model trong chỉ mục (có pretrained_model); đang ghi dở thì chưa có.
                const known = lastId != null && (models === null || models.has(lastId));
                const p = lastId ? progress.get(lastId) : undefined;
                return (
                  <tr key={run.id}>
                    <td>
                      <Link href={`/training/${encodeURIComponent(run.id)}`} className="mono font-medium">
                        {run.id}
                      </Link>
                      <div className="muted-inline">{run.model_type ?? "—"}</div>
                    </td>
                    <td className="mono">{run.dataset_id ?? "—"}</td>
                    <td className="text-sm tabular-nums">
                      {formatInt(run.steps)} · {run.batch_size ?? "—"}
                      <div className="muted-inline">{run.wall_hours != null ? `${formatNumber(run.wall_hours)} giờ` : "—"}</div>
                    </td>
                    <td className="mono">
                      {formatNumber(run.loss_first, 3)} → {formatNumber(run.final_loss, 3)}
                    </td>
                    <td className="min-w-48">
                      {lastId ? (
                        <div className="grid gap-1.5">
                          <span className="text-sm">
                            {known ? (
                              <Link href={modelHref(lastId)} className="mono">
                                {last}
                              </Link>
                            ) : (
                              <span className="mono" title="Checkpoint chưa có trong chỉ mục model">
                                {last}
                              </span>
                            )}
                            {ckpts.length > 1 ? <span className="text-muted-foreground"> · {ckpts.length} checkpoint</span> : null}
                          </span>
                          {p ? <MiniChain progress={p} /> : null}
                        </div>
                      ) : (
                        <span className="text-sm text-muted-foreground">Chưa có</span>
                      )}
                    </td>
                    <td>{run.finished ? <Tag tone="pass">Xong</Tag> : <Tag tone="info">Chưa xong</Tag>}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
