import Link from "next/link";
import { notFound } from "next/navigation";

import { PipelineStepper } from "@/components/PipelineStepper";
import { Button, Notice, PageHeader, Tag } from "@/components/app";
import { api, errorMessage } from "@/lib/api/client";
import { formatDateTime, modelHref } from "@/lib/format";
import { checkStatus, reviewHref } from "@/lib/review";

/**
 * Pipeline của checkpoint (wireframe T7, roadmap mục 4): kiểm tra dữ liệu → cổng 1 → FR3 → cổng 2 → duyệt.
 * Luật dừng ở bước đầu tiên không đạt nằm ở backend (`GET /api/pipeline`); màn này chỉ hiện.
 * Chưa làm (backend chưa có số): thẻ "Training metrics" của cổng 1, phễu checkpoint, danh sách checkpoint dừng ở cổng,
 * kiểm tra chặn nhầm.
 */

const offline = { detail: "Không kết nối được backend: kiểm tra BACKEND_URL và backend đang chạy" };


export async function PipelineView({ modelId }: { modelId: string }) {
  const res = await api
    .GET("/api/pipeline", { params: { query: { model_id: modelId } } })
    .catch(() => ({ data: undefined, error: offline, response: undefined }));
  if (res.response?.status === 404) notFound();

  const crumbs = [{ label: "Model", href: "/models" }, { label: modelId, href: modelHref(modelId) }, { label: "pipeline" }];
  const title = `Pipeline kiểm tra trước robot · ${modelId}`;
  if (res.error || !res.data) {
    return (
      <section>
        <PageHeader title={title} crumbs={crumbs} />
        <Notice tone="error">{errorMessage(res.error)}</Notice>
      </section>
    );
  }

  const pipeline = res.data;
  const stopped = pipeline.steps.find((s) => s.key === pipeline.stopped_at);
  // Kiểm tra cần chú ý: không đạt / cảnh báo / chưa kiểm, của các bước đã chạy.
  const attention = pipeline.steps.flatMap((s) => (s.checks ?? []).filter((c) => c.status !== "pass"));

  return (
    <section>
      <PageHeader
        title={title}
        subtitle="Chuỗi kiểm tra trước robot thật: checkpoint không đạt một bước thì không được thử ở bước sau."
        crumbs={crumbs}
        actions={
          <Button kind="primary" href={reviewHref(modelId)}>
            Xem kiểm tra và duyệt
          </Button>
        }
      />

      <dl className="facts">
        <div>
          <dt>Run</dt>
          <dd className="mono">
            {pipeline.run_id ? (
              <Link href={`/training/${encodeURIComponent(pipeline.run_id)}`}>{pipeline.run_id}</Link>
            ) : (
              "—"
            )}
          </dd>
        </div>
        <div>
          <dt>Dataset</dt>
          <dd className="mono">
            {pipeline.dataset_id ? (
              <Link href={`/datasets/${encodeURIComponent(pipeline.dataset_id)}`}>{pipeline.dataset_id}</Link>
            ) : (
              "—"
            )}
          </dd>
        </div>
        <div>
          <dt>Robot</dt>
          <dd className="mono">
            {pipeline.robot_id ? (
              <Link href={`/robots/${encodeURIComponent(pipeline.robot_id)}`}>{pipeline.robot_id}</Link>
            ) : (
              "—"
            )}
          </dd>
        </div>
        <div>
          <dt>Kiểm tra tĩnh chạy lúc</dt>
          <dd>{formatDateTime(pipeline.gate1_ran_at)}</dd>
        </div>
      </dl>

      <div className="mt-6">
        <PipelineStepper modelId={modelId} current="data" />
      </div>

      {stopped ? (
        <Notice tone="error">
          Dừng ở <strong>{stopped.label}</strong>: các bước sau không được chạy. Sửa các kiểm tra không đạt bên dưới,
          hoặc người duyệt Từ chối / Vượt cảnh báo kèm lý do ở màn duyệt.
        </Notice>
      ) : null}

      <h2>Kiểm tra cần chú ý</h2>
      {attention.length === 0 ? (
        <Notice>Mọi kiểm tra đã chạy đều đạt.</Notice>
      ) : (
        <div className="table-wrap">
          <table className="table checks">
            <thead>
              <tr>
                <th>Kiểm tra</th>
                <th>Kết quả</th>
                <th>Lý do</th>
                <th>Bước nên làm</th>
              </tr>
            </thead>
            <tbody>
              {attention.map((c) => {
                const s = checkStatus(c.status);
                return (
                  <tr key={c.name}>
                    <td>
                      {c.label}
                      <div className="mono muted-inline">{c.name}</div>
                    </td>
                    <td>
                      <Tag tone={s.tone}>{s.label}</Tag>
                    </td>
                    <td className="wrap">{c.reason}</td>
                    <td className="wrap">{c.next_step ?? "—"}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}

      <h2>Quy tắc của chuỗi kiểm tra</h2>
      <ul className="rules">
        <li>Bước không đạt thì các bước sau không được chạy.</li>
        <li>Kiểm tra tĩnh không đạt thì người duyệt không Đồng ý thẳng được: chỉ Từ chối, hoặc Vượt cảnh báo kèm lý do.</li>
        <li>Kiểm tra chưa nối script ghi &quot;Chưa kiểm&quot;, không tính là đạt.</li>
        <li>Duyệt chỉ ghi quyết định, không gửi lệnh tới robot thật.</li>
      </ul>
      <p className="footnote">{pipeline.checker}</p>
    </section>
  );
}
