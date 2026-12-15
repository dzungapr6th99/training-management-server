import Link from "next/link";

import { ALL, FilterSelect, Notice, PageHeader, Tag } from "@/components/app";
import { Button } from "@/components/ui/button";
import { api, errorMessage } from "@/lib/api/client";
import { label, PROTOCOL_LEVEL, protocolHref, reportHref, reportStatus } from "@/lib/evalReport";
import { formatDateTime, modelHref } from "@/lib/format";

/**
 * Báo cáo đánh giá theo protocol nhiễu (FR3, spec 003): danh sách, lọc theo task / model.
 * Danh sách không hiện tỉ lệ suite chuẩn vì `EvalReportSummary` không có số lần thử; tỉ lệ kèm n và Wilson ở trang chi tiết.
 */
export const dynamic = "force-dynamic";

const offline = { detail: "Không kết nối được backend: kiểm tra BACKEND_URL và backend đang chạy" };

function pick(value: string | string[] | undefined): string | undefined {
  const v = Array.isArray(value) ? value[0] : value;
  return v && v !== ALL ? v : undefined;
}

export default async function EvalReportsPage({
  searchParams,
}: {
  searchParams: Promise<Record<string, string | string[] | undefined>>;
}) {
  const sp = await searchParams;
  const task = pick(sp.task);
  const model = pick(sp.model);

  const [all, filtered, protocols] = await Promise.all([
    api.GET("/api/eval-reports").catch(() => ({ data: undefined, error: offline })),
    api
      .GET("/api/eval-reports", { params: { query: { task_id: task, model_id: model } } })
      .catch(() => ({ data: undefined, error: offline })),
    api.GET("/api/eval-protocols").catch(() => ({ data: undefined, error: offline })),
  ]);
  const error = all.error ?? filtered.error;
  const rows = filtered.data ?? [];
  const tasks = [...new Set((all.data ?? []).map((r) => r.task_id))].sort();
  const models = [...new Set((all.data ?? []).map((r) => r.model_id))].sort();

  return (
    <section>
      <PageHeader
        title="Báo cáo độ bền"
        subtitle="Đánh giá checkpoint dưới nhiễu ảnh, tín hiệu, độ trễ và điều kiện cảnh để tìm mảng model yếu."
        crumbs={[{ label: "Lượt đánh giá", href: "/evals" }, { label: "Báo cáo độ bền" }]}
      />

      <Notice tone="info">
        Kết quả trong sim, không suy ra tỉ lệ ngoài thật. Báo cáo ở mức sàng lọc dùng để tìm mảng yếu, chưa đủ lần thử để
        kết luận.
      </Notice>

      {protocols.data && protocols.data.length > 0 ? (
        <p className="muted mb-3">
          Protocol của tác vụ:{" "}
          {protocols.data.map((p, i) => (
            <span key={p.task_id}>
              {i > 0 ? " · " : ""}
              <Link href={protocolHref(p.task_id)}>{p.task_id}</Link>
              {p.valid ? "" : " (không hợp lệ)"}
            </span>
          ))}
        </p>
      ) : null}

      <form className="mb-4 flex flex-wrap items-end gap-3" method="get">
        <FilterSelect name="task" label="Tác vụ" value={task} options={tasks.map((v) => ({ value: v, label: v }))} />
        <FilterSelect
          name="model"
          label="Model"
          value={model}
          className="min-w-72"
          options={models.map((v) => ({ value: v, label: v }))}
        />
        <Button variant="outline" size="sm" type="submit">
          Lọc
        </Button>
      </form>

      {error ? (
        <Notice tone="error">{errorMessage(error)}</Notice>
      ) : rows.length === 0 ? (
        <Notice>
          Chưa có báo cáo nào. Báo cáo được tạo khi gửi job đánh giá theo protocol (`POST /api/jobs/eval`); nằm ở
          `results/evalproto/` trong thư mục dữ liệu.
        </Notice>
      ) : (
        <div className="table-wrap">
          <table className="table">
            <thead>
              <tr>
                <th>Báo cáo</th>
                <th>Tác vụ</th>
                <th>Model</th>
                <th>Mức</th>
                <th>Trạng thái</th>
                <th className="num">Suite xong</th>
                <th>Protocol</th>
                <th>Tạo lúc</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => {
                const s = reportStatus(r.status);
                return (
                  <tr key={r.report_id}>
                    <td className="mono">
                      <Link href={reportHref(r.report_id)}>{r.report_id}</Link>
                    </td>
                    <td className="mono">
                      <Link href={protocolHref(r.task_id)}>{r.task_id}</Link>
                    </td>
                    <td className="mono">
                      {r.model_id.includes("/") ? <Link href={modelHref(r.model_id)}>{r.model_id}</Link> : r.model_id}
                    </td>
                    <td className="whitespace-nowrap">{label(PROTOCOL_LEVEL, r.level)}</td>
                    <td>
                      <Tag tone={s.tone}>{s.label}</Tag>
                    </td>
                    <td className="num mono">
                      {r.suites_done}/{r.suites_total}
                    </td>
                    <td className="mono">v{r.protocol_version}</td>
                    <td className="mono whitespace-nowrap">{formatDateTime(r.created)}</td>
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
