import Link from "next/link";
import { notFound } from "next/navigation";

import { Notice, PageHeader, Tag } from "@/components/app";
import { api, errorMessage } from "@/lib/api/client";
import { FACTOR_GROUP, FACTOR_WHERE, formatRanges, label, SUITE_KIND } from "@/lib/evalReport";

/**
 * Protocol đánh giá theo nhiễu của một task (FR3, spec 003 US1; report 003 §7 mục 2).
 * Dải train / đệm / OOD là giá trị thật do backend suy từ quy tắc phân vị; lỗi / cảnh báo của protocol hiện nguyên câu.
 */
export const dynamic = "force-dynamic";

const offline = { detail: "Không kết nối được backend: kiểm tra BACKEND_URL và backend đang chạy" };

export default async function EvalProtocolPage({ params }: { params: Promise<{ task: string }> }) {
  const { task } = await params;
  const taskId = decodeURIComponent(task);
  const res = await api
    .GET("/api/eval-protocols/{task_id}", { params: { path: { task_id: taskId } } })
    .catch(() => ({ data: undefined, error: offline, response: undefined }));
  if (res.response?.status === 404) notFound();

  const crumbs = [
    { label: "Lượt đánh giá", href: "/evals" },
    { label: "Báo cáo độ bền", href: "/evals/reports" },
    { label: `protocol · ${taskId}` },
  ];
  if (res.error || !res.data) {
    return (
      <section>
        <PageHeader title={`Protocol · ${taskId}`} crumbs={crumbs} />
        <Notice tone="error">{errorMessage(res.error)}</Notice>
      </section>
    );
  }

  const p = res.data;
  const factors = p.factors ?? [];
  const issues = p.issues ?? [];
  const suites = p.suites ?? [];
  const categorical = p.categorical_suites ?? [];

  return (
    <section>
      <PageHeader
        title={`Protocol nhiễu · ${p.task_id}`}
        subtitle={`Phiên bản ${p.version} · ${factors.length} yếu tố · ${suites.length} suite · sim ${p.sim.script}`}
        crumbs={crumbs}
        actions={
          <Link className="inline-flex h-9 items-center rounded-lg border bg-background px-3.5 text-sm font-medium shadow-xs hover:bg-muted hover:no-underline" href={`/evals/reports?task=${encodeURIComponent(p.task_id)}`}>
            Báo cáo của task này
          </Link>
        }
      />

      {p.sim.kind === "demo" ? (
        <Notice tone="warn">
          Protocol đang chạy bằng bản sim demo (chưa đồng nhất với sim gốc của task); kết quả phải đọc kèm cảnh báo này.
        </Notice>
      ) : null}
      {issues.map((i) => (
        <Notice key={`${i.code}-${i.factor ?? ""}`} tone={i.level === "error" ? "error" : "warn"}>
          {i.factor ? <strong className="mono">{i.factor}: </strong> : null}
          {i.reason}. Bước nên làm: {i.next_step}.
        </Notice>
      ))}

      <dl className="facts">
        <div>
          <dt>Kiểm protocol</dt>
          <dd>{p.valid ? <Tag tone="pass">Hợp lệ</Tag> : <Tag tone="fail">Không hợp lệ: không gửi được job đánh giá</Tag>}</dd>
        </div>
        <div>
          <dt>Sim</dt>
          <dd className="mono">
            {p.sim.script} · {p.sim.kind === "demo" ? "bản demo" : "bản gốc"}
          </dd>
        </div>
        <div>
          <dt>Yếu tố sim làm được</dt>
          <dd className="mono">{p.sim.supports?.length ? p.sim.supports.join(", ") : "chưa có"}</dd>
        </div>
        <div>
          <dt>Câu lệnh</dt>
          <dd>{p.uses_language ? "có suite câu lệnh" : "không áp dụng"}</dd>
        </div>
      </dl>

      <h2>Yếu tố liên tục</h2>
      {factors.length === 0 ? (
        <Notice>Protocol chưa khai báo yếu tố nào.</Notice>
      ) : (
        <div className="table-wrap">
          <table className="table">
            <thead>
              <tr>
                <th>Yếu tố</th>
                <th>Nhóm</th>
                <th>Áp ở đâu</th>
                <th>Khoảng khả thi · chuẩn</th>
                <th>Dải train</th>
                <th>Dải OOD</th>
                <th>Căn cứ</th>
              </tr>
            </thead>
            <tbody>
              {factors.map(({ factor: f, band, supported }) => (
                <tr key={f.name}>
                  <td>
                    <span className="mono">{f.name}</span>
                    <div className="muted-inline">
                      {f.scale === "log" ? "thang log" : "thang tuyến tính"} · {f.sides === "one" ? "một phía" : "hai phía"}
                    </div>
                  </td>
                  <td>
                    {label(FACTOR_GROUP, f.group)} · {f.common ? "chung" : "riêng task"}
                  </td>
                  <td>
                    {label(FACTOR_WHERE, f.where)}
                    {f.approximates ? <div className="muted-inline">≈ {f.approximates}</div> : null}
                    {f.where === "sim" && !supported ? <Tag tone="neutral">Sim chưa hỗ trợ</Tag> : null}
                  </td>
                  <td className="mono">
                    {formatRanges([[f.min, f.max]], f.unit ?? "")}
                    <div className="muted-inline">chuẩn {f.nominal}</div>
                  </td>
                  <td className="mono">{formatRanges(band.train)}</td>
                  <td className="mono">{formatRanges(band.ood)}</td>
                  <td className="wrap">{f.basis}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      <p className="footnote">
        Dải theo phân vị của khoảng khả thi: train 25–75, đệm 20–25 và 75–80, OOD 0–20 và 80–100; yếu tố một phía chỉ có
        OOD ở phía khó.
      </p>

      {categorical.length > 0 ? (
        <>
          <h2>Tập giữ lại (yếu tố danh mục)</h2>
          <div className="table-wrap">
            <table className="table">
              <thead>
                <tr>
                  <th>Suite</th>
                  <th>Nhóm</th>
                  <th>Mô tả</th>
                </tr>
              </thead>
              <tbody>
                {categorical.map((c) => (
                  <tr key={c.name}>
                    <td className="mono">{c.name}</td>
                    <td>{label(FACTOR_GROUP, c.group)}</td>
                    <td className="wrap">{c.doc || "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      ) : null}

      <h2>Suite</h2>
      <div className="table-wrap">
        <table className="table">
          <thead>
            <tr>
              <th>Suite</th>
              <th>Loại</th>
              <th>Ghi chú</th>
            </tr>
          </thead>
          <tbody>
            {suites.map((s) => (
              <tr key={s.name}>
                <td className="mono">{s.name}</td>
                <td>{label(SUITE_KIND, s.kind)}</td>
                <td className="wrap">{s.skipped_reason ? `Bỏ qua: ${s.skipped_reason}` : "—"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
