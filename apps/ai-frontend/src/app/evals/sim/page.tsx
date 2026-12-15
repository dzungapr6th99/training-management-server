import Link from "next/link";

import { ALL, FilterSelect, Notice, PageHeader, SuccessRate, Tag } from "@/components/app";
import { Button } from "@/components/ui/button";
import { api, errorMessage } from "@/lib/api/client";
import { EVAL_KIND as KIND_LABEL, formatDateTime, formatNumber } from "@/lib/format";

/**
 * Evals (wireframe T3, bản showcase): kết quả đánh giá trong sim theo level × split.
 * Tỉ lệ và khoảng tin cậy Wilson 95% lấy nguyên từ backend (eval_harness.py), không tính lại.
 * Kết quả cổng 2 (Jetson, p95) ở màn riêng `/evals/gate2`; nút chạy eval chưa làm (survey §10 câu 5 chưa xác định).
 */
export const dynamic = "force-dynamic";

type Filters = { kind?: string; model?: string; task?: string; split?: string };

function pick(value: string | string[] | undefined): string | undefined {
  const v = Array.isArray(value) ? value[0] : value;
  return v && v !== ALL ? v : undefined;
}

function unique(values: (string | null | undefined)[]): string[] {
  return [...new Set(values.filter((v): v is string => !!v))].sort();
}

export default async function EvalsPage({
  searchParams,
}: {
  searchParams: Promise<Record<string, string | string[] | undefined>>;
}) {
  const sp = await searchParams;
  const filters: Filters = {
    kind: (Array.isArray(sp.kind) ? sp.kind[0] : sp.kind) || "eval",
    model: pick(sp.model),
    task: pick(sp.task),
    split: pick(sp.split),
  };
  const kindQuery = filters.kind === ALL ? undefined : filters.kind;

  const offline = { detail: "Không kết nối được backend: kiểm tra BACKEND_URL và backend đang chạy" };
  const [all, filtered] = await Promise.all([
    api.GET("/api/evals").catch(() => ({ data: undefined, error: offline })),
    api
      .GET("/api/evals", { params: { query: { ...filters, kind: kindQuery } } })
      .catch(() => ({ data: undefined, error: offline })),
  ]);
  const error = all.error ?? filtered.error;
  const rows = filtered.data ?? [];
  const options = {
    kind: unique((all.data ?? []).map((r) => r.kind)),
    model: unique((all.data ?? []).map((r) => r.model_id)),
    task: unique((all.data ?? []).map((r) => r.task_id)),
    split: unique((all.data ?? []).map((r) => r.split)),
  };

  // Cột chỉ hiện khi có ít nhất một dòng có giá trị (kết quả hiện tại chưa ghi level / split).
  const showLevel = rows.some((r) => r.level != null);
  const showSplit = rows.some((r) => r.split != null);

  return (
    <section>
      <PageHeader
        title="Đánh giá trong sim"
        subtitle="Bước 1 của lượt đánh giá: chạy trong sim ở điều kiện chuẩn, seed cố định; mỗi tỉ lệ kèm số lần thử và khoảng tin cậy Wilson 95%."
        crumbs={[{ label: "Lượt đánh giá", href: "/evals" }, { label: "Trong sim" }]}
      />

      <p className="muted">
        Đánh giá dưới nhiễu: <Link href="/evals/reports">Báo cáo độ bền →</Link>
      </p>

      <Notice tone="info">
        Đây là success trong sim, không phải success ngoài robot thật. Cột infer_ms đo phía server sim; độ trễ trên
        Jetson xem ở <Link href="/evals/gate2">Kiểm tra trên thiết bị</Link>.
      </Notice>

      <form className="mb-4 flex flex-wrap items-end gap-3" method="get">
        <FilterSelect
          name="kind"
          label="Loại"
          value={filters.kind}
          options={options.kind.map((v) => ({ value: v, label: KIND_LABEL[v] ?? v }))}
        />
        <FilterSelect
          name="model"
          label="Model"
          value={filters.model}
          className="min-w-72"
          options={options.model.map((v) => ({ value: v, label: v }))}
        />
        <FilterSelect name="task" label="Tác vụ" value={filters.task} options={options.task.map((v) => ({ value: v, label: v }))} />
        {options.split.length > 0 ? (
          <FilterSelect name="split" label="Split" value={filters.split} options={options.split.map((v) => ({ value: v, label: v }))} />
        ) : null}
        <Button variant="outline" size="sm" type="submit">
          Lọc
        </Button>
      </form>

      {error ? (
        <Notice tone="error">{errorMessage(error)}</Notice>
      ) : rows.length === 0 ? (
        <Notice>
          Chưa có kết quả đánh giá khớp bộ lọc. Kết quả do eval_harness.py ghi vào results/; lập chỉ mục lại để hiện ở
          đây.
        </Notice>
      ) : (
        <div className="table-wrap">
          <table className="table">
            <thead>
              <tr>
                <th>Model</th>
                <th>Tác vụ</th>
                {showLevel ? <th className="num">Level</th> : null}
                {showSplit ? <th>Split</th> : null}
                <th>Success · Wilson 95% · lần thử</th>
                <th className="num">infer_ms (server)</th>
                <th>Seed</th>
                <th>Chạy lúc</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.tag}>
                  <td>
                    <div className="mono">{r.model_id ?? "—"}</div>
                    <div className="mono text-xs text-muted-foreground">{r.tag}</div>
                  </td>
                  <td className="mono">{r.task_id ?? "—"}</td>
                  {showLevel ? <td className="num">{r.level ?? "—"}</td> : null}
                  {showSplit ? <td>{r.split ?? "—"}</td> : null}
                  <td>
                    <SuccessRate rate={r.rate} lo={r.lo} hi={r.hi} n={r.n} k={r.k} />{" "}
                    {r.wilson_ok === 0 ? <Tag tone="warn">Wilson lệch</Tag> : null}
                  </td>
                  <td className="num mono">{formatNumber(r.infer_ms)}</td>
                  <td className="mono whitespace-nowrap">
                    {r.seed_first ?? "—"}–{r.seed_last ?? "—"}
                  </td>
                  <td className="mono whitespace-nowrap">{formatDateTime(r.started)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
