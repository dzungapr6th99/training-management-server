import Link from "next/link";

import { Notice, PageHeader, SuiteTable, Tag } from "@/components/app";
import { api } from "@/lib/api/client";
import { formatDateTime } from "@/lib/format";
import { OUTCOME, pct, type ShelfSummary } from "@/lib/shelfEval";
import { SUITE_STATE, SUITES, TEST_TRIALS } from "@/lib/shelfSuites";

import { RetireButton } from "./RetireButton";

/**
 * Bước 5 của luồng: kết quả kiểm tra cuối (Final Test) của các checkpoint đã đóng băng, mỗi checkpoint một lần trên một bộ
 * thử; so sánh giữa ứng viên trên cùng bộ thử. Kết luận dùng ngưỡng đã đóng băng, do backend tính. Đây là kết luận trong
 * sim, không duyệt checkpoint: Người duyệt vẫn quyết định ở trang Duyệt.
 * Trên giao diện: Final Test = "kiểm tra cuối", benchmark = "bộ thử", candidate = "checkpoint ứng viên".
 */
export const dynamic = "force-dynamic";

type Row = { model: string; summary: ShelfSummary };

export default async function ResultsPage() {
  const status = await api.GET("/api/shelf/status").catch(() => ({ data: undefined }));
  const st = status.data;
  const rows: Row[] = [];
  for (const f of st?.frozen ?? []) {
    const model = String(f.model_id);
    const r = await api.GET("/api/shelf/evals", { params: { query: { model_id: model } } }).catch(() => ({ data: undefined }));
    const test = (r.data ?? []).find((s) => s.split === "test" && s.benchmark === f.benchmark);
    if (test) rows.push({ model, summary: test });
  }
  const benches = [...new Set(rows.map((r) => r.summary.benchmark))];
  const retired = new Set((st?.benchmarks ?? []).filter((b) => b.retired).map((b) => b.version));
  const pending = (st?.frozen ?? []).filter((f) => !rows.some((r) => r.model === String(f.model_id)));

  return (
    <section>
      <PageHeader
        title="Kết quả"
        subtitle="Kiểm tra cuối trên bộ thử đã khóa, chạy một lần cho mỗi checkpoint đã đóng băng. Đây là kết luận trong sim, không phải chứng nhận triển khai trên robot thật."
      />

      {!st ? (
        <Notice tone="error">Không đọc được trạng thái đánh giá từ backend (/api/shelf/status).</Notice>
      ) : rows.length === 0 && pending.length === 0 ? (
        <Notice>
          Chưa có lần kiểm tra cuối nào. Đóng băng một checkpoint ở bước <Link href="/decide">Quyết định</Link> trước.
        </Notice>
      ) : null}
      {pending.map((f) => (
        <Notice key={String(f.model_id)} tone="info">
          <span className="font-mono">{String(f.model_id)}</span> đã đóng băng lúc {formatDateTime(String(f.frozen_at))}, đang
          chờ hoặc đang chạy kiểm tra cuối (job #{String(f.job_id)}).
        </Notice>
      ))}

      {benches.map((b) => {
        const group = rows.filter((r) => r.summary.benchmark === b);
        return (
          <div key={b} className="mt-6 grid gap-6">
            <h2 className="m-0 text-base font-semibold">
              Bộ thử {b} {retired.has(b) ? <Tag tone="neutral">development evidence</Tag> : null}
            </h2>

            {group.length > 1 ? (
              <div className="table-wrap">
                <table className="table">
                  <thead>
                    <tr>
                      <th>Bộ thử</th>
                      {group.map((r) => (
                        <th key={r.model} className="font-mono text-xs">
                          {r.model}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {SUITES.map((s) => (
                      <tr key={s.id}>
                        <td title={s.en}>
                          <span className="mono">{s.id}</span> {s.name}
                        </td>
                        {group.map((r) => {
                          const x = r.summary.suites.find((y) => y.suite === s.key);
                          const v = SUITE_STATE[x?.state ?? "unsupported"];
                          return (
                            <td key={r.model} className="text-sm tabular-nums">
                              <Tag tone={v.tone}>{v.label}</Tag>
                              {x && x.n > 0 ? <span className="muted-inline block">{`${x.k}/${x.n} · ${pct(x.rate)}`}</span> : null}
                            </td>
                          );
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : null}

            {group.map((r) => {
              const o = OUTCOME[r.summary.outcome];
              const f = r.summary.frozen ?? {};
              return (
                <div key={r.model} className="grid gap-3 rounded-xl border bg-card p-4 shadow-xs">
                  <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
                    <span className="font-mono text-sm font-semibold">{r.model}</span>
                    <Tag tone={o.tone}>{o.label}</Tag>
                    <span className="text-sm text-muted-foreground">
                      {r.summary.passed}/{r.summary.supported} bộ thử đạt · ngưỡng {pct(r.summary.threshold)} ·{" "}
                      {r.summary.records} cảnh
                    </span>
                  </div>
                  <p className="m-0 text-xs text-muted-foreground">
                    Đóng băng {f.frozen_at ? formatDateTime(String(f.frozen_at)) : "—"}
                    {f.user ? ` bởi ${String(f.user)}` : ""}
                    {f.reason ? ` · lý do: “${String(f.reason)}”` : ""}
                  </p>
                  <SuiteTable summary={r.summary} />
                </div>
              );
            })}

            {!retired.has(b) ? <RetireButton version={b} /> : null}
          </div>
        );
      })}

      <details className="group mt-10 rounded-xl border">
        <summary className="cursor-pointer px-4 py-3 text-sm font-medium">Các kết luận có thể có và bộ thử kiểm tra cuối</summary>
        <div className="grid gap-8 border-t px-4 py-4 lg:grid-cols-2">
          <ul className="m-0 grid gap-2 p-0">
            {Object.values(OUTCOME).map((o) => (
              <li key={o.label} className="flex items-start gap-3 text-sm">
                <span className="w-40 shrink-0">
                  <Tag tone={o.tone} className="mt-0.5">
                    {o.label}
                  </Tag>
                </span>
                <span className="text-muted-foreground">{o.text}</span>
              </li>
            ))}
          </ul>
          <div className="max-w-prose text-sm text-muted-foreground">
            <p className="mt-0">
              Bộ thử do hệ thống sinh, có phiên bản và đã khóa: seed từ 100 000, các giá trị ở hai đầu trục (0–10, 90–100).
              Đề xuất của Đạt là {TEST_TRIALS} cảnh mỗi bộ thử; mỗi checkpoint chỉ chạy kiểm tra cuối một lần trên một bộ thử.
            </p>
            <p>
              Chỉ so được các checkpoint (ACT, SmolVLA, TurboVLA) khi chúng chạy trên cùng bộ thử. Kết quả ở bước Đánh giá
              không tự thành Đạt ở đây.
            </p>
          </div>
        </div>
      </details>
    </section>
  );
}
