import { Download, Info } from "lucide-react";
import Link from "next/link";
import { notFound } from "next/navigation";

import { formatDrop } from "@/components/EvalRate";
import { PipelineStepper } from "@/components/PipelineStepper";
import { RateBar } from "@/components/RateBar";
import { formatRate, Notice, PageHeader, Tag } from "@/components/app";
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible";
import { api, errorMessage, type Schema } from "@/lib/api/client";
import {
  FACTOR_GROUP,
  FACTOR_WHERE,
  label,
  PROTOCOL_LEVEL,
  protocolHref,
  reportStatus,
  SIM_KIND,
  SUITE_KIND,
} from "@/lib/evalReport";
import { formatDateTime, modelHref } from "@/lib/format";

/**
 * Chi tiết báo cáo đánh giá theo protocol nhiễu (FR3, spec 003).
 * Mọi số (tỉ lệ, Wilson, mức đổi so với chuẩn, trung bình nhóm, mảng yếu nhất) lấy nguyên từ `GET /api/eval-reports/{id}`;
 * nhãn (minh họa / sim / xấp xỉ 2D / chưa đủ lần thử) và cảnh báo hiện nguyên câu của backend.
 *
 * Bố cục: tóm tắt trước (suite chuẩn, mảng yếu nhất), chi tiết sau (theo nhóm, mọi suite); ghi chú đọc số gộp một khối.
 */
export const dynamic = "force-dynamic";

type Suite = Schema<"EvalSuiteRow">;

const offline = { detail: "Không kết nối được backend: kiểm tra BACKEND_URL và backend đang chạy" };

function Conclusive({ suite, min }: { suite: Suite; min: number }) {
  if (suite.skipped_reason) return <Tag tone="neutral">Bỏ qua</Tag>;
  if (!suite.n) return <Tag tone="neutral">Chưa chạy</Tag>;
  if (!suite.complete) return <Tag tone="info">Đang chạy</Tag>;
  return suite.conclusive ? (
    <Tag tone="pass">Đủ để kết luận</Tag>
  ) : (
    <span title={`Cần ≥ ${min} lần thử mỗi suite`}>
      <Tag tone="warn">Chưa đủ lần thử</Tag>
    </span>
  );
}

function SuiteName({ suite }: { suite: Suite }) {
  return (
    <div className="min-w-0">
      <div className="font-mono text-[0.8125rem]">{suite.suite}</div>
      <div className="text-xs text-muted-foreground">
        {label(SUITE_KIND, suite.kind)}
        {suite.factor ? ` · ${suite.factor}` : ""}
      </div>
    </div>
  );
}

function Card({ title, children, className = "" }: { title: string; children: React.ReactNode; className?: string }) {
  return (
    <div className={`rounded-xl border bg-card p-4 shadow-xs ${className}`}>
      <div className="text-xs font-medium tracking-wide text-muted-foreground uppercase">{title}</div>
      <div className="mt-2">{children}</div>
    </div>
  );
}

export default async function EvalReportPage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  const reportId = decodeURIComponent(id);
  const res = await api
    .GET("/api/eval-reports/{report_id}", { params: { path: { report_id: reportId } } })
    .catch(() => ({ data: undefined, error: offline, response: undefined }));
  if (res.response?.status === 404) notFound();

  const crumbs = [
    { label: "Báo cáo độ bền", href: "/evals/reports" },
    { label: reportId },
  ];
  if (res.error || !res.data) {
    return (
      <section>
        <PageHeader title="Báo cáo đánh giá" crumbs={crumbs} />
        <Notice tone="error">{errorMessage(res.error)}</Notice>
      </section>
    );
  }

  const r = res.data;
  const status = reportStatus(r.status);
  const suites = r.suites ?? [];
  const bySuite = new Map(suites.map((s) => [s.suite, s]));
  const nominal = bySuite.get("nominal");
  const groups = r.groups ?? [];
  const weakest = r.weakest ?? [];
  const warnings = r.warnings ?? [];
  const labels = r.labels ?? [];
  const minConclusive = r.min_conclusive ?? 81;

  return (
    <section>
      <PageHeader
        title={`Báo cáo độ bền · ${r.model_id}`}
        subtitle={`Tác vụ ${r.task_id} · ${r.policy_type ?? "—"} · ${label(PROTOCOL_LEVEL, r.level)} · protocol v${r.protocol_version} · ${formatDateTime(r.created)}`}
        crumbs={crumbs}
        actions={
          <a
            className="inline-flex h-9 items-center gap-2 rounded-lg border bg-background px-3.5 text-sm font-medium text-foreground shadow-xs hover:bg-muted hover:no-underline"
            href={`/api/eval-reports/${encodeURIComponent(r.report_id)}/report.md`}
          >
            <Download className="size-4" aria-hidden /> Tải báo cáo (.md)
          </a>
        }
      />

      {r.model_id.includes("/") ? <PipelineStepper modelId={r.model_id} current="fr3" /> : null}

      {/* Tóm tắt: đọc được trong vài giây */}
      <div className="mb-6 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <Card title="Trạng thái">
          <div className="flex items-center gap-2">
            <Tag tone={status.tone}>{status.label}</Tag>
            <span className="font-mono text-sm">
              {r.suites_done}/{r.suites_total} suite
            </span>
          </div>
          <p className="mt-2 text-xs text-muted-foreground">
            {label(SIM_KIND, r.sim_kind)}
            {r.uses_language === false ? " · model không nhận câu lệnh" : ""}
          </p>
        </Card>
        <Card title="Suite chuẩn">
          {nominal ? (
            <>
              <div className="text-2xl font-semibold tabular-nums">{formatRate(nominal.rate)}</div>
              <RateBar rate={nominal.rate} wilson={nominal.wilson95} k={nominal.k} n={nominal.n} className="mt-2" />
              <p className="mt-1 text-xs text-muted-foreground">
                Wilson 95% [{formatRate(nominal.wilson95?.[0])}; {formatRate(nominal.wilson95?.[1])}]
              </p>
            </>
          ) : (
            "—"
          )}
        </Card>
        <Card title="Yếu nhất">
          {weakest[0] ? (
            <>
              <div className="font-mono text-sm">{weakest[0].suite}</div>
              <div className="mt-1 text-2xl font-semibold tabular-nums">{formatRate(weakest[0].rate)}</div>
              <p className="mt-1 text-xs text-muted-foreground">{formatDrop(weakest[0].drop_vs_nominal)} so với chuẩn</p>
            </>
          ) : (
            <span className="text-sm text-muted-foreground">Chưa có suite xong</span>
          )}
        </Card>
        <Card title="Mức đánh giá">
          <div className="text-lg font-semibold">{label(PROTOCOL_LEVEL, r.level)}</div>
          <p className="mt-1 text-xs text-muted-foreground">
            Đủ để kết luận khi ≥ {minConclusive} lần thử mỗi suite. Dưới mức đó chỉ dùng để tìm mảng yếu.
          </p>
        </Card>
      </div>

      {warnings.map((w) => (
        <Notice key={`${w.code}-${w.factor ?? ""}`} tone={w.level === "error" ? "error" : "warn"}>
          {w.factor ? <strong className="font-mono">{w.factor}: </strong> : null}
          {w.reason}. <span className="font-medium">Bước nên làm:</span> {w.next_step}.
        </Notice>
      ))}
      {labels.length > 0 ? (
        <div className="my-3 rounded-xl border border-info/25 bg-info-soft/50 px-4 py-3 text-sm">
          <p className="mb-1.5 flex items-center gap-2 font-medium">
            <Info className="size-4 text-info" aria-hidden /> Đọc số trong báo cáo này
          </p>
          <ul className="grid list-disc gap-1 pl-6 text-foreground/85">
            {labels.map((text) => (
              <li key={text} className={text.includes("MINH HỌA") ? "font-semibold text-danger" : undefined}>
                {text}
              </li>
            ))}
          </ul>
        </div>
      ) : null}

      <h2>Mảng yếu nhất</h2>
      {weakest.length === 0 ? (
        <Notice>Chưa có suite nào chạy xong để so với suite chuẩn.</Notice>
      ) : (
        <div className="grid gap-2 rounded-xl border bg-card p-4 shadow-xs">
          {weakest.map((w) => {
            const s = bySuite.get(w.suite);
            return (
              <div key={w.suite} className="grid items-center gap-x-6 gap-y-1 py-1.5 md:grid-cols-[minmax(0,16rem)_minmax(0,1fr)_8rem]">
                {s ? <SuiteName suite={s} /> : <span className="font-mono text-sm">{w.suite}</span>}
                {s ? <RateBar rate={s.rate} wilson={s.wilson95} k={s.k} n={s.n} /> : <span>—</span>}
                <div className="text-sm md:text-right">
                  <span className="font-mono">{formatDrop(w.drop_vs_nominal)}</span>
                  <div className="text-xs text-muted-foreground">
                    {label(FACTOR_GROUP, w.group)}
                    {w.common === undefined || w.common === null ? "" : w.common ? " · chung" : " · riêng task"}
                  </div>
                </div>
              </div>
            );
          })}
          <p className="text-xs text-muted-foreground">
            Thanh đậm = tỉ lệ thành công; dải nhạt = khoảng tin cậy Wilson 95%. Suite dùng chung seed với suite chuẩn.
          </p>
        </div>
      )}

      <h2>Theo nhóm yếu tố</h2>
      {groups.length === 0 ? (
        <Notice>Chưa có số theo nhóm.</Notice>
      ) : (
        <div className="table-wrap">
          <table className="table">
            <thead>
              <tr>
                <th>Nhóm</th>
                <th className="num">Suite một yếu tố</th>
                <th className="num">Tỉ lệ trung bình</th>
                <th>Sụt trung bình</th>
                <th>Sụt lớn nhất</th>
              </tr>
            </thead>
            <tbody>
              {groups.map((g) => (
                <tr key={g.group}>
                  <td className={g.detail ? undefined : "font-semibold"}>{g.group}</td>
                  <td className="num mono">{g.suites}</td>
                  <td className="num mono">{formatRate(g.mean_rate)}</td>
                  <td className="mono">{formatDrop(g.mean_drop)}</td>
                  <td className="mono">{formatDrop(g.max_drop)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      <p className="footnote">Tỉ lệ trung bình là trung bình các suite một yếu tố trong nhóm, do backend tính.</p>

      <Collapsible defaultOpen>
        <div className="mt-8 mb-3 flex items-center justify-between gap-3">
          <h2 className="m-0">Mọi suite ({suites.length})</h2>
          <CollapsibleTrigger className="text-sm text-primary hover:underline">Ẩn / hiện</CollapsibleTrigger>
        </div>
        <CollapsibleContent>
          {suites.length === 0 ? (
            <Notice>Báo cáo chưa có suite nào.</Notice>
          ) : (
            <div>
              <div className="table-wrap">
                <table className="table">
                  <thead>
                    <tr>
                      <th>Suite</th>
                      <th>Nhóm · áp ở đâu</th>
                      <th>Success · lần thử</th>
                      <th>Wilson 95%</th>
                      <th>So với chuẩn</th>
                      <th>Kết luận</th>
                    </tr>
                  </thead>
                  <tbody>
                    {suites.map((s) => (
                      <tr key={s.suite}>
                        <td>
                          <SuiteName suite={s} />
                        </td>
                        <td className="text-sm">
                          {label(FACTOR_GROUP, s.group)}
                          {s.common === undefined || s.common === null ? "" : s.common ? " · chung" : " · riêng task"}
                          <div className="text-xs text-muted-foreground">{label(FACTOR_WHERE, s.where)}</div>
                        </td>
                        <td>
                          {s.skipped_reason ? (
                            <span className="text-xs text-muted-foreground">{s.skipped_reason}</span>
                          ) : (
                            <RateBar rate={s.rate} wilson={s.wilson95} k={s.k} n={s.n} />
                          )}
                        </td>
                        <td className="mono whitespace-nowrap text-muted-foreground">
                          {s.n ? `[${formatRate(s.wilson95?.[0])}; ${formatRate(s.wilson95?.[1])}]` : "—"}
                        </td>
                        <td className="mono whitespace-nowrap">{formatDrop(s.drop_vs_nominal)}</td>
                        <td>
                          <Conclusive suite={s} min={minConclusive} />
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </CollapsibleContent>
      </Collapsible>
      <p className="footnote">
        Success trong sim, không phải success ngoài robot thật. Protocol của task:{" "}
        <Link href={protocolHref(r.task_id)}>{r.task_id}</Link>
        {r.model_id.includes("/") ? (
          <>
            {" "}
            · Model: <Link href={modelHref(r.model_id)}>{r.model_id}</Link>
          </>
        ) : null}
      </p>
    </section>
  );
}
