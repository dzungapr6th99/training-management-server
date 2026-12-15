import { formatRate, Notice, PageHeader, StatCards, Tag } from "@/components/app";
import { RateBar } from "@/components/RateBar";
import { api, errorMessage, type Schema } from "@/lib/api/client";
import { formatDateTime } from "@/lib/format";

import { CaseList } from "./CaseList";
import { DeleteEval } from "./DeleteEval";

/** Một lượt eval: thống kê theo tiêu chí, lớp lỗi × bước, món × tay, suite; rồi từng ca kèm video lỗi. */
export const dynamic = "force-dynamic";

const SIDE: Record<string, string> = { left: "trái", right: "phải" };

function GroupTable({ title, groups, sides }: { title: string; groups: Schema<"EvalGroup">[]; sides?: boolean }) {
  return (
    <div>
      <h2 className="mb-2 font-semibold">{title}</h2>
      <div className="table-wrap">
        <table className="table">
          <thead>
            <tr>
              <th>{sides ? "Món" : "Suite"}</th>
              {sides ? <th>Tay</th> : null}
              <th>Đạt</th>
              <th>Lỗi nhiều nhất</th>
            </tr>
          </thead>
          <tbody>
            {groups.map((g) => (
              <tr key={`${g.key}/${g.side}`}>
                <td>{g.key}</td>
                {sides ? <td>{g.side ? (SIDE[g.side] ?? g.side) : "—"}</td> : null}
                <td>
                  <RateBar rate={g.rate} wilson={g.wilson95} k={g.success} n={g.valid} />
                </td>
                <td>{g.top_failure ?? "—"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export default async function EvalDetailPage({ params }: { params: Promise<{ id: string }> }) {
  const id = decodeURIComponent((await params).id);
  const { data: run, error } = await api
    .GET("/api/eval-runs/{eval_id}", { params: { path: { eval_id: id } } })
    .catch(() => ({ data: undefined, error: { detail: "Không kết nối được backend" } }));
  const crumbs = [{ label: "Quản lý eval", href: "/evals/manage" }, { label: run?.name ?? id }];
  if (!run) {
    return (
      <section>
        <PageHeader title={id} crumbs={crumbs} />
        <Notice tone="error">{errorMessage(error)}</Notice>
      </section>
    );
  }
  const steps = [...new Map(run.by_failure.map((f) => [f.step, f.step_name])).entries()];
  const classes = [...new Map(run.by_failure.map((f) => [f.fc, f.name])).entries()];
  const count = (fc: string, step: string) => run.by_failure.find((f) => f.fc === fc && f.step === step)?.count;
  const warnings = run.warnings ?? [];
  const where = run.environment === "sim_jetson" ? "model trên Jetson" : "sim";

  return (
    <section>
      <PageHeader
        title={run.name}
        subtitle={`${run.task} · ${run.profile} ${run.version} · ${where} · nhận lúc ${formatDateTime(run.created)}`}
        crumbs={crumbs}
        actions={
          <>
            <a
              className="text-sm underline"
              href={`/api/eval-runs/${encodeURIComponent(run.id)}/script`}
              title="Chỉ để xem lại; server không chạy script này"
            >
              Tải {run.script}
            </a>
            <DeleteEval id={run.id} name={run.name} />
          </>
        }
      />
      <StatCards
        stats={[
          {
            label: "Đạt",
            value: `${run.success}/${run.valid}`,
            note: run.wilson95
              ? `tỉ lệ ${formatRate(run.rate)}, Wilson 95% ${formatRate(run.wilson95[0])}–${formatRate(run.wilson95[1])}`
              : "chưa có ca hợp lệ",
          },
          { label: "Ca lỗi", value: run.failures, note: "hỏng tiêu chí chính" },
          { label: "Không hợp lệ", value: run.invalid, note: "mất kết nối, sim hỏng: không tính vào tỉ lệ" },
          { label: "Lỗi nhiều nhất", value: <span className="text-base">{run.top_failure ?? "—"}</span> },
        ]}
      />
      {warnings.length > 0 ? (
        <Notice tone="warn">
          <ul>
            {warnings.map((w) => (
              <li key={w}>{w}</li>
            ))}
          </ul>
        </Notice>
      ) : null}

      <div className="mb-6 grid gap-6 xl:grid-cols-2">
        <div>
          <h2 className="mb-2 font-semibold">Theo tiêu chí</h2>
          <div className="table-wrap">
            <table className="table">
              <thead>
                <tr>
                  <th>Tiêu chí</th>
                  <th>Vai trò</th>
                  <th className="num">Số ca hỏng</th>
                </tr>
              </thead>
              <tbody>
                {run.criteria.map((c) => (
                  <tr key={c.code}>
                    <td>{c.name}</td>
                    <td>
                      <Tag tone={c.main ? "info" : "neutral"}>{c.main ? "chính" : "phụ"}</Tag>
                    </td>
                    <td className="num">
                      {c.failed}/{c.valid}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="mt-1 text-xs text-muted-foreground">
            Hỏng tiêu chí chính thì cảnh dừng ngay, nên các tiêu chí khác của cảnh đó chỉ được chấm đến lúc dừng.
          </p>
        </div>
        <div>
          <h2 className="mb-2 font-semibold">Loại lỗi theo bước</h2>
          {classes.length === 0 ? (
            <Notice>Không có ca lỗi.</Notice>
          ) : (
            <div className="table-wrap">
              <table className="table">
                <thead>
                  <tr>
                    <th>Loại lỗi</th>
                    {steps.map(([s, name]) => (
                      <th key={s} className="num">
                        {name}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {classes.map(([fc, name]) => (
                    <tr key={fc}>
                      <td>
                        <span className="mono">{fc}</span> {name}
                      </td>
                      {steps.map(([s]) => (
                        <td key={s} className="num">
                          {count(fc, s) ?? "–"}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
        <GroupTable title="Theo món và tay" groups={run.by_target} sides />
        {run.by_suite.length > 0 ? <GroupTable title="Theo suite" groups={run.by_suite} /> : null}
      </div>
      <CaseList evalId={run.id} rows={run.rows} postFailS={run.post_fail_s} />
    </section>
  );
}
