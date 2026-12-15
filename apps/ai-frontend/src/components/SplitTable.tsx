import { SuccessRate } from "@/components/app";
import { formatDateTime } from "@/lib/format";
import { groupBySplit } from "@/lib/evalGroups";

/** Bảng đánh giá trong sim, mỗi (tác vụ, level) một dòng, train cạnh unseen; split khác dồn vào cột cuối. */
type EvalLike = {
  tag: string;
  task_id?: string | null;
  level?: number | null;
  split?: string | null;
  started?: string | null;
  rate?: number | null;
  lo?: number | null;
  hi?: number | null;
  n?: number | null;
  k?: number | null;
  seed_first?: number | null;
  seed_last?: number | null;
};

function Rate({ r }: { r: EvalLike }) {
  return <SuccessRate rate={r.rate} lo={r.lo} hi={r.hi} n={r.n} k={r.k} />;
}

export function SplitTable({ rows, label = "Tác vụ · level" }: { rows: EvalLike[]; label?: string }) {
  const groups = groupBySplit(rows);
  return (
    <div className="table-wrap">
      <table className="table">
        <thead>
          <tr>
            <th>{label}</th>
            <th>Train</th>
            <th>Unseen</th>
            <th>Khác</th>
          </tr>
        </thead>
        <tbody>
          {groups.map((g) => (
            <tr key={g.key}>
              <td>
                {g.task ?? "—"}
                <span className="muted-inline"> · level {g.level ?? "—"}</span>
              </td>
              <td>{g.train ? <Rate r={g.train} /> : <span className="muted">—</span>}</td>
              <td>
                {g.unseen ? (
                  <>
                    <Rate r={g.unseen} />
                    {g.unseen.split && g.unseen.split !== "unseen" ? (
                      <div className="muted-inline">{g.unseen.split}</div>
                    ) : null}
                  </>
                ) : (
                  <span className="muted">—</span>
                )}
              </td>
              <td className="text-xs">
                {g.other.length === 0
                  ? "—"
                  : g.other.map((r) => (
                      <div key={r.tag}>
                        <span className="muted">{r.split}:</span> <Rate r={r} />
                      </div>
                    ))}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/**
 * Mọi lượt đánh giá (không gộp), gập lại dưới `SplitTable`: bảng gộp chỉ giữ lượt mới nhất của mỗi split, ở đây xem được
 * cả lượt cũ, seed và thời điểm. Cột tác vụ / level ẩn khi mọi dòng đều trống.
 */
export function EvalRunList({ rows }: { rows: EvalLike[] }) {
  if (rows.length === 0) return null;
  const sorted = [...rows].sort((a, b) => (b.started ?? "").localeCompare(a.started ?? ""));
  const hasTask = rows.some((r) => r.task_id != null);
  const hasLevel = rows.some((r) => r.level != null);
  return (
    <details className="group rounded-xl border bg-card shadow-xs">
      <summary className="cursor-pointer list-none px-4 py-2.5 text-sm font-medium text-muted-foreground select-none hover:text-foreground">
        <span className="mr-1.5 inline-block transition-transform group-open:rotate-90">›</span>
        {rows.length} lượt chạy (gồm cả lượt cũ, seed, thời điểm)
      </summary>
      <div className="overflow-x-auto border-t">
        <table className="table">
          <thead>
            <tr>
              <th>Lượt</th>
              {hasTask ? <th>Tác vụ</th> : null}
              {hasLevel ? <th className="num">Level</th> : null}
              <th>Split</th>
              <th>Success · Wilson 95% · lần thử</th>
              <th>Seed</th>
              <th>Chạy lúc</th>
            </tr>
          </thead>
          <tbody>
            {sorted.map((e) => (
              <tr key={e.tag}>
                <td className="mono text-xs">{e.tag}</td>
                {hasTask ? <td>{e.task_id ?? "—"}</td> : null}
                {hasLevel ? <td className="num">{e.level ?? "—"}</td> : null}
                <td>{e.split ?? "—"}</td>
                <td>
                  <Rate r={e} />
                </td>
                <td className="mono whitespace-nowrap">
                  {e.seed_first ?? "—"}–{e.seed_last ?? "—"}
                </td>
                <td className="mono whitespace-nowrap">{formatDateTime(e.started)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </details>
  );
}
