import { LABEL, pct, type ShelfSummary } from "@/lib/shelfEval";
import { GROUPS } from "@/lib/shelfScope";
import { SUITE_STATE, SUITES } from "@/lib/shelfSuites";

import { Tag } from "./Tag";

/**
 * Bảng bộ thử của một lượt đánh giá shelf picking (bước Đánh giá, Kết quả). Không có `summary`: chỉ hiện mức sim hỗ trợ.
 * Mọi số (k/n, Wilson, trạng thái, số đo, ID / OOD) lấy nguyên từ backend.
 */
export function SuiteTable({ summary }: { summary?: ShelfSummary | null }) {
  const by = new Map((summary?.suites ?? []).map((s) => [s.suite, s]));
  return (
    <div className="table-wrap">
      <table className="table">
        <thead>
          <tr>
            <th>Bộ thử</th>
            <th>Kết luận</th>
            <th>Thành công · Wilson 95%</th>
            <th className="hidden lg:table-cell">Chuyển người · nhầm · rơi · kéo lệch</th>
            <th className="hidden md:table-cell">Thời gian đặt</th>
          </tr>
        </thead>
        <tbody>
          {SUITES.map((s) => {
            const r = by.get(s.key);
            const state = SUITE_STATE[r?.state ?? (s.sim === "no" ? "unsupported" : "")];
            const group = s.group ? GROUPS.find((g) => g.id === s.group)?.name : undefined;
            const labels = Object.entries(r?.by_label ?? {});
            return (
              <tr key={s.id}>
                <td title={s.en}>
                  <span className="mono font-medium whitespace-nowrap">{s.id}</span> {s.name}
                  {group ? <span className="muted-inline block">{group}</span> : null}
                  {s.note && s.sim !== "yes" ? <span className="muted-inline block">{s.note}</span> : null}
                </td>
                <td>{state ? <Tag tone={state.tone}>{state.label}</Tag> : <span className="muted-inline">chưa chạy</span>}</td>
                <td className="text-sm tabular-nums">
                  {r && r.n > 0 ? (
                    <>
                      <span className="mono">
                        {r.k}/{r.n}
                      </span>{" "}
                      {pct(r.rate)}{" "}
                      <span className="muted-inline">
                        [{pct(r.lo)}; {pct(r.hi)}]
                        {r.n < r.planned ? ` · còn ${r.planned - r.n} lượt` : ""}
                      </span>
                      {labels.length ? (
                        <span className="muted-inline block">
                          {labels.map(([k, v]) => `${LABEL[k] ?? k}: ${v.k}/${v.n}`).join(" · ")}
                        </span>
                      ) : null}
                    </>
                  ) : (
                    <span className="muted-inline">—</span>
                  )}
                </td>
                <td className="hidden text-sm tabular-nums lg:table-cell">
                  {r && r.n > 0 ? `${r.handoffs ?? 0} · ${r.wrong_item ?? 0} · ${r.dropped ?? 0} · ${r.dragged ?? 0}` : "—"}
                </td>
                <td className="hidden text-sm tabular-nums md:table-cell">
                  {r?.time_to_place_median_s != null ? `${r.time_to_place_median_s.toFixed(1)} s` : "—"}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
