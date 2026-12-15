import { Tag } from "@/components/app";
import type { Schema } from "@/lib/api/client";

import { STATE } from "./ResultsTable";
import { suiteName } from "@/lib/shelfSuites";

type Result = Schema<"ShelfLocalResult">;

const pct = (x: number | null | undefined) => (x == null ? "—" : `${Math.round(x * 100)}%`);
const SIDE: Record<string, string> = { low: "phía thấp", high: "phía cao", both: "cả hai phía" };

/**
 * Phần ngoài khoảng train (spec 009): dev = OOD, Final Test = vùng giữ lại 0–10 / 90–100. Cùng nhãn với bảng chính, nhưng
 * chỉ để cảnh báo: không đổi kết luận của bước, không chặn duyệt. Mọi số do backend tính.
 */
export function OutOfRangeTable({
  data,
  title,
  note,
  bare = false,
}: {
  data: Result;
  title: string;
  note: string;
  /** Bỏ tiêu đề và ghi chú (nơi chứa tự đặt tiêu đề). */
  bare?: boolean;
}) {
  const rows = data.out_suites ?? [];
  if (!rows.length) return null;
  return (
    <section aria-label={title || undefined} className={bare ? "" : "mt-6"}>
      {bare ? null : (
      <h3 className="mb-1 text-sm font-semibold">
        {title}{" "}
        {data.out_outcome && data.out_outcome.state !== "strong" ? <Tag tone="warn">Cảnh báo</Tag> : null}
      </h3>
      )}
      {bare ? null : <p className="mb-2 text-xs text-muted-foreground">{note}</p>}
      <div className="overflow-x-auto">
        <table className="w-full min-w-[520px] text-sm">
          <thead>
            <tr className="border-b text-left text-muted-foreground">
              <th className="py-2 pr-3 font-medium">Bộ thử</th>
              <th className="py-2 pr-3 font-medium">k / n</th>
              <th className="py-2 pr-3 font-medium">Tỉ lệ (Wilson 95%)</th>
              <th className="py-2 pr-3 font-medium">Nhãn</th>
              <th className="py-2 pr-3 font-medium">Hỏng ở</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((s) => (
              <tr key={s.suite} className="border-b last:border-0">
                <td className="py-2 pr-3" title={s.suite}>{suiteName(s.suite)}</td>
                <td className="py-2 pr-3 font-mono text-xs">
                  {s.k}/{s.n}
                </td>
                <td className="py-2 pr-3 font-mono text-xs">
                  {pct(s.rate)} ({pct(s.lo)}–{pct(s.hi)})
                </td>
                <td className="py-2 pr-3">
                  <Tag tone={STATE[s.state]?.tone ?? "neutral"}>{STATE[s.state]?.label ?? s.state}</Tag>
                </td>
                <td className="py-2 pr-3 text-xs text-muted-foreground">
                  {Object.entries(s.weak_side ?? {})
                    .map(([g, side]) => `${g} ${SIDE[side as string] ?? side}`)
                    .join(", ") || "—"}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
