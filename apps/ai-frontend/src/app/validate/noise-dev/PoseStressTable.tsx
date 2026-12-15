import { Tag } from "@/components/app";
import type { Schema } from "@/lib/api/client";

type Result = Schema<"ShelfLocalResult">;
type Rate = { k: number; n: number; rate?: number | null; lo?: number | null; hi?: number | null };

const pct = (x: number | null | undefined) => (x == null ? "—" : `${Math.round(x * 100)}%`);
const rate = (r: Rate) => (r.n ? `${r.k}/${r.n} · ${pct(r.rate)} (${pct(r.lo)}–${pct(r.hi)})` : "—");

export const POSE_SUITE_NAME: Record<string, string> = {
  P01: "Tư thế vật đích",
  P02: "Lộn xộn",
};
const KIND: Record<string, string> = {
  lean: "nghiêng có điểm tựa",
  yaw: "xoay trong giới hạn kẹp",
  lying: "nằm",
  upside_down: "lộn ngược",
  tumbled: "đổ",
  yaw_wide: "xoay quá cỡ kẹp",
  neighbour_lean: "vật bên cạnh tựa vào",
  jumbled: "cả ô lộn xộn",
};

/**
 * Bài test tư thế vật P01 / P02 (chạy lại cảnh E01, sim đổi tư thế vật). Dữ liệu train không có tư thế này nên đây là
 * edge case: chỉ cảnh báo, không vào kết luận. Mọi số do backend tính (`pose_suites`).
 */
export function PoseStressTable({ data, note, bare = false }: { data: Result; note: string; bare?: boolean }) {
  const rows = data.pose_suites ?? [];
  if (!rows.length) return null;
  return (
    <section aria-label="Tư thế vật" className={bare ? "" : "mt-6"}>
      {bare ? null : (
        <>
          <h3 className="mb-1 text-sm font-semibold">
            Tư thế vật (edge case) <Tag tone="neutral">Chỉ cảnh báo</Tag>
          </h3>
          <p className="mb-2 text-xs text-muted-foreground">{note}</p>
        </>
      )}
      <div className="overflow-x-auto">
        <table className="w-full min-w-[640px] text-sm">
          <thead>
            <tr className="border-b text-left text-muted-foreground">
              <th className="py-2 pr-3 font-medium">Bộ thử</th>
              <th className="py-2 pr-3 font-medium">Lấy được / lượt còn kẹp được</th>
              <th className="py-2 pr-3 font-medium">Thất bại an toàn / mọi lượt</th>
              <th className="py-2 pr-3 font-medium">Theo kiểu tư thế (lấy được / lượt)</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((s) => (
              <tr key={s.suite} className="border-b align-top last:border-0">
                <td className="py-2 pr-3">
                  <span className="font-mono">{s.suite}</span>{" "}
                  <span className="text-muted-foreground">{POSE_SUITE_NAME[s.suite] ?? ""}</span>
                </td>
                <td className="py-2 pr-3 font-mono text-xs">
                  {rate(s.feasible)}
                  {s.infeasible_n ? (
                    <div className="font-sans text-muted-foreground">+ {s.infeasible_n} lượt không kẹp ngang được</div>
                  ) : null}
                </td>
                <td className="py-2 pr-3 font-mono text-xs">{rate(s.safe)}</td>
                <td className="py-2 pr-3 text-xs text-muted-foreground">
                  {(s.by_kind ?? []).map((k) => `${KIND[k.kind] ?? k.kind} ${k.success}/${k.n}`).join(" · ") || "—"}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
