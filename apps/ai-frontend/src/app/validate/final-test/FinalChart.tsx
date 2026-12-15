import { Tag, type TagTone } from "@/components/app";
import { type Schema } from "@/lib/api/client";

type Suite = Schema<"PooledSuiteResult">;

/** Kết quả kiểm tra cuối dạng biểu đồ: tỉ lệ + khoảng Wilson 95% so với ngưỡng, và bảng số lần mắc từng lớp lỗi. */
const STATE: Record<string, { label: string; tone: TagTone }> = {
  strong: { label: "Đạt", tone: "pass" },
  weak: { label: "Không đạt", tone: "fail" },
  needs_more: { label: "Cảnh báo", tone: "warn" },
  incomplete: { label: "Thiếu lượt thử", tone: "info" },
  unsupported: { label: "Chưa chạy", tone: "neutral" },
};
const FCS = ["FC01", "FC02", "FC03", "FC04", "FC05", "FC06", "FC07", "FC08"];
const FC_NAMES: Record<string, string> = {
  FC01: "Wrong Item", FC02: "Missed Grasp", FC03: "Extraction Failure", FC04: "Shelf Collision",
  FC05: "Dropped Item", FC06: "Collateral Disturbance", FC07: "Placement Failure", FC08: "Timeout",
};
const pct = (x: number | null | undefined) => (x == null ? "—" : `${Math.round(x * 100)}%`);

export function FinalChart({ suites, threshold }: { suites: Suite[]; threshold: number }) {
  const rows = suites.filter((s) => s.n > 0);
  if (!rows.length) return null;
  const k = rows.reduce((a, s) => a + s.k, 0);
  const n = rows.reduce((a, s) => a + s.n, 0);
  return (
    <div className="mt-4 grid gap-5">
      <div>
        <div className="mb-2 flex items-baseline justify-between gap-3">
          <h3 className="font-semibold">Tỉ lệ thành công theo suite</h3>
          <span className="text-xs text-muted-foreground">
            tổng {k}/{n} · vạch đen = ngưỡng {Math.round(threshold * 100)}% · thanh = khoảng Wilson 95%
          </span>
        </div>
        <div className="grid grid-cols-[3rem_1fr_3rem_5.5rem_6.5rem] items-center gap-x-3 gap-y-2 text-xs">
          <span />
          <div className="flex justify-between font-mono text-[10px] text-muted-foreground">
            <span>0%</span>
            <span>50%</span>
            <span>100%</span>
          </div>
          <span />
          <span />
          <span />
          {rows.map((s) => {
            const lo = (s.lo ?? 0) * 100;
            const hi = (s.hi ?? 0) * 100;
            const rate = (s.rate ?? s.k / s.n) * 100;
            const color = s.state === "strong" ? "bg-success" : s.state === "weak" ? "bg-danger" : "bg-warning";
            return (
              <div key={s.suite} className="contents">
                <span className="font-mono">{s.suite}</span>
                <div className="relative h-5 rounded bg-muted" title={`Wilson 95%: ${pct(s.lo)}–${pct(s.hi)}`}>
                  <div
                    className={`absolute inset-y-1.5 rounded opacity-40 ${color}`}
                    style={{ left: `${lo}%`, width: `${Math.max(hi - lo, 0.5)}%` }}
                  />
                  <div
                    className={`absolute top-1/2 h-3 w-3 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-background ${color}`}
                    style={{ left: `${rate}%` }}
                  />
                  <div className="absolute -inset-y-0.5 w-px bg-foreground" style={{ left: `${threshold * 100}%` }} />
                </div>
                <span className="text-right font-mono">
                  {s.k}/{s.n}
                </span>
                <span className="font-mono text-muted-foreground">
                  {pct(s.lo)}–{pct(s.hi)}
                </span>
                <Tag tone={STATE[s.state]?.tone ?? "neutral"}>{STATE[s.state]?.label ?? s.state}</Tag>
              </div>
            );
          })}
        </div>
      </div>
      <div>
        <h3 className="mb-2 font-semibold">Lớp lỗi theo suite</h3>
        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="text-muted-foreground">
                <th className="py-1 pr-2 text-left font-normal">Suite</th>
                {FCS.map((fc) => (
                  <th key={fc} className="px-1 py-1 text-center font-mono font-normal" title={FC_NAMES[fc]}>
                    {fc}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((s) => (
                <tr key={s.suite} className="border-t">
                  <td className="py-1 pr-2 font-mono">{s.suite}</td>
                  {FCS.map((fc) => {
                    const c = s.fc?.[fc];
                    const share = c && c.measured_n ? c.count / c.measured_n : 0;
                    return (
                      <td key={fc} className="px-1 py-1 text-center">
                        {c && c.measured_n ? (
                          <span
                            className="inline-block w-full rounded px-1 py-0.5 font-mono"
                            style={{ background: `color-mix(in oklab, var(--color-danger, #dc2626) ${Math.round(share * 70)}%, transparent)` }}
                            title={`${FC_NAMES[fc]}: ${c.count}/${c.measured_n} trial`}
                          >
                            {c.count}
                          </span>
                        ) : (
                          <span className="text-muted-foreground">—</span>
                        )}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="mt-1 text-[11px] text-muted-foreground">
          Số trial mắc lớp lỗi / số trial có đo lớp đó (một trial có thể mắc nhiều lớp). Rê chuột lên ô để xem tên lớp.
        </p>
      </div>
    </div>
  );
}
