import { type Schema } from "@/lib/api/client";

type Progress = Schema<"Progress">;
type FunnelStep = Schema<"FunnelStep">;
type PhaseRow = Schema<"PhaseTimingRow">;
type Step = { key: string; label: string; k: number; n: number };

/** Nhãn 5 bước của phễu fc-v2 (spec 009); số k/n do backend tính. */
export const FUNNEL_LABEL: Record<FunnelStep["key"], string> = {
  reached: "Tới ô hàng",
  closed: "Đóng kẹp trong ô",
  held: "Giữ được vật",
  lifted: "Nhấc vật lên",
  handover: "Bàn giao",
};
const PHASE_LABEL: Record<PhaseRow["phase"], string> = { reach: "Tiếp cận", squeeze: "Kẹp", extract: "Rút ra" };

const rate = (k: number, n: number) => (n ? k / n : null);
const pct = (x: number | null) => (x == null ? "—" : `${Math.round(x * 100)}%`);
const num = (x: number | null | undefined, unit: string) =>
  x == null ? "—" : `${x.toLocaleString("vi-VN", { maximumFractionDigits: 1 })}${unit}`;

/** Bước có tỉ lệ rơi lớn nhất so với bước trước (bước 1 so với 100%): nút thắt của policy. */
function bottleneck(steps: Step[]): string | null {
  let worst: { key: string; drop: number } | null = null;
  let prev = 1;
  for (const s of steps) {
    const r = rate(s.k, s.n);
    if (r == null) continue;
    const drop = prev - r;
    if (drop > 0 && (!worst || drop > worst.drop)) worst = { key: s.key, drop };
    prev = r;
  }
  return worst?.key ?? null;
}

/**
 * Phễu tiến độ của một kết quả gộp: mỗi bước là k/n trên các trial có đo cờ đó (bản ghi cũ không có cờ thì không tính),
 * nên thấy policy hỏng ở đâu (kẹp trượt, kẹp nhầm, kẹt khi kéo ra, rơi khi đặt) thay vì chỉ một tỉ lệ thành công.
 */
export function ProgressFunnel({
  p,
  funnel,
  phaseTiming,
  title = "Phễu tiến độ",
}: {
  p: Progress;
  funnel?: FunnelStep[];
  phaseTiming?: PhaseRow[];
  title?: string;
}) {
  // fc-v2: phễu 5 bước tới bàn giao; bản ghi cũ: các bước cũ
  const steps: Step[] = funnel?.length ? funnel.map((s) => ({ ...s, label: FUNNEL_LABEL[s.key] })) : p.steps;
  const neck = bottleneck(steps);
  const measured = steps.some((s) => s.n > 0);
  return (
    <section className="mb-4 rounded-xl border p-4">
      <div className="mb-3 flex flex-wrap items-baseline justify-between gap-2">
        <h2 className="text-sm font-semibold">{title}</h2>
        <span className="text-xs text-muted-foreground">
          {p.n} trial · thời gian tới lúc đặt (trung vị) {num(p.time_to_place_median_s, " s")} · xê dịch món bên cạnh (trung vị){" "}
          {num(p.neighbor_shift_median_cm, " cm")}
        </span>
      </div>
      {!measured ? (
        <p className="text-xs text-muted-foreground">Các bản ghi này chưa có cờ tiến độ (lượt chạy trước khi sim ghi telemetry).</p>
      ) : (
        <ol className="m-0 list-none space-y-2 p-0">
          {steps.map((s, i) => {
            const r = rate(s.k, s.n);
            const isNeck = s.key === neck;
            return (
              <li key={s.key} className="grid grid-cols-[10rem_1fr_6rem] items-center gap-3 text-xs max-sm:grid-cols-[7rem_1fr_5rem]">
                <span className={isNeck ? "font-semibold text-danger" : ""}>
                  {i + 1}. {s.label}
                </span>
                <span className="relative h-3 overflow-hidden rounded bg-muted" aria-hidden>
                  <span
                    className={`absolute inset-y-0 left-0 rounded ${isNeck ? "bg-danger/70" : "bg-primary"}`}
                    style={{ width: `${(r ?? 0) * 100}%` }}
                  />
                </span>
                <span className="text-right font-mono tabular-nums">
                  {s.n ? `${s.k}/${s.n} · ${pct(r)}` : "chưa đo"}
                </span>
              </li>
            );
          })}
        </ol>
      )}
      {neck ? (
        <p className="mt-3 text-xs text-muted-foreground">
          Rơi nhiều nhất ở bước <strong>{steps.find((s) => s.key === neck)?.label}</strong>. Đây là chỗ nên lọc dữ liệu hoặc thêm demo ở Cải thiện.
        </p>
      ) : null}
      {phaseTiming?.length ? <PhaseTiming rows={phaseTiming} /> : null}
    </section>
  );
}

type Dur = { median?: number | null; n?: number; p5?: number | null; p95?: number | null };
const kn = (r: { k: number; n: number } | null | undefined) => (r && r.n ? `${r.k}/${r.n}` : "—");

/**
 * Thời gian từng khâu của policy so với dải expert p5–p95 (spec 009 US3). "chưa đo" khi bản ghi thiếu mốc (vd. rút ra
 * cần thời điểm bàn giao, chỉ có ở lượt chạy sim fc-v2). Số do backend tính.
 */
function PhaseTiming({ rows }: { rows: PhaseRow[] }) {
  return (
    <div className="mt-4 border-t pt-3">
      <h3 className="mb-2 text-xs font-semibold">Thời gian từng khâu</h3>
      <table className="w-full text-xs">
        <thead>
          <tr className="text-left text-muted-foreground">
            <th className="py-1 pr-3 font-medium">Khâu</th>
            <th className="py-1 pr-3 font-medium">Policy (trung vị)</th>
            <th className="py-1 pr-3 font-medium">Expert p5–p95</th>
            <th className="py-1 pr-3 font-medium">Chậm hơn dải</th>
            <th className="py-1 font-medium">Nhanh hơn dải</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => {
            const pol = r.policy as Dur | null | undefined;
            const exp = r.expert as Dur | null | undefined;
            return (
              <tr key={r.phase} className="border-t">
                <td className="py-1 pr-3">
                  {PHASE_LABEL[r.phase]}
                  {r.source === "derived" ? (
                    <span className="ml-1 text-muted-foreground" title="Mốc bắt đầu suy ra từ telemetry (bản ghi cũ)">
                      (ước)
                    </span>
                  ) : null}
                </td>
                <td className="py-1 pr-3 font-mono tabular-nums">
                  {pol?.median != null ? `${num(pol.median, " s")} (n=${pol.n})` : "chưa đo"}
                </td>
                <td className="py-1 pr-3 font-mono tabular-nums">
                  {exp?.p5 != null && exp?.p95 != null ? `${num(exp.p5, "")}–${num(exp.p95, " s")}` : "chưa đo"}
                </td>
                <td className="py-1 pr-3 font-mono tabular-nums">{kn(r.above)}</td>
                <td className="py-1 font-mono tabular-nums">{kn(r.below)}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

/** Bản thu nhỏ cho một dòng bảng: 4 cột nhỏ theo thứ tự bước, rê chuột xem k/n. */
export function MiniFunnel({ p }: { p: Progress | null | undefined }) {
  if (!p || !p.steps.some((s) => s.n > 0)) return <span className="text-muted-foreground">—</span>;
  const tip = p.steps.map((s) => `${s.label}: ${s.n ? `${s.k}/${s.n}` : "chưa đo"}`).join("\n");
  return (
    <span className="inline-flex h-4 items-end gap-0.5" title={tip} aria-label={tip.replaceAll("\n", "; ")}>
      {p.steps.map((s) => (
        <span key={s.key} className="relative h-4 w-2.5 overflow-hidden rounded-sm bg-muted">
          <span className="absolute inset-x-0 bottom-0 bg-primary" style={{ height: `${(rate(s.k, s.n) ?? 0) * 100}%` }} />
        </span>
      ))}
    </span>
  );
}
