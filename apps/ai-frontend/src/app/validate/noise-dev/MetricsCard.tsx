import { type Schema } from "@/lib/api/client";

type Metrics = Schema<"BusinessMetrics">;

const pct = (x: number | null | undefined) => (x == null ? "—" : `${Math.round(x * 100)}%`);
const num = (x: number | null | undefined, unit = "", digits = 1) =>
  x == null ? "—" : `${x.toLocaleString("vi-VN", { maximumFractionDigits: digits })}${unit}`;

/**
 * Chỉ số nghiệp vụ của một kết quả gộp (ADR-017, tính ở backend): cảnh chuẩn / cảnh nhiễu / độ tụt, Wilson trên tổng,
 * độ trễ suy luận, VRAM, GPU-giây và chi phí mỗi lượt thành công. Ô trống = bản ghi chưa có số đo đó.
 */
export function MetricsCard({ m, title = "Chỉ số nghiệp vụ" }: { m: Metrics; title?: string }) {
  const items: { label: string; value: string; hint: string }[] = [
    { label: "Cảnh chuẩn", value: pct(m.nominal_rate), hint: "Tỉ lệ thành công ở suite cảnh chuẩn" },
    { label: "Cảnh có nhiễu", value: pct(m.perturbed_rate), hint: "Σk/Σn của mọi suite có nhiễu" },
    {
      label: "Độ tụt khi có nhiễu",
      value: m.robustness_delta == null ? "—" : `${m.robustness_delta > 0 ? "−" : "+"}${Math.abs(Math.round(m.robustness_delta * 100))} điểm`,
      hint: "Cảnh chuẩn trừ cảnh có nhiễu",
    },
    {
      label: "Tổng (Wilson 95%)",
      value: `${m.overall_k}/${m.overall_n} · ${pct(m.overall_lo)}–${pct(m.overall_hi)}`,
      hint: "Gộp mọi suite, khoảng tin cậy trên tổng",
    },
    { label: "Suy luận trung bình", value: num(m.infer_ms_mean, " ms"), hint: "ms mỗi lần gọi policy" },
    {
      label: "Suy luận p95",
      value: num(m.infer_ms_p95, " ms"),
      hint: m.infer_ms_p95_from === "trial_mean" ? "Ước từ trung bình từng trial (bản ghi cũ chưa có p95)" : "p95 lớn nhất các trial",
    },
    { label: "VRAM đỉnh", value: num(m.vram_peak_gib, " GiB", 2), hint: "Policy server" },
    {
      label: "GPU-giây / thành công",
      value: m.gpu_s_per_success == null ? (m.overall_n ? "chưa có lượt thành công" : "—") : num(m.gpu_s_per_success, " s"),
      hint: `Tổng ${num(m.gpu_s_total, " s", 0)} thời gian trial`,
    },
  ];
  if (m.cost_per_success_usd != null)
    items.push({ label: "Chi phí / thành công", value: `$${m.cost_per_success_usd}`, hint: "Theo STUDIO_GPU_COST_PER_HOUR" });
  return (
    <section className="mb-4 rounded-xl border p-4">
      <h2 className="mb-3 text-sm font-semibold">{title}</h2>
      <dl className="grid grid-cols-2 gap-x-4 gap-y-3 sm:grid-cols-4">
        {items.map((it) => (
          <div key={it.label} className="min-w-0" title={it.hint}>
            <dt className="text-xs text-muted-foreground">{it.label}</dt>
            <dd className="m-0 truncate font-mono text-sm tabular-nums">{it.value}</dd>
          </div>
        ))}
      </dl>
    </section>
  );
}

type Result = Schema<"ShelfLocalResult">;
type KN = { k: number; n: number; lo?: number | null; hi?: number | null };

const kn = (r: KN | null | undefined) =>
  r && r.n ? `${r.k}/${r.n} · ${pct(r.k / r.n)}${r.lo != null && r.hi != null ? ` (${pct(r.lo)}–${pct(r.hi)})` : ""}` : "chưa đo";

/**
 * Chỉ số chính của spec 009 (fc-v2, tính ở backend): bàn giao thành công là chỉ số đầu, rồi bộ chỉ số đi kèm. Ô "chưa đo"
 * khi bản ghi không có đầu vào (vd. lượt chạy trước khi sim ghi tư thế đầu kẹp). Trình duyệt không tính gì.
 */
export function HandoverCard({ r }: { r: Result }) {
  const h = r.handover;
  const off = r.grasp_offset_mm as { median: number; p90: number; n: number } | null | undefined;
  const ctl = r.controller_after_good_handover as (KN & { expert?: KN }) | null | undefined;
  const fx = r.side_effect_rates ?? {};
  const io = r.in_vs_ood;
  const items: { label: string; value: string; hint: string }[] = [
    {
      label: "Trong dải bàn giao của expert",
      value: h?.in_range_measured ? "có đo" : "chưa đo",
      hint: "Cần tư thế đầu kẹp (sim fc-v2) và file dải expert",
    },
    {
      label: "Lệch tâm vật lúc kẹp",
      value: off ? `${num(off.median, " mm")} (p90 ${num(off.p90, " mm")}, n=${off.n})` : "chưa đo",
      hint: "Tâm vật so với tâm má kẹp lúc đóng kẹp lần đầu trong ô",
    },
    {
      label: "Bộ điều khiển sau bàn giao tốt",
      value: ctl ? `${kn(ctl)}${ctl.expert ? ` · expert ${ctl.expert.k}/${ctl.expert.n}` : ""}` : "chưa đo",
      hint: "Vào thùng ÷ số lần bàn giao nằm trong dải expert",
    },
    {
      label: "Va kệ (cảnh báo)",
      value: kn(fx.FC04),
      hint: "FC04 chỉ là cảnh báo: không đổi kết quả trial, không dùng để dừng sớm",
    },
    { label: "Xô vật bên cạnh", value: kn(fx.FC06), hint: "FC06: tính là lỗi" },
  ];
  if (io && (io.in?.n || io.ood?.n))
    items.push(
      { label: "Trong khoảng train", value: kn(io.in), hint: "Kịch bản nằm trong khoảng huấn luyện của checkpoint" },
      {
        label: "Ngoài khoảng (OOD)",
        value: kn(io.ood),
        hint: `${io.gap_runs_excluded} trial trong vùng đệm không tính · ${io.seed_overlap} trùng seed train`,
      },
    );
  return (
    <section className="mb-4 rounded-xl border p-4">
      <div className="mb-3 flex flex-wrap items-baseline justify-between gap-2">
        <h2 className="text-sm font-semibold">Bàn giao thành công</h2>
        <span className="rounded bg-muted px-1.5 py-0.5 font-mono text-[11px] text-muted-foreground" title="Phiên bản chấm điểm">
          {r.scoring_version}
        </span>
      </div>
      <p className="m-0 mb-3 font-mono text-lg tabular-nums">{kn(h)}</p>
      <dl className="grid grid-cols-2 gap-x-4 gap-y-3 sm:grid-cols-4">
        {items.map((it) => (
          <div key={it.label} className="min-w-0" title={it.hint}>
            <dt className="text-xs text-muted-foreground">{it.label}</dt>
            <dd className="m-0 truncate font-mono text-sm tabular-nums">{it.value}</dd>
          </div>
        ))}
      </dl>
    </section>
  );
}
