"use client";

import { useEffect, useState } from "react";

import { Notice } from "@/components/app";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { api, errorMessage, type Schema } from "@/lib/api/client";
import { physicalRanges, physicalSummary } from "@/lib/drPhysics";
import { GROUPS, type GroupId, type Range, TEST_HI, TEST_LO } from "@/lib/shelfScope";
import { cn } from "@/lib/utils";

import { Axis, AxisLegend } from "../datasets/Axis";

type Preview = Schema<"FilterPreview">;

/**
 * Bộ lọc DR ở bước Huấn luyện (spec 008): dataset đã sinh mà lưu giá trị domain randomization từng episode thì chọn được
 * khoảng 4 nhóm; chỉ episode khớp khoảng (và lấy ngẫu nhiên N nếu đặt) được đưa vào train. Không tạo dataset mới. Khoảng
 * này thành khoảng huấn luyện của checkpoint: Noise Check (Dev) lọc kịch bản validation theo nó.
 */
/** Spec 009: `gap` = vùng đệm train–validation (đơn vị trục, mặc định 5); `phase` = lấy mẫu theo khâu (tỉ lệ mục tiêu, %). */
export type PhasePresetId = "natural" | "sqrt" | "equal" | "squeeze" | "both";
export type PhaseTargets = { enabled: boolean; squeeze: number; extract: number | null; preset?: PhasePresetId | null };
export type DrFilter = {
  enabled: boolean;
  ranges: Record<GroupId, Range>;
  demos: number | null;
  seed: number;
  gap: number;
  phase: PhaseTargets;
};

export const DEFAULT_GAP = 5;
/** Chia mặc định của trục 0–100 khi có vùng đệm 5: train 30–70 · đệm 25–30 và 70–75 · validation ngoài khoảng 15–25 và
 * 75–85 · đệm sát Final Test 10–15 và 85–90 · Final Test 0–10 và 90–100. */
export const DEFAULT_TRAIN_RANGE: Range = { lo: 30, hi: 70 };
export const DEFAULT_FILTER: DrFilter = {
  enabled: false,
  ranges: { visual: DEFAULT_TRAIN_RANGE, spatial: DEFAULT_TRAIN_RANGE, geometry: DEFAULT_TRAIN_RANGE, physical: DEFAULT_TRAIN_RANGE },
  demos: null,
  seed: 0,
  gap: DEFAULT_GAP,
  phase: { enabled: false, squeeze: 30, extract: null },
};

/** Bối cảnh train để backend tính kế hoạch lấy mẫu (chunk theo model / checkpoint cha, số lượt theo steps × batch). */
export type TrainContext = { model_type?: string | null; init_model_id?: string | null; steps?: number; batch_size?: number };

const PHASE_NAME: Record<string, string> = { reach: "Tiếp cận", squeeze: "Kẹp", extract: "Rút ra" };
const pctText = (x: number | null | undefined) =>
  x == null ? "—" : `${(x * 100).toLocaleString("vi-VN", { maximumFractionDigits: 1 })}%`;

/** Nhóm lọc được: kích thước kệ / vật chưa được sim áp dụng nên không có trong bộ lọc. */
export const FILTER_GROUPS = GROUPS.filter((g) => g.id !== "geometry");

export const apiRanges = (r: Record<GroupId, Range>) =>
  Object.fromEntries(FILTER_GROUPS.map((g) => [g.id, [r[g.id].lo, r[g.id].hi]])) as Record<string, number[]>;

/** Đổi vùng đệm: kéo khoảng train vào trong [10 + gap, 90 − gap], giữ độ rộng tối thiểu 10 (backend kiểm lại). */
function keepFromTest(ranges: Record<GroupId, Range>, gap: number): Record<GroupId, Range> {
  const lo0 = TEST_LO + gap;
  const hi0 = TEST_HI - gap;
  const out = { ...ranges };
  for (const g of FILTER_GROUPS) {
    let { lo, hi } = ranges[g.id];
    lo = Math.max(lo, lo0);
    hi = Math.min(hi, hi0);
    if (hi - lo < 10) [lo, hi] = [Math.min(lo, hi0 - 10), Math.max(hi, lo0 + 10)];
    out[g.id] = { lo, hi };
  }
  return out;
}

export const apiGap = (f: DrFilter) => Object.fromEntries(FILTER_GROUPS.map((g) => [g.id, f.gap])) as Record<string, number>;

/** Tỉ lệ mục tiêu gửi backend (0–1); null khi tắt lấy mẫu theo khâu. */
export function phaseTargets(f: DrFilter): Record<string, number> | null {
  if (!f.phase.enabled) return null;
  const t: Record<string, number> = { squeeze: f.phase.squeeze / 100 };
  if (f.phase.extract != null) t.extract = f.phase.extract / 100;
  return t;
}

/** Thân `filter` của job train: lọc DR (khi `filtering`) và/hoặc lấy mẫu theo khâu. */
export function filterBody(f: DrFilter, filtering = true) {
  const targets = phaseTargets(f);
  return {
    ranges: filtering ? apiRanges(f.ranges) : null,
    gap: filtering ? apiGap(f) : null,
    demos: filtering ? f.demos : null,
    seed: f.seed,
    phase_sampling: targets ? { targets } : null,
  };
}

export function DrFilterPanel({
  datasetId,
  value,
  onChange,
  onPreview,
  train,
  validation,
}: {
  datasetId: string;
  value: DrFilter;
  onChange: (next: DrFilter) => void;
  onPreview?: (p: Preview | null) => void;
  train?: TrainContext;
  /** Validation của job train (val loss): bộ đi cùng hoặc phần giữ lại; backend đếm và cảnh báo khi quá nhỏ. */
  validation?: { dataset_id: string | null; holdout: number | null };
}) {
  const [preview, setPreview] = useState<Preview | null>(null);
  const [error, setError] = useState<string | null>(null);
  const targets = phaseTargets(value);
  const key = JSON.stringify([datasetId, value.enabled, value.ranges, value.demos, value.gap, targets, train, validation]);

  useEffect(() => {
    if (!datasetId) return;
    let live = true;
    const t = setTimeout(async () => {
      const { data, error: err } = await api
        .POST("/api/shelf-local/filter/preview", {
          body: {
            dataset_id: datasetId,
            ranges: value.enabled ? apiRanges(value.ranges) : null,
            gap: value.enabled ? apiGap(value) : null,
            demos: value.demos,
            phase_sampling: targets ? { targets, ...train } : null,
            validation_dataset_id: validation?.dataset_id ?? null,
            validation_holdout: validation?.dataset_id ? null : (validation?.holdout ?? null),
          },
        })
        .catch(() => ({ data: undefined, error: { detail: "Mất kết nối tới backend" } }));
      if (!live) return;
      setError(err ? errorMessage(err) : null);
      setPreview(data ?? null);
      onPreview?.(data ?? null);
    }, 350);
    return () => {
      live = false;
      clearTimeout(t);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);

  if (!datasetId) return null;
  if (error) return <p className="text-xs text-muted-foreground">Bộ lọc DR: {error}</p>;
  if (!preview) return null;
  const set = (patch: Partial<DrFilter>) => onChange({ ...value, ...patch });
  if (!preview.has_dr)
    return (
      <section className="grid gap-2">
        <p className="m-0 text-xs text-muted-foreground">
          Dataset này không lưu giá trị domain randomization từng episode nên không lọc được: train cả dataset.
        </p>
        <PhaseSampling preview={preview} value={value} set={set} />
      </section>
    );

  return (
    <section className={cn("grid gap-3 rounded-lg border p-3", value.enabled && "border-primary/40 bg-primary/5")}>
      <label className="flex cursor-pointer items-start gap-2 text-sm">
        <input
          type="checkbox"
          checked={value.enabled}
          onChange={(e) => set({ enabled: e.target.checked })}
          className="mt-0.5 accent-primary"
        />
        <span className="grid gap-0.5">
          <span className="font-medium">Lọc episode theo khoảng domain randomization</span>
          <span className="text-xs text-muted-foreground">
            Dataset có {preview.total.toLocaleString("vi-VN")} episode, {preview.known.toLocaleString("vi-VN")} episode có giá
            trị DR. Chỉ episode khớp khoảng được đưa vào train; khoảng này cũng dùng để lọc kịch bản validation ở bước Đánh giá.
          </span>
        </span>
      </label>
      {value.enabled ? (
        <>
          <div className="grid gap-3">
            <AxisLegend gap={value.gap} />
            {FILTER_GROUPS.map((g) => (
              <div key={g.id} className="grid gap-1">
                <div className="flex items-baseline justify-between gap-2 text-xs">
                  <span className="font-medium">{g.name}</span>
                  <span className="font-mono text-muted-foreground">
                    {value.ranges[g.id].lo}–{value.ranges[g.id].hi}
                  </span>
                </div>
                <Axis
                  r={value.ranges[g.id]}
                  gap={value.gap}
                  onChange={(r) => set({ ranges: { ...value.ranges, [g.id]: r } })}
                />
                <details className="group rounded-md text-xs">
                  <summary className="cursor-pointer list-none text-muted-foreground hover:text-foreground">
                    <span className="mr-1 inline-block transition-transform group-open:rotate-90">▸</span>
                    Khoảng randomize thật: {physicalSummary(g.id, value.ranges[g.id].lo, value.ranges[g.id].hi)}
                  </summary>
                  <table className="mt-1.5 w-full text-xs">
                    <tbody>
                      {physicalRanges(g.id, value.ranges[g.id].lo, value.ranges[g.id].hi).map((row) => (
                        <tr key={row.label} className="border-t align-top">
                          <td className="py-1 pr-2">{row.label}</td>
                          <td className="py-1 pr-2 font-mono whitespace-nowrap">
                            {row.lo === row.hi ? row.lo : `${row.lo} – ${row.hi}`}
                          </td>
                          <td className="py-1 text-muted-foreground">{row.note}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </details>
              </div>
            ))}
          </div>
          <div className="grid gap-3 sm:grid-cols-2">
            <div className="grid gap-1.5">
              <Label htmlFor="dr-demos">Số demo (bỏ trống = mọi episode khớp)</Label>
              <Input
                id="dr-demos"
                type="number"
                min={1}
                value={value.demos ?? ""}
                onChange={(e) => set({ demos: e.target.value ? Number(e.target.value) : null })}
              />
            </div>
            <div className="grid gap-1.5">
              <Label htmlFor="dr-seed">Seed lấy mẫu</Label>
              <Input id="dr-seed" type="number" min={0} value={value.seed} onChange={(e) => set({ seed: Number(e.target.value) })} />
            </div>
            <div className="grid gap-1.5">
              <Label htmlFor="dr-gap">Vùng đệm train–validation (đơn vị trục)</Label>
              <Input
                id="dr-gap"
                type="number"
                min={0}
                max={40}
                value={value.gap}
                onChange={(e) => {
                  const gap = e.target.value === "" ? DEFAULT_GAP : Number(e.target.value);
                  set({ gap, ranges: keepFromTest(value.ranges, gap) });
                }}
              />
              <span className="text-xs text-muted-foreground">
                Vùng đệm (vạch vàng) nằm quanh khoảng train và sát vùng Final Test. Khoảng train phải cách vùng Final Test ít
                nhất bằng vùng đệm; kịch bản trong vùng đệm không dùng làm validation.
              </span>
            </div>
          </div>
          <div className="grid gap-2 text-sm">
            <div>
              <span className="font-semibold tabular-nums">{preview.available.toLocaleString("vi-VN")}</span> episode khớp khoảng
              {value.demos ? ` · lấy ngẫu nhiên ${value.demos.toLocaleString("vi-VN")}` : ""}
            </div>
            {preview.train_episodes != null ? (
              <div className="text-xs text-muted-foreground">
                Train <span className="font-mono text-foreground">{preview.train_episodes.toLocaleString("vi-VN")}</span>{" "}
                episode · validation (val loss){" "}
                <span className="font-mono text-foreground">{(preview.val_episodes ?? 0).toLocaleString("vi-VN")}</span>{" "}
                episode. Validation chỉ dùng để chọn checkpoint theo val loss; kiểm theo suite trong sim là Noise Check (Dev)
                sau khi train.
              </div>
            ) : null}
            {(preview.warnings ?? []).map((w) => (
              <Notice key={w} tone={preview.ok ? "warn" : "error"}>
                {w}
              </Notice>
            ))}
            {(preview.range_warnings ?? []).map((w) => (
              <Notice key={w} tone="warn">
                {w}
              </Notice>
            ))}
          </div>
        </>
      ) : null}
      <PhaseSampling preview={preview} value={value} set={set} />
    </section>
  );
}

type Sampling = {
  k?: Record<string, number>;
  capped?: string[];
  lead_in_frames?: Record<string, number>;
  shares_before?: Record<string, number>;
  shares_after?: Record<string, number>;
  lead_in_share?: number;
  warnings?: string[];
  suggested_steps?: number | null;
  error?: string;
};
type Phases = {
  found?: number;
  total?: number;
  error?: string;
  profile?: { phase: string; frame_share: number; duration_s?: { median?: number | null } | null }[];
  sampling?: Sampling;
};

/**
 * "Lấy mẫu theo khâu" (spec 009 US2), nằm trong bộ lọc DR, không thêm mục mới: tăng tần suất khung của khâu kẹp (và rút
 * ra nếu đặt) lúc train. Mọi tỉ lệ, hệ số lặp và cảnh báo do backend tính từ dataset; trình duyệt chỉ hiện.
 */
export function computePhasePresets(reach: number | null, squeeze: number | null, extract: number | null) {
  const fR = reach && reach > 0 ? reach : 0.42;
  const fS = squeeze && squeeze > 0 ? squeeze : 0.1;
  const fE = extract && extract > 0 ? extract : 0.48;
  const kSqrt = Math.min(Math.sqrt(fR / fS), 4.0);
  const sqrtSqueeze = Math.min(30, Math.max(15, Math.round((100 * kSqrt * fS) / (kSqrt * fS + (1 - fS)))));
  const capSqueeze = Math.floor((100 * 4.0 * fS) / (4.0 * fS + (1 - fS)));
  const focusSqueeze = Math.min(32, Math.max(sqrtSqueeze + 4, capSqueeze));
  const bothSqueeze = Math.min(28, Math.max(18, Math.round((sqrtSqueeze + focusSqueeze) / 2)));
  const bothExtract = Math.min(82 - bothSqueeze, Math.max(Math.round(fE * 100), 46));
  return {
    natural: { enabled: false, squeeze: 30, extract: null as number | null, preset: "natural" as const },
    sqrt: { enabled: true, squeeze: sqrtSqueeze, extract: null as number | null, preset: "sqrt" as const },
    equal: { enabled: true, squeeze: 33, extract: 33 as number | null, preset: "equal" as const },
    squeeze: { enabled: true, squeeze: focusSqueeze, extract: null as number | null, preset: "squeeze" as const },
    both: { enabled: true, squeeze: bothSqueeze, extract: bothExtract, preset: "both" as const },
  };
}

function PhaseSampling({ preview, value, set }: { preview: Preview; value: DrFilter; set: (p: Partial<DrFilter>) => void }) {
  const [open, setOpen] = useState(value.phase.enabled);
  const [showCustom, setShowCustom] = useState(false);
  const ph = preview.phases as Phases | null | undefined;
  const phase = value.phase;
  const share = (k: string) => (ph?.profile ?? []).find((r) => r.phase === k)?.frame_share ?? null;
  const presets = computePhasePresets(share("reach"), share("squeeze"), share("extract"));

  useEffect(() => {
    if (phase.enabled && !open) setOpen(true);
  }, [phase.enabled, open]);

  useEffect(() => {
    if (!ph || !phase.preset) return;
    const p = presets[phase.preset];
    if (!p) return;
    if (phase.enabled !== p.enabled || phase.squeeze !== p.squeeze || phase.extract !== p.extract) {
      set({ phase: p });
    }
  }, [ph, phase.preset, phase.enabled, phase.squeeze, phase.extract, presets, set]);

  if (!ph) return null;
  const s = ph.sampling;
  const setPhase = (p: Partial<PhaseTargets>) => set({ phase: { ...phase, ...p } });
  const after = phase.enabled && s && !s.error ? s.shares_after : undefined;
  const activePreset = !phase.enabled
    ? "natural"
    : phase.preset
      ? phase.preset
      : !showCustom && phase.squeeze === presets.sqrt.squeeze && phase.extract === null
        ? "sqrt"
        : !showCustom && phase.squeeze === presets.equal.squeeze && phase.extract === presets.equal.extract
          ? "equal"
          : !showCustom && phase.squeeze === presets.squeeze.squeeze && phase.extract === null
            ? "squeeze"
            : !showCustom && phase.squeeze === presets.both.squeeze && phase.extract === presets.both.extract
              ? "both"
              : "custom";
  return (
    <div className="rounded-md border p-2 text-xs">
      <button
        type="button"
        aria-expanded={open}
        onClick={() => setOpen((o) => !o)}
        className="flex w-full cursor-pointer items-center text-left font-medium"
      >
        <span className={`mr-1 inline-block transition-transform ${open ? "rotate-90" : ""}`}>▸</span>
        Lấy mẫu theo khâu{phase.enabled ? " · đang bật" : ""}
      </button>
      {!open ? null : ph.error ? (
        <p className="mt-2 mb-0 text-muted-foreground">{ph.error}</p>
      ) : (
        <div className="mt-2 grid gap-2">
          <span className="text-muted-foreground">
            Chia mỗi episode thành tiếp cận / kẹp / rút ra theo lúc đóng kẹp: tìm được {ph.found ?? 0}/{ph.total ?? 0} episode.
          </span>
          <div className="grid items-start gap-3 md:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
            <table className="w-full">
              <thead>
                <tr className="text-left text-muted-foreground">
                  <th className="py-1 pr-2 font-medium">Khâu</th>
                  <th className="py-1 pr-2 font-medium">Tỉ lệ khung hiện tại</th>
                  <th className="py-1 pr-2 font-medium">Thời lượng (trung vị)</th>
                  {after ? <th className="py-1 font-medium">Sau khi tăng</th> : null}
                </tr>
              </thead>
              <tbody>
                {(ph.profile ?? []).map((r) => (
                  <tr key={r.phase} className="border-t">
                    <td className="py-1 pr-2">{PHASE_NAME[r.phase] ?? r.phase}</td>
                    <td className="py-1 pr-2 font-mono">{pctText(r.frame_share)}</td>
                    <td className="py-1 pr-2 font-mono">
                      {r.duration_s?.median != null ? `${r.duration_s.median.toLocaleString("vi-VN")} s` : "chưa đo"}
                    </td>
                    {after ? <td className="py-1 font-mono">{pctText(after[r.phase])}</td> : null}
                  </tr>
                ))}
              </tbody>
            </table>
            <PhaseBars profile={ph.profile ?? []} after={after} />
          </div>
          <div className="grid gap-2">
            <span className="font-medium text-foreground">Chọn chế độ lấy mẫu</span>
            <div className="grid gap-1.5 sm:grid-cols-3 lg:grid-cols-6">
              {(
                [
                  {
                    id: "natural",
                    title: "Tự nhiên (1×)",
                    desc: "Giữ nguyên tỉ lệ gốc",
                    apply: () => {
                      setShowCustom(false);
                      // cả preset: chỉ tắt `enabled` mà giữ preset cũ thì effect đồng bộ preset bật lại ngay
                      setPhase(presets.natural);
                    },
                  },
                  {
                    id: "sqrt",
                    title: "Nhẹ (Căn bậc 2)",
                    desc: "Tăng vừa phải khâu kẹp",
                    apply: () => {
                      setShowCustom(false);
                      setPhase(presets.sqrt);
                    },
                  },
                  {
                    id: "equal",
                    title: "Cân bằng 3 khâu",
                    desc: "Chia đều ~1/3 mỗi khâu",
                    apply: () => {
                      setShowCustom(false);
                      setPhase(presets.equal);
                    },
                  },
                  {
                    id: "squeeze",
                    title: "Ưu tiên Kẹp",
                    desc: "Khuyên dùng · tập trung kẹp",
                    apply: () => {
                      setShowCustom(false);
                      setPhase(presets.squeeze);
                    },
                  },
                  {
                    id: "both",
                    title: "Kẹp + Rút ra",
                    desc: "Tăng cả kẹp và rút khỏi kệ",
                    apply: () => {
                      setShowCustom(false);
                      setPhase(presets.both);
                    },
                  },
                  {
                    id: "custom",
                    title: "Tùy chỉnh",
                    desc: "Kéo tay tỉ lệ",
                    apply: () => {
                      setShowCustom(true);
                      if (!phase.enabled) setPhase({ enabled: true, preset: null });
                      else setPhase({ preset: null });
                    },
                  },
                ] as const
              ).map((p) => {
                const on = activePreset === p.id;
                return (
                  <button
                    key={p.id}
                    type="button"
                    onClick={p.apply}
                    className={`grid gap-0.5 rounded-lg border px-2.5 py-2 text-left transition-colors ${
                      on ? "border-primary bg-primary/10 ring-1 ring-primary/40" : "hover:bg-muted/60"
                    }`}
                  >
                    <span className="font-medium text-foreground">{p.title}</span>
                    <span className="text-[11px] text-muted-foreground">{p.desc}</span>
                  </button>
                );
              })}
            </div>
          </div>
          {phase.enabled && activePreset === "custom" ? (
            <div className="grid gap-3 sm:grid-cols-2">
              <PhaseSlider
                id="ph-squeeze"
                label="Mục tiêu khâu kẹp"
                value={phase.squeeze}
                current={share("squeeze")}
                onChange={(v) => setPhase({ squeeze: v ?? phase.squeeze, preset: null })}
              />
              <PhaseSlider
                id="ph-extract"
                label="Mục tiêu khâu rút ra"
                value={phase.extract}
                current={share("extract")}
                optional
                onChange={(v) => setPhase({ extract: v, preset: null })}
              />
            </div>
          ) : null}
          {phase.enabled && s ? (
            s.error ? (
              <Notice tone="error">{s.error}</Notice>
            ) : (
              <div className="grid gap-1">
                <span>
                  Hệ số lặp:{" "}
                  <span className="font-mono">
                    {Object.entries(s.k ?? {})
                      .map(([p, k]) => `${PHASE_NAME[p] ?? p} ×${k.toLocaleString("vi-VN")}`)
                      .join(", ") || "—"}
                  </span>
                  {s.capped?.length ? " (chạm trần ×5)" : ""} · khung dẫn trước:{" "}
                  <span className="font-mono">
                    {Object.entries(s.lead_in_frames ?? {})
                      .map(([p, n]) => `${PHASE_NAME[p] ?? p} ${n}`)
                      .join(", ") || "—"}
                  </span>{" "}
                  (chiếm {pctText(s.lead_in_share)} mẫu)
                </span>
                <span className="text-muted-foreground">
                  Mỗi batch không lặp lại một khung; khung thường vẫn được dùng ít nhất một lần mỗi epoch.
                </span>
                {(s.warnings ?? [])
                  .filter((w) => activePreset === "custom" || !w.includes("khung dẫn trước khâu cũng được tăng"))
                  .map((w) => (
                    <Notice key={w} tone="warn">
                      {w}
                      {s.suggested_steps ? ` Gợi ý: ${s.suggested_steps.toLocaleString("vi-VN")} bước.` : ""}
                    </Notice>
                  ))}
              </div>
            )
          ) : null}
        </div>
      )}
    </div>
  );
}

type PhaseRow = NonNullable<Phases["profile"]>[number];

/**
 * Biểu đồ cột nhóm: 3 khâu × (tỉ lệ khung hiện tại trong dataset, tỉ lệ sau khi tăng mẫu do backend tính). Một trục 0–100%,
 * số ghi trên mỗi cột, chú thích khi có hai dãy; rê chuột vào cột để xem số đầy đủ.
 */
function PhaseBars({ profile, after }: { profile: PhaseRow[]; after?: Record<string, number> }) {
  if (!profile.length) return null;
  const vals = profile.flatMap((r) => [r.frame_share, after?.[r.phase] ?? 0]);
  const top = Math.min(1, Math.max(0.1, Math.ceil(Math.max(...vals) * 10) / 10)); // trục tới 10% gần nhất trên giá trị lớn nhất
  const H = 120;
  const bar = (v: number | null | undefined, cls: string, title: string) => (
    <div className="flex h-full w-5 flex-col items-center justify-end" title={title}>
      <span className="mb-0.5 font-mono text-[10px] text-foreground tabular-nums">{pctText(v)}</span>
      <span className={cn("w-full rounded-t-[4px]", cls)} style={{ height: `${((v ?? 0) / top) * (H - 16)}px` }} />
    </div>
  );
  return (
    <figure className="m-0 grid gap-1.5" aria-label="Tỉ lệ khung theo khâu">
      <div className="relative flex items-end justify-around border-b border-border px-2" style={{ height: H }}>
        <span className="absolute top-0 left-0 font-mono text-[10px] text-muted-foreground">{pctText(top)}</span>
        {profile.map((r) => {
          const name = PHASE_NAME[r.phase] ?? r.phase;
          return (
            <div key={r.phase} className="flex h-full items-end gap-0.5">
              {bar(r.frame_share, "bg-muted-foreground/45", `${name}: ${pctText(r.frame_share)} khung trong dataset`)}
              {after ? bar(after[r.phase], "bg-primary", `${name}: ${pctText(after[r.phase])} mẫu sau khi tăng`) : null}
            </div>
          );
        })}
      </div>
      <div className="flex justify-around px-2 text-[11px] text-muted-foreground">
        {profile.map((r) => (
          <span key={r.phase}>{PHASE_NAME[r.phase] ?? r.phase}</span>
        ))}
      </div>
      {after ? (
        <figcaption className="flex flex-wrap gap-3 text-[11px] text-muted-foreground">
          <span className="flex items-center gap-1">
            <span className="size-2.5 rounded-sm bg-muted-foreground/45" /> Trong dataset
          </span>
          <span className="flex items-center gap-1">
            <span className="size-2.5 rounded-sm bg-primary" /> Sau khi tăng mẫu
          </span>
        </figcaption>
      ) : (
        <figcaption className="text-[11px] text-muted-foreground">Tỉ lệ khung trong dataset</figcaption>
      )}
    </figure>
  );
}

/** Thanh trượt mục tiêu (%) của một khâu, kèm số hiện tại; `optional`: bỏ chọn = giữ nguyên tỉ lệ của dataset. */
function PhaseSlider({
  id,
  label,
  value,
  current,
  optional = false,
  onChange,
}: {
  id: string;
  label: string;
  value: number | null;
  current: number | null;
  optional?: boolean;
  onChange: (v: number | null) => void;
}) {
  const now = current != null ? Math.round(current * 100) : null;
  const on = value != null;
  return (
    <div className="grid gap-1">
      <div className="flex items-baseline justify-between gap-2">
        <label htmlFor={id} className="flex items-center gap-1.5 text-xs font-medium">
          {optional ? (
            <input
              type="checkbox"
              checked={on}
              onChange={(e) => onChange(e.target.checked ? Math.max(now ?? 10, 1) : null)}
              aria-label={`Đặt ${label.toLowerCase()}`}
            />
          ) : null}
          {label}
        </label>
        <span className="font-mono text-xs tabular-nums">
          {on ? `${value}%` : "giữ nguyên"}
          {now != null ? <span className="text-muted-foreground"> · hiện {now}%</span> : null}
        </span>
      </div>
      <input
        id={id}
        type="range"
        min={1}
        max={95}
        step={1}
        value={value ?? now ?? 1}
        disabled={!on}
        onChange={(e) => onChange(Number(e.target.value))}
        className="w-full accent-primary disabled:opacity-40"
      />
    </div>
  );
}
