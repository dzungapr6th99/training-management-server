"use client";

import { useEffect, useState } from "react";

import { Notice, Tag, type TagTone } from "@/components/app";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog";
import { api, errorMessage, type Schema } from "@/lib/api/client";
import { type ShelfAnnotationsResponse } from "@/lib/shelfEval";

import { ImproveClient } from "./ImproveClient";
import { ShelfLocalImprove } from "./ShelfLocalImprove";
import { suiteName } from "@/lib/shelfSuites";

type Regression = Schema<"ShelfLocalRegression">;
type Failures = Schema<"ShelfLocalFailures">;

/**
 * Modal "So với bản trước" và "Cải thiện / train lại" (thay hai trang /compare/regression và /improve): dùng ở Pipeline,
 * Noise Check (Dev) và màn So sánh. Dữ liệu đọc khi mở modal.
 */
export function ModalHead({ title, sub }: { title: string; sub: string }) {
  return (
    <div className="grid gap-1 pr-6">
      <DialogTitle>{title}</DialogTitle>
      <DialogDescription>{sub}</DialogDescription>
    </div>
  );
}

type OpenProps = { open: boolean; onOpenChange: (open: boolean) => void };

export function RegressionDialog({
  open,
  onOpenChange,
  version,
  model,
  threshold,
}: OpenProps & { version: string; model: string; threshold: number }) {
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-w-4xl grid-rows-[auto_minmax(0,1fr)]">
        <ModalHead
          title="So với bản trước"
          sub={`Kịch bản ${version} / dev · ngưỡng ${Math.round(threshold * 100)}% · cùng kịch bản cho hai checkpoint`}
        />
        <div className="min-h-0 overflow-y-auto">
          {open ? <RegressionView version={version} model={model} threshold={threshold} /> : null}
        </div>
      </DialogContent>
    </Dialog>
  );
}

/** Tác vụ lấy hàng và bàn giao: cảnh lỗi → khoảng lọc DR → huấn luyện tiếp từ checkpoint. */
export function ImproveDialog({ open, onOpenChange, version, model }: OpenProps & { version: string; model: string }) {
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-w-5xl grid-cols-[minmax(0,1fr)] grid-rows-[auto_minmax(0,1fr)]">
        <ModalHead title="Huấn luyện cải thiện" sub={`Train tiếp từ ${model}, nhắm vào các cảnh lỗi`} />
        <div className="min-h-0 overflow-y-auto">{open ? <ImproveView version={version} model={model} /> : null}</div>
      </DialogContent>
    </Dialog>
  );
}

/** Bộ thử cũ (Franka shelf pick): rollout lỗi theo pha / sự kiện, tuyển cảnh sinh thêm demo. */
export function LegacyImproveDialog({
  open,
  onOpenChange,
  benchmark,
  modelId,
}: OpenProps & { benchmark: string; modelId: string }) {
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-w-5xl grid-cols-[minmax(0,1fr)] grid-rows-[auto_minmax(0,1fr)]">
        <ModalHead
          title={`Phân tích lỗi · ${modelId}`}
          sub="Rollout thất bại trên split dev, quy lỗi theo pha và sự kiện trạng thái, rồi tuyển cảnh để sinh thêm demo nhắm đích."
        />
        <div className="min-h-0 overflow-y-auto">
          {open ? <LegacyImproveView benchmark={benchmark} modelId={modelId} /> : null}
        </div>
      </DialogContent>
    </Dialog>
  );
}

/** Chữ dạng link mở một trong các modal trên (dùng trong bảng của màn So sánh, vốn dựng ở server). */
export function ModalLink({
  kind,
  version = "",
  model,
  threshold = 0.8,
  benchmark = "",
  children,
}: {
  kind: "regression" | "improve" | "legacy-improve";
  version?: string;
  model: string;
  threshold?: number;
  benchmark?: string;
  children: React.ReactNode;
}) {
  const [open, setOpen] = useState(false);
  return (
    <>
      <button type="button" onClick={() => setOpen(true)} className="w-fit text-left text-primary underline">
        {children}
      </button>
      {kind === "regression" ? (
        <RegressionDialog open={open} onOpenChange={setOpen} version={version} model={model} threshold={threshold} />
      ) : kind === "improve" ? (
        <ImproveDialog open={open} onOpenChange={setOpen} version={version} model={model} />
      ) : (
        <LegacyImproveDialog open={open} onOpenChange={setOpen} benchmark={benchmark} modelId={model} />
      )}
    </>
  );
}

const STATE: Record<string, { label: string; tone: TagTone }> = {
  strong: { label: "Đạt", tone: "pass" },
  weak: { label: "Không đạt", tone: "fail" },
  needs_more: { label: "Cảnh báo", tone: "warn" },
};
const CHANGE: Record<string, string> = {
  better: "rõ",
  worse: "rõ",
  slightly_better: "chưa chắc",
  slightly_worse: "chưa chắc",
  same: "như cũ",
  missing: "thiếu một bên",
};
const side = (s?: { k: number; n: number; rate?: number | null } | null) =>
  s ? `${Math.round((s.rate ?? 0) * 100)}% (${s.k}/${s.n})` : "—";

/** Bảng điểm checkpoint này so với checkpoint khác (mặc định: checkpoint cha) trên cùng kịch bản dev. */
export function RegressionView({ version, model, threshold }: { version: string; model: string; threshold: number }) {
  const [models, setModels] = useState<string[]>([]);
  const [base, setBase] = useState("");
  const [res, setRes] = useState<{ base: string; data?: Regression; error?: string } | null>(null);

  useEffect(() => {
    void api
      .GET("/api/shelf-local/runs", { params: { query: { version } } })
      .catch(() => ({ data: undefined }))
      .then((r) =>
        setModels([...new Set((r.data ?? []).map((x) => x.model_id).filter((m): m is string => !!m && m !== model))]),
      );
  }, [version, model]);

  useEffect(() => {
    let alive = true;
    void api
      .GET("/api/shelf-local/regression", {
        params: { query: { version, model_id: model, base_model_id: base || undefined, threshold } },
      })
      .catch(() => ({ data: undefined, error: { detail: "Không gọi được backend" } }))
      .then((r) => {
        if (alive) setRes(r.data ? { base, data: r.data } : { base, error: errorMessage("error" in r ? r.error : undefined) });
      });
    return () => {
      alive = false;
    };
  }, [version, model, base, threshold]);

  const data = res?.base === base ? res.data : undefined;
  return (
    <div className="grid gap-3 text-sm">
      <label className="flex flex-wrap items-center gap-2 font-medium">
        So <span className="font-mono">{model}</span> với
        <select
          value={base}
          onChange={(e) => setBase(e.target.value)}
          className="h-9 rounded-md border bg-background px-2 font-normal"
        >
          <option value="">checkpoint cha (mặc định)</option>
          {models.map((m) => (
            <option key={m} value={m}>
              {m}
            </option>
          ))}
        </select>
      </label>
      {res?.base !== base ? (
        <p className="text-muted-foreground">Đang so…</p>
      ) : !data ? (
        <Notice tone="error">{res?.error}</Notice>
      ) : (
        <>
          {data.illustrative ? <Notice tone="warn">Số minh hoạ, không phải kết quả model thật.</Notice> : null}
          <p className="m-0">
            <span className="font-mono">{data.model_id}</span> so với <span className="font-mono">{data.base_model_id}</span> ·{" "}
            {data.shared_scenarios} kịch bản chung
            {(data.warnings ?? []).map((w) => ` · ${w}`)}
          </p>
          <div className="overflow-x-auto">
            <table className="w-full min-w-[600px]">
              <thead className="text-left text-xs text-muted-foreground">
                <tr>
                  <th className="py-2 pr-3">Kịch bản</th>
                  <th className="py-2 pr-3">Trước</th>
                  <th className="py-2 pr-3">Sau</th>
                  <th className="py-2 pr-3 text-right">Chênh SR</th>
                  <th className="py-2 pr-3">Kết luận sau</th>
                </tr>
              </thead>
              <tbody>
                {data.rows.map((r) => {
                  const d = r.delta_pp;
                  const tone = d == null || d === 0 ? "" : d > 0 ? "text-success" : "text-danger";
                  return (
                    <tr key={r.suite} className="border-t">
                      <td className="py-2 pr-3" title={r.suite}>{suiteName(r.suite)}</td>
                      <td className="py-2 pr-3 font-mono text-xs">{side(r.base)}</td>
                      <td className="py-2 pr-3 font-mono text-xs">{side(r.cand)}</td>
                      <td className={`py-2 pr-3 text-right font-mono tabular-nums ${tone}`}>
                        {d == null ? "—" : `${d > 0 ? "+" : d < 0 ? "−" : "±"}${Math.abs(d)} điểm`}
                        <span className="ml-1 text-xs text-muted-foreground">({CHANGE[r.change]})</span>
                      </td>
                      <td className="py-2 pr-3">
                        {r.cand ? (
                          <Tag tone={STATE[r.cand.state]?.tone ?? "neutral"}>{STATE[r.cand.state]?.label ?? r.cand.state}</Tag>
                        ) : null}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <p className="m-0 text-xs text-muted-foreground">
            “rõ” = hai khoảng Wilson 95% không chồng nhau; “chưa chắc” = chênh nằm trong sai số, chạy thêm để chắc hơn.
          </p>
        </>
      )}
    </div>
  );
}

export const BASELINES = [
  { id: "classic_bt", label: "Behaviour Tree" },
  { id: "hybrid_bt", label: "Behaviour Tree + VLM" },
] as const;

const pct = (k: number, n: number) => (n ? `${Math.round((k / n) * 100)}%` : "—");

/** Một ô điểm: tỉ lệ to, k/n nhỏ bên dưới. */
function Score({ k, n }: { k: number; n: number }) {
  return (
    <span className="grid leading-tight">
      <span className="font-mono tabular-nums">{pct(k, n)}</span>
      <span className="font-mono text-[11px] text-muted-foreground tabular-nums">
        {k}/{n}
      </span>
    </span>
  );
}

/** Chênh của checkpoint so với một mốc: màu chỉ khi rõ (Wilson không chồng nhau), còn lại để xám. */
export function Delta({ d, change = "same" }: { d?: number | null; change?: string }) {
  if (d == null) return <span className="text-muted-foreground">—</span>;
  const tone =
    d > 0 ? "bg-success-soft text-success ring-success/20" : d < 0 ? "bg-danger-soft text-danger ring-danger/20" : "bg-muted text-muted-foreground ring-border";
  return (
    <span
      className={`inline-flex min-w-10 justify-center rounded-full px-1.5 py-0.5 font-mono text-[11px] font-medium tabular-nums ring-1 ring-inset ${tone}`}
      title={CHANGE[change]}
    >
      {d > 0 ? "+" : d < 0 ? "−" : "±"}
      {Math.abs(d)}
    </span>
  );
}

/**
 * Checkpoint so với hai mốc không học (Behaviour Tree, Behaviour Tree + VLM) trên cùng kịch bản dev: mỗi suite một hàng, mỗi mốc một
 * cột điểm kèm chênh (điểm %). Dùng trong phần Đánh giá kịch bản của modal chi tiết checkpoint.
 */
export type BaselineRes = Record<string, { data?: Regression; error?: string }>;

/** Đọc bảng so của checkpoint với từng mốc (null khi đang đọc). `split` "test": trên các trial Final Test của checkpoint. */
export function useBaselineCompare(
  version: string,
  model: string,
  threshold: number,
  enabled = true,
  split: "dev" | "test" = "dev",
): BaselineRes | null {
  const [res, setRes] = useState<{ key: string; val: BaselineRes } | null>(null);
  const key = `${version}|${model}|${threshold}|${split}`;
  useEffect(() => {
    if (!enabled) return;
    let alive = true;
    void Promise.all(
      BASELINES.map((b) =>
        api
          .GET("/api/shelf-local/regression", {
            params: { query: { version, model_id: model, base_model_id: b.id, threshold, split } },
          })
          .catch(() => ({ data: undefined, error: { detail: "Không gọi được backend" } }))
          .then((r) => [b.id, r.data ? { data: r.data } : { error: errorMessage("error" in r ? r.error : undefined) }] as const),
      ),
    ).then((all) => {
      if (alive) setRes({ key, val: Object.fromEntries(all) });
    });
    return () => {
      alive = false;
    };
  }, [version, model, threshold, enabled, split, key]);
  return res?.key === key ? res.val : null;
}

function sumRows(rows: Regression["rows"], side: "base" | "cand") {
  return rows.reduce((a, r) => ({ k: a.k + (r[side]?.k ?? 0), n: a.n + (r[side]?.n ?? 0) }), { k: 0, n: 0 });
}

/** Tổng k/n của từng mốc trên các kịch bản chung (mốc chưa có lượt thì bỏ). */
export function baselineTotals(res: BaselineRes | null): { label: string; k: number; n: number }[] {
  if (!res) return [];
  return BASELINES.filter((b) => res[b.id]?.data).map((b) => ({ label: b.label, ...sumRows(res[b.id]!.data!.rows, "base") }));
}

/** Một dòng: "Checkpoint 93% · Behaviour Tree 91% (+2) · Behaviour Tree + VLM 85% (+8)". */
export function baselineSummary(res: BaselineRes | null): string {
  if (!res) return "Đang so…";
  const ok = BASELINES.filter((b) => res[b.id]?.data);
  if (!ok.length) return "Chưa có lượt mốc trên cùng kịch bản";
  const c = sumRows(res[ok[0].id]!.data!.rows, "cand");
  const parts = [`Checkpoint ${pct(c.k, c.n)}`];
  for (const b of BASELINES) {
    const rows = res[b.id]?.data?.rows;
    if (!rows) {
      parts.push(`${b.label} —`);
      continue;
    }
    const t = sumRows(rows, "base");
    const d = t.n && c.n ? Math.round((c.k / c.n - t.k / t.n) * 100) : null;
    parts.push(`${b.label} ${pct(t.k, t.n)}${d == null ? "" : ` (${d > 0 ? "+" : d < 0 ? "−" : "±"}${Math.abs(d)})`}`);
  }
  return parts.join(" · ");
}

/**
 * Checkpoint so với hai mốc không học (Behaviour Tree, Behaviour Tree + VLM) trên cùng kịch bản dev: mỗi suite một hàng, mỗi mốc một
 * cột điểm kèm chênh (điểm %). Dùng trong modal chi tiết checkpoint; nơi chứa đã đọc sẵn thì truyền `data`.
 */
export function BaselineCompare({
  version,
  model,
  threshold,
  data,
}: {
  version: string;
  model: string;
  threshold: number;
  data?: BaselineRes | null;
}) {
  const own = useBaselineCompare(version, model, threshold, data === undefined);
  const res = data === undefined ? own : data;
  if (!res) return <p className="m-0 text-sm text-muted-foreground">Đang so…</p>;
  const ok = BASELINES.filter((b) => res[b.id]?.data);
  if (!ok.length) return <Notice tone="error">{res[BASELINES[0].id]?.error ?? "Chưa có lượt mốc trên cùng kịch bản."}</Notice>;

  // Hàng theo thứ tự suite của mốc đầu tiên có dữ liệu; điểm checkpoint lấy từ bất kỳ mốc nào (như nhau).
  const suites = [...new Set(ok.flatMap((b) => res[b.id]!.data!.rows.map((r) => r.suite)))];
  const row = (b: string, s: string) => res[b]?.data?.rows.find((r) => r.suite === s);
  const cand = (s: string) => ok.map((b) => row(b.id, s)?.cand).find(Boolean) ?? null;
  const total = (pick: (s: string) => { k: number; n: number } | null | undefined) =>
    suites.reduce((a, s) => ({ k: a.k + (pick(s)?.k ?? 0), n: a.n + (pick(s)?.n ?? 0) }), { k: 0, n: 0 });
  const candTotal = total(cand);

  return (
    <div className="grid gap-2 text-sm">
      <div className="overflow-x-auto">
        <table className="w-full min-w-[420px]">
          <thead className="text-left text-xs text-muted-foreground">
            <tr>
              <th className="py-1.5 pr-3 font-medium">Kịch bản</th>
              <th className="py-1.5 pr-3 font-medium">Checkpoint</th>
              {BASELINES.map((b) => (
                <th key={b.id} className="py-1.5 pr-3 font-medium" colSpan={2}>
                  {b.label}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {suites.map((s) => {
              const c = cand(s);
              return (
                <tr key={s} className="border-t">
                  <td className="py-1.5 pr-3" title={s}>{suiteName(s)}</td>
                  <td className="py-1.5 pr-3">{c ? <Score k={c.k} n={c.n} /> : "—"}</td>
                  {BASELINES.map((b) => {
                    const r = row(b.id, s);
                    return [
                      <td key={`${b.id}-s`} className="py-1.5 pr-2">
                        {r?.base ? <Score k={r.base.k} n={r.base.n} /> : <span className="text-muted-foreground">—</span>}
                      </td>,
                      <td key={`${b.id}-d`} className="py-1.5 pr-4">
                        {r ? <Delta d={r.delta_pp} change={r.change} /> : null}
                      </td>,
                    ];
                  })}
                </tr>
              );
            })}
            <tr className="border-t-2 font-medium">
              <td className="py-1.5 pr-3">Tổng</td>
              <td className="py-1.5 pr-3">
                <Score {...candTotal} />
              </td>
              {BASELINES.map((b) => {
                const t = total((s) => row(b.id, s)?.base);
                const d = t.n && candTotal.n ? Math.round((candTotal.k / candTotal.n - t.k / t.n) * 100) : null;
                return [
                  <td key={`${b.id}-s`} className="py-1.5 pr-2">
                    {t.n ? <Score {...t} /> : <span className="text-muted-foreground">—</span>}
                  </td>,
                  <td key={`${b.id}-d`} className="py-1.5 pr-4">
                    <Delta d={d} change="same" />
                  </td>,
                ];
              })}
            </tr>
          </tbody>
        </table>
      </div>
      {BASELINES.filter((b) => !res[b.id]?.data).map((b) => (
        <Notice key={b.id}>
          {b.label}: {res[b.id]?.error ?? "chưa có lượt trên cùng kịch bản"}
        </Notice>
      ))}
      <p className="m-0 text-xs text-muted-foreground">Chênh = điểm % của checkpoint trừ mốc.</p>
    </div>
  );
}

/** Trial thất bại của checkpoint trên dev, chọn để tính khoảng lọc DR rồi sang Huấn luyện. */
function ImproveView({ version, model }: { version: string; model: string }) {
  const [res, setRes] = useState<{ data?: Failures; error?: string } | null>(null);
  useEffect(() => {
    void api
      .GET("/api/shelf-local/failures", { params: { query: { version, model_id: model } } })
      .catch(() => ({ data: undefined, error: { detail: "Không gọi được backend" } }))
      .then((r) => setRes(r.data ? { data: r.data } : { error: errorMessage("error" in r ? r.error : undefined) }));
  }, [version, model]);
  if (!res) return <p className="text-sm text-muted-foreground">Đang đọc trial thất bại…</p>;
  if (!res.data) return <Notice tone="error">{res.error}</Notice>;
  return <ShelfLocalImprove data={res.data} version={version} model={model} />;
}

function LegacyImproveView({ benchmark, modelId }: { benchmark: string; modelId: string }) {
  const [res, setRes] = useState<{ data?: ShelfAnnotationsResponse; error?: string } | null>(null);
  useEffect(() => {
    void api
      .GET("/api/shelf/annotations", { params: { query: { benchmark, model_id: modelId, annotate: false } } })
      .catch(() => ({ data: undefined, error: { detail: "Không gọi được backend" } }))
      .then((r) =>
        setRes(r.data ? { data: r.data as ShelfAnnotationsResponse } : { error: errorMessage("error" in r ? r.error : undefined) }),
      );
  }, [benchmark, modelId]);
  if (!res) return <p className="text-sm text-muted-foreground">Đang đọc rollout thất bại…</p>;
  if (!res.data) return <Notice tone="error">{res.error ?? "Không tải được dữ liệu phân tích lỗi"}</Notice>;
  return <ImproveClient initial={res.data} benchmark={benchmark} modelId={modelId} />;
}
