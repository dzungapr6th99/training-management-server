"use client";

import Link from "next/link";
import { ChevronRight } from "lucide-react";
import { useEffect, useMemo, useState } from "react";

import { Button, Notice, Tag } from "@/components/app";
import { api, errorMessage, type Schema } from "@/lib/api/client";
import { GROUPS } from "@/lib/shelfScope";
import { fcName, suiteName } from "@/lib/shelfSuites";

import { TrainFormDialog } from "./TrainFormDialog";

type Failures = Schema<"ShelfLocalFailures">;

/** Khâu dừng và trục DR hiện bằng tên; mã gốc để rê chuột. */
const STAGE_LABEL: Record<string, string> = {
  reach: "Tiếp cận", squeeze: "Kẹp", grasp: "Kẹp", extract: "Rút ra", lift: "Nhấc lên", handoff: "Bàn giao",
};
const DR_LABEL: Record<string, string> = {
  visual: "Ánh sáng", physical: "Khối lượng, ma sát", spatial_jitter: "Lệch vị trí", spatial_behind: "Che khuất",
};
/** E04-dev-3 → Bị che khuất #3. */
const sceneName = (id: string) => {
  const [suite, , n] = id.split("-");
  return n ? `${suiteName(suite)} #${n}` : id;
};
type Ranges = Schema<"ImproveRanges">;

/**
 * Cải thiện cho tác vụ telemetry lỗi (spec 008): xem trial thất bại trên split dev theo lớp lỗi FC01–FC08, chọn các kịch
 * bản muốn nhắm (mặc định chọn hết, danh sách đóng sẵn), khoảng lọc DR tự tính lại theo lựa chọn, rồi mở form huấn luyện (modal) với bộ lọc điền sẵn để train tiếp từ checkpoint.
 * Không sinh dữ liệu mới: chỉ lọc từ dataset đã sinh.
 */
export function ShelfLocalImprove({ data, version, model }: { data: Failures; version: string; model: string }) {
  const [fc, setFc] = useState<string | null>(null);
  const [picked, setPicked] = useState<Set<string>>(() => new Set(data.trials.map((t) => t.scenario)));
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [ranges, setRanges] = useState<Ranges | null>(null);
  const [trainOpen, setTrainOpen] = useState(false);
  const shown = useMemo(() => data.trials.filter((t) => !fc || (t.fc ?? []).includes(fc)), [data.trials, fc]);

  function toggle(id: string) {
    setPicked((p) => {
      const n = new Set(p);
      if (n.has(id)) n.delete(id);
      else n.add(id);
      return n;
    });
  }

  // Khoảng lọc tính lại mỗi lần đổi lựa chọn (chờ 300 ms để gộp các lần tick liên tiếp).
  const key = [...picked].sort().join(",");
  useEffect(() => {
    if (!key) {
      setRanges(null);
      return;
    }
    let alive = true;
    setBusy(true);
    const t = setTimeout(async () => {
      const { data: out, error: err } = await api
        .POST("/api/shelf-local/improve/ranges", { body: { version, model_id: model, scenario_ids: key.split(",") } })
        .catch(() => ({ data: undefined, error: { detail: "Mất kết nối tới backend" } }));
      if (!alive) return;
      setBusy(false);
      setError(err || !out ? errorMessage(err, "Không tính được khoảng") : null);
      setRanges(err || !out ? null : out);
    }, 300);
    return () => {
      alive = false;
      clearTimeout(t);
    };
  }, [key, version, model]);

  return (
    <div className="grid gap-4">
      <details className="group rounded-xl border">
        <summary className="flex cursor-pointer list-none items-center gap-2 px-4 py-3 text-sm [&::-webkit-details-marker]:hidden">
          <ChevronRight className="size-4 text-muted-foreground transition-transform group-open:rotate-90" aria-hidden />
          <span className="font-semibold">
            Đã chọn {picked.size}/{data.trials.length} cảnh lỗi
          </span>
          <span className="text-xs text-muted-foreground">· mở để bỏ chọn bớt</span>
        </summary>
        <div className="grid gap-3 border-t p-3">
        <div className="flex flex-wrap items-center gap-1.5 text-xs">
          <span className="font-semibold text-muted-foreground">Lọc theo lỗi:</span>
          <button
            type="button"
            onClick={() => setFc(null)}
            className={`rounded-full border px-2.5 py-0.5 ${fc === null ? "border-primary/40 bg-primary/8 font-semibold" : ""}`}
          >
            tất cả
          </button>
          {Object.entries(data.fc_counts).map(([k, n]) => (
            <button
              key={k}
              type="button"
              title={k}
              onClick={() => setFc(k)}
              className={`rounded-full border px-2.5 py-0.5 ${fc === k ? "border-primary/40 bg-primary/8 font-semibold" : ""}`}
            >
              {fcName(k)} ×{n}
            </button>
          ))}
        </div>

        <div className="overflow-x-auto rounded-xl border">
          <table className="w-full min-w-[760px] text-sm">
            <thead>
              <tr className="border-b text-left text-xs text-muted-foreground">
                <th className="px-3 py-2">
                  <input
                    type="checkbox"
                    aria-label="Chọn tất cả đang hiện"
                    checked={shown.length > 0 && shown.every((t) => picked.has(t.scenario))}
                    onChange={(e) => {
                      setRanges(null);
                      setPicked((p) => {
                        const n = new Set(p);
                        for (const t of shown) {
                          if (e.target.checked) n.add(t.scenario);
                          else n.delete(t.scenario);
                        }
                        return n;
                      });
                    }}
                    className="accent-primary"
                  />
                </th>
                <th className="px-3 py-2 font-medium">Kịch bản</th>
                <th className="px-3 py-2 font-medium">Vật</th>
                <th className="px-3 py-2 font-medium">Dừng ở</th>
                <th className="px-3 py-2 font-medium">Lỗi</th>
                <th className="px-3 py-2 font-medium">Mức nhiễu</th>
                <th className="px-3 py-2 font-medium">Khoảng train</th>
              </tr>
            </thead>
            <tbody>
              {shown.map((t) => (
                <tr key={t.scenario} className="border-b last:border-0">
                  <td className="px-3 py-1.5">
                    <input
                      type="checkbox"
                      checked={picked.has(t.scenario)}
                      onChange={() => toggle(t.scenario)}
                      className="accent-primary"
                      aria-label={`Chọn ${t.scenario}`}
                    />
                  </td>
                  <td className="px-3 py-1.5 text-xs" title={t.scenario}>
                    {sceneName(t.scenario)}
                  </td>
                  <td className="px-3 py-1.5 text-xs">{t.target ?? "—"}</td>
                  <td className="whitespace-nowrap px-3 py-1.5 text-xs" title={t.stage ?? undefined}>
                    {t.stage ? (STAGE_LABEL[t.stage] ?? t.stage) : "—"}
                  </td>
                  <td className="px-3 py-1.5 text-xs">
                    {(t.fc ?? []).map((k) => (
                      <span key={k} className="mr-2" title={k}>
                        {fcName(k)}
                      </span>
                    ))}
                  </td>
                  <td className="px-3 py-1.5 text-xs text-muted-foreground">
                    {Object.entries(t.scope ?? {})
                      .filter(([, v]) => typeof v === "number" && v !== 50)
                      .map(([k, v]) => `${DR_LABEL[k] ?? k} ${Math.round(v as number)}`)
                      .join(" · ") || "chuẩn"}
                  </td>
                  <td className="px-3 py-1.5">
                    {t.label ? <Tag tone={t.label === "ood" ? "warn" : "neutral"}>{t.label === "ood" ? "ngoài" : "trong"}</Tag> : null}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        </div>
      </details>

      {error ? <Notice tone="error">{error}</Notice> : null}
      {!picked.size ? (
        <Notice>Chọn ít nhất một cảnh lỗi để có khoảng lọc.</Notice>
      ) : (
        <section className={`grid gap-3 rounded-xl border p-4 text-sm transition-opacity ${busy ? "opacity-60" : ""}`}>
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <span
              className="font-semibold"
              title="Khoảng = [nhỏ nhất − 10, lớn nhất + 10] của giá trị khác cảnh chuẩn, kẹp trong 10–90; dùng để lọc dữ liệu đã sinh."
            >
              Khoảng lọc dữ liệu
            </span>
            <span className="text-xs text-muted-foreground">{busy ? "Đang tính…" : `từ ${picked.size} cảnh lỗi`}</span>
          </div>
          <ul className="m-0 grid list-none gap-2 p-0">
            {GROUPS.map((g) => {
              const r = ranges?.ranges[g.id];
              return (
                <li key={g.id} className="grid grid-cols-[minmax(0,1fr)] items-center gap-1 sm:grid-cols-[14rem_minmax(0,1fr)_5.5rem] sm:gap-3">
                  <span className={r ? "" : "text-muted-foreground"}>{g.name}</span>
                  <span className="relative h-2 rounded-full bg-muted" aria-hidden>
                    {r ? (
                      <span
                        className="absolute inset-y-0 rounded-full bg-primary"
                        style={{ left: `${r[0]}%`, width: `${Math.max(1, r[1] - r[0])}%` }}
                      />
                    ) : null}
                  </span>
                  <span className="mono text-xs tabular-nums sm:text-right">
                    {r ? `${Math.round(r[0])}–${Math.round(r[1])}` : "giữ mặc định"}
                  </span>
                </li>
              );
            })}
          </ul>
          <div className="flex flex-wrap items-center gap-2">
            <Button kind="primary" disabled={!ranges || busy} onClick={() => setTrainOpen(true)}>
              Train tiếp với bộ lọc này
            </Button>
            {ranges?.dataset_id ? (
              <span className="text-xs text-muted-foreground">dataset gợi ý: {ranges.dataset_id}</span>
            ) : null}
          </div>
          {ranges ? (
            <TrainFormDialog
              open={trainOpen}
              onOpenChange={setTrainOpen}
              initModel={model}
              datasetId={ranges.dataset_id}
              ranges={ranges.ranges as Record<string, number[]>}
            />
          ) : null}
        </section>
      )}
      <p className="text-xs text-muted-foreground">
        Kịch bản dev chỉ dùng để tính khoảng, không đưa vào train. Sau khi train, so điểm với bản này ở{" "}
        <Link href="/compare?task=local">So sánh</Link>.
      </p>
    </div>
  );
}
