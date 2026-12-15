"use client";

import { Fragment, useState } from "react";

import { Notice, Tag, type TagTone } from "@/components/app";
import { type Schema } from "@/lib/api/client";

import { MiniFunnel } from "./ProgressFunnel";
import { fcName, suiteName } from "@/lib/shelfSuites";

type Result = Schema<"ShelfLocalResult">;
type Suite = Schema<"PooledSuiteResult">;

/** Nhãn kết luận dùng lại thuật ngữ của app cũ (Đạt / Không đạt / Chưa kết luận …). */
export const STATE: Record<string, { label: string; tone: TagTone }> = {
  strong: { label: "Đạt", tone: "pass" },
  weak: { label: "Không đạt", tone: "fail" },
  needs_more: { label: "Cảnh báo", tone: "warn" },
  incomplete: { label: "Thiếu lượt thử", tone: "info" },
  unsupported: { label: "Chưa chạy", tone: "neutral" },
};
const WEAK_IN: Record<string, string> = {
  id: "yếu cả trong khoảng huấn luyện",
  ood: "yếu ngoài khoảng huấn luyện",
  both: "yếu cả trong và ngoài khoảng",
  unknown: "không rõ khoảng huấn luyện",
};

const pct = (x: number | null | undefined) => (x == null ? "—" : `${Math.round(x * 100)}%`);
const sec = (x: number | null | undefined) =>
  x == null ? "chưa đo" : `${x.toLocaleString("vi-VN", { maximumFractionDigits: 1 })} s`;
/** Lý do loại lượt chạy do backend ghi khi phiên bản chấm điểm khác (spec 009). */
const SCORING_MISMATCH = "khác phiên bản chấm";

export function ResultsTable({
  data,
  version,
  threshold,
}: {
  data: Result;
  version: string;
  model: string | null;
  threshold: number;
}) {
  const ran = data.suites.filter((s) => s.n > 0 || s.state !== "unsupported");
  const [open, setOpen] = useState<string | null>(data.weakest ?? null);
  const weakest = data.suites.find((s) => s.suite === data.weakest);
  const stopped = Object.fromEntries((data.stopped_suites ?? []).map((x) => [x.suite, x]));
  const oldScoring = (data.excluded_runs ?? []).filter((r) => r.reason === SCORING_MISMATCH);
  const tm = data.timing;

  if (ran.length === 0) {
    return <Notice tone="plain">Chưa có lượt screening nào cho checkpoint này trên kịch bản {version}.</Notice>;
  }
  return (
    <div className="flex flex-col gap-4">
      {weakest ? (
        <Notice tone="error">
          Yếu nhất: <strong title={weakest.suite}>{suiteName(weakest.suite)}</strong> — {weakest.k}/{weakest.n}
          {weakest.weak_in ? `, ${WEAK_IN[weakest.weak_in] ?? weakest.weak_in}` : ""}
          {weakest.top_fc ? `, lỗi chính: ${fcName(weakest.top_fc)}` : ""}.
        </Notice>
      ) : null}
      {oldScoring.length ? (
        <Notice tone="warn">
          {oldScoring.length} lượt chạy chấm theo phiên bản cũ nên không gộp vào kết quả {data.scoring_version}. Chấm lại các
          lượt đó (không cần chạy sim) để gộp: {oldScoring.map((r) => r.run_id).join(", ")}.
        </Notice>
      ) : null}
      <div className="overflow-x-auto">
        <table className="w-full min-w-[880px] text-sm">
          <thead>
            <tr className="border-b text-left text-muted-foreground">
              <th className="py-2 pr-3 font-medium">Bộ thử</th>
              <th className="w-56 py-2 pr-3 font-medium">Tỉ lệ (Wilson 95%)</th>
              <th className="py-2 pr-3 font-medium">Trong khoảng</th>
              <th className="py-2 pr-3 font-medium">Ngoài khoảng</th>
              <th className="py-2 pr-3 font-medium" title="Đóng kẹp · Giữ đúng vật · Kéo ra · Vào thùng">Tiến độ</th>
              <th className="py-2 pr-3 font-medium">Lỗi chính</th>
              <th className="py-2 pr-3 font-medium">Kết luận</th>
            </tr>
          </thead>
          <tbody>
            {ran.map((s) => (
              <Fragment key={s.suite}>
                <tr className="border-b">
                  <td className="py-2 pr-3">
                    <button
                      type="button"
                      onClick={() => setOpen(open === s.suite ? null : s.suite)}
                      aria-expanded={open === s.suite}
                      className="flex items-center gap-1.5 text-left"
                    >
                      <span className="text-muted-foreground">{open === s.suite ? "▾" : "▸"}</span>
                      <span title={s.suite}>{suiteName(s.suite)}</span>
                      {s.weakest ? <Tag tone="fail">yếu nhất</Tag> : null}
                    </button>
                  </td>
                  <td className="py-2 pr-3">
                    <WilsonBar s={s} threshold={threshold} />
                  </td>
                  <LabelCell kn={s.by_label?.id} threshold={threshold} />
                  <LabelCell kn={s.by_label?.ood} threshold={threshold} />
                  <td className="py-2 pr-3">
                    <MiniFunnel p={s.progress} />
                  </td>
                  <td className="py-2 pr-3 text-xs" title={s.top_fc ?? undefined}>{s.top_fc ? fcName(s.top_fc) : "—"}</td>
                  <td className="py-2 pr-3">
                    {stopped[s.suite] ? (
                      <span title={stopped[s.suite].note}>
                        <Tag tone="fail">{stopped[s.suite].status}</Tag>
                        <span className="ml-1 font-mono text-xs text-muted-foreground">
                          dừng sớm {stopped[s.suite].k}/{stopped[s.suite].n}
                        </span>
                      </span>
                    ) : (
                      <Tag tone={STATE[s.state]?.tone ?? "neutral"}>{STATE[s.state]?.label ?? s.state}</Tag>
                    )}
                  </td>
                </tr>
                {open === s.suite ? (
                  <tr className="border-b bg-muted/40">
                    <td colSpan={7} className="py-3 pr-3 text-xs leading-relaxed">
                      <div>
                        <strong>Wilson 95%:</strong> {pct(s.lo)}–{pct(s.hi)} ·{" "}
                        <strong>Lượt góp ({s.rounds}):</strong>{" "}
                        {(s.runs ?? []).map((r) => `${r.k}/${r.n}`).join(" + ") || "—"} · còn {s.cap_left} trial trong trần,{" "}
                        {s.slots_left} kịch bản chưa xét
                      </div>
                      <div>
                        <strong>Lớp lỗi:</strong>{" "}
                        {Object.entries(s.fc)
                          .filter(([, v]) => v.count > 0)
                          .map(([k, v]) => `${fcName(k)} ${v.count}/${v.measured_n}${v.measured_n ? ` (${Math.round((v.count / v.measured_n) * 100)}%)` : ""}`)
                          .join(" · ") || "không có lỗi"}
                      </div>
                      {stopped[s.suite] ? (
                        <div>
                          <strong>Dừng sớm:</strong> {stopped[s.suite].note}: tính là Không đạt. Chạy thêm nếu muốn có số gộp
                          đủ lần thử.
                        </div>
                      ) : null}
                      <div>
                        <strong>Gợi ý:</strong>{" "}
                        {s.state === "strong"
                          ? "đã đạt, không cần chạy thêm."
                          : s.state === "needs_more"
                            ? s.suggested_extra
                              ? `chạy thêm ${s.suggested_extra} trial để kết luận.`
                              : "tỉ lệ sát ngưỡng: chạy tới trần vẫn khó kết luận."
                            : s.state === "weak"
                              ? "không đạt; xem lớp lỗi để train lại."
                              : "thiếu trial so với số đã yêu cầu."}
                        {s.weak_in ? ` ${WEAK_IN[s.weak_in] ?? s.weak_in}` : ""}
                        {Object.keys(s.weak_side ?? {}).length
                          ? ` (${Object.entries(s.weak_side ?? {})
                              .map(([g, side]) => `${g} phía ${side === "high" ? "cao" : side === "low" ? "thấp" : "hai phía"}`)
                              .join(", ")})`
                          : ""}
                      </div>
                    </td>
                  </tr>
                ) : null}
              </Fragment>
            ))}
          </tbody>
        </table>
      </div>
      <p className="text-xs text-muted-foreground">
        Trong / ngoài khoảng: trial có mọi giá trị trong / có giá trị ngoài khoảng huấn luyện; đỏ khi dưới ngưỡng. Chạy thêm
        cộng số trial vào kết quả cũ (k/n gộp, Wilson trên tổng); chỉ gộp các lượt cùng checkpoint, kịch bản, phiên bản
        sim và ngưỡng.
        {data.excluded_runs?.length ? ` ${data.excluded_runs.length} lượt không gộp vì khác khóa.` : ""}
        {tm ? ` Thời gian mỗi trial (trung vị): ${sec(tm.wall_s_median)} thực · sim ${sec(tm.sim_s_median)} · suy luận ${sec(tm.infer_s_median)}.` : ""}
      </p>
    </div>
  );
}

function WilsonBar({ s, threshold }: { s: Suite; threshold: number }) {
  const color = s.state === "strong" ? "bg-success" : s.state === "weak" ? "bg-danger" : "bg-warning";
  const lo = (s.lo ?? 0) * 100;
  const hi = (s.hi ?? 0) * 100;
  return (
    <div className="flex items-center gap-2">
      <div className="relative h-1.5 flex-1 rounded bg-muted">
        {s.n > 0 ? (
          <div className={`absolute inset-y-0 rounded ${color}`} style={{ left: `${lo}%`, width: `${hi - lo}%` }} />
        ) : null}
        <div className="absolute -inset-y-1 w-px bg-foreground" style={{ left: `${threshold * 100}%` }} />
      </div>
      <span className="font-mono text-xs whitespace-nowrap">
        {s.k}/{s.n}
      </span>
    </div>
  );
}

function LabelCell({ kn, threshold }: { kn?: { k: number; n: number } | null; threshold: number }) {
  if (!kn || !kn.n) return <td className="py-2 pr-3 font-mono text-xs text-muted-foreground">—</td>;
  const low = kn.k / kn.n < threshold;
  return (
    <td className={`py-2 pr-3 font-mono text-xs ${low ? "font-semibold text-danger" : ""}`}>
      {kn.k}/{kn.n}
    </td>
  );
}
