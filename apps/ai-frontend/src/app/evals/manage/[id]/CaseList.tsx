"use client";

import { useRef, useState } from "react";

import { Notice, Tag } from "@/components/app";
import type { Schema } from "@/lib/api/client";
import { formatNumber } from "@/lib/format";

type Case = Schema<"EvalCase">;
type Show = "failed" | "noted" | "all";

const LEAD_S = 2; // tua tới trước lúc lỗi chừng này giây
const SIDE: Record<string, string> = { left: "trái", right: "phải" };

/** Từng ca: lọc theo loại lỗi, xem video từ đầu ca đến sau lỗi, tua tới từng lỗi. */
export function CaseList({ evalId, rows, postFailS }: { evalId: string; rows: Case[]; postFailS: number }) {
  const failed = rows.filter((r) => r.valid && !r.success);
  const noted = rows.filter((r) => r.valid && (r.secondary ?? []).length > 0);
  const [show, setShow] = useState<Show>(failed.length ? "failed" : "all");
  const [fc, setFc] = useState("");
  const [open, setOpen] = useState<string | null>(null);
  const video = useRef<HTMLVideoElement>(null);

  const names = new Map<string, string>();
  for (const r of rows) {
    if (r.fc) names.set(r.fc, r.fc_name ?? "");
    for (const s of r.secondary ?? []) names.set(s.fc, s.fc_name);
  }
  const classes = [...names.entries()].sort();
  const base = show === "failed" ? failed : show === "noted" ? noted : rows;
  const shown = base.filter((r) => !fc || r.fc === fc || (r.secondary ?? []).some((s) => s.fc === fc));

  function seek(t: number) {
    const v = video.current;
    if (!v) return;
    v.currentTime = Math.max(0, t - LEAD_S);
    void v.play().catch(() => undefined);
  }

  return (
    <div>
      <div className="mb-2 flex flex-wrap items-center gap-3">
        <h2 className="font-semibold">Từng ca</h2>
        <select
          aria-label="Ca cần xem"
          className="rounded border bg-background px-2 py-1 text-sm"
          value={show}
          onChange={(e) => setShow(e.target.value as Show)}
        >
          <option value="failed">Không đạt ({failed.length})</option>
          <option value="noted">Có lỗi tiêu chí phụ ({noted.length})</option>
          <option value="all">Tất cả ({rows.length})</option>
        </select>
        <select
          aria-label="Loại lỗi"
          className="rounded border bg-background px-2 py-1 text-sm"
          value={fc}
          onChange={(e) => setFc(e.target.value)}
        >
          <option value="">Mọi loại lỗi</option>
          {classes.map(([code, name]) => (
            <option key={code} value={code}>
              {code} {name}
            </option>
          ))}
        </select>
        <span className="text-xs text-muted-foreground">
          Video quay từ đầu ca đến ít nhất {postFailS} giây sau lỗi.
        </span>
      </div>
      {shown.length === 0 ? <Notice>Không có ca nào khớp bộ lọc.</Notice> : null}
      <ul className="grid gap-2">
        {shown.map((r) => {
          const playing = open === r.case;
          const extra = r.secondary ?? [];
          return (
            <li key={r.case} className="rounded-xl border bg-card p-3 text-sm">
              <div className="flex flex-wrap items-center gap-2">
                <Tag tone={!r.valid ? "neutral" : r.success ? "pass" : "fail"}>
                  {!r.valid ? "không hợp lệ" : r.success ? "đạt" : "không đạt"}
                </Tag>
                <span className="mono">{r.case}</span>
                <span className="text-muted-foreground">
                  {r.target}
                  {r.side ? ` · tay ${SIDE[r.side] ?? r.side}` : ""} · seed {r.seed}
                </span>
                {r.has_video ? (
                  <button
                    type="button"
                    className="ml-auto underline"
                    aria-expanded={playing}
                    onClick={() => setOpen(playing ? null : r.case)}
                  >
                    {playing ? "Đóng video" : `Xem video (${formatNumber(r.video_s)} s)`}
                  </button>
                ) : null}
              </div>
              {r.fc ? (
                <p className="mt-1">
                  <b>
                    {r.fc} {r.fc_name}
                  </b>{" "}
                  ở bước {r.step_name}, giây {formatNumber(r.fail_t_s)}: {r.cause}
                </p>
              ) : null}
              {extra.map((s) => (
                <p key={`${s.fc}/${s.t_s}`} className="mt-1 text-muted-foreground">
                  Lỗi phụ: {s.fc} {s.fc_name} ở bước {s.step_name}, giây {formatNumber(s.t_s)}: {s.cause}
                </p>
              ))}
              {!r.valid ? <p className="mt-1 text-muted-foreground">Lý do: {r.reason}</p> : null}
              {r.prompt ? <p className="mt-1 text-xs text-muted-foreground">Prompt: “{r.prompt}”</p> : null}
              {playing ? (
                <div className="mt-2">
                  <video
                    ref={video}
                    src={`/api/eval-runs/${encodeURIComponent(evalId)}/video?case=${encodeURIComponent(r.case)}`}
                    controls
                    autoPlay
                    muted
                    playsInline
                    className="max-h-[70vh] w-full max-w-4xl rounded border bg-black"
                  />
                  <div className="mt-1 flex flex-wrap gap-3">
                    {typeof r.fail_t_s === "number" ? (
                      <button type="button" className="underline" onClick={() => seek(r.fail_t_s ?? 0)}>
                        Tới lúc lỗi ({formatNumber(r.fail_t_s)} s)
                      </button>
                    ) : null}
                    {extra.map((s) => (
                      <button
                        key={`${s.fc}/${s.t_s}`}
                        type="button"
                        className="underline"
                        onClick={() => seek(s.t_s)}
                      >
                        Tới lỗi phụ {s.fc} ({formatNumber(s.t_s)} s)
                      </button>
                    ))}
                  </div>
                </div>
              ) : null}
            </li>
          );
        })}
      </ul>
    </div>
  );
}
