"use client";

import { Fragment, useEffect, useState } from "react";

import { Notice, Tag, type TagTone } from "@/components/app";
import { api, errorMessage } from "@/lib/api/client";
import type { components } from "@/lib/api/schema";

type Cases = components["schemas"]["JobCases"];
type Case = components["schemas"]["JobCase"];

const REFRESH_MS = 3000;
const ITEMS: Record<string, string> = {
  coca_cola: "Coca", pepsi: "Pepsi", lime_soda: "Lime soda", milk_carton: "Sữa", snack_box: "Snack", yakult: "Yakult",
  brown_coffee: "Cà phê", water_bottle: "Nước suối",
};
const SIDES: Record<string, string> = { left: "trái", right: "phải" };

function stateTag(c: Case): { tone: TagTone; text: string } {
  if (c.state === "running") return { tone: "info", text: "Đang chạy" };
  if (c.state === "waiting") return { tone: "neutral", text: "Chờ" };
  if (c.state === "invalid") return { tone: "warn", text: "Không hợp lệ" };
  return c.success ? { tone: "pass", text: "Đạt" } : { tone: "fail", text: "Không đạt" };
}

const mark = (v: boolean | null | undefined) => (v === null || v === undefined ? "—" : v ? "✓" : "✗");

/** Trạng thái từng cảnh của job eval bằng bộ case; job còn chạy thì 3 giây tải lại một lần. */
export function JobCasesTable({ jobId, live }: { jobId: number; live: boolean }) {
  const [data, setData] = useState<Cases | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [open, setOpen] = useState<string | null>(null);

  useEffect(() => {
    let stopped = false;
    async function load() {
      const got = await api
        .GET("/api/jobs/{job_id}/cases", { params: { path: { job_id: jobId } } })
        .catch(() => ({ data: undefined, error: { detail: "Mất kết nối tới backend" } }));
      if (stopped) return;
      setError(got.data ? null : errorMessage(got.error));
      if (got.data) setData(got.data);
    }
    load();
    const timer = live ? setInterval(load, REFRESH_MS) : undefined;
    return () => {
      stopped = true;
      clearInterval(timer);
    };
  }, [jobId, live]);

  if (!data) return error ? <Notice tone="error">{error}</Notice> : null;
  if (!data.total) return null;
  const levels = data.cases.some((c) => typeof c.placed === "boolean");
  const kinds = new Set(data.cases.map((c) => c.kind)).size > 1;
  return (
    <>
      <h2>Từng cảnh</h2>
      {error ? <Notice tone="error">{error}</Notice> : null}
      <p className="mb-2 text-sm">
        Xong <strong>{data.done}/{data.total}</strong> cảnh · đạt <strong>{data.success}/{data.done}</strong>
        {levels && " (đạt = gắp đúng món)"}
      </p>
      <div className="mb-6 overflow-x-auto">
        <table className="w-full text-left text-sm">
          <thead>
            <tr>
              <th className="pr-3">#</th>
              <th className="pr-3">Cảnh</th>
              {kinds && <th className="pr-3">Loại</th>}
              <th className="pr-3">Món</th>
              <th className="pr-3">Bên</th>
              <th className="pr-3">Trạng thái</th>
              {levels && (
                <>
                  <th className="pr-3">Lên quầy</th>
                  <th className="pr-3">Đứng</th>
                  <th className="pr-3">Không đụng món khác</th>
                </>
              )}
              <th className="pr-3">Video</th>
              <th className="pr-3">Lỗi</th>
              <th>Giây</th>
            </tr>
          </thead>
          <tbody>
            {data.cases.map((c, n) => {
              const tag = stateTag(c);
              const key = `${c.kind}-${c.case}`;
              return (
                <Fragment key={key}>
                <tr className="border-t">
                  <td className="py-1 pr-3">{n + 1}</td>
                  <td className="mono pr-3">{c.case}</td>
                  {kinds && <td className="pr-3">{c.kind}</td>}
                  <td className="pr-3">{c.target ? (ITEMS[c.target] ?? c.target) : "—"}</td>
                  <td className="pr-3">{c.side ? (SIDES[c.side] ?? c.side) : "—"}</td>
                  <td className="pr-3"><Tag tone={tag.tone}>{tag.text}</Tag></td>
                  {levels && (
                    <>
                      <td className="pr-3">{mark(c.placed)}</td>
                      <td className="pr-3">{mark(c.upright)}</td>
                      <td className="pr-3">{mark(c.clean)}</td>
                    </>
                  )}
                  <td className="pr-3">
                    {c.video ? (
                      <button type="button" className="underline" onClick={() => setOpen(open === key ? null : key)}>
                        {open === key ? "Đóng" : "Xem"}
                      </button>
                    ) : null}
                  </td>
                  <td className="pr-3">{c.failure ?? ""}</td>
                  <td className="mono">{c.wall_s ? Math.round(c.wall_s) : ""}</td>
                </tr>
                {open === key && (
                  <tr>
                    <td colSpan={12} className="py-2">
                      <video className="w-full max-w-4xl rounded border" controls autoPlay muted
                        src={`/api/jobs/${jobId}/cases/${encodeURIComponent(c.case)}/video?kind=${c.kind}`} />
                    </td>
                  </tr>
                )}
                </Fragment>
              );
            })}
          </tbody>
        </table>
      </div>
    </>
  );
}
