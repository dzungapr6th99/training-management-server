"use client";

import Link from "next/link";
import { useState } from "react";

import { Button, Notice } from "@/components/app";
import { ImproveDialog, ModalHead, RegressionDialog } from "@/components/improve/ImproveDialogs";
import { Dialog, DialogContent } from "@/components/ui/dialog";
import { api, errorMessage, type Schema } from "@/lib/api/client";
import { suiteName } from "@/lib/shelfSuites";

type Result = Schema<"ShelfLocalResult">;
export type Which = "extend" | "regression" | "improve";

/**
 * Ba việc sau Noise Check (Dev) của tác vụ lấy hàng và bàn giao, mỗi việc một modal (không sang trang riêng): chạy thêm
 * trial cho suite chưa Đạt, so với checkpoint trước trên cùng kịch bản, chọn trial lỗi để lọc dữ liệu và train lại.
 */
export function NoiseDevActions({
  data,
  version,
  model,
  threshold,
  initialOpen = null,
}: {
  data: Result;
  version: string;
  model: string;
  threshold: number;
  /** Mở sẵn một modal (link từ màn khác / Copilot: `?open=improve`). */
  initialOpen?: Which | null;
}) {
  const [open, setOpen] = useState<Which | null>(initialOpen);
  const close = (o: boolean) => (o ? null : setOpen(null));
  return (
    <>
      <Button onClick={() => setOpen("regression")}>So với bản trước</Button>
      <Button onClick={() => setOpen("improve")}>Cải thiện / train lại…</Button>
      <Button kind="primary" onClick={() => setOpen("extend")}>
        Chạy thêm
      </Button>
      <Dialog open={open === "extend"} onOpenChange={close}>
        <DialogContent className="max-w-2xl grid-rows-[auto_minmax(0,1fr)]">
          <ModalHead
            title="Chạy thêm trial"
            sub="Cộng thêm trial vào kết quả gộp (Σk/Σn, Wilson trên tổng), chạy theo vòng 10 lần và dừng suite rõ ràng dưới ngưỡng."
          />
          <div className="min-h-0 overflow-y-auto">
            <ExtendForm data={data} version={version} model={model} threshold={threshold} />
          </div>
        </DialogContent>
      </Dialog>
      <RegressionDialog
        open={open === "regression"}
        onOpenChange={close}
        version={version}
        model={model}
        threshold={threshold}
      />
      <ImproveDialog open={open === "improve"} onOpenChange={close} version={version} model={model} />
    </>
  );
}

/** Chọn suite chưa Đạt và số trial thêm (mặc định theo gợi ý của backend), rồi xếp job. */
export function ExtendForm({ data, version, model, threshold }: { data: Result; version: string; model: string; threshold: number }) {
  const open = data.suites.filter((s) => (s.n > 0 || s.state !== "unsupported") && s.state !== "strong" && s.cap_left > 0);
  const [sel, setSel] = useState<Record<string, number>>(() =>
    Object.fromEntries(open.filter((s) => s.state === "needs_more" && s.suggested_extra).map((s) => [s.suite, s.suggested_extra!])),
  );
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [job, setJob] = useState<number | null>(null);
  const stopped = new Set((data.stopped_suites ?? []).map((s) => s.suite));
  const trials = Object.values(sel).reduce((a, b) => a + b, 0);
  const minutes = Math.round((trials * data.estimate_s_per_trial) / 60);

  async function send() {
    setBusy(true);
    setError(null);
    const { data: out, error: err } = await api
      .POST("/api/shelf-local/extend", {
        body: { version, split: "dev", model_id: model, threshold, suites: sel, rounds: true, end_at_handover: false },
      })
      .catch(() => ({ data: undefined, error: { detail: "Mất kết nối tới backend" } }));
    setBusy(false);
    if (err || !out) setError(errorMessage(err));
    else setJob(out.id);
  }

  if (!open.length) return <Notice>Mọi suite đã Đạt hoặc đã chạy tới trần trial: không còn gì để chạy thêm.</Notice>;
  return (
    <div className="grid gap-4 text-sm">
      <table className="w-full">
        <thead>
          <tr className="border-b text-left text-xs text-muted-foreground">
            <th className="w-8 py-2" />
            <th className="py-2 pr-3 font-medium">Suite</th>
            <th className="py-2 pr-3 font-medium">Hiện có</th>
            <th className="py-2 pr-3 font-medium">Gợi ý</th>
            <th className="py-2 font-medium">Thêm</th>
          </tr>
        </thead>
        <tbody>
          {open.map((s) => {
            const on = s.suite in sel;
            return (
              <tr key={s.suite} className="border-b last:border-0">
                <td className="py-2">
                  <input
                    type="checkbox"
                    aria-label={`Chạy thêm ${suiteName(s.suite)}`}
                    checked={on}
                    onChange={() =>
                      setSel((cur) => {
                        const next = { ...cur };
                        if (on) delete next[s.suite];
                        else next[s.suite] = Math.min(s.suggested_extra ?? 20, s.cap_left);
                        return next;
                      })
                    }
                  />
                </td>
                <td className="py-2 pr-3" title={s.suite}>{suiteName(s.suite)}</td>
                <td className="py-2 pr-3 font-mono text-xs">
                  {s.k}/{s.n}
                  {stopped.has(s.suite) ? <span className="ml-1 text-danger">dừng sớm</span> : null}
                </td>
                <td className="py-2 pr-3 text-xs text-muted-foreground">
                  {s.suggested_extra ? `+${s.suggested_extra}` : "—"} · còn tối đa {s.cap_left}
                </td>
                <td className="py-2">
                  <input
                    type="number"
                    min={1}
                    max={s.cap_left}
                    disabled={!on}
                    value={sel[s.suite] ?? ""}
                    onChange={(e) =>
                      setSel((cur) => ({ ...cur, [s.suite]: Math.max(1, Math.min(s.cap_left, Number(e.target.value) || 1)) }))
                    }
                    className="h-8 w-20 rounded-md border bg-background px-2 font-mono disabled:opacity-50"
                  />
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <div className="flex flex-wrap items-center justify-between gap-3 border-t pt-4">
        <span className="text-muted-foreground">
          {Object.keys(sel).length} suite · +{trials} trial · ~{minutes} phút GPU
        </span>
        <Button kind="primary" onClick={send} disabled={busy || trials === 0 || job !== null}>
          {busy ? "Đang gửi…" : "Chạy thêm"}
        </Button>
      </div>
      {error ? <Notice tone="error">{error}</Notice> : null}
      {job ? (
        <Notice tone="info">
          Đã xếp job #{job}.{" "}
          <Link href={`/jobs/${job}`} className="underline">
            Xem log
          </Link>
          ; tải lại trang khi job xong để thấy kết quả gộp.
        </Notice>
      ) : null}
    </div>
  );
}
