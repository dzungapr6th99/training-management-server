"use client";

import Link from "next/link";
import { useState } from "react";

import { Button, Notice } from "@/components/app";
import { Label } from "@/components/ui/label";
import { api, errorMessage } from "@/lib/api/client";
import { SECONDS_PER_TRIAL } from "@/lib/shelfSuites";

/**
 * Chạy bước Đánh giá (split phát triển của một bộ thử) cho một checkpoint, hoặc expert làm mốc; chưa có bộ thử thì tạo bộ
 * thử trước. Cả hai là job GPU qua hàng đợi, bắt buộc tick xác nhận dùng GPU. Backend kiểm lại mọi thứ.
 */
export function RunPanel({
  devBenchmarks,
  nextVersion,
  candidates,
  scenesPerRun,
}: {
  devBenchmarks: string[];
  nextVersion: string;
  candidates: { id: string; model_type: string }[];
  scenesPerRun: Record<string, number>;
}) {
  const [bench, setBench] = useState(devBenchmarks.at(-1) ?? "");
  const [model, setModel] = useState(candidates[0]?.id ?? "");
  const [perSuite, setPerSuite] = useState(20);
  const [confirmed, setConfirmed] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [job, setJob] = useState<{ id: number; what: string } | null>(null);

  async function send(kind: "bench" | "eval") {
    setBusy(true);
    setError(null);
    const res =
      kind === "bench"
        ? await api
            .POST("/api/shelf/benchmarks", { body: { version: nextVersion, split: "dev", per_suite: perSuite } })
            .catch(() => ({ data: undefined, error: { detail: "Mất kết nối tới backend" } }))
        : await api
            // early_stop_e01=false: giữ đúng mặc định của backend (ShelfEvalRequest), panel này không có lựa chọn dừng sớm.
            .POST("/api/shelf/evals", { body: { benchmark: bench, model_id: model || null, early_stop_e01: false } })
            .catch(() => ({ data: undefined, error: { detail: "Mất kết nối tới backend" } }));
    setBusy(false);
    if (res.error || !res.data) {
      setError(errorMessage(res.error, "Backend không nhận job"));
      return;
    }
    setJob({ id: res.data.id, what: kind === "bench" ? `bộ thử ${nextVersion}` : `đánh giá ${model || "expert"}` });
    setConfirmed(false);
  }

  const confirm = (minutes: number, what: string) => (
    <label className="flex cursor-pointer gap-3 rounded-lg border border-warning/40 bg-warning-soft p-3 text-sm">
      <input type="checkbox" checked={confirmed} onChange={(e) => setConfirmed(e.target.checked)} className="mt-0.5" />
      <span>
        Tôi xác nhận job dùng GPU của lab khoảng {minutes < 60 ? `${minutes} phút` : `${(minutes / 60).toFixed(1)} giờ`} để{" "}
        {what} (Isaac Sim, một job một lúc).
      </span>
    </label>
  );

  return (
    <div className="grid gap-4 rounded-xl border bg-card p-4 shadow-xs">
      {devBenchmarks.length === 0 ? (
        <>
          <p className="m-0 text-sm">
            Chưa có bộ thử. Tạo bộ thử <span className="mono">{nextVersion}</span> (phần phát triển): mỗi bộ thử sim hỗ trợ
            có một số cảnh cố định, expert gắn nhãn cảnh nào lấy được. Bộ thử có phiên bản, không ghi đè.
          </p>
          <div className="grid max-w-xs gap-1.5">
            <Label htmlFor="per-suite">Số cảnh lấy được mỗi bộ thử</Label>
            <input
              id="per-suite"
              type="number"
              min={2}
              max={200}
              value={perSuite}
              onChange={(e) => setPerSuite(Number(e.target.value))}
              className="h-9 rounded-lg border bg-background px-3 text-sm tabular-nums"
            />
          </div>
          {confirm(Math.round((8 * perSuite * 1.2 * 60) / 60), `sinh khoảng ${8 * perSuite} cảnh cho 8 bộ thử`)}
          <div>
            <Button kind="primary" disabled={busy || !confirmed} onClick={() => send("bench")}>
              {busy ? "Đang gửi…" : `Tạo bộ thử ${nextVersion}`}
            </Button>
          </div>
        </>
      ) : (
        <>
          <div className="grid gap-4 sm:grid-cols-2">
            <div className="grid gap-1.5">
              <Label htmlFor="run-model">Checkpoint</Label>
              <select
                id="run-model"
                value={model}
                onChange={(e) => setModel(e.target.value)}
                className="h-10 rounded-lg border bg-background px-3 font-mono text-sm"
              >
                <option value="">Expert (mốc so sánh)</option>
                {candidates.map((c) => (
                  <option key={c.id} value={c.id}>
                    {c.id} · {c.model_type}
                  </option>
                ))}
              </select>
              <span className="text-xs text-muted-foreground">
                Chỉ checkpoint của Franka FR3. Checkpoint phải qua kiểm tra tĩnh trước.
              </span>
            </div>
            <div className="grid gap-1.5">
              <Label htmlFor="run-bench">Bộ thử</Label>
              <select
                id="run-bench"
                value={bench}
                onChange={(e) => setBench(e.target.value)}
                className="h-10 rounded-lg border bg-background px-3 text-sm"
              >
                {devBenchmarks.map((b) => (
                  <option key={b} value={b}>
                    {b} · {scenesPerRun[b] ?? 0} cảnh
                  </option>
                ))}
              </select>
            </div>
          </div>
          {confirm(
            Math.round(((scenesPerRun[bench] ?? 0) * SECONDS_PER_TRIAL) / 60),
            `chạy ${scenesPerRun[bench] ?? 0} cảnh của bộ thử ${bench}`,
          )}
          <div>
            <Button kind="primary" disabled={busy || !confirmed || !bench} onClick={() => send("eval")}>
              {busy ? "Đang gửi…" : "Chạy đánh giá"}
            </Button>
          </div>
        </>
      )}
      {error ? <Notice tone="error">{error}</Notice> : null}
      {job ? (
        <Notice tone="info">
          Đã xếp job <Link href={`/jobs/${job.id}`}>#{job.id}</Link> ({job.what}). Xong thì tải lại trang để xem kết quả.
        </Notice>
      ) : null}
    </div>
  );
}
