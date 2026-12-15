"use client";

import Link from "next/link";
import { useEffect, useState } from "react";

import { Button, Notice } from "@/components/app";
import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";
import { api, errorMessage } from "@/lib/api/client";
import { DEFAULT_THRESHOLD, loadDraft } from "@/lib/shelfScope";
import { cn } from "@/lib/utils";

export type Candidate = {
  id: string;
  model_type: string;
  benchmark: string;
  passed: number;
  supported: number;
  open: string[];
  frozen: boolean;
};

const MIN_REASON = 15;
const CONFIRM = [
  "làm model cuối.",
  "Tôi hiểu chạy đánh giá nhiều lần rồi chọn checkpoint có số đẹp nhất có thể làm kết quả lạc quan giả.",
  "Tôi sẽ không dùng kết quả kiểm tra cuối để đổi sang checkpoint khác.",
];

/**
 * Cam kết trước kiểm tra cuối (đề xuất của Đạt): chọn checkpoint ứng viên (đã có lượt Đánh giá), ghi lý do khi còn bộ thử
 * chưa Đạt, ba xác nhận, rồi `POST /api/shelf/final-test`: backend kiểm lại mọi điều kiện, ghi bản cam kết (checkpoint,
 * ngưỡng, lý do, mã băm bộ thử) và xếp job kiểm tra cuối. Chưa có phần kiểm tra cuối của bộ thử thì tạo trước. Không có nút
 * nào gửi lệnh tới robot thật; Người duyệt vẫn quyết định ở trang Duyệt.
 */
export function DecideForm({ candidates, testReady }: { candidates: Candidate[]; testReady: string[] }) {
  const open = candidates.filter((c) => !c.frozen);
  const [pick, setPick] = useState(open[0]?.id ?? "");
  const [reason, setReason] = useState("");
  const [ticks, setTicks] = useState([false, false, false]);
  const [threshold, setThreshold] = useState(DEFAULT_THRESHOLD);
  const [perSuite, setPerSuite] = useState(40);
  const [gpuOk, setGpuOk] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [job, setJob] = useState<{ id: number; what: string } | null>(null);
  useEffect(() => setThreshold(loadDraft()?.threshold ?? DEFAULT_THRESHOLD), []);

  const c = open.find((x) => x.id === pick);
  const needReason = (c?.open.length ?? 0) > 0;
  const reasonOk = !needReason || reason.trim().length >= MIN_REASON;
  const hasTest = c ? testReady.includes(c.benchmark) : false;
  const ready = !!c && reasonOk && ticks.every(Boolean) && hasTest && gpuOk;

  async function post(kind: "test-split" | "final") {
    if (!c) return;
    setBusy(true);
    setError(null);
    const res =
      kind === "test-split"
        ? await api
            .POST("/api/shelf/benchmarks", { body: { version: c.benchmark, split: "test", per_suite: perSuite } })
            .catch(() => ({ data: undefined, error: { detail: "Mất kết nối tới backend" } }))
        : await api
            .POST("/api/shelf/final-test", {
              body: { benchmark: c.benchmark, model_id: c.id, threshold, reason, confirmations: ticks },
            })
            .catch(() => ({ data: undefined, error: { detail: "Mất kết nối tới backend" } }));
    setBusy(false);
    if (res.error || !res.data) {
      setError(errorMessage(res.error, "Backend không nhận"));
      return;
    }
    setJob({ id: res.data.id, what: kind === "final" ? `kiểm tra cuối ${c.id}` : `phần kiểm tra cuối của ${c.benchmark}` });
    setGpuOk(false);
  }

  if (open.length === 0)
    return (
      <Notice>
        Chưa có checkpoint ứng viên: cần ít nhất một checkpoint đã chạy ở bước <Link href="/validate">Đánh giá</Link> và
        chưa kiểm tra cuối.
      </Notice>
    );

  return (
    <form className="grid max-w-3xl gap-6" onSubmit={(e) => e.preventDefault()}>
      <div className="grid gap-1.5">
        <Label htmlFor="pick">1. Chọn checkpoint cuối</Label>
        <select
          id="pick"
          value={pick}
          onChange={(e) => setPick(e.target.value)}
          className="h-10 rounded-lg border bg-background px-3 font-mono text-sm"
        >
          {open.map((x) => (
            <option key={x.id} value={x.id}>
              {x.id} · {x.model_type} · {x.passed}/{x.supported} bộ thử đạt ({x.benchmark})
            </option>
          ))}
        </select>
        <span className="text-xs text-muted-foreground">
          Chỉ checkpoint đã có lượt Đánh giá. So được giữa ACT, SmolVLA và TurboVLA vì mọi ứng viên chạy cùng bộ thử.
        </span>
      </div>

      <div className="grid gap-1.5">
        <Label htmlFor="reason">2. Lý do vẫn đưa đi kiểm tra cuối</Label>
        <p className="m-0 text-xs text-muted-foreground">
          {needReason
            ? `Còn ${c?.open.length} bộ thử chưa Đạt ở bước Đánh giá (${c?.open.join(", ")}): bắt buộc, ít nhất ${MIN_REASON} ký tự.`
            : "Mọi bộ thử sim hỗ trợ đã Đạt ở bước Đánh giá: lý do không bắt buộc."}
        </p>
        <Textarea id="reason" rows={3} value={reason} onChange={(e) => setReason(e.target.value)} />
        {needReason ? (
          <span className={cn("text-xs tabular-nums", reason && !reasonOk ? "inline-error" : "text-muted-foreground")}>
            {reason.trim().length}/{MIN_REASON} ký tự tối thiểu
          </span>
        ) : null}
      </div>

      <fieldset className="grid gap-2">
        <legend className="mb-1.5 text-sm font-medium">3. Xác nhận</legend>
        {CONFIRM.map((text, i) => (
          <label key={text} className="flex cursor-pointer items-start gap-3 text-sm">
            <input
              type="checkbox"
              checked={ticks[i]}
              onChange={(e) => setTicks((t) => t.map((v, j) => (j === i ? e.target.checked : v)))}
              className="mt-0.5 size-4 shrink-0 accent-primary"
            />
            <span>
              {i === 0 ? (
                <>
                  Tôi chọn <span className="font-mono">{pick || "…"}</span> {text}
                </>
              ) : (
                text
              )}
            </span>
          </label>
        ))}
      </fieldset>

      <Notice tone="info">
        Chạy kiểm tra cuối không đồng nghĩa với đạt nghiệm thu, và kết quả trong sim không phải chứng nhận triển khai trên
        robot thật. Người duyệt vẫn là người quyết định, ở trang Duyệt.
      </Notice>

      <div className="grid gap-3 rounded-xl border bg-card p-4 shadow-xs">
        <p className="m-0 text-sm">
          Sẽ đóng băng: <span className="font-mono">{pick || "…"}</span> · ngưỡng {threshold}% (từ bước Chuẩn bị) · bộ thử{" "}
          {c?.benchmark}.
        </p>
        {c && !hasTest ? (
          <div className="grid gap-2 text-sm">
            <p className="m-0">
              Bộ thử {c.benchmark} chưa có phần kiểm tra cuối (hai đầu trục, seed riêng). Tạo trước: đề xuất của Đạt là 81
              cảnh mỗi bộ thử, trên máy này mỗi cảnh ~1 phút nên mặc định 40.
            </p>
            <label className="flex items-center gap-2">
              Số cảnh mỗi bộ thử
              <input
                type="number"
                min={2}
                max={200}
                value={perSuite}
                onChange={(e) => setPerSuite(Number(e.target.value))}
                className="h-9 w-24 rounded-lg border bg-background px-3 tabular-nums"
              />
            </label>
          </div>
        ) : null}
        <label className="flex cursor-pointer gap-3 rounded-lg border border-warning/40 bg-warning-soft p-3 text-sm">
          <input type="checkbox" checked={gpuOk} onChange={(e) => setGpuOk(e.target.checked)} className="mt-0.5" />
          <span>Tôi xác nhận job dùng GPU của lab (Isaac Sim, một job một lúc).</span>
        </label>
        <div className="flex flex-wrap gap-2">
          {c && !hasTest ? (
            <Button kind="primary" disabled={busy || !gpuOk} onClick={() => post("test-split")}>
              {busy ? "Đang gửi…" : `Tạo phần kiểm tra cuối của ${c.benchmark}`}
            </Button>
          ) : (
            <Button kind="primary" disabled={busy || !ready} onClick={() => post("final")} aria-describedby="freeze-why">
              {busy ? "Đang gửi…" : "Đóng băng và chạy kiểm tra cuối"}
            </Button>
          )}
          <Button href="/review">Mở hàng chờ Duyệt</Button>
        </div>
        <p id="freeze-why" className="m-0 text-xs text-muted-foreground">
          {!hasTest
            ? "Cần phần kiểm tra cuối của bộ thử trước khi đóng băng."
            : !reasonOk
              ? `Cần lý do ít nhất ${MIN_REASON} ký tự.`
              : !ticks.every(Boolean)
                ? "Cần đủ ba xác nhận."
                : !gpuOk
                  ? "Cần xác nhận dùng GPU."
                  : "Đủ điều kiện. Backend kiểm lại trước khi chạy."}
        </p>
        {error ? <Notice tone="error">{error}</Notice> : null}
        {job ? (
          <Notice tone="info">
            Đã xếp job <Link href={`/jobs/${job.id}`}>#{job.id}</Link> ({job.what}). Kết quả hiện ở bước{" "}
            <Link href="/results">Kết quả</Link> khi xong.
          </Notice>
        ) : null}
      </div>
    </form>
  );
}
