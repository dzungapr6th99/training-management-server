"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useState } from "react";

import { Button, Notice } from "@/components/app";
import { api, errorMessage } from "@/lib/api/client";

const CHECKS = [
  "Đây là model cuối cùng tôi chọn.",
  "Tôi hiểu chọn model theo kết quả phát triển gây thiên lệch; kiểm tra cuối là số khách quan duy nhất.",
  "Tôi sẽ không dùng kiểm tra cuối để chọn checkpoint khác.",
];

/** Ba xác nhận + lý do (khi còn bộ thử chưa Đạt) rồi gửi; backend kiểm lại mọi luật và đóng băng trước khi chạy. */
export function FinalTestForm({
  version,
  threshold,
  candidates,
  model: initial,
  openSuites,
  rerun = false,
}: {
  version: string;
  threshold: number;
  candidates: string[];
  model: string;
  openSuites: string[];
  /** Chạy lại sau lần dừng mà chưa ghi trial nào (backend chỉ cho trong trường hợp này). */
  rerun?: boolean;
}) {
  const router = useRouter();
  const model = initial;
  const [checks, setChecks] = useState([false, false, false]);
  const [reason, setReason] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [job, setJob] = useState<number | null>(null);
  const needReason = openSuites.length > 0;
  const ready = checks.every(Boolean) && (!needReason || reason.trim().length >= 15) && !!model;

  async function send() {
    setBusy(true);
    setError(null);
    const { data, error: err } = await api
      .POST("/api/shelf-local/final-test", {
        body: { version, model_id: model, threshold, reason, confirmations: checks, end_at_handover: false },
      })
      .catch(() => ({ data: undefined, error: { detail: "Mất kết nối tới backend" } }));
    setBusy(false);
    if (err || !data) setError(errorMessage(err));
    else {
      setJob(data.id);
      router.refresh();
    }
  }

  return (
    <section className="flex flex-col gap-5">
      <label className="grid gap-1.5 text-sm font-medium">
        Checkpoint
        {/* Đổi checkpoint thì tải lại trang theo checkpoint đó: bằng chứng, kết quả dev và Final Test bên trên là của nó. */}
        <select
          value={model}
          disabled={rerun}
          onChange={(e) =>
            router.replace(
              `/validate/final-test?version=${encodeURIComponent(version)}&model=${encodeURIComponent(e.target.value)}&thr=${threshold}`,
            )
          }
          className="h-10 rounded-md border bg-background px-3 font-normal"
        >
          {!model ? <option value="">— Chọn checkpoint —</option> : null}
          {candidates.map((c) => (
            <option key={c} value={c}>
              {c}
            </option>
          ))}
        </select>
      </label>
      <p className="text-sm">
        Ngưỡng {Math.round(threshold * 100)}% (theo lượt phát triển) ·{" "}
        {needReason ? (
          <>
            còn <strong>{openSuites.join(", ")}</strong> chưa Đạt
          </>
        ) : (
          "mọi bộ thử phát triển đã Đạt"
        )}
      </p>
      <fieldset className="flex flex-col gap-2">
        <legend className="mb-1 text-sm font-medium">Xác nhận</legend>
        {CHECKS.map((text, i) => (
          <label key={text} className="flex items-start gap-2 text-sm">
            <input
              type="checkbox"
              className="mt-1"
              checked={checks[i]}
              onChange={() => setChecks((c) => c.map((v, j) => (j === i ? !v : v)))}
            />
            <span>{text}</span>
          </label>
        ))}
      </fieldset>
      <label className="grid gap-1.5 text-sm font-medium">
        Lý do chạy khi còn bộ thử chưa Đạt
        <textarea
          rows={3}
          value={reason}
          onChange={(e) => setReason(e.target.value)}
          placeholder="Ít nhất 15 ký tự"
          className="rounded-md border bg-background px-3 py-2 font-normal"
        />
      </label>
      <div className="flex items-center justify-between gap-3 border-t pt-4">
        <span className="text-sm text-muted-foreground">
          {!checks.every(Boolean) ? "Cần đủ 3 xác nhận" : needReason && reason.trim().length < 15 ? "Cần lý do ít nhất 15 ký tự" : "Sẵn sàng"}
        </span>
        <Button kind="primary" onClick={send} disabled={!ready || busy}>
          {busy ? "Đang gửi…" : rerun ? "Chạy lại" : "Đóng băng và chạy"}
        </Button>
      </div>
      {error ? <Notice tone="error">{error}</Notice> : null}
      {job ? (
        <Notice tone="info">
          Đã đóng băng và xếp job #{job}.{" "}
          <Link href={`/jobs/${job}`} className="underline">
            Xem log
          </Link>
        </Notice>
      ) : null}
    </section>
  );
}
