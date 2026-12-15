"use client";

import { useRouter } from "next/navigation";
import { useState } from "react";

import { Button } from "@/components/app";
import { deniedReason, useAccess } from "@/lib/access";
import { api, errorMessage } from "@/lib/api/client";

/** Hủy job đang chờ / đang chạy. Hỏi lại trước khi hủy vì job đang chạy sẽ mất tiến độ. */
export function CancelJobButton({ jobId }: { jobId: number }) {
  const router = useRouter();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const { access } = useAccess("job", String(jobId));
  const blocked = access?.enforced && !access.can_change ? deniedReason(access, "change") : null;

  async function cancel() {
    if (!window.confirm(`Hủy job #${jobId}? Job đang chạy sẽ dừng và mất tiến độ chưa lưu checkpoint.`)) return;
    setBusy(true);
    const { error: err } = await api
      .POST("/api/jobs/{job_id}/cancel", { params: { path: { job_id: jobId } } })
      .catch(() => ({ error: { detail: "Mất kết nối tới backend" } }));
    setBusy(false);
    if (err) setError(errorMessage(err));
    else router.refresh();
  }

  return (
    <span className="inline-action">
      <Button kind="danger" onClick={cancel} disabled={busy || !!blocked} title={blocked ?? undefined}>
        {busy ? "Đang hủy…" : "Hủy job"}
      </Button>
      {blocked ? <span className="muted text-xs">{blocked}</span> : null}
      {error ? <span className="inline-error">{error}</span> : null}
    </span>
  );
}
