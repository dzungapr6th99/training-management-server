"use client";

import { RotateCcw } from "lucide-react";
import { useRouter } from "next/navigation";
import { useState } from "react";

import { Button } from "@/components/app";
import { deniedReason, useAccess } from "@/lib/access";
import { api, errorMessage } from "@/lib/api/client";

/** Khôi phục robot có sẵn đã ẩn (chỉ admin). Robot tải lên từ web đã xóa thì không khôi phục được. `icon`: nút icon trong bảng. */
export function RestoreRobotButton({ robotId, compact = false, icon = false }: { robotId: string; compact?: boolean; icon?: boolean }) {
  const router = useRouter();
  const { access } = useAccess("robot", robotId);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const blocked = access?.enforced && !access.can_change ? deniedReason(access, "change") : null;

  async function restore() {
    setBusy(true);
    setError(null);
    const { error: err } = await api
      .POST("/api/robots/{robot_id}/restore", { params: { path: { robot_id: robotId } } })
      .catch(() => ({ error: { detail: "Mất kết nối tới backend" } }));
    setBusy(false);
    if (err) setError(errorMessage(err, "Không khôi phục được"));
    else router.refresh();
  }

  if (icon) {
    return (
      <button
        type="button"
        onClick={restore}
        disabled={busy || !!blocked}
        title={error ?? blocked ?? "Khôi phục"}
        aria-label="Khôi phục"
        className="grid size-8 place-items-center rounded-lg text-muted-foreground hover:bg-muted hover:text-foreground disabled:opacity-40"
      >
        <RotateCcw className={busy ? "size-4 animate-spin" : "size-4"} aria-hidden />
      </button>
    );
  }

  return (
    <span className="inline-action">
      <Button kind={compact ? "secondary" : "primary"} onClick={restore} disabled={busy || !!blocked}
        title={blocked ?? undefined}>
        {busy ? "Đang khôi phục…" : "Khôi phục"}
      </Button>
      {blocked && !compact ? <span className="muted text-xs">{blocked}</span> : null}
      {error ? <span className="inline-error">{error}</span> : null}
    </span>
  );
}
