"use client";

import { HardDrive, RefreshCw } from "lucide-react";
import { useRouter } from "next/navigation";
import { useState } from "react";

import { Button, Notice, Tag } from "@/components/app";
import { api, errorMessage } from "@/lib/api/client";
import { cn } from "@/lib/utils";

/** Quét lại thư mục dữ liệu trên đĩa để cập nhật chỉ mục DB (chỉ dành cho admin). */
export function ReindexCard() {
  const router = useRouter();
  const [busy, setBusy] = useState(false);
  const [note, setNote] = useState<{ tone: "info" | "error"; text: string } | null>(null);

  async function handleReindex() {
    if (busy) return;
    setBusy(true);
    setNote(null);
    const { data, error } = await api
      .POST("/api/reindex")
      .catch(() => ({ data: undefined, error: { detail: "Không kết nối được backend để quét lại đĩa" } }));
    setBusy(false);
    if (error || !data) {
      setNote({ tone: "error", text: errorMessage(error, "Quét lại đĩa thất bại") });
      return;
    }
    const c = data.counts ?? {};
    setNote({
      tone: "info",
      text: `Đã quét đĩa (${data.seconds.toFixed(1)}s): ${c.model ?? 0} checkpoint, ${c.dataset ?? 0} dataset, ${c.robot ?? 0} robot, ${c.task ?? 0} tác vụ.`,
    });
    router.refresh();
  }

  return (
    <section className="grid gap-4 rounded-2xl border bg-card p-5">
      <div className="flex flex-wrap items-center gap-2">
        <HardDrive className="size-4 text-muted-foreground" aria-hidden />
        <h2 className="m-0 text-base font-semibold">Đồng bộ chỉ mục dữ liệu</h2>
        <Tag tone="review">Admin</Tag>
      </div>
      <p className="m-0 text-sm text-pretty text-muted-foreground">
        Hệ thống đọc dữ liệu theo chế độ ưu tiên DB. Khi bạn vừa thêm hoặc chép trực tiếp checkpoint, dataset, robot vào
        thư mục dữ liệu trên máy chủ, bấm nút bên dưới để quét lại đĩa và cập nhật DB.
      </p>
      <div className="flex flex-wrap items-center gap-2">
        <Button kind="secondary" disabled={busy} onClick={handleReindex}>
          <RefreshCw className={cn("size-4", busy && "animate-spin")} aria-hidden />
          {busy ? "Đang quét đĩa…" : "Quét lại đĩa"}
        </Button>
      </div>
      {note ? <Notice tone={note.tone}>{note.text}</Notice> : null}
    </section>
  );
}
