"use client";

import { History } from "lucide-react";
import { useState } from "react";

import { CheckpointHistoryPanel } from "@/components/CheckpointHistoryPanel";

export function CheckpointHistoryToggle({ modelId }: { modelId: string }) {
  const [open, setOpen] = useState(false);

  return (
    <>
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="inline-flex items-center gap-1 text-xs font-medium text-muted-foreground hover:text-foreground hover:underline"
      >
        <History className="size-3.5" aria-hidden />
        {open ? "Ẩn lịch sử" : "Lịch sử & Ghi chú"}
      </button>
      {open ? (
        <div className="col-span-full mt-2 border-t pt-3">
          <CheckpointHistoryPanel modelId={modelId} />
        </div>
      ) : null}
    </>
  );
}
