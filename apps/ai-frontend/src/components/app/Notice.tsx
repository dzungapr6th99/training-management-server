import { AlertTriangle, CircleAlert, Info } from "lucide-react";

import { cn } from "@/lib/utils";

/**
 * Hộp thông báo: info (ghi chú nghiệp vụ), warn (cảnh báo kèm bước nên làm), error (lỗi từ backend), plain (trạng thái
 * rỗng).
 */
export type NoticeTone = "plain" | "info" | "warn" | "error";

const STYLE: Record<NoticeTone, string> = {
  plain: "border-dashed bg-card text-muted-foreground",
  info: "border-info/25 bg-info-soft/60 text-foreground",
  warn: "border-warning/35 bg-warning-soft/70 text-foreground",
  error: "border-danger/30 bg-danger-soft/70 text-foreground",
};

const ICON = {
  info: { Icon: Info, color: "text-info" },
  warn: { Icon: AlertTriangle, color: "text-warning" },
  error: { Icon: CircleAlert, color: "text-danger" },
};

export function Notice({ tone = "plain", children }: { tone?: NoticeTone; children: React.ReactNode }) {
  const icon = tone === "plain" ? null : ICON[tone];
  return (
    <div
      className={cn("my-3 flex gap-3 rounded-xl border px-4 py-3 text-sm leading-relaxed", STYLE[tone])}
      role={tone === "error" ? "alert" : undefined}
    >
      {icon ? <icon.Icon aria-hidden className={cn("mt-0.5 size-4 shrink-0", icon.color)} /> : null}
      <div className="min-w-0">{children}</div>
    </div>
  );
}
