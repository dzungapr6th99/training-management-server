import { Cpu } from "lucide-react";

import type { Schema } from "@/lib/api/client";
import { cn } from "@/lib/utils";

/** GPU đã dùng trong tháng so với hạn mức của tài khoản phổ thông (ADR-027). Tài khoản lab không bị hạn mức thì không hiện. */
export function UsageCard({ usage }: { usage: Schema<"UsageInfo"> }) {
  if (!usage.limited || usage.gpu_hours_quota == null) return null;
  const quota = usage.gpu_hours_quota;
  const pct = quota > 0 ? Math.min(100, (usage.gpu_hours_used / quota) * 100) : 100;
  const over = usage.gpu_hours_used >= quota;
  return (
    <section className="grid gap-3 rounded-2xl border bg-card p-5">
      <div className="flex flex-wrap items-center gap-2">
        <Cpu className="size-4 text-muted-foreground" aria-hidden />
        <h2 className="m-0 text-base font-semibold">GPU của lab tháng này</h2>
      </div>
      <p className="m-0 text-3xl font-semibold tabular-nums">
        {usage.gpu_hours_used.toFixed(2)}
        <span className="text-base font-normal text-muted-foreground"> / {quota} GPU-giờ</span>
      </p>
      <div className="h-2 overflow-hidden rounded-full bg-muted" aria-hidden>
        <div className={cn("h-full rounded-full", over ? "bg-danger" : "bg-primary")} style={{ width: `${pct}%` }} />
      </div>
      <p className="m-0 text-sm text-muted-foreground">
        Tài khoản phổ thông · tối đa {usage.max_active_jobs ?? 1} job cùng lúc trên máy lab · đang chạy {usage.active_jobs}. Job trên GPU runner của bạn không tính.
      </p>
    </section>
  );
}
