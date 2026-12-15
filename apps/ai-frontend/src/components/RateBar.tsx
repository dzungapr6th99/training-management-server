import { formatRate } from "@/components/app";
import { cn } from "@/lib/utils";

/**
 * Thanh tỉ lệ thành công: phần đậm = tỉ lệ, dải nhạt = khoảng Wilson 95%. Mọi số (tỉ lệ, Wilson, k, n) lấy nguyên từ
 * backend; thanh chỉ vẽ lại chúng, không tính thêm gì.
 */
export function RateBar({
  rate,
  wilson,
  k,
  n,
  className,
}: {
  rate: number | null | undefined;
  wilson: number[] | null | undefined;
  k: number | null | undefined;
  n: number | null | undefined;
  className?: string;
}) {
  if (!n) return <span className="text-xs text-muted-foreground">chưa chạy</span>;
  const r = clamp(rate ?? 0);
  const lo = clamp(wilson?.[0] ?? r);
  const hi = clamp(wilson?.[1] ?? r);
  // Một màu cho mọi suite: FR3 không có ngưỡng đạt, nên không tô xanh / đỏ như thể đã kết luận.
  const color = "bg-primary";
  return (
    <div className={cn("flex min-w-44 items-center gap-3", className)}>
      <div
        className="relative h-2 flex-1 overflow-hidden rounded-full bg-muted"
        role="img"
        aria-label={`Tỉ lệ ${formatRate(rate)}, Wilson 95% ${formatRate(lo)} đến ${formatRate(hi)}, ${k}/${n}`}
      >
        <span className={cn("absolute inset-y-0 opacity-25", color)} style={{ left: `${lo * 100}%`, width: `${(hi - lo) * 100}%` }} />
        <span className={cn("absolute inset-y-0 left-0 rounded-full", color)} style={{ width: `${Math.max(r * 100, 1.5)}%` }} />
      </div>
      <span className="w-12 text-right font-mono text-xs tabular-nums">
        {k}/{n}
      </span>
    </div>
  );
}

function clamp(v: number): number {
  return Math.min(1, Math.max(0, v));
}
