import { cn } from "@/lib/utils";

/**
 * Nhãn trạng thái. Tone theo ý nghĩa, không theo màu: pass / warn / fail / info / neutral / review.
 * Có chấm màu đầu nhãn để nhận ra trạng thái cả khi không đọc chữ (và không chỉ dựa vào màu nền).
 */
export type TagTone = "pass" | "warn" | "fail" | "info" | "neutral" | "review";

const TONE: Record<TagTone, string> = {
  pass: "bg-success-soft text-success ring-success/20",
  warn: "bg-warning-soft text-warning ring-warning/25",
  fail: "bg-danger-soft text-danger ring-danger/20",
  info: "bg-info-soft text-info ring-info/20",
  review: "bg-review-soft text-review ring-review/20",
  neutral: "bg-muted text-muted-foreground ring-border",
};

/** Màu chấm của từng tone, cho chỗ chỉ đủ chỗ một chấm (vd. nút checkpoint trên đường). */
export const TAG_DOT: Record<TagTone, string> = {
  pass: "bg-success",
  warn: "bg-warning",
  fail: "bg-danger",
  info: "bg-info",
  review: "bg-review",
  neutral: "bg-muted-foreground/60",
};

export function Tag({
  tone = "neutral",
  children,
  className,
}: {
  tone?: TagTone;
  children: React.ReactNode;
  className?: string;
}) {
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1.5 rounded-full px-2 py-0.5 text-xs font-medium whitespace-nowrap ring-1 ring-inset",
        TONE[tone],
        className,
      )}
    >
      <span aria-hidden className={cn("size-1.5 shrink-0 rounded-full", TAG_DOT[tone])} />
      {children}
    </span>
  );
}
