import { Tag } from "./Tag";

/**
 * Một success rate kèm số lần thử và khoảng tin cậy Wilson 95% (NFR6, constitution III).
 *
 * Mọi số (tỉ lệ, lo, hi) lấy nguyên từ backend (`eval_run.rate/lo/hi`); component chỉ định dạng,
 * không tự tính khoảng tin cậy. Dưới số lần thử tối thiểu thì không nêu tỉ lệ như một kết luận.
 */

/** Số lần thử tối thiểu mỗi điều kiện đánh giá (PRD §4, quy tắc báo cáo). */
export const MIN_TRIALS = 20;

const fmt = new Intl.NumberFormat("vi-VN", { minimumFractionDigits: 2, maximumFractionDigits: 2 });

export function formatRate(value: number | null | undefined): string {
  if (value === null || value === undefined) return "—";
  // Cận Wilson có thể là -1e-17 do số thực: hiện "0,00", không hiện "-0,00".
  return fmt.format(Math.abs(value) < 0.005 ? 0 : value);
}

export function SuccessRate({
  rate,
  lo,
  hi,
  n,
  k,
  countFirst = false,
}: {
  rate: number | null | undefined;
  lo: number | null | undefined;
  hi: number | null | undefined;
  n: number | null | undefined;
  k?: number | null;
  /** "0/50 (0%)" đứng trước, khoảng Wilson ở dòng phụ: dễ đọc với người không quen thống kê. */
  countFirst?: boolean;
}) {
  if (!n) {
    return <span className="muted-inline">chưa chạy</span>;
  }
  const trials = k === null || k === undefined ? `n = ${n}` : `${k}/${n}`;
  if (n < MIN_TRIALS) {
    return (
      <span className="inline-flex flex-wrap items-baseline gap-x-1.5" title={`Cần ≥ ${MIN_TRIALS} lần thử mỗi điều kiện`}>
        <span className="mono">{trials}</span> <Tag tone="warn">chưa đủ lần thử</Tag>
      </span>
    );
  }
  if (countFirst && rate !== null && rate !== undefined) {
    return (
      <span className="grid gap-0.5">
        <span>
          <span className="mono font-medium">{trials}</span>{" "}
          <span className="text-muted-foreground">({Math.round(rate * 100)}%)</span>
        </span>
        <span className="mono muted-inline">
          Wilson 95% [{formatRate(lo)}; {formatRate(hi)}]
        </span>
      </span>
    );
  }
  return (
    <span className="inline-flex flex-wrap items-baseline gap-x-1.5" title="Khoảng tin cậy Wilson 95%">
      <span className="mono">{formatRate(rate)}</span>{" "}
      <span className="mono muted-inline">
        [{formatRate(lo)}; {formatRate(hi)}] · {trials}
      </span>
    </span>
  );
}
