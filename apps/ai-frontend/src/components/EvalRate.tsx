import { formatRate } from "@/components/app";

/**
 * Tỉ lệ thành công của một suite trong báo cáo FR3: tỉ lệ, Wilson 95% và k/n đều lấy từ backend (`EvalSuiteRow`).
 * Khác `SuccessRate`: báo cáo sàng lọc vẫn hiện tỉ lệ dưới 20 lần thử để tìm mảng yếu; việc "đủ để kết luận" do
 * backend quyết (`conclusive`, ngưỡng `min_conclusive`) và hiện thành nhãn riêng cạnh ô này.
 */
export function EvalRate({
  rate,
  wilson,
  n,
  k,
}: {
  rate: number | null | undefined;
  wilson: number[] | null | undefined;
  n: number | null | undefined;
  k: number | null | undefined;
}) {
  if (!n) return <span className="muted-inline">chưa chạy</span>;
  return (
    <span className="inline-flex flex-wrap items-baseline gap-x-1.5" title="Khoảng tin cậy Wilson 95%">
      <span className="mono">{formatRate(rate)}</span>{" "}
      <span className="mono muted-inline">
        [{formatRate(wilson?.[0])}; {formatRate(wilson?.[1])}] · {k ?? "?"}/{n}
      </span>
    </span>
  );
}

/** Mức đổi so với suite chuẩn (`drop_vs_nominal` = tỉ lệ chuẩn − tỉ lệ suite, do backend tính). */
export function formatDrop(drop: number | null | undefined): string {
  if (drop === null || drop === undefined) return "—";
  if (drop === 0) return "0";
  return drop > 0 ? `giảm ${formatRate(drop)}` : `tăng ${formatRate(-drop)}`;
}
