import { Tag } from "@/components/app";
import { gate1Look } from "@/lib/review";

/** Nhãn bước Cổng 1 ở màn chi tiết (Duyệt, Model): khớp bước Cổng 1 của thanh tiến trình. */
export function Gate1Tag({
  passed,
  checks,
  prefix = "",
}: {
  passed: boolean;
  checks: { name: string; status: string }[];
  prefix?: string;
}) {
  const look = gate1Look(passed, checks);
  return (
    <Tag tone={look.tone}>
      {prefix}
      {prefix ? look.label.toLowerCase() : look.label}
    </Tag>
  );
}
