import { Tag } from "@/components/app";

/**
 * Split của dataset (ADR-015), backend đọc từ meta/studio.json do job sinh dữ liệu ghi. Bộ test (seed 100 000+, hoặc seed
 * riêng của lab) không bao giờ là dataset nên không có ở đây. `null` = không rõ (dataset cũ / sinh bằng script tay).
 */
export type Split = "train" | "validation" | null | undefined;

export const SPLIT_LABEL = { train: "Train", validation: "Validation" } as const;

export const SPLIT_USE = {
  train: "Huấn luyện",
  validation: "Chọn checkpoint (bố cục không có ở bộ nào khác); không dùng để train",
} as const;

export function seedRange(first: number | null | undefined, last: number | null | undefined): string | null {
  if (first == null || last == null) return null;
  return `seed ${first.toLocaleString("vi-VN")}–${last.toLocaleString("vi-VN")}`;
}

export function SplitTag({ split }: { split: Split }) {
  if (!split) return <Tag tone="neutral">Không rõ</Tag>;
  return <Tag tone={split === "validation" ? "review" : "info"}>{SPLIT_LABEL[split]}</Tag>;
}
