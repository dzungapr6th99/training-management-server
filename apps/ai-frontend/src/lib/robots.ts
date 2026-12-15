import type { Schema } from "@/lib/api/client";

type Robot = Schema<"RobotSummary">;
type ImportRecord = Schema<"ImportRecord">;

/** Nhãn hiển thị cho `kind` của robot (registry dùng giá trị thô: arm, arm_hand, humanoid, concept, component). */
export const ROBOT_KIND_LABEL: Record<string, string> = {
  arm: "Cánh tay",
  arm_hand: "Cánh tay + bàn tay",
  humanoid: "Hình người",
  concept: "Ý tưởng",
  component: "Bộ phận",
};

export function robotKindLabel(kind: string | null | undefined): string {
  return kind ? (ROBOT_KIND_LABEL[kind] ?? "Khác") : "—";
}

/** File mô phỏng còn thiếu, viết hoa ("USD", "URDF"); rỗng = sẵn sàng chạy mô phỏng. */
export function robotMissingSim(r: Robot): string[] {
  return r.assets_complete ? [] : (r.missing_assets ?? []).map((a) => a.toUpperCase());
}

export type RobotSource = "builtin" | "upload" | "hf";

/** Nguồn: nhập từ Hugging Face (có bản ghi nhập), tạo trên web ("user"), hay có sẵn trong design/ ("disk", "disk+user"). */
export function robotSource(r: Robot, imported: ImportRecord | undefined): RobotSource {
  if (imported) return "hf";
  return r.source === "user" ? "upload" : "builtin";
}

export const ROBOT_SOURCE_LABEL: Record<RobotSource, string> = {
  builtin: "Có sẵn",
  upload: "Tải lên",
  hf: "Hugging Face",
};
