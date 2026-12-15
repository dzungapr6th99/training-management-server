/**
 * Thang DR 0–100 → tham số thật của sim `shelf_local_sim.py` (tác vụ shelfpicking_local_data), để bộ lọc hiện khoảng
 * randomize của từng nhiễu. Công thức chép từ sim (`ShelfSim.apply_scope` và `ShelfSim.layout`); đổi sim thì đổi ở đây.
 * Ở 50 (cảnh chuẩn) mọi hệ số bằng 1. Ánh sáng là đơn vị cường độ của đèn Isaac, không phải lux.
 */
import { type GroupId } from "@/lib/shelfScope";

export type PhysRow = { label: string; lo: string; hi: string; note?: string };

const NOMINAL = 50;
const pow2 = (v: number) => 2 ** ((v - NOMINAL) / NOMINAL);
const fmt = (x: number, digits = 2) => x.toLocaleString("vi-VN", { maximumFractionDigits: digits });

/** Khoảng tham số thật cho khoảng DR [lo, hi] của một nhóm. */
export function physicalRanges(group: GroupId, lo: number, hi: number): PhysRow[] {
  switch (group) {
    case "visual":
      return [
        { label: "Hệ số cường độ đèn", lo: `×${fmt(pow2(lo))}`, hi: `×${fmt(pow2(hi))}`, note: "×0,5 ở 0 · ×1 ở 50 · ×2 ở 100" },
        { label: "Đèn vòm (dome)", lo: fmt(1500 * pow2(lo), 0), hi: fmt(1500 * pow2(hi), 0), note: "đơn vị cường độ Isaac, chuẩn 1.500" },
        { label: "Đèn chiếu (sun)", lo: fmt(2500 * pow2(lo), 0), hi: fmt(2500 * pow2(hi), 0), note: "đơn vị cường độ Isaac, chuẩn 2.500" },
        {
          label: "Nhiệt độ màu",
          lo: `${fmt(3000 + 45 * lo, 0)} K`,
          hi: `${fmt(3000 + 45 * hi, 0)} K`,
          note: "3.000 K ấm ở 0 · 7.500 K lạnh ở 100; đúng 50 thì ánh sáng trung tính",
        },
      ];
    case "spatial":
      return [
        {
          label: "Lệch ngang tối đa của vật",
          lo: `${fmt(2 + (16 * lo) / 100, 1)} mm`,
          hi: `${fmt(2 + (16 * hi) / 100, 1)} mm`,
          note: "còn bị giới hạn bởi bề rộng làn trong ô",
        },
        {
          label: "Xác suất có món phía sau (che khuất)",
          lo: `${fmt(10 + (60 * lo) / 100, 0)}%`,
          hi: `${fmt(10 + (60 * hi) / 100, 0)}%`,
          note: "mỗi làn trong ô",
        },
      ];
    case "physical":
      return [
        { label: "Hệ số khối lượng vật", lo: `×${fmt(pow2(lo))}`, hi: `×${fmt(pow2(hi))}`, note: "nhân với khối lượng gốc của từng món" },
        {
          label: "Ma sát tĩnh",
          lo: fmt(0.3 + (0.6 * lo) / 100),
          hi: fmt(0.3 + (0.6 * hi) / 100),
          note: "ma sát động = 5/6 ma sát tĩnh",
        },
      ];
    default:
      return []; // kích thước kệ / vật: sim chưa áp dụng, không có trong bộ lọc
  }
}

/** Một dòng tóm tắt để đặt trên mục xổ xuống. */
export function physicalSummary(group: GroupId, lo: number, hi: number): string {
  const rows = physicalRanges(group, lo, hi);
  if (group === "visual") return `cường độ ${rows[0].lo}–${rows[0].hi} · màu ${rows[3].lo}–${rows[3].hi}`;
  return rows.map((r) => `${r.lo}–${r.hi}`).join(" · ");
}
