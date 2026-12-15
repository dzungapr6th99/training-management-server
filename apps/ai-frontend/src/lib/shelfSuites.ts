import type { TagTone } from "@/components/app/Tag";

import { type GroupId } from "./shelfScope";

/**
 * Bộ đánh giá của luồng shelf picking (đề xuất của Đạt, 30/11): 10 suite cố định, E10 báo riêng 3 tổ hợp. Kết quả từng
 * suite (tỉ lệ, Wilson 95%, trạng thái) do backend tính; ở đây chỉ có danh sách, nhóm và mức sim hỗ trợ để dựng bảng.
 */
export type Suite = {
  id: string;
  /** Mã bộ thử ở backend (manifest, /api/shelf/evals): E10 · C1 → C1. */
  key: string;
  name: string;
  /** Tên gốc trong đề xuất của Đạt, hiện khi rê chuột để đối chiếu. */
  en: string;
  group: GroupId | null;
  sim: "yes" | "partial" | "no";
  note?: string;
};

export const SUITES: Suite[] = [
  { id: "E01", key: "E01", name: "Cảnh chuẩn", en: "Nominal", group: null, sim: "yes", note: "Đã chạy được" },
  { id: "E02", key: "E02", name: "Vị trí, hướng vật", en: "Object Pose", group: "spatial", sim: "partial", note: "Độ lệch vị trí có, hướng vật chưa" },
  { id: "E03", key: "E03", name: "Kệ chật", en: "Clutter", group: "spatial", sim: "no", note: "Tay kẹp dùng bố cục cố định 2 làn" },
  { id: "E04", key: "E04", name: "Bị che khuất", en: "Occlusion", group: "spatial", sim: "partial", note: "Chỉ che bởi món phía sau" },
  { id: "E05", key: "E05", name: "Kích thước ô kệ", en: "Shelf Geometry", group: "geometry", sim: "no" },
  { id: "E06", key: "E06", name: "Kích thước vật", en: "Object Size", group: "geometry", sim: "no" },
  {
    id: "E07",
    key: "E07",
    name: "Ánh sáng, bề ngoài vật",
    en: "Lighting & Appearance",
    group: "visual",
    sim: "partial",
    note: "Ánh sáng có, bề ngoài vật chưa",
  },
  { id: "E08", key: "E08", name: "Khối lượng, ma sát", en: "Mass & Friction", group: "physical", sim: "yes" },
  {
    id: "E09",
    key: "E09",
    name: "Làm theo câu lệnh",
    en: "Instruction Following",
    group: null,
    sim: "partial",
    note: "Cần model đọc câu lệnh; ACT không đọc",
  },
  { id: "E10 · C1", key: "C1", name: "Vị trí + kệ chật", en: "Pose + Clutter", group: null, sim: "partial" },
  { id: "E10 · C2", key: "C2", name: "Ánh sáng + che khuất", en: "Lighting + Occlusion", group: null, sim: "partial" },
  { id: "E10 · C3", key: "C3", name: "Kích thước kệ + vật", en: "Shelf Geometry + Object Size", group: null, sim: "no" },
  { id: "F01", key: "F01", name: "Trễ điều khiển (Proxy)", en: "Fault: Action Delay", group: null, sim: "yes", note: "PerturbProxy trên cảnh chuẩn E01" },
  { id: "F02", key: "F02", name: "Mờ & nhiễu camera (Proxy)", en: "Fault: Image Blur & Noise", group: "visual", sim: "yes", note: "PerturbProxy trên cảnh chuẩn E01" },
  { id: "F03", key: "F03", name: "Nhiễu khớp & action (Proxy)", en: "Fault: Obs & Action Noise", group: "physical", sim: "yes", note: "PerturbProxy trên cảnh chuẩn E01" },
  { id: "F04", key: "F04", name: "Câu lệnh rỗng (Proxy)", en: "Fault: Empty Instruction", group: null, sim: "yes", note: "PerturbProxy trên cảnh chuẩn E01" },
  { id: "B01", key: "B01", name: "Đối chứng Behaviour Tree (E01)", en: "Baseline: classic_bt on E01", group: null, sim: "no", note: "Chạy baseline classic_bt như một model (chọn ở form screening); suite E01 của nó là các cảnh này" },
  { id: "B02", key: "B02", name: "Đối chứng Behaviour Tree + VLM (E01)", en: "Baseline: hybrid_bt on E01", group: null, sim: "no", note: "Chạy baseline hybrid_bt như một model (chọn ở form screening); suite E01 của nó là các cảnh này" },
];

/**
 * Mốc đối chứng của PRD v1.3, chạy như một "model" trên cùng kịch bản (sim `--mode classic_bt / hybrid_bt`): BT đưa tay
 * tới trước ô, camera cổ tay RGB-D nhìn vào, kỹ năng gắp viết tay của expert làm phần còn lại trên những gì camera thấy.
 * Không đi qua policy server, nên không có fault injection (F0x) và không có khoảng train (OOD).
 */
export const BASELINE_MODELS: { id: string; label: string; note: string }[] = [
  { id: "classic_bt", label: "Behaviour Tree (RGB-D, không AI)", note: "Nhận món theo kích thước catalog" },
  { id: "hybrid_bt", label: "Behaviour Tree + VLM", note: "VLM quyết định lấy được không và chỉ món" },
];
export const isBaselineModel = (id: string | null | undefined) => BASELINE_MODELS.some((b) => b.id === id);

/** Năm trạng thái của một bộ thử. Thiếu dữ liệu không thành Đạt / Không đạt; sim chưa hỗ trợ không phải Không đạt. */
export const SUITE_STATE: Record<string, { label: string; tone: TagTone; rule: string }> = {
  pass: { label: "Đạt", tone: "pass", rule: "Cận dưới Wilson 95% ≥ ngưỡng" },
  fail: { label: "Không đạt", tone: "fail", rule: "Tỉ lệ đo < ngưỡng (hoặc cận trên Wilson 95% < ngưỡng)" },
  inconclusive: {
    label: "Cảnh báo",
    tone: "warn",
    rule: "Đạt theo tỉ lệ đo nhưng khoảng Wilson còn chạm ngưỡng: chạy thêm lượt thử để chắc hơn",
  },
  incomplete: { label: "Thiếu lượt thử", tone: "info", rule: "Chưa chạy đủ số lượt dự kiến (ví dụ sim lỗi giữa chừng)" },
  unsupported: { label: "Sim chưa hỗ trợ", tone: "neutral", rule: "Sim chưa dựng được bộ thử này; không tính là Không đạt" },
};

/** Số đo mỗi episode (góp ý của Lâm): không chỉ tỉ lệ thành công. Sim đã ghi đủ các số này (shelf_pick_sim.py, score()). */
export const MEASURES: { name: string; what: string }[] = [
  { name: "Lấy đúng lần đầu", what: "Đúng món vào thùng, không kéo lệch món khác, ngay lần đầu" },
  { name: "Thời gian tới khi đặt", what: "Từ lúc nhận lệnh tới khi món nằm trong thùng" },
  { name: "Chuyển cho người", what: "Robot từ chối hoặc bỏ dở và giao lại cho người" },
  { name: "Lấy nhầm", what: "Món khác vào thùng" },
  { name: "Làm rơi", what: "Món rơi ra ngoài cả ô lẫn thùng" },
  { name: "Kéo lệch", what: "Món khác bị đẩy ≥ 3 cm hoặc ra khỏi ô" },
];

/** Ngân sách trial mặc định (đề xuất của Đạt); 46 s mỗi trial đo trên các lượt đánh giá policy 30/11. */
export const VAL_TRIALS = 20;
export const TEST_TRIALS = 81;
export const SECONDS_PER_TRIAL = 46;

/** Tên lớp lỗi (FC) hiện cho người dùng; mã gốc chỉ để rê chuột đối chiếu. */
export const FC_LABEL: Record<string, string> = {
  FC01: "Lấy nhầm món",
  FC02: "Kẹp trượt",
  FC03: "Không rút được vật ra",
  FC04: "Va vào kệ",
  FC05: "Làm rơi vật",
  FC06: "Xô lệch vật bên cạnh",
  FC07: "Bàn giao sai tư thế",
  FC08: "Hết giờ",
};
export const fcName = (code: string | null | undefined) => (code ? (FC_LABEL[code] ?? code) : "");

/** Tên kịch bản (suite) hiện cho người dùng: E04 → Bị che khuất. */
export const suiteName = (key: string) => SUITES.find((s) => s.key === key)?.name ?? key;
