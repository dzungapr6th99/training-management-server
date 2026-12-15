/**
 * Phạm vi huấn luyện của luồng shelf picking (đề xuất của Đạt, 30/11): bốn nhóm thay đổi cảnh, mỗi nhóm một trục 0–100.
 * Hai đầu trục là vùng Final Test do hệ thống khóa; engineer chỉ chọn khoảng train; OOD Validation là phần còn lại giữa
 * hai vùng đó. Phần lớn người dùng chọn một preset; khoảng riêng từng nhóm chỉ hiện ở "Tùy chỉnh".
 *
 * Chữ trên giao diện: khoảng train = "khoảng huấn luyện", OOD Validation = "vùng kiểm tổng quát", Final Test = "kiểm tra
 * cuối", candidate = "checkpoint ứng viên". Tên trong code và API giữ nguyên.
 *
 * Mọi kiểm ở đây chỉ để báo sớm trên trình duyệt. Khi backend có endpoint kiểm khoảng, kết quả của backend là chuẩn.
 */

/** Tác vụ của luồng: dataset sinh ở bước Chuẩn bị mang task_id này. */
export const SHELF_TASK = "shelfpicking_local_data";

export type GroupId = "visual" | "spatial" | "geometry" | "physical";
export type Range = { lo: number; hi: number };
export type Ranges = Record<GroupId, Range>;

export type Group = {
  id: GroupId;
  name: string;
  what: string;
  suites: string;
  /** Sim shelf picking hiện đã thay đổi được nhóm này chưa (shelf_pick_sim.py). */
  sim: "yes" | "partial" | "no";
  simNote: string;
};

export const GROUPS: Group[] = [
  {
    id: "visual",
    name: "Ánh sáng và màu",
    what: "Độ rọi, màu ánh sáng, bề ngoài vật",
    suites: "E07",
    sim: "partial",
    simNote:
      "Sim đổi độ rọi (×0,5–×2) và nhiệt độ màu (3000–7500 K); chưa đổi bề ngoài vật (màu vật giữ nguyên vì câu lệnh gọi tên màu). Chế độ tự cân sáng của renderer bù lại một phần độ rọi.",
  },
  {
    id: "spatial",
    name: "Vị trí, hướng, độ chật, che khuất",
    what: "Lệch vị trí vật, số món mỗi ô, món phía sau",
    suites: "E02 · E03 · E04",
    sim: "partial",
    simNote: "Sim đổi độ lệch vị trí (2–18 mm) và khả năng có món phía sau (10–70%); hướng vật chưa (vật luôn thẳng trục).",
  },
  {
    id: "geometry",
    name: "Kích thước kệ và vật",
    what: "Chiều rộng, chiều cao ô kệ; kích thước vật",
    suites: "E05 · E06",
    sim: "no",
    simNote:
      "Sim dùng ô cố định 0,48 m và bộ món cố định: khoảng được ghi lại nhưng chưa áp dụng. Với tay kẹp, trục này chỉ được trải trong vùng tay làm được: món rộng quá ~7 cm hoặc ô hẹp quá sẽ bị từ chối, không sinh được demo.",
  },
  {
    id: "physical",
    name: "Khối lượng và ma sát",
    what: "Khối lượng món, ma sát món và đệm ngón",
    suites: "E08",
    sim: "yes",
    simNote: "Sim đổi khối lượng món (×0,5–×2) và ma sát (0,3–0,9).",
  },
];

/** Vùng Final Test cố định, có version: [0, TEST_LO) và (TEST_HI, 100]. */
export const TEST_LO = 10;
export const TEST_HI = 90;
export const MIN_TRAIN_WIDTH = 10;
export const MIN_OOD = 10;
export const MAP_VERSION = "map-v1";

export type Preset = {
  id: "narrow" | "standard" | "wide" | "widen-weak";
  name: string;
  when: string;
  range: Range | null; // null: suy ra từ vòng trước
};

export const DEFAULT_DEMOS = 300;

export const PRESETS: Preset[] = [
  {
    id: "narrow",
    name: "Hẹp",
    when: "Vòng đầu: model có học được tác vụ không, tổng quát xa tới đâu",
    range: { lo: 35, hi: 65 },
  },
  { id: "standard", name: "Tiêu chuẩn", when: "Điểm bắt đầu mặc định", range: { lo: 25, hi: 75 } },
  {
    id: "wide",
    name: "Rộng",
    when: "Khi cần bền hơn là đo khả năng tổng quát",
    range: { lo: 20, hi: 80 },
  },
];

export function presetRanges(range: Range): Ranges {
  return { visual: { ...range }, spatial: { ...range }, geometry: { ...range }, physical: { ...range } };
}

export type Issue = { group: GroupId; level: "error" | "warn"; text: string };

/** Luật khoảng của Đạt: không chạm vùng Final Test, train rộng ≥ 10, OOD Validation còn ≥ 10, mỗi phía còn chút ít. */
export function checkRanges(ranges: Ranges): Issue[] {
  const out: Issue[] = [];
  for (const g of GROUPS) {
    const { lo, hi } = ranges[g.id];
    const name = g.name;
    if (!Number.isFinite(lo) || !Number.isFinite(hi) || lo > hi) {
      out.push({ group: g.id, level: "error", text: `${name}: giá trị không hợp lệ.` });
      continue;
    }
    if (lo < TEST_LO) out.push({ group: g.id, level: "error", text: `${name}: biên dưới ${lo} chạm vùng kiểm tra cuối [0, ${TEST_LO}) đã khóa.` });
    if (hi > TEST_HI) out.push({ group: g.id, level: "error", text: `${name}: biên trên ${hi} chạm vùng kiểm tra cuối (${TEST_HI}, 100] đã khóa.` });
    if (hi - lo < MIN_TRAIN_WIDTH) out.push({ group: g.id, level: "error", text: `${name}: khoảng huấn luyện cần rộng ít nhất ${MIN_TRAIN_WIDTH}.` });
    const ood = Math.max(0, lo - TEST_LO) + Math.max(0, TEST_HI - hi);
    if (ood < MIN_OOD) out.push({ group: g.id, level: "error", text: `${name}: còn ${ood} đơn vị cho vùng kiểm tổng quát, cần ít nhất ${MIN_OOD}.` });
    else if (lo - TEST_LO < 2 || TEST_HI - hi < 2) out.push({ group: g.id, level: "warn", text: `${name}: một phía gần như không còn vùng kiểm tổng quát.` });
  }
  return out;
}

export function oodBands(r: Range): string {
  const parts = [];
  if (r.lo > TEST_LO) parts.push(`${TEST_LO}–${r.lo}`);
  if (r.hi < TEST_HI) parts.push(`${r.hi}–${TEST_HI}`);
  return parts.join(", ") || "không còn";
}

/**
 * Ước lượng thời gian sinh demo bằng expert trong sim, đo 30/11 trên 100 seed train (tay kẹp, ô rộng): ~24 s mỗi seed,
 * ~85% seed ra demo (phần còn lại bị từ chối đúng: món quá rộng). Vùng khó sẽ từ chối nhiều hơn, nên đây là cận dưới.
 */
export const SECONDS_PER_SEED = 24;
export const DEMO_YIELD = 0.85;

export function generationHours(demos: number): number {
  return (demos / DEMO_YIELD) * SECONDS_PER_SEED / 3600;
}

/** Ngưỡng SR chung, đặt trước khi train (mặc định 80% theo rubric PRD). */
export const DEFAULT_THRESHOLD = 80;

/** Nháp của bước Chuẩn bị, giữ trong trình duyệt tới khi backend có chỗ lưu. */
export type ScopeDraft = { preset: Preset["id"] | "custom"; ranges: Ranges; demos: number; threshold: number };
export const DRAFT_KEY = "gt.scope-draft.v1";

export function loadDraft(): ScopeDraft | null {
  try {
    const raw = window.localStorage.getItem(DRAFT_KEY);
    return raw ? (JSON.parse(raw) as ScopeDraft) : null;
  } catch {
    return null;
  }
}

export function saveDraft(d: ScopeDraft): void {
  try {
    window.localStorage.setItem(DRAFT_KEY, JSON.stringify(d));
  } catch {
    // trình duyệt chặn lưu: nháp chỉ mất khi tải lại trang
  }
}
