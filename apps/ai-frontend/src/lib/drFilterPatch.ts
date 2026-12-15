/**
 * Bộ lọc DR trong Copilot (spec 008): bắt câu của người dùng về khoảng domain randomization thành các trường `form_patch`
 * (`filter_enabled`, `filter_ranges`, `filter_demos`, `filter_seed`) — cùng tên các trường agent backend trả về — và
 * định dạng chúng để hiện trên thẻ đề xuất. Backend vẫn kiểm luật khoảng; ở đây chỉ kẹp trong 0–100.
 */
export type FilterGroup = "visual" | "spatial" | "physical"; // kích thước: sim chưa áp dụng, không lọc
export type FilterRanges = Partial<Record<FilterGroup, [number, number]>>;

export const FILTER_GROUP_LABEL: Record<FilterGroup, string> = {
  visual: "ánh sáng",
  spatial: "vị trí / che khuất",
  physical: "khối lượng / ma sát",
};

const GROUP_WORDS: [FilterGroup, RegExp][] = [
  ["visual", /(ánh sáng|độ sáng|độ rọi|màu sắc|màu|visual|lighting|light)/],
  ["spatial", /(vị trí|che khuất|độ chật|chật|spatial|occlusion|clutter)/],
  ["physical", /(khối lượng|ma sát|vật lý|physical|mass|friction)/],
];
const NUM = String.raw`(\d{1,3}(?:[.,]\d+)?)`;
const RANGE = new RegExp(String.raw`${NUM}\s*(?:-|–|—|~|đến|tới|to)\s*${NUM}`);
const WORDS: [RegExp, [number, number]][] = [
  [/trung bình|ổn định|vừa phải|medium/, [40, 60]],
  [/hẹp|narrow/, [35, 65]],
  [/tiêu chuẩn|standard/, [25, 75]],
  [/rộng|wide|toàn bộ|cả dải/, [15, 85]],
];

const clamp = (x: number) => Math.min(100, Math.max(0, Math.round(x * 10) / 10));

/** Patch bộ lọc từ một câu; rỗng nếu câu không nói gì về lọc / khoảng DR. */
export function extractFilterPatch(msg: string): Record<string, unknown> {
  const q = msg.toLowerCase();
  const patch: Record<string, unknown> = {};
  const ranges: FilterRanges = {};
  for (const [g, re] of GROUP_WORDS) {
    const m = re.exec(q);
    if (!m) continue;
    const tail = q.slice(m.index + m[0].length, m.index + m[0].length + 40);
    const r = RANGE.exec(tail);
    if (r) {
      const lo = clamp(Number(r[1].replace(",", ".")));
      const hi = clamp(Number(r[2].replace(",", ".")));
      ranges[g] = lo <= hi ? [lo, hi] : [hi, lo];
      continue;
    }
    const w = WORDS.find(([wre]) => wre.test(tail));
    if (w) ranges[g] = w[1];
  }
  const mentionsFilter = /\blọc\b|\bfilter\b|domain randomization|\bdr\b|chỉ lấy|giới hạn/.test(q);
  if (/(tắt|bỏ|không|ngừng)\s*(dùng\s*)?(bộ\s*)?lọc/.test(q)) patch.filter_enabled = false;
  else if (Object.keys(ranges).length || (mentionsFilter && /bật|dùng|áp/.test(q))) patch.filter_enabled = true;
  if (Object.keys(ranges).length) patch.filter_ranges = ranges;
  if (mentionsFilter || Object.keys(ranges).length) {
    const d = q.match(/(\d+)\s*(demo|demos|episode|episodes|mẫu)\b/);
    if (d) patch.filter_demos = Number(d[1]);
    else if (/(mọi|tất cả|hết)\s*(episode|demo)/.test(q)) patch.filter_demos = null;
    const s = q.match(/seed\s*(?:là\s*)?(\d+)/);
    if (s) patch.filter_seed = Number(s[1]);
  }
  return patch;
}

/** Gộp khoảng mới vào khoảng cũ (nhóm không nhắc tới giữ nguyên). */
export function mergeRanges(prev: unknown, next: unknown): FilterRanges {
  return { ...((prev as FilterRanges) ?? {}), ...((next as FilterRanges) ?? {}) };
}

/** Giá trị một trường patch để hiện cho người đọc. */
export function formatPatchValue(key: string, v: unknown): string {
  if (v === undefined || v === "") return "(trống)";
  if (key === "filter_enabled") return v ? "bật" : "tắt";
  if (key === "filter_demos" && v === null) return "mọi episode khớp";
  if (v === null) return "(trống)";
  if (key === "filter_ranges" && typeof v === "object") {
    return (
      Object.entries(v as FilterRanges)
        .map(([g, r]) => `${FILTER_GROUP_LABEL[g as FilterGroup] ?? g} ${r?.[0]}–${r?.[1]}`)
        .join(" · ") || "(trống)"
    );
  }
  return typeof v === "object" ? JSON.stringify(v) : String(v);
}

/** So sánh giá trị patch với giá trị đang có (object so theo JSON). */
export function samePatchValue(a: unknown, b: unknown): boolean {
  if (typeof a === "object" || typeof b === "object") return JSON.stringify(a ?? null) === JSON.stringify(b ?? null);
  return String(a ?? "") === String(b ?? "");
}
