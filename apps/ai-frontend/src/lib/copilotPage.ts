/**
 * Copilot nổi biết trang đang mở: tên trang, đối tượng đang xem (dataset / checkpoint / job) và câu gợi ý theo trang.
 * Ghép vào ngữ cảnh gửi agent (`[Ngữ cảnh trang]`, prompts/reason_prompt.md mục 4) để "dataset này", "job này"… chỉ đúng
 * đối tượng trên màn hình, và agent gọi tool đọc tương ứng thay vì đoán.
 */

/** Tab mở sẵn: form tương ứng với trang, hoặc "other" (hỏi đáp) ở trang chỉ để xem. */
export type PageCopilotMode = "dataset" | "noise" | "train" | "check" | "other";

export type PageContext = {
  path: string;
  label: string;
  /** Đối tượng đang xem, vd. { dataset_id: "sim-gen-v3" }. */
  focus: Record<string, string>;
  suggestions: string[];
  /** null: giữ cách chọn tab cũ (trang chủ có form riêng). */
  mode: PageCopilotMode | null;
};

function seg(path: string): string[] {
  return path
    .split("/")
    .filter(Boolean)
    .map((s) => {
      try {
        return decodeURIComponent(s);
      } catch {
        return s;
      }
    });
}

export function describePage(pathname: string, search = ""): PageContext {
  const parts = seg(pathname);
  const q = new URLSearchParams(search);
  const base: PageContext = { path: pathname || "/", label: "", focus: {}, suggestions: [], mode: "other" };
  const [head, ...rest] = parts;
  const queryModel = q.get("model") ?? q.get("model_id");

  switch (head) {
    case undefined:
      return { ...base, label: "Trang chủ", mode: null };
    case "datasets":
      if (rest[0] === "new") return { ...base, label: "Sinh dataset", mode: "dataset" };
      if (rest[0] === "upload" || rest[0] === "combine")
        return { ...base, label: rest[0] === "upload" ? "Tải dataset lên" : "Gộp dataset" };
      if (rest[0]) {
        return {
          ...base,
          label: "Chi tiết dataset",
          focus: { dataset_id: rest[0] },
          suggestions: ["Dataset này train được chưa? Nếu chưa thì sửa thế nào?", "Dataset này đã được train những run nào?"],
        };
      }
      return {
        ...base,
        label: "Bộ dữ liệu",
        suggestions: ["Dataset nào đang bị chặn, vì sao và sửa thế nào?", "Tác vụ gắp đặt vào hộp có những dataset nào?"],
      };
    case "models":
    case "checkpoints":
      if (rest.length) {
        const id = rest.join("/");
        return {
          ...base,
          label: head === "models" ? "Phả hệ checkpoint" : "Chi tiết checkpoint",
          focus: { model_id: id },
          suggestions: ["Checkpoint này được train thế nào (dataset, số bước, val loss)?", "Checkpoint này đã qua những bước kiểm tra nào?"],
        };
      }
      return { ...base, label: "Model", suggestions: ["Nên chọn ACT, SmolVLA hay TurboVLA cho tác vụ của tôi?"] };
    case "jobs":
      if (rest[0] && /^\d+$/.test(rest[0])) {
        return {
          ...base,
          label: "Chi tiết job",
          focus: { job_id: rest[0] },
          suggestions: ["Job này đang chạy tới đâu?", "Vì sao job này lỗi và nên làm gì tiếp?"],
        };
      }
      return { ...base, label: "Tác vụ (job)" };
    case "train":
    case "training":
      return { ...base, label: "Huấn luyện", mode: "train" };
    case "scenarios":
    case "noise-sets":
      return { ...base, label: "Kịch bản", mode: "noise" };
    case "validate":
      return {
        ...base,
        label: "Pipeline đánh giá",
        focus: queryModel ? { model_id: queryModel } : {},
        suggestions: queryModel
          ? ["Tiến độ các stage của checkpoint này ra sao?", "Vì sao checkpoint này chưa đạt?"]
          : ["Các lượt đánh giá gần đây ra sao?", "Lượt nào đang lỗi, vì sao?"],
      };
    case "review":
      if (rest.length) {
        return {
          ...base,
          label: "Duyệt checkpoint",
          focus: { model_id: rest.join("/") },
          suggestions: ["Checkpoint này đã qua những bước kiểm tra nào, còn thiếu gì?"],
        };
      }
      return { ...base, label: "Hàng chờ duyệt", suggestions: ["Checkpoint nào đang chờ duyệt và đã qua những bước nào?"] };
    case "compare":
      return { ...base, label: "So sánh · Pareto", suggestions: ["Các lượt đánh giá gần đây, checkpoint nào đạt tỉ lệ cao nhất?"] };
    case "improve":
      return {
        ...base,
        label: "Cải thiện",
        focus: queryModel ? { model_id: queryModel } : {},
        suggestions: queryModel ? ["Checkpoint này rớt ở lỗi nào nhiều nhất, nên sinh thêm dữ liệu gì?"] : [],
      };
    case "robots":
      return { ...base, label: "Robot", suggestions: ["Robot nào đã sẵn sàng sinh dữ liệu trong sim?"] };
    case "tasks":
      return { ...base, label: "Tác vụ", suggestions: ["Tác vụ nào đang có dataset để train?"] };
    case "overview":
      return { ...base, label: "Tổng quan" };
    case "decide":
    case "results":
      return { ...base, label: head === "decide" ? "Quyết định Final Test" : "Kết quả Final Test" };
    case "audit":
      return { ...base, label: "Nhật ký" };
    case "huong-dan":
      return { ...base, label: "Hướng dẫn" };
    default:
      return { ...base, label: head };
  }
}

/** Khối ngữ cảnh gửi agent; rỗng ở trang chủ (đã có `[Ngữ cảnh Form Copilot]`). */
export function pageContextBlock(page: PageContext): string {
  if (page.mode === null) return "";
  const lines = [`[Ngữ cảnh trang]`, `Trang đang mở: ${page.path} (${page.label})`];
  const focus = Object.entries(page.focus);
  if (focus.length) lines.push(`Đối tượng đang xem: ${focus.map(([k, v]) => `${k}=${v}`).join(", ")}`);
  return lines.join("\n");
}

export function pageWelcome(page: PageContext): string {
  const focus = Object.values(page.focus)[0];
  const what = focus ? `**${page.label}** \`${focus}\`` : `trang **${page.label}**`;
  return `Bạn đang xem ${what}. Hỏi mình về nội dung trang này: mình tra dữ liệu thật của hệ thống rồi mới trả lời.`;
}
