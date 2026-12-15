/**
 * Hiểu câu gõ ở ô mô tả của cổng vào, không dùng LLM: so từ trong câu với tên lab đã có (tác vụ, dataset, lượt huấn luyện,
 * checkpoint, quy trình kiểm) rồi trả vài cách hiểu xếp theo điểm. Mỗi cách hiểu là một link mở form tương ứng đã điền
 * sẵn (`/?mode=…&dataset=…`); người dùng vẫn xem lại form và tự bấm, câu gõ không chạy gì.
 */

export type VocabDataset = { id: string; task_id?: string | null; episodes?: number | null };
export type VocabCheckpoint = {
  id: string;
  run_id?: string | null;
  checkpoint?: string | null;
  model_type: string;
  dataset_id?: string | null;
};
export type VocabFlow = { id: string; name?: string | null };
export type Vocab = {
  /** Dataset huấn luyện chọn được. */
  datasets: VocabDataset[];
  /** Checkpoint train tiếp được (ACT / SmolVLA / TurboVLA). */
  checkpoints: VocabCheckpoint[];
  /** Checkpoint kiểm được ở cổng vào. */
  checkable: string[];
  flows: VocabFlow[];
  /** Tên tác vụ theo id. */
  tasks: Record<string, { name: string }>;
};

export type Intent = {
  mode: "train" | "check";
  label: string;
  href: string;
  score: number;
};

/** Bỏ dấu, đ → d, chữ thường: "Huấn luyện" → "huan luyen". */
export function fold(s: string): string {
  return s.normalize("NFD").replace(/\p{M}/gu, "").replace(/đ/g, "d").replace(/Đ/g, "d").toLowerCase();
}

// Cụm từ đổi trước khi tách từ (đã bỏ dấu).
const PHRASES: [RegExp, string][] = [
  [/\btat ca\b/g, " all "],
  [/\bgop\b/g, " combined "],
  [/\bmoi nhat\b|\bgan nhat\b|\bcuoi cung\b|\blatest\b/g, " __latest "],
  [/\bval loss thap nhat\b|\btot nhat\b|\bbest\b/g, " __best "],
  [/\bhuan luyen tiep\b|\btrain tiep\b|\bhoc tiep\b|\bnoi tiep\b|\btiep tu\b|\bfine ?tune\b|\btinh chinh\b/g, " __continue "],
  [/\bthu nhanh\b|\bnhanh\b|\bquick\b/g, " __quick "],
  [/\btieu chuan\b|\bday du\b|\bstandard\b/g, " __standard "],
  [/\bhuan luyen\b|\btrain\b|\bhoc\b/g, " __train "],
  [/\bkiem tra\b|\bkiem\b|\bcheck\b|\bdanh gia\b|\btest\b/g, " __check "],
  [/\bturbo ?vla\b|\bturbo\b/g, " __turbovla "],
  [/\bsmol ?vla\b|\bvla\b/g, " __smolvla "],
  [/\bact\b/g, " __act "],
];
// Từ không mang nghĩa chọn (không tính điểm khớp tên).
const STOP = new Set(
  "model mo hinh tren cho voi tu va cua mot nhung cac la de bang buoc step steps checkpoint dataset du lieu bo ban".split(" "),
);

function tokens(text: string): string[] {
  let s = ` ${fold(text)} `;
  for (const [re, to] of PHRASES) s = s.replace(re, to);
  return s.split(/[^a-z0-9_]+/).filter(Boolean);
}

/** Từ khóa của một tên: tách theo "_" và chữ thường; v3c_all → v3c, all. */
function nameTokens(...names: (string | null | undefined)[]): Set<string> {
  const out = new Set<string>();
  for (const n of names) for (const t of fold(n ?? "").split(/[^a-z0-9]+/)) if (t) out.add(t);
  return out;
}

/** Số bước trong câu: "20k", "20.000 bước", "5000 steps". Số đứng trơ (vd. trong "v3") không tính. */
function stepsIn(text: string): number | null {
  const m = fold(text).match(/(\d+(?:[.,]\d{3})*)\s*(k\b|nghin\b|ngan\b)?\s*(buoc|steps?)?/g) ?? [];
  for (const raw of m) {
    const g = raw.match(/(\d+(?:[.,]\d{3})*)\s*(k|nghin|ngan)?\s*(buoc|steps?)?/);
    if (!g || (!g[2] && !g[3])) continue;
    const n = Number(g[1].replace(/[.,]/g, "")) * (g[2] ? 1000 : 1);
    if (Number.isFinite(n) && n > 0) return n;
  }
  return null;
}

function stepOf(c: VocabCheckpoint): number {
  const n = Number(c.checkpoint ?? c.id.split("/").pop());
  return Number.isFinite(n) ? n : -1;
}

function runOf(c: VocabCheckpoint): string {
  return c.run_id ?? c.id.split("/").slice(0, -1).join("/");
}

/** Phần đuôi riêng của một tên giữa các tên cùng nhóm (bỏ phần đầu chung): dual_orca_pick_shop_v3c_all → v3c · all. */
function shortName(id: string, siblings: string[]): string {
  let k = 0;
  if (siblings.length > 1) {
    const [a, ...rest] = siblings;
    while (k < a.length && rest.every((b) => b[k] === a[k])) k++;
    k = a.lastIndexOf("_", k - 1) + 1;
  }
  return (id.slice(k) || id).split("_").filter(Boolean).join(" · ");
}

/** Điểm khớp: số từ có nghĩa của câu nằm trong tên; trừ nhẹ theo độ dài tên để tên khớp sát thắng tên chung chung. */
function match(words: string[], names: Set<string>): number {
  const hit = words.filter((w) => names.has(w)).length;
  return hit ? hit - names.size / 1000 : 0;
}

function fmt(n: number): string {
  return n.toLocaleString("vi-VN");
}

/** Vài cách hiểu của câu, tốt nhất trước (tối đa `limit`). Câu không có gì hiểu được thì mảng rỗng. */
export function interpret(text: string, v: Vocab, limit = 3): Intent[] {
  const toks = tokens(text);
  // Tên ngắn so trong cùng tác vụ: dataset theo task_id, lượt huấn luyện theo tác vụ của dataset nó học.
  const taskOfDs = new Map(v.datasets.map((d) => [d.id, d.task_id ?? ""]));
  const dsName = (id: string) => {
    const t = taskOfDs.get(id);
    return shortName(id, v.datasets.filter((d) => (d.task_id ?? "") === t).map((d) => d.id));
  };
  const runTask = new Map(v.checkpoints.map((c) => [runOf(c), taskOfDs.get(c.dataset_id ?? "") ?? c.dataset_id ?? ""]));
  const runName = (r: string, all: string[]) => shortName(r, all.filter((x) => (runTask.get(x) ?? "") === (runTask.get(r) ?? "")));
  if (!text.trim()) return [];
  const has = (t: string) => toks.includes(t);
  const words = toks.filter((t) => !t.startsWith("__") && !STOP.has(t) && !/^\d+k?$/.test(t));
  const steps = stepsIn(text);
  const type = has("__turbovla") ? "turbovla" : has("__smolvla") ? "smolvla" : has("__act") ? "act" : null;
  const flow = has("__quick") ? "quick" : has("__standard") ? "standard" : null;
  const wantsCheck = has("__check");
  const wantsTrain = has("__train") || has("__continue") || type !== null;
  const out: Intent[] = [];

  // ---- kiểm một checkpoint
  if (wantsCheck || (!wantsTrain && flow)) {
    const byRun = new Map<string, VocabCheckpoint[]>();
    for (const c of v.checkpoints) if (v.checkable.includes(c.id)) byRun.set(runOf(c), [...(byRun.get(runOf(c)) ?? []), c]);
    for (const id of v.checkable)
      if (![...byRun.values()].flat().some((c) => c.id === id)) byRun.set(id, [{ id, model_type: "" }]);
    const runIds = [...byRun.keys()];
    const ranked = runIds
      .map((r) => ({ r, s: match(words, nameTokens(r)) }))
      .filter((x) => x.s > 0 || words.length === 0)
      .sort((a, b) => b.s - a.s);
    const flowName = flow ? (v.flows.find((f) => f.id === flow)?.name ?? flow) : null;
    for (const { r, s } of ranked.slice(0, limit)) {
      const cks = [...byRun.get(r)!].sort((a, b) => stepOf(b) - stepOf(a));
      const ck = (steps !== null && cks.find((c) => stepOf(c) === steps)) || cks[0];
      const q = new URLSearchParams({ mode: "check", model: ck.id, ...(flow ? { flow } : {}) });
      out.push({
        mode: "check",
        score: 10 + s,
        href: `/?${q}`,
        label: `Kiểm ${runName(r, runIds)} @ ${stepOf(ck) >= 0 ? fmt(stepOf(ck)) : ck.id}${flowName ? ` · ${flowName}` : ""}`,
      });
    }
    if (out.length === 0)
      out.push({
        mode: "check",
        score: 1,
        href: `/?${new URLSearchParams({ mode: "check", ...(flow ? { flow } : {}) })}`,
        label: flowName ? `Kiểm một model · ${flowName}` : "Kiểm một model",
      });
  }

  // ---- huấn luyện (mới, hoặc tiếp từ checkpoint)
  if (wantsTrain || (!wantsCheck && words.length)) {
    const typeLabel = type === "turbovla" ? "TurboVLA" : type === "smolvla" ? "SmolVLA" : type === "act" ? "ACT" : null;
    if (has("__continue")) {
      const runIds = [...new Set(v.checkpoints.map(runOf))];
      const ranked = runIds
        .map((r) => ({ r, s: match(words, nameTokens(r)) }))
        .filter((x) => x.s > 0)
        .sort((a, b) => b.s - a.s);
      for (const { r, s } of ranked.slice(0, limit)) {
        const cks = v.checkpoints.filter((c) => runOf(c) === r).sort((a, b) => stepOf(b) - stepOf(a));
        const at = steps !== null ? cks.find((c) => stepOf(c) === steps) : undefined;
        const ck = at ?? cks[0];
        const q = new URLSearchParams({ mode: "train", init: ck.id, ...(steps !== null && !at ? { steps: String(steps) } : {}) });
        out.push({
          mode: "train",
          score: 10 + s,
          href: `/?${q}`,
          label: `Train tiếp từ ${runName(r, runIds)} @ ${fmt(stepOf(ck))}${steps !== null && !at ? `, thêm ${fmt(steps)} bước` : ""}`,
        });
      }
    }
    const ranked = v.datasets
      .map((d) => {
        const task = d.task_id ? v.tasks[d.task_id]?.name : null;
        return { d, s: match(words, nameTokens(d.id, task, d.task_id)) };
      })
      .filter((x) => x.s > 0)
      .sort((a, b) => b.s - a.s || (b.d.episodes ?? 0) - (a.d.episodes ?? 0));
    for (const { d, s } of ranked.slice(0, limit)) {
      const q = new URLSearchParams({
        mode: "train",
        dataset: d.id,
        ...(type ? { type } : {}),
        ...(steps !== null ? { steps: String(steps) } : {}),
      });
      const task = d.task_id ? v.tasks[d.task_id]?.name : null;
      out.push({
        mode: "train",
        score: 5 + s,
        href: `/?${q}`,
        label: `Huấn luyện ${typeLabel ?? "model"} trên ${dsName(d.id)}${task ? ` · ${task}` : ""}${steps !== null ? `, ${fmt(steps)} bước` : ""}`,
      });
    }
    if (!out.some((i) => i.mode === "train") && wantsTrain)
      out.push({
        mode: "train",
        score: 1,
        href: `/?${new URLSearchParams({ mode: "train", ...(type ? { type } : {}), ...(steps !== null ? { steps: String(steps) } : {}) })}`,
        label: `Huấn luyện ${typeLabel ?? "một model"}${steps !== null ? `, ${fmt(steps)} bước` : ""}`,
      });
  }

  return out.sort((a, b) => b.score - a.score).slice(0, limit);
}
