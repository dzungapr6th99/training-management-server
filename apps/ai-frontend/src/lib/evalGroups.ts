/**
 * Gộp các lượt đánh giá trong sim theo (tác vụ, level) để train và unseen nằm cùng một dòng, thấy ngay mức
 * tụt khi gặp vật / cảnh mới. Mỗi split giữ lượt mới nhất.
 */
type EvalLike = { task_id?: string | null; level?: number | null; split?: string | null; started?: string | null };

export type SplitGroup<T> = { key: string; task: string | null; level: number | null; train?: T; unseen?: T; other: T[] };

export function groupBySplit<T extends EvalLike>(rows: T[]): SplitGroup<T>[] {
  const groups = new Map<string, { task: string | null; level: number | null; bySplit: Map<string, T> }>();
  for (const r of [...rows].sort((a, b) => (b.started ?? "").localeCompare(a.started ?? ""))) {
    const key = `${r.task_id ?? ""}|${r.level ?? ""}`;
    const g = groups.get(key) ?? { task: r.task_id ?? null, level: r.level ?? null, bySplit: new Map<string, T>() };
    const split = r.split ?? "—";
    if (!g.bySplit.has(split)) g.bySplit.set(split, r);
    groups.set(key, g);
  }
  return [...groups.entries()].map(([key, g]) => {
    const splits = [...g.bySplit.keys()];
    const unseenKey = splits.find((s) => s.toLowerCase().startsWith("unseen"));
    return {
      key,
      task: g.task,
      level: g.level,
      train: g.bySplit.get("train"),
      unseen: unseenKey ? g.bySplit.get(unseenKey) : undefined,
      other: splits.filter((s) => s !== "train" && s !== unseenKey).map((s) => g.bySplit.get(s)!),
    };
  });
}
