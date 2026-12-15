import { api, type Schema } from "@/lib/api/client";

/** Dòng model của một lượt huấn luyện (ADR-016): để bộ chọn checkpoint gom theo dòng và vẽ cây "Lần N". */
export type RunLineageInfo = {
  lineage_id: string;
  lineage_name: string;
  /** Thứ tự run trong dòng (theo `run_ids` của backend), 1 = run gốc. */
  run_no: number;
  /** Checkpoint mà run này train tiếp từ đó; null = run gốc (hoặc dòng chỉ một run, không cần gọi chi tiết). */
  parent_model_id: string | null;
};

/** run_id → dòng model của nó. */
export type RunLineage = Record<string, RunLineageInfo>;

/**
 * Từ danh sách dòng model (`GET /api/lineages`): gắn dòng và "Lần N" cho mọi run; checkpoint cha lấy từ chi tiết
 * (`GET /api/lineage`), chỉ gọi cho dòng có nhiều lần train.
 */
export async function runLineageFrom(lineages: Schema<"LineageSummary">[] | undefined): Promise<RunLineage> {
  const out: RunLineage = {};
  for (const l of lineages ?? []) {
    (l.run_ids ?? []).forEach((rid, i) => {
      out[rid] = { lineage_id: l.id, lineage_name: l.name || l.id, run_no: i + 1, parent_model_id: null };
    });
  }
  const multi = (lineages ?? []).filter((l) => (l.run_ids ?? []).length > 1);
  const details = await Promise.all(
    multi.map((l) => api.GET("/api/lineage", { params: { query: { id: l.id } } }).catch(() => ({ data: undefined }))),
  );
  for (const d of details) {
    for (const r of d.data?.runs ?? []) {
      if (r.run_id && out[r.run_id]) out[r.run_id].parent_model_id = r.parent_model_id ?? null;
    }
  }
  return out;
}

/** Như `runLineageFrom` nhưng tự đọc danh sách dòng model; lỗi mạng thì trả rỗng (bộ chọn gom theo lượt như cũ). */
export async function loadRunLineage(): Promise<RunLineage> {
  const res = await api.GET("/api/lineages").catch(() => ({ data: undefined }));
  return runLineageFrom(res.data);
}

/** Run của một checkpoint: `run_id` của backend, không có thì phần trước bước trong id. */
export function runIdOf(m: { id: string; run_id?: string | null }): string {
  return m.run_id ?? m.id.split("/").slice(0, -1).join("/");
}
