import Link from "next/link";

import type { Schema } from "@/lib/api/client";
import { modelHref } from "@/lib/format";

type EvalRun = Schema<"EvalRun">;

export type TaskResult = { id: string; name: string; best: EvalRun };

/** Điểm để chọn lượt tốt nhất: cận dưới khoảng tin cậy (lượt ít lần thử không thắng chỉ vì may), không có thì tỉ lệ. */
function score(e: EvalRun): number {
  return e.lo ?? e.rate ?? (e.n ? (e.k ?? 0) / e.n : 0);
}

/** Gom lượt đánh giá theo tác vụ, giữ lượt tốt nhất của mỗi tác vụ; tác vụ chưa có lượt nào thì bỏ ra. */
export function bestByTask(tasks: { id: string; name: string }[], evals: EvalRun[]): TaskResult[] {
  return tasks.flatMap((t) => {
    const runs = evals.filter((e) => e.task_id === t.id && e.n);
    const best = runs.reduce<EvalRun | null>((a, e) => (a === null || score(e) > score(a) ? e : a), null);
    return best ? [{ id: t.id, name: t.name, best }] : [];
  });
}

/**
 * Kết quả theo bài thử ở màn đầu: chỉ checkpoint của người xem hoặc nhóm của họ. Mỗi tác vụ có lượt đánh giá một mục,
 * checkpoint có lượt tốt nhất (số lần đạt / số lần thử), kèm bộ thử vì các bộ thử khó dễ khác nhau.
 */
export function TaskResults({ rows, order = 0 }: { rows: TaskResult[]; order?: number }) {
  return (
    <section className="home-rise rounded-2xl border bg-card p-5" style={{ "--i": order } as React.CSSProperties}>
      <h2 className="m-0 text-base font-semibold">Kết quả theo bài thử</h2>
      {rows.length === 0 ? (
        <div className="mt-3 grid justify-items-center gap-2 py-2 text-center">
          {/* eslint-disable-next-line @next/next/no-img-element -- ảnh minh hoạ SVG tĩnh */}
          <img src="/images/error-dropped-box.svg" alt="" width={160} height={120} className="h-auto w-40" />
          <p className="m-0 text-sm text-muted-foreground">Chưa có kết quả đánh giá.</p>
          <Link href="/validate" className="text-sm font-medium">
            Chạy đánh giá
          </Link>
        </div>
      ) : (
      <ul className="m-0 mt-3 grid list-none gap-4 p-0">
        {rows.map((r, i) => (
          <li key={r.id} className={i ? "grid gap-2 border-t pt-4" : "grid gap-2"}>
            <b className="text-sm font-medium">{r.name}</b>
            <div>
              <div className="flex items-baseline justify-between gap-4">
                <span className="text-sm">Checkpoint tốt nhất</span>
                <span className="shrink-0 font-mono text-base font-semibold tabular-nums">
                  {`${r.best.k ?? 0}/${r.best.n}`}
                </span>
              </div>
              <div className="mt-1.5 h-1.5 overflow-hidden rounded-full bg-muted" aria-hidden>
                <div
                  className="home-bar h-full rounded-full bg-primary"
                  style={
                    { width: `${((r.best.k ?? 0) / (r.best.n || 1)) * 100}%`, "--i": i } as React.CSSProperties
                  }
                />
              </div>
              <p className="m-0 mt-1.5 truncate text-xs text-muted-foreground">
                {r.best.model_id ? (
                  <Link href={modelHref(r.best.model_id)} className="font-mono">
                    {r.best.model_id}
                  </Link>
                ) : null}
                {r.best.split ? ` · bộ thử ${r.best.split}` : null}
              </p>
            </div>
          </li>
        ))}
      </ul>
      )}
    </section>
  );
}
