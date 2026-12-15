import type { Schema } from "@/lib/api/client";

type Record = Schema<"ImportRecord">;

/** Nguồn của một thứ nhập từ Hugging Face (spec 011): kho @ 7 ký tự đầu commit, rê chuột thấy đủ commit và cảnh báo lúc nhập. */
export function HfSource({ record }: { record: Record | undefined }) {
  if (!record) return null;
  const warn = (record.checks ?? []).filter((c) => c.result === "warn").map((c) => c.detail);
  return (
    <span
      className="mt-0.5 flex max-w-full min-w-0 items-center gap-1 font-mono text-xs text-muted-foreground"
      title={[`${record.repo}@${record.commit}`, ...warn].join("\n")}
    >
      <span aria-hidden className="shrink-0">🤗</span>
      <span className="truncate">{record.repo}</span>
      <span className="shrink-0">@{record.commit.slice(0, 7)}</span>
      {warn.length ? <span className="shrink-0 font-sans text-warning">· {warn.length} cảnh báo</span> : null}
    </span>
  );
}

/** Bản ghi nhập theo id trong app (robot id, dataset id, `<version>/<split>` của kịch bản). */
export function importsById(records: Record[] | undefined): Map<string, Record> {
  return new Map((records ?? []).map((r) => [r.local_id, r]));
}
