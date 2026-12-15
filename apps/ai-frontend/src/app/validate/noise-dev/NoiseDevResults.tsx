import { Button, Notice, Tag } from "@/components/app";
import { type BaselineRes } from "@/components/improve/ImproveDialogs";
import { api, errorMessage, type Schema } from "@/lib/api/client";

import { NoiseDevActions, type Which } from "./NoiseDevActions";
import { NoiseReport } from "./NoiseReport";
import { ShelfLocalCopilot } from "./ShelfLocalCopilot";
import { suiteName } from "@/lib/shelfSuites";

type Result = Schema<"ShelfLocalResult">;

/** Nhãn kết luận suite cho dòng tóm tắt; cùng chữ với `STATE` của ResultsTable (module client, không import sang đây). */
const SUITE_TAG: Record<string, { label: string; tone: "pass" | "warn" | "fail" | "info" | "neutral" }> = {
  strong: { label: "Đạt", tone: "pass" },
  weak: { label: "Không đạt", tone: "fail" },
  needs_more: { label: "Cảnh báo", tone: "warn" },
  incomplete: { label: "Thiếu lượt thử", tone: "info" },
  unsupported: { label: "Chưa chạy", tone: "neutral" },
};

/** Đọc kết quả gộp dev của một checkpoint; lỗi backend trả về chữ để hiện. */
export async function loadNoiseDev(
  version: string,
  model: string,
  thr: number,
): Promise<{ data?: Result; error?: string }> {
  const res = await api
    .GET("/api/shelf-local/results", { params: { query: { version, split: "dev", model_id: model, threshold: thr } } })
    .catch(() => ({ data: undefined, error: { detail: "Không gọi được backend" } }));
  return res.data ? { data: res.data } : { error: errorMessage("error" in res ? res.error : undefined) };
}

/** Kết luận Noise Check (Dev), cùng luật với bằng chứng duyệt: suite Không đạt hoặc dừng sớm → Không đạt. */
export function noiseOutcome(data: Result | undefined): { tone: "pass" | "warn" | "fail"; label: string } | null {
  const used = (data?.suites ?? []).filter((s) => s.n > 0);
  if (!used.length) return null;
  if (used.some((s) => s.state === "weak") || (data?.stopped_suites ?? []).length)
    return { tone: "fail", label: "Không đạt" };
  if (used.some((s) => s.state === "needs_more" || s.state === "incomplete")) return { tone: "warn", label: "Cảnh báo" };
  return { tone: "pass", label: "Đạt" };
}

/**
 * Kết quả gộp Noise Check (Dev) của một checkpoint: dòng tóm tắt, chỉ số, phễu, bảng suite, phần OOD. Dùng ở trang
 * /validate/noise-dev và trong modal của thẻ Pipeline ở trang checkpoint.
 */
export function NoiseDevResults({
  model,
  version,
  thr,
  data,
  error,
  datasetId,
  actions = true,
  initialOpen = null,
  collapsible = false,
  baseline,
}: {
  model: string;
  version: string;
  thr: number;
  data?: Result;
  error?: string;
  datasetId?: string | null;
  /** Nút chạy thêm / so với bản trước / cải thiện ở dòng đầu; tắt khi nơi chứa tự đặt nút (modal Pipeline). */
  actions?: boolean;
  /** Mở sẵn một modal hành động (`?open=improve|regression|extend`). */
  initialOpen?: Which | null;
  /** Chỉ hiện dòng tóm tắt; bấm mới mở báo cáo screening đầy đủ (modal Pipeline). */
  collapsible?: boolean;
  /** So với Behaviour Tree (có / không VLM) nơi chứa đã đọc sẵn; không truyền thì báo cáo tự đọc. */
  baseline?: BaselineRes | null;
}) {
  const used = (data?.suites ?? []).filter((s) => s.n > 0);
  const outcome = noiseOutcome(data);
  const stopped = data?.stopped_suites ?? [];
  if (collapsible && data && used.length) {
    return (
      <details className="group rounded-xl border bg-card">
        <summary className="flex cursor-pointer list-none flex-wrap items-center gap-x-3 gap-y-2 p-4 text-sm [&::-webkit-details-marker]:hidden">
          <span className="text-muted-foreground transition-transform group-open:rotate-90" aria-hidden>
            ▸
          </span>
          {outcome ? <Tag tone={outcome.tone}>{outcome.label}</Tag> : null}
          {data.handover?.n ? (
            <span>
              Bàn giao{" "}
              <strong className="font-mono">
                {data.handover.k}/{data.handover.n}
              </strong>{" "}
              <span className="text-xs text-muted-foreground">
                ({Math.round((data.handover.rate ?? 0) * 100)}%, Wilson {Math.round((data.handover.lo ?? 0) * 100)}–
                {Math.round((data.handover.hi ?? 0) * 100)}%)
              </span>
            </span>
          ) : null}
          <span className="flex flex-wrap items-center gap-1.5">
            {used.map((s) => {
              const st = stopped.find((x) => x.suite === s.suite);
              const tag = st ? { tone: "fail" as const, label: "dừng sớm" } : SUITE_TAG[s.state];
              return (
                <span key={s.suite} className="inline-flex items-center gap-1 rounded-md border px-1.5 py-0.5 text-xs">
                  <span className="font-mono">
                    {suiteName(s.suite)} {s.k}/{s.n}
                  </span>
                  <Tag tone={tag?.tone ?? "neutral"}>{tag?.label ?? s.state}</Tag>
                </span>
              );
            })}
          </span>
          {data.progress?.n ? (
            <span className="text-xs text-muted-foreground">
              {data.progress.steps
                .filter((x) => x.n > 0)
                .map((x) => `${x.label} ${x.k}/${x.n}`)
                .join(" → ")}
            </span>
          ) : null}
          <span className="ml-auto text-xs text-primary group-open:hidden">Xem chi tiết</span>
          <span className="ml-auto hidden text-xs text-primary group-open:inline">Thu gọn</span>
        </summary>
        <div className="border-t p-4">
          <NoiseDevResults {...{ model, version, thr, data, error, datasetId, actions, initialOpen }} />
        </div>
      </details>
    );
  }
  return (
    <div>
      {actions ? (
      <div className="mb-3 flex flex-wrap items-center gap-2 text-sm">
        <span className="min-w-0 font-mono [overflow-wrap:anywhere]">{model}</span>
        <span className="text-muted-foreground">
          · bộ {version} / dev · ngưỡng {Math.round(thr * 100)}%
          {data?.key.train_ranges ? ` · khoảng huấn luyện ${rangeText(data.key.train_ranges)}` : ""}
        </span>
        {outcome ? <Tag tone={outcome.tone}>Noise Check (Dev): {outcome.label}</Tag> : null}
        <span className="ml-auto flex flex-wrap items-center gap-2">
          {actions && data && used.length ? (
            <>
              <NoiseDevActions data={data} version={version} model={model} threshold={thr} initialOpen={initialOpen} />
              {outcome?.tone !== "fail" ? (
                <Button href={`/validate/final-test?version=${version}&model=${encodeURIComponent(model)}&thr=${thr}`}>
                  Final Test…
                </Button>
              ) : null}
            </>
          ) : null}
          {actions ? (
            <ShelfLocalCopilot
              stage="eval"
              model={model}
              version={version}
              threshold={thr}
              datasetId={datasetId ?? null}
              trainRanges={(data?.key.train_ranges as Record<string, number[]> | undefined) ?? null}
            />
          ) : null}
        </span>
      </div>
      ) : null}
      {!data ? (
        <Notice tone="error">{error ?? "Không đọc được kết quả"}</Notice>
      ) : used.length === 0 ? (
        <Notice>Checkpoint này chưa có lượt screening trên {version}.</Notice>
      ) : (
        <NoiseReport data={data} version={version} model={model} thr={thr} outcome={outcome} baseline={baseline} />
      )}
    </div>
  );
}

function rangeText(r: unknown): string {
  const ranges = r as Record<string, number[]>;
  const vals = Object.values(ranges).map((v) => `${v[0]}–${v[1]}`);
  return vals.every((v) => v === vals[0]) ? vals[0] : vals.join(" / ");
}
