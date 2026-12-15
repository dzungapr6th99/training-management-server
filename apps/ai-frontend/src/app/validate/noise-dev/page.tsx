import Link from "next/link";

import { FlowSteps, Notice, PageHeader, Tag } from "@/components/app";
import { api } from "@/lib/api/client";

import { loadNoiseDev, NoiseDevResults } from "./NoiseDevResults";
import { RunFormDialog } from "./RunFormDialog";

/**
 * Bước 2 của pipeline cho tác vụ "Lấy hàng từ kệ, telemetry lỗi" (spec 008): Noise Check (Dev) = screening trên kho kịch
 * bản dev cố định (lọc theo khoảng huấn luyện của checkpoint), gợi ý suite cần thêm, chạy thêm và gộp Σk/Σn + Wilson.
 * "Không đạt" (còn suite Không đạt) thì Final Test bị chặn, như pipeline chung. Mọi số do backend tính.
 */
export const dynamic = "force-dynamic";

const str = (v: string | string[] | undefined) => (typeof v === "string" ? v : undefined);
/** `?open=` mở sẵn modal hành động (thay các trang /improve, /compare/regression đã bỏ). */
const OPENABLE = ["improve", "regression", "extend"] as const;

export default async function NoiseDevPage({
  searchParams,
}: {
  searchParams: Promise<Record<string, string | string[] | undefined>>;
}) {
  const sp = await searchParams;
  const model = str(sp.model) || undefined;
  const thr = Number(str(sp.thr)) || 0.8;
  const [benches, models, runs] = await Promise.all([
    api.GET("/api/shelf-local/benchmarks").catch(() => ({ data: undefined })),
    api.GET("/api/models").catch(() => ({ data: undefined })),
    api.GET("/api/shelf-local/runs", { params: { query: { split: "dev" } } }).catch(() => ({ data: undefined })),
  ]);
  const dev = (benches.data ?? []).filter((b) => b.split === "dev" && !b.illustrative);
  const version = str(sp.version) ?? dev.at(-1)?.version ?? "v1";
  const candidates = (models.data ?? [])
    .filter((m) => m.robot_id === "franka_fr3" && m.path)
    .map((m) => ({ id: m.id, label: `${m.id}${m.model_type ? ` · ${m.model_type}` : ""}` }));
  const res = model ? await loadNoiseDev(version, model, thr) : undefined;
  const myRuns = (runs.data ?? []).filter((r) => !model || r.model_id === model);

  return (
    <section>
      <FlowSteps current="/validate" />
      <PageHeader
        title="Noise Check (Dev) · lấy hàng từ kệ và bàn giao cho bộ điều khiển"
        subtitle="Screening trên kịch bản dev (mặc định 20 trial mỗi suite, lọc theo khoảng huấn luyện), chạy thêm cho suite cần chứng minh, gộp Σk/Σn rồi tính Wilson trên tổng."
        crumbs={[{ label: "Đánh giá", href: "/validate" }, { label: "Noise Check (Dev)" }]}
        actions={
          <RunFormDialog
            key={[model, version, str(sp.suites), str(sp.trials), str(sp.thr)].join(":")}
            benchmarks={dev.map((b) => ({
              version: b.version,
              suites: Object.entries(b.feasible_by_suite ?? {}).map(([s, n]) => ({ suite: s, feasible: n })),
            }))}
            candidates={candidates}
            initialModel={model}
            initialVersion={version}
            initialSuites={str(sp.suites)?.split(",")}
            initialTrials={Number(str(sp.trials))}
            initialThreshold={thr}
          />
        }
      />
      {benches.data === undefined ? (
        <Notice tone="error">
          Không đọc được kịch bản của tác vụ từ backend.
        </Notice>
      ) : null}

      {model ? (
        <div className="mb-6">
          <NoiseDevResults
            model={model}
            version={version}
            thr={thr}
            data={res?.data}
            error={res?.error}
            datasetId={(models.data ?? []).find((m) => m.id === model)?.dataset_id ?? null}
            initialOpen={OPENABLE.find((o) => o === str(sp.open)) ?? null}
          />
        </div>
      ) : (
        <Notice>Chọn một lượt bên dưới để xem kết quả, hoặc bấm “Chạy screening” để chạy lượt mới.</Notice>
      )}

      <h2 className="mt-8 mb-2 text-base font-semibold">Các lượt đã chạy</h2>
      {myRuns.length === 0 ? (
        <p className="text-sm text-muted-foreground">Chưa có lượt nào.</p>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full min-w-[640px] text-sm">
            <thead>
              <tr className="border-b text-left text-muted-foreground">
                <th className="py-2 pr-3 font-medium">Lượt</th>
                <th className="py-2 pr-3 font-medium">Checkpoint</th>
                <th className="py-2 pr-3 font-medium">Suite × trial</th>
                <th className="py-2 pr-3 font-medium">k / n</th>
                <th className="py-2 pr-3 font-medium">Trạng thái</th>
              </tr>
            </thead>
            <tbody>
              {myRuns.map((r) => (
                <tr key={r.run_id} className="border-b last:border-0">
                  <td className="py-2 pr-3">
                    <Link
                      href={`/validate/noise-dev?version=${r.version}&model=${r.model_id ?? ""}&thr=${r.threshold}`}
                      className="font-mono text-xs"
                    >
                      {r.run_id}
                    </Link>
                    {r.job_id ? (
                      <Link href={`/jobs/${r.job_id}`} className="ml-2 text-xs text-muted-foreground">
                        job #{r.job_id}
                      </Link>
                    ) : null}
                  </td>
                  <td className="py-2 pr-3">{r.label}</td>
                  <td className="py-2 pr-3 font-mono text-xs">
                    {Object.entries(r.suites).map(([s, m]) => (
                      <span key={s} className={`mr-2 ${r.short?.[s] !== undefined ? "text-danger" : ""}`}>
                        {s}×{m}
                        {r.short?.[s] !== undefined ? `/${r.requested?.[s]}` : ""}
                      </span>
                    ))}
                    {Object.keys(r.out_suites ?? {}).length ? (
                      <span className="text-muted-foreground">
                        · OOD{" "}
                        {Object.entries(r.out_suites ?? {})
                          .map(([s, m]) => `${s}×${m}`)
                          .join(" ")}
                      </span>
                    ) : null}
                  </td>
                  <td className="py-2 pr-3 font-mono text-xs">{r.summary ? `${r.summary.k}/${r.summary.n}` : "—"}</td>
                  <td className="py-2 pr-3">
                    <Tag tone={r.status === "done" ? "pass" : r.status === "failed" ? "fail" : "info"}>
                      {r.status === "done" ? "xong" : r.status === "failed" ? "lỗi" : "đang chạy"}
                    </Tag>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
