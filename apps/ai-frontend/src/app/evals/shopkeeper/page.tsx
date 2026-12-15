import { Notice, PageHeader } from "@/components/app";
import { api, errorMessage } from "@/lib/api/client";

import { BenchRunForm } from "./BenchRunForm";
import { BenchRuns } from "./BenchRuns";
import { BundleRunForm } from "./BundleRunForm";
import { RunForm } from "./RunForm";

export const dynamic = "force-dynamic";

const pct = (value: number) => `${(value * 100).toFixed(1)}%`;
const reasonLabels: Record<string, string> = {
  no_expert_plan: "Expert không lập được phương án",
  transport_error: "Lỗi kết nối hoặc đầu ra policy",
  invalid_sim_state: "Trạng thái mô phỏng không hợp lệ",
  wrong_item_on_counter: "Giao kèm món sai",
  target_not_delivered: "Món đích chưa lên quầy",
  target_tilt: "Món đích nghiêng quá mức",
  neighbor_displaced: "Món bên cạnh xê dịch quá mức",
  expert_first_failed: "Expert không đặt được món đầu (case hai món)",
};

export default async function ShopkeeperEvalPage() {
  const [runs, models, inputs, bench] = await Promise.all([
    api.GET("/api/shopkeeper/fr2").catch(() => ({ data: undefined, error: { detail: "Không kết nối được Training Server." } })),
    api.GET("/api/models").catch(() => ({ data: undefined, error: { detail: "Không kết nối được Training Server." } })),
    api.GET("/api/shopkeeper/fr2-inputs").catch(() => ({ data: undefined, error: { detail: "Không kết nối được Training Server." } })),
    api.GET("/api/shopkeeper/bench-runs").catch(() => ({ data: undefined, error: { detail: "Không kết nối được Training Server." } })),
  ]);
  const compatible = (models.data ?? []).filter((m) =>
    !!m.path && m.state_dim === 46 && m.action_dim === 46 && m.model_type !== "groot");

  return (
    <section className="grid gap-4">
      <PageHeader
        title="FR2 · Shopkeeper U8"
        subtitle="Đánh giá giao đúng món lên quầy trước, độ nghiêng tối đa 20° và món bên cạnh xê dịch tối đa 2 cm."
        crumbs={[{ label: "Lượt đánh giá", href: "/evals" }, { label: "Shopkeeper U8" }]}
      />
      {models.error ? <Notice tone="error">{errorMessage(models.error)}</Notice> : <RunForm models={compatible} />}
      {inputs.error ? <Notice tone="error">{errorMessage(inputs.error)}</Notice>
        : inputs.data && <><BenchRunForm inputs={inputs.data} /><BundleRunForm inputs={inputs.data} /></>}
      {bench.error && <Notice tone="error">{errorMessage(bench.error)}</Notice>}
      {bench.data && <BenchRuns runs={bench.data} />}
      {runs.error && <Notice tone="error">{errorMessage(runs.error)}</Notice>}
      {!runs.error && !runs.data?.length && <Notice>Chưa có lượt Shopkeeper U8.</Notice>}
      {runs.data?.map((run) => (
        <article key={run.name} className="rounded border p-4">
          <h2 className="break-all font-semibold">{run.name}</h2>
          <p className="text-sm text-muted-foreground">
            {run.source === "local" ? "FR2 cục bộ" : "Log Jetson cũ · tiêu chí của runner tại thời điểm chạy"} ·{" "}
            {run.success}/{run.valid} đạt · {run.invalid} không hợp lệ / {run.attempted} seed
            {run.malformed > 0 && ` · ${run.malformed} dòng lỗi`}
            {run.wilson95 && ` · Wilson 95% ${pct(run.wilson95[0])}–${pct(run.wilson95[1])}`}
          </p>
          <table className="mt-3 w-full text-left text-sm">
            <thead><tr><th>SKU</th><th>Bên quầy</th><th>Kiểu gắp</th><th>Đạt / hợp lệ</th><th>Seed</th></tr></thead>
            <tbody>
              {run.groups.map((g) => (
                <tr key={JSON.stringify([g.sku, g.side, g.grasp])} className="border-t">
                  <td>{g.sku}</td><td>{g.side}</td><td>{g.grasp}</td>
                  <td>{g.success}/{g.valid}</td><td>{g.attempted}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {Object.keys(run.reasons).length > 0 && (
            <ul className="mt-3 list-inside list-disc text-sm text-muted-foreground">
              {Object.entries(run.reasons).map(([reason, count]) => (
                <li key={reason}>{reasonLabels[reason] ?? reason} ({count})</li>
              ))}
            </ul>
          )}
        </article>
      ))}
    </section>
  );
}
