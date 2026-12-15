import Link from "next/link";
import { notFound } from "next/navigation";

import { Notice, PageHeader, Tag } from "@/components/app";
import { EpisodeBrowser } from "@/components/EpisodeBrowser";
import { Section } from "@/components/EvidenceSection";
import { OwnerPanel } from "@/components/OwnerPanel";
import { seedRange, SPLIT_USE, SplitTag } from "@/components/SplitTag";
import { api, errorMessage } from "@/lib/api/client";
import { formatBytes, formatInt, formatNumber, statusLabel } from "@/lib/format";

import { type DatasetCoverage, DatasetCoverageSection } from "./DatasetCoverageSection";
import { DatasetPromptsSection } from "./DatasetPromptsSection";

/**
 * Trang một dataset. Trạng thái + kiểm tra dữ liệu lên ngay dưới tiêu đề; thông số chia hai nhóm (dùng để làm
 * gì / kích thước); run đã dùng dataset là danh sách có link; thống kê chuẩn hóa và tên đặc trưng (JSON kỹ thuật) gập lại.
 */
export const dynamic = "force-dynamic";

const offline = { detail: "Không kết nối được backend: kiểm tra BACKEND_URL và backend đang chạy" };

function asRecord(value: unknown): Record<string, unknown> | null {
  return value && typeof value === "object" && !Array.isArray(value) ? (value as Record<string, unknown>) : null;
}

function describeNames(value: unknown): string {
  if (Array.isArray(value)) return value.join(", ");
  const record = asRecord(value);
  if (record) {
    return Object.entries(record)
      .map(([k, v]) => `${k}: ${Array.isArray(v) ? v.join(", ") : String(v)}`)
      .join(" · ");
  }
  return value == null ? "—" : String(value);
}

export default async function DatasetDetailPage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  const datasetId = decodeURIComponent(id);
  const res = await api
    .GET("/api/datasets/{dataset_id}", { params: { path: { dataset_id: datasetId } } })
    .catch(() => ({ data: undefined, error: offline, response: undefined }));
  if (res.response?.status === 404) notFound();

  const crumbs = [{ label: "Bộ dữ liệu", href: "/datasets" }, { label: datasetId }];
  if (res.error || !res.data) {
    return (
      <section>
        <PageHeader title={datasetId} crumbs={crumbs} />
        <Notice tone="error">{errorMessage(res.error)}</Notice>
      </section>
    );
  }
  const d = res.data;
  const stats = asRecord(d.stats);
  const features = asRecord(d.feature_names);
  const runs = d.trained_runs ?? [];
  const seeds = seedRange(d.seed_first, d.seed_last);

  return (
    <section>
      <PageHeader title={d.id} subtitle={d.note ?? undefined} crumbs={crumbs} />
      <div className="-mt-3 mb-5 flex flex-wrap items-center gap-x-4 gap-y-2 text-sm text-muted-foreground">
        <span className="flex items-center gap-1.5">
          Kiểm tra dữ liệu
          {d.data_check ? (
            <Tag tone={d.data_check.status === "pass" ? "pass" : "fail"}>{d.data_check.label}</Tag>
          ) : (
            <Tag tone="neutral">Chưa kiểm</Tag>
          )}
        </span>
        <span className="flex items-center gap-1.5">
          Split <SplitTag split={d.split} />
        </span>
        {d.base ? (
          <span className="flex items-center gap-1.5">
            Clone của
            <Link className="mono" href={`/datasets/${encodeURIComponent(d.base)}`}>
              {d.base}
            </Link>
          </span>
        ) : null}
        {d.status && d.status !== "ok" ? (
          <span className="flex items-center gap-1.5">
            Trạng thái <Tag tone="neutral">{statusLabel(d.status)}</Tag>
          </span>
        ) : null}
      </div>
      <OwnerPanel kind="dataset" id={d.id} />

      {d.data_check?.status === "fail" ? (
        <Notice tone="error">
          Kiểm tra dữ liệu không đạt: {d.data_check.reason}. Job huấn luyện trên dataset này bị từ chối, và kiểm tra tĩnh
          chặn model đã huấn luyện trên nó. Bước nên làm: {d.data_check.next_step}.
        </Notice>
      ) : null}
      {d.status === "superseded" || d.status === "deprecated" ? (
        <Notice tone="warn">
          Dataset ở trạng thái {statusLabel(d.status)}: kiểm tra tĩnh cảnh báo model huấn luyện trên bản này. Dùng bản mới hơn
          khi huấn luyện lại.
        </Notice>
      ) : null}

      <Section id="episodes" title="Xem video từng episode" meta="Chọn episode để xem video các camera, state và action theo thời gian.">
        <EpisodeBrowser key={d.id} datasetId={d.id} />
      </Section>

      {d.features?.length ? (
        <div className="mb-5 overflow-x-auto rounded-xl border bg-card p-5">
          <h2 className="mb-3 font-medium">Dữ liệu trong bộ</h2>
          <table className="w-full text-left text-sm">
            <thead>
              <tr className="text-muted-foreground">
                {["Feature", "Loại", "Shape", "Nguồn", "Sensor gốc"].map((title) => (
                  <th className="p-2 font-medium" key={title}>{title}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {d.features.map((feature) => (
                <tr className="border-t align-top" key={feature.key}>
                  <td className="mono p-2">{feature.key}</td>
                  <td className="p-2">{feature.kind}</td>
                  <td className="whitespace-nowrap p-2">{feature.shape.join(" × ")}</td>
                  <td className="p-2">
                    {feature.generator
                      ? `Sinh từ ${feature.derived_from?.join(", ")} bằng ${feature.generator}`
                      : feature.sensors?.join(", ") || "Chưa rõ nguồn"}
                  </td>
                  <td className="p-2">{feature.root_sensors.join(", ") || "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : null}

      <div className="grid gap-4 lg:grid-cols-2">
        <dl className="grid content-start gap-3 rounded-xl border bg-card p-5 text-sm shadow-xs">
          <Fact label="Robot">
            {d.robot_id ? (
              <Link className="mono" href={`/robots/${encodeURIComponent(d.robot_id)}`}>
                {d.robot_id}
              </Link>
            ) : (
              "—"
            )}
            <span className="text-muted-foreground"> · {d.robot_type ?? "—"}</span>
          </Fact>
          <Fact label="Tác vụ">
            <span className="mono">{d.task_id ?? "—"}</span>
            {d.n_tasks != null ? <span className="text-muted-foreground"> · {d.n_tasks} mô tả tác vụ</span> : null}
          </Fact>
          <Fact label="Dùng cho">
            {d.split
              ? `${SPLIT_USE[d.split]}${seeds ? ` · ${seeds}` : ""}${d.randomize ? " · có domain randomization" : ""}`
              : "Không ghi split (sinh bằng script tay hoặc bản cũ)"}
          </Fact>
        </dl>
        <dl className="grid content-start gap-3 rounded-xl border bg-card p-5 text-sm shadow-xs">
          <Fact label="Episode · frame · FPS">
            <span className="tabular-nums">
              {formatInt(d.episodes)} · {formatInt(d.frames)} · {d.fps ?? "—"}
            </span>
          </Fact>
          <Fact label="State / action · camera">
            <span className="mono">
              {d.state_dim ?? "?"}/{d.action_dim ?? "?"} · {d.cameras?.join(", ") || "—"}
            </span>
          </Fact>
          <Fact label={d.base ? "Dung lượng riêng (meta) · file video của bộ gốc" : "Dung lượng · file video"}>
            <span className="tabular-nums">
              {formatBytes(d.size_bytes)} · {formatInt(d.video_files)} file
            </span>
          </Fact>
          <Fact label="Đường dẫn">
            <span className="mono break-all">{d.path ?? "—"}</span>
          </Fact>
        </dl>
      </div>

      <Section id="prompts" title="Câu prompt">
        <DatasetPromptsSection datasetId={d.id} />
      </Section>

      <Section id="runs" title="Run đã dùng dataset này">
        {runs.length === 0 ? (
          <p className="text-sm text-muted-foreground">Chưa có run nào huấn luyện trên dataset này.</p>
        ) : (
          <ul className="divide-y rounded-xl border bg-card shadow-xs">
            {runs.map((r) => (
              <li key={r.id} className="flex flex-wrap items-baseline justify-between gap-x-6 gap-y-1 px-4 py-3 text-sm">
                <span>
                  <Link className="mono font-medium" href={`/training/${encodeURIComponent(r.id)}`}>
                    {r.id}
                  </Link>
                  <span className="text-muted-foreground"> · {r.model_type ?? "—"}</span>
                </span>
                <span className="text-muted-foreground tabular-nums">
                  {formatInt(r.steps)} bước · loss cuối {formatNumber(r.final_loss, 3)}
                </span>
              </li>
            ))}
          </ul>
        )}
      </Section>

      {(d as { coverage?: DatasetCoverage | null }).coverage ? (
        <Section id="coverage" title="Phân tích dữ liệu (Data-centric)">
          <DatasetCoverageSection coverage={(d as { coverage?: DatasetCoverage | null }).coverage!} />
        </Section>
      ) : null}

      <Section id="tech" title="Chi tiết kỹ thuật">
        <details className="group rounded-xl border bg-card shadow-xs">
          <summary className="cursor-pointer list-none px-4 py-2.5 text-sm font-medium text-muted-foreground select-none hover:text-foreground">
            <span className="mr-1.5 inline-block transition-transform group-open:rotate-90">›</span>
            Thống kê chuẩn hóa ({stats ? Object.keys(stats).length : 0} đặc trưng)
          </summary>
          {!stats ? (
            <p className="border-t px-4 py-3 text-sm text-muted-foreground">Không có meta/stats.json.</p>
          ) : (
            <div className="overflow-x-auto border-t">
              <table className="table">
                <tbody>
                  {Object.entries(stats).map(([name, value]) => (
                    <tr key={name}>
                      <td className="mono">{name}</td>
                      <td className="mono text-muted-foreground">
                        {Object.keys(asRecord(value) ?? {}).join(", ") || "—"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </details>
        <details className="group mt-3 rounded-xl border bg-card shadow-xs">
          <summary className="cursor-pointer list-none px-4 py-2.5 text-sm font-medium text-muted-foreground select-none hover:text-foreground">
            <span className="mr-1.5 inline-block transition-transform group-open:rotate-90">›</span>
            Tên đặc trưng ({features ? Object.keys(features).length : 0})
          </summary>
          {!features ? (
            <p className="border-t px-4 py-3 text-sm text-muted-foreground">Chỉ mục không có tên đặc trưng của dataset này.</p>
          ) : (
            <div className="overflow-x-auto border-t">
              <table className="table">
                <tbody>
                  {Object.entries(features).map(([name, value]) => (
                    <tr key={name}>
                      <td className="mono">{name}</td>
                      <td className="wrap mono text-muted-foreground">{describeNames(value)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </details>
      </Section>
    </section>
  );
}

function Fact({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="grid gap-0.5">
      <dt className="text-xs text-muted-foreground">{label}</dt>
      <dd className="m-0 min-w-0 text-pretty">{children}</dd>
    </div>
  );
}
