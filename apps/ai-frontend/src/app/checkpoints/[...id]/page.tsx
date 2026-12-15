import Link from "next/link";
import { notFound } from "next/navigation";

import { Notice, PageHeader, Tag, type TagTone } from "@/components/app";
import { CollapsibleCard } from "@/components/CollapsibleCard";
import { OwnerPanel } from "@/components/OwnerPanel";
import { TrainingCharts } from "@/components/TrainingCharts";
import { api, errorMessage } from "@/lib/api/client";
import { formatBytes, formatInt, formatNumber, lineageHref, statusLabel } from "@/lib/format";
import { PIPELINE_SEGMENT } from "@/lib/review";
import { offeredRobots } from "@/lib/trainOptions";

import { type ActiveJobRef, PipelineListAndModal, type PipelineRow } from "../../validate/PipelineListAndModal";
import { PipelineCard } from "./PipelineCard";
import { PipelineView } from "./PipelineView";

/**
 * Trang một checkpoint: hiển thị giao diện Pipeline đánh giá 5 bước giống modal trong /validate
 * (Static → Noise Dev → Jetson → Final Test → Duyệt) và kết quả huấn luyện, hai thẻ thu gọn được; thông số kỹ thuật
 * ở bên dưới.
 */
export const dynamic = "force-dynamic";

const ARCH: Record<string, string> = {
  act: "ACT",
  smolvla: "SmolVLA",
  turbovla: "TurboVLA",
  pi0: "π0",
  pi05: "π0.5",
  groot: "GR00T",
  diffusion: "Diffusion Policy",
};

type InfoRow = { label: string; value: React.ReactNode; wide?: boolean };

/** Bảng thông tin cơ bản của checkpoint: mỗi hàng một thông tin; hai cột trên màn rộng, hàng `wide` trải hết chiều ngang.
 * Nằm trong CollapsibleCard nên không có viền ngoài riêng. */
function ModelInfoTable({ rows }: { rows: InfoRow[] }) {
  return (
    <dl className="-mx-5 -my-4 grid text-sm lg:grid-cols-2 [&>div:last-child]:border-b-0">
      {rows.map((r) => (
        <div
          key={r.label}
          className={`grid grid-cols-[minmax(9rem,12rem)_minmax(0,1fr)] gap-3 border-b px-4 py-2 ${r.wide ? "lg:col-span-2" : ""}`}
        >
          <dt className="text-muted-foreground">{r.label}</dt>
          <dd className="m-0 min-w-0">{r.value}</dd>
        </div>
      ))}
    </dl>
  );
}

const offline = { detail: "Không kết nối được backend: kiểm tra BACKEND_URL và backend đang chạy" };

export default async function CheckpointPage({ params }: { params: Promise<{ id: string[] }> }) {
  const { id } = await params;
  // Id model có dấu `/` nên route là catch-all; đoạn cuối "pipeline" là trang con Pipeline (wireframe T7).
  if (id.length > 1 && id[id.length - 1] === PIPELINE_SEGMENT) {
    return <PipelineView modelId={id.slice(0, -1).map(decodeURIComponent).join("/")} />;
  }
  const modelId = id.map(decodeURIComponent).join("/");
  const threshold = 80;
  const [detail, line, lines, evRes, evalRes, revRes, statusRes, modelsRes, robotsRes, tasksRes, datasetsRes, estimatesRes, deviceRes] =
    await Promise.all([
    api
      .GET("/api/model-detail", { params: { query: { id: modelId } } })
      .catch(() => ({ data: undefined, error: offline, response: undefined })),
    api.GET("/api/lineage-of", { params: { query: { model_id: modelId } } }).catch(() => ({ data: undefined })),
    api.GET("/api/lineages").catch(() => ({ data: undefined })),
    api
      .GET("/api/reviews/evidence", { params: { query: { model_id: modelId, threshold } } })
      .catch(() => ({ data: undefined })),
    api
      .GET("/api/shelf/evals", { params: { query: { model_id: modelId, threshold } } })
      .catch(() => ({ data: undefined })),
    api.GET("/api/reviews").catch(() => ({ data: undefined })),
    api.GET("/api/shelf/status").catch(() => ({ data: undefined })),
    api.GET("/api/models").catch(() => ({ data: undefined })),
    // Form "Bắt đầu đánh giá" của thẻ Pipeline (khi checkpoint chưa đánh giá)
    api.GET("/api/robots", {}).catch(() => ({ data: undefined })),
    api.GET("/api/tasks", {}).catch(() => ({ data: undefined })),
    api.GET("/api/datasets", { params: { query: { include_old: false } } }).catch(() => ({ data: undefined })),
    api.GET("/api/estimates", {}).catch(() => ({ data: undefined })),
    api.GET("/api/device", {}).catch(() => ({ data: undefined })),
  ]);
  if (detail.response?.status === 404) notFound();

  const crumbs = [
    { label: "Model", href: "/models" },
    ...(line.data
      ? [{ label: (lines.data ?? []).find((x) => x.id === line.data)?.name ?? line.data, href: lineageHref(line.data) }]
      : []),
    { label: modelId },
  ];
  if (detail.error || !detail.data) {
    return (
      <section>
        <PageHeader title={modelId} crumbs={crumbs} />
        <Notice tone="error">{errorMessage(detail.error)}</Notice>
      </section>
    );
  }
  const { model, run } = detail.data;
  const ckptStep = model.checkpoint && /^\d+$/.test(model.checkpoint) ? Number(model.checkpoint) : undefined;
  const metrics = model.run_id
    ? await api
        .GET("/api/runs/{run_id}/metrics", {
          params: { path: { run_id: model.run_id }, query: { checkpoint: ckptStep } },
        })
        .catch(() => ({ data: undefined, error: offline }))
    : null;

  const ev = evRes.data;
  const list = evalRes.data ?? [];
  const bench = ev?.benchmark ?? list.filter((s) => s.split === "dev").at(-1)?.benchmark;
  const isShelf = ev?.task_id === "franka_shelf_pick" || (!ev?.task_id && model.dataset_id?.startsWith("franka_shelf"));
  const devSummary = isShelf ? list.find((s) => s.split === "dev" && s.benchmark === bench) : undefined;
  const testSummary = isShelf ? list.find((s) => s.split === "test" && s.benchmark === bench) : undefined;
  const job = (key: string): ActiveJobRef | undefined => {
    const s = ev?.stages.find((x) => x.key === key);
    return s?.job_id != null && (s.job_status === "queued" || s.job_status === "running")
      ? { id: s.job_id, status: s.job_status }
      : undefined;
  };
  const rev = (revRes.data ?? []).find((r) => r.model_id === modelId);
  const modelMeta = (modelsRes.data ?? []).find((m) => m.id === modelId);
  const testBenchmarks = (statusRes.data?.benchmarks ?? []).filter((b) => b.splits.test).map((b) => b.version);
  const devBenchmarks = (statusRes.data?.benchmarks ?? []).filter((b) => b.splits.dev).map((b) => b.version);
  const scenesPerRun = Object.fromEntries(
    (statusRes.data?.benchmarks ?? []).map((b) => [
      b.version,
      Object.values((b.splits.dev?.feasible_by_suite ?? {}) as Record<string, number>).reduce((a, n) => a + n, 0),
    ]),
  );
  const tasks = (tasksRes.data ?? []).map((t) => ({
    id: t.id,
    name: t.name ?? t.id,
    robot_id: t.robot_id ?? null,
    status: t.status ?? null,
    capabilities: t.capabilities ?? null,
  }));
  const candidate = {
    id: modelId,
    model_type: model.model_type ?? "?",
    robot_id: model.robot_id ?? null,
    task_id:
      ev?.task_id ?? (datasetsRes.data ?? []).find((d) => d.id === model.dataset_id)?.task_id ?? null,
    val_loss: modelMeta?.val_loss ?? null,
  };

  const row: PipelineRow = {
    runId: modelId,
    modelType: model.model_type ?? "?",
    robotId: model.robot_id ?? null,
    taskId: ev?.task_id ?? null,
    taskName: ev?.task_name ?? null,
    lineageId:
      (modelMeta as { lineage_id?: string | null } | undefined)?.lineage_id ??
      (modelId.includes("/") ? modelId.split("/")[0] : modelId),
    benchmark: bench ?? "—",
    gate1Overall: rev?.gate1_status ?? null,
    gate1Warnings: rev?.gate1_warnings ?? 0,
    gate1Failed: rev?.gate1_failed ?? 0,
    gate2Verdict: rev?.gate2_verdict ?? null,
    reviewDecision: rev?.latest?.decision ?? null,
    devSummary,
    testSummary,
    devJob: job("noise_dev"),
    testJob: job("final"),
    jetsonJob: job("jetson"),
    evidence: ev,
  };

  // Pipeline: mở sẵn khi đã đánh giá thật (Noise Check trở đi, có quyết định duyệt, hoặc đang có job); Static Check tự chạy
  // với mọi checkpoint nên không tính. Chưa đánh giá thì bấm vào thẻ là mở form "Bắt đầu đánh giá" (xem PipelineCard).
  const stages = ev?.stages ?? [];
  const ran = stages.filter((x) => x.status !== "missing" && x.status !== "not_required");
  const required = stages.filter((x) => x.status !== "not_required");
  const anyRan = ran.some((x) => x.key !== "static") || Boolean(row.reviewDecision);
  const pipelineTag: { tone: TagTone; label: string } = stages.some((x) => x.status === "running") || row.devJob || row.testJob || row.jetsonJob
    ? { tone: "info", label: "Đang chạy" }
    : stages.some((x) => x.status === "fail")
      ? { tone: "fail", label: "Có bước không đạt" }
      : !anyRan
        ? { tone: "neutral", label: "Chưa đánh giá" }
        : ran.length >= required.length && required.length > 0
          ? { tone: "pass", label: "Đủ các bước" }
          : { tone: "warn", label: "Còn bước chưa chạy" };
  const pts = metrics?.data?.points ?? [];
  // Checkpoint của run để đánh dấu trên biểu đồ (tên thư mục = bước lưu); checkpoint đang xem đậm và có nhãn
  const ckpts = (run?.checkpoints ?? (model.checkpoint ? [model.checkpoint] : [])).flatMap((c) =>
    /^\d+$/.test(c) ? [{ step: Number(c), label: c, current: c === model.checkpoint }] : [],
  );
  // Mô tả của thẻ = vài nhận định đầu (luật cố định ở backend, xếp theo mức quan trọng); tag = có điểm cần lưu ý không
  const findings = metrics?.data?.findings ?? [];
  const warns = findings.filter((f) => f.tone === "warn").length;
  const trainTag: { tone: TagTone; label: string } | undefined = !pts.length
    ? { tone: "neutral", label: "Không có log" }
    : warns
      ? { tone: "warn", label: `${warns} điểm cần lưu ý` }
      : undefined;

  const link = (href: string, text: string) => (
    <Link href={href} className="mono break-all">
      {text}
    </Link>
  );
  const infoRows: InfoRow[] = [
    { label: "Kiến trúc", value: ARCH[model.model_type ?? ""] ?? model.model_type ?? "—" },
    {
      label: "Checkpoint",
      value: (
        <span className="inline-flex flex-wrap items-center gap-2">
          <span className="tabular-nums">{ckptStep != null ? `bước ${formatInt(ckptStep)}` : (model.checkpoint ?? "—")}</span>
          <Tag tone={model.status === "final" ? "pass" : "neutral"}>{statusLabel(model.status)}</Tag>
        </span>
      ),
    },
    { label: "Robot", value: model.robot_id ? link(`/robots/${encodeURIComponent(model.robot_id)}`, model.robot_id) : "—" },
    {
      label: "Dataset",
      value: model.dataset_id ? link(`/datasets/${encodeURIComponent(model.dataset_id)}`, model.dataset_id) : "—",
    },
    { label: "Lượt huấn luyện", value: model.run_id ? link(`/training/${encodeURIComponent(model.run_id)}`, model.run_id) : "—" },
    { label: "Khởi tạo từ", value: run?.init ? <span className="mono break-all">{run.init}</span> : "—" },
    { label: "Số bước của lượt", value: formatInt(run?.steps) },
    { label: "Batch", value: run?.batch_size ?? "—" },
    { label: "Thời gian train", value: run?.wall_hours != null ? `${formatNumber(run.wall_hours)} giờ` : "—" },
    { label: "Loss cuối của lượt", value: formatNumber(run?.final_loss, 4) },
    { label: "Số chiều state", value: model.state_dim ?? "—" },
    { label: "Số chiều action", value: model.action_dim ?? "—" },
    { label: "Camera", value: model.cameras?.length ? model.cameras.join(", ") : "—" },
    { label: "Chunk hành động", value: model.chunk_size ?? "—" },
    { label: "Bước thực thi mỗi chunk", value: model.n_action_steps ?? "—" },
    { label: "Dung lượng", value: formatBytes(model.size_bytes) },
    ...(model.assigned_to?.length ? [{ label: "Đang gán cho", value: model.assigned_to.join(", ") }] : []),
    ...(model.notes ? [{ label: "Ghi chú", value: model.notes, wide: true }] : []),
    { label: "Đường dẫn", value: <span className="mono break-all">{model.path ?? "—"}</span>, wide: true },
  ];

  // Một câu tóm tắt cho hàng tiêu đề của thẻ (đọc như câu, không nối mảnh bằng dấu chấm giữa)
  const arch = ARCH[model.model_type ?? ""] ?? model.model_type ?? "Model";
  const kind = model.status === "final" ? "checkpoint cuối" : model.status === "intermediate" ? "checkpoint trung gian" : "checkpoint";
  const infoSummary = [
    `${arch}, ${kind}${ckptStep != null ? ` ở bước ${formatInt(ckptStep)}` : ""}`,
    model.robot_id ? `robot ${model.robot_id}` : null,
    model.dataset_id ? `dataset ${model.dataset_id}` : null,
  ]
    .filter(Boolean)
    .join(", ");

  return (
    <section>
      <PageHeader
        title={modelId}
        crumbs={crumbs}
      />
      <OwnerPanel kind="model" id={modelId} />

      <CollapsibleCard id="info" title="Thông tin model" summary={infoSummary}>
        <ModelInfoTable rows={infoRows} />
      </CollapsibleCard>

      <CollapsibleCard
        id="training"
        title="Kết quả huấn luyện"
        tag={trainTag}
        summary={
          !model.run_id
            ? "Checkpoint không gắn với lượt huấn luyện nào trong chỉ mục"
            : findings.length
              ? findings
                  .slice(0, 3)
                  .map((f) => `${f.text}.`)
                  .join(" ")
              : `Run ${model.run_id}`
        }
      >
        {!model.run_id ? (
          <Notice>Không biết checkpoint này thuộc lượt huấn luyện nào, nên không có số liệu huấn luyện để vẽ.</Notice>
        ) : metrics?.error ? (
          <Notice tone="error">{errorMessage(metrics.error)}</Notice>
        ) : (
          <TrainingCharts initial={metrics?.data ?? null} runId={model.run_id} checkpoints={ckpts} />
        )}
      </CollapsibleCard>

      <PipelineCard
        tag={pipelineTag}
        summary={
          required.length
            ? `${ran.length}/${required.length} bước có kết quả${bench ? `, bộ thử ${bench}` : ""}`
            : "Chưa có bằng chứng đánh giá cho checkpoint này"
        }
        evaluated={pipelineTag.label !== "Chưa đánh giá"}
        candidate={candidate}
        devBenchmarks={devBenchmarks}
        scenesPerRun={scenesPerRun}
        robots={offeredRobots(robotsRes.data ?? [])}
        tasks={tasks}
        estimates={estimatesRes.data}
        jetsonReady={Boolean(deviceRes.data?.jetson_configured)}
      >
        <PipelineListAndModal standalone embedded rows={[row]} testBenchmarks={testBenchmarks} threshold={threshold} />
      </PipelineCard>
    </section>
  );
}
