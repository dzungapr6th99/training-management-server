import { notFound } from "next/navigation";

import Link from "next/link";

import { OwnerPanel } from "@/components/OwnerPanel";
import { Notice, PageHeader, Tag } from "@/components/app";
import { api, errorMessage } from "@/lib/api/client";
import { label, PROTOCOL_LEVEL, reportHref } from "@/lib/evalReport";
import { formatDateTime, formatNumber, isJobActive, param } from "@/lib/format";
import { auditHref, GPU_BUSY_EXIT, isEvalJob, jobGpu, jobOutcome, jobResult, jobTrace, OVER_BUDGET_EXIT } from "@/lib/jobs";
import { TrainingCharts } from "@/components/TrainingCharts";

import { CancelJobButton } from "./CancelJobButton";
import { JobCasesTable } from "./JobCasesTable";
import { JobLogView } from "./JobLogView";
import { RetryJobButton } from "./RetryJobButton";

/**
 * Chi tiết một job: tham số, trạng thái, log (tự làm mới khi job còn chạy), hủy.
 * Job bị chặn trước khi train (feature 002: GPU bận, vượt ngân sách GPU-giờ, chạy thử quá giờ / lỗi) hiện "Bị chặn"
 * kèm lý do `result.error` và ước lượng `result.preflight` của backend (report 002 §7.1); frontend không tự tính.
 */
export const dynamic = "force-dynamic";

export default async function JobDetailPage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  const jobId = Number(id);
  if (!Number.isInteger(jobId)) notFound();

  const { data: job, error, response } = await api
    .GET("/api/jobs/{job_id}", { params: { path: { job_id: jobId } } })
    .catch(() => ({
      data: undefined,
      error: { detail: "Không kết nối được backend: kiểm tra BACKEND_URL và backend đang chạy" },
      response: undefined,
    }));
  if (response?.status === 404) notFound();

  const crumbs = [{ label: "Hàng chờ", href: "/jobs" }, { label: `#${id}` }];
  if (error || !job) {
    return (
      <section>
        <PageHeader title={`Job #${id}`} crumbs={crumbs} />
        <Notice tone="error">{errorMessage(error)}</Notice>
      </section>
    );
  }

  const status = jobOutcome(job);
  const active = isJobActive(job.status);
  const result = jobResult(job.result);
  const trace = jobTrace(job.params);
  const preflight = result?.preflight;
  const evalJob = isEvalJob(job);
  const exportJob = job.type === "export_bundle";
  const isFinalShelf = job.type === "shelfeval" && Boolean((job.params as Record<string, unknown> | null)?.final);
  const canRetry =
    !active &&
    (status.blocked ||
      job.status === "failed" ||
      job.status === "interrupted" ||
      job.status === "cancelled" ||
      job.status === "canceled") &&
    (job.type === "train" ||
      job.type === "generate" ||
      job.type === "generate-shelf" ||
      (job.type === "shelfeval" && !isFinalShelf) ||
      job.type === "simtest" ||
      job.type === "gate2");
  const reportId = evalJob ? param(job.params, "report_id") : null;

  return (
    <section>
      <PageHeader
        title={`Job #${job.id} · ${job.name ?? ""}`}
        subtitle={
          exportJob
            ? "Xuất bundle từ checkpoint"
            : job.type === "prepare_groot"
              ? "Chuyển dataset sang định dạng NVIDIA GR00T"
            : evalJob
            ? `Đánh giá ${param(job.params, "model_id")} theo protocol nhiễu của ${param(job.params, "task_id")}`
            : job.type === "simtest" || job.type === "gate2"
            ? "Đánh giá trong Isaac Sim"
            : `Huấn luyện ${param(job.params, "model")} trên ${param(job.params, "dataset")}`
        }
        crumbs={crumbs}
        actions={
          active ? (
            <CancelJobButton jobId={job.id} />
          ) : canRetry ? (
            <RetryJobButton
              jobId={job.id}
              jobType={job.type ?? ""}
              canResume={job.can_resume}
              params={(job.params as Record<string, unknown> | null | undefined) ?? null}
            />
          ) : null
        }
      />
      <OwnerPanel kind="job" id={String(job.id)} />
      {trace?.request_id ? (
        <p className="muted text-xs">
          Bấm bởi <span className="mono">{trace.actor ?? "?"}</span> · request{" "}
          <Link className="mono" href={auditHref(trace.request_id)}>
            {trace.request_id}
          </Link>{" "}
          (từ cú bấm tới kết quả)
        </p>
      ) : null}

      {status.blocked && result?.error ? <Notice tone="error">{result.error}</Notice> : null}
      {exportJob && job.status === "failed" && !status.blocked && (result?.error || result?.error_hint) ? (
        <Notice tone="error">{result.error ?? result.error_hint}</Notice>
      ) : null}
      {exportJob && job.status === "succeeded" && result?.bundle ? (
        <div className="flex flex-wrap gap-4">
          <a className="underline" href={`/api/bundles/${encodeURIComponent(result.bundle)}/download`} download>Tải {result.bundle}</a>
          <Link className="underline" href="/devices">Robot &amp; bundles</Link>
        </div>
      ) : null}
      {status.blocked && job.exit_code === GPU_BUSY_EXIT && !result ? (
        <Notice tone="warn">
          GPU không còn đủ bộ nhớ trống nên job không chạy (có tiến trình khác đang dùng GPU). Số GiB trống đo được nằm
          trong log bên dưới; gửi lại job khi GPU rảnh.
        </Notice>
      ) : null}

      <dl className="facts">
        <div>
          <dt>Trạng thái</dt>
          <dd>
            <Tag tone={status.tone}>{status.label}</Tag>
          </dd>
        </div>
        <div>
          <dt>GPU</dt>
          <dd className="mono">{jobGpu(job) ?? (job.gpu ? "Tự động" : "CPU")}</dd>
        </div>
        {evalJob ? (
          <>
            <div>
              <dt>Mức · số suite</dt>
              <dd className="mono">
                {label(PROTOCOL_LEVEL, param(job.params, "level"))} · {param(job.params, "suites")}
              </dd>
            </div>
            <div>
              <dt>Báo cáo</dt>
              <dd className="mono">
                {reportId && reportId !== "—" ? <Link href={reportHref(reportId)}>{reportId}</Link> : "—"}
              </dd>
            </div>
          </>
        ) : (
          <>
            <div>
              <dt>Số bước · batch</dt>
              <dd className="mono">
                {param(job.params, "steps")} · {param(job.params, "batch_size")}
              </dd>
            </div>
            <div>
              <dt>Khởi tạo từ</dt>
              <dd className="mono">{param(job.params, "init")}</dd>
            </div>
          </>
        )}
        <div>
          <dt>Tạo · bắt đầu · kết thúc</dt>
          <dd className="mono">
            {formatDateTime(job.created)} · {formatDateTime(job.started)} · {formatDateTime(job.ended)}
          </dd>
        </div>
        <div>
          <dt>Mã thoát</dt>
          <dd className="mono">{job.exit_code ?? "—"}</dd>
        </div>
        {result && !evalJob && (result.final_loss !== undefined || result.checkpoints) ? (
          <div>
            <dt>Kết quả</dt>
            <dd className="mono">
              loss cuối {result.final_loss ?? "—"} · checkpoint {result.checkpoints?.join(", ") || "—"}
            </dd>
          </div>
        ) : null}
        {result && evalJob && result.suites_total !== undefined ? (
          <div>
            <dt>Suite xong</dt>
            <dd className="mono">
              {result.suites_done ?? "—"}/{result.suites_total}
            </dd>
          </div>
        ) : null}
      </dl>

      {preflight ? (
        <>
          <h2>Chạy thử ngân sách GPU</h2>
          <dl className="facts">
            <div>
              <dt>Ước lượng · ngân sách</dt>
              <dd className="mono">
                {formatNumber(preflight.estimate_hours, 2)} / {formatNumber(preflight.budget_hours, 0)} GPU-giờ
              </dd>
            </div>
            <div>
              <dt>Giây mỗi bước × số bước × hệ số an toàn</dt>
              <dd className="mono">
                {preflight.step_seconds ?? "—"} × {param(job.params, "steps")} × {preflight.safety ?? "—"}
              </dd>
            </div>
            <div>
              <dt>Bước đo · bước chạy thử · thời gian chạy thử</dt>
              <dd className="mono">
                {preflight.measured_steps ?? "—"} · {preflight.preflight_steps ?? "—"} ·{" "}
                {formatNumber(preflight.preflight_seconds, 1)} s
              </dd>
            </div>
            <div>
              <dt>Cách ước lượng</dt>
              <dd className="mono">{preflight.method ?? "—"}</dd>
            </div>
          </dl>
          {job.exit_code === OVER_BUDGET_EXIT ? (
            <Notice tone="info">
              GPU-giờ ≈ giây mỗi bước × số bước × hệ số an toàn (số đo của chính job này ở trên). Giảm <strong>số bước</strong>{" "}
              giảm GPU-giờ đúng theo tỉ lệ, giữ nguyên cấu hình còn lại; số bước tối đa vừa ngân sách nằm trong lý do ở đầu
              trang. Giảm <strong>batch</strong> làm mỗi bước nhanh hơn nhưng có thể đổi chất lượng huấn luyện, không tính
              trước được: hệ thống chạy thử lại khi gửi lại. Model nặng hơn (SmolVLA so với ACT) tốn thời gian mỗi bước hơn.
            </Notice>
          ) : (
            <p className="footnote">Ước lượng trong ngân sách nên job đã được train thật sau lần chạy thử.</p>
          )}
        </>
      ) : null}

      {job.type === "train" ? (
        <>
          <h2>Biểu đồ huấn luyện</h2>
          <TrainingCharts jobId={job.id} live={active} showGpu={active} />
        </>
      ) : null}

      {job.type === "simtest" || job.type === "gate2" ? <JobCasesTable jobId={job.id} live={active} /> : null}

      <h2>Log</h2>
      <JobLogView jobId={job.id} live={active} status={job.status} />
    </section>
  );
}
