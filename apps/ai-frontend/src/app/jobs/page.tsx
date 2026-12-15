import Link from "next/link";

import { Button, Notice, PageHeader, Tag } from "@/components/app";
import { api, errorMessage } from "@/lib/api/client";
import { formatDateTime, isJobActive, param } from "@/lib/format";
import { isFlowJob, JOB_KIND } from "@/lib/flow";
import { auditHref, isEvalJob, jobGpu, jobOutcome, jobTrace } from "@/lib/jobs";

/**
 * Jobs — hàng chờ huấn luyện (wireframe T5, roadmap Giai đoạn 1).
 * Một worker chạy từng job một; job cũng là khóa GPU (huấn luyện và eval không chạy cùng lúc).
 * Job bị chặn trước khi train (feature 002, mã thoát 3 / 4 / 5 hoặc chạy thử lỗi) có nhãn "Bị chặn: …" thay cho "Lỗi",
 * đếm riêng và ẩn được (`?hide_blocked=1`, report 002 §7.1 mục 3).
 */
export const dynamic = "force-dynamic";

export default async function JobsPage({
  searchParams,
}: {
  searchParams: Promise<Record<string, string | string[] | undefined>>;
}) {
  const sp = await searchParams;
  const hideBlocked = sp.hide_blocked === "1";
  const device = await api.GET("/api/device", {}).catch(() => ({ data: undefined }));
  const dev = device.data;
  const { data, error } = await api.GET("/api/jobs").catch(() => ({
    data: undefined,
    error: { detail: "Không kết nối được backend: kiểm tra BACKEND_URL và backend đang chạy" },
  }));
  const runningJobs = (data ?? []).filter((j) => j.status === "running");
  const queuedJobs = (data ?? []).filter((j) => j.status === "queued");
  const blockedCount = (data ?? []).filter((j) => jobOutcome(j).blocked).length;
  const rows = (data ?? []).filter((j) => !hideBlocked || !jobOutcome(j).blocked);

  return (
    <section>
      <PageHeader
        title="Hàng chờ"
        subtitle="Sinh dữ liệu, huấn luyện, test sim, đánh giá nhiễu và kiểm tra trên thiết bị: mỗi GPU chạy một job độc lập, job tiếp theo chờ card rảnh."
        crumbs={[{ label: "Hàng chờ" }]}
        actions={
          <>
            <Link className="text-sm underline" href="/jobs/new">Policy presets</Link>
            <Link className="text-sm underline" href="/devices">Robot &amp; bundles</Link>
            <Button href="/datasets/new">Sinh dataset</Button>
            <Button href="/jobs/new/coordinator">ACT + coordinator</Button>
            <Button kind="primary" href="/jobs/new">
              Chạy huấn luyện mới
            </Button>
          </>
        }
      />

      {dev ? (
        <p className="muted">
          Máy này: {dev.instance_role === "lab" ? "server của lab (kết quả dùng để duyệt)" : "máy engineer (sàng lọc)"} ·{" "}
          {dev.jetson_configured ? `Jetson cho kiểm tra trên thiết bị: ${dev.device_label ?? "đã cấu hình"}` : "không có Jetson: kiểm tra trên thiết bị sẽ bỏ qua"}
          {dev.can_simtest ? "" : " · chưa có Isaac Sim / môi trường train"}
        </p>
      ) : null}
      {error ? (
        <Notice tone="error">{errorMessage(error)}</Notice>
      ) : !data || data.length === 0 ? (
        <Notice>Chưa có job nào. Bấm “Chạy huấn luyện mới” để đưa job đầu tiên vào hàng chờ.</Notice>
      ) : (
        <>
          {runningJobs.length > 0 || queuedJobs.length > 0 ? (
            <Notice tone="info">
              {runningJobs.length > 0 ? (
                <>
                  {runningJobs.length} đang chạy:{" "}
                  {runningJobs.map((rj, idx) => {
                    const g = jobGpu(rj);
                    return (
                      <span key={rj.id}>
                        {idx > 0 ? ", " : ""}
                        <Link href={`/jobs/${rj.id}`}>#{rj.id}</Link> ({rj.name}
                        {g ? ` · ${g}` : ""})
                      </span>
                    );
                  })}
                </>
              ) : null}
              {runningJobs.length > 0 && queuedJobs.length > 0 ? " · " : ""}
              {queuedJobs.length > 0 ? `${queuedJobs.length} job đang chờ trong hàng.` : ""}
            </Notice>
          ) : null}
          {blockedCount > 0 ? (
            <p className="muted">
              {blockedCount} job bị chặn trước khi train (GPU bận, vượt ngân sách GPU-giờ hoặc chạy thử không xong).{" "}
              {hideBlocked ? <Link href="/jobs">Hiện các job này</Link> : <Link href="/jobs?hide_blocked=1">Ẩn các job này</Link>}
            </p>
          ) : null}
          <div className="table-wrap">
            <table className="table">
              <thead>
                <tr>
                  <th className="num">#</th>
                  <th>Run</th>
                  <th>Dataset / task</th>
                  <th>Model</th>
                  <th className="num">Số bước</th>
                  <th>GPU</th>
                  <th>Trạng thái</th>
                  <th>Người bấm</th>
                  <th>Tạo lúc</th>
                  <th>Kết thúc</th>
                  <th className="num">Mã thoát</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((job) => {
                  const status = jobOutcome(job);
                  const evalJob = isEvalJob(job);
                  const flowJob = isFlowJob(job.type);
                  const trace = jobTrace(job.params);
                  return (
                    <tr key={job.id}>
                      <td className="num mono">
                        <Link href={`/jobs/${job.id}`}>#{job.id}</Link>
                      </td>
                      <td className="mono">
                        <Link href={`/jobs/${job.id}`}>{job.name ?? "—"}</Link>
                        {evalJob || flowJob ? <div className="muted-inline">{JOB_KIND[job.type ?? ""]}</div> : null}
                      </td>
                      <td className="mono">{param(job.params, evalJob || flowJob ? "task_id" : "dataset")}</td>
                      <td className="mono">
                        {flowJob ? param(job.params, job.type === "generate" || job.type === "combine" ? "dataset" : "label") : param(job.params, evalJob ? "model_id" : "model")}
                      </td>
                      <td className="num">{evalJob ? "—" : flowJob ? `${param(job.params, "episodes")} ep` : param(job.params, "steps")}</td>
                      <td className="mono text-xs">{jobGpu(job) ?? "—"}</td>
                      <td>
                        <Tag tone={status.tone}>{status.label}</Tag>
                      </td>
                      <td className="mono text-xs">
                        {trace?.request_id ? (
                          <Link href={auditHref(trace.request_id)}>{trace.actor ?? "?"}</Link>
                        ) : (
                          (trace?.actor ?? "—")
                        )}
                      </td>
                      <td className="mono">{formatDateTime(job.created)}</td>
                      <td className="mono">{formatDateTime(job.ended)}</td>
                      <td className="num mono">{job.exit_code ?? "—"}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </>
      )}
    </section>
  );
}
