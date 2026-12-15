import { FlowSteps, Notice, PageHeader, Tag } from "@/components/app";
import { api } from "@/lib/api/client";

import { MediaPanel } from "../noise-dev/MediaPanel";
import { MetricsCard } from "../noise-dev/MetricsCard";
import { OutOfRangeTable } from "../noise-dev/OutOfRangeTable";
import { PoseStressTable } from "../noise-dev/PoseStressTable";
import { ProgressFunnel } from "../noise-dev/ProgressFunnel";
import { FinalChart } from "./FinalChart";
import { FinalTestForm } from "./FinalTestForm";

/**
 * Bước 6 của tác vụ lấy hàng và bàn giao (spec 008, US6): chốt checkpoint — các cổng rồi kiểm tra cuối trên phần giữ riêng (giá trị 0–10 và 90–100), một lần mỗi
 * checkpoint / kịch bản; backend đóng băng checkpoint, ngưỡng, kịch bản trước khi chạy và kiểm mọi luật.
 */
export const dynamic = "force-dynamic";

type Tone = "pass" | "warn" | "fail" | "neutral" | "info";
const GATE: Record<string, { label: string; tone: Tone }> = {
  pass: { label: "Đạt", tone: "pass" },
  warn: { label: "Cảnh báo", tone: "warn" },
  fail: { label: "Không đạt", tone: "fail" },
  running: { label: "Đang chạy", tone: "info" },
  missing: { label: "Chưa chạy", tone: "neutral" },
  stopped: { label: "Đã dừng", tone: "warn" },
  not_required: { label: "Không áp dụng", tone: "neutral" },
};
const JOB: Record<string, { label: string; tone: Tone }> = {
  queued: { label: "Đang xếp hàng", tone: "info" },
  running: { label: "Đang chạy", tone: "info" },
  done: { label: "Đã xong", tone: "pass" },
  failed: { label: "Lỗi", tone: "fail" },
  cancelled: { label: "Đã hủy", tone: "warn" },
  canceled: { label: "Đã hủy", tone: "warn" },
  interrupted: { label: "Bị ngắt", tone: "warn" },
};

const str = (v: string | string[] | undefined) => (typeof v === "string" ? v : undefined);

export default async function FinalTestPage({
  searchParams,
}: {
  searchParams: Promise<Record<string, string | string[] | undefined>>;
}) {
  const sp = await searchParams;
  const version = str(sp.version) ?? "v1";
  const model = str(sp.model) || "";
  const thr = Number(str(sp.thr)) || 0.8;
  const [models, benches, existing, dev, pipeline] = await Promise.all([
    api.GET("/api/models").catch(() => ({ data: undefined })),
    api.GET("/api/shelf-local/benchmarks").catch(() => ({ data: undefined })),
    model
      ? api
          .GET("/api/shelf-local/final-test", { params: { query: { version, model_id: model } } })
          .catch(() => ({ data: undefined }))
      : Promise.resolve({ data: undefined }),
    model
      ? api
          .GET("/api/shelf-local/results", {
            params: { query: { version, split: "dev", model_id: model, threshold: thr } },
          })
          .catch(() => ({ data: undefined }))
      : Promise.resolve({ data: undefined }),
    model
      ? api
          .GET("/api/reviews/evidence", { params: { query: { model_id: model, threshold: Math.round(thr * 100) } } })
          .catch(() => ({ data: undefined }))
      : Promise.resolve({ data: undefined }),
  ]);
  const candidates = (models.data ?? []).filter((m) => m.robot_id === "franka_fr3" && m.path).map((m) => m.id);
  const testReady = (benches.data ?? []).some((b) => b.version === version && b.split === "test");
  const openSuites = (dev.data?.suites ?? []).filter((s) => s.n > 0 && s.state !== "strong").map((s) => s.suite);
  const freeze = existing.data?.freeze as Record<string, unknown> | undefined;
  const ft = existing.data;
  const jobTag = ft?.job_status ? (JOB[ft.job_status] ?? { label: ft.job_status, tone: "neutral" as Tone }) : null;
  return (
    <div className="mx-auto max-w-3xl px-6 py-6">
      <FlowSteps current="/validate" />
      <PageHeader
        title={`Chốt ${model || "checkpoint"}`}
        subtitle="Khi đã hài lòng sau các vòng train lại: kiểm các cổng, rồi chạy kiểm tra cuối đủ mọi suite trên bộ giữ riêng (0–10 và 90–100, không dataset nào có), một lần mỗi checkpoint theo luật hiện tại."
        crumbs={[{ label: "Đánh giá", href: "/validate" }, { label: "Final Test" }]}
      />
      {pipeline.data ? (
        <section className="mb-4 rounded-xl border p-4 text-sm">
          <h2 className="mb-2 font-semibold">Bằng chứng duyệt</h2>
          <ul className="grid gap-1">
            {pipeline.data.stages.map((st) => (
              <li key={st.key} className="flex items-center justify-between gap-3">
                <span>
                  {st.label}
                  <span className="ml-2 text-xs text-muted-foreground">{st.summary}</span>
                  {st.warning ? <span className="ml-2 text-xs text-warning">⚠ {st.warning}</span> : null}
                </span>
                <Tag tone={GATE[st.status]?.tone ?? "neutral"}>{GATE[st.status]?.label ?? st.status}</Tag>
              </li>
            ))}
          </ul>
          <p className="mt-2 text-xs text-muted-foreground">
            Cùng luật với nút Duyệt ở màn Pipeline và màn Duyệt. Kiểm tra cuối bên dưới cần Noise Check (Dev) không có suite
            Không đạt.
          </p>
        </section>
      ) : null}
      {!testReady ? (
        <Notice tone="warn">
          Kịch bản {version} chưa có phần kiểm tra cuối (split test): tạo ở{" "}
          <a href="/scenarios" className="underline">
            Chuẩn bị → Kịch bản
          </a>{" "}
          (chọn split test cho bộ {version}).
        </Notice>
      ) : null}
      {freeze ? (
        <section className="rounded-xl border p-4 text-sm">
          <div className="mb-2 flex flex-wrap items-center gap-2">
            <Tag tone="info">đã đóng băng</Tag>
            {jobTag ? <Tag tone={jobTag.tone}>{jobTag.label}</Tag> : null}
            <span>
              {String(freeze.model_id)} · {String(freeze.frozen_at)}
            </span>
            {ft?.job_id != null ? (
              <a href={`/jobs/${ft.job_id}`} className="font-mono text-xs underline">
                job #{ft.job_id}
              </a>
            ) : null}
            <span className="text-xs text-muted-foreground">{ft?.trials ?? 0} trial đã ghi</span>
          </div>
          <div className="text-muted-foreground">
            Ngưỡng {Math.round(Number(freeze.threshold) * 100)}% · mã băm kịch bản{" "}
            <span className="font-mono">{String(freeze.manifest_sha256).slice(0, 12)}…</span>
          </div>
          {freeze.showing_previous_result ? (
            <Notice tone="info">
              Đang hiển thị kết quả Final trước (job #{String(freeze.result_job_id ?? "—")}).
              Kết quả mới sẽ thay thế khi lượt chạy mới ghi trial đầu tiên; lịch sử cũ vẫn được lưu.
            </Notice>
          ) : null}
          {existing.data?.result ? (
            <>
              <FinalChart suites={existing.data.result.suites} threshold={Number(freeze.threshold) || thr} />
              {existing.data.result.metrics ? (
                <div className="mt-4">
                  <MetricsCard m={existing.data.result.metrics} title="Chỉ số nghiệp vụ (bộ giữ riêng)" />
                </div>
              ) : null}
              {existing.data.result.progress ? (
                <ProgressFunnel p={existing.data.result.progress} title="Phễu tiến độ (bộ giữ riêng)" />
              ) : null}
              <OutOfRangeTable
                data={existing.data.result}
                title="Vùng giữ lại (0–10 / 90–100)"
                note="Giá trị của bộ thử nằm trong vùng giữ lại, chưa bao giờ dùng để train hay chọn model; các giá trị khác trong khoảng train. Chỉ cảnh báo: kết luận Final Test tính theo phần trong khoảng."
              />
              <PoseStressTable
                data={existing.data.result}
                note="Cảnh E01 của bộ giữ riêng: P01 vật đích nằm, lộn ngược, đổ hoặc xoay quá cỡ tay kẹp; P02 vật bên cạnh tựa vào hoặc cả ô lộn xộn. Phần lớn không kẹp ngang được: xem tỉ lệ thất bại an toàn (không xô, không lấy nhầm, không làm rơi). Chỉ cảnh báo."
              />
              <MediaPanel version={version} model={String(freeze.model_id)} split="test" />
            </>
          ) : null}
          {ft?.can_rerun ? (
            <div className="mt-4 border-t pt-4">
              <Notice tone="warn">
                {freeze.rerun_reason === "rule_changed" ? (
                  <>Luật đánh giá đã cập nhật. Kết quả Final trước vẫn được lưu; xác nhận để chạy một lần theo luật hiện tại.</>
                ) : (
                  <>Lần chạy trước dừng mà chưa ghi trial nào ({ft.job_id != null ? `job #${ft.job_id} ${ft.job_status}` : "không xếp được job"}),
                    nên có thể xác nhận chạy lại với cùng checkpoint.</>
                )}
              </Notice>
              <FinalTestForm
                key={model}
                version={version}
                threshold={Number(freeze.threshold) || thr}
                candidates={[model]}
                model={model}
                openSuites={openSuites}
                rerun
              />
            </div>
          ) : !ft?.result && ft?.job_status && ["queued", "running"].includes(ft.job_status) ? (
            <p className="mt-2 text-xs text-muted-foreground">Kết quả hiện khi job ghi trial đầu tiên; tải lại trang để cập nhật.</p>
          ) : null}
        </section>
      ) : (dev.data?.suites ?? []).some((s) => s.n > 0 && s.state === "weak") ? (
        <Notice tone="warn">
          Noise Check (Dev) của checkpoint này đang <strong>Không đạt</strong> (còn suite Không đạt) nên chưa chạy được Final
          Test. Xem <a href={`/validate/noise-dev?version=${version}&model=${model}&thr=${thr}`}>Noise Check (Dev)</a>.
        </Notice>
      ) : (
        <FinalTestForm
          key={model}
          version={version}
          threshold={thr}
          candidates={candidates}
          model={model}
          openSuites={openSuites}
        />
      )}
    </div>
  );
}
