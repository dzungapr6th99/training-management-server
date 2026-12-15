"use client";

import { Download, Eye, FlaskConical, GitBranchPlus, Package } from "lucide-react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useState, type ReactNode } from "react";

import { Button, Notice } from "@/components/app";
import { Button as UiButton } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { api, errorMessage } from "@/lib/api/client";
import { type Estimates } from "@/lib/estimates";
import { modelHref } from "@/lib/format";
import { type RobotOption } from "@/lib/trainOptions";

import { type PipelineCandidate, type PipelineTask, StartPipelineForm } from "../../validate/StartPipelineModal";

/** Dữ liệu chung của form "Bắt đầu đánh giá" (như trang checkpoint): nạp một lần cho cả trang model. */
export type EvalFormData = {
  devBenchmarks: string[];
  scenesPerRun: Record<string, number>;
  robots: RobotOption[];
  tasks: PipelineTask[];
  estimates?: Estimates;
  jetsonReady: boolean;
};

/** Nút Đánh giá: đã đánh giá thì mở Pipeline của checkpoint; chưa thì mở form bắt đầu đánh giá. */
export type EvaluateAction = { evaluated: boolean; href: string; candidate: PipelineCandidate; form: EvalFormData };

/** Họ model mà `build_export_bundle` của backend xuất được (TurboVLA xuất bundle trong luồng kiểm tra shelf-local). */
const EXPORTABLE = new Set(["act", "smolvla", "groot"]);

function IconAction({ label, children }: { label: string; children: ReactNode }) {
  return (
    <Tooltip>
      <TooltipTrigger asChild>{children}</TooltipTrigger>
      <TooltipContent>{label}</TooltipContent>
    </Tooltip>
  );
}

/** Thao tác trên một checkpoint ở trang model: đánh giá, xem chi tiết, tải checkpoint, xuất bundle ONNX, huấn luyện tiếp. */
export function CheckpointActions({
  modelId,
  modelType,
  robotId,
  datasetId,
  evaluate,
  onContinue,
}: {
  modelId: string;
  modelType?: string | null;
  robotId?: string | null;
  datasetId?: string | null;
  evaluate?: EvaluateAction;
  /** Có thì nút huấn luyện tiếp mở modal huấn luyện của trang; không có thì sang form `/jobs/new`. */
  onContinue?: () => void;
}) {
  const [exportOpen, setExportOpen] = useState(false);
  const [evalOpen, setEvalOpen] = useState(false);
  const exportable = EXPORTABLE.has((modelType ?? "").toLowerCase());
  const query = new URLSearchParams({ init: modelId });
  if (datasetId) query.set("dataset", datasetId);
  if (robotId) query.set("robot", robotId);

  return (
    <div className="flex items-center gap-1 sm:justify-self-end">
      <IconAction label="Xem chi tiết checkpoint">
        <UiButton asChild variant="ghost" size="icon-sm">
          <Link href={modelHref(modelId)} aria-label="Xem chi tiết checkpoint">
            <Eye aria-hidden />
          </Link>
        </UiButton>
      </IconAction>

      {evaluate ? (
        <IconAction label={evaluate.evaluated ? "Xem đánh giá" : "Đánh giá checkpoint này"}>
          {evaluate.evaluated ? (
            <UiButton asChild variant="ghost" size="icon-sm">
              <Link href={evaluate.href} aria-label="Xem đánh giá">
                <FlaskConical aria-hidden />
              </Link>
            </UiButton>
          ) : (
            <UiButton variant="ghost" size="icon-sm" aria-label="Đánh giá checkpoint này" onClick={() => setEvalOpen(true)}>
              <FlaskConical aria-hidden />
            </UiButton>
          )}
        </IconAction>
      ) : null}

      <IconAction label="Tải checkpoint">
        <UiButton asChild variant="ghost" size="icon-sm">
          <a href={`/api/model-download?id=${encodeURIComponent(modelId)}`} download aria-label="Tải checkpoint">
            <Download aria-hidden />
          </a>
        </UiButton>
      </IconAction>

      {exportable ? (
        <IconAction label="Xuất bundle ONNX cho robot">
          <UiButton variant="ghost" size="icon-sm" aria-label="Xuất bundle" onClick={() => setExportOpen(true)}>
            <Package aria-hidden />
          </UiButton>
        </IconAction>
      ) : null}

      <IconAction label="Huấn luyện tiếp từ checkpoint này">
        {onContinue ? (
          <UiButton variant="ghost" size="icon-sm" aria-label="Huấn luyện tiếp từ checkpoint này" onClick={onContinue}>
            <GitBranchPlus aria-hidden />
          </UiButton>
        ) : (
          <UiButton asChild variant="ghost" size="icon-sm">
            <Link href={`/jobs/new?${query}`} aria-label="Huấn luyện tiếp từ checkpoint này">
              <GitBranchPlus aria-hidden />
            </Link>
          </UiButton>
        )}
      </IconAction>

      {evaluate && !evaluate.evaluated ? (
        <Dialog open={evalOpen} onOpenChange={setEvalOpen}>
          <DialogContent className="max-w-4xl grid-rows-[auto_minmax(0,1fr)]">
            <div className="grid gap-1 pr-6">
              <DialogTitle>Bắt đầu đánh giá checkpoint này</DialogTitle>
              <DialogDescription>
                Robot, tác vụ và checkpoint lấy theo checkpoint đang chọn; chọn kịch bản rồi chạy CI (Static → Noise Dev →
                Jetson).
              </DialogDescription>
            </div>
            {evalOpen ? (
              <StartPipelineForm
                locked
                {...evaluate.form}
                candidates={[evaluate.candidate]}
                initialDraft={{
                  robot_id: evaluate.candidate.robot_id ?? undefined,
                  task_id: evaluate.candidate.task_id ?? undefined,
                  model_type: evaluate.candidate.model_type.toLowerCase(),
                  model_id: evaluate.candidate.id,
                }}
                onClose={() => setEvalOpen(false)}
              />
            ) : null}
          </DialogContent>
        </Dialog>
      ) : null}

      {exportable ? (
        <Dialog open={exportOpen} onOpenChange={setExportOpen}>
          <DialogContent className="max-w-lg">
            <div className="grid gap-1 pr-6">
              <DialogTitle>Xuất bundle cho robot</DialogTitle>
              <DialogDescription>
                Đóng gói checkpoint <span className="mono">{modelId}</span> thành file ZIP chứa mô hình ONNX và manifest để
                cài lên robot-agent (Jetson) ở trang Thiết bị. Job chạy trên GPU và tự so ONNX với PyTorch.
              </DialogDescription>
            </div>
            {exportOpen ? (
              <ExportBundleForm modelId={modelId} robotId={robotId} datasetId={datasetId} />
            ) : null}
          </DialogContent>
        </Dialog>
      ) : null}
    </div>
  );
}

function ExportBundleForm({
  modelId,
  robotId,
  datasetId,
}: {
  modelId: string;
  robotId?: string | null;
  datasetId?: string | null;
}) {
  const router = useRouter();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  return (
    <form
      className="grid content-start gap-3 overflow-y-auto"
      onSubmit={async (event) => {
        event.preventDefault();
        const data = new FormData(event.currentTarget);
        const read = (key: string) => String(data.get(key) ?? "").trim();
        setError(null);
        setBusy(true);
        try {
          const result = await api.POST("/api/jobs/export-bundle", {
            body: {
              model_id: modelId,
              bundle_id: read("bundle"),
              version: read("version"),
              robot_id: read("robot"),
              dataset_id: datasetId,
              sim_namespace: read("namespace"),
              exec_steps: Number(read("steps")),
              cameras: read("cameras") || null,
              overwrite: false,
            },
          });
          const job = result.data as { id?: number } | undefined;
          if (result.response.ok && job?.id) router.push(`/jobs/${job.id}`);
          else setError(errorMessage(result.error, "Không tạo được job xuất bundle"));
        } catch {
          setError("Mất kết nối tới backend");
        } finally {
          setBusy(false);
        }
      }}
    >
      <div className="grid gap-3 sm:grid-cols-2">
        <label className="grid gap-1">
          ID bundle <Input name="bundle" required pattern="[A-Za-z0-9][A-Za-z0-9_\-]{0,80}" />
        </label>
        <label className="grid gap-1">
          Phiên bản <Input name="version" defaultValue="v1" required />
        </label>
        <label className="grid gap-1">
          ID robot <Input name="robot" defaultValue={robotId ?? ""} required />
        </label>
        <label className="grid gap-1">
          Namespace mô phỏng <Input name="namespace" defaultValue="yellowarm_sim" required />
        </label>
        <label className="grid gap-1">
          Số bước mỗi lượt <Input name="steps" type="number" min={1} defaultValue={16} required />
        </label>
        <label className="grid gap-1">
          Camera <Input name="cameras" placeholder="Theo checkpoint" />
        </label>
      </div>
      {error ? <Notice tone="error">{error}</Notice> : null}
      <Button kind="primary" type="submit" disabled={busy} className="justify-self-end">
        {busy ? "Đang gửi…" : "Tạo job xuất bundle"}
      </Button>
    </form>
  );
}
