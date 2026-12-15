"use client";

import { ArrowRight, Wrench } from "lucide-react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useState } from "react";

import { ImproveDialog } from "@/components/improve/ImproveDialogs";
import { Button } from "@/components/ui/button";
import { api, errorMessage } from "@/lib/api/client";

/** Tham số kết quả gộp lấy từ link bằng chứng Noise Check (Dev): `/validate/noise-dev?model=&version=&thr=`. */
export function noiseDevParams(href: string | null | undefined): { model: string; version: string; thr: number } | null {
  if (!href?.startsWith("/validate/noise-dev?")) return null;
  const q = new URLSearchParams(href.split("?")[1]);
  const model = q.get("model");
  const version = q.get("version");
  return model && version ? { model, version, thr: Number(q.get("thr")) || 0.8 } : null;
}

/** Việc của nút Bước tiếp theo: chạy Jetson Check (job), hay mở trang Final Test. */
export type NextStep = { kind: "jetson"; taskId: string } | { kind: "final" };

/**
 * Việc tiếp theo của checkpoint ở bước Đánh giá kịch bản, đặt trên dòng checkpoint (/workflow): huấn luyện cải thiện từ
 * các cảnh lỗi, và Bước tiếp theo khi không có kịch bản Không đạt. Hỏi Copilot nằm trong modal Chi tiết.
 */
export function NoiseStageActions({
  model,
  version,
  thr,
  failed,
  next,
  mock = false,
  onRetrainHover,
  onNextHover,
}: {
  model: string;
  version: string;
  thr: number;
  /** Có kịch bản Không đạt: ẩn Bước tiếp theo. */
  failed: boolean;
  next: NextStep;
  /** Dòng mẫu (/workflow?mock=1): nút có hình nhưng không làm gì. */
  mock?: boolean;
  /** Rê chuột vào Huấn luyện cải thiện: vẽ mũi tên quay về Huấn luyện trên sơ đồ. */
  onRetrainHover?: (on: boolean) => void;
  /** Rê chuột vào Bước tiếp theo: đoạn nối sang bước kế trên sơ đồ phát sáng. */
  onNextHover?: (on: boolean) => void;
}) {
  const [open, setOpen] = useState(false);
  return (
    <>
      <Button
        size="sm"
        variant="outline"
        onClick={() => {
          onRetrainHover?.(false);
          if (!mock) setOpen(true);
        }}
        onMouseEnter={() => onRetrainHover?.(true)}
        onMouseLeave={() => onRetrainHover?.(false)}
        onFocus={() => onRetrainHover?.(true)}
        onBlur={() => onRetrainHover?.(false)}
        title={mock ? "Checkpoint mẫu: không chạy" : undefined}
        className="whitespace-nowrap"
      >
        <Wrench aria-hidden />
        Huấn luyện cải thiện
      </Button>
      {!failed ? (
        <NextStepButton model={model} version={version} thr={thr} next={next} mock={mock} onHover={onNextHover} />
      ) : null}
      {mock ? null : <ImproveDialog open={open} onOpenChange={setOpen} version={version} model={model} />}
    </>
  );
}

/** Nút Bước tiếp theo: Jetson Check thì xếp job rồi mở trang job; Final Test thì mở trang Final Test (có form xác nhận). */
export function NextStepButton({
  model,
  version,
  thr,
  next,
  mock = false,
  onHover,
}: {
  model: string;
  version: string;
  thr: number;
  next: NextStep;
  mock?: boolean;
  onHover?: (on: boolean) => void;
}) {
  const router = useRouter();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const hover = {
    onMouseEnter: () => onHover?.(true),
    onMouseLeave: () => onHover?.(false),
    onFocus: () => onHover?.(true),
    onBlur: () => onHover?.(false),
  };
  const label = (
    <>
      {busy ? "Đang xếp job…" : "Bước tiếp theo"}
      <ArrowRight aria-hidden />
    </>
  );

  async function startJetson(taskId: string) {
    setBusy(true);
    setError(null);
    const { data, error: err } = await api
      .POST("/api/jobs/gate2", { body: { task_id: taskId as never, model_id: model, episodes: 20 } })
      .catch(() => ({ data: undefined, error: { detail: "Mất kết nối tới backend" } }));
    setBusy(false);
    if (err || !data) setError(errorMessage(err, "Không xếp được Jetson Check"));
    else router.push(`/jobs/${data.id}`);
  }

  if (mock || next.kind === "jetson") {
    return (
      <>
        <Button
          size="sm"
          className="whitespace-nowrap"
          disabled={busy}
          title={mock ? "Checkpoint mẫu: không chạy" : "Chạy Jetson Check"}
          onClick={() => (mock || next.kind !== "jetson" ? undefined : void startJetson(next.taskId))}
          {...hover}
        >
          {label}
        </Button>
        {error ? (
          <span className="basis-full text-xs text-danger" role="alert">
            {error}
          </span>
        ) : null}
      </>
    );
  }
  return (
    <Button size="sm" asChild className="whitespace-nowrap" title="Mở Final Test" {...hover}>
      <Link href={`/validate/final-test?version=${version}&model=${encodeURIComponent(model)}&thr=${thr}`}>{label}</Link>
    </Button>
  );
}
