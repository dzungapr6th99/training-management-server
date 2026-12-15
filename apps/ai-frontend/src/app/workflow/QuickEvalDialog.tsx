"use client";

import { Download, Play, Plus } from "lucide-react";
import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";

import { EmptyState, Notice } from "@/components/app";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogTitle } from "@/components/ui/dialog";
import { Label } from "@/components/ui/label";
import { api, errorMessage } from "@/lib/api/client";
import { taskCapabilities } from "@/lib/taskCapabilities";

import { type PipelineTask } from "../validate/StartPipelineModal";

/** Dữ liệu chung của form đánh giá nhanh (server lấy một lần cho cả trang). */
export type QuickEvalData = {
  devBenchmarks: string[];
  scenesPerRun: Record<string, number>;
  tasks: PipelineTask[];
};

type Bench = { version: string; label: string };

/**
 * Form tối giản để đưa một checkpoint ở bước Sẵn sàng đánh giá vào đánh giá: chọn kịch bản, dừng sớm E01, xác nhận GPU.
 * Robot, tác vụ, checkpoint lấy theo dòng; cùng API với form đầy đủ (`POST /api/pipeline/ci`).
 */
export function QuickEvalDialog({
  modelId,
  taskId,
  data,
  onOpenScenarios,
  onHover,
}: {
  modelId: string;
  taskId: string | null;
  data: QuickEvalData;
  /** Chưa có kịch bản: mở mục Kịch bản dưới sơ đồ với form sinh / nhập mở sẵn. */
  onOpenScenarios: (form: "generate" | "import") => void;
  /** Rê chuột vào nút: sơ đồ làm sáng đoạn nối sang bước kế. */
  onHover?: (on: boolean) => void;
}) {
  const router = useRouter();
  const [open, setOpen] = useState(false);
  const caps = taskCapabilities(data.tasks.find((t) => t.id === taskId));
  const isLocal = caps.eval_kind === "local_fc";
  const [localBenches, setLocalBenches] = useState<Bench[] | null>(null);
  const [bench, setBench] = useState("");
  const [e01, setE01] = useState(true);
  const [gpu, setGpu] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!open || !isLocal || localBenches) return;
    let alive = true;
    void api
      .GET("/api/shelf-local/benchmarks")
      .catch(() => ({ data: undefined }))
      .then((res) => {
        if (!alive) return;
        setLocalBenches(
          (res.data ?? [])
            .filter((b) => b.split === "dev" && !b.illustrative)
            .map((b) => ({ version: b.version, label: `${b.version} · ${(b.suites ?? []).length} suite` })),
        );
      });
    return () => {
      alive = false;
    };
  }, [open, isLocal, localBenches]);

  const benches: Bench[] = !caps.supports_noise_set
    ? []
    : isLocal
      ? (localBenches ?? [])
      : data.devBenchmarks.map((b) => ({ version: b, label: `${b} · ${data.scenesPerRun[b] ?? "?"} cảnh` }));
  const active = benches.some((b) => b.version === bench) ? bench : (benches.at(-1)?.version ?? "");
  const loading = isLocal && localBenches === null;
  const ready = gpu && !busy && (!caps.supports_noise_set || Boolean(active));
  const noBench = caps.supports_noise_set && !loading && benches.length === 0;

  function goScenarios(form: "generate" | "import") {
    setOpen(false);
    onOpenScenarios(form);
  }

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    if (!ready) return;
    setBusy(true);
    setError(null);
    const { data: res, error: err } = await api
      .POST("/api/pipeline/ci", {
        body: { model_id: modelId, benchmark: active || "v1", early_stop_e01: caps.supports_early_stop_e01 && e01 },
      })
      .catch(() => ({ data: undefined, error: { detail: "Mất kết nối tới backend" } }));
    setBusy(false);
    if (err || !res) {
      setError(errorMessage(err, "Không khởi chạy được đánh giá"));
      return;
    }
    if (res.static_check.status === "failed") {
      setError(`Static Check không đạt: ${res.static_check.detail ?? ""}`);
      return;
    }
    setOpen(false);
    setGpu(false);
    const jobId = res.noise_check.job_id;
    if (jobId != null) router.push(`/jobs/${jobId}`);
    else router.refresh();
  }

  return (
    <>
      <Button
        size="sm"
        onClick={() => {
          onHover?.(false);
          setOpen(true);
        }}
        onMouseEnter={() => onHover?.(true)}
        onMouseLeave={() => onHover?.(false)}
        onFocus={() => onHover?.(true)}
        onBlur={() => onHover?.(false)}
        className="whitespace-nowrap"
      >
        <Play aria-hidden />
        Bắt đầu đánh giá
      </Button>
      <Dialog open={open} onOpenChange={setOpen}>
        <DialogContent className="max-w-md" aria-describedby={undefined}>
          <DialogTitle>Bắt đầu đánh giá</DialogTitle>
          <form onSubmit={submit} className="grid gap-4">
            <p className="m-0 mono truncate text-sm text-muted-foreground" title={modelId}>
              {modelId}
            </p>

            {noBench ? (
              <div className="grid justify-items-center gap-3">
                <EmptyState framed={false} image="/images/no-scenario-camera.svg">Tác vụ này chưa có kịch bản.</EmptyState>
                <div className="-mt-4 flex flex-wrap justify-center gap-2">
                  <Button size="sm" type="button" onClick={() => goScenarios("generate")}>
                    <Plus aria-hidden />
                    Sinh kịch bản
                  </Button>
                  <Button size="sm" type="button" variant="outline" onClick={() => goScenarios("import")}>
                    <Download aria-hidden />
                    Nhập từ Hugging Face
                  </Button>
                </div>
              </div>
            ) : caps.supports_noise_set ? (
              <div className="grid gap-1.5">
                <Label htmlFor="qe-bench">Kịch bản</Label>
                <select
                  id="qe-bench"
                  value={active}
                  onChange={(e) => setBench(e.target.value)}
                  className="h-9 w-full rounded-md border bg-background px-2.5 font-mono text-sm"
                >
                  {benches.length === 0 ? (
                    <option value="">{loading ? "Đang tải…" : "Chưa có kịch bản"}</option>
                  ) : (
                    benches.map((b) => (
                      <option key={b.version} value={b.version}>
                        {b.label}
                      </option>
                    ))
                  )}
                </select>
              </div>
            ) : (
              <Notice tone="warn">Tác vụ chưa có sim: chỉ chạy Static Check.</Notice>
            )}

            {caps.supports_early_stop_e01 && !noBench ? (
              <label className="flex cursor-pointer items-center gap-3 text-sm">
                <input type="checkbox" checked={e01} onChange={(e) => setE01(e.target.checked)} className="accent-primary" />
                Dừng sớm nếu E01 (cảnh chuẩn) không đạt
              </label>
            ) : null}

            {noBench ? null : (
              <label className="flex cursor-pointer items-center gap-3 rounded-lg border border-warning/40 bg-warning-soft p-3 text-sm">
                <input type="checkbox" checked={gpu} onChange={(e) => setGpu(e.target.checked)} className="accent-primary" />
                Tôi xác nhận job dùng GPU của máy
              </label>
            )}

            {error ? <Notice tone="error">{error}</Notice> : null}

            <div className="flex justify-end gap-2">
              <Button type="button" variant="outline" onClick={() => setOpen(false)}>
                Đóng
              </Button>
              {noBench ? null : (
                <Button type="submit" disabled={!ready}>
                  {busy ? "Đang xếp hàng…" : "Chạy"}
                </Button>
              )}
            </div>
          </form>
        </DialogContent>
      </Dialog>
    </>
  );
}
