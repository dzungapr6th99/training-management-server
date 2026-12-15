"use client";

import { ChevronDown, Gavel, Loader2, MonitorPlay, RotateCcw, Sparkles } from "lucide-react";
import Link from "next/link";
import { Fragment, useCallback, useEffect, useMemo, useState } from "react";

import { Notice, SuiteTable, Tag, type TagTone } from "@/components/app";
import { decisionLabel } from "@/lib/review";
import { CopilotChatPanel } from "@/components/app/CopilotChatPanel";
import { useBaselineCompare } from "@/components/improve/ImproveDialogs";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog";
import { api, errorMessage, type Schema } from "@/lib/api/client";
import { OUTCOME, runName } from "@/lib/shelfEval";
import { mockFinalTest, mockGate2Runs } from "@/lib/workflowMock";
import { cn } from "@/lib/utils";

import { loadNoiseDev, NoiseDevResults } from "../validate/noise-dev/NoiseDevResults";
import { DecisionDialog } from "./DecisionDialog";
import { FinalReport } from "./FinalReport";
import { JetsonReport } from "./JetsonReport";
import { OnnxDownload } from "./OnnxDownload";
import { type PipelineRow, rowStages } from "../validate/PipelineListAndModal";
import { noiseDevParams } from "./NoiseStageActions";
import type { WorkflowStage } from "./WorkflowBoard";

type Gate1Check = NonNullable<Schema<"Gate1Result">["checks"]>[number];
type EvidenceStage = Schema<"EvidenceStage">;
type PipelineStepItem = { key: string; status: string; summary?: string | null };

type CheckStepKey = "static" | "noise" | "jetson" | "final" | "review";

const STEP_META: { key: CheckStepKey; evidenceKey?: EvidenceStage["key"]; index: number; title: string }[] = [
  { key: "static", evidenceKey: "static", index: 0, title: "1. Kiểm tra tĩnh (Static Check)" },
  { key: "noise", evidenceKey: "noise_dev", index: 1, title: "2. Đánh giá kịch bản (Noise Dev)" },
  { key: "jetson", evidenceKey: "jetson", index: 2, title: "3. Nén & Jetson" },
  { key: "final", evidenceKey: "final", index: 3, title: "4. Final Test" },
  { key: "review", index: 4, title: "5. Duyệt lên robot thật" },
];

function uptoStageIndex(stage: WorkflowStage): number {
  if (stage === "train" || stage === "static") return 0;
  if (stage === "noise") return 1;
  if (stage === "jetson") return 2;
  if (stage === "final") return 3;
  return 4; // "review" | "done"
}

function summarizeGate1(checks: Gate1Check[]) {
  const passN = checks.filter((c) => c.status === "pass").length;
  const warnChecks = checks.filter((c) => c.status === "warn");
  const failChecks = checks.filter((c) => c.status === "fail");
  const skipChecks = checks.filter((c) => c.status === "skip");

  if (failChecks.length > 0) {
    return `Không đạt (${failChecks.length} lỗi, ${passN}/${checks.length} đạt) — cần khắc phục trước bước tiếp theo.`;
  }
  if (warnChecks.length > 0) {
    return `Đạt có cảnh báo (${passN}/${checks.length} đạt, ${warnChecks.length} cảnh báo${skipChecks.length > 0 ? `, ${skipChecks.length} bỏ qua` : ""}).`;
  }
  if (skipChecks.length > 0) {
    return `Đạt các mục bắt buộc (${passN}/${checks.length} đạt, ${skipChecks.length} bỏ qua).`;
  }
  return `Đạt toàn bộ ${passN}/${checks.length} kiểm tra tĩnh.`;
}

function checkStatusTone(status: string | undefined): TagTone {
  if (status === "pass") return "pass";
  if (status === "fail") return "fail";
  if (status === "warn") return "warn";
  return "neutral";
}

function checkStatusLabel(status: string | undefined): string {
  if (status === "pass") return "Đạt";
  if (status === "fail") return "Lỗi";
  if (status === "warn") return "Cảnh báo";
  if (status === "skip") return "Bỏ qua";
  return status ?? "—";
}

export function CheckpointReportModal({
  row,
  stage,
  open,
  onOpenChange,
  onRetrain,
  aiQuestion,
}: {
  row: PipelineRow | null;
  stage: WorkflowStage;
  open: boolean;
  onOpenChange: (open: boolean) => void;
  onRetrain?: () => void;
  /** Mở sẵn khung trợ lý AI và hỏi ngay câu này (nút "Sửa cùng AI"). */
  aiQuestion?: string | null;
}) {
  const [expanded, setExpanded] = useState<Set<CheckStepKey>>(() => new Set());
  const [aiOpen, setAiOpen] = useState(false);
  const [decideOpen, setDecideOpen] = useState(false);
  const [loading, setLoading] = useState(false);
  const [gate1Checks, setGate1Checks] = useState<Gate1Check[] | null>(null);
  const [gate1Error, setGate1Error] = useState<string | null>(null);
  const [pipelineSteps, setPipelineSteps] = useState<PipelineStepItem[] | null>(null);
  const [noiseDev, setNoiseDev] = useState<{
    href: string;
    model: string;
    version: string;
    thr: number;
    data?: Schema<"ShelfLocalResult">;
    error?: string;
  } | null>(null);

  const runId = row?.runId ?? null;
  const maxIdx = uptoStageIndex(stage);

  // Reset UI state whenever a different checkpoint is opened
  useEffect(() => {
    if (!open || !runId) return;
    setExpanded(new Set());
    setAiOpen(Boolean(aiQuestion)); // nút "Sửa cùng AI": mở sẵn trợ lý
    setGate1Checks(null);
    setGate1Error(null);
    setPipelineSteps(null);
    setNoiseDev(null);
  }, [open, runId, aiQuestion]);

  // Fetch Gate 1 + Pipeline details when modal opens
  useEffect(() => {
    if (!open || !runId || runId === "expert") return;
    let alive = true;
    setLoading(true);
    void Promise.all([
      api.GET("/api/gate1", { params: { query: { model_id: runId } } }).catch(() => ({ data: undefined, error: true })),
      api.GET("/api/pipeline", { params: { query: { model_id: runId } } }).catch(() => ({ data: undefined })),
    ]).then(([g1, pl]) => {
      if (!alive) return;
      setLoading(false);
      if (g1.data?.checks) {
        setGate1Checks(g1.data.checks);
      } else {
        setGate1Error("Không tải được chi tiết kiểm tra tĩnh từ backend (/api/gate1).");
      }
      if (pl.data?.steps) {
        setPipelineSteps(pl.data.steps);
      }
    });
    return () => {
      alive = false;
    };
  }, [open, runId]);

  // Lazy-load Noise Dev report only when user expands step 2
  const devStageHref = row?.evidence?.stages.find((s) => s.key === "noise_dev")?.href ?? "";
  const devHref = devStageHref.startsWith("/validate/noise-dev?") ? devStageHref : "";
  const noiseExpanded = expanded.has("noise");
  const devParams = row?.devJob ? null : noiseDevParams(devHref);
  const finalMock = useMemo(() => (row ? mockFinalTest(row.runId) : undefined), [row]);
  const baseline = useBaselineCompare(
    devParams?.version ?? "",
    devParams?.model ?? "",
    devParams?.thr ?? 0.8,
    open && !!devParams,
  );
  useEffect(() => {
    if (!open || !noiseExpanded || !devHref || noiseDev?.href === devHref) return;
    const q = new URLSearchParams(devHref.split("?")[1]);
    const model = q.get("model");
    const version = q.get("version");
    const thr = Number(q.get("thr")) || 0.8;
    if (!model || !version) return;
    let alive = true;
    void loadNoiseDev(version, model, thr).then((res) => {
      if (alive) setNoiseDev({ href: devHref, model, version, thr, ...res });
    });
    return () => {
      alive = false;
    };
  }, [open, noiseExpanded, devHref, noiseDev?.href]);

  const stageItems = useMemo(() => (row ? rowStages(row) : []), [row]);

  const visibleSteps = useMemo(() => {
    if (!row) return [];
    return STEP_META.filter((m) => {
      if (m.index > maxIdx) return false;
      if (m.evidenceKey) {
        const ev = row.evidence?.stages.find((s) => s.key === m.evidenceKey);
        if (ev?.status === "not_required") return false;
      }
      return true;
    });
  }, [row, maxIdx]);

  const remainingCount = useMemo(() => {
    if (!row) return 0;
    return STEP_META.filter((m) => {
      if (m.index <= maxIdx) return false;
      if (m.evidenceKey) {
        const ev = row.evidence?.stages.find((s) => s.key === m.evidenceKey);
        if (ev?.status === "not_required") return false;
      }
      return true;
    }).length;
  }, [row, maxIdx]);

  function toggleStep(key: CheckStepKey) {
    setExpanded((prev) => {
      const next = new Set(prev);
      if (next.has(key)) next.delete(key);
      else next.add(key);
      return next;
    });
  }

  const stepSummaryLine = useCallback(
    (m: (typeof STEP_META)[number]): string => {
      if (!row) return "";
      if (m.key === "static") {
        if (gate1Checks) return summarizeGate1(gate1Checks);
        const ev = row.evidence?.stages.find((s) => s.key === "static");
        return ev?.summary ?? stageItems[0]?.label ?? "Chờ kiểm tra tĩnh";
      }
      if (m.key === "noise") {
        if (row.devJob) return `Job #${row.devJob.id} (${row.devJob.status === "running" ? "Đang chạy" : "Đang xếp hàng"})`;
        if (row.devSummary) {
          const out = OUTCOME[row.devSummary.outcome];
          return `${out?.label ?? row.devSummary.outcome}: ${row.devSummary.passed}/${row.devSummary.supported} bộ thử đạt${row.devSummary.infer_ms_mean != null ? ` · ${row.devSummary.infer_ms_mean} ms` : ""}`;
        }
        return row.evidence?.stages.find((s) => s.key === "noise_dev")?.summary ?? "Chưa chạy đánh giá kịch bản";
      }
      if (m.key === "jetson") {
        if (row.jetsonJob) return `Job #${row.jetsonJob.id} (${row.jetsonJob.status === "running" ? "Đang chạy" : "Đang xếp hàng"})`;
        const plG2 = pipelineSteps?.find((s) => s.key === "gate2");
        return row.evidence?.stages.find((s) => s.key === "jetson")?.summary ?? plG2?.summary ?? "Chưa chạy kiểm tra Jetson";
      }
      if (m.key === "final") {
        if (row.testJob) return `Job #${row.testJob.id} (${row.testJob.status === "running" ? "Đang chạy" : "Đang xếp hàng"})`;
        if (row.testSummary) {
          const out = OUTCOME[row.testSummary.outcome];
          return `${out?.label ?? row.testSummary.outcome}: ${row.testSummary.passed}/${row.testSummary.supported} bộ thử đạt`;
        }
        return row.evidence?.stages.find((s) => s.key === "final")?.summary ?? "Chưa chạy Final Test";
      }
      const plRev = pipelineSteps?.find((s) => s.key === "review");
      if (row.reviewDecision === "approve") return plRev?.summary ?? "Đã duyệt đưa lên robot thật";
      if (row.reviewDecision === "override") return plRev?.summary ?? "Vượt cảnh báo, đưa lên robot thật";
      if (row.reviewDecision === "reject") return plRev?.summary ?? "Đã từ chối — cần cải thiện lại";
      return plRev?.summary ?? "Chờ người duyệt xem xét bằng chứng";
    },
    [row, gate1Checks, stageItems, pipelineSteps],
  );

  const aiContext = useMemo(() => {
    if (!row) return "";
    const lines = [
      `Checkpoint: ${row.runId}`,
      `Model: ${row.modelType}${row.robotId ? ` | Robot: ${row.robotId}` : ""}${row.taskId ? ` | Tác vụ: ${row.taskName ?? row.taskId}` : ""}`,
      `Bước hiện tại trên Workflow: ${stage}`,
      `Tóm tắt các bước tới hiện tại:`,
      ...visibleSteps.map((m) => {
        const st = stageItems[m.index];
        return `- ${m.title} [${st?.label ?? "—"}]: ${stepSummaryLine(m)}`;
      }),
    ];
    if (gate1Checks && gate1Checks.length > 0) {
      lines.push("Chi tiết Static Check (Gate 1):");
      for (const c of gate1Checks) {
        lines.push(`  • [${c.status}] ${c.label}: ${c.reason}`);
      }
    }
    if (row.evidence?.blockers && row.evidence.blockers.length > 0) {
      lines.push(`Điểm đang chặn duyệt: ${row.evidence.blockers.join("; ")}`);
    }
    return lines.join("\n");
  }, [row, stage, visibleSteps, stageItems, gate1Checks, stepSummaryLine]);

  const hasFail = visibleSteps.some((m) => stageItems[m.index]?.tone === "fail");
  // Bước Duyệt không còn là một mục trong danh sách: tới bước đó thì chân modal có hai nút quyết định.
  const canDecide = visibleSteps.some((m) => m.key === "review");
  const decision = row?.reviewDecision ? decisionLabel(row.reviewDecision) : null;

  return (
    <Dialog open={open && row !== null} onOpenChange={onOpenChange}>
      <DialogContent
        className={cn(
          // cột minmax(0,1fr): bảng / thẻ số rộng trong báo cáo co lại theo modal thay vì đẩy tràn ra ngoài
          "grid-cols-[minmax(0,1fr)] transition-all",
          canDecide ? "grid-rows-[auto_minmax(0,1fr)_auto]" : "grid-rows-[auto_minmax(0,1fr)]",
          // mở trợ lý: modal cao cố định để hàng giữa có chiều cao xác định, khung chat cuộn bên trong thay vì dài ra
          aiOpen ? "h-[calc(100svh-2rem)] max-w-[95vw] sm:max-w-6xl" : "max-w-3xl",
        )}
      >
        <div className="flex flex-wrap items-start justify-between gap-3 pr-8 sm:flex-nowrap">
          <div className="min-w-0 sm:flex-1">
            <DialogTitle className="mono truncate" title={row?.runId}>
              {row ? runName(row.runId) : ""}
            </DialogTitle>
            <DialogDescription className="mt-0.5">
              Báo cáo kiểm tra từng bước tới hiện tại
              {row?.modelType && row.modelType !== "?" ? ` · ${row.modelType}` : ""}
              {row?.robotId ? ` · ${row.robotId}` : ""}
              {row?.taskName || row?.taskId ? ` · ${row.taskName ?? row.taskId}` : ""}
            </DialogDescription>
          </div>
          <div className="flex shrink-0 flex-wrap items-center gap-2">
            {hasFail && onRetrain && stage !== "static" ? (
              <Button
                size="sm"
                variant="outline"
                onClick={() => {
                  onOpenChange(false);
                  onRetrain();
                }}
              >
                <RotateCcw className="size-3.5" aria-hidden />
                Huấn luyện lại
              </Button>
            ) : null}
            {row && (row.reviewDecision === "approve" || row.reviewDecision === "override") ? (
              <LiveButton modelId={row.runId} />
            ) : null}
            <Button
              size="sm"
              variant={aiOpen ? "default" : "outline"}
              onClick={() => setAiOpen((v) => !v)}
              aria-pressed={aiOpen}
            >
              <Sparkles className="size-3.5" aria-hidden />
              {aiOpen ? "Ẩn trợ lý AI" : "Hỏi AI"}
            </Button>
          </div>
        </div>

        {row ? (
          <div className={cn("grid min-h-0 auto-rows-[minmax(0,1fr)] gap-4 pt-1", aiOpen ? "grid-cols-1 lg:grid-cols-[1.35fr_1fr]" : "grid-cols-1")}>
            <div className="flex min-h-0 min-w-0 flex-col gap-2.5 overflow-y-auto pr-1 [&>*]:shrink-0">
              {visibleSteps.filter((m) => m.key !== "review").map((m) => {
                const isOpen = expanded.has(m.key);
                const item = stageItems[m.index];
                const tone: TagTone = (item?.tone as TagTone) ?? "neutral";
                const ev = m.evidenceKey ? row.evidence?.stages.find((s) => s.key === m.evidenceKey) : undefined;
                const summary = stepSummaryLine(m);

                return (
                  <Fragment key={m.key}>
                  <div className="overflow-hidden rounded-xl border bg-card">
                    <button
                      type="button"
                      onClick={() => toggleStep(m.key)}
                      aria-expanded={isOpen}
                      className="flex w-full items-center gap-3 px-4 py-3 text-left transition-colors hover:bg-muted/40"
                    >
                      <ChevronDown
                        className={cn(
                          "size-4 shrink-0 text-muted-foreground transition-transform",
                          !isOpen && "-rotate-90",
                        )}
                        aria-hidden
                      />
                      <div className="min-w-0 flex-1">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="text-sm font-semibold text-foreground">{m.title}</span>
                          <Tag tone={tone}>
                            {item?.running ? (
                              <span className="inline-flex items-center gap-1">
                                <Loader2 className="size-3 animate-spin" aria-hidden />
                                {item.label}
                              </span>
                            ) : (
                              (item?.label ?? "—")
                            )}
                          </Tag>
                        </div>
                        <p className="m-0 mt-1 truncate text-xs text-muted-foreground">{summary}</p>
                      </div>
                      <span className="shrink-0 text-xs font-medium text-primary">
                        {isOpen ? "Thu gọn" : "Chi tiết"}
                      </span>
                    </button>

                    {isOpen ? (
                      <div className="grid grid-cols-[minmax(0,1fr)] gap-3 border-t bg-muted/15 px-4 py-3 text-sm">
                        {m.key === "static" ? (
                          loading && !gate1Checks ? (
                            <div className="flex items-center gap-2 text-xs text-muted-foreground">
                              <Loader2 className="size-3.5 animate-spin" aria-hidden />
                              Đang tải báo cáo kiểm tra tĩnh…
                            </div>
                          ) : gate1Error ? (
                            <Notice tone="error">{gate1Error}</Notice>
                          ) : gate1Checks && gate1Checks.length > 0 ? (
                            <div className="grid gap-2">
                              {gate1Checks.map((c) => (
                                <div
                                  key={c.name}
                                  className={cn(
                                    "flex items-start justify-between gap-3 rounded-lg border px-3 py-2 text-xs",
                                    c.status === "fail"
                                      ? "border-danger/40 bg-danger-soft/40"
                                      : c.status === "warn"
                                        ? "border-warning/40 bg-warning-soft/40"
                                        : "bg-card",
                                  )}
                                >
                                  <div className="grid min-w-0 gap-0.5">
                                    <span className="font-medium text-foreground">{c.label}</span>
                                    <span className="text-muted-foreground [overflow-wrap:anywhere]">{c.reason}</span>
                                  </div>
                                  <Tag tone={checkStatusTone(c.status)}>{checkStatusLabel(c.status)}</Tag>
                                </div>
                              ))}
                            </div>
                          ) : (
                            <Notice>Chưa có chi tiết kiểm tra tĩnh cho checkpoint này.</Notice>
                          )
                        ) : m.key === "noise" ? (
                          row.devJob ? (
                            <Notice tone="info">
                              Đang chạy đánh giá kịch bản —{" "}
                              <Link href={`/jobs/${row.devJob.id}`} className="mono underline">
                                Job #{row.devJob.id} →
                              </Link>
                            </Notice>
                          ) : devHref ? (
                            noiseDev?.href === devHref ? (
                              noiseDev.data ? (
                                <NoiseDevResults
                                  model={noiseDev.model}
                                  version={noiseDev.version}
                                  thr={noiseDev.thr}
                                  data={noiseDev.data}
                                  actions={false}
                                  baseline={baseline}
                                />
                              ) : (
                                <Notice tone="error">{noiseDev.error ?? "Không tải được báo cáo kịch bản."}</Notice>
                              )
                            ) : (
                              <div className="flex items-center gap-2 text-xs text-muted-foreground">
                                <Loader2 className="size-3.5 animate-spin" aria-hidden />
                                Đang tải báo cáo đánh giá kịch bản…
                              </div>
                            )
                          ) : row.devSummary ? (
                            <SuiteTable summary={row.devSummary} />
                          ) : (
                            <StageFallbackDetail stage={ev} />
                          )
                        ) : m.key === "jetson" ? (
                          row.jetsonJob ? (
                            <Notice tone="info">
                              Đang chạy kiểm tra Jetson —{" "}
                              <Link href={`/jobs/${row.jetsonJob.id}`} className="mono underline">
                                Job #{row.jetsonJob.id} →
                              </Link>
                            </Notice>
                          ) : (
                            <JetsonReport
                              modelId={row.runId}
                              mockRuns={mockGate2Runs(row.runId)}
                              fallback={
                                <StageFallbackDetail
                                  stage={ev}
                                  extraSummary={pipelineSteps?.find((s) => s.key === "gate2")?.summary}
                                />
                              }
                            />
                          )
                        ) : m.key === "final" ? (
                          devParams || finalMock !== undefined ? (
                            <FinalReport
                              model={row.runId}
                              version={devParams?.version ?? "v2"}
                              thr={devParams?.thr ?? 0.8}
                              mock={finalMock}
                              fallback={<StageFallbackDetail stage={ev} />}
                            />
                          ) : row.testJob ? (
                            <Notice tone="info">
                              Đang chạy Final Test —{" "}
                              <Link href={`/jobs/${row.testJob.id}`} className="mono underline">
                                Job #{row.testJob.id} →
                              </Link>
                            </Notice>
                          ) : row.testSummary ? (
                            <SuiteTable summary={row.testSummary} />
                          ) : (
                            <StageFallbackDetail stage={ev} />
                          )
                        ) : (
                          null
                        )}
                      </div>
                    ) : null}
                  </div>
                  </Fragment>
                );
              })}

              {remainingCount > 0 ? (
                <p className="m-0 px-1 pt-1 text-xs text-muted-foreground">
                  Còn {remainingCount} bước phía sau sẽ mở khi checkpoint vượt qua bước hiện tại.
                </p>
              ) : null}
            </div>

            {aiOpen ? (
              <div className="min-h-[420px] lg:h-full lg:min-h-0">
                <CopilotChatPanel
                  className="h-full"
                  storageKey={`wf-report-ai:${row.runId}${aiQuestion ? ":fix" : ""}`}
                  contextBlock={aiContext}
                  autoAsk={aiQuestion ?? undefined}
                  suggestions={[
                    "Tóm tắt nhanh tình trạng checkpoint này",
                    "Vì sao bị lỗi hoặc cảnh báo và cách khắc phục?",
                    "Bước tiếp theo cần làm gì?",
                  ]}
                  onClose={() => setAiOpen(false)}
                />
              </div>
            ) : null}
          </div>
        ) : null}
        {row && canDecide ? (
          <div className="flex flex-wrap items-center gap-2 border-t pt-3">
            {decision ? (
              <span className="flex items-center gap-1.5 text-xs text-muted-foreground">
                Quyết định hiện tại <Tag tone={decision.tone}>{decision.label}</Tag>
              </span>
            ) : null}
            {/* Đã Từ chối: checkpoint không lên robot nữa, việc tiếp theo là Huấn luyện lại (nút ở đầu modal), không quyết định lại. */}
            {row.reviewDecision === "approve" || row.reviewDecision === "override" ? (
              // Đã Đồng ý / Vượt cảnh báo (checkpoint ở Lên robot thật): không quyết định lại; không gửi lệnh tới robot
              // (NFR1), người dùng tự tải bản nén ONNX đã đo trên Jetson.
              <div className="ml-auto">
                <OnnxDownload modelId={row.runId} mock={finalMock !== undefined} />
              </div>
            ) : row.reviewDecision !== "reject" ? (
            <div className="ml-auto flex flex-wrap gap-2">
              <Button size="lg" variant="outline" onClick={() => onOpenChange(false)}>
                Suy nghĩ thêm
              </Button>
              <Button size="lg" onClick={() => setDecideOpen(true)}>
                <Gavel aria-hidden />
                Đưa ra quyết định
              </Button>
            </div>
            ) : null}
          </div>
        ) : null}
        {row ? (
          <DecisionDialog
            open={decideOpen}
            onOpenChange={setDecideOpen}
            modelId={row.runId}
            evidence={row.evidence}
            mock={finalMock !== undefined}
            onSaved={() => onOpenChange(false)}
          />
        ) : null}
      </DialogContent>
    </Dialog>
  );
}

function StageFallbackDetail({
  stage,
  extraSummary,
}: {
  stage: EvidenceStage | undefined;
  extraSummary?: string | null;
}) {
  if (!stage && !extraSummary) {
    return <p className="m-0 text-xs text-muted-foreground">Bước này chưa có dữ liệu chi tiết.</p>;
  }
  return (
    <div className="grid gap-2 text-xs">
      <p className="m-0 text-foreground">{stage?.summary ?? extraSummary}</p>
      {stage?.warning ? <p className="m-0 text-warning">⚠ {stage.warning}</p> : null}
      {stage?.job_id != null ? (
        <Link href={`/jobs/${stage.job_id}`} className="mono text-primary underline">
          Xem Job #{stage.job_id}
          {stage.job_status ? ` (${stage.job_status})` : ""} →
        </Link>
      ) : null}
    </div>
  );
}

/** Checkpoint đã duyệt: mở phiên chạy thử trên Jetson nối sim của GPU runner (ADR-028), rồi sang trang /live/{job}. */
function LiveButton({ modelId }: { modelId: string }) {
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const start = async () => {
    setBusy(true);
    setErr(null);
    const r = await api.POST("/api/live", { body: { model_id: modelId, max_minutes: 20 } }).catch(() => ({ data: undefined, error: undefined }));
    setBusy(false);
    if (r.data?.job_id != null) window.location.assign(`/live/${r.data.job_id}`);
    else setErr(errorMessage(r.error) || "Không mở được phiên");
  };
  return (
    <span className="inline-flex items-center gap-2">
      <Button size="sm" variant="outline" onClick={start} disabled={busy} title="Model chạy trên Jetson, robot trong mô phỏng, xem và ra lệnh trực tiếp">
        {busy ? <Loader2 className="size-3.5 animate-spin" aria-hidden /> : <MonitorPlay className="size-3.5" aria-hidden />}
        Chạy thử trực tiếp
      </Button>
      {err ? <span className="max-w-56 text-xs text-destructive">{err}</span> : null}
    </span>
  );
}
