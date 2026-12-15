"use client";

import { ChevronDown, Loader2, Rocket } from "lucide-react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";

import { Button, Notice, StatCards, SuiteTable, Tag } from "@/components/app";
import { CheckpointHistoryPanel } from "@/components/CheckpointHistoryPanel";
import { CopilotChatPanel } from "@/components/app/CopilotChatPanel";
import { STAGE_NAMES, type StageItem, StageStepper, StageTrack } from "@/components/pipeline/StageFlow";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { api, errorMessage, type Schema } from "@/lib/api/client";
import { lineageHref } from "@/lib/format";
import { FAILURE_LABEL, OUTCOME, pct, runName, type ShelfAnnotationsResponse } from "@/lib/shelfEval";
import { SUITES } from "@/lib/shelfSuites";
import { cn } from "@/lib/utils";

import { FinalTestForm } from "./final-test/FinalTestForm";
import { NoiseDevActions } from "./noise-dev/NoiseDevActions";
import { loadNoiseDev, NoiseDevResults } from "./noise-dev/NoiseDevResults";

type EvalSummary = Schema<"ShelfEvalSummary">;
type Evidence = Schema<"ApprovalEvidence">;
type EvidenceStage = Schema<"EvidenceStage">;
type Tone = "neutral" | "pass" | "fail" | "warn" | "info";
type Gate1Check = NonNullable<Schema<"Gate1Result">["checks"]>[number];
export type StageKey = "s1" | "s2" | "s3" | "s4" | "s5";

export type ActiveJobRef = { id: number; status: string };

export type PipelineRow = {
  runId: string;
  modelType: string;
  robotId?: string | null;
  taskId?: string | null;
  taskName?: string | null;
  /** Dataset train, chỉ có khi checkpoint được huấn luyện trên hệ thống. */
  datasetId?: string | null;
  /** Kiểu đánh giá của tác vụ, từ capabilities của backend (`local_fc` = kịch bản của tác vụ lấy hàng và bàn giao). */
  evalKind?: string | null;
  lineageId?: string | null;
  /** Tên dòng model (`/api/lineages`: tên đặt tay, không có thì id run gốc). */
  lineageName?: string | null;
  /** Thứ tự run trong dòng model ("Lần N", như cây dòng model). */
  runNo?: number | null;
  benchmark: string;
  gate1Overall?: string | null;
  gate1Warnings?: number;
  gate1Failed?: number;
  gate2Verdict?: string | null;
  reviewDecision?: string | null;
  devSummary?: EvalSummary;
  testSummary?: EvalSummary;
  devJob?: ActiveJobRef;
  testJob?: ActiveJobRef;
  jetsonJob?: ActiveJobRef;
  /** Bằng chứng duyệt từ backend (`GET /api/reviews/evidence`): trạng thái 4 bước và lý do chưa Đồng ý được. */
  evidence?: Evidence;
};


const EVIDENCE_TAG: Record<EvidenceStage["status"], { tone: Tone; label: string }> = {
  pass: { tone: "pass", label: "Đạt" },
  warn: { tone: "warn", label: "Cảnh báo" },
  fail: { tone: "fail", label: "Không đạt" },
  running: { tone: "info", label: "Đang chạy" },
  missing: { tone: "neutral", label: "Chưa chạy" },
  stopped: { tone: "warn", label: "Đã dừng" },
  not_required: { tone: "neutral", label: "Không áp dụng" },
};

/** Mốc đối chứng không phải model học được: gọi bằng tên dễ hiểu thay cho loại model ("?"). */
const BASELINE_LABEL: Record<string, string> = {
  classic_bt: "Behaviour Tree",
  hybrid_bt: "Behaviour Tree + VLM",
  expert: "Expert có kịch bản",
};

function stageOf(r: PipelineRow, key: EvidenceStage["key"]): EvidenceStage | undefined {
  return r.evidence?.stages.find((s) => s.key === key);
}

function evidenceTag(s: EvidenceStage | undefined): { tone: Tone; label: string } | undefined {
  if (!s) return undefined;
  const t = EVIDENCE_TAG[s.status];
  return s.status === "running" && s.job_status === "queued" ? { tone: "info", label: "Đang xếp hàng" } : t;
}

/** Lý do chưa chạy được bước `upto` (Jetson / Final) hoặc chưa duyệt được, đọc từ bằng chứng của backend. */
function blockersBefore(r: PipelineRow, upto: "jetson" | "final" | "approve"): string[] {
  const ev = r.evidence;
  if (!ev) return ["Không đọc được bằng chứng đánh giá từ backend"];
  if (upto === "approve") return ev.blockers ?? [];
  const order = ["static", "noise_dev", "jetson", "final"] as const;
  const before = order.slice(0, order.indexOf(upto));
  return ev.stages
    .filter((s) => (before as readonly string[]).includes(s.key) && (s.status === "fail" || s.status === "missing" || s.status === "running"))
    .filter((s) => upto !== "final" || s.key !== "jetson" || s.blocks)
    .map((s) => `${s.label}: ${s.summary}`);
}

function jobLabel(job: ActiveJobRef) {
  return job.status === "running" ? "Đang chạy" : "Đang xếp hàng";
}

function gate1Badge(r: PipelineRow): { tone: "neutral" | "pass" | "fail" | "warn"; label: string } {
  if (r.runId === "expert") return { tone: "neutral", label: "Mốc" };
  if (r.gate1Overall === "fail" || (r.gate1Failed ?? 0) > 0) {
    return { tone: "fail", label: `${r.gate1Failed ?? 1} lỗi` };
  }
  if ((r.gate1Warnings ?? 0) > 0) {
    return { tone: "warn", label: `${r.gate1Warnings} cảnh báo` };
  }
  if (r.gate1Overall === "pass") return { tone: "pass", label: "Đạt" };
  if (r.gate1Overall === "incomplete") return { tone: "pass", label: "Đạt (có bỏ qua)" };
  return { tone: "neutral", label: "Chờ kiểm" };
}

/** Năm bước của một lượt cho đường tiến trình (cùng nhãn với chi tiết lượt). */
export function rowStages(r: PipelineRow): StageItem[] {
  const devOut = r.devSummary ? OUTCOME[r.devSummary.outcome] : undefined;
  const testOut = r.testSummary ? OUTCOME[r.testSummary.outcome] : undefined;
  const fromJob = (job: ActiveJobRef | undefined) => (job ? { tone: "info" as const, label: jobLabel(job), running: true } : undefined);
  const ev = (key: EvidenceStage["key"], fallback: string): StageItem => {
    const t = evidenceTag(stageOf(r, key));
    return t ? { ...t, running: stageOf(r, key)?.status === "running" } : { tone: "neutral", label: fallback };
  };
  const g1 = gate1Badge(r);
  return [
    { tone: g1.tone, label: g1.label },
    fromJob(r.devJob) ??
      (r.devSummary && devOut
        ? { tone: devOut.tone as StageItem["tone"], label: `${devOut.label} ${r.devSummary.passed}/${r.devSummary.supported}` }
        : ev("noise_dev", "Chưa chạy")),
    fromJob(r.jetsonJob) ??
      (stageOf(r, "jetson")
        ? ev("jetson", "—")
        : r.gate2Verdict === "pass"
          ? { tone: "pass", label: "Đạt" }
          : r.gate2Verdict === "fail"
            ? { tone: "fail", label: "Rớt" }
            : r.gate2Verdict === "warn"
              ? { tone: "warn", label: "Cảnh báo" }
              : { tone: "neutral", label: "—" }),
    fromJob(r.testJob) ??
      (r.testSummary && testOut ? { tone: testOut.tone as StageItem["tone"], label: testOut.label } : ev("final", "Chờ chọn")),
    r.reviewDecision === "approve"
      ? { tone: "pass", label: "Đã duyệt" }
      : r.reviewDecision === "reject"
        ? { tone: "fail", label: "Từ chối" }
        : { tone: "neutral", label: "Chờ duyệt" },
  ];
}

function summarizeGate1(checks: Gate1Check[]) {
  const passN = checks.filter((c) => c.status === "pass").length;
  const warnChecks = checks.filter((c) => c.status === "warn");
  const failChecks = checks.filter((c) => c.status === "fail");
  const skipChecks = checks.filter((c) => c.status === "skip");

  let headline = `Đạt toàn bộ ${passN}/${checks.length} kiểm tra tĩnh — sẵn sàng chạy sim.`;
  if (failChecks.length > 0) {
    headline = `Không đạt (${failChecks.length} lỗi) — cần khắc phục trước khi chạy sim hoặc deploy.`;
  } else if (warnChecks.length > 0) {
    headline = `Đủ điều kiện chạy sim (${passN}/${checks.length} đạt), lưu ý ${warnChecks.length} cảnh báo${skipChecks.length > 0 ? ` và ${skipChecks.length} mục bỏ qua` : ""}.`;
  } else if (skipChecks.length > 0) {
    headline = `Đạt các kiểm tra bắt buộc (${passN}/${checks.length} đạt, ${skipChecks.length} mục không áp dụng nên bỏ qua).`;
  }
  return { headline, passN, warnChecks, failChecks, skipChecks };
}

function summarizeNoiseCheck(summary: EvalSummary, ann: ShelfAnnotationsResponse | null) {
  const supported = summary.suites.filter((s) => s.state !== "unsupported");
  const e01 = supported.find((s) => s.suite === "E01");
  const e01Pct = e01 && e01.n > 0 ? Math.round((e01.k / e01.n) * 100) : null;
  const zeroSuites = supported.filter((s) => s.n > 0 && s.k === 0).map((s) => s.suite);
  const earlyStopped = Boolean(e01 && e01.state === "fail" && supported.some((s) => s.suite !== "E01" && s.n === 0));

  const counts = Object.entries(ann?.failure_counts ?? {}).sort((a, b) => b[1] - a[1]);
  const topFailures = counts
    .slice(0, 3)
    .map(([k, n]) => `${n} ${FAILURE_LABEL[k]?.toLowerCase() ?? k}`)
    .join(", ");
  const handoffs = supported.reduce((acc, s) => acc + (s.handoffs ?? 0), 0);
  const inferStr = summary.infer_ms_mean != null ? `${summary.infer_ms_mean} ms` : null;

  if (summary.passed === summary.supported && summary.supported > 0) {
    return {
      headline: `Đạt toàn bộ ${summary.passed}/${summary.supported} bộ thử${e01Pct != null ? ` (cảnh chuẩn: ${e01Pct}%)` : ""}.`,
      diagnosis: `Suy luận ổn định${inferStr ? ` (${inferStr})` : ""}${summary.robustness_delta != null ? `, độ bền Δ ${Math.round(summary.robustness_delta * 100)} điểm %` : ""}. Có thể chuyển sang bước tiếp theo.`,
    };
  }

  const parts: string[] = [`${summary.passed}/${summary.supported} bộ thử đạt`];
  if (e01 && e01Pct != null) parts.push(`cảnh chuẩn ${e01.k}/${e01.n}`);
  const zeroOthers = zeroSuites.filter((x) => x !== "E01");
  if (zeroOthers.length > 0) {
    parts.push(`về 0% ở ${zeroOthers.slice(0, 4).map(suiteName).join(", ")}${zeroOthers.length > 4 ? "…" : ""}`);
  }
  const headline = parts.join(" · ");

  let diagnosis = "";
  if (e01Pct != null && e01Pct < 50) {
    const speedNote = inferStr ? `Tốc độ suy luận bình thường (${inferStr}), nhưng ` : "";
    const causeNote = topFailures
      ? `lỗi chủ yếu là ${topFailures}${handoffs > 0 ? ` (${handoffs} lượt phải chuyển cho người)` : ""}`
      : handoffs > 0
        ? `${handoffs} lượt robot bỏ và phải chuyển cho người`
        : "tỉ lệ thành công rất thấp";
    const stopNote = earlyStopped ? " [Đã dừng sớm ngay sau cảnh chuẩn để tiết kiệm GPU]" : "";
    diagnosis = `${speedNote}thất bại ngay từ cảnh chuẩn (${e01Pct}%) — ${causeNote}.${stopNote} Chính sách closed-loop chưa đủ mạnh (thiếu dữ liệu đa dạng hoặc overfit loss tĩnh), chưa phải do nhiễu đơn thuần. Gợi ý: kiểm tra checkpoint sớm hơn hoặc bấm "Huấn luyện thêm" chọn cảnh chuẩn để sinh thêm demo.`;
  } else {
    const causeNote = topFailures ? `Lỗi chính: ${topFailures}. ` : "";
    diagnosis = `Cảnh chuẩn ổn${e01Pct != null ? ` (${e01Pct}%)` : ""}, nhưng giảm khi gặp nhiễu. ${causeNote}Gợi ý: bấm "Huấn luyện thêm" và chọn các bộ thử bị rớt để tăng cường dữ liệu đúng vùng yếu.`;
  }

  return { headline, diagnosis };
}

/** Tên checkpoint trong nhóm dòng model: "Lần N · bước 40.000" (id đầy đủ ở tooltip). */
function checkpointLabel(r: PipelineRow): string {
  const [run, ckpt] = r.runId.split("/");
  const step = ckpt && /^\d+$/.test(ckpt) ? `bước ${Number(ckpt).toLocaleString("vi-VN")}` : ckpt;
  const runPart = r.runNo != null ? `Lần ${r.runNo}` : run;
  return step ? `${runPart} · ${step}` : runPart;
}

/** Tên bộ thử cho câu tóm tắt (mã như E02 chỉ hiện ở bảng định nghĩa bộ thử). */
function suiteName(code: string): string {
  return SUITES.find((x) => x.key === code)?.name ?? code;
}

export function PipelineListAndModal({
  rows,
  testBenchmarks,
  threshold = 80,
  standalone = false,
  embedded = false,
  initialOpen,
  initialStage,
}: {
  rows: PipelineRow[];
  testBenchmarks: string[];
  threshold?: number;
  standalone?: boolean;
  /** Mở sẵn modal của checkpoint này (`/validate?open=…`), để các màn khác liên kết thẳng tới một bước. */
  initialOpen?: string;
  initialStage?: StageKey;
  /** Trong một thẻ đã có tiêu đề (CollapsibleCard ở trang checkpoint): bỏ tiêu đề, viền và khoảng trên của thẻ. */
  embedded?: boolean;
}) {
  const router = useRouter();
  const [selectedId, setSelectedId] = useState<string | null>(() =>
    standalone
      ? (rows[0]?.runId ?? null)
      : initialOpen && rows.some((r) => r.runId === initialOpen)
        ? initialOpen
        : null,
  );
  const [activeStage, setActiveStage] = useState<StageKey>(initialStage ?? "s2");
  const [gate1Checks, setGate1Checks] = useState<Gate1Check[] | null>(null);
  const [gate2Summary, setGate2Summary] = useState<{ status: string; detail: string } | null>(null);
  const [reviewSummary, setReviewSummary] = useState<{ status: string; detail: string } | null>(null);
  const [reviewNote, setReviewNote] = useState("");
  const [busy, setBusy] = useState(false);
  const [noiseDev, setNoiseDev] = useState<{ href: string; data?: Schema<"ShelfLocalResult">; error?: string } | null>(
    null,
  );
  const [err, setErr] = useState<string | null>(null);
  const [finalJobId, setFinalJobId] = useState<number | null>(null);
  const [jetsonJobId, setJetsonJobId] = useState<number | null>(null);
  const [gate1Open, setGate1Open] = useState(false);
  const [improveOpen, setImproveOpen] = useState(false);
  const [improveData, setImproveData] = useState<ShelfAnnotationsResponse | null>(null);
  const [improveLoading, setImproveLoading] = useState(false);
  const [improveErr, setImproveErr] = useState<string | null>(null);
  const [selectedSuites, setSelectedSuites] = useState<Set<string>>(() => new Set());
  const [curateName, setCurateName] = useState("curated_v1");
  const [curateDemos, setCurateDemos] = useState(100);
  const [curateJob, setCurateJob] = useState<{ id: number; dataset: string } | null>(null);
  const [aiOpen, setAiOpen] = useState(false);
  const [historyOpen, setHistoryOpen] = useState(false);
  const [robotFilter, setRobotFilter] = useState("");
  const [taskFilter, setTaskFilter] = useState("");
  const [modelFilter, setModelFilter] = useState("");
  const [queryFilter, setQueryFilter] = useState("");
  const [groupByModel, setGroupByModel] = useState(true);
  const [collapsedGroups, setCollapsedGroups] = useState<Set<string>>(() => new Set());

  const robotOptions = [...new Set(rows.map((r) => r.robotId).filter((x): x is string => Boolean(x)))].sort();
  const taskOptions = [...new Set(rows.map((r) => r.taskId).filter((x): x is string => Boolean(x)))].sort();
  const modelOptions = [...new Set(rows.map((r) => r.modelType).filter((x) => x && x !== "?"))].sort();

  const filteredRows = rows.filter((r) => {
    if (robotFilter && r.robotId !== robotFilter) return false;
    if (taskFilter && r.taskId !== taskFilter) return false;
    if (modelFilter && r.modelType !== modelFilter) return false;
    if (queryFilter.trim()) {
      const q = queryFilter.trim().toLowerCase();
      const hay = `${r.runId} ${r.lineageId ?? ""} ${r.lineageName ?? ""} ${r.modelType} ${r.robotId ?? ""} ${r.taskId ?? ""}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  const grouped = (() => {
    const map = new Map<string, PipelineRow[]>();
    for (const r of filteredRows) {
      const key = r.lineageId || (r.runId.includes("/") ? r.runId.split("/")[0] : r.runId);
      const list = map.get(key) ?? [];
      list.push(r);
      map.set(key, list);
    }
    return [...map.entries()].map(([key, items]) => {
      const approvedCount = items.filter((x) => x.reviewDecision === "approve").length;
      const devPassCount = items.filter((x) => x.devSummary?.outcome === "pass").length;
      const runningCount = items.filter((x) => x.devJob || x.testJob || x.jetsonJob).length;
      const first = items[0];
      return { key, items, approvedCount, devPassCount, runningCount, first };
    });
  })();

  function toggleGroup(key: string) {
    setCollapsedGroups((prev) => {
      const next = new Set(prev);
      if (next.has(key)) next.delete(key);
      else next.add(key);
      return next;
    });
  }

  const selected = rows.find((r) => r.runId === selectedId) ?? null;
  // Final Test của bộ thử cũ chạy trên CÙNG bộ với Noise Check (Dev) của bằng chứng (không chọn bộ khác).
  const pairedTestBench = selected && testBenchmarks.includes(selected.benchmark) ? selected.benchmark : "";
  // Kết quả gộp Noise Check (Dev) của tác vụ lấy hàng và bàn giao: hiện ngay trong bước 2 (đọc khi mở bước đó)
  const devStageHref = selected ? (stageOf(selected, "noise_dev")?.href ?? "") : "";
  const devHref = devStageHref.startsWith("/validate/noise-dev?") ? devStageHref : "";
  useEffect(() => {
    if ((activeStage !== "s2" && activeStage !== "s4") || !devHref || noiseDev?.href === devHref) return;
    const q = new URLSearchParams(devHref.split("?")[1]);
    const model = q.get("model");
    const version = q.get("version");
    if (!model || !version) return;
    let alive = true;
    void loadNoiseDev(version, model, Number(q.get("thr")) || 0.8).then((r) => {
      if (alive) setNoiseDev({ href: devHref, ...r });
    });
    return () => {
      alive = false;
    };
  }, [activeStage, devHref, noiseDev?.href]);
  const devQ = devHref ? new URLSearchParams(devHref.split("?")[1]) : null;
  const [finalOpen, setFinalOpen] = useState(false);

  /** Nút của stage đang chọn, đặt ở góc trên của Pipeline (thay nút Lịch sử). */
  function renderStageActions() {
    if (!selected || selected.runId === "expert" || historyOpen) return null;
    const devData = noiseDev?.href === devHref ? noiseDev.data : undefined;
    const devVersion = devQ?.get("version") ?? "";
    const devThr = Number(devQ?.get("thr")) || 0.8;
    if (activeStage === "s2") {
      return devData && devData.suites.some((x) => x.n > 0) ? (
        <NoiseDevActions data={devData} version={devVersion} model={selected.runId} threshold={devThr} />
      ) : null;
    }
    if (activeStage === "s3") {
      const jetson = stageOf(selected, "jetson");
      if (!jetson || jetson.status === "not_required" || selected.jetsonJob || blockersBefore(selected, "jetson").length)
        return null;
      return (
        <Button kind="primary" disabled={busy} onClick={() => void runJetsonCheck()}>
          {busy ? "Đang gửi…" : "Chạy Jetson Check"}
        </Button>
      );
    }
    if (activeStage === "s4") {
      // Final Test chỉ mở khi Noise Check (Dev) không "Không đạt" và Jetson Check đã xong (đạt) hoặc được bỏ qua
      const jetson = stageOf(selected, "jetson")?.status;
      if (!(jetson === "pass" || jetson === "warn" || jetson === "not_required")) return null;
      const devFail = selected.devSummary
        ? selected.devSummary.outcome === "fail"
        : stageOf(selected, "noise_dev")?.status === "fail";
      if (devFail) return null;
      if (selected.testJob || selected.testSummary || finalJobId) return null;
      const final = stageOf(selected, "final");
      if (devHref) {
        if (!final || !["missing", "stopped"].includes(final.status) || !devVersion) return null;
        return (
          <Button kind="primary" onClick={() => setFinalOpen(true)}>
            <Rocket className="size-4" aria-hidden />
            Final Test…
          </Button>
        );
      }
      if (!pairedTestBench) return null;
      return (
        <Button kind="primary" disabled={busy} onClick={runFinalTest}>
          <Rocket className="size-4" aria-hidden />
          {busy ? "Đang gửi…" : "Chạy Final Test"}
        </Button>
      );
    }
    return null;
  }

  useEffect(() => {
    if (!selected || selected.runId === "expert") {
      setGate1Checks(null);
      setGate2Summary(null);
      setReviewSummary(null);
      return;
    }
    let alive = true;
    void Promise.all([
      api.GET("/api/gate1", { params: { query: { model_id: selected.runId } } }).catch(() => ({ data: undefined })),
      api.GET("/api/pipeline", { params: { query: { model_id: selected.runId } } }).catch(() => ({ data: undefined })),
      selected.devSummary
        ? api
            .GET("/api/shelf/annotations", {
              params: {
                query: {
                  benchmark: selected.devSummary.benchmark,
                  model_id: selected.runId,
                  annotate: false,
                },
              },
            })
            .catch(() => ({ data: undefined }))
        : Promise.resolve({ data: undefined }),
    ]).then(([g1, pl, ann]) => {
      if (!alive) return;
      setGate1Checks(g1.data?.checks ?? null);
      const g2 = pl.data?.steps.find((s) => s.key === "gate2");
      const rv = pl.data?.steps.find((s) => s.key === "review");
      setGate2Summary(g2 ? { status: g2.status, detail: g2.summary ?? "" } : null);
      setReviewSummary(rv ? { status: rv.status, detail: rv.summary ?? "" } : null);
      if (ann.data) setImproveData(ann.data);
    });
    return () => {
      alive = false;
    };
  }, [selected]);

  function openModal(runId: string) {
    setSelectedId(runId);
    setActiveStage("s2");
    setErr(null);
    setFinalJobId(null);
    setJetsonJobId(null);
    setGate1Open(false);
    setImproveOpen(false);
    setImproveData(null);
    setImproveErr(null);
    setSelectedSuites(new Set());
    setCurateJob(null);
    setAiOpen(false);
    setHistoryOpen(false);
  }

  function toggleHistory() {
    if (!selected || selected.runId === "expert") return;
    setHistoryOpen((v) => !v);
  }

  async function toggleImprovePanel() {
    if (!selected || !selected.devSummary || selected.runId === "expert") return;
    if (improveOpen) {
      setImproveOpen(false);
      return;
    }
    setImproveOpen(true);
    setSelectedSuites(new Set());
    setCurateName(`curated_${selected.devSummary.benchmark}`);
    setCurateJob(null);
    setImproveErr(null);
    if (improveData && improveData.model_id === selected.runId && improveData.benchmark === selected.devSummary.benchmark) {
      return;
    }
    setImproveLoading(true);
    const res = await api
      .GET("/api/shelf/annotations", {
        params: {
          query: {
            benchmark: selected.devSummary.benchmark,
            model_id: selected.runId,
            annotate: false,
          },
        },
      })
      .catch(() => ({ data: undefined, error: { detail: "Không tải được dữ liệu phân tích lỗi" } }));
    setImproveLoading(false);
    if (res.error || !res.data) {
      setImproveErr(errorMessage(res.error, "Không tải được dữ liệu phân tích lỗi"));
      return;
    }
    setImproveData(res.data);
  }

  async function submitCurateFromSuites() {
    if (!selected?.devSummary || !improveData || busy) return;
    const scenarioIds = improveData.annotations
      .filter((a) => selectedSuites.has(a.suite))
      .map((a) => a.scenario);
    if (scenarioIds.length === 0) {
      setImproveErr("Hãy chọn ít nhất 1 bộ thử có kịch bản lỗi để huấn luyện thêm.");
      return;
    }
    setBusy(true);
    setImproveErr(null);
    const res = await api
      .POST("/api/shelf/curate", {
        body: {
          benchmark: selected.devSummary.benchmark,
          scenario_ids: scenarioIds,
          name: curateName.trim() || `curated_${selected.devSummary.benchmark}`,
          demos: curateDemos,
          submit: true,
        },
      })
      .catch(() => ({ data: undefined, error: { detail: "Không gửi được yêu cầu sinh dữ liệu" } }));
    setBusy(false);
    if (res.error || !res.data) {
      setImproveErr(errorMessage(res.error, "Không gửi được yêu cầu sinh dữ liệu"));
      return;
    }
    if (res.data.job) {
      setCurateJob({ id: res.data.job.id, dataset: res.data.dataset_name });
    }
  }

  async function runJetsonCheck() {
    if (!selected || selected.runId === "expert" || busy) return;
    setBusy(true);
    setErr(null);
    const tid = selected.taskId === "dual_orca_shop" ? "dual_orca_shop" : "dual_orca_pick";
    const { data, error } = await api
      .POST("/api/jobs/gate2", { body: { task_id: tid, model_id: selected.runId, episodes: 20 } })
      .catch(() => ({ data: undefined, error: { detail: "Không gửi được Jetson Check" } }));
    setBusy(false);
    if (error || !data) {
      setErr(errorMessage(error, "Không chạy được Jetson Check"));
      return;
    }
    setJetsonJobId(data.id);
    router.refresh();
    setGate2Summary({ status: "warn", detail: `Đã xếp job Jetson #${data.id} vào hàng chờ.` });
  }

  async function runFinalTest() {
    if (!selected || selected.runId === "expert" || !pairedTestBench || busy) return;
    setBusy(true);
    setErr(null);
    const { data, error } = await api
      .POST("/api/shelf/final-test", {
        body: {
          benchmark: pairedTestBench,
          model_id: selected.runId,
          confirmations: [true, true, true],
          reason: reviewNote.trim() || "Chọn tiến vào Final Test từ Pipeline",
          threshold,
        },
      })
      .catch(() => ({ data: undefined, error: { detail: "Không gửi được Final Test" } }));
    setBusy(false);
    if (error || !data) {
      setErr(errorMessage(error, "Lỗi gửi Final Test"));
      return;
    }
    setFinalJobId(data.id);
    router.refresh();
  }

  async function decideDeploy(decision: "approve" | "reject") {
    if (!selected || selected.runId === "expert" || busy) return;
    setBusy(true);
    setErr(null);
    const { data, error } = await api
      .POST("/api/reviews/decisions", {
        body: {
          model_id: selected.runId,
          decision,
          reviewer: "local",
          reason: reviewNote.trim() || (decision === "approve" ? null : "Từ chối từ màn Pipeline"),
        },
      })
      .catch(() => ({ data: undefined, error: { detail: "Không ghi được quyết định duyệt" } }));
    setBusy(false);
    if (error || !data) {
      setErr(errorMessage(error, "Lỗi ghi quyết định duyệt"));
      return;
    }
    setReviewSummary({
      status: decision === "approve" ? "pass" : "fail",
      detail: decision === "approve" ? "Đã duyệt đưa lên robot thật" : "Từ chối — cần cải thiện lại",
    });
    router.refresh();
  }

  if (rows.length === 0) {
    return (
      <Notice>
        Chưa có lượt đánh giá (Pipeline) nào được chạy. Bấm <strong>Bắt đầu đánh giá</strong> ở góc trên phải để chạy
        lượt đầu tiên.
      </Notice>
    );
  }

  function renderCheckpointRow(r: PipelineRow, nested = false) {
    return (
      <TableRow
        key={r.runId}
        onClick={() => openModal(r.runId)}
        className="cursor-pointer hover:bg-muted/40"
      >
        <TableCell className={nested ? "pl-8" : undefined}>
          {nested ? (
            // Trong nhóm: tên dòng, loại model, robot, tác vụ đã ở dòng tiêu đề nhóm; chỉ ghi phần khác nhau.
            <>
              <div className="font-medium" title={r.runId}>
                {BASELINE_LABEL[r.runId] ?? checkpointLabel(r)}
              </div>
              {r.benchmark && r.benchmark !== "—" ? (
                <div className="text-xs text-muted-foreground">bộ thử {r.benchmark}</div>
              ) : null}
            </>
          ) : (
            <>
              <div className="mono font-medium">{runName(r.runId)}</div>
              <div className="text-xs text-muted-foreground" title={r.taskName ?? r.taskId ?? undefined}>
                {BASELINE_LABEL[r.runId] ?? r.modelType}
                {r.robotId ? ` · ${r.robotId}` : ""}
                {r.benchmark && r.benchmark !== "—" ? ` · bộ thử ${r.benchmark}` : ""}
              </div>
            </>
          )}
        </TableCell>
        <TableCell className="min-w-[26rem]">
          <StageTrack items={rowStages(r)} />
        </TableCell>
      </TableRow>
    );
  }

  function renderStageContent() {
    if (!selected) return null;
    return (
    <div className={cn("grid min-h-0 gap-4 pt-1", aiOpen ? "grid-cols-1 lg:grid-cols-[1.55fr_1fr]" : "grid-cols-1")}>
            <div className="grid min-h-0 gap-4 overflow-y-auto pr-1">
              {historyOpen ? (
                <>
                <div>
                  <Button kind="secondary" onClick={() => setHistoryOpen(false)}>
                    ← Xem 5 stage
                  </Button>
                </div>
                <CheckpointHistoryPanel
                  modelId={selected.runId}
                  showLineageLink
                  siblingFilter={(id) => rows.some((r) => r.runId === id)}
                  onSelectSibling={(id) => openModal(id)}
                />
                </>
              ) : (
              <>
              {/* 5 Stage Header Cards */}
              {(() => {
                const stages = (
                                  [
                    {
                      key: "s1",
                      title: "1. Static Check",
                      sub: "Cấu trúc & load",
                      tone: gate1Badge(selected).tone,
                      label: gate1Badge(selected).label,
                    },
                    {
                      key: "s2",
                      title: "2. Noise Check (Dev)",
                      sub: selected.devJob
                        ? `Job #${selected.devJob.id} · ${selected.devJob.status === "running" ? "Đang chạy trên GPU" : "Đang xếp hàng"}`
                        : selected.devSummary
                          ? `${selected.devSummary.passed}/${selected.devSummary.supported} suite đạt`
                          : (stageOf(selected, "noise_dev")?.summary ?? "Chưa có kết quả"),
                      tone: selected.devJob
                        ? "info"
                        : selected.devSummary
                          ? OUTCOME[selected.devSummary.outcome]?.tone
                          : (evidenceTag(stageOf(selected, "noise_dev"))?.tone ?? "neutral"),
                      label: selected.devJob
                        ? jobLabel(selected.devJob)
                        : selected.devSummary
                          ? OUTCOME[selected.devSummary.outcome]?.label
                          : (evidenceTag(stageOf(selected, "noise_dev"))?.label ?? "Chưa chạy"),
                    },
                    {
                      key: "s3",
                      title: "3. Jetson Check",
                      sub: selected.jetsonJob
                        ? `Job #${selected.jetsonJob.id} · ${jobLabel(selected.jetsonJob)}`
                        : (stageOf(selected, "jetson")?.summary ?? "Độ trễ & VRAM"),
                      tone: evidenceTag(stageOf(selected, "jetson"))?.tone ?? "neutral",
                      label: evidenceTag(stageOf(selected, "jetson"))?.label ?? "—",
                    },
                    {
                      key: "s4",
                      title: "4. Final Test",
                      sub: selected.testJob
                        ? `Job #${selected.testJob.id} · ${selected.testJob.status === "running" ? "Đang chạy trên GPU" : "Đang xếp hàng"}`
                        : selected.testSummary
                          ? `${selected.testSummary.passed}/${selected.testSummary.supported} suite đạt`
                          : (stageOf(selected, "final")?.summary ?? "Chờ chọn vào Final"),
                      tone: selected.testJob
                        ? "info"
                        : selected.testSummary
                          ? OUTCOME[selected.testSummary.outcome]?.tone
                          : (evidenceTag(stageOf(selected, "final"))?.tone ?? "neutral"),
                      label: selected.testJob
                        ? jobLabel(selected.testJob)
                        : selected.testSummary
                          ? OUTCOME[selected.testSummary.outcome]?.label
                          : (evidenceTag(stageOf(selected, "final"))?.label ?? "Chờ chọn"),
                    },
                    {
                      key: "s5",
                      title: "5. Duyệt",
                      sub: "Ghi quyết định, không gửi lệnh tới robot",
                      tone: reviewSummary?.status === "pass" ? "pass" : reviewSummary?.status === "fail" ? "fail" : "neutral",
                      label: reviewSummary?.status === "pass" ? "Đã duyệt" : reviewSummary?.status === "fail" ? "Từ chối" : "Chờ duyệt",
                    },
                  ] as const
                );
                const running: Record<string, boolean> = {
                  s2: Boolean(selected.devJob),
                  s3: Boolean(selected.jetsonJob),
                  s4: Boolean(selected.testJob),
                };
                return (
                  <StageStepper
                    items={stages.map((st) => ({
                      tone: (st.tone ?? "neutral") as StageItem["tone"],
                      label: st.label ?? "—",
                      running: running[st.key] ?? false,
                    }))}
                    keys={stages.map((st) => st.key)}
                    active={activeStage}
                    onSelect={setActiveStage}
                  />
                );
              })()}

              {/* Stage Detail Body */}
              <div className="grid gap-4 rounded-xl border bg-muted/10 p-4">
                {activeStage === "s1" ? (
                  selected.runId === "expert" ? (
                    <Notice>Mốc Expert là bộ điều khiển chuẩn trong sim, không qua Static Check checkpoint.</Notice>
                  ) : !gate1Checks ? (
                    <Notice>Đang tải chi tiết Static Check…</Notice>
                  ) : (
                    (() => {
                      const s = summarizeGate1(gate1Checks);
                      const issues = [...s.failChecks, ...s.warnChecks];
                      return (
                        <div className="grid gap-3">
                          <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border bg-card px-3.5 py-2.5 text-sm">
                            <span className="font-medium text-foreground">{s.headline}</span>
                            <Tag tone={s.failChecks.length > 0 ? "fail" : s.warnChecks.length > 0 ? "warn" : "pass"}>
                              {s.failChecks.length > 0
                                ? `${s.failChecks.length} lỗi`
                                : s.warnChecks.length > 0
                                  ? `${s.warnChecks.length} cảnh báo`
                                  : "Đạt"}
                            </Tag>
                          </div>
                          {issues.length > 0 ? (
                            <div className="grid gap-1.5">
                              {issues.map((c) => (
                                <div key={c.name} className="flex items-start justify-between gap-3 rounded-lg border border-warning/40 bg-warning-soft/50 px-3 py-2 text-xs">
                                  <div className="grid gap-0.5">
                                    <span className="font-medium">{c.label}</span>
                                    <span className="text-muted-foreground">{c.reason}</span>
                                  </div>
                                  <Tag tone={c.status === "fail" ? "fail" : "warn"}>{c.status}</Tag>
                                </div>
                              ))}
                            </div>
                          ) : null}
                          <div className="rounded-lg border bg-card">
                            <button
                              type="button"
                              onClick={() => setGate1Open((v) => !v)}
                              aria-expanded={gate1Open}
                              className="flex w-full items-center justify-between px-3.5 py-2.5 text-left text-xs font-medium hover:bg-muted/40"
                            >
                              <span>Chi tiết tất cả kiểm tra tĩnh ({gate1Checks.length})</span>
                              <ChevronDown className={cn("size-4 text-muted-foreground transition-transform", gate1Open && "rotate-180")} aria-hidden />
                            </button>
                            {gate1Open ? (
                              <div className="grid gap-2 border-t p-3">
                                {gate1Checks.map((c) => (
                                  <div key={c.name} className="flex items-start justify-between gap-3 rounded-lg border bg-muted/20 p-2.5 text-xs">
                                    <div className="grid gap-0.5">
                                      <span className="font-medium">{c.label}</span>
                                      <span className="text-muted-foreground">{c.reason}</span>
                                    </div>
                                    <Tag tone={c.status === "pass" ? "pass" : c.status === "fail" ? "fail" : c.status === "warn" ? "warn" : "neutral"}>
                                      {c.status}
                                    </Tag>
                                  </div>
                                ))}
                              </div>
                            ) : null}
                          </div>
                        </div>
                      );
                    })()
                  )
                ) : activeStage === "s2" ? (
                  <div className="grid gap-4">
                    {selected.devJob ? (
                      <Notice tone="info">
                        Job #{selected.devJob.id} đang {selected.devJob.status === "running" ? "chạy trên GPU" : "xếp hàng"}.{" "}
                        <Link href={`/jobs/${selected.devJob.id}`} className="mono underline">
                          Xem tiến độ Job #{selected.devJob.id} →
                        </Link>
                      </Notice>
                    ) : null}
                    {selected.devSummary ? (
                      <details className="group rounded-xl border bg-card">
                        <DevSummaryLine
                          summary={selected.devSummary}
                          headline={summarizeNoiseCheck(selected.devSummary, improveData).headline}
                        />
                        <div className="grid gap-4 border-t p-4">
                        {(() => {
                          const diag = summarizeNoiseCheck(selected.devSummary, improveData);
                          const fc = improveData?.failure_counts ?? {};
                          const extractFails = (fc.FC04 ?? 0) + (fc.FC05 ?? 0);
                          const graspFails = (fc.FC02 ?? 0) + (fc.FC03 ?? 0);
                          const recPhase = extractFails > graspFails ? "both" : "squeeze";
                          const needsImprove = selected.devSummary.outcome !== "pass" && selected.runId !== "expert";
                          return (
                            <div className="grid gap-3 rounded-xl border bg-card p-4">
                              <div className="flex flex-wrap items-start justify-between gap-3">
                                <div className="grid gap-1.5">
                                  <div className="flex flex-wrap items-center gap-2">
                                    <span className="text-sm font-semibold">{diag.headline}</span>
                                    {OUTCOME[selected.devSummary.outcome] ? (
                                      <Tag tone={OUTCOME[selected.devSummary.outcome].tone}>
                                        {OUTCOME[selected.devSummary.outcome].label}
                                      </Tag>
                                    ) : null}
                                  </div>
                                  <p className="m-0 text-xs leading-relaxed text-muted-foreground">{diag.diagnosis}</p>
                                  {needsImprove ? (
                                    <div className="flex flex-wrap gap-2 pt-1">
                                      <Button
                                        kind="secondary"
                                        onClick={() =>
                                          router.push(
                                            `/models?train=1&init=${encodeURIComponent(selected.runId)}&lock=1&phase=${recPhase}`,
                                          )
                                        }
                                      >
                                        Train tiếp ({recPhase === "both" ? "Kẹp + Rút ra" : "Ưu tiên Kẹp"})
                                      </Button>
                                      <Button kind="secondary" onClick={() => void toggleHistory()}>
                                        Thử checkpoint khác trong dòng
                                      </Button>
                                    </div>
                                  ) : null}
                                </div>
                                {selected.runId !== "expert" ? (
                                  <Button kind={improveOpen ? "secondary" : "primary"} onClick={() => void toggleImprovePanel()}>
                                    {improveOpen ? "Đóng chọn bộ thử" : "Huấn luyện thêm"}
                                  </Button>
                                ) : null}
                              </div>
                          {selected.runId !== "expert" && improveOpen ? (
                            <div className="grid gap-3 border-t pt-3">
                              {improveErr ? <Notice tone="error">{improveErr}</Notice> : null}
                              {improveLoading ? (
                                <Notice>Đang tải danh sách kịch bản lỗi…</Notice>
                              ) : (
                                (() => {
                                  const selectable = selected.devSummary.suites.filter(
                                    (su) =>
                                      su.state !== "unsupported" &&
                                      (improveData
                                        ? improveData.annotations.some((a) => a.suite === su.suite)
                                        : su.k < su.n),
                                  );
                                  const allKeys = selectable.map((su) => su.suite);
                                  const allChecked = allKeys.length > 0 && allKeys.every((k) => selectedSuites.has(k));
                                  const selectedCount = improveData
                                    ? improveData.annotations.filter((a) => selectedSuites.has(a.suite)).length
                                    : 0;
                                  return (
                                    <>
                                      <label className="flex cursor-pointer items-center gap-2 text-xs font-semibold">
                                        <input
                                          type="checkbox"
                                          checked={allChecked}
                                          disabled={allKeys.length === 0}
                                          onChange={(e) => {
                                            setSelectedSuites(e.target.checked ? new Set(allKeys) : new Set());
                                          }}
                                          className="size-4 accent-primary"
                                        />
                                        <span>Chọn tất cả ({allKeys.length} bộ thử có lỗi)</span>
                                      </label>
                                      {selectable.length === 0 ? (
                                        <Notice tone="info">Không có bộ thử nào bị lỗi trong lượt này.</Notice>
                                      ) : (
                                        <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
                                          {selectable.map((su) => {
                                            const meta = SUITES.find((x) => x.key === su.suite);
                                            const failN = improveData
                                              ? improveData.annotations.filter((a) => a.suite === su.suite).length
                                              : su.n - su.k;
                                            const checked = selectedSuites.has(su.suite);
                                            return (
                                              <label
                                                key={su.suite}
                                                className={cn(
                                                  "flex cursor-pointer items-start gap-2.5 rounded-lg border p-2.5 text-xs transition",
                                                  checked ? "border-primary bg-primary/8" : "bg-muted/20 hover:bg-muted/40",
                                                )}
                                              >
                                                <input
                                                  type="checkbox"
                                                  checked={checked}
                                                  onChange={(e) => {
                                                    setSelectedSuites((prev) => {
                                                      const next = new Set(prev);
                                                      if (e.target.checked) next.add(su.suite);
                                                      else next.delete(su.suite);
                                                      return next;
                                                    });
                                                  }}
                                                  className="mt-0.5 size-4 accent-primary"
                                                />
                                                <div className="grid gap-0.5">
                                                  <span className="font-medium">
                                                    <span className="mono">{su.suite}</span>
                                                    {meta ? ` · ${meta.name}` : ""}
                                                  </span>
                                                  <span className="text-muted-foreground">
                                                    {su.k}/{su.n} đạt · {failN} kịch bản lỗi
                                                  </span>
                                                </div>
                                              </label>
                                            );
                                          })}
                                        </div>
                                      )}
                                      <div className="flex flex-wrap items-end gap-3 border-t pt-3 text-xs">
                                        <label className="grid gap-1">
                                          <span className="text-muted-foreground">Tên dataset mới</span>
                                          <input
                                            type="text"
                                            value={curateName}
                                            onChange={(e) => setCurateName(e.target.value)}
                                            className="h-9 rounded-md border bg-background px-2.5 font-mono text-xs"
                                          />
                                        </label>
                                        <label className="grid gap-1">
                                          <span className="text-muted-foreground">Số demo sinh thêm</span>
                                          <input
                                            type="number"
                                            min={10}
                                            max={1000}
                                            value={curateDemos}
                                            onChange={(e) => setCurateDemos(Number(e.target.value) || 100)}
                                            className="h-9 w-28 rounded-md border bg-background px-2.5 text-xs"
                                          />
                                        </label>
                                        <Button
                                          kind="primary"
                                          disabled={busy || selectedSuites.size === 0 || selectedCount === 0}
                                          onClick={() => void submitCurateFromSuites()}
                                        >
                                          {busy
                                            ? "Đang gửi…"
                                            : `Sinh thêm dữ liệu train (${selectedSuites.size} bộ · ${selectedCount} lỗi)`}
                                        </Button>
                                      </div>
                                      {curateJob ? (
                                        <Notice tone="info">
                                          Đã gửi job{" "}
                                          <Link href={`/jobs/${curateJob.id}`} className="mono underline">
                                            #{curateJob.id}
                                          </Link>{" "}
                                          sinh dữ liệu vào <span className="mono">{curateJob.dataset}</span>. Sau khi sinh xong,{" "}
                                          <Link
                                            href={`/train?dataset=${encodeURIComponent(curateJob.dataset)}&init=${encodeURIComponent(selected.runId)}`}
                                            className="underline"
                                          >
                                            mở Huấn luyện tiếp từ checkpoint này →
                                          </Link>
                                        </Notice>
                                      ) : null}
                                    </>
                                  );
                                })()
                              )}
                            </div>
                          ) : null}
                        </div>
                          );
                        })()}
                        <StatCards
                          stats={[
                            {
                              label: "Độ trễ suy luận",
                              value: selected.devSummary.infer_ms_mean != null ? `${selected.devSummary.infer_ms_mean} ms` : "—",
                              note: selected.devSummary.infer_ms_p95 != null ? `p95: ${selected.devSummary.infer_ms_p95} ms` : "policy",
                            },
                            {
                              label: "VRAM đỉnh",
                              value: selected.devSummary.vram_peak_gib != null ? `${selected.devSummary.vram_peak_gib} GiB` : "—",
                              note: "policy server",
                            },
                            {
                              label: "Độ bền Δ",
                              value:
                                selected.devSummary.robustness_delta != null
                                  ? `${Math.round(selected.devSummary.robustness_delta * 100)} điểm %`
                                  : "—",
                              note: selected.devSummary.perturbed_rate != null ? `cảnh nhiễu: ${pct(selected.devSummary.perturbed_rate)}` : "cảnh chuẩn trừ cảnh nhiễu",
                            },
                            {
                              label: "Chi phí / thành công",
                              value: selected.devSummary.gpu_s_per_success != null ? `${selected.devSummary.gpu_s_per_success} s` : "—",
                              note: selected.devSummary.cost_per_success_usd != null ? `~$${selected.devSummary.cost_per_success_usd}` : "GPU-giây",
                            },
                          ]}
                        />
                        <SuiteTable summary={selected.devSummary} />
                        </div>
                      </details>
                    ) : stageOf(selected, "noise_dev") && selected.taskId !== "franka_shelf_pick" ? (
                      <>
                        {/* có kết quả gộp (tác vụ lấy hàng và bàn giao): dòng tóm tắt bên dưới thay thẻ bằng chứng */}
                        {!(devQ && devQ.get("model") && devQ.get("version")) ? (
                          <EvidenceDetail
                            stage={stageOf(selected, "noise_dev")!}
                            linkLabel={devHref ? null : "Mở lần kiểm (test sim) →"}
                          />
                        ) : null}
                        {devQ && devQ.get("model") && devQ.get("version") ? (
                          noiseDev?.href === devHref ? (
                            <NoiseDevResults
                              model={devQ.get("model")!}
                              version={devQ.get("version")!}
                              thr={Number(devQ.get("thr")) || 0.8}
                              data={noiseDev.data}
                              error={noiseDev.error}
                              actions={false}
                              collapsible
                            />
                          ) : (
                            <p className="flex items-center gap-2 text-sm text-muted-foreground">
                              <Loader2 className="size-4 animate-spin" aria-hidden /> Đang đọc kết quả gộp…
                            </p>
                          )
                        ) : null}
                      </>
                    ) : !selected.devJob ? (
                      <Notice>Chưa có kết quả Noise Check (Dev) cho lượt này.</Notice>
                    ) : null}
                  </div>
                ) : activeStage === "s3" ? (
                  <div className="grid gap-3">
                    {selected.jetsonJob ? (
                      <Notice tone="info">
                        Job Jetson #{selected.jetsonJob.id} đang {selected.jetsonJob.status === "running" ? "chạy" : "xếp hàng"}.{" "}
                        <Link href={`/jobs/${selected.jetsonJob.id}`} className="mono underline">
                          Xem tiến độ Job #{selected.jetsonJob.id} →
                        </Link>
                      </Notice>
                    ) : null}
                    {(() => {
                      const jetsonStage = stageOf(selected, "jetson");
                      if (jetsonStage?.status === "not_required") {
                        return <Notice>{jetsonStage.summary}</Notice>;
                      }
                      const blockers = selected.runId !== "expert" ? blockersBefore(selected, "jetson") : [];
                      if (blockers.length > 0) {
                        return (
                          <Notice tone="error">
                            Không thể chạy Jetson Check: {blockers.join("; ")}.
                          </Notice>
                        );
                      }
                      return (
                        <>
                          <Notice tone={gate2Summary?.status === "pass" ? "info" : "warn"}>
                            {gate2Summary?.detail || "Chưa có dữ liệu kiểm tra trên thiết bị (Jetson)."}
                          </Notice>
                          {jetsonJobId ? (
                            <Link href={`/jobs/${jetsonJobId}`} className="mono text-xs underline">
                              Đã xếp Job Jetson #{jetsonJobId} →
                            </Link>
                          ) : null}
                        </>
                      );
                    })()}
                  </div>
                ) : activeStage === "s4" ? (
                  selected.testJob ? (
                    <Notice tone="info">
                      Final Test Job #{selected.testJob.id} đang {selected.testJob.status === "running" ? "chạy trên GPU" : "xếp hàng"}.{" "}
                      <Link href={`/jobs/${selected.testJob.id}`} className="mono underline">
                        Xem tiến độ Job #{selected.testJob.id} →
                      </Link>
                    </Notice>
                  ) : selected.testSummary ? (
                    <div className="grid gap-4">
                      <SuiteTable summary={selected.testSummary} />
                    </div>
                  ) : selected.runId === "expert" ? (
                    <Notice>Mốc Expert không chạy Final Test riêng.</Notice>
                  ) : selected.taskId !== "franka_shelf_pick" && stageOf(selected, "final") ? (
                    stageOf(selected, "final")!.status === "not_required" ? (
                      <Notice>{stageOf(selected, "final")!.summary}</Notice>
                    ) : (
                      <EvidenceDetail
                        stage={stageOf(selected, "final")!}
                        linkLabel="Mở Final Test: trạng thái job, kết quả, chạy (một lần mỗi checkpoint) →"
                      />
                    )
                  ) : (() => {
                    const blockers = blockersBefore(selected, "final");
                    if (blockers.length > 0) {
                      return (
                        <Notice tone="error">
                          Không thể chạy Final Test: {blockers.join("; ")}.
                        </Notice>
                      );
                    }
                    return (
                      <div className="grid gap-3">
                        <p className="m-0 text-sm text-muted-foreground">
                          Checkpoint này chưa chạy Final Test. Final Test chạy trên phần giữ riêng (split test) của cùng bộ
                          thử với Noise Check (Dev): <span className="mono">{selected.benchmark}</span>.
                        </p>
                        {pairedTestBench ? (
                          <p className="m-0 text-xs text-muted-foreground">
                            Bộ test: <span className="mono">{pairedTestBench}</span>. Bấm “Chạy Final Test” ở góc trên khi Jetson
                            Check đã xong hoặc được bỏ qua.
                          </p>
                        ) : (
                          <Link href="/scenarios" className="text-sm text-primary underline">
                            Bộ {selected.benchmark} chưa có split test: vào Chuẩn bị → Kịch bản để sinh →
                          </Link>
                        )}
                        {finalJobId ? (
                          <Notice tone="info">
                            Đã xếp job Final Test{" "}
                            <Link href={`/jobs/${finalJobId}`} className="mono underline">
                              #{finalJobId}
                            </Link>
                            .
                          </Notice>
                        ) : null}
                      </div>
                    );
                  })()
                ) : (
                  <div className="grid gap-3">
                    {(() => {
                      const blockers = selected.runId !== "expert" ? blockersBefore(selected, "approve") : [];
                      const decided = reviewSummary?.status === "pass" || reviewSummary?.status === "fail";
                      if (blockers.length > 0 && !decided) {
                        return (
                          <Notice tone="error">
                            Chưa thể duyệt lên robot thật: {blockers.join("; ")}.
                          </Notice>
                        );
                      }
                      return (
                        <>
                          {reviewSummary?.detail ? <Notice tone="info">{reviewSummary.detail}</Notice> : null}
                          {blockers.length > 0 ? (
                            <Notice tone="error">
                              Chưa thể duyệt lên robot thật: {blockers.join("; ")}.
                            </Notice>
                          ) : selected.runId !== "expert" ? (
                            <div className="flex flex-wrap items-center gap-2">
                              <input
                                type="text"
                                value={reviewNote}
                                onChange={(e) => setReviewNote(e.target.value)}
                                placeholder="Ghi chú của kiểm duyệt viên…"
                                className="h-9 min-w-[16rem] flex-1 rounded-md border bg-background px-3 text-sm"
                              />
                              <Button kind="primary" disabled={busy} onClick={() => void decideDeploy("approve")}>
                                <Rocket className="size-4" aria-hidden />
                                Duyệt lên robot thật
                              </Button>
                              <Button disabled={busy} onClick={() => void decideDeploy("reject")}>
                                Từ chối
                              </Button>
                            </div>
                          ) : null}
                        </>
                      );
                    })()}
                  </div>
                )}
                {err ? <Notice tone="error">{err}</Notice> : null}
              </div>
              </>
              )}
            </div>
            {aiOpen ? (
              <CopilotChatPanel
                storageKey={`pipeline_copilot_${selected.runId}`}
                contextBlock={`[Ngữ cảnh Pipeline Modal]\nmodel_id: ${selected.runId}\nstage: ${activeStage}`}
                suggestions={[
                  "Đánh giá tổng thể checkpoint này giúp tôi",
                  "Vì sao checkpoint này chưa đạt?",
                  "Nên cải thiện theo hướng nào?",
                  "Tiến độ các stage hiện tại ra sao?",
                ]}
                onClose={() => setAiOpen(false)}
              />
            ) : null}
            </div>
    );
  }

  return (
    <>
      {!standalone ? (
        <>
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <select
            aria-label="Lọc theo robot"
            value={robotFilter}
            onChange={(e) => setRobotFilter(e.target.value)}
            className="h-8 rounded-md border bg-background px-2.5 text-xs"
          >
            <option value="">Tất cả robot</option>
            {robotOptions.map((o) => (
              <option key={o} value={o}>
                {o}
              </option>
            ))}
          </select>
          <select
            aria-label="Lọc theo task"
            value={taskFilter}
            onChange={(e) => setTaskFilter(e.target.value)}
            className="h-8 rounded-md border bg-background px-2.5 text-xs"
          >
            <option value="">Tất cả task</option>
            {taskOptions.map((o) => (
              <option key={o} value={o}>
                {o}
              </option>
            ))}
          </select>
          <select
            aria-label="Lọc theo kiến trúc"
            value={modelFilter}
            onChange={(e) => setModelFilter(e.target.value)}
            className="h-8 rounded-md border bg-background px-2.5 text-xs"
          >
            <option value="">Tất cả kiến trúc</option>
            {modelOptions.map((o) => (
              <option key={o} value={o}>
                {o}
              </option>
            ))}
          </select>
          <input
            type="search"
            value={queryFilter}
            onChange={(e) => setQueryFilter(e.target.value)}
            placeholder="Tìm checkpoint / model…"
            className="h-8 w-48 rounded-md border bg-background px-2.5 text-xs"
          />
          {robotFilter || taskFilter || modelFilter || queryFilter ? (
            <button
              type="button"
              onClick={() => {
                setRobotFilter("");
                setTaskFilter("");
                setModelFilter("");
                setQueryFilter("");
              }}
              className="text-muted-foreground underline hover:text-foreground"
            >
              Xóa lọc
            </button>
          ) : null}
        </div>
        <div className="flex items-center gap-1 rounded-lg border bg-muted/30 p-0.5 text-xs">
          <button
            type="button"
            onClick={() => setGroupByModel(true)}
            className={cn(
              "rounded-md px-2.5 py-1 transition",
              groupByModel ? "bg-background font-medium text-foreground shadow-xs" : "text-muted-foreground",
            )}
          >
            Gộp theo Model ({grouped.length})
          </button>
          <button
            type="button"
            onClick={() => setGroupByModel(false)}
            className={cn(
              "rounded-md px-2.5 py-1 transition",
              !groupByModel ? "bg-background font-medium text-foreground shadow-xs" : "text-muted-foreground",
            )}
          >
            Danh sách phẳng ({filteredRows.length})
          </button>
        </div>
      </div>

      {filteredRows.length === 0 ? (
        <Notice>Không có checkpoint nào khớp bộ lọc hiện tại.</Notice>
      ) : (
      <Table>
        <TableHeader>
          <TableRow>
            <TableHead>Checkpoint / Run</TableHead>
            <TableHead className="min-w-[26rem]">
              <span className="grid grid-cols-[repeat(5,minmax(0,1fr))] text-center">
                {STAGE_NAMES.map((n) => (
                  <span key={n}>{n}</span>
                ))}
              </span>
            </TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {groupByModel
            ? grouped.flatMap((g) => {
                const isCollapsed = collapsedGroups.has(g.key);
                const isBaselineGroup = g.key === "__baselines__";
                const headerRow = (
                  <TableRow
                    key={`grp-${g.key}`}
                    onClick={() => toggleGroup(g.key)}
                    className="cursor-pointer bg-muted/35 hover:bg-muted/55"
                  >
                    <TableCell colSpan={2}>
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="flex flex-wrap items-center gap-2">
                          <ChevronDown
                            className={cn("size-4 text-muted-foreground transition-transform", isCollapsed && "-rotate-90")}
                          />
                          <span className={cn("text-sm font-semibold", !isBaselineGroup && "mono")}>
                            {isBaselineGroup ? "Mốc đối chứng" : (g.first.lineageName ?? g.key)}
                          </span>
                          <Tag tone="neutral">{g.items.length} checkpoint</Tag>
                          <span className="text-xs text-muted-foreground">
                            {isBaselineGroup ? "để so với VLA trên cùng bộ thử" : g.first.modelType}
                            {g.first.robotId ? ` · ${g.first.robotId}` : ""}
                            {g.first.taskId ? ` · ${g.first.taskId}` : ""}
                          </span>
                          {g.approvedCount > 0 ? <Tag tone="pass">{g.approvedCount} Đã duyệt</Tag> : null}
                          {g.devPassCount > 0 ? <Tag tone="info">{g.devPassCount} Đạt Dev</Tag> : null}
                          {g.runningCount > 0 ? <Tag tone="warn">{g.runningCount} Đang chạy</Tag> : null}
                        </div>
                        {!isBaselineGroup ? (
                          <Link
                            href={lineageHref(g.key)}
                            onClick={(e) => e.stopPropagation()}
                            className="text-xs font-medium text-primary hover:underline"
                          >
                            Dòng model →
                          </Link>
                        ) : null}
                      </div>
                    </TableCell>
                  </TableRow>
                );
                return isCollapsed ? [headerRow] : [headerRow, ...g.items.map((r) => renderCheckpointRow(r, true))];
              })
            : filteredRows.map((r) => renderCheckpointRow(r, false))}
        </TableBody>
      </Table>
      )}
        </>
      ) : null}

      {standalone ? (
        <div className={embedded ? "grid gap-4" : "mt-6 grid gap-4 rounded-xl border bg-card p-5 shadow-xs"}>
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              {embedded ? null : (
                <h2 className="m-0 text-base font-semibold">
                  Pipeline đánh giá 5 bước
                </h2>
              )}
              <p className={`${embedded ? "m-0" : "mt-1 mb-0"} text-sm text-muted-foreground`}>
                Bấm chọn từng stage bên dưới để xem đầy đủ kết quả kiểm tra của stage đó.
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              {renderStageActions()}
            </div>
          </div>
          {renderStageContent()}
        </div>
      ) : (
      <Dialog open={selected !== null} onOpenChange={(o) => (!o ? setSelectedId(null) : null)}>
        <DialogContent
          className={cn(
            "grid-rows-[auto_minmax(0,1fr)] transition-all",
            aiOpen ? "max-w-[95vw] sm:max-w-7xl" : "max-w-6xl",
          )}
        >
          <div className="flex flex-wrap items-start justify-between gap-3 pr-8">
            <div>
              <DialogTitle className="mono">
                Pipeline · {selected ? runName(selected.runId) : ""}
              </DialogTitle>
              <DialogDescription>
                Bấm chọn từng stage bên dưới để xem đầy đủ kết quả kiểm tra của stage đó.
              </DialogDescription>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              {renderStageActions()}
            </div>
          </div>

          {renderStageContent()}
        </DialogContent>
      </Dialog>
      )}
      <Dialog open={finalOpen} onOpenChange={setFinalOpen}>
        <DialogContent className="max-w-2xl grid-rows-[auto_minmax(0,1fr)]">
          <div className="grid gap-1 pr-6">
            <DialogTitle>Final Test · {selected ? runName(selected.runId) : ""}</DialogTitle>
            <DialogDescription>
              Kiểm tra cuối đủ mọi suite trên bộ giữ riêng (0–10 và 90–100), một lần mỗi checkpoint; backend đóng băng checkpoint,
              ngưỡng và kịch bản trước khi chạy.
            </DialogDescription>
          </div>
          <div className="min-h-0 overflow-y-auto">
            {selected && devQ?.get("version") ? (
              <FinalTestForm
                version={devQ.get("version")!}
                threshold={Number(devQ.get("thr")) || 0.8}
                candidates={[selected.runId]}
                model={selected.runId}
                openSuites={(noiseDev?.data?.suites ?? []).filter((x) => x.n > 0 && x.state !== "strong").map((x) => x.suite)}
                rerun={stageOf(selected, "final")?.status === "stopped"}
              />
            ) : null}
          </div>
        </DialogContent>
      </Dialog>
    </>
  );
}
/** Dòng tóm tắt (thẻ `<summary>`) của Noise Check theo bộ thử cũ: kết luận, tóm tắt bộ thử, độ trễ; bấm để mở chi tiết. */
function DevSummaryLine({ summary, headline }: { summary: EvalSummary; headline: string }) {
  const out = OUTCOME[summary.outcome];
  return (
    <summary className="flex cursor-pointer list-none flex-wrap items-center gap-x-3 gap-y-2 p-4 text-sm [&::-webkit-details-marker]:hidden">
      <span className="text-muted-foreground transition-transform group-open:rotate-90" aria-hidden>
        ▸
      </span>
      {out ? <Tag tone={out.tone}>{out.label}</Tag> : null}
      <span className="font-medium">{headline}</span>
      {summary.infer_ms_mean != null ? (
        <span className="text-xs text-muted-foreground">
          suy luận {summary.infer_ms_mean} ms{summary.infer_ms_p95 != null ? ` · p95 ${summary.infer_ms_p95} ms` : ""}
        </span>
      ) : null}
      <span className="ml-auto text-xs text-primary group-open:hidden">Xem chi tiết</span>
      <span className="ml-auto hidden text-xs text-primary group-open:inline">Thu gọn</span>
    </summary>
  );
}
/** Chi tiết một bước đọc từ bằng chứng duyệt (tác vụ không dùng bộ thử cũ): tóm tắt, job, trang xem đầy đủ. */
/** `linkLabel` null: không đặt link sang trang của stage (kết quả đã hiện ngay trong modal). */
function EvidenceDetail({ stage, linkLabel }: { stage: EvidenceStage; linkLabel: string | null }) {
  const t = evidenceTag(stage) ?? { tone: "neutral" as Tone, label: "—" };
  return (
    <div className="grid gap-3 rounded-xl border bg-card p-4 text-sm">
      <div className="flex flex-wrap items-center gap-2">
        <Tag tone={t.tone}>{t.label}</Tag>
        <span>{stage.summary}</span>
        {stage.benchmark ? <span className="mono text-xs text-muted-foreground">kịch bản {stage.benchmark}</span> : null}
      </div>
      {stage.warning ? <p className="text-xs text-warning">⚠ {stage.warning} · chỉ cảnh báo, không chặn duyệt</p> : null}
      {(stage.href && linkLabel) || stage.job_id != null ? (
      <div className="flex flex-wrap items-center gap-3 text-xs">
        {stage.href && linkLabel ? (
          <Link href={stage.href} className="text-primary underline">
            {linkLabel}
          </Link>
        ) : null}
        {stage.job_id != null ? (
          <Link href={`/jobs/${stage.job_id}`} className="mono underline">
            Job #{stage.job_id}
            {stage.job_status ? ` (${stage.job_status})` : ""} →
          </Link>
        ) : null}
      </div>
      ) : null}
    </div>
  );
}
