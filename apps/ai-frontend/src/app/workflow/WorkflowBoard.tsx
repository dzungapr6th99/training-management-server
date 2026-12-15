"use client";

import {
  Bot,
  Check,
  Cpu,
  Database,
  FileCheck2,
  Flag,
  Gauge,
  GitBranch,
  ListChecks,
  Loader2,
  type LucideIcon,
  RotateCcw,
  ShieldAlert,
  Shuffle,
  UserCheck,
  Sparkles,
  X,
} from "lucide-react";
import { Pangolin } from "next/font/google";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { type ReactNode, useCallback, useLayoutEffect, useRef, useState, useTransition } from "react";

import { EmptyState, Notice, Tag, type TagTone } from "@/components/app";
import { Combobox } from "@/components/Combobox";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { isMockRow } from "@/lib/workflowMock";

import { TrainModelModal, type TrainModalData } from "../models/TrainModelModal";
import { type PipelineRow, rowStages } from "../validate/PipelineListAndModal";
import { CheckpointReportModal } from "./CheckpointReportModal";
import { type NextStep, NextStepButton, NoiseStageActions, noiseDevParams } from "./NoiseStageActions";
import { QuickEvalDialog, type QuickEvalData } from "./QuickEvalDialog";

/**
 * Sơ đồ Workflow + danh sách checkpoint. Màn rộng (xl) là sơ đồ ngang (phương án A): 4 mục Chuẩn bị dồn vào Huấn luyện,
 * rồi 5 bước kiểm tra, rồi Lên robot thật. Màn hẹp hơn là sơ đồ dọc (phương án C) như một menu bước, danh sách nằm bên
 * phải (md) hoặc bên dưới (điện thoại). Badge trên mỗi bước lọc danh sách; nút "Huấn luyện lại" của một checkpoint rớt
 * vẽ mũi tên nét đứt từ bước đó về Huấn luyện khi rê chuột hoặc focus.
 */

export type WorkflowStage = "train" | "static" | "noise" | "jetson" | "final" | "review" | "done";
/** Bốn mục Chuẩn bị: bấm thì danh sách của trang đó hiện dưới sơ đồ (`/workflow?view=…`, server render). */
export type PrepKey = "tasks" | "datasets" | "scenarios" | "robots";
type View = WorkflowStage | PrepKey;
const PREP_LABEL: Record<PrepKey, string> = { tasks: "Tác vụ", datasets: "Bộ dữ liệu", scenarios: "Kịch bản", robots: "Robot" };
const isPrep = (v: View | null): v is PrepKey => v != null && v in PREP_LABEL;
type State = "fail" | "run" | "wait" | "ready" | "review" | "done";

export type TrainingJob = {
  id: number;
  name: string | null;
  status: string;
  started: string | null;
  model: string | null;
  dataset: string | null;
  steps: string | null;
  lastCheckpoint: string | null;
};

export type TrainInitial = Pick<
  React.ComponentProps<typeof TrainModelModal>,
  "initialRobot" | "initialModelType" | "initialDataset" | "initialInit" | "initialPhasePreset" | "lockContinue" | "defaultOpen"
>;

export type PrepCounts = {
  tasks: number | null;
  datasets: number | null;
  scenarios: number | null;
  robots: number | null;
  /** Job sinh / gộp / chuyển dataset đang chạy hoặc chờ. */
  datasetJobs: number;
};

type Node = { key: WorkflowStage; label: string; Icon: LucideIcon };
const NODES: Node[] = [
  { key: "train", label: "Huấn luyện", Icon: Gauge },
  { key: "static", label: "Sẵn sàng đánh giá", Icon: FileCheck2 },
  { key: "noise", label: "Đánh giá kịch bản", Icon: Shuffle },
  { key: "jetson", label: "Jetson", Icon: Cpu },
  { key: "final", label: "Final", Icon: Flag },
  { key: "review", label: "Duyệt", Icon: UserCheck },
];
const CHECK_STAGES: WorkflowStage[] = ["static", "noise", "jetson", "final", "review"];
const EVIDENCE_KEY = ["static", "noise_dev", "jetson", "final"] as const;
const STAGE_LABEL: Record<WorkflowStage, string> = {
  train: "Huấn luyện",
  static: "Sẵn sàng đánh giá",
  noise: "Đánh giá kịch bản",
  jetson: "Jetson",
  final: "Final",
  review: "Duyệt",
  done: "Lên robot thật",
};

/** `tone`: kết luận của bước mà checkpoint vừa qua (cho nhãn Đạt / Cảnh báo khi state là `ready` / `wait`). */
type Placed = { row: PipelineRow; stage: WorkflowStage; state: State; label: string; summary: string; tone?: "pass" | "warn" };

/** Checkpoint đã được đưa vào đánh giá: có job, kết quả hay quyết định ở một bước sau kiểm tra tĩnh. */
function enteredEvaluation(r: PipelineRow): boolean {
  if (r.devJob || r.testJob || r.jetsonJob || r.devSummary || r.testSummary || r.gate2Verdict || r.reviewDecision) return true;
  return (r.evidence?.stages ?? []).some(
    (s) => s.key !== "static" && s.status !== "missing" && s.status !== "not_required",
  );
}

/**
 * Bước một checkpoint đang dừng: bước đầu tiên chưa đạt trong 5 bước kiểm tra (nhãn và màu như đường tiến trình); Cảnh báo
 * tính là đã qua.
 * Checkpoint chưa được đưa vào đánh giá thì ở lại Sẵn sàng đánh giá, kể cả khi kiểm tra tĩnh đã đạt hay không áp dụng.
 * Tương tự với Jetson và Final: bước chưa chạy thì checkpoint ở lại bước vừa qua (`ready`, kèm nút Bước tiếp theo), không
 * nằm ở bước chưa chạy với nhãn "Chưa chạy".
 */
function place(r: PipelineRow): Placed {
  // Người duyệt đã cho lên robot (Đồng ý, hoặc Vượt cảnh báo dù còn bước chưa đạt): quyết định đó thắng các bước trước,
  // checkpoint sang Lên robot thật (nơi có Chạy thử trực tiếp), không nằm lại ở bước còn Không đạt.
  if (r.reviewDecision === "approve" || r.reviewDecision === "override") {
    const override = r.reviewDecision === "override";
    return {
      row: r, stage: "done", state: "done", tone: override ? "warn" : "pass",
      label: override ? "Vượt cảnh báo" : "Đã duyệt",
      summary: override ? "Vượt cảnh báo · còn bước chưa đạt" : "Đã duyệt lên robot thật",
    };
  }
  const items = rowStages(r);
  const entered = enteredEvaluation(r);
  let last: Placed | null = null;
  for (let i = 0; i < items.length; i++) {
    const it = items[i];
    const stage = CHECK_STAGES[i];
    const ev = i < 4 ? r.evidence?.stages.find((s) => s.key === EVIDENCE_KEY[i]) : undefined;
    if (i === 1 && !entered) {
      const st = r.evidence?.stages.find((s) => s.key === "static");
      // Nhãn nói kết quả kiểm tra tĩnh (bước đã chạy); dòng mô tả nói bước kế tiếp chưa bắt đầu. "Chưa đánh giá" đặt cạnh
      // kết quả kiểm tra tĩnh bị đọc thành "kiểm tra tĩnh chưa chạy".
      const passed = st?.status === "pass" || st?.status === "warn";
      return {
        row: r, stage: "static", state: "wait", tone: passed ? "pass" : "warn",
        label: passed ? "Qua kiểm tra tĩnh" : "Chưa đánh giá kịch bản",
        summary: `Kiểm tra tĩnh: ${st?.summary ?? items[0].label} · chưa đưa vào đánh giá kịch bản`,
      };
    }
    if (ev?.status === "not_required") continue;
    // Kiểm tra tĩnh: đạt có cảnh báo vẫn là qua; chưa có lần kiểm đã lưu thì theo bằng chứng backend tính
    if (i === 0 && !it.running && it.tone !== "fail") {
      if (it.tone === "pass" || it.tone === "warn" || ev?.status === "pass" || ev?.status === "warn") continue;
    }
    const reviewNote = r.reviewDecision === "reject" ? "Người duyệt đã từ chối" : "Đủ bằng chứng, chờ người duyệt quyết định";
    const summary = ev?.summary ?? (i === 4 ? reviewNote : it.label);
    if (it.running) return { row: r, stage, state: "run", label: it.label, summary };
    if (it.tone === "fail") return { row: r, stage, state: "fail", label: it.label, summary };
    if ((i === 2 || i === 3) && last && ev?.status === "missing") return last;
    // Cảnh báo (PR #106: đạt nhưng cần chú ý) không chặn bước sau, như backend (`blocks` chỉ khi fail). Final chạy 5 cảnh
    // mỗi suite nên tốt nhất là Cảnh báo: chỉ coi "pass" là qua thì không checkpoint nào tới được Duyệt.
    if (it.tone === "pass" || (it.tone === "warn" && i < 4)) {
      if (i === 1 || i === 2) last = { row: r, stage, state: "ready", label: it.label, summary, tone: it.tone === "pass" ? "pass" : "warn" };
      continue;
    }
    return { row: r, stage, state: i === 4 ? "review" : "wait", label: it.label, summary };
  }
  return { row: r, stage: "done", state: "done", label: "Đã duyệt", summary: "Đã duyệt lên robot thật" };
}

/**
 * Nhãn của một dòng chỉ có ba: Đạt / Cảnh báo / Không đạt. Bước đang ở đâu thì cột và tên bước đã nói; chi tiết (đang chạy,
 * chờ duyệt, đã duyệt, từ chối…) nằm ở dòng mô tả bên cạnh.
 */
type Verdict = "Đạt" | "Cảnh báo" | "Không đạt";
const VERDICT_TONE: Record<Verdict, TagTone> = { "Đạt": "pass", "Cảnh báo": "warn", "Không đạt": "fail" };
function verdictOf(p: Placed): Verdict {
  if (p.state === "fail") return "Không đạt";
  if (p.state === "done") return p.tone === "warn" ? "Cảnh báo" : "Đạt";
  if (p.state === "run" || p.state === "review") return "Cảnh báo";
  return p.tone === "pass" ? "Đạt" : "Cảnh báo";
}

/** Câu hỏi sẵn cho trợ lý khi checkpoint không qua kiểm tra tĩnh (quy trình sửa: prompts/reason_prompt.md). */
function fixQuestion(p: Placed): string {
  return `Checkpoint ${p.row.runId} không qua kiểm tra tĩnh. Vì sao, và nên sửa thế nào?`;
}

/** Dòng mô tả cạnh nhãn: bỏ chữ kết luận ở đầu nếu trùng nhãn ("Không đạt · 0/8 suite…" → "0/8 suite…"). */
function detailOf(p: Placed): string {
  const v = verdictOf(p);
  const s = p.summary === v ? p.label : p.summary;
  if (!s.startsWith(v)) return s;
  const rest = s.slice(v.length);
  const m = /^\s*[·:]\s*(.+)$/.exec(rest) ?? /^\s*\(([^)]+)\)\s*(?:·\s*(.+))?$/.exec(rest);
  if (!m) return s;
  const out = m[2] ? `${m[1]} · ${m[2]}` : m[1];
  return out.charAt(0).toUpperCase() + out.slice(1);
}

const BADGE: Record<State, string> = {
  fail: "bg-danger-soft text-danger ring-danger/25",
  run: "bg-info-soft text-info ring-info/25",
  wait: "bg-warning-soft text-warning ring-warning/30",
  ready: "bg-success-soft text-success ring-success/25",
  review: "bg-review-soft text-review ring-review/25",
  done: "bg-success-soft text-success ring-success/25",
};
/** Màu của badge theo tình trạng nặng nhất ở bước đó. */
const WORST: State[] = ["fail", "run", "review", "wait", "ready", "done"];

function BadgeGlyph({ state }: { state: State }) {
  if (state === "fail") return <X className="size-3" aria-hidden />;
  if (state === "run") return <Loader2 className="size-3 animate-spin motion-reduce:animate-none" aria-hidden />;
  if (state === "done") return <Check className="size-3" aria-hidden />;
  return null;
}

type Count = { n: number; state: State };

/** Badge bấm được ở góc nút: số checkpoint đang dừng ở bước; bấm lần nữa thì bỏ lọc. */
function StageBadge({
  count,
  label,
  on,
  onPick,
  className,
}: {
  count: Count | undefined;
  label: string;
  on: boolean;
  onPick: () => void;
  className?: string;
}) {
  if (!count || count.n === 0) return null;
  return (
    <button
      type="button"
      onClick={onPick}
      aria-pressed={on}
      aria-label={`${count.n} checkpoint đang ở ${label}${on ? " (đang lọc, bấm để bỏ lọc)" : ""}`}
      className={cn(
        "relative z-10 inline-flex h-5 min-w-5 items-center justify-center gap-0.5 rounded-full px-1.5 text-[11px] font-semibold tabular-nums ring-1 ring-inset transition-shadow after:absolute after:-inset-2 after:content-[''] hover:shadow-[0_0_0_3px_color-mix(in_oklab,var(--foreground)_10%,transparent)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring max-md:h-6",
        on ? "bg-foreground text-background ring-foreground" : BADGE[count.state],
        className,
      )}
    >
      <BadgeGlyph state={count.state} />
      {count.n}
    </button>
  );
}

type PrepItem = { key: PrepKey; label: string; Icon: LucideIcon; n: number | null; running: number };

/** Mũi tên nét đứt từ bước `from` về nút Huấn luyện, đo theo vị trí thật của hai nút trong `box`. */
function useRetrainPath(
  box: React.RefObject<HTMLDivElement | null>,
  nodes: React.RefObject<Map<WorkflowStage, HTMLElement>>,
  from: WorkflowStage | null,
  vertical: boolean,
) {
  const [d, setD] = useState<string | null>(null);
  useLayoutEffect(() => {
    const b = box.current;
    const a = from ? nodes.current.get(from) : undefined;
    const t = nodes.current.get("train");
    if (!b || !a || !t || from === "train") return setD(null);
    const br = b.getBoundingClientRect();
    const ar = a.getBoundingClientRect();
    const tr = t.getBoundingClientRect();
    if (br.width === 0 || ar.width === 0) return setD(null);
    if (vertical) {
      const sx = ar.right - br.left + 4;
      const sy = ar.top + ar.height / 2 - br.top;
      const tx = tr.right - br.left + 8;
      const ty = tr.top + tr.height / 2 - br.top;
      const bend = Math.max(sx, tx) + 30;
      setD(`M ${sx} ${sy} C ${bend} ${sy}, ${bend} ${ty}, ${tx} ${ty}`);
    } else {
      const sx = ar.left + ar.width / 2 - br.left;
      const sy = ar.bottom - br.top + 4;
      const tx = tr.left + tr.width / 2 - br.left;
      const ty = tr.bottom - br.top + 8;
      const low = Math.max(sy, ty) + 34;
      setD(`M ${sx} ${sy} C ${sx} ${low}, ${tx} ${low}, ${tx} ${ty}`);
    }
  }, [box, nodes, from, vertical]);
  return d;
}

function RetrainArrow({ d }: { d: string | null }) {
  if (!d) return null;
  return (
    <svg className="pointer-events-none absolute inset-0 z-20 h-full w-full overflow-visible text-danger" aria-hidden>
      <defs>
        <marker id="wf-arrow" viewBox="0 0 10 10" refX="5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M 0 0 L 10 5 L 0 10 z" fill="currentColor" />
        </marker>
      </defs>
      <path d={d} className="wf-retrain" markerEnd="url(#wf-arrow)" />
    </svg>
  );
}

/** Bước kế của `from` trên sơ đồ (Huấn luyện → Sẵn sàng đánh giá → …). */
function nextStage(from: WorkflowStage | null): WorkflowStage | null {
  const i = NODES.findIndex((n) => n.key === from);
  return i >= 0 && i < NODES.length - 1 ? NODES[i + 1].key : null;
}

/** Đoạn nối từ nút `from` sang nút kế, đo theo vị trí thật của hai nút trong `box`. */
function useAdvancePath(
  box: React.RefObject<HTMLElement | null>,
  nodes: React.RefObject<Map<WorkflowStage, HTMLElement>>,
  from: WorkflowStage | null,
  vertical: boolean,
) {
  const [line, setLine] = useState<{ x1: number; y1: number; x2: number; y2: number } | null>(null);
  useLayoutEffect(() => {
    const to = nextStage(from);
    const b = box.current;
    const a = from ? nodes.current.get(from) : undefined;
    const t = to ? nodes.current.get(to) : undefined;
    if (!b || !a || !t) return setLine(null);
    const br = b.getBoundingClientRect();
    const ar = a.getBoundingClientRect();
    const tr = t.getBoundingClientRect();
    if (br.width === 0 || ar.width === 0) return setLine(null);
    if (vertical) {
      // đường dọc của danh sách bước nằm cách mép trái nút 27px
      const x = ar.left - br.left + 27;
      setLine({ x1: x, y1: ar.bottom - br.top - 6, x2: x, y2: tr.top - br.top + 6 });
    } else {
      const y = ar.top + ar.height / 2 - br.top;
      setLine({ x1: ar.right - br.left - 2, y1: y, x2: tr.left - br.left + 2, y2: y });
    }
  }, [box, nodes, from, vertical]);
  return line;
}

/** Đoạn nối sang bước kế phát sáng, dải sáng chảy theo chiều đi tới; giảm chuyển động thì chỉ sáng đứng yên. */
function AdvanceGlow({ line }: { line: { x1: number; y1: number; x2: number; y2: number } | null }) {
  if (!line) return null;
  const vertical = line.x1 === line.x2;
  const P = 18;
  return (
    <svg className="pointer-events-none absolute inset-0 z-20 h-full w-full overflow-visible" aria-hidden>
      <defs>
        <linearGradient
          id="wf-flow"
          gradientUnits="userSpaceOnUse"
          spreadMethod="repeat"
          x1={line.x1}
          y1={line.y1}
          x2={vertical ? line.x1 : line.x1 + P}
          y2={vertical ? line.y1 + P : line.y1}
        >
          <stop offset="0" style={{ stopColor: "var(--info)" }} />
          <stop offset="0.5" style={{ stopColor: "#fff" }} />
          <stop offset="1" style={{ stopColor: "var(--info)" }} />
          <animateTransform
            attributeName="gradientTransform"
            type="translate"
            from="0 0"
            to={vertical ? `0 ${P}` : `${P} 0`}
            dur="0.6s"
            repeatCount="indefinite"
          />
        </linearGradient>
      </defs>
      <line {...line} stroke="url(#wf-flow)" className="wf-advance" />
    </svg>
  );
}

export function WorkflowBoard({
  rows,
  training,
  prep,
  trainData,
  loadError,
  initialView,
  prepView,
  prepPanel,
  importAction,
  quickEval,
  trainInitial,
}: {
  rows: PipelineRow[];
  training: TrainingJob[];
  prep: PrepCounts;
  trainData: TrainModalData;
  loadError: boolean;
  initialView?: View;
  /** Mục Chuẩn bị mà server đã render vào `prepPanel` (theo `?view=`). */
  prepView: PrepKey | null;
  prepPanel: ReactNode;
  /** Nhập checkpoint từ Hugging Face: chỉ ở bước Sẵn sàng đánh giá, nơi checkpoint mới vào hàng đợi đánh giá. */
  importAction: ReactNode;
  /** Form đánh giá nhanh trên từng checkpoint ở bước Sẵn sàng đánh giá. */
  quickEval: QuickEvalData;
  /**
   * Giá trị ban đầu của form huấn luyện (từ ?train=1, ?init=… như trang Model cũ). Form luôn gắn sẵn để các liên kết đó
   * vẫn mở được; nút "Huấn luyện" chỉ hiện khi đang xem bước Huấn luyện.
   */
  trainInitial: TrainInitial;
}) {
  const router = useRouter();
  const [pending, startTransition] = useTransition();
  const [sel, setSel] = useState<View | null>(initialView ?? null);
  const [retrainFrom, setRetrainFrom] = useState<WorkflowStage | null>(null);
  const [advanceFrom, setAdvanceFrom] = useState<WorkflowStage | null>(null);
  const [retrainId, setRetrainId] = useState<string | null>(null);
  const [detailItem, setDetailItem] = useState<Placed | null>(null);
  const [aiQuestion, setAiQuestion] = useState<string | null>(null);
  const openDetail = (p: Placed, question: string | null = null) => {
    setAiQuestion(question);
    setDetailItem(p);
  };
  const [filters, setFilters] = useState<Filters>({ robot: "", task: "", dataset: "" });
  const listRef = useRef<HTMLDivElement>(null);

  const placed = rows.map(place);
  const counts = new Map<WorkflowStage, Count>();
  for (const p of placed) {
    const c = counts.get(p.stage);
    const state = c && WORST.indexOf(c.state) < WORST.indexOf(p.state) ? c.state : p.state;
    counts.set(p.stage, { n: (c?.n ?? 0) + 1, state });
  }
  if (training.length > 0) counts.set("train", { n: training.length, state: "run" });

  const pick = useCallback(
    (k: View) => {
      // giữ ?mock=1 (checkpoint mẫu) khi đổi bước
      const mock = new URLSearchParams(window.location.search).get("mock") === "1" ? "mock=1" : "";
      const next = sel === k ? null : k;
      setSel(next);
      if (isPrep(next) && next !== prepView) {
        // Danh sách Chuẩn bị lấy ở server: đổi ?view= để server render trang đó dưới sơ đồ.
        startTransition(() => router.replace(`/workflow?view=${next}${mock && `&${mock}`}`, { scroll: false }));
      } else {
        // Lọc checkpoint làm ngay ở trình duyệt; chỉ ghi lại ?view= để tải lại trang vẫn giữ bước đang xem.
        window.history.replaceState(null, "", next ? `/workflow?view=${next}${mock && `&${mock}`}` : `/workflow${mock && `?${mock}`}`);
      }
      // Điện thoại: sơ đồ nằm trên danh sách, chọn xong thì kéo tới danh sách.
      if (window.matchMedia("(max-width: 767px)").matches) {
        requestAnimationFrame(() => listRef.current?.scrollIntoView({ behavior: "smooth", block: "start" }));
      }
    },
    [sel, prepView, router],
  );

  /** Từ form đánh giá khi chưa có kịch bản: sang mục Kịch bản (server render) với form sinh / nhập mở sẵn, không tải lại trang. */
  const openScenarios = useCallback(
    (form: "generate" | "import") => {
      setSel("scenarios");
      startTransition(() => router.replace(`/workflow?view=scenarios&form=${form}`, { scroll: false }));
    },
    [router],
  );

  const prepItems: PrepItem[] = [
    { key: "robots", label: "Robot", Icon: Bot, n: prep.robots, running: 0 },
    { key: "tasks", label: "Tác vụ", Icon: ListChecks, n: prep.tasks, running: 0 },
    { key: "scenarios", label: "Kịch bản", Icon: ShieldAlert, n: prep.scenarios, running: 0 },
    { key: "datasets", label: "Bộ dữ liệu", Icon: Database, n: prep.datasets, running: prep.datasetJobs },
  ];

  const stageSel = isPrep(sel) ? null : sel;
  const inStage = stageSel ? placed.filter((p) => p.stage === stageSel) : placed;
  const robotName = (id: string) => trainData.robots.find((r) => r.id === id)?.name ?? id;
  const taskName = (id: string) => quickEval.tasks.find((t) => t.id === id)?.name ?? id;
  const filterDefs: { key: keyof Filters; label: string; get: (r: PipelineRow) => string | null | undefined; name: (id: string) => string }[] = [
    { key: "robot", label: "Robot", get: (r) => r.robotId, name: robotName },
    { key: "task", label: "Tác vụ", get: (r) => r.taskId, name: taskName },
    { key: "dataset", label: "Dataset", get: (r) => r.datasetId, name: (id) => id },
  ];
  const shown = inStage.filter((p) => filterDefs.every((f) => !filters[f.key] || f.get(p.row) === filters[f.key]));
  const showTraining = (!stageSel || stageSel === "train") && training.length > 0;
  const total = shown.length + (showTraining ? training.length : 0);

  const diagramProps = { counts, sel, pick, prepItems, retrainFrom, advanceFrom };

  return (
    <>
      <div className="grid gap-6 md:grid-cols-[280px_minmax(0,1fr)] xl:grid-cols-1">
        {/* Sơ đồ dính mép trên khi cuộn danh sách; nền che phần danh sách trôi bên dưới. */}
        <div className="sticky top-0 z-10 -mt-8 hidden bg-background pt-4 pb-2 xl:block">
          <HorizontalDiagram {...diagramProps} />
        </div>
        <aside className="xl:hidden md:sticky md:top-4 md:self-start">
          <VerticalDiagram {...diagramProps} />
        </aside>

        <div ref={listRef} className="min-w-0 scroll-mt-4">
          {isPrep(sel) ? (
            <PrepSection
              label={PREP_LABEL[sel]}
              loading={pending || prepView !== sel}
              onClose={() => pick(sel)}
            >
              {prepPanel}
            </PrepSection>
          ) : (
            <>
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <h2 className="m-0 text-base font-semibold">
              {stageSel ? STAGE_LABEL[stageSel] : "Tất cả checkpoint"}{" "}
              <span className="text-sm font-normal text-muted-foreground">{total} checkpoint</span>
            </h2>
            <div className="flex flex-wrap items-center gap-2">
              {stageSel ? (
                <button
                  type="button"
                  onClick={() => pick(stageSel)}
                  className="inline-flex h-8 items-center gap-1 rounded-md px-2 text-sm text-muted-foreground hover:bg-muted hover:text-foreground"
                >
                  <X className="size-3.5" aria-hidden />
                  Bỏ lọc
                </button>
              ) : null}
              {/* Việc chính theo bước đang xem: Huấn luyện ở bước Huấn luyện, nhập từ HF ở Sẵn sàng đánh giá. Bắt đầu đánh giá
                  nằm trên từng checkpoint ở Sẵn sàng đánh giá (bảng sơ đồ đã chỉ chỗ bấm). */}
              {stageSel === "static" ? importAction : null}
              <TrainModelModal {...trainData} {...trainInitial} hideTrigger={stageSel !== "train"} />
            </div>
          </div>

          <FilterBar
            defs={filterDefs.map((f) => ({
              ...f,
              options: [...new Set(inStage.map((p) => f.get(p.row)).filter((v): v is string => Boolean(v)))].sort(),
            }))}
            value={filters}
            onChange={setFilters}
          />

          {loadError ? (
            <Notice tone="error">Không đọc được danh sách checkpoint từ backend (/api/reviews/evidence-models).</Notice>
          ) : total === 0 ? (
            <EmptyState>
              {stageSel
                ? `Chưa có checkpoint nào ở bước ${STAGE_LABEL[stageSel]}.`
                : "Chưa có checkpoint. Bấm Huấn luyện để bắt đầu; huấn luyện xong checkpoint tự sang bước Sẵn sàng đánh giá."}
            </EmptyState>
          ) : (
            <div className="grid gap-3">
              {showTraining ? <TrainingGroup jobs={training} /> : null}
              {stageSel === "static" ? (
                (() => {
                  const ready = shown.filter(isEvaluatable);
                  const sunk = shown.filter((p) => !isEvaluatable(p));
                  const renderGroups = (items: Placed[]) =>
                    groupByLineage(items).map((g) => (
                      <ModelGroup key={g.key} name={g.name} modelType={g.modelType} count={g.items.length}>
                        {g.items.map((p) => (
                          <CheckpointRow
                            key={p.row.runId}
                            p={p}
                            evalSlot={
                              isEvaluatable(p) ? (
                                <QuickEvalDialog
                                  modelId={p.row.runId}
                                  taskId={p.row.taskId ?? null}
                                  data={quickEval}
                                  onOpenScenarios={openScenarios}
                                  onHover={(on) => setAdvanceFrom(on ? p.stage : null)}
                                />
                              ) : null
                            }
                            onDetail={() => openDetail(p)}
                            onFixWithAi={() => openDetail(p, fixQuestion(p))}
                            onRetrain={() => setRetrainId(p.row.runId)}
                            onRetrainHover={(on) => setRetrainFrom(on ? p.stage : null)}
                          />
                        ))}
                      </ModelGroup>
                    ));
                  return (
                    <>
                      {renderGroups(ready)}
                      {sunk.length > 0 ? (
                        <div className="mt-2 grid gap-3 opacity-70 transition-opacity hover:opacity-100">
                          <div className="flex items-center gap-2 px-1 text-xs font-medium text-muted-foreground">
                            <span>Chưa thể đánh giá ({sunk.length})</span>
                            <span className="h-px flex-1 bg-border" aria-hidden />
                          </div>
                          {renderGroups(sunk)}
                        </div>
                      ) : null}
                    </>
                  );
                })()
              ) : (
                groupByLineage(shown).map((g) => (
                  <ModelGroup key={g.key} name={g.name} modelType={g.modelType} count={g.items.length}>
                    {g.items.map((p) => (
                      <CheckpointRow
                        key={p.row.runId}
                        p={p}
                        evalSlot={noiseSlot(p, (on) => setRetrainFrom(on ? p.stage : null), (on) => setAdvanceFrom(on ? p.stage : null))}
                        onDetail={() => openDetail(p)}
                        onFixWithAi={() => openDetail(p, fixQuestion(p))}
                        onRetrain={() => setRetrainId(p.row.runId)}
                        onRetrainHover={(on) => setRetrainFrom(on ? p.stage : null)}
                      />
                    ))}
                  </ModelGroup>
                ))
              )}
            </div>
          )}
            </>
          )}
        </div>
      </div>

      {retrainId ? (
        <TrainModelModal
          key={retrainId}
          {...trainData}
          initialInit={retrainId}
          hideTrigger
          open
          onOpenChange={(o) => (!o ? setRetrainId(null) : null)}
        />
      ) : null}

      <CheckpointReportModal
        row={detailItem?.row ?? null}
        stage={detailItem?.stage ?? "static"}
        open={detailItem !== null}
        onOpenChange={(o) => (!o ? setDetailItem(null) : null)}
        onRetrain={detailItem ? () => setRetrainId(detailItem.row.runId) : undefined}
        aiQuestion={aiQuestion}
      />
    </>
  );
}

type DiagramProps = {
  counts: Map<WorkflowStage, Count>;
  sel: View | null;
  pick: (k: View) => void;
  prepItems: PrepItem[];
  retrainFrom: WorkflowStage | null;
  /** Rê chuột vào nút đi tiếp (Bắt đầu đánh giá, Bước tiếp theo): đoạn nối sang bước kế phát sáng. */
  advanceFrom: WorkflowStage | null;
};

/** Nền sơ đồ: bảng xanh đen như bảng vẽ kỹ thuật (`.wf-board` trong globals.css), ghi chú viết phấn bằng font tay. */
const GRID_BG = "wf-board";
const chalkFont = Pangolin({ weight: "400", subsets: ["latin", "vietnamese"] });
/** Nút đang chọn trên bảng: viền vàng phấn (viền tối như ở nền sáng thì không thấy trên bảng đen). */
const ON_BOARD = "ring-[3px] ring-[var(--chalk-hi)] hover:ring-[var(--chalk-hi)]";

/**
 * Ba mũi tên phấn chỉ việc người dùng làm (toạ độ theo khung 1080 × 232 của sơ đồ ngang): ghi chú ở dải trên, nét cong
 * trỏ xuống đỉnh nút, đầu mũi tên là hai nét ngắn vẽ tay.
 */
const CHALK_ARROWS = [
  { text: "chọn dataset, bấm Huấn luyện", x: 190, y: 4, tilt: "-rotate-2", d: "M 282 34 C 288 52, 278 66, 272 80 M 272 80 l -8 -8 M 272 80 l 3 -11" },
  { text: "bấm Bắt đầu đánh giá", x: 330, y: 190, tilt: "rotate-1", d: "M 366 190 C 358 176, 374 164, 382 152 M 382 152 l -9 5 M 382 152 l 2 11" },
  { text: "bấm Duyệt lên robot thật", x: 690, y: 4, tilt: "-rotate-1", d: "M 780 34 C 796 54, 816 66, 826 80 M 826 80 l -10 -4 M 826 80 l -2 -11" },
];
/** Nét nguệch ngoạc ở mép bảng: gạch chân lượn sóng dưới công thức góc phải, ngôi sao nhỏ góc trái dưới. */
const CHALK_DOODLES = [
  "M 966 40 q 8 -4 16 0 t 16 0 t 16 0 t 16 0 t 16 0",
  "M 6 198 l 4 -10 l 4 10 l -10 -6 l 12 0 z",
];

/** Sơ đồ dọc: không đủ chỗ vẽ mũi tên, nên đánh số bên phải nút và ghi việc cần làm ở chân bảng. */
const STEP_MARK: Partial<Record<WorkflowStage, string>> = { train: "1", static: "2", review: "3" };

/** Ghi chú viết phấn trang trí trên bảng (chỉ để trang trí, trình đọc màn hình bỏ qua). Toạ độ theo khung của sơ đồ. */
function ChalkNote({ children, style, className }: { children: ReactNode; style?: React.CSSProperties; className?: string }) {
  return (
    <span aria-hidden className={cn("wf-chalk pointer-events-none absolute whitespace-nowrap select-none", chalkFont.className, className)} style={style}>
      {children}
    </span>
  );
}

function PrepCount({ item }: { item: PrepItem }) {
  if (item.running > 0)
    return (
      <span
        className="ml-auto inline-flex h-5 items-center gap-0.5 rounded-full bg-info-soft px-1.5 text-[11px] font-semibold text-info tabular-nums ring-1 ring-info/25 ring-inset"
        title={`${item.running} job đang chạy hoặc chờ`}
      >
        <Loader2 className="size-3 animate-spin motion-reduce:animate-none" aria-hidden />
        {item.running}
      </span>
    );
  return item.n != null ? <span className="ml-auto text-xs text-muted-foreground tabular-nums">{item.n}</span> : null;
}

/** Phương án A: sơ đồ ngang. Toạ độ theo khung 1080 × 232, nút đặt theo phần trăm để co theo bề rộng. */
function HorizontalDiagram({ counts, sel, pick, prepItems, retrainFrom, advanceFrom }: DiagramProps) {
  const box = useRef<HTMLDivElement>(null);
  const nodes = useRef(new Map<WorkflowStage, HTMLElement>());
  const d = useRetrainPath(box, nodes, retrainFrom, false);
  const glow = useAdvancePath(box, nodes, advanceFrom, false);
  const lit = nextStage(advanceFrom);
  const VW = 1080;
  const VH = 232;
  const Y = 116;
  const W = 96;
  // Chuẩn bị 2 × 2: Robot · Tác vụ / Kịch bản · Bộ dữ liệu; hai ô bên phải nối vào Huấn luyện.
  const PREP_W = 100;
  const PREP_GAP = 6;
  const PREP_RIGHT = PREP_W * 2 + PREP_GAP;
  const PREP_Y = [92, 140];
  const prepPos = (i: number) => ({ x: (i % 2) * (PREP_W + PREP_GAP), y: PREP_Y[Math.floor(i / 2)] });
  const X = [270, 382, 494, 606, 718, 830];
  const OUT_X = 902;
  const pct = (v: number, t: number) => `${(v / t) * 100}%`;
  const main = X.slice(0, -1).map((x, i) => `M ${x + W / 2} ${Y} L ${X[i + 1] - W / 2} ${Y}`);
  const out = `M ${X[5] + W / 2} ${Y} L ${OUT_X} ${Y}`;
  const feeds = PREP_Y.map((y) => `M ${PREP_RIGHT} ${y} C ${PREP_RIGHT + 24} ${y}, ${X[0] - W / 2 - 24} ${Y}, ${X[0] - W / 2} ${Y}`);
  const done = counts.get("done");
  return (
    <div className={cn("rounded-[22px] px-6 py-5", GRID_BG)}>
      <div ref={box} className="relative aspect-[1080/232] w-full">
        <svg viewBox={`0 0 ${VW} ${VH}`} className="absolute inset-0 h-full w-full" aria-hidden>
          {[...feeds, ...main, out].map((p) => (
            <path key={p} d={p} className="pf-line" />
          ))}
          {[...main, out].flatMap((p) =>
            [0, 1].map((k) => (
              <circle key={`${p}-${k}`} r="3.5" className="pf-dot">
                <animateMotion dur="1.6s" repeatCount="indefinite" begin={`${-k * 0.8}s`} path={p} />
              </circle>
            )),
          )}
          {/* Mũi tên phấn: ghi chú việc mình làm ở bước đó trỏ xuống nút. Nét hơi sần nhờ bộ lọc nhiễu. */}
          <defs>
            <filter id="wf-chalk-rough">
              <feTurbulence type="fractalNoise" baseFrequency="0.9" numOctaves="2" seed="3" />
              <feDisplacementMap in="SourceGraphic" scale="1.6" />
            </filter>
          </defs>
          {CHALK_ARROWS.map((a) => (
            <path key={a.d} d={a.d} className="wf-chalk-line" filter="url(#wf-chalk-rough)" />
          ))}
          {CHALK_DOODLES.map((d) => (
            <path key={d} d={d} className="wf-chalk-line wf-scribble" filter="url(#wf-chalk-rough)" />
          ))}
        </svg>
        {CHALK_ARROWS.map((a) => (
          <ChalkNote key={a.text} className={cn("text-[17px]", a.tilt)} style={{ left: pct(a.x, VW), top: pct(a.y, VH) }}>
            {a.text}
          </ChalkNote>
        ))}
        <span
          className={cn("wf-chalk absolute -translate-y-full text-lg leading-none", chalkFont.className)}
          style={{ left: 2, top: pct(PREP_Y[0] - 22, VH) }}
        >
          Chuẩn bị
        </span>
        {/* Ghi chú vặt ở mép bảng, nhỏ và mờ hơn, như chữ học sinh viết vội. */}
        <ChalkNote className="wf-scribble rotate-3 text-[14px]" style={{ left: pct(962, VW), top: pct(16, VH) }}>
          p̂ ≥ 80% (Wilson)
        </ChalkNote>
        <ChalkNote className="wf-scribble -rotate-3 text-[14px]" style={{ left: pct(24, VW), top: pct(186, VH) }}>
          Jetson: độ trễ, VRAM
        </ChalkNote>
        {prepItems.map((it, i) => (
          <button
            key={it.key}
            type="button"
            onClick={() => pick(it.key)}
            aria-pressed={sel === it.key}
            className={cn(
              "absolute flex h-[34px] -translate-y-1/2 items-center gap-1.5 rounded-lg bg-card px-2 text-xs whitespace-nowrap text-foreground ring-1 ring-border transition-shadow hover:ring-foreground/30",
              sel === it.key && ON_BOARD,
            )}
            style={{ left: pct(prepPos(i).x, VW), top: pct(prepPos(i).y, VH), width: pct(PREP_W, VW) }}
          >
            <it.Icon className="size-3.5 shrink-0 text-muted-foreground" aria-hidden />
            {it.label}
            <PrepCount item={it} />
          </button>
        ))}
        {NODES.map((n, i) => {
          const on = sel === n.key;
          const c = counts.get(n.key);
          return (
            <div
              key={n.key}
              ref={(el) => {
                if (el) nodes.current.set(n.key, el);
              }}
              className="absolute -translate-x-1/2 -translate-y-1/2"
              style={{ left: pct(X[i], VW), top: pct(Y, VH), width: pct(W, VW) }}
            >
              <button
                type="button"
                onClick={() => pick(n.key)}
                aria-pressed={on}
                className={cn(
                  "grid h-16 w-full place-items-center content-center gap-1 rounded-2xl bg-card px-1 text-center text-foreground shadow-[0_10px_24px_-16px_rgb(11_20_36/0.5)] ring-1 ring-border transition-shadow hover:ring-foreground/30",
                  on && ON_BOARD,
                  lit === n.key && "wf-lit",
                )}
              >
                <n.Icon className="size-4" aria-hidden />
                <span className="text-[13px] leading-tight font-medium text-balance">{n.label}</span>
              </button>
              <StageBadge count={c} label={n.label} on={on} onPick={() => pick(n.key)} className="absolute -top-2.5 -right-2" />
            </div>
          );
        })}
        <div
          className="absolute flex -translate-y-1/2 items-center gap-2"
          style={{ left: pct(OUT_X + 4, VW), top: pct(Y, VH) }}
        >
          <button
            type="button"
            onClick={() => pick("done")}
            aria-pressed={sel === "done"}
            className={cn(
              "rounded-full bg-success-soft px-4 py-2 text-sm font-medium whitespace-nowrap text-success",
              sel === "done" && ON_BOARD,
            )}
          >
            Lên robot thật
          </button>
          <StageBadge count={done} label="Lên robot thật" on={sel === "done"} onPick={() => pick("done")} className="absolute -top-2.5 -right-2" />
        </div>
        <RetrainArrow d={d} />
        <AdvanceGlow line={glow} />
      </div>
    </div>
  );
}

/** Phương án C: sơ đồ dọc như một menu bước (md: cột trái, điện thoại: trên danh sách). */
function VerticalDiagram({ counts, sel, pick, prepItems, retrainFrom, advanceFrom }: DiagramProps) {
  const box = useRef<HTMLDivElement>(null);
  const nodes = useRef(new Map<WorkflowStage, HTMLElement>());
  const d = useRetrainPath(box, nodes, retrainFrom, true);
  const glow = useAdvancePath(box, nodes, advanceFrom, true);
  const lit = nextStage(advanceFrom);
  const done = counts.get("done");
  return (
    <div ref={box} className={cn("relative rounded-[22px] p-4", GRID_BG)}>
      <div className={cn("wf-chalk mb-2 text-lg leading-none", chalkFont.className)}>Chuẩn bị</div>
      <div className="grid grid-cols-2 gap-1.5">
        {prepItems.map((it) => (
          <button
            key={it.key}
            type="button"
            onClick={() => pick(it.key)}
            aria-pressed={sel === it.key}
            className={cn(
              "flex h-9 min-w-0 items-center gap-1.5 rounded-lg bg-card px-2 text-left text-xs text-foreground ring-1 ring-border transition-shadow hover:ring-foreground/30",
              sel === it.key && ON_BOARD,
            )}
          >
            <it.Icon className="size-3.5 shrink-0 text-muted-foreground" aria-hidden />
            <span className="truncate">{it.label}</span>
            <PrepCount item={it} />
          </button>
        ))}
      </div>
      <ol className="relative m-0 mt-3 grid list-none gap-2 p-0 pr-10">
        <span className="absolute top-0 bottom-0 left-[26px] w-0.5 bg-[color-mix(in_oklab,var(--info)_35%,var(--border))]" aria-hidden />
        {NODES.map((n) => {
          const on = sel === n.key;
          const c = counts.get(n.key);
          return (
            <li
              key={n.key}
              ref={(el) => {
                if (el) nodes.current.set(n.key, el);
              }}
              className="relative"
            >
              <button
                type="button"
                onClick={() => pick(n.key)}
                aria-pressed={on}
                className={cn(
                  "flex h-11 w-full items-center gap-2.5 rounded-xl bg-card px-3 text-left text-sm font-medium text-foreground ring-1 ring-border transition-shadow hover:ring-foreground/30",
                  on && ON_BOARD,
                  lit === n.key && "wf-lit",
                )}
              >
                <n.Icon className="size-4 shrink-0" aria-hidden />
                {n.label}
              </button>
              <StageBadge
                count={c}
                label={n.label}
                on={on}
                onPick={() => pick(n.key)}
                className="absolute top-1/2 right-3 -translate-y-1/2"
              />
              {STEP_MARK[n.key] ? (
                <span
                  aria-hidden
                  className={cn("wf-chalk pointer-events-none absolute top-1/2 -right-8 -translate-y-1/2 text-lg", chalkFont.className)}
                >
                  ← {STEP_MARK[n.key]}
                </span>
              ) : null}
            </li>
          );
        })}
      </ol>
      <div className="relative mt-3 flex items-center gap-2">
        <button
          type="button"
          onClick={() => pick("done")}
          aria-pressed={sel === "done"}
          className={cn(
            "rounded-full bg-success-soft px-4 py-2 text-sm font-medium text-success",
            sel === "done" && ON_BOARD,
          )}
        >
          Lên robot thật
        </button>
        <StageBadge count={done} label="Lên robot thật" on={sel === "done"} onPick={() => pick("done")} />
      </div>
      <div aria-hidden className={cn("wf-chalk mt-3 grid gap-0.5 text-base leading-tight", chalkFont.className)}>
        {CHALK_ARROWS.map((a, i) => (
          <span key={a.text} className={i % 2 ? "rotate-1" : "-rotate-1"}>
            {i + 1}. {a.text}
          </span>
        ))}
      </div>
      <RetrainArrow d={d} />
      <AdvanceGlow line={glow} />
    </div>
  );
}

/** Danh sách của một mục Chuẩn bị (chính trang đó, server render), đặt dưới sơ đồ thay cho danh sách checkpoint. */
function PrepSection({
  label,
  loading,
  onClose,
  children,
}: {
  label: string;
  loading: boolean;
  onClose: () => void;
  children: ReactNode;
}) {
  return (
    <div aria-busy={loading}>
      <div className="mb-2 flex justify-end">
        <button
          type="button"
          onClick={onClose}
          className="inline-flex h-8 items-center gap-1 rounded-md px-2 text-sm text-muted-foreground hover:bg-muted hover:text-foreground"
        >
          <X className="size-3.5" aria-hidden />
          Về danh sách checkpoint
        </button>
      </div>
      {loading ? (
        <div className="flex h-40 items-center justify-center gap-2 rounded-xl bg-card text-sm text-muted-foreground ring-1 ring-border">
          <Loader2 className="size-4 animate-spin motion-reduce:animate-none" aria-hidden />
          Đang tải {label.toLowerCase()}…
        </div>
      ) : (
        // Trang nhúng giữ nguyên đầu trang của nó (nút thêm, tải lên); tên trang thu nhỏ vì đã có tiêu đề mục ở trên.
        <div className="[&_h1]:text-lg [&>section>div:first-child]:mb-4">{children}</div>
      )}
    </div>
  );
}

/** Checkpoint ở bước Sẵn sàng đánh giá có thể chạy đánh giá thật: không lỗi Static Check, có robot và tác vụ hỗ trợ eval. */
type Filters = { robot: string; task: string; dataset: string };
/** Giá trị "tất cả" của bộ lọc (cmdk không nhận value rỗng). */
const ALL = "__all__";

/** Lọc theo robot, tác vụ, dataset; ô nào chỉ có dưới hai giá trị trong bước đang xem thì ẩn (dataset: chỉ checkpoint train trên hệ thống). */
function FilterBar({
  defs,
  value,
  onChange,
}: {
  defs: { key: keyof Filters; label: string; options: string[]; name: (id: string) => string }[];
  value: Filters;
  onChange: (f: Filters) => void;
}) {
  const visible = defs.filter((d) => d.options.length > 1 || value[d.key]);
  if (visible.length === 0) return null;
  return (
    <div className="mb-3 flex flex-wrap items-center gap-2">
      {visible.map((d) => (
        <Combobox
          key={d.key}
          aria-label={d.label}
          options={[
            { value: ALL, label: `${d.label}: tất cả` },
            ...d.options.map((o) => ({ value: o, label: d.name(o), hint: d.name(o) === o ? null : o })),
          ]}
          value={value[d.key] || ALL}
          onValueChange={(v) => onChange({ ...value, [d.key]: v === ALL ? "" : v })}
          searchPlaceholder={`Gõ tên ${d.label.toLowerCase()}`}
          className={cn("h-8 w-56", value[d.key] ? "border-primary/50" : "text-muted-foreground")}
        />
      ))}
    </div>
  );
}

/**
 * Nút việc tiếp theo trên dòng checkpoint: ở Đánh giá kịch bản (đã có kết quả gộp, không khi job đang chạy) là Huấn luyện
 * cải thiện + Bước tiếp theo; ở Jetson đã đạt mà chưa chạy Final là Bước tiếp theo. Bước tiếp theo sau Đánh giá kịch bản là
 * Jetson Check nếu checkpoint cần, không thì Final Test.
 */
function noiseSlot(p: Placed, onRetrainHover: (on: boolean) => void, onNextHover: (on: boolean) => void): ReactNode {
  const r = p.row;
  if (r.devJob || r.jetsonJob || r.testJob) return null;
  const stages = r.evidence?.stages ?? [];
  const mock = isMockRow(r.runId);
  const q = noiseDevParams(stages.find((s) => s.key === "noise_dev")?.href) ?? (mock ? { model: r.runId, version: "v2", thr: 0.8 } : null);
  if (!q) return null;
  const jetson = stages.find((s) => s.key === "jetson");
  if (p.stage === "noise") {
    const next: NextStep =
      jetson?.status === "missing" && r.taskId ? { kind: "jetson", taskId: r.taskId } : { kind: "final" };
    return (
      <NoiseStageActions
        {...q}
        failed={p.state === "fail"}
        next={next}
        mock={mock}
        onRetrainHover={onRetrainHover}
        onNextHover={onNextHover}
      />
    );
  }
  if (p.stage === "jetson" && p.state === "ready") {
    return <NextStepButton {...q} next={{ kind: "final" }} mock={mock} onHover={onNextHover} />;
  }
  return null;
}

function isEvaluatable(p: Placed): boolean {
  if (p.state === "fail") return false;
  const r = p.row;
  if (!r.robotId || !r.taskId) return false;
  return Boolean(r.evalKind && r.evalKind !== "none");
}

function groupByLineage(items: Placed[]) {
  const map = new Map<string, { key: string; name: string; modelType: string; items: Placed[] }>();
  for (const p of items) {
    const key = p.row.lineageId ?? p.row.runId.split("/")[0];
    const g = map.get(key) ?? { key, name: p.row.lineageName ?? key, modelType: p.row.modelType, items: [] };
    g.items.push(p);
    map.set(key, g);
  }
  return [...map.values()].sort((a, b) => b.key.localeCompare(a.key));
}

function ModelGroup({
  name,
  modelType,
  count,
  children,
}: {
  name: string;
  modelType: string;
  count: number;
  children: ReactNode;
}) {
  return (
    <section className="overflow-hidden rounded-xl bg-card ring-1 ring-border">
      <header className="flex flex-wrap items-center gap-x-2 gap-y-1 border-b bg-muted/40 px-4 py-2.5">
        <GitBranch className="size-4 shrink-0 text-muted-foreground" aria-hidden />
        <span className="min-w-0 text-sm font-semibold [overflow-wrap:anywhere] max-md:basis-[calc(100%-1.5rem)]">{name}</span>
        {modelType && modelType !== "?" ? <Tag>{modelType}</Tag> : null}
        <span className="ml-auto text-xs text-muted-foreground">{count} checkpoint</span>
      </header>
      <div className="divide-y">{children}</div>
    </section>
  );
}

function checkpointName(runId: string, runNo: number | null | undefined) {
  const [, ckpt] = runId.split("/");
  const step = ckpt ?? runId;
  return runNo != null && runNo > 1 ? `${step} · lần ${runNo}` : step;
}

function CheckpointRow({
  p,
  evalSlot,
  onDetail,
  onFixWithAi,
  onRetrain,
  onRetrainHover,
}: {
  p: Placed;
  /** Nút theo bước: Bắt đầu đánh giá (Sẵn sàng đánh giá), Huấn luyện cải thiện / Bước tiếp theo (Đánh giá kịch bản). */
  evalSlot?: ReactNode;
  onDetail: () => void;
  /** Không qua kiểm tra tĩnh: mở Chi tiết kèm trợ lý AI chẩn đoán cách sửa (thay cho Huấn luyện lại). */
  onFixWithAi: () => void;
  onRetrain: () => void;
  onRetrainHover: (on: boolean) => void;
}) {
  const r = p.row;
  return (
    <div className="grid items-center gap-x-4 gap-y-2 px-4 py-3 lg:grid-cols-[9rem_minmax(0,1fr)_auto]">
      <div className="min-w-0">
        <div className="mono truncate text-sm font-medium" title={r.runId}>
          {checkpointName(r.runId, r.runNo)}
        </div>
        <div className="text-xs text-muted-foreground">{STAGE_LABEL[p.stage]}</div>
      </div>
      <div className="min-w-0">
        <Tag tone={VERDICT_TONE[verdictOf(p)]}>{verdictOf(p)}</Tag>
        <p className="m-0 mt-1 text-sm [overflow-wrap:anywhere]">{detailOf(p)}</p>
      </div>
      <div className="flex shrink-0 flex-wrap items-center gap-2 lg:justify-end">
        {p.state === "fail" && p.stage === "static" ? (
          <Button size="sm" onClick={onFixWithAi} className="whitespace-nowrap">
            <Sparkles aria-hidden />
            Sửa cùng AI
          </Button>
        ) : p.state === "fail" ? (
          <Button
            size="sm"
            onClick={onRetrain}
            onMouseEnter={() => onRetrainHover(true)}
            onMouseLeave={() => onRetrainHover(false)}
            onFocus={() => onRetrainHover(true)}
            onBlur={() => onRetrainHover(false)}
            className="whitespace-nowrap"
          >
            <RotateCcw aria-hidden />
            Huấn luyện lại
          </Button>
        ) : null}
        {evalSlot}
        <Button size="sm" variant="outline" onClick={onDetail} className="whitespace-nowrap">
          Chi tiết
        </Button>
      </div>
    </div>
  );
}

function TrainingGroup({ jobs }: { jobs: TrainingJob[] }) {
  return (
    <section className="overflow-hidden rounded-xl bg-card ring-1 ring-border">
      <header className="flex items-center gap-2 border-b bg-muted/40 px-4 py-2.5">
        <Gauge className="size-4 shrink-0 text-muted-foreground" aria-hidden />
        <span className="text-sm font-semibold">Đang huấn luyện</span>
        <span className="ml-auto text-xs text-muted-foreground">{jobs.length} lượt</span>
      </header>
      <div className="divide-y">
        {jobs.map((j) => (
          <div key={j.id} className="grid items-center gap-x-4 gap-y-2 px-4 py-3 md:grid-cols-[9rem_minmax(0,1fr)_auto]">
            <div className="min-w-0">
              <div className="mono truncate text-sm font-medium" title={j.name ?? undefined}>
                {j.lastCheckpoint ?? "đang train"}
              </div>
              <div className="text-xs text-muted-foreground">Job #{j.id}</div>
            </div>
            <div className="min-w-0">
              <Tag tone={j.status === "running" ? "info" : "neutral"}>{j.status === "running" ? "Đang chạy" : "Đang chờ"}</Tag>
              <p className="m-0 mt-1 text-sm [overflow-wrap:anywhere]">
                {[j.model, j.dataset, j.steps ? `${Number(j.steps).toLocaleString("vi-VN")} bước` : null]
                  .filter(Boolean)
                  .join(" · ") || (j.name ?? "Huấn luyện")}
              </p>
            </div>
            <div className="flex md:justify-end">
              <Button asChild size="sm" variant="outline" className="whitespace-nowrap">
                <Link href={`/jobs/${j.id}`}>Chi tiết</Link>
              </Button>
            </div>
          </div>
        ))}
      </div>
    </section>
  );
}
