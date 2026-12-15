"use client";

import { Bot, Check, RotateCcw, Send, Sparkles, X } from "lucide-react";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { type ComponentProps, useEffect, useRef, useState } from "react";

import { Button, Notice, Tag } from "@/components/app";
import { CompactProposal } from "@/components/app/CompactProposal";
import { Input } from "@/components/ui/input";
import { api, errorMessage } from "@/lib/api/client";
import { extractFilterPatch, formatPatchValue, mergeRanges, samePatchValue } from "@/lib/drFilterPatch";
import { type DemoLimits, type Estimates } from "@/lib/estimates";
import { describePage, pageContextBlock, pageWelcome, type PageContext } from "@/lib/copilotPage";
import { InlineMarks } from "@/components/InlineMarks";
import { type FlowTask } from "@/lib/flow";
import { type CheckpointOption, type DatasetOption, type RobotOption } from "@/lib/trainOptions";
import { isTrainContinuationPatch } from "@/lib/trainProposal";
import { parseScreeningProposal, type ScreeningProposal } from "@/lib/screeningProposal";

import { type PrepareTask } from "./datasets/PrepareForm";
import { type TaskInfo } from "./GatewayPickers";
import type { GatewayTrainForm } from "./GatewayTrainForm";
import { type NoiseTask } from "./scenarios/NoiseSetForm";
import { type PipelineCandidate, type PipelineTask } from "./validate/StartPipelineModal";

export type CopilotFormsProps = {
  prepare: {
    canGenerate: boolean;
    robots: RobotOption[];
    tasks: PrepareTask[];
    estimates?: Estimates;
  };
  noiseSet?: {
    canGenerate: boolean;
    nextVersion: string;
    existingSplits: Record<string, { dev: boolean; test: boolean }>;
    robots: RobotOption[];
    tasks: NoiseTask[];
  };
  train: {
    robots: RobotOption[];
    datasets: DatasetOption[];
    checkpoints: CheckpointOption[];
    verdicts: Record<string, string>;
    tasks: Record<string, TaskInfo>;
    demo: boolean;
    limits: DemoLimits | null;
    estimates: ComponentProps<typeof GatewayTrainForm>["estimates"];
    canGenerate: boolean;
  };
  check?: {
    devBenchmarks: string[];
    scenesPerRun: Record<string, number>;
    candidates: PipelineCandidate[];
    robots: RobotOption[];
    tasks: PipelineTask[];
    estimates?: Estimates;
    jetsonReady: boolean;
  };
};

type Turn = { role: "user" | "agent"; text: string };
type Pending = { tool: string; args: Record<string, unknown>; proposal_id?: string; session_id?: string };
/** Gợi ý điều hướng từ tab "Khác": tab đích (hoặc trang) + giá trị đề xuất mang theo, chỉ áp khi người dùng bấm. */
type Suggestion = { mode: CopilotMode | null; patch: Record<string, unknown>; href?: string; trainProposal?: boolean; screeningProposal?: boolean };

// Tên việc của các tool cần duyệt (RISKY_TOOL_NAMES ở backend): thẻ duyệt phải nói rõ bấm Xác nhận là chạy gì.
const PENDING_LABELS: Record<string, string> = {
  local_train_design: "Chạy job train với toàn bộ cấu hình đã duyệt",
  local_train_design_section: "Duyệt mục đang hỏi, lưu nháp và hỏi tiếp · chưa chạy job",
  local_screening: "Chạy screening với cấu hình đã đề xuất",
  generate_shelf_dataset: "Sinh dataset shelf",
  generate_orca_dataset: "Sinh dataset Orca",
  train_policy: "Huấn luyện policy",
  start_checkpoint_check: "Chạy chuỗi kiểm tra checkpoint",
  rerun_shelf_local_eval: "Chạy lại đánh giá (shelf local)",
  train_shelf_local: "Train lại có lọc DR (shelf local)",
  send_email: "Gửi email",
};
const PENDING_KEY_ARGS = [
  "name", "run_name", "model_id", "dataset_id", "model_type", "demos", "steps", "seed_range", "preset", "benchmark",
  "early_stop_e01", "version", "suites", "trials_per_suite",
];

function describePending(p: Pending): { label: string; detail: string } {
  const detail = PENDING_KEY_ARGS.filter((k) => p.args[k] !== undefined && p.args[k] !== null && p.args[k] !== "")
    .map((k) => `${k}: ${String(p.args[k])}`)
    .join(" · ");
  return { label: PENDING_LABELS[p.tool] ?? p.tool, detail };
}
export type CopilotMode = "other" | "dataset" | "noise" | "train" | "check";

const COPILOT_TABS: readonly { mode: CopilotMode; label: string; orderClass?: string }[] = [
  { mode: "other", label: "Khác", orderClass: "order-last" },
  { mode: "dataset", label: "Sinh dataset" },
  { mode: "noise", label: "Sinh kịch bản" },
  { mode: "train", label: "Huấn luyện" },
  { mode: "check", label: "Kiểm tra" },
];

const MODE_LABEL: Record<CopilotMode, string> = {
  dataset: "Sinh dataset",
  noise: "Sinh kịch bản",
  train: "Huấn luyện",
  check: "Kiểm tra",
  other: "Khác",
};

/** Tool chạy job mà form trong hộp Copilot gửi được đủ tham số (các tool khác vẫn hiện thẻ "Đề xuất chạy"). */
const FORM_RUN_TOOLS = new Set(["train_policy", "start_checkpoint_check", "generate_shelf_dataset", "generate_orca_dataset"]);

function inferMode(turns: Turn[], pending: Pending | null): CopilotMode {
  if (pending?.tool === "train_policy" || pending?.tool === "train_shelf_local") return "train";
  if (pending?.tool === "rerun_shelf_local_eval") return "check";
  if (pending?.tool === "start_checkpoint_check") return "check";
  if (pending?.tool?.startsWith("generate_")) return "dataset";
  const text = turns.map((t) => t.text.toLowerCase()).join(" ");
  if (text.includes("kịch bản") || text.includes("noise set") || text.includes("bộ thử nhiễu") || text.includes("noise suite")) return "noise";
  if (text.includes("huấn luyện") || text.includes("train")) return "train";
  if (text.includes("kiểm tra") || text.includes("đánh giá") || text.includes("checkpoint") || text.includes("check"))
    return "check";
  if (text.includes("dataset") || text.includes("dữ liệu") || text.includes("sinh ")) return "dataset";
  return "other";
}

const FIELD_LABELS: Record<string, string> = {
  robot_id: "Robot",
  model_type: "Kiến trúc",
  dataset_id: "Dataset",
  init_model_id: "Checkpoint gốc",
  steps: "Số bước",
  batch_size: "Batch size",
  run_name: "Tên run",
  task_id: "Tác vụ",
  model_id: "Checkpoint",
  benchmark: "Benchmark",
  early_stop_e01: "Dừng sớm nếu cảnh chuẩn không đạt",
  test_flow_id: "Quy trình",
  name: "Tên bộ",
  set_name: "Tên bộ",
  demos: "Số demo",
  seed_range: "Dải seed",
  clean: "Sạch / worker",
  dart: "DART / worker",
  preset: "Biên độ",
  version: "Phiên bản",
  per_suite: "Số cảnh / suite",
  split: "Split",
  filter_enabled: "Lọc DR",
  filter_ranges: "Khoảng lọc DR",
  filter_demos: "Số demo (lọc)",
  filter_seed: "Seed lọc",
  phase_preset: "Lấy mẫu theo khâu",
  phase_enabled: "Bật lấy mẫu theo khâu",
  phase_squeeze: "Tỉ lệ khâu kẹp",
  phase_extract: "Tỉ lệ khâu rút ra",
};

function diffPatch(
  incoming: Record<string, unknown>,
  current: Record<string, unknown>,
): Record<string, unknown> | null {
  const next: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(incoming)) {
    if (v === undefined || v === "" || (v === null && k !== "filter_demos")) continue;
    if (!samePatchValue(current[k], v)) {
      next[k] = v;
    }
  }
  return Object.keys(next).length > 0 ? next : null;
}

const MODE_WELCOME: Record<CopilotMode, string> = {
  dataset:
    "Bạn đang ở form **Sinh dataset**. Hãy cho mình biết robot/tác vụ (Franka kệ hoặc YellowArm ORCA), tên bộ, số demo và dải seed — mình sẽ điền giúp.",
  noise:
    "Bạn đang ở form **Sinh kịch bản**. Hãy chọn phiên bản (`v1`, `v2`...), mục đích (`dev` hay `test`) và số cảnh mỗi suite — mình sẽ điền giúp.",
  train:
    "Bạn đang ở form **Huấn luyện**. Bạn muốn train model mới hay tiếp từ checkpoint nào, dùng kiến trúc nào (`ACT`, `SmolVLA`, `TurboVLA`) và dataset nào?",
  check:
    "Bạn đang ở form **Kiểm tra**. Hãy nêu mã checkpoint (`model_id`) và tác vụ cần đánh giá — mình sẽ điền sẵn giúp bạn.",
  other: "Bạn có thể hỏi bất cứ điều gì về quy trình hoặc yêu cầu mình mở form **Sinh dataset**, **Sinh kịch bản**, **Huấn luyện**, **Kiểm tra** bất cứ lúc nào.",
};

/** Tab "Khác": câu xin đề xuất hoặc ra lệnh cấu hình thì cấu hình nằm ở tab nào (null = câu hỏi chung). Dự phòng khi
 *  agent không trả `copilot_mode`; chỉ để hiện nút gợi ý, không điền gì vào form. */
function isEvalPhaseQuestion(msg: string): boolean {
  const q = msg.toLowerCase().normalize("NFD").replace(/\p{M}/gu, "").replace(/đ/g, "d");
  return /\b(?:buoc|khau|pha)\b/.test(q)
    && /\b(?:gap hut|hut gap|rot|that bai|e\d+|fc0[1-8])\b/.test(q)
    && /\b(?:nao|o dau|vi sao)\b/.test(q);
}

function isLocalFallbackReply(analysis: string | undefined): boolean {
  if (!analysis) return false;
  try {
    return JSON.parse(analysis)?.route === "local_fallback";
  } catch {
    return false;
  }
}

function configTarget(msg: string): CopilotMode | null {
  if (isEvalPhaseQuestion(msg)) return null;
  const q = msg.toLowerCase();
  // ranh giới theo chữ cái Unicode (ranh giới từ mặc định của JS không hiểu chữ có dấu như "đề xuất", "đánh giá")
  const has = (words: string) => new RegExp(String.raw`(?<!\p{L})(?:${words})(?!\p{L})`, "u").test(q);
  const asks = has("nên|bao nhiêu|đề xuất|gợi ý|cấu hình|config|chọn|thiết lập|khoảng nào|thế nào");
  const orders = has("chuẩn bị|cài đặt|đặt|tạo|sinh|train|huấn luyện|chạy|giúp tôi|giúp mình|cho tôi|hộ tôi|muốn|lọc|làm");
  if (!asks && !orders) return null;
  if (has("kịch bản|noise set|bộ thử nhiễu|noise suite")) return "noise";
  if (has("sinh|tạo") && has("demo|dataset|dữ liệu|bộ")) return "dataset";
  if (has("lọc|filter|bước|step|batch|learning rate|smolvla|turbovla|act|huấn luyện|train")) return "train";
  if (has("đánh giá|kiểm tra|benchmark|noise check")) return "check";
  return null;
}

function isCopilotMode(v: unknown): v is CopilotMode {
  return v === "dataset" || v === "noise" || v === "train" || v === "check" || v === "other";
}

type PageContextInfo = {
  path: string;
  defaultMode: CopilotMode;
  datasetId?: string;
  modelId?: string;
  checkpointId?: string;
};

function pageContextFromPath(pathname: string | null): PageContextInfo {
  const path = pathname || "/";
  const dsMatch = path.match(/^\/datasets\/([^/]+)$/);
  if (dsMatch && dsMatch[1] !== "new") {
    return { path, defaultMode: "other", datasetId: decodeURIComponent(dsMatch[1]) };
  }
  const modelMatch = path.match(/^\/models\/([^/]+)$/);
  if (modelMatch) {
    return { path, defaultMode: "other", modelId: decodeURIComponent(modelMatch[1]) };
  }
  const ckMatch = path.match(/^\/checkpoints\/(.+?)(?:\/pipeline)?$/);
  if (ckMatch) {
    return { path, defaultMode: "other", checkpointId: ckMatch[1].split("/").map(decodeURIComponent).join("/") };
  }
  if (path.startsWith("/validate")) return { path, defaultMode: "check" };
  if (path.startsWith("/training") || path.startsWith("/jobs")) return { path, defaultMode: "train" };
  if (path.startsWith("/scenarios") || path.startsWith("/noise-sets")) return { path, defaultMode: "noise" };
  return { path, defaultMode: "other" };
}

function buildCopilotContext(
  mode: CopilotMode,
  draft: Record<string, unknown>,
  copilotForms?: CopilotFormsProps,
  copilotOpen?: boolean,
  pageCtx?: PageContextInfo,
): string {
  const lines: string[] = [];
  if (pageCtx) {
    lines.push(`Trang hiện tại user đang xem: ${pageCtx.path}`);
    if (pageCtx.path === "/validate/noise-dev" && typeof window !== "undefined") {
      const query = new URLSearchParams(window.location.search);
      const model = query.get("model");
      const version = query.get("version");
      const threshold = Number(query.get("thr") ?? "0.8");
      if (model && version && /^v\d+$/.test(version) && threshold > 0 && threshold < 1) {
        lines.push(`Checkpoint: ${model} · kịch bản ${version} / dev · ngưỡng ${threshold}`);
      }
    }
    if (pageCtx.datasetId) {
      lines.push(
        `Dataset đang xem: ${pageCtx.datasetId}. Nếu user hỏi về độ phủ edge case, đối tượng hoặc sinh data bổ sung cho dataset này, hãy gọi tool inspect_dataset_coverage(dataset_id="${pageCtx.datasetId}") trước khi trả lời; nếu đề xuất sinh thêm data bổ sung, đặt form_patch.copilot_mode="dataset" kèm dải visual_lo/hi, spatial_lo/hi, physical_lo/hi phủ vào phần yếu.`,
      );
    }
    if (pageCtx.modelId) {
      lines.push(`Model / dòng huấn luyện đang xem: ${pageCtx.modelId}.`);
    }
    if (pageCtx.checkpointId) {
      lines.push(
        `Checkpoint đang xem: ${pageCtx.checkpointId}. Nếu user hỏi về tình trạng, lỗi static check, kết quả đánh giá, tiến độ 5 stage hoặc hướng cải thiện của checkpoint này, hãy gọi tool get_pipeline_stage_detail(model_id="${pageCtx.checkpointId}", stage="all") hoặc check_model để trả lời chính xác.`,
      );
    }
  }
  if (copilotOpen) {
    lines.push(`Tab form đang mở: ${mode}`);
  }
  if (mode === "other") {
    lines.push(
      'Tab "Khác" chỉ để hỏi đáp: trả lời bằng action="final", chỉ dùng tool tra cứu, không gọi tool chạy job. Nếu câu cần đề xuất cấu hình thì ghi form_patch.copilot_mode = tab nơi cấu hình nằm ("dataset" sinh dữ liệu, "noise" bộ thử nhiễu, "train" model / số bước / bộ lọc DR, "check" đánh giá) kèm giá trị đề xuất; câu về kết quả / cải thiện của tác vụ shelfpicking_local_data thì ghi form_patch.suggest_href ("/validate/noise-dev?model=<checkpoint>" hoặc "/validate/noise-dev?model=<checkpoint>&open=improve").',
    );
  } else if (mode === "train") {
    lines.push(
      'Preset mức huấn luyện: "Thử nhanh" (steps=2000, batch_size=8), "Tiêu chuẩn" (steps=20000, batch_size=8), "Tùy chỉnh" (tự đặt steps, batch_size).',
    );
    lines.push(
      'Bộ lọc episode theo DR (dataset shelf_local_* lưu DR từng episode): form_patch filter_enabled (true/false), filter_ranges {"visual"|"spatial"|"physical": [lo, hi]} trong 15–85 (không có nhóm kích thước), rộng ≥ 10, filter_demos (null = mọi episode khớp), filter_seed.',
    );
    lines.push(
      'Lấy mẫu theo khâu (phase sampling): nếu user muốn tăng mẫu khâu khó / cân bằng khâu, chỉ đặt form_patch.phase_preset một trong: "natural" (giữ nguyên 1x), "sqrt" (nhẹ, căn bậc 2), "equal" (cân bằng 3 khâu ~1/3), "squeeze" (ưu tiên kẹp - khuyên dùng), "both" (kẹp + rút ra).',
    );
  } else if (mode === "dataset") {
    lines.push(
      'Preset biên độ (Franka shelf): "narrow" (Hẹp 35–65), "standard" (Tiêu chuẩn 25–75), "wide" (Rộng 20–80), "custom" (Tùy chỉnh).',
    );
  } else if (mode === "noise" && copilotForms?.noiseSet) {
    lines.push(
      `Kịch bản gợi ý version tiếp theo: ${copilotForms.noiseSet.nextVersion}; split: "dev" (chạy thử) hoặc "test" (Final Test); per_suite: 2–200.`,
    );
  } else if (mode === "check" && copilotForms?.check) {
    lines.push(
      `Form Bắt đầu đánh giá (CI Pipeline: Static → Noise Dev → Jetson): chọn robot_id, task_id, model_type (act/smolvla/turbovla), model_id (checkpoint), benchmark (${copilotForms.check.devBenchmarks.join(", ") || "v1"}; tác vụ lấy hàng và bàn giao dùng kịch bản dev của nó), early_stop_e01 (boolean, mặc định true — dừng sớm nếu cảnh chuẩn không đạt; khi giải thích cho người dùng gọi là "cảnh chuẩn", không dùng mã E01).`,
    );
    if (pageCtx?.checkpointId) {
      lines.push(
        `Form đang mở từ trang checkpoint ${pageCtx.checkpointId}: robot, tác vụ, kiến trúc và checkpoint đã KHÓA. Chỉ đề xuất form_patch.benchmark và form_patch.early_stop_e01; không đề xuất robot_id / task_id / model_type / model_id.`,
      );
    }
  }
  const activeDraft = Object.fromEntries(
    Object.entries(draft).filter(([, v]) => v !== undefined && v !== null && v !== ""),
  );
  if (Object.keys(activeDraft).length > 0) {
    lines.push(`Giá trị đang điền trên form: ${JSON.stringify(activeDraft)}`);
  }
  if (copilotForms) {
    const robots = copilotForms.train.robots
      .map((r) => {
        const count = copilotForms.train.datasets.filter((d) => d.robot === r.id && !d.blocked && d.split !== "validation").length;
        return `${r.id}(${r.name}: ${count} dataset)`;
      })
      .join(", ");
    const datasets = copilotForms.train.datasets
      .slice(0, 12)
      .map((d) => `${d.id}[robot=${d.robot ?? "?"},task=${d.task_id ?? "?"}]`)
      .join(", ");
    const checkpoints = copilotForms.train.checkpoints
      .slice(0, 12)
      .map((c) => `${c.id}[${c.model_type}]`)
      .join(", ");
    if (robots) lines.push(`Robots khả dụng: ${robots}`);
    if (datasets) lines.push(`Datasets khả dụng: ${datasets}`);
    if (checkpoints) lines.push(`Checkpoints khả dụng: ${checkpoints}`);
  }
  return lines.length > 0 ? `[Ngữ cảnh Form Copilot]\n${lines.join("\n")}` : "";
}

/** Trang đang mở lúc gửi câu hỏi (đọc thẳng location: query string như ?model= không cần hook). */
function currentPage(): PageContext {
  if (typeof window === "undefined") return describePage("/");
  return describePage(window.location.pathname, window.location.search);
}

function extractPatch(
  msg: string,
  copilotForms?: CopilotFormsProps,
  mode?: CopilotMode,
): Record<string, unknown> {
  // Tab "Khác" chỉ hỏi đáp: không bắt câu thành config (câu hỏi chung không được sinh thẻ đề xuất)
  if (mode === "other" || isEvalPhaseQuestion(msg)) return {};
  const q = msg.toLowerCase();
  const patch: Record<string, unknown> = {};
  if (/\bturbovla\b/.test(q)) patch.model_type = "turbovla";
  else if (/\bsmolvla\b/.test(q)) patch.model_type = "smolvla";
  else if (/\bact\b/.test(q)) patch.model_type = "act";

  if (mode === "noise") {
    const verM = q.match(/\b(v\d+)\b/);
    if (verM) patch.version = verM[1];
    if (/\bfinal\b|\btest\b/.test(q)) patch.split = "test";
    else if (/\bdev\b/.test(q)) patch.split = "dev";
    const psM = q.match(/(\d+)\s*(?:cảnh|scene|scenes|suite)\b/);
    if (psM) {
      const n = Number(psM[1]);
      if (n >= 2 && n <= 200) patch.per_suite = n;
    }
  } else if (mode === "dataset") {
    if (/\bhẹp\b|\bnarrow\b/.test(q)) patch.preset = "narrow";
    else if (/\brộng\b|\bwide\b/.test(q)) patch.preset = "wide";
    else if (/\btiêu chuẩn\b|\bstandard\b/.test(q)) patch.preset = "standard";
  } else {
    if (/\bthử nhanh\b|\bchạy thử\b|\btest nhanh\b|\b(huấn luyện|train)\s+nhanh\b|\bnhanh thôi\b|\bquick\b/.test(q)) {
      patch.steps = 2000;
      patch.batch_size = 8;
    } else if (/\btiêu chuẩn\b|\bstandard\b/.test(q)) {
      patch.steps = 20000;
      patch.batch_size = 8;
    }
    if (/\btắt lấy mẫu theo khâu\b|\bkhông lấy mẫu theo khâu\b|\blấy mẫu tự nhiên\b/.test(q)) {
      patch.phase_preset = "natural";
    } else if (/\bcân bằng 3 khâu\b|\bchia đều 3 khâu\b|\bđều 3 khâu\b/.test(q)) {
      patch.phase_preset = "equal";
    } else if (/\bcăn bậc 2\b|\bcăn bậc hai\b/.test(q)) {
      patch.phase_preset = "sqrt";
    } else if (/\bkẹp\s*\+\s*rút\b|\bkẹp và rút\b/.test(q)) {
      patch.phase_preset = "both";
    } else if (/\bưu tiên kẹp\b|\btăng mẫu khâu kẹp\b|\btăng mẫu khâu khó\b|\blấy mẫu theo khâu\b/.test(q)) {
      patch.phase_preset = "squeeze";
    }
  }

  const stepsM = q.match(/(\d+(?:[.,]\d+)?)\s*(k)?\s*(bước|step|steps)\b/);
  if (stepsM) {
    const raw = Number(stepsM[1].replace(",", "."));
    if (Number.isFinite(raw) && raw > 0) patch.steps = Math.round(stepsM[2] ? raw * 1000 : raw);
  }
  const demosM = q.match(/(\d+)\s*(demo|demos|episode|episodes)\b/);
  if (demosM) {
    const n = Number(demosM[1]);
    if (n >= 10 && n <= 1000) patch.demos = n;
  }
  if (/\bvalidation\b/.test(q)) patch.seed_range = "validation";
  else if (/\btrain\b/.test(q) && /\bseed\b/.test(q)) patch.seed_range = "train";

  // Robot nêu đúng mã (vd. "yellowarm") thì lấy robot đó; luật từ khóa bên dưới chỉ dùng khi không khớp robot nào có thật
  const knownRobot = copilotForms?.train.robots
    .map((r) => r.id)
    .sort((a, b) => b.length - a.length)
    .find((id) => new RegExp(`(^|[^a-z0-9_])${id.toLowerCase().replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}($|[^a-z0-9_])`).test(q));
  if (knownRobot) {
    patch.robot_id = knownRobot;
  } else if (/\bfranka\b|\bshelf\b|\bkệ\b/.test(q)) {
    patch.task_id = "franka_shelf_pick";
    patch.robot_id = "franka_fr3";
  } else if (/\bshop\b|\bbán hàng\b/.test(q)) {
    patch.task_id = "dual_orca_shop";
    patch.robot_id = "yellowarm_orca_dual";
  } else if (/\borca\b|\byellowarm\b/.test(q)) {
    patch.task_id = "dual_orca_pick";
    patch.robot_id = "yellowarm_orca_dual";
  }

  if (copilotForms) {
    const ds = copilotForms.train.datasets.find((d) => q.includes(d.id.toLowerCase()));
    if (ds) {
      patch.dataset_id = ds.id;
      // tác vụ / robot theo dataset đã chọn, không theo từ khóa
      if (ds.task_id) patch.task_id = ds.task_id;
      if (ds.robot) patch.robot_id = ds.robot;
    }
    const ck = copilotForms.train.checkpoints.find((c) => q.includes(c.id.toLowerCase()));
    if (ck) {
      if (mode === "check") patch.model_id = ck.id;
      else patch.init_model_id = ck.id;
    }
  }
  const runNamedM = msg.match(/(?:đặt tên run(?:\s+là)?|tên run(?:\s+là)?|run[_\s]?name(?:\s*[:=]\s*|\s+))\s*([a-zA-Z0-9_-]{3,60})\b/i);
  if (runNamedM) {
    patch.run_name = runNamedM[1];
  } else if (/(?:đặt|gợi ý|tạo|chọn)\s+tên\s+run|tên\s+run\s+(?:hộ|giúp|giùm)/i.test(q)) {
    const model = String(patch.model_type ?? "run").toLowerCase();
    const tag = String(patch.task_id ?? "model").replace(/[^a-z0-9]+/gi, "_").slice(0, 18);
    const stamp = new Date().toISOString().slice(11, 16).replace(":", "");
    patch.run_name = `${model}_${tag}_${stamp}`.replace(/^_+|_+$/g, "");
  }
  const dsNamedM = msg.match(/(?:đặt tên|tên)\s+(?:dataset|bộ(?:\s+dữ\s+liệu)?)(?:\s+(?:này|là))?\s*[:=]?\s*([a-zA-Z0-9_-]{2,40})\b/i);
  if (dsNamedM && !/^(cho|hộ|giúp|giùm|này)$/i.test(dsNamedM[1])) {
    const key = patch.task_id === "dual_orca_pick" || patch.task_id === "dual_orca_shop" ? "set_name" : "name";
    patch[key] = dsNamedM[1];
  } else if (/(?:đặt|gợi ý|tạo|chọn)\s+tên\s+(?:dataset|bộ)|tên\s+(?:dataset|bộ).*?(?:cho\s+tôi|hộ|giúp|giùm)/i.test(q)) {
    const key = patch.task_id === "dual_orca_pick" || patch.task_id === "dual_orca_shop" ? "set_name" : "name";
    const demosTag = typeof patch.demos === "number" ? `${patch.demos}d_` : "";
    const stamp = new Date().toISOString().slice(11, 16).replace(":", "");
    patch[key] = `v_${demosTag}${stamp}`;
  }
  if (mode === "train" || mode === undefined) {
    // spec 008: bộ lọc episode theo DR ở form Huấn luyện ("lọc ánh sáng 30–70", "tắt lọc", "lấy 120 demo")
    const flt = extractFilterPatch(msg);
    if (Object.keys(flt).length) {
      Object.assign(patch, flt);
      if ("filter_demos" in flt) delete patch.demos;
    }
  }
  return patch;
}

function sanitizeDatasetPatch(patch: Record<string, unknown>, copilotForms?: CopilotFormsProps) {
  if (!copilotForms || typeof patch.dataset_id !== "string") return;
  const known = copilotForms.train.datasets.find((d) => d.id === patch.dataset_id);
  if (known) {
    // dataset có thật quyết định tác vụ / robot, kể cả khi agent hoặc luật cục bộ đoán khác
    if (known.task_id) patch.task_id = known.task_id;
    if (known.robot) patch.robot_id = known.robot;
    return;
  }
  if (patch.dataset_id === "franka_shelf_pick") {
    patch.task_id ??= "franka_shelf_pick";
    patch.robot_id ??= "franka_fr3";
  } else if (patch.dataset_id === "dual_orca_pick" || patch.dataset_id === "dual_orca_shop") {
    patch.task_id ??= patch.dataset_id;
    patch.robot_id ??= "yellowarm_orca_dual";
  }
  delete patch.dataset_id;
}

function modeHref(mode: CopilotMode, params?: Record<string, unknown>): string {
  if (mode === "dataset") return "/datasets?generate=1";
  if (mode === "noise") return "/scenarios";
  if (mode === "check") return "/validate";
  if (mode === "train") {
    const q = new URLSearchParams({ train: "1" });
    if (typeof params?.init_model_id === "string" && params.init_model_id) q.set("init", params.init_model_id);
    if (typeof params?.dataset_id === "string" && params.dataset_id) q.set("dataset", params.dataset_id);
    if (typeof params?.model_type === "string" && params.model_type) q.set("type", params.model_type);
    if (typeof params?.robot_id === "string" && params.robot_id) q.set("robot", params.robot_id);
    if (params?.lock === "1") q.set("lock", "1");
    return `/models?${q.toString()}`;
  }
  return "/";
}

export function useGatewayAgent(copilotForms?: CopilotFormsProps) {
  const pathname = usePathname();
  const router = useRouter();
  const pageCtx = pageContextFromPath(pathname);
  const [sessionId, setSessionId] = useState<string>(() =>
    typeof crypto !== "undefined" && "randomUUID" in crypto ? crypto.randomUUID().replace(/-/g, "") : `s_${Date.now()}`,
  );
  const [turns, setTurns] = useState<Turn[]>([]);
  const [pending, setPending] = useState<Pending | null>(null);
  const [draft, setDraft] = useState<Record<string, unknown>>({});
  const [pendingPatch, setPendingPatch] = useState<Record<string, unknown> | null>(null);
  const [edited, setEdited] = useState(false);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [job, setJob] = useState<{ label: string; href: string } | null>(null);
  const [copilotOpen, setCopilotOpen] = useState(false);
  const [copilotMode, setCopilotMode] = useState<CopilotMode>(() => pageCtx.defaultMode);
  const [draftVersion, setDraftVersion] = useState(0);
  const [appliedPatch, setAppliedPatch] = useState<{ version: number; patch: Record<string, unknown> } | null>(null);
  const [trainProposal, setTrainProposal] = useState<typeof appliedPatch>(null);
  const [screeningProposal, setScreeningProposal] = useState<{ version: number; config: ScreeningProposal } | null>(null);
  const screeningVersion = useRef(0);
  const trainProposalVersion = useRef(0);
  const [suggestion, setSuggestion] = useState<Suggestion | null>(null);
  const [lockDataset, setLockDataset] = useState(false);
  const navTargetPathRef = useRef<string | null>(null);
  const prevPathRef = useRef<string>(pathname);

  useEffect(() => {
    if (!copilotOpen) setLockDataset(false);
  }, [copilotOpen]);

  useEffect(() => {
    if (prevPathRef.current === pathname) return;
    prevPathRef.current = pathname;
    if (navTargetPathRef.current && pathname?.startsWith(navTargetPathRef.current)) {
      navTargetPathRef.current = null;
      return;
    }
    navTargetPathRef.current = null;
    setTrainProposal(null);
    setScreeningProposal(null);
    setCopilotMode(pageCtx.defaultMode);
    setPendingPatch(null);
    setSuggestion(null);
    setLockDataset(false);
  }, [pathname, pageCtx.defaultMode]);

  useEffect(() => {
    try {
      const raw = window.sessionStorage.getItem("gateway_copilot_v1");
      if (!raw) return;
      const saved = JSON.parse(raw) as {
        sessionId?: string;
        turns?: Turn[];
        draft?: Record<string, unknown>;
        copilotMode?: CopilotMode;
      };
      if (saved.sessionId) setSessionId(saved.sessionId);
      if (Array.isArray(saved.turns)) setTurns(saved.turns);
      if (saved.draft && typeof saved.draft === "object") setDraft(saved.draft);
      if (saved.copilotMode && Array.isArray(saved.turns) && saved.turns.some((x) => x.role === "user")) {
        setCopilotMode(saved.copilotMode);
      }
    } catch {
      /* ignore corrupted sessionStorage */
    }
  }, []);

  useEffect(() => {
    try {
      window.sessionStorage.setItem(
        "gateway_copilot_v1",
        JSON.stringify({ sessionId, turns: turns.slice(-40), draft, copilotMode }),
      );
    } catch {
      /* ignore quota */
    }
  }, [sessionId, turns, draft, copilotMode]);

  function resetChat() {
    setLockDataset(false);
    const nextId =
      typeof crypto !== "undefined" && "randomUUID" in crypto ? crypto.randomUUID().replace(/-/g, "") : `s_${Date.now()}`;
    setSessionId(nextId);
    setTurns([]);
    setPending(null);
    setPendingPatch(null);
    setSuggestion(null);
    setTrainProposal(null);
    setScreeningProposal(null);
    setErr(null);
    setJob(null);
    try {
      window.sessionStorage.removeItem("gateway_copilot_v1");
    } catch {
      /* ignore */
    }
  }

  async function ask(raw: string, forcedMode?: CopilotMode) {
    // tab gửi kèm: openCopilot(mode) rồi ask(msg) ngay thì state chưa kịp đổi
    const mode = forcedMode ?? copilotMode;
    const msg = raw.trim();
    if (!msg || busy) return;
    const localPatch = extractPatch(msg, copilotForms, mode);
    const ctxBlock = buildCopilotContext(mode, { ...draft, ...localPatch }, copilotForms, copilotOpen, pageCtx);
    const designConversation = pending?.tool.startsWith("local_train_design") || suggestion?.patch.train_design_new === true;
    const history = turns
      .slice(designConversation ? -2 : -6)
      .map((t) => `${t.role === "user" ? "User" : "Agent"}: ${designConversation ? t.text.slice(0, 600) : t.text}`)
      .join("\n");
    const pageBlock = pageContextBlock(currentPage());
    const parts = [pageBlock, ctxBlock, history ? `Lịch sử hội thoại:\n${history}` : "", `Tin nhắn mới của User: ${msg}`].filter(Boolean);
    const prompt = parts.join("\n\n");
    setTurns((t) => [...t, { role: "user", text: msg }]);
    if (!copilotOpen) setCopilotOpen(true);
    setBusy(true);
    setErr(null);
    setJob(null);
    const { data, error } = await api
      .POST("/api/v1/chat", {
        body: {
          message: prompt,
          session_id: sessionId,
          copilot_mode: mode,
          raw_input: msg,
          // tab "Khác" không chạy luật cục bộ: null để backend không ghi nhầm thành "rule miss"
          rule_matched_keys: mode === "other" ? null : Object.keys(localPatch),
        },
      })
      .catch(() => ({ data: undefined, error: { detail: "Không gọi được /api/v1/chat" } }));
    setBusy(false);
    if (error || !data) {
      const m = errorMessage(error, "Agent không phản hồi");
      setErr(m);
      setTurns((t) => [...t, { role: "agent", text: `Lỗi: ${m}` }]);
      return;
    }
    if (data.session_id) setSessionId(data.session_id);
    if (data.refused) {
      // guardrail từ chối câu này: chỉ hiện lời từ chối, không đề xuất điền form / mở tab từ chính câu đó
      setPending(null);
      setSuggestion(null);
      setTurns((t) => [...t, { role: "agent", text: data.response }]);
      return;
    }
    if (adoptTrainingDesign(data)) return;
    const pa = data.pending_action as { tool?: string; args?: Record<string, unknown>; proposal_id?: string } | null | undefined;
    const rawPatch = (data.form_patch as Record<string, unknown> | undefined) ?? {};
    if (pa?.tool === "local_screening" && pa.args && pa.proposal_id) {
      setPending({ tool: pa.tool, args: pa.args, proposal_id: pa.proposal_id });
      setEdited(false);
      setPendingPatch(null);
      const href = typeof rawPatch.suggest_href === "string" ? rawPatch.suggest_href : undefined;
      setSuggestion(href ? { mode: null, patch: {}, href, screeningProposal: true } : null);
      setTurns((t) => [...t, { role: "agent", text: data.response }]);
      return;
    }
    if (!pa?.tool && Object.keys(rawPatch).length === 0 && isLocalFallbackReply(data.analysis)) {
      // Read-only fallback replies must not be turned into form proposals by client-side keyword rules.
      setPendingPatch(null);
      setSuggestion(null);
      setPending(null);
      setTurns((t) => [...t, { role: "agent", text: data.response }]);
      return;
    }
    const { copilot_mode: patchMode, suggest_href: suggestHref, ...srvPatch } = rawPatch;
    if (!pa?.tool && isLocalFallbackReply(data.analysis) && typeof suggestHref === "string" &&
        /^\/jobs\/[1-9]\d*$/.test(suggestHref)) {
      setPending(null);
      setPendingPatch(null);
      setSuggestion({ mode: null, patch: {}, href: suggestHref });
      setTurns((t) => [...t, { role: "agent", text: data.response }]);
      return;
    }
    if (!pa?.tool && openScreeningProposal(suggestHref)) {
      setTurns((t) => [...t, { role: "agent", text: data.response }]);
      return;
    }
    if (!pa?.tool && isTrainContinuationPatch(rawPatch)) {
      setPending(null);
      setPendingPatch(null);
      setTurns((t) => [...t, { role: "agent", text: data.response }]);
      if (suggestHref === "/train") {
        openTrainProposal(srvPatch);
      } else {
        setSuggestion({ mode: "train", patch: srvPatch, trainProposal: true });
      }
      return;
    }
    if (mode === "other") {
      // Tab "Khác": chỉ trả lời. Đề xuất config → nút gợi ý mở tab đích (giá trị mang theo dạng đề xuất), không tự chuyển,
      // không ghi vào draft. Agent lỡ gọi tool chạy job ở đây → từ chối interrupt, đổi thành gợi ý.
      const inferred = configTarget(msg);
      let target: CopilotMode | null =
        isCopilotMode(patchMode) && patchMode !== "other" && (inferred !== null || Object.keys(srvPatch).length > 0)
          ? patchMode
          : null;
      let carry: Record<string, unknown> = { ...srvPatch };
      if (pa?.tool) {
        await api.POST("/api/v1/chat/resume", { body: { session_id: data.session_id || sessionId, resume: "reject" } }).catch(() => null);
        target = target ?? inferMode([], { tool: pa.tool, args: pa.args ?? {} });
        carry = { ...carry, ...(pa.args ?? {}) };
      }
      const href = typeof suggestHref === "string" && suggestHref.startsWith("/") ? suggestHref : undefined;
      if (!target && !href) target = configTarget(msg); // agent không chỉ tab: dự phòng theo từ khóa
      if (target) {
        // giá trị người dùng đã nêu trong câu, bắt theo luật của tab đích; chỉ mang theo dạng đề xuất (Accept ở tab đích)
        const local = extractPatch(msg, copilotForms, target);
        carry = {
          ...local,
          ...carry,
          ...(local.filter_ranges || carry.filter_ranges
            ? { filter_ranges: mergeRanges(local.filter_ranges, carry.filter_ranges) }
            : {}),
        };
      }
      sanitizeDatasetPatch(carry, copilotForms);
      if (target) {
        // Điều hướng trang chính sang màn tương ứng thay vì nhét form vào sidebar phải
        setSuggestion({ mode: target, patch: carry, href });
        setPending(null);
        setTurns((t) => [
          ...t,
          {
            role: "agent",
            text: pa?.tool
              ? `Mình đề xuất mở màn **${MODE_LABEL[target]}**. Chỉ chuyển trang khi bạn đồng ý.`
              : data.response,
          },
        ]);
        return;
      }
      setSuggestion(href ? { mode: null, patch: carry, href } : null);
      setPending(null);
      setTurns((t) => [
        ...t,
        {
          role: "agent",
          text: data.response,
        },
      ]);
      return;
    }
    if (isCopilotMode(patchMode)) {
      setCopilotMode(patchMode);
    }
    const mergedIncoming: Record<string, unknown> = { ...localPatch, ...srvPatch, ...(pa?.args ?? {}) };
    if (localPatch.filter_ranges || srvPatch.filter_ranges) {
      // khoảng lọc gộp theo từng nhóm: luật cục bộ bắt được nhóm agent bỏ sót và ngược lại
      mergedIncoming.filter_ranges = mergeRanges(localPatch.filter_ranges, srvPatch.filter_ranges);
    }
    if (typeof data.response === "string") {
      const quoted = data.response.match(/['"`]([a-zA-Z0-9][a-zA-Z0-9_-]{2,48})['"`]/)?.[1];
      if (quoted) {
        if (mode === "dataset" && !srvPatch.name && !srvPatch.set_name && localPatch.name) {
          mergedIncoming.name = quoted;
        } else if (mode === "train" && !srvPatch.run_name && localPatch.run_name) {
          mergedIncoming.run_name = quoted;
        }
      }
    }
    sanitizeDatasetPatch(mergedIncoming, copilotForms);
    if (pa?.tool && pa.args) {
      const nextPending = { tool: pa.tool, args: pa.args };
      setEdited(false);
      setCopilotMode(inferMode(turns, nextPending));
      if (copilotOpen && FORM_RUN_TOOLS.has(pa.tool)) {
        // Form đang mở và chạy được job này: một thẻ duy nhất (đề xuất điền form, gồm cả tham số job). Job chạy bằng nút
        // gửi của form, nên bỏ yêu cầu chạy của agent (như submitDirect) thay vì hiện thêm thẻ "Đề xuất chạy".
        setPending(null);
        await api
          .POST("/api/v1/chat/resume", { body: { session_id: data.session_id || sessionId, resume: "reject" } })
          .catch(() => null);
        setPendingPatch((p) => diffPatch({ ...(p ?? {}), ...mergedIncoming }, draft));
        setTurns((t) => [
          ...t,
          {
            role: "agent",
            text: "Mình đã chuẩn bị đề xuất cho form bên dưới. Bấm Accept để điền vào form, kiểm tra lại rồi bấm nút gửi của form để chạy.",
          },
        ]);
      } else if (copilotOpen) {
        setPending(nextPending);
        setPendingPatch((p) => diffPatch({ ...(p ?? {}), ...mergedIncoming }, draft));
        setTurns((t) => [
          ...t,
          { role: "agent", text: "Mình đã chuẩn bị đề xuất thay đổi form bên dưới — bạn bấm Accept để áp dụng hoặc Reject để bỏ nhé." },
        ]);
      } else {
        setPending(nextPending);
        setDraft((d) => ({ ...d, ...srvPatch, ...pa.args }));
        setDraftVersion((v) => v + 1);
        setTurns((t) => [
          ...t,
          { role: "agent", text: "Mình đã điền sẵn đề xuất bên dưới. Bạn kiểm tra hoặc mở form kép để chỉnh cùng AI nhé." },
        ]);
      }
    } else {
      setPending(null);
      if (Object.keys(mergedIncoming).length > 0) {
        if (copilotOpen) {
          setPendingPatch((p) => diffPatch({ ...(p ?? {}), ...mergedIncoming }, draft));
        } else {
          setDraft((d) => ({ ...d, ...srvPatch }));
          setDraftVersion((v) => v + 1);
        }
      }
      setTurns((t) => [...t, { role: "agent", text: data.response }]);
    }
  }

  function acceptPatch(key?: string) {
    if (!pendingPatch) return;
    const nextVersion = draftVersion + 1;
    if (key) {
      if (!(key in pendingPatch)) return;
      const val = pendingPatch[key];
      setDraft((d) => ({ ...d, [key]: key === "filter_ranges" ? mergeRanges(d.filter_ranges, val) : val }));
      setDraftVersion(nextVersion);
      setAppliedPatch({ version: nextVersion, patch: { [key]: val } });
      setEdited(true);
      const rest = { ...pendingPatch };
      delete rest[key];
      setPendingPatch(Object.keys(rest).length > 0 ? rest : null);
      return;
    }
    setDraft((d) => ({
      ...d,
      ...pendingPatch,
      ...("filter_ranges" in pendingPatch ? { filter_ranges: mergeRanges(d.filter_ranges, pendingPatch.filter_ranges) } : {}),
    }));
    setDraftVersion(nextVersion);
    setAppliedPatch({ version: nextVersion, patch: pendingPatch });
    setEdited(true);
    setPendingPatch(null);
  }

  function rejectPatch(key?: string) {
    if (!pendingPatch) return;
    if (key) {
      const rest = { ...pendingPatch };
      delete rest[key];
      setPendingPatch(Object.keys(rest).length > 0 ? rest : null);
      return;
    }
    setPendingPatch(null);
  }

  function followSuggestion() {
    if (suggestion?.trainProposal) {
      openTrainProposal(suggestion.patch, true);
      return;
    }
    if (suggestion?.screeningProposal) {
      openScreeningProposal(suggestion.href, true);
      return;
    }
    if (suggestion?.href && !suggestion.mode) {
      navTargetPathRef.current = suggestion.href.split("?")[0];
      router.push(suggestion.href);
      setSuggestion(null);
      return;
    }
    if (!suggestion?.mode) return;
    const target = suggestion.mode;
    setCopilotMode(target);
    const carry = diffPatch(suggestion.patch, draft);
    if (carry) setPendingPatch(carry);
    const nextHref = suggestion.href ?? modeHref(target, suggestion.patch);
    navTargetPathRef.current = nextHref.split("?")[0];
    router.push(nextHref);
    setSuggestion(null);
  }

  function dismissSuggestion() {
    setSuggestion(null);
  }

  function updateField(k: string, v: unknown) {
    setDraft((d) => ({ ...d, [k]: v }));
    setEdited(true);
  }

  function welcomeFor(target: CopilotMode): string {
    if (target === "other" && pageCtx.datasetId) {
      return `Bạn đang xem dataset **${pageCtx.datasetId}**. Bạn có thể hỏi xem bộ này đã phủ đủ edge case chưa hoặc nhờ mình đề xuất sinh data bổ sung cho phần yếu.`;
    }
    if (target === "other" && pageCtx.checkpointId) {
      return `Bạn đang xem checkpoint **${pageCtx.checkpointId}**. Bạn có thể hỏi xem checkpoint này ổn chưa, vì sao bị lỗi hay nên cải thiện theo hướng nào.`;
    }
    if (target === "other" && pageCtx.path === "/datasets") {
      return "Bạn đang ở trang **Bộ dữ liệu**. Bạn có thể hỏi về split train/validation, số demo nên sinh, hoặc nhờ mình mở form sinh dataset mới.";
    }
    if (target === "other") {
      // tab hỏi đáp ở một trang xem dữ liệu khác (job, model, robot, ...): lời chào nêu trang / đối tượng đang xem
      const page = currentPage();
      if (page.mode !== null) return pageWelcome(page);
    }
    return MODE_WELCOME[target];
  }

  function openCopilot(mode?: CopilotMode) {
    if (mode && mode !== "train") setLockDataset(false);
    const hasUserTurns = turns.some((x) => x.role === "user");
    const target = mode ?? (pending ? inferMode(turns, pending) : pageCtx.defaultMode);
    setCopilotMode(target);
    setTurns((t) => (hasUserTurns ? t : [{ role: "agent", text: welcomeFor(target) }]));
    setCopilotOpen(true);
  }

  function openTrainContinue(opts: {
    initModelId: string;
    datasetId?: string | null;
    modelType?: string | null;
    robotId?: string | null;
  }) {
    setDraft({
      init_model_id: opts.initModelId,
      ...(opts.datasetId ? { dataset_id: opts.datasetId } : {}),
      ...(opts.modelType ? { model_type: opts.modelType } : {}),
      ...(opts.robotId ? { robot_id: opts.robotId } : {}),
    });
    setPendingPatch(null);
    setEdited(false);
    setLockDataset(Boolean(opts.datasetId));
    openCopilot("train");
    const nextHref = modeHref("train", {
      init_model_id: opts.initModelId,
      dataset_id: opts.datasetId,
      model_type: opts.modelType,
      robot_id: opts.robotId,
      lock: "1",
    });
    navTargetPathRef.current = nextHref.split("?")[0];
    router.push(nextHref);
  }

  function openTrainProposal(patch: Record<string, unknown>, navigationApproved = false) {
    if (!navigationApproved && pathname !== "/train") {
      setSuggestion({ mode: "train", patch, trainProposal: true });
      return;
    }
    const fields = { ...patch };
    delete fields.copilot_mode;
    delete fields.suggest_href;
    setAppliedPatch(null);
    setTrainProposal({ version: --trainProposalVersion.current, patch: fields });
    setDraft({});
    setPendingPatch(null);
    setSuggestion(null);
    setLockDataset(false);
    setCopilotMode("train");
    navTargetPathRef.current = pathname === "/train" ? null : "/train";
    if (pathname !== "/train") router.push("/train");
  }

  function openScreeningProposal(href: unknown, navigationApproved = false) {
    const config = parseScreeningProposal(href);
    if (!config) return false;
    if (!navigationApproved) {
      setSuggestion({ mode: null, patch: {}, href: config.href, screeningProposal: true });
      return true;
    }
    setScreeningProposal({ version: ++screeningVersion.current, config });
    setPendingPatch(null);
    setSuggestion(null);
    setCopilotMode("check");
    navTargetPathRef.current = pathname === "/validate/noise-dev" ? null : "/validate/noise-dev";
    router.push(config.href);
    return true;
  }

  function clearScreeningProposal(version: number) {
    setScreeningProposal((current) => current?.version === version ? null : current);
  }

  function adoptScreeningApproval(proposal: Pending, proposalSession: string, href: string | undefined, response: string) {
    setPending({ ...proposal, session_id: proposalSession });
    setEdited(false);
    setPendingPatch(null);
    setSuggestion(href ? { mode: null, patch: {}, href, screeningProposal: true } : null);
    setCopilotOpen(true);
    setTurns((t) => [...t, { role: "agent", text: response }]);
  }

  function adoptTrainingDesign(data: { response: string; session_id?: string; analysis?: string; form_patch?: unknown; pending_action?: unknown }) {
    const raw = (data.form_patch ?? {}) as Record<string, unknown>;
    const design = raw.train_design as { stage?: string; patch?: Record<string, unknown> } | undefined;
    if (!design) return false;
    const action = data.pending_action as Pending | null;
    let validDraft = false;
    try { validDraft = JSON.parse(data.analysis ?? "{}").action === "read"; } catch { /* no validated proposal */ }
    setPending(action?.tool ? { ...action, session_id: data.session_id ?? sessionId } : null);
    setEdited(false);
    setPendingPatch(null);
    setSuggestion(validDraft && design.patch?.dataset_id && (design.stage === "final" || design.stage === "submitted")
      ? { mode: "train", patch: design.patch, trainProposal: true } : null);
    setCopilotOpen(true);
    setTurns((t) => [...t, { role: "agent", text: data.response }]);
    return true;
  }

  function clearTrainProposal(version: number) {
    setTrainProposal((current) => current?.version === version ? null : current);
  }

  async function submitDirect(mode: CopilotMode) {
    setBusy(true);
    setErr(null);
    if (pending) {
      await api.POST("/api/v1/chat/resume", { body: { session_id: sessionId, resume: "reject" } }).catch(() => null);
    }
    let submitted: { label: string; href: string } | null = null;
    let errObj: unknown = null;

    if (mode === "dataset") {
      const tid = String(draft.task_id ?? "franka_shelf_pick");
      if (tid === "dual_orca_pick" || tid === "dual_orca_shop") {
        const res = await api
          .POST("/api/jobs/generate", {
            body: {
              task_id: tid as FlowTask,
              set_name: String(draft.set_name ?? draft.name ?? "v1"),
              clean: Number(draft.clean ?? 70),
              dart: Number(draft.dart ?? 30),
              seed_range: (draft.seed_range === "validation" ? "validation" : "train") as "train" | "validation",
              randomize: Boolean(draft.randomize),
            },
          })
          .catch(() => ({ data: undefined, error: { detail: "Không gửi được job" } }));
        if (res.data) submitted = { label: `#${res.data.id} → ${res.data.result}`, href: `/jobs/${res.data.id}` };
        else errObj = res.error;
      } else {
        const res = await api
          .POST("/api/jobs/generate-shelf", {
            body: {
              name: String(draft.name ?? "v1"),
              demos: Number(draft.demos ?? 300),
              seed_range: (draft.seed_range === "validation" ? "validation" : "train") as "train" | "validation",
              preset: typeof draft.preset === "string" ? draft.preset : null,
              ranges: {
                visual: [Number(draft.visual_lo ?? 25), Number(draft.visual_hi ?? 75)],
                spatial: [Number(draft.spatial_lo ?? 25), Number(draft.spatial_hi ?? 75)],
                physical: [Number(draft.physical_lo ?? 25), Number(draft.physical_hi ?? 75)],
                geometry: [Number(draft.geometry_lo ?? 25), Number(draft.geometry_hi ?? 75)],
              },
            },
          })
          .catch(() => ({ data: undefined, error: { detail: "Không gửi được job" } }));
        if (res.data) submitted = { label: `#${res.data.id} → ${res.data.result}`, href: `/jobs/${res.data.id}` };
        else errObj = res.error;
      }
    } else if (mode === "train" && (draft.filter_enabled || draft.filter_ranges)) {
      // spec 008: train có lọc episode theo DR → route của tác vụ (danh sách episode tính ở backend)
      const ranges = mergeRanges({ visual: [30, 70], spatial: [30, 70], physical: [30, 70] }, draft.filter_ranges);
      const res = await api
        .POST("/api/shelf-local/jobs/train", {
          body: {
            dataset_id: String(draft.dataset_id ?? ""),
            model_type: String(draft.model_type ?? "smolvla"),
            run_name: String(draft.run_name ?? "run_v1"),
            steps: Number(draft.steps ?? 8000),
            batch_size: Number(draft.batch_size ?? 8),
            init_model_id: draft.init_model_id ? String(draft.init_model_id) : null,
            target: "runner",
            filter:
              draft.filter_enabled === false
                ? null
                : {
                    ranges: ranges as Record<string, number[]>,
                    demos: typeof draft.filter_demos === "number" ? draft.filter_demos : null,
                    seed: typeof draft.filter_seed === "number" ? draft.filter_seed : 0,
                  },
          },
        })
        .catch(() => ({ data: undefined, error: { detail: "Không gửi được job train" } }));
      if (res.data) submitted = { label: `#${res.data.id} (${String(draft.run_name ?? "run")})`, href: `/jobs/${res.data.id}` };
      else errObj = res.error;
    } else if (mode === "train") {
      const res = await api
        .POST("/api/jobs/train", {
          body: {
            dataset_id: String(draft.dataset_id ?? ""),
            model_type: (["act", "smolvla", "turbovla"].includes(String(draft.model_type))
              ? String(draft.model_type)
              : "act") as "act" | "smolvla" | "turbovla",
            run_name: String(draft.run_name ?? "run_v1"),
            steps: Number(draft.steps ?? 10000),
            batch_size: Number(draft.batch_size ?? 8),
            init_model_id: draft.init_model_id ? String(draft.init_model_id) : null,
            target: "runner",
          },
        })
        .catch(() => ({ data: undefined, error: { detail: "Không gửi được job train" } }));
      if (res.data) submitted = { label: `#${res.data.id} (${String(draft.run_name ?? "run")})`, href: `/jobs/${res.data.id}` };
      else errObj = res.error;
    } else {
      // Cùng chuỗi với form "Bắt đầu đánh giá": Static Check → Noise Check (Dev) → Jetson; tác vụ suy ra ở backend
      const res = await api
        .POST("/api/pipeline/ci", {
          body: {
            model_id: String(draft.model_id ?? ""),
            benchmark: String(draft.benchmark ?? "v1"),
            early_stop_e01: draft.early_stop_e01 !== false,
          },
        })
        .catch(() => ({ data: undefined, error: { detail: "Không chạy được Pipeline đánh giá" } }));
      const ci = res.data;
      const jobId = ci?.noise_check.job_id ?? null;
      if (ci && ci.static_check.status === "failed") errObj = { detail: `Static Check không đạt: ${ci.static_check.detail}` };
      else if (ci && jobId != null) submitted = { label: `#${jobId} (Noise Check)`, href: `/jobs/${jobId}` };
      else if (ci) errObj = { detail: ci.noise_check.detail || "Noise Check không xếp được job" };
      else errObj = res.error;
    }

    setBusy(false);
    if (!submitted) {
      setErr(errorMessage(errObj, "Không gửi được yêu cầu"));
      return;
    }
    setPending(null);
    setCopilotOpen(false);
    setJob(submitted);
  }

  async function approve() {
    if (!pending || busy) return;
    if (!edited || pending.tool === "local_screening" || pending.tool.startsWith("local_train_design")) {
      setBusy(true);
      setErr(null);
      const { data, error } = await api
        .POST("/api/v1/chat/resume", { body: { session_id: pending.session_id ?? sessionId, resume: pending.proposal_id ? `approve:${pending.proposal_id}` : "approve" } })
        .catch(() => ({ data: undefined, error: { detail: "Không resume được agent" } }));
      setBusy(false);
      if (error || !data) {
        setErr(errorMessage(error, "Không xác nhận được proposal"));
        return;
      }
      if (adoptTrainingDesign(data)) return;
      setPending(null);
      setTurns((t) => [...t, { role: "agent", text: data.response }]);
      return;
    }
    await submitDirect(inferMode(turns, pending));
  }

  async function reject() {
    if (!pending || busy) return;
    setBusy(true);
    const res = await api
      .POST("/api/v1/chat/resume", { body: { session_id: pending.session_id ?? sessionId, resume: pending.proposal_id ? `reject:${pending.proposal_id}` : "reject" } })
      .catch(() => null);
    setBusy(false);
    if (res?.data && adoptTrainingDesign(res.data)) return;
    setPending(null);
    // Nếu agent vẫn cố đề xuất lại hành động rủi ro sau khi user từ chối, không đẩy chuỗi raw [CẦN PHÊ DUYỆT] vào chat.
    const raw = typeof res?.data?.response === "string" ? res.data.response : "";
    const hasReproposal = Boolean(res?.data?.pending_action) || raw.startsWith("[CẦN PHÊ DUYỆT]");
    const text = !hasReproposal && raw ? raw : "Đã hủy đề xuất.";
    setTurns((t) => [...t, { role: "agent", text }]);
  }

  return {
    pageCtx,
    turns,
    pending,
    draft,
    pendingPatch,
    busy,
    err,
    job,
    copilotOpen,
    setCopilotOpen,
    copilotMode,
    lockDataset,
    appliedPatch,
    suggestion,
    followSuggestion,
    dismissSuggestion,
    ask,
    acceptPatch,
    rejectPatch,
    updateField,
    openCopilot,
    openTrainContinue,
    openTrainProposal,
    openScreeningProposal,
    adoptScreeningApproval,
    adoptTrainingDesign,
    screeningProposal,
    clearScreeningProposal,
    trainProposal,
    clearTrainProposal,
    welcomeFor,
    resetChat,
    submitDirect,
    approve,
    reject,
  };
}

/** Đang chờ agent: đếm giây thật đã chờ (không giả lập bước), để người dùng biết app không treo. */
function BusyTurn() {
  const [secs, setSecs] = useState(0);
  useEffect(() => {
    const started = Date.now();
    const id = window.setInterval(() => setSecs(Math.floor((Date.now() - started) / 1000)), 1000);
    return () => window.clearInterval(id);
  }, []);
  return (
    <div className="text-left" role="status" aria-live="polite">
      <span className="inline-flex items-center gap-2 rounded-xl border bg-background px-3 py-1.5 text-muted-foreground">
        <span className="inline-flex gap-0.5" aria-hidden>
          <span className="size-1.5 animate-bounce rounded-full bg-current [animation-delay:-0.3s]" />
          <span className="size-1.5 animate-bounce rounded-full bg-current [animation-delay:-0.15s]" />
          <span className="size-1.5 animate-bounce rounded-full bg-current" />
        </span>
        AI đang tra dữ liệu và soạn câu trả lời{secs >= 2 ? ` · ${secs} giây` : "…"}
      </span>
    </div>
  );
}

function ChatHistory({
  turns,
  busy = false,
  className = "max-h-56",
  bare = false,
}: {
  turns: Turn[];
  busy?: boolean;
  className?: string;
  bare?: boolean;
}) {
  if (turns.length === 0 && !busy) return null;
  return (
    <div
      className={`${className} space-y-2.5 overflow-y-auto text-sm ${
        bare ? "px-4 py-3" : "rounded-xl border bg-muted/20 p-3"
      }`}
    >
      {turns.map((t, i) => (
        <div key={i} className={t.role === "user" ? "text-right" : "text-left"}>
          <span
            className={
              t.role === "user"
                ? "inline-block max-w-full rounded-xl bg-primary px-3 py-1.5 text-left text-primary-foreground [overflow-wrap:anywhere]"
                : "inline-block max-w-full rounded-xl border bg-background px-3 py-1.5 text-left [overflow-wrap:anywhere]"
            }
          >
            {t.role === "user" ? t.text : <InlineMarks text={t.text} />}
          </span>
        </div>
      ))}
      {busy ? <BusyTurn /> : null}
    </div>
  );
}

export function AgentThread({
  agent,
  copilotForms,
}: {
  agent: ReturnType<typeof useGatewayAgent>;
  copilotForms?: CopilotFormsProps;
}) {
  const {
    pageCtx,
    turns,
    pending,
    draft,
    pendingPatch,
    busy,
    err,
    job,
    copilotOpen,
    setCopilotOpen,
    copilotMode,
    lockDataset,
    appliedPatch,
    suggestion,
    followSuggestion,
    dismissSuggestion,
    ask,
    acceptPatch,
    rejectPatch,
    updateField,
    openCopilot,
    openTrainContinue,
    welcomeFor,
    resetChat,
    submitDirect,
    approve,
    reject,
  } = agent;
  const [copilotInput, setCopilotInput] = useState("");
  const pathname = usePathname();
  // câu gợi ý theo trang: chỉ hiện khi chưa hỏi gì, và khi trang chưa có bộ gợi ý riêng (Bộ dữ liệu, checkpoint) bên dưới
  const page = copilotOpen && typeof window !== "undefined" ? describePage(pathname, window.location.search) : null;
  const ownSuggestions = copilotMode === "other" && (pageCtx.path === "/datasets" || Boolean(pageCtx.checkpointId));
  const pageSuggestions = page && !ownSuggestions && !turns.some((t) => t.role === "user") ? page.suggestions : [];

  return (
    <>
      {/* Docked Right Sidebar (Colab Gemini style): luôn giữ bề rộng gọn để không chèn ép trang chính */}
      {copilotOpen ? (
        <aside
          aria-label="AI Copilot"
          data-copilot-ui
          className="fixed inset-y-14 right-0 z-50 flex min-h-0 w-full flex-col border-l bg-card shadow-xl sm:w-[380px] lg:w-[400px] md:sticky md:top-0 md:z-50 md:h-svh md:shrink-0 md:shadow-none"
        >
          <div className="flex items-center justify-between gap-2 border-b px-4 py-2.5 text-xs">
            <div className="flex flex-wrap items-center gap-2">
              <span className="flex items-center gap-1.5 font-semibold text-foreground">
                <Bot className="size-4 text-primary" aria-hidden />
                AI Copilot
              </span>
              {copilotMode !== "other" ? (
                <span className="rounded-full border border-primary/40 bg-primary/10 px-2.5 py-0.5 font-medium">
                  {MODE_LABEL[copilotMode]}
                </span>
              ) : null}
            </div>
            <div className="flex items-center gap-1">
              {turns.length > 0 ? (
                <button
                  type="button"
                  onClick={resetChat}
                  title="Cuộc trò chuyện mới"
                  className="inline-flex items-center gap-1 rounded-md px-2 py-1 text-[11px] font-medium text-muted-foreground hover:bg-muted hover:text-foreground"
                >
                  <RotateCcw className="size-3" aria-hidden />
                  Mới
                </button>
              ) : null}
              <button
                type="button"
                onClick={() => setCopilotOpen(false)}
                aria-label="Thu gọn AI Copilot"
                title="Thu gọn AI Copilot"
                className="rounded-md p-1 text-muted-foreground hover:bg-muted hover:text-foreground"
              >
                <X className="size-4" aria-hidden />
              </button>
            </div>
          </div>

          <div className="min-h-0 flex-1 flex flex-col">
            {/* Copilot Chat */}
            <div className="flex min-h-0 flex-1 flex-col">
              <div className="min-h-0 flex-1 flex flex-col">
                <ChatHistory
                  turns={turns.length > 0 ? turns : [{ role: "agent", text: welcomeFor(copilotMode) }]}
                  busy={busy}
                  bare
                  className="min-h-0 flex-1"
                />
                {copilotMode === "other" && pageCtx.path === "/datasets" && turns.filter((t) => t.role === "user").length === 0 ? (
                  <div className="flex flex-wrap gap-1.5 px-4 pb-2">
                    {[
                      {
                        label: "Nên sinh bao nhiêu demo?",
                        prompt: "Nên sinh bao nhiêu demo cho tập train để model học ổn định?",
                      },
                      {
                        label: "Split train vs validation?",
                        prompt: "Khác nhau giữa split train và validation là gì, sao không được trộn?",
                      },
                      {
                        label: "Sinh dataset mới",
                        prompt: "Tôi muốn sinh dataset mới cho Franka 300 demo",
                      },
                      {
                        label: "Kiểm tra chất lượng dataset?",
                        prompt: "Khi tải lên hoặc sinh dataset cần kiểm tra những tiêu chí gì?",
                      },
                    ].map((q) => (
                      <button
                        key={q.label}
                        type="button"
                        onClick={() => void ask(q.prompt, "other")}
                        className="rounded-full border bg-muted/40 px-2.5 py-1 text-[11px] hover:bg-muted"
                      >
                        {q.label}
                      </button>
                    ))}
                  </div>
                ) : null}
                {copilotMode === "other" && pageCtx.datasetId && turns.filter((t) => t.role === "user").length === 0 ? (
                  <div className="flex flex-wrap gap-1.5 px-4 pb-2">
                    <button
                      type="button"
                      onClick={() => void ask(`Dataset ${pageCtx.datasetId} đã phủ đủ các edge case chưa?`, "other")}
                      className="rounded-full border bg-muted/40 px-2.5 py-1 text-[11px] hover:bg-muted"
                    >
                      Phủ đủ edge case chưa?
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        void ask(`Giúp tôi sinh data bổ sung để khôi phục phần phủ yếu của dataset ${pageCtx.datasetId}`, "other")
                      }
                      className="rounded-full border bg-muted/40 px-2.5 py-1 text-[11px] hover:bg-muted"
                    >
                      Sinh data bổ sung phần yếu
                    </button>
                  </div>
                ) : null}
                {copilotMode === "other" && pageCtx.checkpointId && turns.filter((t) => t.role === "user").length === 0 ? (
                  <div className="flex flex-wrap gap-1.5 px-4 pb-2">
                    {[
                      {
                        label: "Checkpoint này ổn chưa?",
                        prompt: `Đánh giá tổng thể checkpoint ${pageCtx.checkpointId} giúp tôi — checkpoint này ổn chưa?`,
                      },
                      {
                        label: "Vì sao chưa đạt?",
                        prompt: `Vì sao checkpoint ${pageCtx.checkpointId} chưa đạt hoặc đang có lỗi?`,
                      },
                      {
                        label: "Nên cải thiện hướng nào?",
                        prompt: `Với checkpoint ${pageCtx.checkpointId}, nên cải thiện theo hướng nào tiếp theo?`,
                      },
                      {
                        label: "Tiến độ 5 stage?",
                        prompt: `Tiến độ các stage đánh giá của checkpoint ${pageCtx.checkpointId} hiện tại ra sao?`,
                      },
                    ].map((q) => (
                      <button
                        key={q.label}
                        type="button"
                        onClick={() => void ask(q.prompt, "other")}
                        className="rounded-full border bg-muted/40 px-2.5 py-1 text-[11px] hover:bg-muted"
                      >
                        {q.label}
                      </button>
                    ))}
                  </div>
                ) : null}
                {pageSuggestions.length > 0 ? (
                  <div className="flex flex-wrap gap-1.5 px-4 pb-2">
                    {pageSuggestions.map((s) => (
                      <button
                        key={s}
                        type="button"
                        disabled={busy}
                        onClick={() => void ask(s, copilotMode)}
                        className="rounded-full border bg-muted/40 px-2.5 py-1 text-left text-[11px] hover:bg-muted"
                      >
                        {s}
                      </button>
                    ))}
                  </div>
                ) : null}
              </div>
              <div className="grid gap-2 px-4 pb-2 empty:hidden">
              {err ? <Notice tone="error">{err}</Notice> : null}
              {job ? (
                <Notice tone="info">
                  Đã gửi yêu cầu <Link href={job.href}>{job.label}</Link>.
                </Notice>
              ) : null}
              {suggestion ? (
                <div className="space-y-2 rounded-lg border border-primary/30 bg-primary/5 p-2.5 text-xs">
                  <div className="flex items-center gap-1.5 font-semibold">
                    <Sparkles className="size-3.5 text-primary" aria-hidden />
                    <span>Đồng ý chuyển trang?</span>
                  </div>
                  {Object.keys(suggestion.patch).length ? (
                    <CompactProposal title="Cấu hình đề xuất" summary={Object.entries(suggestion.patch).map(([k, v]) => `${FIELD_LABELS[k] ?? k}: ${formatPatchValue(k, v)}`).join(" · ")}>
                    <div className="space-y-2 text-muted-foreground">
                      {Object.entries(suggestion.patch).map(([k, v]) => (
                        <div key={k} className="break-words">
                          {FIELD_LABELS[k] ?? k}: <span className="mono text-foreground">{formatPatchValue(k, v)}</span>
                        </div>
                      ))}
                    </div>
                    </CompactProposal>
                  ) : null}
                  <div className="flex flex-wrap gap-2">
                    {suggestion.mode ? (
                      <Button kind="primary" onClick={followSuggestion}>
                        Mở form {MODE_LABEL[suggestion.mode]}
                        {Object.keys(suggestion.patch).length ? " với đề xuất này" : ""}
                      </Button>
                    ) : null}
                    {suggestion.href && !suggestion.mode ? <Button onClick={followSuggestion}>Đồng ý chuyển trang</Button> : null}
                    <Button onClick={dismissSuggestion}>Bỏ qua</Button>
                  </div>
                </div>
              ) : null}
              {pending ? (
                <div className="space-y-2 rounded-lg border border-primary/30 bg-primary/5 p-2.5 text-xs">
                  <div className="flex items-center gap-1.5 font-semibold">
                    <Sparkles className="size-3.5 text-primary" aria-hidden />
                    <span>{pending.tool === "local_train_design_section" ? "Duyệt cấu hình theo bước" : "Đề xuất chạy từ AI · độc lập với chuyển trang"}</span>
                  </div>
                  <p className="text-foreground">
                    <span className="font-medium">{describePending(pending).label}</span>
                  </p>
                  <CompactProposal title={describePending(pending).label} summary={describePending(pending).detail || "Xem cấu hình trước khi xác nhận"}>
                    <dl className="space-y-3">
                      {Object.entries(pending.args).map(([k, v]) => (
                        <div key={k}>
                          <dt className="font-medium">{FIELD_LABELS[k] ?? k}</dt>
                          <dd className="whitespace-pre-wrap break-words font-mono text-muted-foreground">{typeof v === "object" ? JSON.stringify(v, null, 2) : String(v)}</dd>
                        </div>
                      ))}
                    </dl>
                  </CompactProposal>
                  <div className="flex flex-wrap gap-2">
                    <Button kind="primary" disabled={busy} onClick={approve}>
                      {busy ? "Đang gửi…" : pending.tool === "local_train_design_section" ? "Duyệt và tiếp tục" : "Xác nhận"}
                    </Button>
                    <Button disabled={busy} onClick={reject}>
                      Từ chối
                    </Button>
                  </div>
                </div>
              ) : null}
              {pendingPatch && Object.keys(pendingPatch).length > 0 ? (
                <div className="space-y-2 rounded-lg border border-primary/40 bg-primary/5 p-2.5 text-xs">
                  <div className="flex items-center justify-between gap-2">
                    <span className="flex items-center gap-1 font-semibold text-foreground">
                      <Sparkles className="size-3.5 text-primary" aria-hidden />
                      Đề xuất thay đổi form
                    </span>
                    <div className="flex items-center gap-1">
                      <button
                        type="button"
                        onClick={() => acceptPatch()}
                        className="inline-flex items-center gap-1 rounded bg-primary px-2 py-0.5 font-medium text-primary-foreground hover:opacity-90"
                      >
                        <Check className="size-3" aria-hidden />
                        Accept
                      </button>
                      <button
                        type="button"
                        onClick={() => rejectPatch()}
                        className="inline-flex items-center gap-1 rounded border px-2 py-0.5 text-muted-foreground hover:bg-muted hover:text-foreground"
                      >
                        <X className="size-3" aria-hidden />
                        Reject
                      </button>
                    </div>
                  </div>
                  <CompactProposal title="Đề xuất thay đổi form" summary={`${Object.keys(pendingPatch).length} thay đổi · ${Object.keys(pendingPatch).map((k) => FIELD_LABELS[k] ?? k).join(" · ")}`}>
                  <div className="space-y-1">
                    {Object.entries(pendingPatch).map(([k, v]) => {
                      const prev = draft[k];
                      return (
                        <div key={k} className="flex items-center justify-between gap-2 rounded border bg-background/70 px-2 py-1">
                          <div className="min-w-0 break-words">
                            <span className="text-muted-foreground">{FIELD_LABELS[k] ?? k}: </span>
                            <span className="line-through text-red-400/80">
                              {prev !== undefined && prev !== null && prev !== "" ? formatPatchValue(k, prev) : "(trống)"}
                            </span>
                            <span className="mx-1 text-muted-foreground">→</span>
                            <span className="mono font-medium text-emerald-400">{formatPatchValue(k, v)}</span>
                          </div>
                          <div className="flex shrink-0 items-center gap-1">
                            <button
                              type="button"
                              title="Chấp nhận trường này"
                              onClick={() => acceptPatch(k)}
                              className="rounded p-0.5 text-emerald-400 hover:bg-emerald-500/15"
                            >
                              <Check className="size-3.5" aria-hidden />
                            </button>
                            <button
                              type="button"
                              title="Bỏ trường này"
                              onClick={() => rejectPatch(k)}
                              className="rounded p-0.5 text-muted-foreground hover:bg-muted hover:text-foreground"
                            >
                              <X className="size-3.5" aria-hidden />
                            </button>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                  </CompactProposal>
                </div>
              ) : null}
              </div>
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  const m = copilotInput.trim();
                  if (!m || busy) return;
                  setCopilotInput("");
                  void ask(m);
                }}
                className="flex shrink-0 gap-2 border-t bg-card px-4 py-3"
              >
                <Input
                  value={copilotInput}
                  onChange={(e) => setCopilotInput(e.target.value)}
                  placeholder="Hỏi AI: vd. Nên chọn ACT hay SmolVLA?"
                  className="h-8 text-xs"
                />
                <Button kind="primary" type="submit" disabled={busy || !copilotInput.trim()}>
                  <Send className="size-3.5" aria-hidden />
                </Button>
              </form>
            </div>
          </div>
        </aside>
      ) : null}
    </>
  );
}
