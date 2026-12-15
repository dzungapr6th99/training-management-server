"use client";

import { LayoutGrid, Plus, Search, Sparkles } from "lucide-react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useRef, useState } from "react";
import { type DemoLimits, type Estimates, trainEstimate } from "@/lib/estimates";

import { HfImportDialog } from "@/components/hf-import/HfImportDialog";
import { Button, Notice, Tag } from "@/components/app";
import { useCopilot } from "@/components/CopilotProvider";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { RobotPicture } from "@/components/robot/RobotPicture";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog";
import { useUseDenied } from "@/lib/access";
import { api, errorMessage, type Schema } from "@/lib/api/client";
import {
  type CheckpointOption,
  type DatasetOption,
  HOLDOUT,
  holdoutCount,
  type RobotOption,
  validationFor,
} from "@/lib/trainOptions";
import { FLOW_TASK_LABEL, type FlowTask } from "@/lib/flow";
import { formatPatchValue } from "@/lib/drFilterPatch";
import { type GroupId, type Range } from "@/lib/shelfScope";
import { cn } from "@/lib/utils";

import { GatewayGenerateForm } from "./GatewayGenerateForm";
import { GatewayEstimate } from "./GatewayEstimate";
import { CheckpointPicker, type CreateKind, DatasetPicker, type TaskInfo } from "./GatewayPickers";
import { GatewayTaskForm } from "./GatewayTaskForm";
import { GrootWeightsUpload } from "./jobs/new/GrootWeightsUpload";
import { RobotUploadForm } from "./robots/new/RobotUploadForm";
import {
  defaultMode,
  NO_POLICY_CHOICE,
  PHASE_RUNNERS,
  type Policy,
  type PolicyChoice,
  PolicyConfigPanel,
  SUBSET_RUNNERS,
} from "./train/PolicyConfigPanel";
import {
  computePhasePresets,
  DEFAULT_FILTER,
  type DrFilter,
  DrFilterPanel,
  filterBody,
  type PhasePresetId,
  phaseTargets,
} from "./train/DrFilterPanel";

type TrainJobRequest = Schema<"TrainJobRequest"> & { steps: number; batch_size: number };

/** ACT bên trái (mặc định). Câu ngắn cho người mới; câu kỹ thuật hiện khi rê chuột. */
const MODELS = [
  { value: "act", label: "ACT", tagline: "Làm không cần nghĩ", note: "Huấn luyện từ đầu, nhanh hơn; không nhận câu lệnh" },
  {
    value: "smolvla",
    label: "SmolVLA",
    tagline: "Vừa làm vừa nghĩ",
    note: "Model ngôn ngữ–thị giác nhỏ, tinh chỉnh từ model nền; nhận câu lệnh",
  },
  {
    value: "turbovla",
    label: "TurboVLA",
    tagline: "Nghĩ nhanh, train nhẹ",
    note: "Model ngôn ngữ–thị giác nhẹ (DINOv3 + BERT), học từ encoder nền; nhận câu lệnh, train nhanh hơn SmolVLA",
  },
] as const;

/**
 * Mức huấn luyện, như quy trình kiểm tra ở cổng vào: người mới chọn một mức có sẵn, người rành chọn "Tùy chỉnh" để tự
 * đặt số bước và batch. Số ghi thẳng trên thẻ để ai cũng thấy mức đó gửi gì lên backend.
 */
const PRESETS = [
  { id: "quick", label: "Thử nhanh", steps: 2000, batch: 8, desc: "Xem dữ liệu và cấu hình chạy được; model chưa dùng được" },
  { id: "standard", label: "Tiêu chuẩn", steps: 20000, batch: 8, desc: "Đủ để kiểm trong sim; dùng khi không chắc chọn gì" },
] as const;
type PresetId = (typeof PRESETS)[number]["id"] | "custom";

/**
 * Form huấn luyện của cổng vào (nhánh "Huấn luyện một model"): tách khỏi form ở lab (`jobs/new/TrainJobForm`) để
 * cổng vào thêm bước / chữ riêng mà không đổi form của lab. Lựa chọn dựng ở `lib/trainOptions.ts`.
 *
 * Thứ tự: robot → bắt đầu từ (model mới / train tiếp từ checkpoint) → dataset → model → mức huấn
 * luyện → tên run. Robot lọc dataset và checkpoint (không truyền `robots` thì không lọc). Train tiếp: chọn checkpoint trước, dataset không khớp số chiều của nó bị khóa kèm lý do; loại model theo
 * checkpoint. Giới hạn ô nhập theo backend cũ (`jobs.build_train`): tên run 3–60 ký tự chữ / số / _ / -, số bước và batch
 * ≥ 1; mức trần tùy máy chạy (STUDIO_TRAIN_MAX_STEPS / _BATCH, mặc định 200000 / 64) do backend kiểm và trả lý do khi
 * vượt; form hiện nguyên câu đó. Bắt buộc tick xác nhận dùng GPU trước khi gửi (HITL, constitution I).
 */
/** Trường patch của Copilot → phần form (để đánh dấu) + nhãn ngắn. */
const AI_SECTION: Record<string, [string, string]> = {
  robot_id: ["robot", "robot"],
  task_id: ["robot", "tác vụ"],
  init_model_id: ["start", "checkpoint"],
  model_type: ["model", ""],
  dataset_id: ["dataset", ""],
  filter_enabled: ["filter", "lọc"],
  filter_ranges: ["filter", ""],
  filter_demos: ["filter", "số demo"],
  filter_seed: ["filter", "seed"],
  filter_gap: ["filter", "vùng đệm"],
  phase_preset: ["filter", "lấy mẫu theo khâu"],
  phase_enabled: ["filter", "lấy mẫu theo khâu"],
  phase_squeeze: ["filter", "khâu kẹp"],
  phase_extract: ["filter", "khâu rút ra"],
  steps: ["preset", "số bước"],
  batch_size: ["preset", "batch"],
  run_name: ["run", ""],
};
const AI_ORDER = ["robot", "start", "model", "dataset", "filter", "preset", "run"];
const AI_TITLE: Record<string, string> = {
  robot: "Robot",
  start: "Bắt đầu từ",
  model: "Kiến trúc",
  dataset: "Dataset",
  filter: "Bộ lọc DR",
  preset: "Mức huấn luyện",
  run: "Tên run",
};

export function GatewayTrainForm({
  robots = [],
  datasets,
  checkpoints = [],
  initialRobot,
  initialInit,
  initialDataset,
  initialModelType,
  initialSteps,
  initialBatchSize,
  initialRunName,
  verdicts = {},
  tasks = {},
  demo = false,
  limits = null,
  estimates,
  canGenerate = true,
  inlineEstimate = false,
  split = false,
  appliedPatch = null,
  initialFilter,
  initialPhasePreset,
  lockContinue = false,
  acceptTrainProposal = false,
  onAskAi,
  aiBusy = false,
}: {
  robots?: RobotOption[];
  datasets: DatasetOption[];
  checkpoints?: CheckpointOption[];
  initialRobot?: string;
  initialInit?: string;
  /** Dataset chọn sẵn (gợi ý ở cổng vào); bị chặn hoặc không có thì như mặc định. */
  initialDataset?: string;
  /** Loại model chọn sẵn (từ ô mô tả: `?type=`); train tiếp thì theo checkpoint. */
  initialModelType?: string;
  /** Số bước chọn sẵn (từ ô mô tả: `?steps=`): khớp mức có sẵn thì chọn mức đó, không thì "Tùy chỉnh". */
  initialSteps?: number;
  initialBatchSize?: number;
  initialRunName?: string;
  /** Kết luận lần kiểm gần nhất theo checkpoint, hiện trong bộ chọn checkpoint. */
  verdicts?: Record<string, string>;
  /** Tên / mô tả tác vụ theo id (registry): chọn dataset theo tác vụ. */
  tasks?: Record<string, TaskInfo>;
  /** Bản demo: thêm tác vụ, sinh / tải dataset làm mờ. */
  demo?: boolean;
  /** Bản demo: chỉ mức nhẹ (tới `maxTrainSteps` bước, batch `maxTrainBatch`), mỗi job GPU tối đa `gpuMinutes` phút. */
  limits?: DemoLimits;
  /** Số đo các lần chạy trước, cho ô ước lượng. */
  estimates?: Estimates;
  /** Máy này sinh dataset được (Isaac + môi trường train, `GET /api/device`). */
  canGenerate?: boolean;
  /** Hiển thị ô ước lượng GPU gắn ở góc trên trái form (dùng trong modal copilot thay vì portal ra ngoài). */
  inlineEstimate?: boolean;
  /** Bố cục hai cột của modal Model (phương án B): lựa chọn bên trái, cột phải dính gồm tóm tắt, tên run, runner, nút gửi. */
  split?: boolean;
  /** Patch được user bấm Accept từ AI Copilot: chỉ cập nhật đúng các trường vừa duyệt, giữ nguyên lựa chọn tay khác. */
  appliedPatch?: { version: number; patch: Record<string, unknown> } | null;
  /** Bộ lọc DR điền sẵn (bước Cải thiện → `?ranges=`): bật lọc với khoảng này. */
  initialFilter?: Partial<Record<GroupId, Range>>;
  /** Preset lấy mẫu theo khâu điền sẵn (từ gợi ý cải thiện E01/Dev: `?phase=`). */
  initialPhasePreset?: PhasePresetId;
  /** Khóa robot, bắt đầu từ, checkpoint, model, tác vụ và dataset khi mở từ "Huấn luyện tiếp từ đây". */
  lockContinue?: boolean;
  acceptTrainProposal?: boolean;
  /** Gửi prompt sang AI Copilot bên phải (khi mở trong modal Copilot). */
  onAskAi?: (prompt: string) => void;
  /** AI Copilot đang xử lý. */
  aiBusy?: boolean;
}) {
  const router = useRouter();
  const { agent } = useCopilot();
  const incomingTrainProposal = acceptTrainProposal ? agent.trainProposal : null;
  const effectiveAppliedPatch = incomingTrainProposal ?? appliedPatch ?? agent.appliedPatch;
  const effectiveAskAi = onAskAi ?? ((prompt: string) => void agent.ask(prompt, "train"));
  const effectiveAiBusy = aiBusy || agent.busy;
  // Hộp thoại thêm tác vụ / sinh / tải dataset mở từ bộ chọn dataset; tác vụ vừa thêm mở sẵn trong bộ chọn.
  const [create, setCreate] = useState<{ kind: CreateKind; task?: string } | null>(null);
  const [focusTask, setFocusTask] = useState<string | undefined>(undefined);
  const [genJob, setGenJob] = useState<number | null>(null);
  // Tác vụ cho form tải dataset: tác vụ còn dùng của registry, cộng tác vụ vừa thêm (chưa có trong props tới khi tải lại).
  const uploadTasks = (extra?: string) => {
    const list = Object.entries(tasks)
      .filter(([, t]) => t.status !== "deprecated")
      .map(([id, t]) => ({ id, name: t.name, robot: t.robot_id ?? "—" }));
    return extra && !list.some((t) => t.id === extra) ? [...list, { id: extra, name: extra, robot }] : list;
  };
  const start = checkpoints.find((c) => c.id === initialInit);
  const fits = (d: DatasetOption | undefined, c: CheckpointOption | undefined) =>
    !d ||
    !c ||
    ((!d.state_dim || !c.state_dim || d.state_dim === c.state_dim) &&
      (!d.action_dim || !c.action_dim || d.action_dim === c.action_dim));
  // Robot đầu tiên: theo checkpoint / dataset được gợi ý, không thì robot có nhiều dataset dùng được nhất.
  const trainable = (r: string) => datasets.filter((d) => d.robot === r && !d.blocked && d.split !== "validation").length;
  const [robot, setRobot] = useState<string>(
    () =>
      [initialRobot, start?.robot_id, datasets.find((d) => d.id === initialDataset)?.robot].find(
        (r) => r && (!robots.length || robots.some((x) => x.id === r)),
      ) ??
      [...robots].sort((a, b) => trainable(b.id) - trainable(a.id))[0]?.id ??
      datasets.find((d) => !d.blocked)?.robot ??
      "",
  );
  // Cổng vào không bao giờ đưa bộ validation ra để train (ADR-015 chỉ cảnh báo ở form của lab, cho người rành cố ý làm).
  const onRobot = (r: string) => (d: DatasetOption) => d.split !== "validation" && (!robots.length || d.robot === r);
  const usable = (c?: CheckpointOption, r = robot) => datasets.filter((d) => onRobot(r)(d) && !d.blocked && fits(d, c));
  const pickDataset = (c?: CheckpointOption, wanted?: string | null, r = robot) =>
    usable(c, r).find((d) => d.id === wanted)?.id ??
    usable(c, r).find((d) => d.id === c?.dataset_id)?.id ??
    usable(c, r)[0]?.id ??
    "";
  const [deckOpen, setDeckOpen] = useState(false);
  const [uploadOpen, setUploadOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [added, setAdded] = useState<string | null>(null);
  // Bộ thẻ: robot đang chọn trước, rồi robot có dataset, rồi còn lại. Ô tìm lọc theo tên / mã / loại.
  const deck = [...robots].sort(
    (a, b) =>
      Number(b.id === robot) - Number(a.id === robot) || Number(trainable(b.id) > 0) - Number(trainable(a.id) > 0),
  );
  const q = query.trim().toLowerCase();
  const found = deck.filter((r) => !q || `${r.name} ${r.id} ${r.kind ?? ""}`.toLowerCase().includes(q));
  const robotValidations = datasets.filter(
    (d) => d.split === "validation" && !d.blocked && (!robots.length || d.robot === robot),
  );
  const robotCheckpoints = checkpoints.filter((c) => !robots.length || c.robot_id === robot);

  const light = (p: { steps: number; batch: number }) =>
    !limits || (p.steps <= limits.maxTrainSteps && p.batch <= limits.maxTrainBatch);
  const startPreset = limits ? (PRESETS.filter(light).at(-1) ?? PRESETS[0]) : PRESETS[1];
  const startSteps =
    initialSteps && initialSteps > 0 && light({ steps: initialSteps, batch: startPreset.batch }) ? initialSteps : undefined;
  const [form, setForm] = useState<TrainJobRequest>({
    dataset_id: pickDataset(start, initialDataset),
    model_type: start?.model_type ?? (initialModelType === "smolvla" || initialModelType === "turbovla" ? initialModelType : "act"),
    steps: startSteps ?? startPreset.steps,
    batch_size: initialBatchSize && initialBatchSize > 0 ? initialBatchSize : startPreset.batch,
    run_name: initialRunName ?? "",
    target: "runner",
    init_model_id: start?.id ?? null,
  });
  const [preset, setPreset] = useState<PresetId>(
    !startSteps ? startPreset.id : (PRESETS.find((p) => p.steps === startSteps)?.id ?? "custom"),
  );
  const [confirmed, setConfirmed] = useState(false);
  const [validationId, setValidationId] = useState<string>("auto");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  // spec 008: bộ lọc DR (dataset lưu DR từng episode) + mức Tùy chỉnh có learning rate, lưu checkpoint mỗi N bước
  const [drFilter, setDrFilter] = useState<DrFilter>(() => ({
    ...DEFAULT_FILTER,
    ...(initialFilter ? { enabled: true, ranges: { ...DEFAULT_FILTER.ranges, ...initialFilter } } : {}),
    ...(initialPhasePreset && initialPhasePreset !== "natural"
      ? { phase: computePhasePresets(null, null, null)[initialPhasePreset] }
      : {}),
  }));
  const [drPreview, setDrPreview] = useState<Schema<"FilterPreview"> | null>(null);
  const [lr, setLr] = useState("");
  // Phần form vừa được Copilot đổi (sau khi người dùng Accept): đánh dấu để người dùng thấy, tự cuộn tới phần đầu tiên
  const [aiChanged, setAiChanged] = useState<Record<string, string[]>>({});
  const aiRefs = useRef<Record<string, HTMLElement | null>>({});
  const aiMark = (k: string) =>
    aiChanged[k] ? "rounded-lg ring-2 ring-primary/60 ring-offset-4 ring-offset-background transition-shadow" : "";
  const aiBadge = (k: string) =>
    aiChanged[k] ? (
      <span className="ml-2 rounded-full bg-primary/10 px-2 py-0.5 text-[11px] font-medium text-primary">
        Copilot vừa đổi: {aiChanged[k].join(", ")}
      </span>
    ) : null;
  const [saveFreq, setSaveFreq] = useState("");
  const target = "runner" as const;
  const [runnerList, setRunnerList] = useState<Array<{ id: string; name: string; status: string; visibility: string }>>([]);
  const [selectedRunnerId, setSelectedRunnerId] = useState<string>("");
  const [runnersLoaded, setRunnersLoaded] = useState(false);

  useEffect(() => {
    let alive = true;
    fetch("/api/runners", { cache: "no-store", credentials: "include" })
      .then((r) => (r.ok ? r.json() : []))
      .then((list: Array<{ id: string; name: string; status: string; visibility: string }>) => {
        if (!alive || !Array.isArray(list)) return;
        setRunnerList(list);
        setRunnersLoaded(true);
      })
      .catch(() => {
        if (alive) setRunnersLoaded(true);
      });
    return () => {
      alive = false;
    };
  }, []);
  const idleRunners = runnersLoaded ? runnerList.filter((x) => x.status === "online").length : null;
  // Cấu hình policy (`GET /api/train-configs`): model ngoài ACT / SmolVLA / TurboVLA luôn train qua preset của nó; ba model
  // đó chỉ đi đường preset khi người dùng đổi gì trong "Cấu hình policy" (không đổi thì gửi như trước).
  const [policies, setPolicies] = useState<Policy[]>([]);
  const [policyError, setPolicyError] = useState<string | null>(null);
  const [grootWeights, setGrootWeights] = useState<Record<"groot" | "cosmos", boolean> | null>(null);
  const [policyChoice, setPolicyChoice] = useState<PolicyChoice>(NO_POLICY_CHOICE);
  const [policyEdited, setPolicyEdited] = useState(false);
  const [cliPreview, setCliPreview] = useState<{ key: string; cmd: string; warnings: string[] } | null>(null);
  const denied = useUseDenied("dataset", [form.dataset_id]);
  const chosenTrain = datasets.find((d) => d.id === form.dataset_id);
  const pairedValidation = chosenTrain ? validationFor(chosenTrain, robotValidations) : null;
  const compatibleValidations = robotValidations.filter(
    (v) =>
      (!chosenTrain?.state_dim || !v.state_dim || v.state_dim === chosenTrain.state_dim) &&
      (!chosenTrain?.action_dim || !v.action_dim || v.action_dim === chosenTrain.action_dim),
  );
  const selectedValidation =
    validationId === "auto"
      ? pairedValidation
      : (compatibleValidations.find((v) => v.id === validationId) ?? null);
  const parent = checkpoints.find((c) => c.id === form.init_model_id);

  useEffect(() => {
    let active = true;
    api
      .GET("/api/train-configs")
      .then(({ data, error: err }) => {
        if (!active) return;
        if (err || !data) {
          setPolicyError(errorMessage(err, "Không tải được cấu hình policy"));
          return;
        }
        const result = data as { configs?: Policy[]; groot_weights?: Record<"groot" | "cosmos", boolean> };
        setPolicies(result.configs ?? []);
        setGrootWeights(result.groot_weights ?? null);
      })
      .catch(() => {
        if (active) setPolicyError("Không tải được cấu hình policy");
      });
    return () => {
      active = false;
    };
  }, []);

  const policy = policies.find((p) => p.id === form.model_type);
  const builtin = MODELS.some((m) => m.value === form.model_type);
  const otherModels = policies.filter((p) => !MODELS.some((m) => m.value === p.id));
  const runner = policy?.runner ?? "lerobot";
  const subsetOk = SUBSET_RUNNERS.has(runner); // lọc DR / giữ lại validation
  const phaseOk = PHASE_RUNNERS.has(runner); // lấy mẫu theo khâu
  const groot = form.model_type === "groot";
  // Đường preset: model ngoài ba model quen, hoặc người dùng đã đổi cấu hình policy
  const usePolicy = Boolean(policy) && (!builtin || policyEdited);
  const policyFields = usePolicy
    ? { mode_id: policyChoice.mode_id ?? defaultMode(policy)?.id ?? null, modules: policyChoice.modules, params: policyChoice.params }
    : {};

  // Đổi loại model (tay, theo checkpoint hay theo Copilot): cấu hình policy cũ không còn đúng
  useEffect(() => {
    setPolicyChoice(NO_POLICY_CHOICE);
    setPolicyEdited(false);
  }, [form.model_type]);

  function chooseModel(id: string) {
    set("model_type", id);
    const p = policies.find((x) => x.id === id);
    if (!p || MODELS.some((m) => m.value === id)) return;
    // Model ngoài ba model quen: số bước / batch theo preset khuyến nghị của nó
    const d = defaultMode(p)?.defaults ?? {};
    if (typeof d.steps === "number" || typeof d.batch_size === "number") {
      setForm((f) => ({
        ...f,
        steps: typeof d.steps === "number" ? d.steps : f.steps,
        batch_size: typeof d.batch_size === "number" ? d.batch_size : f.batch_size,
      }));
      setPreset("custom");
    }
  }

  async function showCli() {
    const key = JSON.stringify([form, policyFields, target]);
    setBusy(true);
    setError(null);
    try {
      const { data, error: err } = await api.POST("/api/jobs/train/preview", {
        body: {
          dataset_id: form.dataset_id,
          model_type: form.model_type,
          steps: form.steps,
          batch_size: form.batch_size,
          run_name: form.run_name || "preview_run",
          init_model_id: form.init_model_id ?? null,
          target,
          ...policyFields,
        },
      });
      if (err || !data) setError(errorMessage(err, "Không tạo được lệnh huấn luyện"));
      else {
        const d = data as { cmd_str: string; warnings?: string[] };
        setCliPreview({ key, cmd: d.cmd_str, warnings: d.warnings ?? [] });
      }
    } catch {
      setError("Mất kết nối tới backend");
    } finally {
      setBusy(false);
    }
  }

  async function prepareGrootDataset() {
    setBusy(true);
    setError(null);
    try {
      const result = await api.POST("/api/jobs/prepare-groot", { body: { dataset_id: form.dataset_id } });
      const job = result.data as { id?: number } | undefined;
      if (result.response.ok && job?.id) router.push(`/jobs/${job.id}`);
      else setError(errorMessage(result.error, "Không tạo được job chuyển đổi dataset GR00T"));
    } catch {
      setError("Mất kết nối tới backend");
    } finally {
      setBusy(false);
    }
  }

  function set<K extends keyof TrainJobRequest>(key: K, value: TrainJobRequest[K]) {
    setForm((f) => ({ ...f, [key]: value }));
  }

  function chooseRobot(r: string) {
    setRobot(r);
    // Đổi robot: checkpoint đang train tiếp thuộc robot khác thì quay về model mới; dataset chọn lại trong robot mới.
    setForm((f) => {
      const keep = checkpoints.find((c) => c.id === f.init_model_id && c.robot_id === r);
      return { ...f, init_model_id: keep?.id ?? null, dataset_id: pickDataset(keep, f.dataset_id, r) };
    });
  }

  function startFrom(c: CheckpointOption | null) {
    setForm((f) =>
      c
        ? { ...f, init_model_id: c.id, model_type: c.model_type, dataset_id: pickDataset(c, f.dataset_id) }
        : { ...f, init_model_id: null },
    );
  }

  function choosePreset(id: PresetId) {
    setPreset(id);
    const p = PRESETS.find((x) => x.id === id);
    if (p) setForm((f) => ({ ...f, steps: p.steps, batch_size: p.batch }));
  }

  const lastPatchVersion = useRef(0);
  useEffect(() => {
    if (!effectiveAppliedPatch || effectiveAppliedPatch.version === lastPatchVersion.current) return;
    lastPatchVersion.current = effectiveAppliedPatch.version;
    const p = effectiveAppliedPatch.patch;
    if (incomingTrainProposal) {
      agent.clearTrainProposal(incomingTrainProposal.version);
      setConfirmed(false);
      const checkpoint = checkpoints.find((c) => c.id === p.init_model_id);
      const dataset = datasets.find((d) => d.id === p.dataset_id);
      const isNewDesign = p.train_design_new === true && p.init_model_id === null;
      if (!dataset || dataset.blocked || dataset.split === "validation" ||
          (isNewDesign && (dataset.robot !== p.robot_id || dataset.task_id !== p.task_id)) ||
          (!isNewDesign && (!checkpoint || dataset.robot !== checkpoint.robot_id || !fits(dataset, checkpoint)))) {
        setError("Checkpoint hoặc dataset trong đề xuất đã thay đổi. Hãy kiểm tra lại trước khi huấn luyện.");
        return;
      }
      setError(null);
    }
    const changed: Record<string, string[]> = {};
    for (const [k, v] of Object.entries(p)) {
      if (k === "dataset_id" && !datasets.some((d) => d.id === v)) continue;
      const sec = AI_SECTION[k];
      if (sec) (changed[sec[0]] ??= []).push([sec[1], formatPatchValue(k, v)].filter(Boolean).join(" "));
    }
    setAiChanged(changed);
    const first = AI_ORDER.find((k) => changed[k]);
    if (first) setTimeout(() => aiRefs.current[first]?.scrollIntoView({ behavior: "smooth", block: "center" }), 350);
    const targetRobot =
      typeof p.robot_id === "string"
        ? p.robot_id
        : typeof p.task_id === "string"
          ? (tasks[p.task_id]?.robot_id ?? undefined)
          : undefined;
    if (targetRobot && (!robots.length || robots.some((x) => x.id === targetRobot))) {
      chooseRobot(targetRobot);
    }
    if (typeof p.init_model_id === "string") {
      const ck = checkpoints.find((c) => c.id === p.init_model_id);
      if (ck) {
        if (ck.robot_id && !targetRobot) chooseRobot(ck.robot_id);
        startFrom(ck);
      }
    } else if (p.train_design_new === true && p.init_model_id === null) {
      startFrom(null);
    }
    if (typeof p.dataset_id === "string") {
      const ds = datasets.find((d) => d.id === p.dataset_id && !d.blocked && d.split !== "validation");
      if (ds) {
        if (ds.robot && !targetRobot) setRobot(ds.robot);
        set("dataset_id", ds.id);
        // mở bộ chọn dataset ở đúng tác vụ của dataset vừa chọn, để người dùng thấy thẻ đã chọn
        if (ds.task_id) setFocusTask(ds.task_id);
      }
    }
    if (p.model_type === "act" || p.model_type === "smolvla" || p.model_type === "turbovla") {
      set("model_type", p.model_type);
    }
    if (typeof p.steps === "number" && p.steps > 0) {
      set("steps", p.steps);
      setPreset(PRESETS.find((x) => x.steps === p.steps)?.id ?? "custom");
    }
    if (typeof p.batch_size === "number" && p.batch_size > 0) {
      set("batch_size", p.batch_size);
    }
    if (typeof p.run_name === "string") {
      set("run_name", p.run_name);
    }
    if ("lr" in p) {
      setLr(typeof p.lr === "number" ? String(p.lr) : "");
      if (typeof p.lr === "number") setPreset("custom");
    }
    if ("save_freq" in p) {
      setSaveFreq(typeof p.save_freq === "number" ? String(p.save_freq) : "");
      if (typeof p.save_freq === "number") setPreset("custom");
    }
    // spec 008 + 009: bộ lọc episode theo DR & lấy mẫu theo khâu do Copilot đề xuất (người dùng đã bấm Accept)
    if (
      "filter_enabled" in p ||
      "filter_ranges" in p ||
      "filter_demos" in p ||
      "filter_seed" in p ||
      "filter_gap" in p ||
      "phase_preset" in p ||
      "phase_enabled" in p ||
      "phase_squeeze" in p ||
      "phase_extract" in p
    ) {
      setDrFilter((f) => {
        const ranges = { ...f.ranges };
        const groupGaps = p.filter_gap && typeof p.filter_gap === "object" ? Object.values(p.filter_gap) : [];
        const commonGap = groupGaps[0];
        if (p.filter_ranges && typeof p.filter_ranges === "object") {
          for (const [g, v] of Object.entries(p.filter_ranges as Record<string, unknown>)) {
            if (g in ranges && Array.isArray(v) && v.length === 2) ranges[g as GroupId] = { lo: Number(v[0]), hi: Number(v[1]) };
          }
        }
        let nextPhase = f.phase;
        const presetId = typeof p.phase_preset === "string" ? (p.phase_preset as PhasePresetId) : null;
        if (presetId && ["natural", "sqrt", "equal", "squeeze", "both"].includes(presetId)) {
          const phProfile = (drPreview?.phases as { profile?: { phase: string; frame_share?: number | null }[] } | null | undefined)
            ?.profile;
          const shareOf = (k: string) => phProfile?.find((r) => r.phase === k)?.frame_share ?? null;
          nextPhase = computePhasePresets(shareOf("reach"), shareOf("squeeze"), shareOf("extract"))[presetId];
        } else if ("phase_enabled" in p || "phase_squeeze" in p || "phase_extract" in p) {
          nextPhase = {
            enabled: typeof p.phase_enabled === "boolean" ? p.phase_enabled : true,
            squeeze: typeof p.phase_squeeze === "number" ? p.phase_squeeze : f.phase.squeeze,
            extract: p.phase_extract === null ? null : typeof p.phase_extract === "number" ? p.phase_extract : f.phase.extract,
            preset: null,
          };
        }
        return {
          ...f,
          enabled: typeof p.filter_enabled === "boolean" ? p.filter_enabled : p.filter_ranges ? true : f.enabled,
          ranges,
          demos: p.filter_demos === null ? null : typeof p.filter_demos === "number" ? p.filter_demos : f.demos,
          seed: typeof p.filter_seed === "number" ? p.filter_seed : f.seed,
          gap: typeof p.filter_gap === "number" ? p.filter_gap
            : typeof commonGap === "number" && groupGaps.every((gap) => gap === commonGap) ? commonGap
            : f.gap,
          phase: nextPhase,
        };
      });
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [effectiveAppliedPatch]);

  async function submit(event: React.FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError(null);
    const filtering = subsetOk && drFilter.enabled && !!drPreview?.has_dr;
    // Bộ validation đi cùng chỉ chấm được checkpoint LeRobot (job `validate`); model khác giữ lại một phần episode thay.
    const validation = runner === "lerobot" ? selectedValidation : null;
    const body = {
      ...form,
      ...policyFields,
      target,
      ...(selectedRunnerId ? { runner_id: selectedRunnerId } : {}),
      validation_dataset_id: validation?.id ?? null,
      // Không có bộ đi cùng: giữ lại một phần episode được train làm validation cho val loss (backend chọn, rải đều). Lọc DR
      // thì giữ lại trong các episode khớp bộ lọc; số đó do preview của backend tính (`val_episodes`). Runner không nhận
      // danh sách episode (OpenPI, Xiaomi) thì train cả dataset, không giữ lại.
      validation_holdout:
        subsetOk && !validation && (filtering ? (drPreview?.val_episodes ?? 0) > 0 : holdoutCount(chosenTrain?.episodes) > 0)
          ? HOLDOUT
          : null,
    };
    const custom = preset === "custom"; // learning rate / lưu checkpoint chỉ đặt ở mức Tùy chỉnh
    const phased = phaseOk && !!phaseTargets(drFilter) && !!drPreview?.phases; // spec 009: lấy mẫu theo khâu
    const extra = filtering || phased || (custom && (lr || saveFreq));
    const { data, error: err } = await (extra
      ? api.POST("/api/shelf-local/jobs/train", {
          body: {
            ...body,
            lr: custom && lr ? Number(lr) : null,
            save_freq: custom && saveFreq ? Number(saveFreq) : null,
            filter: filtering || phased ? filterBody(drFilter, filtering) : null,
          },
        })
      : // Bộ validation đi cùng bộ huấn luyện: không dùng để train; train xong backend chấm checkpoint trên nó (job `validate`).
        api.POST("/api/jobs/train", { body })
    ).catch(() => ({ data: undefined, error: { detail: "Mất kết nối tới backend" } }));
    setBusy(false);
    if (err || !data) {
      setError(errorMessage(err, "Backend không nhận job"));
      return;
    }
    router.push(`/jobs/${data.id}`);
  }

  const card = (on: boolean) =>
    cn(
      "flex cursor-pointer gap-3 rounded-lg border p-3 text-sm transition-colors hover:bg-muted/50",
      on && "border-primary bg-primary/5",
    );

  const estimate = (
    <GatewayEstimate
      inline={inlineEstimate || split}
      lines={trainEstimate(estimates, parent?.robot_id ?? chosenTrain?.robot ?? robot, form.model_type, form.steps)}
      limitMinutes={limits?.gpuMinutes}
    />
  );
  const archName = MODELS.find((m) => m.value === form.model_type)?.label ?? otherModels.find((p) => p.id === form.model_type)?.name ?? form.model_type;
  const robotName = robots.find((r) => r.id === (parent?.robot_id ?? robot))?.name ?? (parent?.robot_id ?? robot) ?? "—";

  return (
    <form
      className={split ? "grid grid-cols-[minmax(0,1fr)] gap-6 @3xl:grid-cols-[minmax(0,1fr)_18rem]" : "grid grid-cols-[minmax(0,1fr)] gap-5"}
      onSubmit={submit}
    >
      {split ? null : estimate}
      <div className={split ? "grid min-w-0 content-start gap-5" : "contents"}>
      {Object.keys(aiChanged).length ? (
        <div className="flex flex-wrap items-start justify-between gap-2 rounded-lg border border-primary/40 bg-primary/5 p-3 text-sm">
          <div className="min-w-0">
            <div className="font-medium">Copilot vừa cập nhật form</div>
            <div className="text-xs text-muted-foreground">
              {AI_ORDER.filter((k) => aiChanged[k])
                .map((k) => `${AI_TITLE[k]}: ${aiChanged[k].join(", ")}`)
                .join(" · ")}
            </div>
            <div className="text-xs text-muted-foreground">Các phần đã đổi có viền xanh; kiểm tra lại trước khi đưa vào hàng chờ.</div>
          </div>
          <div className="flex shrink-0 gap-2">
            <Button
              type="button"
              onClick={() => {
                const first = AI_ORDER.find((k) => aiChanged[k]);
                if (first) aiRefs.current[first]?.scrollIntoView({ behavior: "smooth", block: "center" });
              }}
            >
              Xem
            </Button>
            <Button type="button" onClick={() => setAiChanged({})}>
              Ẩn
            </Button>
          </div>
        </div>
      ) : null}
      {robots.length ? (
        <fieldset
          ref={(el) => {
            aiRefs.current.robot = el;
          }}
          disabled={lockContinue}
          className={cn("grid gap-1.5", aiMark("robot"), lockContinue && "opacity-75")}
        >
          <legend className="mb-1.5 text-sm font-medium">
            Robot{aiBadge("robot")}
            {lockContinue ? <span className="ml-2 text-xs font-normal text-muted-foreground">(cố định)</span> : null}
          </legend>
          {/* Một hàng, theo bề rộng: 2 / 3 / 4 robot, rồi "Xem tất cả" (luôn hiện: mở cả bộ, có ô tìm và thẻ "+" tải
              thiết kế robot của bạn). */}
          {/* Số cột theo bề rộng của chính hàng thẻ (container query), không theo màn: trong modal hẹp (Copilot mở)
              hàng thẻ theo màn hình rộng sẽ tràn. */}
          <div className="@container relative">
            {lockContinue ? (
              <div
                aria-hidden
                className="absolute inset-0 z-10 flex cursor-not-allowed items-center justify-center rounded-xl bg-background/50 backdrop-blur-[1px]"
              >
                <span className="rounded-full border bg-background/95 px-3 py-1 text-xs font-medium shadow-xs">
                  Đang train tiếp một checkpoint
                </span>
              </div>
            ) : null}
            <div className={cn("grid grid-cols-3 gap-2 @lg:grid-cols-4 @2xl:grid-cols-5", lockContinue && "pointer-events-none select-none")}>
              {deck.map((r, i) => (
                <div key={r.id} className={i >= 4 ? "hidden" : i === 3 ? "hidden @2xl:block" : i === 2 ? "hidden @lg:block" : undefined}>
                  <RobotCard r={r} n={trainable(r.id)} on={robot === r.id} onPick={(id) => { if (!lockContinue) chooseRobot(id); }} />
                </div>
              ))}
              {!lockContinue ? (
                <button
                  type="button"
                  onClick={() => setDeckOpen(true)}
                  className="flex min-h-32 flex-col items-center justify-center gap-1 rounded-xl border bg-muted/30 p-2 text-center text-sm transition-colors hover:bg-muted/60"
                >
                  <LayoutGrid className="size-6 text-muted-foreground" aria-hidden />
                  <span className="font-medium">Xem tất cả</span>
                  <span className="text-xs text-muted-foreground">{deck.length} robot</span>
                </button>
              ) : null}
            </div>
          </div>
          {added ? (
            <Notice tone="info">
              Đã thêm robot <span className="mono">{added}</span>. Robot mới chưa có dataset: tạo dataset cho robot này ở{" "}
              <Link href="/datasets">Bộ dữ liệu</Link> trước khi train.
            </Notice>
          ) : null}
        </fieldset>
      ) : (
        <Notice tone="warn">Chưa tải được danh sách robot từ backend (kiểm tra BACKEND_URL).</Notice>
      )}

      <Dialog open={deckOpen} onOpenChange={setDeckOpen}>
        <DialogContent>
          <div className="grid gap-3">
            <div className="grid gap-1">
              <DialogTitle>Chọn robot</DialogTitle>
              <DialogDescription>Robot chưa có dataset hiện để xem, chưa chọn được.</DialogDescription>
            </div>
            <div className="relative">
              <Search className="pointer-events-none absolute top-1/2 left-3 size-4 -translate-y-1/2 text-muted-foreground" />
              <Input
                autoFocus
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Tìm theo tên, mã hoặc loại robot…"
                aria-label="Tìm robot"
                className="pl-9"
              />
            </div>
          </div>
          <div className="-mx-1 overflow-y-auto px-1 pb-1">
            <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 md:grid-cols-4">
              {!q ? (
                <AddRobotCard
                  onClick={() => {
                    setDeckOpen(false);
                    setUploadOpen(true);
                  }}
                />
              ) : null}
              {found.map((r) => (
                <RobotCard
                  key={r.id}
                  r={r}
                  n={trainable(r.id)}
                  on={robot === r.id}
                  onPick={(id) => {
                    chooseRobot(id);
                    setDeckOpen(false);
                  }}
                />
              ))}
            </div>
            {found.length === 0 ? (
              <p className="py-6 text-center text-muted-foreground">Không có robot nào khớp “{query.trim()}”.</p>
            ) : null}
          </div>
        </DialogContent>
      </Dialog>

      {/* Dataset lên lab chỉ qua Hugging Face (không còn tải zip): nút "Nhập từ Hugging Face" của bộ chọn mở modal này. */}
      <HfImportDialog
        kind="dataset"
        hideTrigger
        open={create?.kind === "upload"}
        onOpenChange={(o) => (o ? null : setCreate(null))}
        tasks={uploadTasks(create?.task).map((t) => ({ id: t.id, name: t.name, robot_id: t.robot }))}
        initialLink={create?.task}
        onDone={(id) => {
          setFocusTask(create?.task);
          set("dataset_id", id);
        }}
      />
      <Dialog open={create !== null && create.kind !== "upload"} onOpenChange={(o) => (o ? null : setCreate(null))}>
        <DialogContent className="max-w-xl grid-rows-[auto_minmax(0,1fr)]">
          <div className="grid gap-1">
            <DialogTitle>
              {create?.kind === "task" ? "Thêm tác vụ" : "Sinh dataset"}
            </DialogTitle>
            <DialogDescription>
              {create?.kind === "task"
                ? "Tác vụ mới của robot đang chọn; sau đó sinh dataset, hoặc nhập dataset từ Hugging Face cho nó."
                : "Job sinh dataset vào hàng chờ chung; dataset hiện trong bộ chọn khi job xong."}
            </DialogDescription>
          </div>
          <div className="overflow-y-auto">
            {create?.kind === "task" ? (
              <GatewayTaskForm
                robots={robots.map((r) => ({ id: r.id, name: r.name }))}
                initialRobot={robot}
                onDone={(id, next) => {
                  router.refresh();
                  setFocusTask(id);
                  setCreate(next === "upload" ? { kind: "upload", task: id } : null);
                }}
              />
            ) : create?.kind === "generate" ? (
              <GatewayGenerateForm
                canGenerate={canGenerate}
                initialTask={create.task && create.task in FLOW_TASK_LABEL ? (create.task as FlowTask) : undefined}
                onSubmitted={(id) => {
                  setCreate(null);
                  setGenJob(id);
                }}
              />
            ) : null}
          </div>
        </DialogContent>
      </Dialog>

      <Dialog open={uploadOpen} onOpenChange={setUploadOpen}>
        <DialogContent className="max-w-xl grid-rows-[auto_minmax(0,1fr)]">
          <div className="grid gap-1">
            <DialogTitle>Tải thiết kế robot của bạn</DialogTitle>
            <DialogDescription>
              Robot mới hiện trong danh sách ngay; cần dataset của robot đó trước khi train được.
            </DialogDescription>
          </div>
          <div className="overflow-y-auto">
            <RobotUploadForm
              onDone={(id) => {
                setUploadOpen(false);
                setAdded(id);
                router.refresh();
              }}
            />
          </div>
        </DialogContent>
      </Dialog>

      <fieldset
        ref={(el) => {
          aiRefs.current.start = el;
        }}
        disabled={lockContinue}
        className={cn("grid gap-1.5", aiMark("start"), lockContinue && "opacity-75")}
      >
        <legend className="mb-1.5 text-sm font-medium">
          Bắt đầu từ{aiBadge("start")}
          {lockContinue ? <span className="ml-2 text-xs font-normal text-muted-foreground">(cố định)</span> : null}
        </legend>
        <div className={cn("grid gap-2 sm:grid-cols-2", lockContinue && "pointer-events-none")}>
          <label className={card(!form.init_model_id)} title={split ? "ACT học từ đầu, SmolVLA tinh chỉnh từ model nền, TurboVLA học từ encoder nền" : undefined}>
            <input
              type="radio"
              name="init"
              checked={!form.init_model_id}
              disabled={lockContinue}
              onChange={() => { if (!lockContinue) startFrom(null); }}
              className="mt-0.5 accent-primary"
            />
            <span className="grid gap-0.5">
              <span className="font-medium">Model mới</span>
              {split ? null : (
                <span className="text-xs text-muted-foreground">ACT học từ đầu, SmolVLA tinh chỉnh từ model nền, TurboVLA học từ encoder nền</span>
              )}
            </span>
          </label>
          <label
            className={cn(card(Boolean(form.init_model_id)), robotCheckpoints.length === 0 && "cursor-not-allowed opacity-60")}
          >
            <input
              type="radio"
              name="init"
              checked={Boolean(form.init_model_id)}
              disabled={lockContinue || robotCheckpoints.length === 0}
              onChange={() => { if (!lockContinue) startFrom(robotCheckpoints.find((c) => c.id === start?.id) ?? robotCheckpoints[0] ?? null); }}
              className="mt-0.5 accent-primary"
            />
            <span className="grid gap-0.5">
              <span className="font-medium">Train tiếp từ một checkpoint</span>
              <span className="text-xs text-muted-foreground">
                {robotCheckpoints.length === 0
                  ? "Robot này chưa có checkpoint nào"
                  : "Nối vào cùng model; kiến trúc theo checkpoint"}
              </span>
            </span>
          </label>
        </div>
        {form.init_model_id ? (
          <div className="grid gap-1">
            <CheckpointPicker
              checkpoints={robotCheckpoints}
              value={form.init_model_id}
              onChange={(c) => { if (!lockContinue) startFrom(c); }}
              verdicts={verdicts}
              locked={lockContinue}
            />
            <span className="muted text-xs">
              Run mới nối tiếp từ checkpoint này; chỉ chọn được dataset cùng kiểu robot với nó.
            </span>
          </div>
        ) : null}
      </fieldset>

      <fieldset
        ref={(el) => {
          aiRefs.current.model = el;
        }}
        className={cn("grid gap-1.5", aiMark("model"))}
        disabled={Boolean(form.init_model_id)}
      >
        <legend className="mb-1.5 text-sm font-medium">
          Kiến trúc{form.init_model_id ? <span className="font-normal text-muted-foreground"> · theo checkpoint</span> : null}
          {aiBadge("model")}
        </legend>
        <div className="grid gap-2 sm:grid-cols-3">
          {MODELS.map((m) => {
            const on = form.model_type === m.value;
            return (
              <label key={m.value} className={card(on)} title={m.note}>
                <input
                  type="radio"
                  name="model_type"
                  value={m.value}
                  checked={on}
                  onChange={() => chooseModel(m.value)}
                  className="mt-0.5 accent-primary"
                />
                <span className="grid gap-0.5">
                  <span className="font-medium">{m.label}</span>
                  <span className="text-xs text-muted-foreground">{m.tagline}</span>
                </span>
              </label>
            );
          })}
        </div>
        {otherModels.length ? (
          <details className="group" open={!builtin}>
            <summary className="cursor-pointer text-xs text-muted-foreground">
              Kiến trúc khác ({otherModels.map((p) => p.name.split(" (")[0]).join(", ")})
            </summary>
            <div className="mt-2 grid gap-2 sm:grid-cols-2">
              {otherModels.map((p) => {
                const on = form.model_type === p.id;
                return (
                  <label key={p.id} className={card(on)} title={p.description}>
                    <input
                      type="radio"
                      name="model_type"
                      value={p.id}
                      checked={on}
                      onChange={() => chooseModel(p.id)}
                      className="mt-0.5 accent-primary"
                    />
                    <span className="grid gap-0.5">
                      <span className="font-medium">{p.name}</span>
                      <span className="line-clamp-2 text-xs text-muted-foreground">{p.description}</span>
                    </span>
                  </label>
                );
              })}
            </div>
          </details>
        ) : null}
      </fieldset>

      {policyError ? <Notice tone="warn">{policyError}</Notice> : null}
      {policy && (!form.init_model_id || groot) ? (
        <details className="rounded-lg border p-3" open={!builtin || policyEdited}>
          <summary className="cursor-pointer text-sm font-medium">
            Cấu hình policy{builtin ? " (nâng cao)" : ""}
            <span className="ml-2 font-normal text-muted-foreground">
              {usePolicy
                ? `preset ${policy.modes.find((m) => m.id === policyFields.mode_id)?.name ?? "mặc định"}`
                : "theo mặc định của app"}
            </span>
          </summary>
          <div className="mt-3">
            <PolicyConfigPanel
              policy={policy}
              value={policyChoice}
              onChange={(next) => {
                setPolicyChoice(next);
                setPolicyEdited(true);
              }}
              onSmoke={(v) => {
                setForm((f) => ({
                  ...f,
                  steps: typeof v.steps === "number" ? v.steps : f.steps,
                  batch_size: typeof v.batch_size === "number" ? v.batch_size : f.batch_size,
                }));
                setPreset("custom");
              }}
            />
          </div>
        </details>
      ) : null}
      {groot ? (
        <div className="grid gap-2">
          {grootWeights &&
            (["groot", "cosmos"] as const)
              .filter((c) => !grootWeights[c] && (c === "cosmos" || !form.init_model_id))
              .map((c) => (
                <GrootWeightsUpload
                  key={c}
                  component={c}
                  onInstalled={() => setGrootWeights((w) => w && { ...w, [c]: true })}
                />
              ))}
          <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
            <Button type="button" onClick={prepareGrootDataset} disabled={busy || !form.dataset_id || !!denied}>
              Chuẩn bị dataset GR00T
            </Button>
            GR00T đọc dataset đã chuyển sang định dạng của nó; chạy một lần cho mỗi dataset trước khi train.
          </div>
        </div>
      ) : null}

      <div
        ref={(el) => {
          aiRefs.current.dataset = el;
        }}
        className={cn("grid gap-1.5", aiMark("dataset"))}
      >
        <Label>
          Tác vụ và dataset{aiBadge("dataset")}
        </Label>
        {genJob !== null ? (
          <Notice tone="info">
            Đã xếp job sinh dataset <Link href={`/jobs/${genJob}`}>#{genJob}</Link> vào hàng chờ; dataset hiện ở đây khi job
            xong.
          </Notice>
        ) : null}
        <DatasetPicker
          key={`${robot}|${focusTask ?? ""}`}
          initialTask={focusTask}
          onCreate={(kind, task) => setCreate({ kind, task })}
          robot={robot}
          demo={demo}
          modelType={form.model_type}
          datasets={datasets.filter((d) => onRobot(robot)(d) && fits(d, parent))}
          validations={robotValidations.filter((v) => fits(v, parent))}
          value={form.dataset_id}
          onChange={(id) => set("dataset_id", id)}
          validationValue={validationId}
          onValidationChange={setValidationId}
          disabledReason={(d) =>
            d.blocked
              ? `bị chặn: ${d.blocked}`
              : !fits(d, parent)
                ? `số chiều ${d.state_dim}/${d.action_dim}, checkpoint cần ${parent?.state_dim}/${parent?.action_dim}`
                : null
          }
          modelsOn={(id) => new Set(checkpoints.filter((c) => c.dataset_id === id).map((c) => c.run_id)).size}
          learnedByCheckpoint={parent ? (id) => Boolean(parent.dataset_id && parent.dataset_id === id) : undefined}
          tasks={tasks}
        />
        {parent && usable(parent).length === 0 ? (
          <span className="inline-error text-xs">
            Không có dataset nào cùng số chiều với {parent.id} ({parent.state_dim}/{parent.action_dim}).
          </span>
        ) : null}
        <div
          ref={(el) => {
            aiRefs.current.filter = el;
          }}
          className={cn("grid gap-1", aiMark("filter"))}
        >
          {aiChanged.filter ? <div className="text-xs">{aiBadge("filter")}</div> : null}
          {!subsetOk ? (
            <Notice>
              {policy?.name ?? form.model_type} train trên cả dataset: chưa lọc episode theo DR hay giữ lại một phần làm
              validation được.
            </Notice>
          ) : null}
          {subsetOk && !phaseOk && drFilter.phase.enabled ? (
            <Notice tone="warn">
              {policy?.name ?? form.model_type} chưa lấy mẫu theo khâu được: phần này bị bỏ qua khi gửi job.
            </Notice>
          ) : null}
          {subsetOk ? <DrFilterPanel
            datasetId={form.dataset_id}
            value={drFilter}
            onChange={setDrFilter}
            onPreview={setDrPreview}
            validation={{ dataset_id: selectedValidation?.id ?? null, holdout: selectedValidation ? null : HOLDOUT }}
            train={{
              model_type: form.model_type,
              init_model_id: form.init_model_id,
              steps: form.steps,
              batch_size: form.batch_size,
            }}
          /> : null}
        </div>
      </div>

      <fieldset
        ref={(el) => {
          aiRefs.current.preset = el;
        }}
        className={cn("grid gap-1.5", aiMark("preset"))}
      >
        <legend className="mb-1.5 text-sm font-medium">Mức huấn luyện{aiBadge("preset")}</legend>
        <div className="grid gap-2 sm:grid-cols-3">
          {[...PRESETS, { id: "custom" as const, label: "Tùy chỉnh", desc: "Tự đặt số bước, batch, learning rate, lưu checkpoint (cho người đã quen)" }].map(
            (p) => {
              const on = preset === p.id;
              const off = "steps" in p ? !light(p) : !!limits; // bản demo: chỉ mức nhẹ, không tùy chỉnh
              return (
                <label
                  key={p.id}
                  className={cn(card(on), off && "cursor-not-allowed opacity-50")}
                  title={off ? "Bản demo chỉ chạy mức nhẹ" : split ? p.desc : undefined}
                >
                  <input
                    type="radio"
                    name="preset"
                    checked={on}
                    disabled={off}
                    onChange={() => choosePreset(p.id)}
                    className="mt-0.5 accent-primary"
                  />
                  <span className="grid gap-0.5">
                    <span className="font-medium">{p.label}</span>
                    {"steps" in p ? (
                      <span className="text-xs tabular-nums">
                        {p.steps.toLocaleString("vi-VN")} bước · batch {p.batch}
                      </span>
                    ) : null}
                    {split && !off ? null : (
                      <span className="text-xs text-muted-foreground">{off ? "Bản demo chỉ chạy mức nhẹ" : p.desc}</span>
                    )}
                  </span>
                </label>
              );
            },
          )}
        </div>
        {preset === "custom" ? (
          <div className="mt-1 grid gap-4 sm:grid-cols-2">
            <div className="grid gap-1.5">
              <Label htmlFor="steps">Số bước</Label>
              <Input
                id="steps"
                type="number"
                min={1}
                value={form.steps}
                onChange={(e) => set("steps", Number(e.target.value))}
                required
              />
            </div>
            <div className="grid gap-1.5">
              <Label htmlFor="batch">Batch</Label>
              <Input
                id="batch"
                type="number"
                min={1}
                value={form.batch_size}
                onChange={(e) => set("batch_size", Number(e.target.value))}
                required
              />
            </div>
            <div className="grid gap-1.5">
              <Label htmlFor="lr">Learning rate (bỏ trống = mặc định của model)</Label>
              <Input id="lr" type="number" step="any" min={0} max={1} placeholder="vd 5e-5" value={lr} onChange={(e) => setLr(e.target.value)} />
            </div>
            <div className="grid gap-1.5">
              <Label htmlFor="save-freq">Lưu checkpoint mỗi … bước (bỏ trống = cuối lượt)</Label>
              <Input id="save-freq" type="number" min={1} placeholder="vd 2000" value={saveFreq} onChange={(e) => setSaveFreq(e.target.value)} />
            </div>
          </div>
        ) : null}
      </fieldset>

      </div>

      <aside className={split ? "grid min-w-0 content-start gap-4 self-start rounded-xl border bg-card p-4 @3xl:sticky @3xl:top-0" : "contents"}>
      {split ? (
        <div className="grid gap-3">
          <h3 className="m-0 text-sm font-semibold">Lượt huấn luyện</h3>
          <dl className="m-0 grid gap-2 text-sm">
            {(
              [
                ["Robot", robotName],
                ["Dataset", form.dataset_id || "—"],
                ["Kiến trúc", archName],
                ["Mức", `${form.steps.toLocaleString("vi-VN")} bước · batch ${form.batch_size}`],
              ] as const
            ).map(([k, v]) => (
              <div key={k} className="flex justify-between gap-3">
                <dt className="shrink-0 text-muted-foreground">{k}</dt>
                <dd className="m-0 min-w-0 truncate text-right font-medium" title={v}>
                  {v}
                </dd>
              </div>
            ))}
          </dl>
          {estimate}
        </div>
      ) : null}
      <div
        ref={(el) => {
          aiRefs.current.run = el;
        }}
        className={cn("grid gap-1.5", !split && "sm:max-w-sm", aiMark("run"))}
      >
        <Label htmlFor="run">
          Tên run{aiBadge("run")}
        </Label>
        <div className="flex items-center gap-2">
          <Input
            id="run"
            className="mono flex-1"
            value={form.run_name}
            onChange={(e) => set("run_name", e.target.value)}
            pattern="[A-Za-z0-9][A-Za-z0-9_\-]{2,59}"
            title="3–60 ký tự: chữ, số, _ hoặc -; bắt đầu bằng chữ hoặc số"
            placeholder="run-0717"
            required
          />
          {effectiveAskAi ? (
            <Button
              type="button"
              kind="secondary"
              disabled={effectiveAiBusy}
              title="Gợi ý tên run bằng AI"
              aria-label="Gợi ý tên run bằng AI"
              onClick={() => {
                if (!agent.copilotOpen) agent.openCopilot("train");
                const prompt = [
                  `Đề xuất giúp tôi một tên run (form_patch.run_name, 3–60 ký tự chữ/số/_/-, bắt đầu bằng chữ hoặc số) ngắn gọn, rõ nghĩa cho cấu hình train hiện tại:`,
                  `model=${form.model_type}, robot=${robot || "—"}, dataset=${form.dataset_id || "(chưa chọn)"}`,
                  form.init_model_id ? `train tiếp từ=${form.init_model_id}` : null,
                  `steps=${form.steps}, batch=${form.batch_size}`,
                  drFilter.phase.enabled ? `lấy mẫu theo khâu (kẹp ${drFilter.phase.squeeze}%)` : null,
                  form.run_name ? `tên hiện tại="${form.run_name}"` : null,
                ]
                  .filter(Boolean)
                  .join(", ");
                effectiveAskAi(`${prompt}. Chỉ cần gợi ý run_name qua form_patch.`);
              }}
            >
              <Sparkles className="size-4 text-primary" aria-hidden />
              <span>Gợi ý AI</span>
            </Button>
          ) : null}
        </div>
      </div>

      <div className={split ? "grid gap-2 text-sm" : "grid gap-2 rounded-xl border bg-card p-3.5 text-sm"}>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 font-medium">
            <span>{split ? "Runner" : "Chạy qua GPU Runner"}</span>
            {idleRunners !== null ? (
              <span className="font-mono text-xs font-normal text-muted-foreground">
                ({idleRunners} đang trống)
              </span>
            ) : null}
          </div>
          <div className="flex items-center gap-3 text-xs">
            <Link href="/runners" className="underline hover:text-foreground">
              {split ? "Quản lý" : "Quản lý runner"}
            </Link>
            {split ? null : (
              <Link href="/runners/guide" className="underline hover:text-foreground">
                Hướng dẫn cài đặt
              </Link>
            )}
          </div>
        </div>
        {split ? null : (
          <p className="m-0 text-xs text-muted-foreground">
            Mọi job huấn luyện (kể cả trên máy local) đều chạy qua GPU Runner đã đăng ký (Docker, Python host hoặc Google
            Colab).
          </p>
        )}
        {runnerList.length > 0 ? (
          <label className="grid min-w-0 gap-1 text-xs">
            {split ? null : <span className="text-muted-foreground">Chọn runner (tùy chọn)</span>}
            <select
              value={selectedRunnerId}
              onChange={(e) => setSelectedRunnerId(e.target.value)}
              className="h-9 w-full min-w-0 truncate rounded-md border bg-background px-3 text-xs"
            >
              <option value="">Tự động (runner đang trống đầu tiên)</option>
              {runnerList.map((r) => (
                <option key={r.id} value={r.id}>
                  {r.name} ({r.visibility === "lab" ? "Lab" : "Cá nhân"} ·{" "}
                  {r.status === "online" ? "đang trống" : r.status === "busy" ? "đang bận" : "ngoại tuyến"})
                </option>
              ))}
            </select>
          </label>
        ) : runnersLoaded ? (
          <p className="m-0 text-xs text-amber-600">
            Chưa có GPU Runner nào khả dụng. Job vẫn có thể xếp hàng và tự chạy ngay khi bạn bật runner.
          </p>
        ) : null}
      </div>

      <label
        className={cn("flex cursor-pointer gap-3 rounded-lg border border-warning/40 bg-warning-soft p-3", split ? "text-xs" : "text-sm")}
        title={split ? (limits ? `Mỗi job tối đa ${limits.gpuMinutes} phút GPU: quá giờ thì tự dừng, giữ các checkpoint đã lưu.` : "Mỗi checkpoint tối đa 24 GPU-giờ, trừ khi người duyệt cho thêm.") : undefined}
      >
        <input
          type="checkbox"
          checked={confirmed}
          onChange={(e) => setConfirmed(e.target.checked)}
          className="mt-0.5 accent-primary"
        />
        <span>
          {split
            ? `Tôi xác nhận job dùng GPU ${limits ? "của bản demo" : "của nhóm"} và chạy một mình (tối đa ${limits ? `${limits.gpuMinutes} phút` : "24 GPU-giờ"}).`
            : limits
            ? `Tôi xác nhận job này dùng GPU của bản demo và chạy một mình (job khác chờ trong hàng). Mỗi job tối đa ${limits.gpuMinutes} phút GPU: quá giờ thì tự dừng, giữ các checkpoint đã lưu.`
            : "Tôi xác nhận job này dùng GPU của nhóm và chạy một mình (job khác chờ trong hàng). Mỗi checkpoint tối đa 24 GPU-giờ, trừ khi người duyệt cho thêm."}
        </span>
      </label>

      {denied ? <Notice tone="warn">{denied}</Notice> : null}
      {error ? <Notice tone="error">{error}</Notice> : null}
      {cliPreview && cliPreview.key === JSON.stringify([form, policyFields, target]) ? (
        <div className="grid gap-2">
          {cliPreview.warnings.map((w) => <Notice key={w} tone="warn">{w}</Notice>)}
          <pre className="max-h-60 overflow-auto whitespace-pre-wrap break-all rounded-lg border bg-muted p-3 text-xs">
            {cliPreview.cmd}
          </pre>
          <span className="muted text-xs">Lệnh chưa gồm lọc DR, giữ lại validation hay lấy mẫu theo khâu: các phần đó thêm khi job chạy.</span>
        </div>
      ) : null}

      <div className={split ? "grid gap-2" : "flex flex-wrap gap-2"}>
        <Button
          kind="primary"
          type="submit"
          disabled={
            !confirmed ||
            busy ||
            !form.dataset_id ||
            !!denied ||
            (subsetOk && drFilter.enabled && !!drPreview?.has_dr && !drPreview.ok)
          }
        >
          {busy ? "Đang gửi…" : "Đưa vào hàng chờ"}
        </Button>
        <Button type="button" onClick={() => void showCli()} disabled={busy || !form.dataset_id || !!denied}>
          Xem lệnh CLI
        </Button>
        {split ? null : <Button href="/jobs">Hủy</Button>}
      </div>
      </aside>
    </form>
  );
}

/**
 * Thẻ chọn robot: ảnh (riêng / chụp mô hình 3D), tên, số dataset dùng được. Robot chưa có dataset vẫn chọn được (nhãn
 * "Chưa có dataset" trên ảnh): bộ chọn bên dưới mời thêm tác vụ, rồi sinh / tải dataset cho tác vụ đó.
 */
export function RobotCard({
  r,
  n,
  on,
  onPick,
}: {
  r: RobotOption;
  n: number;
  on: boolean;
  onPick: (id: string) => void;
}) {
  const off = n === 0;
  return (
    <label
      className={cn(
        "group/robot relative grid h-full cursor-pointer grid-rows-[auto_1fr] overflow-hidden rounded-xl border text-sm transition-colors hover:bg-muted/50",
        off && !on && "text-muted-foreground [&_img]:opacity-60",
        on && "border-primary ring-1 ring-primary",
      )}
    >
      <input
        type="radio"
        name="robot"
        value={r.id}
        checked={on}
        onChange={() => onPick(r.id)}
        className="peer sr-only"
      />
      <span className="relative">
        <RobotPicture robotId={r.id} urdf={r.urdf} kind={r.kind} className="aspect-[4/3] border-b" />
        {off ? (
          <span className="absolute top-2 left-2">
            <Tag tone="neutral">Chưa có dataset</Tag>
          </span>
        ) : null}
      </span>
      <span className="grid gap-0.5 p-2.5 peer-focus-visible:bg-muted">
        <span className="truncate font-medium" title={r.name}>
          {r.name}
        </span>
        <span className="truncate text-xs text-muted-foreground">
          {off ? "Chưa có dataset: thêm ở dưới" : `${n} dataset dùng được`}
        </span>
      </span>
    </label>
  );
}

/** Thẻ "+" đầu bộ: tải thiết kế robot của riêng bạn (URDF + mesh), mở hộp thoại tải lên. */
function AddRobotCard({ onClick }: { onClick: () => void }) {
  return (
    <button
      type="button"
      onClick={onClick}
      className="flex min-h-32 flex-col items-center justify-center gap-1 rounded-xl border border-dashed p-2 text-center text-sm transition-colors hover:border-primary hover:bg-primary/5"
    >
      <span className="grid size-10 place-items-center rounded-full border border-dashed">
        <Plus className="size-5" aria-hidden />
      </span>
      <span className="font-medium">Thiết kế của bạn</span>
      <span className="hidden text-xs text-muted-foreground sm:block">Tải URDF + mesh lên</span>
    </button>
  );
}
