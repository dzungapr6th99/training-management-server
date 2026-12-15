"use client";

import { CircleHelp, LayoutGrid, Play, Search, Sparkles } from "lucide-react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useMemo, useRef, useState } from "react";

import { Button, Notice } from "@/components/app";
import { useCopilot } from "@/components/CopilotProvider";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { api, errorMessage } from "@/lib/api/client";
import { type EstimateLine, type Estimates, formatMinutes, total } from "@/lib/estimates";
import { SECONDS_PER_TRIAL } from "@/lib/shelfSuites";
import { type TaskCapabilities, taskCapabilities } from "@/lib/taskCapabilities";
import { type CheckpointOption, type ModelType, type RobotOption } from "@/lib/trainOptions";
import { cn } from "@/lib/utils";

import { GatewayEstimate } from "../GatewayEstimate";
import { CheckpointPicker } from "../GatewayPickers";
import { RobotCard } from "../GatewayTrainForm";

export type PipelineCandidate = {
  id: string;
  model_type: string;
  robot_id: string | null;
  task_id: string | null;
  val_loss: number | null;
  /** Lượt huấn luyện, bước, dataset và tên: để bộ chọn checkpoint gom theo lượt như form huấn luyện. */
  run_id?: string | null;
  checkpoint?: string | null;
  dataset_id?: string | null;
  name?: string | null;
  lineage_id?: string | null;
  lineage_name?: string | null;
  run_no?: number | null;
  parent_model_id?: string | null;
};

export type PipelineTask = {
  id: string;
  name: string;
  robot_id: string | null;
  status: string | null;
  capabilities?: TaskCapabilities | null;
};

/** Tác vụ lấy hàng và bàn giao: Noise Check là screening trên kịch bản dev của tác vụ (khác bộ thử của tác vụ cũ). */
const LOCAL_TRIALS_PER_SUITE = 20;

type LocalBench = { version: string; trials: number };

const MODEL_TYPES = [
  { id: "all", label: "Tất cả" },
  { id: "act", label: "ACT" },
  { id: "smolvla", label: "SmolVLA" },
  { id: "turbovla", label: "TurboVLA" },
] as const;

export function StartPipelineForm({
  devBenchmarks,
  candidates,
  scenesPerRun,
  robots = [],
  tasks = [],
  estimates,
  jetsonReady = false,
  initialDraft,
  inlineEstimate = true,
  onClose,
  locked = false,
  benchLocked = false,
  onStarted,
}: {
  devBenchmarks: string[];
  candidates: PipelineCandidate[];
  scenesPerRun: Record<string, number>;
  robots?: RobotOption[];
  tasks?: PipelineTask[];
  estimates?: Estimates;
  jetsonReady?: boolean;
  initialDraft?: Record<string, unknown>;
  inlineEstimate?: boolean;
  onClose?: () => void;
  /** Mở từ trang một checkpoint: robot, tác vụ, kiến trúc, checkpoint cố định theo `initialDraft`; còn chọn kịch bản /
   * Kịch bản và dừng sớm E01. */
  locked?: boolean;
  /** Mở từ một kịch bản (trang Kịch bản): robot, tác vụ và kịch bản cố định theo `initialDraft`; còn chọn kiến
   * trúc, checkpoint và dừng sớm E01. */
  benchLocked?: boolean;
  /** Có thì gọi sau khi xếp job xong, thay cho việc chuyển sang trang log của job. */
  onStarted?: () => void;
}) {
  const router = useRouter();
  const [deckOpen, setDeckOpen] = useState(false);
  const [query, setQuery] = useState("");

  const [robotId, setRobotId] = useState(() => {
    if (typeof initialDraft?.robot_id === "string" && (locked || benchLocked || robots.some((r) => r.id === initialDraft.robot_id))) {
      return initialDraft.robot_id;
    }
    const withCkpt = robots.find((r) => candidates.some((c) => c.robot_id === r.id));
    return withCkpt?.id ?? robots[0]?.id ?? "franka_fr3";
  });
  const robotTasks = useMemo(
    () => tasks.filter((t) => t.robot_id === robotId && t.status !== "deprecated"),
    [tasks, robotId],
  );
  const [taskId, setTaskId] = useState(() => {
    if (typeof initialDraft?.task_id === "string" && (locked || benchLocked || tasks.some((t) => t.id === initialDraft.task_id))) {
      return initialDraft.task_id;
    }
    const withCkpt = tasks.find((t) => t.robot_id === robotId && candidates.some((c) => c.task_id === t.id));
    return withCkpt?.id ?? robotTasks[0]?.id ?? tasks[0]?.id ?? "";
  });
  const [modelType, setModelType] = useState<string>(() =>
    typeof initialDraft?.model_type === "string" ? initialDraft.model_type : "all",
  );

  const filteredCandidates = useMemo(
    () =>
      locked
        ? candidates // khóa theo một checkpoint: không lọc lại theo robot / tác vụ / kiến trúc
        : candidates.filter(
            (c) =>
              (!robotId || !c.robot_id || c.robot_id === robotId) &&
              (!taskId || !c.task_id || c.task_id === taskId) &&
              (modelType === "all" || c.model_type.toLowerCase() === modelType),
          ),
    [locked, candidates, robotId, taskId, modelType],
  );
  const [model, setModel] = useState(() =>
    typeof initialDraft?.model_id === "string" ? initialDraft.model_id : "",
  );
  // Chưa chọn: checkpoint val loss thấp nhất trong các checkpoint khớp (đáng đánh giá nhất), không có thì cái đầu danh sách.
  const bestCandidate = filteredCandidates.reduce<PipelineCandidate | undefined>(
    (b, c) => (c.val_loss != null && (b?.val_loss == null || c.val_loss < b.val_loss) ? c : b),
    undefined,
  );
  const activeModel = filteredCandidates.some((c) => c.id === model)
    ? model
    : (bestCandidate?.id ?? filteredCandidates[0]?.id ?? "");
  // Bộ chọn checkpoint của form huấn luyện cần kiểu model đã biết; kiểu lạ ("?") vẫn hiện, chỉ là nhãn.
  const pickerOptions = useMemo<CheckpointOption[]>(
    () => filteredCandidates.map((c) => ({ ...c, model_type: c.model_type as ModelType })),
    [filteredCandidates],
  );

  const [localBenches, setLocalBenches] = useState<LocalBench[] | null>(null);
  const [benchPicked, setBenchPicked] = useState(benchLocked);
  const [bench, setBench] = useState(() =>
    typeof initialDraft?.benchmark === "string" && (benchLocked || devBenchmarks.includes(initialDraft.benchmark))
      ? initialDraft.benchmark
      : (devBenchmarks.at(-1) ?? ""),
  );
  const [earlyStopE01, setEarlyStopE01] = useState(() =>
    typeof initialDraft?.early_stop_e01 === "boolean" ? initialDraft.early_stop_e01 : true,
  );
  const [confirmed, setConfirmed] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [started, setStarted] = useState<{
    staticStatus: string;
    staticDetail?: string;
    noiseJobId?: number | null;
    jetsonJobId?: number | null;
    jetsonDetail?: string;
    jetsonStatus?: string;
  } | null>(null);

  // Đề xuất của AI Copilot (người dùng đã Accept ở thanh bên): áp vào form, đánh dấu ô vừa đổi. Bỏ qua đề xuất có từ trước
  // khi form mở; form khóa theo checkpoint thì chỉ nhận kịch bản và dừng sớm E01.
  const { agent } = useCopilot();
  const lastPatchVersion = useRef(agent.appliedPatch?.version ?? 0);
  const [aiChanged, setAiChanged] = useState<Set<string>>(() => new Set());
  useEffect(() => {
    const ap = agent.appliedPatch;
    if (!ap || ap.version === lastPatchVersion.current) return;
    lastPatchVersion.current = ap.version;
    const p = ap.patch;
    const changed = new Set<string>();
    // Robot / tác vụ chỉ đổi khi form không khóa phạm vi; kiến trúc, checkpoint chỉ khóa khi mở từ một checkpoint.
    if (!locked && !benchLocked) {
      if (typeof p.robot_id === "string") {
        setRobotId(p.robot_id);
        changed.add("robot");
      }
      if (typeof p.task_id === "string") {
        setTaskId(p.task_id);
        changed.add("task");
      }
    }
    if (!locked) {
      if (typeof p.model_type === "string") {
        setModelType(p.model_type);
        changed.add("model");
      }
      if (typeof p.model_id === "string") {
        setModel(p.model_id);
        changed.add("model");
      }
    }
    if (typeof p.benchmark === "string" && !benchLocked) {
      setBench(p.benchmark);
      setBenchPicked(true);
      changed.add("bench");
    }
    if (typeof p.early_stop_e01 === "boolean") {
        setEarlyStopE01(p.early_stop_e01);
        changed.add("e01");
      }
    if (changed.size) setAiChanged(changed);
  }, [agent.appliedPatch, locked, benchLocked]);
  /** Robot và tác vụ cố định: mở từ một checkpoint (`locked`) hoặc từ một kịch bản (`benchLocked`). */
  const scopeLocked = locked || benchLocked;
  const aiMark = (k: string) => (aiChanged.has(k) ? "rounded-lg ring-2 ring-primary/60 ring-offset-4 ring-offset-background" : "");

  const deck = useMemo(
    () =>
      robotId
        ? [robots.find((r) => r.id === robotId), ...robots.filter((r) => r.id !== robotId)].filter(
            (r): r is RobotOption => Boolean(r),
          )
        : robots,
    [robots, robotId],
  );
  const q = query.trim().toLowerCase();
  const found = useMemo(
    () => (q ? robots.filter((r) => `${r.name} ${r.id} ${r.kind ?? ""}`.toLowerCase().includes(q)) : robots),
    [robots, q],
  );

  function pickRobot(id: string) {
    setRobotId(id);
    const list = tasks.filter((t) => t.robot_id === id && t.status !== "deprecated");
    const withCkpt = list.find((t) => candidates.some((c) => c.task_id === t.id));
    setTaskId(withCkpt?.id ?? list[0]?.id ?? "");
    setModel("");
  }

  const caps = taskCapabilities(tasks.find((t) => t.id === taskId));
  const isLocal = caps.eval_kind === "local_fc";
  const needsBench = caps.supports_noise_set;
  const isOrca = caps.eval_kind === "flow_check" && caps.supports_jetson;

  useEffect(() => {
    if (!isLocal || localBenches) return;
    let alive = true;
    void api
      .GET("/api/shelf-local/benchmarks")
      .catch(() => ({ data: undefined }))
      .then((res) => {
        if (!alive) return;
        const list = (res.data ?? [])
          .filter((b) => b.split === "dev" && !b.illustrative)
          .map((b) => ({
            version: b.version,
            trials: (b.suites ?? []).filter((x) => !(b.unsupported ?? []).includes(x)).length * LOCAL_TRIALS_PER_SUITE,
          }));
        setLocalBenches(list);
      });
    return () => {
      alive = false;
    };
  }, [isLocal, localBenches]);

  const benchOptions = isLocal ? (localBenches ?? []).map((b) => b.version) : devBenchmarks;
  // Tác vụ lấy hàng và bàn giao: mặc định kịch bản mới nhất, trừ khi người dùng đã tự chọn.
  const wanted = isLocal && !benchPicked ? "" : bench;
  const activeBench = benchOptions.includes(wanted) ? wanted : (benchOptions.at(-1) ?? "");
  const selectedCand = filteredCandidates.find((c) => c.id === activeModel);
  const candFamily = (selectedCand?.model_type ?? "").toLowerCase();
  const scenes = isLocal
    ? (localBenches?.find((b) => b.version === activeBench)?.trials ?? 0)
    : (scenesPerRun[activeBench] ?? 160);
  const simRate = estimates?.sim_episode_seconds.find((r) => r.task_id === taskId);
  const noiseLow = simRate ? (simRate.low * (needsBench ? scenes : 20)) / 60 : ((needsBench ? scenes : 20) * SECONDS_PER_TRIAL) / 60;
  const noiseHigh = simRate ? (simRate.high * (needsBench ? scenes : 20)) / 60 : noiseLow;
  const jetsonCanRun = isOrca && jetsonReady && (candFamily === "act" || candFamily === "smolvla");

  const estimateLines: EstimateLine[] = [
    {
      label: "1. Static Check",
      low: 0,
      high: 0,
      basis: "Miễn phí GPU · kiểm cấu trúc & load model",
    },
    {
      label: isLocal
        ? `2. Noise Check (kịch bản ${activeBench || "—"} · ${scenes} lượt, ${LOCAL_TRIALS_PER_SUITE} lượt/suite)`
        : needsBench
          ? `2. Noise Check (${activeBench || "v1"} · ${scenes} cảnh)`
          : "2. Noise Check (test sim · 20 seed)",
      low: noiseLow,
      high: noiseHigh,
      basis: simRate
        ? `${(simRate.low / 60).toFixed(1)}–${(simRate.high / 60).toFixed(1)} phút/cảnh (${simRate.n} lần chạy trước)`
        : `Ước tính mặc định ~${SECONDS_PER_TRIAL}s/cảnh`,
    },
    jetsonCanRun
      ? {
          label: "3. Jetson Check",
          low: null,
          high: null,
          basis: "Chạy sau khi test sim đạt: xuất bundle & đo trên thiết bị Jetson (chưa có số đo cố định)",
        }
      : {
          label: "3. Jetson Check (bỏ qua)",
          low: 0,
          high: 0,
          basis: !isOrca
            ? "Hiện chỉ hỗ trợ kiểm tra Jetson cho tác vụ ORCA"
            : !jetsonReady
              ? "Máy này chưa cấu hình Jetson"
              : "Jetson chỉ hỗ trợ ACT và SmolVLA",
        },
  ];
  const sum = total(estimateLines);
  const sumLabel = sum ? formatMinutes(sum.low, sum.high) : "chưa rõ";

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    if (!activeModel || (needsBench && !activeBench) || !confirmed || busy) return;
    setBusy(true);
    setError(null);
    const { data, error: err } = await api
      .POST("/api/pipeline/ci", {
        body: {
          model_id: activeModel,
          benchmark: activeBench || "v1",
          early_stop_e01: caps.supports_early_stop_e01 && earlyStopE01,
        },
      })
      .catch(() => ({ data: undefined, error: { detail: "Mất kết nối tới backend" } }));
    if (err || !data) {
      setBusy(false);
      setError(errorMessage(err, "Không khởi chạy được Pipeline"));
      return;
    }
    const targetJobId =
      data.noise_check.job_id ?? (data.jetson_check.status !== "waiting" ? data.jetson_check.job_id : null);
    // Trang checkpoint: Static Check đạt là đủ để mở thẻ Pipeline (tác vụ chưa có sim không có job Noise Check nào)
    if (onStarted && data.static_check.status !== "failed") {
      setBusy(false);
      onStarted();
      router.refresh();
      return;
    }
    if (data.static_check.status !== "failed" && targetJobId != null) {
      onClose?.();
      router.push(`/jobs/${targetJobId}`);
      return;
    }
    setBusy(false);
    setStarted({
      staticStatus: data.static_check.status,
      staticDetail: data.static_check.detail,
      noiseJobId: data.noise_check.job_id,
      jetsonJobId: data.jetson_check.job_id,
      jetsonDetail: data.jetson_check.detail,
      jetsonStatus: data.jetson_check.status,
    });
    setConfirmed(false);
    router.refresh();
  }

  return (
    <form onSubmit={submit} className="grid gap-4 overflow-y-auto pt-1 pr-1">
      <GatewayEstimate inline={inlineEstimate} lines={estimateLines} />
            {robots.length > 0 ? (
              <fieldset disabled={scopeLocked} className={cn("grid gap-1.5", scopeLocked && "opacity-75")}>
                <legend className="mb-1 text-sm font-medium">
                  Robot
                  {scopeLocked ? <span className="ml-2 text-xs font-normal text-muted-foreground">(cố định)</span> : null}
                </legend>
                <div className="relative">
                {scopeLocked ? (
                  <div
                    aria-hidden
                    className="absolute inset-0 z-10 flex cursor-not-allowed items-center justify-center rounded-xl bg-background/50 backdrop-blur-[1px]"
                  >
                    <span className="rounded-full border bg-background/95 px-3 py-1 text-xs font-medium shadow-xs">
                      {locked ? "Theo checkpoint đang xem" : "Theo kịch bản đã chọn"}
                    </span>
                  </div>
                ) : null}
                <div
                  className={cn(
                    "grid grid-cols-3 gap-2 sm:grid-cols-4 lg:grid-cols-5",
                    scopeLocked && "pointer-events-none select-none",
                  )}
                >
                  {deck.map((r, i) => (
                    <div
                      key={r.id}
                      className={i >= 4 ? "hidden" : i === 3 ? "hidden lg:block" : i === 2 ? "hidden sm:block" : undefined}
                    >
                      <RobotCard
                        r={r}
                        n={candidates.filter((c) => c.robot_id === r.id).length}
                        on={robotId === r.id}
                        onPick={(id) => {
                          if (!scopeLocked) pickRobot(id);
                        }}
                      />
                    </div>
                  ))}
                  {scopeLocked ? null : (
                  <button
                    type="button"
                    onClick={() => setDeckOpen(true)}
                    className="flex min-h-32 flex-col items-center justify-center gap-1 rounded-xl border bg-muted/30 p-2 text-center text-sm transition-colors hover:bg-muted/60"
                  >
                    <LayoutGrid className="size-6 text-muted-foreground" aria-hidden />
                    <span className="font-medium">Xem tất cả</span>
                    <span className="text-xs text-muted-foreground">{deck.length} robot</span>
                  </button>
                  )}
                </div>
                </div>
              </fieldset>
            ) : null}

            <Dialog open={deckOpen} onOpenChange={setDeckOpen}>
              <DialogContent>
                <div className="grid gap-3">
                  <div className="grid gap-1">
                    <DialogTitle>Chọn robot</DialogTitle>
                    <DialogDescription>Chọn robot để lọc tác vụ và checkpoint tương ứng.</DialogDescription>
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
                    {found.map((r) => (
                      <RobotCard
                        key={r.id}
                        r={r}
                        n={candidates.filter((c) => c.robot_id === r.id).length}
                        on={robotId === r.id}
                        onPick={(id) => {
                          pickRobot(id);
                          setDeckOpen(false);
                        }}
                      />
                    ))}
                  </div>
                </div>
              </DialogContent>
            </Dialog>

            {/* Tác vụ & Kịch bản */}
            <div className="grid gap-3 sm:grid-cols-2">
              <div className={cn("grid min-w-0 gap-1.5", aiMark("task"))}>
                <Label htmlFor="pl-task">
                  Tác vụ
                  {benchLocked ? <span className="ml-1 text-xs font-normal text-muted-foreground">(cố định)</span> : null}
                </Label>
                <select
                  id="pl-task"
                  value={taskId}
                  disabled={scopeLocked}
                  onChange={(e) => {
                    setTaskId(e.target.value);
                    setModel("");
                  }}
                  className={cn("h-9 w-full min-w-0 rounded-md border px-2.5 text-sm", scopeLocked ? "bg-muted/40" : "bg-background")}
                >
                  {scopeLocked ? (
                    <option value={taskId}>{tasks.find((t) => t.id === taskId)?.name ?? (taskId || "Chưa rõ tác vụ")}</option>
                  ) : robotTasks.length === 0 ? (
                    <option value="">Robot chưa có tác vụ</option>
                  ) : (
                    robotTasks.map((t) => (
                      <option key={t.id} value={t.id}>
                        {t.name}
                      </option>
                    ))
                  )}
                </select>
              </div>
              {needsBench ? (
                <div className={cn("grid min-w-0 gap-1.5", aiMark("bench"))}>
                  <Label htmlFor="pl-bench">
                    {isLocal ? "Kịch bản (split dev)" : "Bộ thử (Kịch bản dev)"}
                    {benchLocked ? <span className="ml-1 text-xs font-normal text-muted-foreground">(cố định)</span> : null}
                  </Label>
                  <select
                    id="pl-bench"
                    value={activeBench}
                    disabled={benchLocked}
                    onChange={(e) => {
                      setBench(e.target.value);
                      setBenchPicked(true);
                    }}
                    className={cn(
                      "h-9 w-full min-w-0 rounded-md border px-2.5 text-sm font-mono",
                      benchLocked ? "bg-muted/40" : "bg-background",
                    )}
                  >
                    {benchOptions.length === 0 ? (
                      <option value="">{isLocal && localBenches === null ? "Đang tải…" : "Chưa có bộ thử"}</option>
                    ) : isLocal ? (
                      (localBenches ?? []).map((b) => (
                        <option key={b.version} value={b.version}>
                          {b.version} · {b.trials} lượt
                        </option>
                      ))
                    ) : (
                      devBenchmarks.map((b) => (
                        <option key={b} value={b}>
                          {b} · {scenesPerRun[b] ?? "?"} cảnh
                        </option>
                      ))
                    )}
                  </select>
                </div>
              ) : null}
            </div>

            {needsBench && benchOptions.length === 0 && !(isLocal && localBenches === null) ? (
              <Notice tone="warn">
                Chưa có {isLocal ? "kịch bản" : "Kịch bản"} (split dev). Hãy vào{" "}
                <Link href="/scenarios" className="underline">
                  Chuẩn bị → Kịch bản
                </Link>{" "}
                để sinh bộ thử trước.
              </Notice>
            ) : null}

            {/* Checkpoint: lọc theo kiến trúc, chọn theo lượt huấn luyện → bước như form huấn luyện (train tiếp) */}
            <div className={cn("grid min-w-0 gap-2", aiMark("model"))}>
              <div className="flex flex-wrap items-center justify-between gap-2">
                <Label>Checkpoint ({filteredCandidates.length} khớp)</Label>
                {locked ? null : (
                  <div aria-label="Kiến trúc" className="grid grid-cols-4 gap-1 rounded-md border bg-muted/30 p-0.5 text-xs">
                {MODEL_TYPES.map((m) => (
                  <button
                    key={m.id}
                    type="button"
                    disabled={locked}
                    onClick={() => {
                      setModelType(m.id);
                      setModel("");
                    }}
                    className={cn(
                      "rounded-[5px] px-2 py-1.5 font-medium transition-colors disabled:cursor-not-allowed",
                      modelType === m.id
                        ? "bg-primary text-primary-foreground shadow-xs"
                        : "text-muted-foreground enabled:hover:text-foreground disabled:opacity-50",
                    )}
                  >
                    {m.label}
                  </button>
                ))}
                  </div>
                )}
              </div>
              {filteredCandidates.length === 0 ? (
                <p className="m-0 rounded-xl border px-3 py-6 text-center text-sm text-muted-foreground">
                  Không có checkpoint nào khớp tác vụ và kiến trúc đã chọn.
                </p>
              ) : (
                <CheckpointPicker
                  checkpoints={pickerOptions}
                  value={activeModel || null}
                  onChange={(c) => setModel(c.id)}
                  verdicts={{}}
                  locked={locked}
                  lockedLabel="Theo checkpoint đang xem"
                />
              )}
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs text-muted-foreground">
                {aiChanged.size ? "Copilot vừa đổi các ô được viền." : "Chưa chắc chọn bộ nào, hay có nên dừng sớm?"}
              </span>
              <Button
                type="button"
                kind="secondary"
                disabled={agent.busy || !activeModel}
                onClick={() => {
                  if (!agent.copilotOpen) agent.openCopilot("check");
                  const opts = isLocal
                    ? (localBenches ?? []).map((b) => `${b.version} (${b.trials} lượt)`)
                    : devBenchmarks.map((b) => `${b} (${scenesPerRun[b] ?? "?"} cảnh)`);
                  const prompt = [
                    `Đề xuất cấu hình đánh giá cho checkpoint ${activeModel} (tác vụ ${taskId || "?"}):`,
                    needsBench && !benchLocked ? `form_patch.benchmark, một trong: ${opts.join(", ") || "(chưa có bộ nào)"}; đang chọn ${activeBench || "—"}` : null,
                    caps.supports_early_stop_e01 ? `form_patch.early_stop_e01 (đang ${earlyStopE01 ? "bật" : "tắt"})` : null,
                    locked ? "Robot, tác vụ và checkpoint đã khóa, không đề xuất đổi" : null,
                    benchLocked ? `Robot, tác vụ và kịch bản ${activeBench} đã khóa, chỉ đề xuất checkpoint và dừng sớm` : null,
                  ]
                    .filter(Boolean)
                    .join("; ");
                  void agent.ask(`${prompt}. Dựa vào kết quả đánh giá đã có của checkpoint (nếu có), giải thích ngắn lý do.`, "check");
                }}
              >
                <Sparkles className="size-4 text-primary" aria-hidden />
                <span>Gợi ý AI</span>
              </Button>
            </div>

            {caps.eval_kind === "none" && taskId ? (
              <Notice tone="warn">
                Tác vụ này chưa có sim nên chưa có Noise Check: lượt này chỉ chạy Static Check, không tốn GPU.
              </Notice>
            ) : null}

            {caps.supports_early_stop_e01 ? (
              <label
                className={cn("flex cursor-pointer items-start gap-3 rounded-lg border bg-muted/20 p-3 text-xs", aiMark("e01"))}
              >
                <input
                  type="checkbox"
                  checked={earlyStopE01}
                  onChange={(e) => setEarlyStopE01(e.target.checked)}
                  className="mt-0.5 accent-primary"
                />
                <span className="flex items-center gap-1.5">
                  <strong>Dừng sớm nếu cảnh chuẩn không đạt</strong>
                  <Tooltip>
                    <TooltipTrigger asChild>
                      <span
                        role="img"
                        aria-label="Giải thích dừng sớm"
                        // Nằm trong label: bấm vào dấu hỏi không bật / tắt ô chọn.
                        onClick={(e) => e.preventDefault()}
                        className="inline-flex text-muted-foreground hover:text-foreground"
                      >
                        <CircleHelp className="size-3.5" aria-hidden />
                      </span>
                    </TooltipTrigger>
                    <TooltipContent className="max-w-xs text-xs leading-relaxed">
                      Chạy cảnh chuẩn trước; nếu không qua ngưỡng sẽ dừng ngay để tiết kiệm thời gian GPU của các kịch bản nhiễu
                      còn lại.
                    </TooltipContent>
                  </Tooltip>
                </span>
              </label>
            ) : null}

            <label className="flex cursor-pointer gap-3 rounded-lg border border-warning/40 bg-warning-soft p-3 text-sm">
              <input
                type="checkbox"
                checked={confirmed}
                onChange={(e) => setConfirmed(e.target.checked)}
                className="mt-0.5 accent-primary"
              />
              <span>
                Tôi xác nhận job dùng GPU của máy (ước lượng tổng {sumLabel}
                {sum?.partial ? " + Jetson" : ""}) để chạy tuần tự 3 bước đầu: Static Check → Noise Check → Jetson Check.
              </span>
            </label>

            {error ? <Notice tone="error">{error}</Notice> : null}
            {started ? (
              <Notice tone={started.staticStatus === "failed" ? "error" : "info"}>
                {started.staticStatus === "failed" ? (
                  <>Static Check không đạt: {started.staticDetail}</>
                ) : (
                  <>
                    Static Check đạt.{" "}
                    {started.noiseJobId ? (
                      <>
                        Đã xếp Noise Check{" "}
                        <Link href={`/jobs/${started.noiseJobId}`} className="mono underline">
                          #{started.noiseJobId}
                        </Link>
                        .{" "}
                      </>
                    ) : null}
                    {started.jetsonJobId && started.jetsonStatus !== "waiting" ? (
                      <>
                        Jetson Check{" "}
                        <Link href={`/jobs/${started.jetsonJobId}`} className="mono underline">
                          #{started.jetsonJobId}
                        </Link>
                        .
                      </>
                    ) : (
                      started.jetsonDetail
                    )}
                  </>
                )}
              </Notice>
            ) : null}

      <div className="flex justify-end gap-2 border-t pt-3">
        {onClose ? (
          <Button type="button" onClick={onClose}>
            Đóng
          </Button>
        ) : null}
        <Button kind="primary" type="submit" disabled={!confirmed || !activeModel || (needsBench && !activeBench) || busy}>
          {busy ? "Đang xếp queue…" : "Chạy đánh giá"}
        </Button>
      </div>
    </form>
  );
}

export function StartPipelineModal({
  devBenchmarks,
  candidates,
  scenesPerRun,
  robots = [],
  tasks = [],
  estimates,
  jetsonReady = false,
  benchDraft,
}: {
  devBenchmarks: string[];
  candidates: PipelineCandidate[];
  scenesPerRun: Record<string, number>;
  robots?: RobotOption[];
  tasks?: PipelineTask[];
  estimates?: Estimates;
  jetsonReady?: boolean;
  /** Mở từ một dòng kịch bản (trang Kịch bản): nút icon thay cho nút chữ, form khóa robot / tác vụ / kịch bản. */
  benchDraft?: { robot_id: string; task_id: string; benchmark: string };
}) {
  const [open, setOpen] = useState(false);
  return (
    <>
      {benchDraft ? (
        <button
          type="button"
          onClick={() => setOpen(true)}
          title={`Chạy đánh giá trên bộ ${benchDraft.benchmark} (dev)`}
          aria-label={`Chạy đánh giá trên bộ ${benchDraft.benchmark} (dev)`}
          className="inline-flex size-8 items-center justify-center rounded-md border text-foreground hover:bg-muted"
        >
          <Play className="size-4" aria-hidden />
        </button>
      ) : (
        <Button kind="primary" onClick={() => setOpen(true)}>
          <Play className="size-4" aria-hidden />
          Bắt đầu đánh giá
        </Button>
      )}
      <Dialog open={open} onOpenChange={setOpen}>
        {/* Không có mô tả dưới tiêu đề: bỏ liên kết aria-describedby mặc định để Radix không cảnh báo. */}
        <DialogContent className="max-w-4xl grid-rows-[auto_minmax(0,1fr)]" aria-describedby={undefined}>
          <div className="pr-6">
            <DialogTitle>Bắt đầu lượt đánh giá (Pipeline)</DialogTitle>
          </div>
          <StartPipelineForm
            devBenchmarks={devBenchmarks}
            candidates={candidates}
            scenesPerRun={scenesPerRun}
            robots={robots}
            tasks={tasks}
            estimates={estimates}
            jetsonReady={jetsonReady}
            initialDraft={benchDraft}
            benchLocked={Boolean(benchDraft)}
            onClose={() => setOpen(false)}
          />
        </DialogContent>
      </Dialog>
    </>
  );
}
