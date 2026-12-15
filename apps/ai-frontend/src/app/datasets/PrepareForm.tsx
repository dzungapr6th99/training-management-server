"use client";

import { ChevronDown, CircleHelp, LayoutGrid, Search } from "lucide-react";
import Link from "next/link";
import { useEffect, useMemo, useRef, useState } from "react";

import { Notice, Tag } from "@/components/app";
import { useCopilot } from "@/components/CopilotProvider";
import { type Estimates, formatMinutes, generateEstimate } from "@/lib/estimates";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { FLOW_TASK_LABEL, type FlowTask } from "@/lib/flow";
import {
  checkRanges,
  DEFAULT_DEMOS,
  DEFAULT_THRESHOLD,
  generationHours,
  GROUPS,
  type GroupId,
  loadDraft,
  MAP_VERSION,
  type Preset,
  PRESETS,
  presetRanges,
  type Range,
  type Ranges,
  saveDraft,
  SHELF_TASK,
} from "@/lib/shelfScope";
import { type RobotOption } from "@/lib/trainOptions";
import { cn } from "@/lib/utils";

import { GatewayEstimate } from "../GatewayEstimate";
import { RobotCard } from "../GatewayTrainForm";
import { Axis, AxisLegend } from "./Axis";
import { GeneratePanel } from "./GeneratePanel";

const MIN_PER_EPISODE: Record<FlowTask, number> = { dual_orca_pick: 1.5, dual_orca_shop: 6 };

export type PrepareTask = {
  id: string;
  name: string;
  description?: string | null;
  robot_id?: string | null;
  status?: string | null;
  can_generate: boolean;
};

const card = (on: boolean) =>
  cn("flex cursor-pointer gap-3 rounded-lg border p-3 text-sm transition-colors hover:bg-muted/50", on && "border-primary bg-primary/5");

const SIM_TAG = { yes: ["pass", "Sim hỗ trợ"], partial: ["warn", "Sim hỗ trợ một phần"], no: ["neutral", "Sim chưa hỗ trợ"] } as const;

/**
 * Bước Chuẩn bị: chọn một preset phạm vi (mặc định Tiêu chuẩn), hoặc mở "Tùy chỉnh" để chỉnh bốn nhóm như đề xuất của
 * Đạt. Kèm số demo và ngưỡng tỉ lệ thành công chung (đặt trước khi train). Nháp giữ trong trình duyệt; nút sinh dataset tắt tới khi sim
 * có đủ bốn nhóm thay đổi cảnh.
 */
function NoiseHelpTip() {
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <button
          type="button"
          aria-label="Cách tiêm nhiễu hoạt động"
          className="grid size-5 place-items-center rounded-full text-muted-foreground hover:text-foreground"
        >
          <CircleHelp className="size-3.5" aria-hidden />
        </button>
      </TooltipTrigger>
      <TooltipContent side="right" className="max-w-72 p-3 text-xs leading-snug">
        <div className="space-y-1.5 text-left">
          <p className="m-0 font-semibold">Cách tiêm nhiễu (trục 0–100):</p>
          <p className="m-0">
            • <strong>50</strong> là cảnh chuẩn (không nhiễu). Càng xa 50 về 0 hoặc 100 thì nhiễu càng mạnh (hai cực đối lập, vd. tối ↔ chói, nhẹ ↔ nặng).
          </p>
          <p className="m-0">
            • Trong khoảng bạn chọn, sim pha <strong>20%</strong> cảnh chuẩn · <strong>50%</strong> nhiễu 1 nhóm · <strong>30%</strong> nhiễu 2 nhóm. Hai đầu 0–10 và 90–100 khóa cho Final Test.
          </p>
        </div>
      </TooltipContent>
    </Tooltip>
  );
}

export function PrepareForm({
  canGenerate,
  robots,
  tasks,
  initialDraft,
  onGpuEstimate,
  formId,
  onSubmitState,
  inlineEstimate = false,
  estimates,
  appliedPatch = null,
}: {
  canGenerate: boolean;
  robots: RobotOption[];
  tasks: PrepareTask[];
  initialDraft?: Record<string, unknown>;
  onGpuEstimate?: (label: string | null) => void;
  formId?: string;
  onSubmitState?: (s: { disabled: boolean; busy: boolean } | null) => void;
  inlineEstimate?: boolean;
  estimates?: Estimates;
  appliedPatch?: { version: number; patch: Record<string, unknown> } | null;
}) {
  const draftTask = typeof initialDraft?.task_id === "string" ? initialDraft.task_id : "";
  const draftRobot = draftTask
    ? (tasks.find((t) => t.id === draftTask)?.robot_id ?? "")
    : "";
  const defaultRobot = draftRobot || robots.find((r) => r.id === "franka_fr3")?.id || robots[0]?.id || "";
  const [robot, setRobot] = useState(defaultRobot);
  const robotTasks = useMemo(
    () => tasks.filter((t) => (!robot || t.robot_id === robot) && t.status !== "deprecated"),
    [tasks, robot],
  );
  const [taskId, setTaskId] = useState(() => {
    if (draftTask) return draftTask;
    const first = tasks.find((t) => (!defaultRobot || t.robot_id === defaultRobot) && t.status !== "deprecated");
    return first?.id ?? SHELF_TASK;
  });
  const [deckOpen, setDeckOpen] = useState(false);
  const [query, setQuery] = useState("");
  const deck = useMemo(
    () => (robot ? [robots.find((r) => r.id === robot), ...robots.filter((r) => r.id !== robot)].filter((r): r is RobotOption => Boolean(r)) : robots),
    [robots, robot],
  );
  const q = query.trim().toLowerCase();
  const found = useMemo(
    () => (q ? robots.filter((r) => `${r.name} ${r.id} ${r.kind ?? ""}`.toLowerCase().includes(q)) : robots),
    [robots, q],
  );

  function chooseRobot(id: string) {
    setRobot(id);
    const list = tasks.filter((t) => t.robot_id === id && t.status !== "deprecated");
    setTaskId(list[0]?.id ?? "");
  }

  const [name, setName] = useState(() =>
    typeof initialDraft?.name === "string"
      ? initialDraft.name
      : typeof initialDraft?.set_name === "string"
        ? initialDraft.set_name
        : "",
  );
  const [seedRange, setSeedRange] = useState<"train" | "validation">(() =>
    initialDraft?.seed_range === "validation" ? "validation" : "train",
  );
  const [dartPct, setDartPct] = useState(30);
  const [randomize, setRandomize] = useState(() => Boolean(initialDraft?.randomize));
  const [preset, setPreset] = useState<Preset["id"] | "custom">(() => {
    const p = initialDraft?.preset;
    return p === "narrow" || p === "standard" || p === "wide" || p === "custom" ? p : "standard";
  });
  const [ranges, setRanges] = useState<Ranges>(() => ({
    visual: {
      lo: Number(initialDraft?.visual_lo ?? 25),
      hi: Number(initialDraft?.visual_hi ?? 75),
    },
    spatial: {
      lo: Number(initialDraft?.spatial_lo ?? 25),
      hi: Number(initialDraft?.spatial_hi ?? 75),
    },
    physical: {
      lo: Number(initialDraft?.physical_lo ?? 25),
      hi: Number(initialDraft?.physical_hi ?? 75),
    },
    geometry: {
      lo: Number(initialDraft?.geometry_lo ?? 25),
      hi: Number(initialDraft?.geometry_hi ?? 75),
    },
  }));
  const [demos, setDemos] = useState(() =>
    typeof initialDraft?.demos === "number" && initialDraft.demos >= 10 ? initialDraft.demos : DEFAULT_DEMOS,
  );
  const [open, setOpen] = useState(false);
  const [loaded, setLoaded] = useState(false);

  useEffect(() => {
    if (!initialDraft || Object.keys(initialDraft).length === 0) {
      const d = loadDraft();
      if (d) {
        setPreset(d.preset);
        setRanges(d.ranges);
        setDemos(d.demos);
        setOpen(d.preset === "custom");
      }
    }
    setLoaded(true);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const lastPatchVersion = useRef(0);
  const { agent } = useCopilot();
  const effectiveAppliedPatch = appliedPatch ?? agent.appliedPatch;
  useEffect(() => {
    if (!effectiveAppliedPatch || effectiveAppliedPatch.version === lastPatchVersion.current) return;
    lastPatchVersion.current = effectiveAppliedPatch.version;
    const p = effectiveAppliedPatch.patch;
    if (typeof p.robot_id === "string" && robots.some((r) => r.id === p.robot_id)) {
      chooseRobot(p.robot_id);
    }
    if (typeof p.task_id === "string") {
      const t = tasks.find((x) => x.id === p.task_id);
      if (t) {
        if (t.robot_id) setRobot(t.robot_id);
        setTaskId(t.id);
      }
    }
    if (typeof p.name === "string") setName(p.name);
    else if (typeof p.set_name === "string") setName(p.set_name);
    if (p.seed_range === "train" || p.seed_range === "validation") setSeedRange(p.seed_range);
    if (typeof p.demos === "number" && p.demos >= 10) setDemos(p.demos);
    if (typeof p.randomize === "boolean") setRandomize(p.randomize);
    if (p.preset === "narrow" || p.preset === "standard" || p.preset === "wide") {
      const foundPreset = PRESETS.find((x) => x.id === p.preset);
      if (foundPreset?.range) {
        setPreset(foundPreset.id);
        setRanges(presetRanges(foundPreset.range));
        setOpen(false);
      }
    } else if (p.preset === "custom") {
      setPreset("custom");
      setOpen(true);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [effectiveAppliedPatch]);

  useEffect(() => {
    if (loaded) saveDraft({ preset, ranges, demos, threshold: DEFAULT_THRESHOLD });
  }, [loaded, preset, ranges, demos]);

  const isShelf = !taskId || taskId === SHELF_TASK;
  const isFlow = taskId in FLOW_TASK_LABEL;
  const canGenTask = isShelf || isFlow;
  const estHours = isFlow
    ? ((demos / 2) * MIN_PER_EPISODE[taskId as FlowTask]) / 60
    : generationHours(demos);
  const estMinutes = Math.max(1, Math.round(estHours * 60));
  const estLines = useMemo(
    () =>
      generateEstimate(
        estimates,
        taskId || SHELF_TASK,
        demos,
        estMinutes,
        isFlow
          ? `${demos} episode ÷ 2 worker × ${MIN_PER_EPISODE[taskId as FlowTask]} phút/episode (ước tính mặc định)`
          : `${demos} demo thành công (~24s/seed, ước tính mặc định)`,
      ),
    [estimates, taskId, demos, estMinutes, isFlow],
  );

  useEffect(() => {
    if (!onGpuEstimate) return;
    if (!canGenTask) {
      onGpuEstimate(null);
      return;
    }
    const line = estLines[0];
    if (line?.low != null && line?.high != null) {
      onGpuEstimate(formatMinutes(line.low, line.high));
      return;
    }
    onGpuEstimate(estHours < 1 ? `~${Math.round(estHours * 60)} phút` : `~${estHours.toFixed(1)} giờ`);
  }, [onGpuEstimate, canGenTask, estHours, estLines]);

  useEffect(() => {
    if (!canGenTask) onSubmitState?.(null);
  }, [onSubmitState, canGenTask]);

  const issues = useMemo(() => checkRanges(ranges), [ranges]);
  const errors = issues.filter((i) => i.level === "error");
  const demosOk = Number.isInteger(demos) && demos >= 10;

  function choose(p: Preset) {
    if (!p.range) return;
    setPreset(p.id);
    setRanges(presetRanges(p.range));
    setOpen(false);
  }

  function chooseCustom() {
    setPreset("custom");
    setOpen(true);
  }

  function setGroupRange(g: GroupId, next: Range) {
    setPreset("custom");
    setRanges((r) => ({ ...r, [g]: next }));
  }

  const uniform = GROUPS.every((g) => ranges[g.id].lo === ranges.visual.lo && ranges[g.id].hi === ranges.visual.hi);
  const summary = uniform
    ? `Biên độ ${ranges.visual.hi - ranges.visual.lo}% (${ranges.visual.lo}–${ranges.visual.hi})`
    : "Biên độ riêng từng nhóm";

  return (
    <div className="grid gap-6">
      {inlineEstimate && canGenTask ? <GatewayEstimate inline lines={estLines} /> : null}
      {robots.length ? (
        <fieldset className="grid gap-1.5">
          <legend className="mb-1.5 text-sm font-medium">Robot</legend>
          <div className="grid grid-cols-3 gap-2 sm:grid-cols-4 lg:grid-cols-5">
            {deck.map((r, i) => (
              <div key={r.id} className={i >= 4 ? "hidden" : i === 3 ? "hidden lg:block" : i === 2 ? "hidden sm:block" : undefined}>
                <RobotCard r={r} n={r.n_datasets} on={robot === r.id} onPick={chooseRobot} />
              </div>
            ))}
            <button
              type="button"
              onClick={() => setDeckOpen(true)}
              className="flex min-h-32 flex-col items-center justify-center gap-1 rounded-xl border bg-muted/30 p-2 text-center text-sm transition-colors hover:bg-muted/60"
            >
              <LayoutGrid className="size-6 text-muted-foreground" aria-hidden />
              <span className="font-medium">Xem tất cả</span>
              <span className="text-xs text-muted-foreground">{deck.length} robot</span>
            </button>
          </div>
        </fieldset>
      ) : (
        <Notice tone="warn">Chưa tải được danh sách robot từ backend (kiểm tra BACKEND_URL).</Notice>
      )}

      <Dialog open={deckOpen} onOpenChange={setDeckOpen}>
        <DialogContent>
          <div className="grid gap-3">
            <div className="grid gap-1">
              <DialogTitle>Chọn robot</DialogTitle>
              <DialogDescription>Chọn thân robot để xem các tác vụ tương ứng.</DialogDescription>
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
                  n={r.n_datasets}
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

      <fieldset className="grid gap-1.5">
        <legend className="mb-1.5 text-sm font-medium">Tác vụ</legend>
        {robotTasks.length === 0 ? (
          <Notice tone="info">
            Robot này chưa có tác vụ. Thêm ở trang <Link href="/tasks/new">Tác vụ</Link> hoặc{" "}
            <Link href="/workflow?view=datasets&import=1">nhập dataset từ Hugging Face</Link>.
          </Notice>
        ) : (
          <div className="grid gap-2 sm:grid-cols-2">
            {robotTasks.map((t) => {
              const on = taskId === t.id;
              return (
                <label key={t.id} className={card(on)}>
                  <input
                    type="radio"
                    name="prepare-task"
                    checked={on}
                    onChange={() => setTaskId(t.id)}
                    className="mt-0.5 accent-primary"
                  />
                  <span className="grid gap-0.5">
                    <span className="flex flex-wrap items-center gap-2 font-medium">
                      <span>{t.name}</span>
                      {t.can_generate ? <Tag tone="pass">Sinh sim</Tag> : <Tag tone="neutral">Tải lên</Tag>}
                      {t.description ? (
                        <Tooltip>
                          <TooltipTrigger asChild>
                            <span
                              role="img"
                              aria-label="Mô tả tác vụ"
                              onClick={(e) => {
                                e.preventDefault();
                                e.stopPropagation();
                              }}
                              className="inline-flex shrink-0 text-muted-foreground hover:text-foreground"
                            >
                              <CircleHelp className="size-3.5" aria-hidden />
                            </span>
                          </TooltipTrigger>
                          <TooltipContent className="max-w-xs text-xs font-normal leading-relaxed">
                            {t.description}
                          </TooltipContent>
                        </Tooltip>
                      ) : null}
                    </span>
                  </span>
                </label>
              );
            })}
          </div>
        )}
      </fieldset>

      {!canGenTask ? (
        <Notice tone="info">
          Tác vụ <span className="font-mono">{taskId}</span> chưa có trình sinh dữ liệu tự động trong sim. Bạn có thể{" "}
          <Link href="/workflow?view=datasets&import=1">nhập dataset LeRobot v3 từ Hugging Face</Link> rồi chuyển sang bước{" "}
          <Link href="/train">Huấn luyện</Link>.
        </Notice>
      ) : (
        <>
          <div className="grid gap-4 rounded-xl border bg-muted/20 p-4 sm:grid-cols-3">
            <div className="grid min-w-0 content-start gap-1.5">
              <Label htmlFor="set-name">Tên bộ dataset</Label>
              <Input
                id="set-name"
                className="mono w-full min-w-0"
                value={name}
                onChange={(e) => setName(e.target.value)}
                pattern="[A-Za-z0-9][A-Za-z0-9_\-]{0,39}"
                title="Chữ, số, _ hoặc -; bắt đầu bằng chữ hoặc số"
                placeholder={isShelf ? "grip_v2" : "v1"}
              />
              <span className="break-all text-xs text-muted-foreground">
                {isShelf ? `franka_shelf_${name || "<tên>"}` : `${taskId}_${name || "<tên>"}_all`}
              </span>
            </div>
            <fieldset className="grid min-w-0 content-start gap-1.5">
              <legend className="mb-1 text-sm font-medium">Loại dataset (dải seed)</legend>
              <label className="flex items-center gap-2 text-sm">
                <input
                  type="radio"
                  name="seed-range"
                  checked={seedRange === "train"}
                  onChange={() => setSeedRange("train")}
                  className="accent-primary"
                />
                Train (0–39 999)
              </label>
              <label className="flex items-center gap-2 text-sm">
                <input
                  type="radio"
                  name="seed-range"
                  checked={seedRange === "validation"}
                  onChange={() => setSeedRange("validation")}
                  className="accent-primary"
                />
                Validation (50 000+)
              </label>
              <span className="text-xs text-muted-foreground">
                100 000+ khóa cho Final Test.
              </span>
            </fieldset>
            <div className="grid content-start gap-1.5">
              <Label htmlFor="demos">Số demo thành công</Label>
              <Input
                id="demos"
                type="number"
                min={10}
                step={10}
                value={demos}
                onChange={(e) => setDemos(Number(e.target.value))}
                className="tabular-nums"
              />
              <span className="text-xs text-muted-foreground">
                ~{estHours < 1 ? `${Math.round(estHours * 60)} phút` : `${estHours.toFixed(1)} giờ`} GPU
                {isFlow ? " (2 worker)" : " (~24s/seed)"}.
              </span>
              {!demosOk ? <span className="inline-error text-xs">Cần ít nhất 10 demo.</span> : null}
            </div>
          </div>

          {isFlow ? (
            <div className="grid gap-4 rounded-xl border p-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <div className="text-sm font-medium">Tỉ lệ nhiễu DART (2 worker)</div>
                  <div className="text-xs text-muted-foreground">
                    Mỗi worker sinh {Math.max(1, Math.round((demos / 2) * (1 - dartPct / 100)))} episode sạch +{" "}
                    {Math.round((demos / 2) * (dartPct / 100))} episode DART
                  </div>
                </div>
                <div className="flex items-center gap-3">
                  <input
                    type="range"
                    min={0}
                    max={60}
                    step={5}
                    value={dartPct}
                    onChange={(e) => setDartPct(Number(e.target.value))}
                    className="w-40 accent-primary"
                  />
                  <span className="text-xs font-medium tabular-nums">
                    {100 - dartPct}% sạch · {dartPct}% DART
                  </span>
                </div>
              </div>
              {taskId === "dual_orca_shop" ? (
                <label className="flex items-center gap-2 text-sm">
                  <input
                    type="checkbox"
                    checked={randomize}
                    onChange={(e) => setRandomize(e.target.checked)}
                    className="accent-primary"
                  />
                  Domain randomization (ánh sáng, màu quầy / khay, vị trí camera đầu)
                </label>
              ) : null}
            </div>
          ) : (
            <>
              <fieldset className="grid gap-1.5">
        <legend className="mb-1.5 flex items-center gap-1.5 text-sm font-medium">
          <span>Biên độ biến thiên (nhiễu cảnh)</span>
          <NoiseHelpTip />
        </legend>
        <div className="grid gap-2 sm:grid-cols-2 xl:grid-cols-4">
          {PRESETS.map((p) => {
            const on = preset === p.id;
            return (
              <label key={p.id} className={card(on)}>
                <input
                  type="radio"
                  name="scope-preset"
                  checked={on}
                  onChange={() => choose(p)}
                  className="mt-0.5 accent-primary"
                />
                <span className="grid gap-0.5">
                  <span className="font-medium">{p.name}</span>
                  <span className="text-xs tabular-nums">
                    {p.range ? (
                      <span className="font-medium text-foreground">
                        Biên độ {p.range.hi - p.range.lo}% ({p.range.lo}–{p.range.hi})
                      </span>
                    ) : null}
                  </span>
                  <span className="text-xs text-muted-foreground">{p.when}</span>
                </span>
              </label>
            );
          })}
          <label className={card(preset === "custom")}>
            <input
              type="radio"
              name="scope-preset"
              checked={preset === "custom"}
              onChange={chooseCustom}
              className="mt-0.5 accent-primary"
            />
            <span className="grid gap-0.5">
              <span className="font-medium">Tùy chỉnh</span>
              <span className="text-xs font-medium text-foreground">Kéo từng nhóm riêng</span>
              <span className="text-xs text-muted-foreground">Chỉnh biên độ cho 4 nhóm nhiễu</span>
            </span>
          </label>
        </div>
        <p className="m-0 text-xs text-muted-foreground">
          Trong khoảng đã chọn, sim pha 20% cảnh chuẩn · 50% nhiễu 1 nhóm · 30% nhiễu 2 nhóm. Hai đầu 0–10 và 90–100 khóa cho Final Test.
        </p>
      </fieldset>

      {preset === "custom" ? (
        <div className="rounded-xl border">
        <button
          type="button"
          onClick={() => setOpen(!open)}
          aria-expanded={open}
          aria-controls="scope-custom"
          className="flex w-full items-center justify-between gap-3 px-4 py-3 text-left text-sm"
        >
          <span>
            <span className="font-medium">Tùy chỉnh từng nhóm</span>
            <span className="block text-xs text-muted-foreground">
              Cho người đã quen: chỉnh khoảng huấn luyện riêng cho bốn nhóm thay đổi cảnh ({MAP_VERSION})
            </span>
          </span>
          <span className="flex items-center gap-2">
            {preset === "custom" ? <Tag tone="info">Đang dùng</Tag> : null}
            <ChevronDown className={cn("size-4 transition-transform", open && "rotate-180")} aria-hidden />
          </span>
        </button>
        {open ? (
          <div id="scope-custom" className="grid gap-4 border-t px-4 py-4">
            <AxisLegend />
            {GROUPS.map((g) => {
              const r = ranges[g.id];
              const [tone, label] = SIM_TAG[g.sim];
              const mine = issues.filter((i) => i.group === g.id);
              return (
                <div key={g.id} className="grid gap-2">
                  <div className="flex flex-wrap items-baseline justify-between gap-2">
                    <span className="text-sm font-medium">
                      {g.name} <span className="font-normal text-muted-foreground">· {g.suites}</span>
                    </span>
                    <Tag tone={tone}>{label}</Tag>
                  </div>
                  <p className="m-0 text-xs text-muted-foreground">
                    {g.what}. {g.simNote}
                  </p>
                  <Axis r={r} onChange={(next) => setGroupRange(g.id, next)} />
                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-muted-foreground tabular-nums">
                    <span>
                      Biên độ <strong className="text-foreground">{Math.round(r.hi - r.lo)}%</strong> · khoảng {r.lo}–{r.hi}
                    </span>
                    <span>Kéo hai đầu tròn hoặc kéo thanh xanh</span>
                  </div>
                  {mine.map((i) => (
                    <span key={i.text} className={cn("text-xs", i.level === "error" ? "inline-error" : "text-warning")}>
                      {i.text}
                    </span>
                  ))}
                </div>
              );
            })}
          </div>
        ) : null}
        </div>
      ) : null}
            </>
          )}

      <div className="grid gap-3 rounded-xl border bg-card p-4 shadow-xs">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h2 className="m-0 text-base font-semibold">Tóm tắt</h2>
          <span className="text-xs text-muted-foreground">Nháp lưu trong trình duyệt này</span>
        </div>
        <dl className="m-0 grid gap-x-6 gap-y-1 text-sm sm:grid-cols-[max-content_1fr]">
          <dt className="text-muted-foreground">Robot</dt>
          <dd className="m-0">{robots.find((r) => r.id === robot)?.name ?? (robot || "—")}</dd>
          <dt className="text-muted-foreground">Tác vụ</dt>
          <dd className="m-0">{tasks.find((t) => t.id === taskId)?.name ?? (taskId || "—")}</dd>
          <dt className="text-muted-foreground">Dataset</dt>
          <dd className="m-0 font-mono text-xs">
            {isShelf ? `franka_shelf_${name || "<tên>"}` : `${taskId}_${name || "<tên>"}_all`} ·{" "}
            {seedRange === "train" ? "Train (0–39 999)" : "Validation (50 000+)"}
          </dd>
          <dt className="text-muted-foreground">Pha nhiễu</dt>
          <dd className="m-0">
            {isFlow
              ? `${100 - dartPct}% sạch · ${dartPct}% DART${taskId === "dual_orca_shop" && randomize ? " · domain randomization" : ""}`
              : `${preset === "custom" ? "Tùy chỉnh" : PRESETS.find((p) => p.id === preset)?.name} · ${summary} · 20% chuẩn (mức 50) / 50% 1 nhóm / 30% 2 nhóm`}
          </dd>
          <dt className="text-muted-foreground">Dữ liệu</dt>
          <dd className="m-0 tabular-nums">
            {seedRange === "train"
              ? `${demos} demo thành công`
              : `${demos} demo thành công (dải seed 50 000+)`}
          </dd>
        </dl>
        {isShelf && errors.length ? (
          <Notice tone="error">
            {errors.length} lỗi phạm vi: mở “Tùy chỉnh từng nhóm” để sửa.
          </Notice>
        ) : null}
        <p className="m-0 text-xs text-muted-foreground">
          {isFlow
            ? "Hai worker Isaac chạy song song; mỗi worker ghi episode sạch rồi episode có nhiễu DART."
            : "Mỗi demo rút giá trị trong khoảng đã chọn quanh mức chuẩn 50 (càng xa 50 nhiễu càng mạnh). Nhóm Kích thước chưa áp dụng trong sim: khoảng được ghi lại, cảnh giữ cố định."}
        </p>
        <GeneratePanel
          canGenerate={canGenerate}
          taskId={taskId || SHELF_TASK}
          name={name}
          seedRange={seedRange}
          ranges={ranges}
          demos={demos}
          preset={preset}
          dartPct={dartPct}
          randomize={randomize}
          hoursOverride={estHours}
          blocked={(isShelf && errors.length > 0) || !demosOk}
          formId={formId}
          onSubmitState={onSubmitState}
        />
      </div>
        </>
      )}
    </div>
  );
}
