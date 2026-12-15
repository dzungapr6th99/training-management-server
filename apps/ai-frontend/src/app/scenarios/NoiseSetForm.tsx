"use client";

import { ChevronDown, CircleHelp, LayoutGrid, Search } from "lucide-react";
import Link from "next/link";
import { useEffect, useMemo, useRef, useState } from "react";

import { Button, Notice, Tag } from "@/components/app";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { api, errorMessage } from "@/lib/api/client";
import { SUITES } from "@/lib/shelfSuites";
import { type TaskCapabilities, taskCapabilities } from "@/lib/taskCapabilities";
import { type RobotOption } from "@/lib/trainOptions";
import { cn } from "@/lib/utils";

import { GatewayEstimate } from "../GatewayEstimate";
import { RobotCard } from "../GatewayTrainForm";

/** Form gửi tới `/api/shelf-local/benchmarks`: chỉ tác vụ có kịch bản riêng (capability `local_fc`) sinh được. */
function hasScenarioSet(t?: { capabilities?: TaskCapabilities | null } | null): boolean {
  return taskCapabilities(t).eval_kind === "local_fc";
}

export type NoiseTask = {
  id: string;
  name: string;
  description?: string | null;
  robot_id: string | null;
  status: string | null;
  capabilities?: TaskCapabilities | null;
};
type Split = "dev" | "test";

const SELECTABLE_SUITES = SUITES.filter((s) => s.sim !== "no");
const DEFAULT_KEYS = SELECTABLE_SUITES.map((s) => s.key);

export function NoiseSetForm({
  canGenerate,
  nextVersion,
  existingSplits,
  robots = [],
  tasks = [],
  initialDraft,
  appliedPatch = null,
  inlineEstimate = false,
  onCancel,
}: {
  canGenerate: boolean;
  nextVersion: string;
  existingSplits: Record<string, { dev: boolean; test: boolean }>;
  robots?: RobotOption[];
  tasks?: NoiseTask[];
  initialDraft?: Record<string, unknown>;
  appliedPatch?: { version: number; patch: Record<string, unknown> } | null;
  inlineEstimate?: boolean;
  onCancel?: () => void;
}) {
  const [robotId, setRobotId] = useState(() => {
    if (typeof initialDraft?.robot_id === "string") return initialDraft.robot_id;
    const genTask = tasks.find(hasScenarioSet);
    return genTask?.robot_id ?? robots[0]?.id ?? "";
  });
  const robotTasks = tasks.filter((t) => t.robot_id === robotId && t.status !== "deprecated");
  const [taskId, setTaskId] = useState(() => {
    if (typeof initialDraft?.task_id === "string") return initialDraft.task_id;
    return tasks.find(hasScenarioSet)?.id ?? robotTasks[0]?.id ?? "";
  });
  const [version, setVersion] = useState(() =>
    typeof initialDraft?.version === "string" ? initialDraft.version : nextVersion,
  );
  const [split, setSplit] = useState<Split>(() => (initialDraft?.split === "test" ? "test" : "dev"));
  const [perSuite, setPerSuite] = useState(() =>
    typeof initialDraft?.per_suite === "number" && initialDraft.per_suite >= 2 ? initialDraft.per_suite : 20,
  );
  const [suitesOpen, setSuitesOpen] = useState(false);
  const [deckOpen, setDeckOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [enabledKeys, setEnabledKeys] = useState<string[]>(DEFAULT_KEYS);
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
  const [confirmed, setConfirmed] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [job, setJob] = useState<{ id: number; version: string; split: Split } | null>(null);

  const lastPatchVersion = useRef(0);
  useEffect(() => {
    if (!appliedPatch || appliedPatch.version === lastPatchVersion.current) return;
    lastPatchVersion.current = appliedPatch.version;
    const p = appliedPatch.patch;
    if (typeof p.robot_id === "string" && robots.some((r) => r.id === p.robot_id)) {
      pickRobot(p.robot_id);
    }
    if (typeof p.task_id === "string") {
      const t = tasks.find((x) => x.id === p.task_id);
      if (t) {
        if (t.robot_id) setRobotId(t.robot_id);
        setTaskId(t.id);
      }
    }
    if (typeof p.version === "string" && /^v\d+$/.test(p.version)) setVersion(p.version);
    if (p.split === "dev" || p.split === "test") setSplit(p.split);
    if (typeof p.per_suite === "number" && p.per_suite >= 2 && p.per_suite <= 200) setPerSuite(p.per_suite);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [appliedPatch]);

  const isShelfSupported = hasScenarioSet(tasks.find((t) => t.id === taskId));
  const genTask = tasks.find(hasScenarioSet);
  const genLabel = genTask ? [robots.find((r) => r.id === genTask.robot_id)?.name ?? genTask.robot_id, genTask.name].filter(Boolean).join(" · ") : null;
  const simSuites = enabledKeys.filter((k) => !k.startsWith("F"));
  const faultSuites = enabledKeys.filter((k) => k.startsWith("F"));
  const effectiveSimSuites = faultSuites.length > 0 && !simSuites.includes("E01") ? ["E01", ...simSuites] : simSuites;
  const estMinutes = Math.max(1, Math.round(Math.max(1, effectiveSimSuites.length) * perSuite * 1.2));
  const alreadyExists = Boolean(existingSplits[version]?.[split]);

  function pickRobot(id: string) {
    setRobotId(id);
    const list = tasks.filter((t) => t.robot_id === id && t.status !== "deprecated");
    setTaskId(list[0]?.id ?? "");
  }

  function toggleSuite(key: string) {
    if (key === "E01") return;
    setEnabledKeys((prev) => (prev.includes(key) ? prev.filter((k) => k !== key) : [...prev, key]));
  }

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    if (!canGenerate || !confirmed || busy || alreadyExists || !isShelfSupported || effectiveSimSuites.length === 0) return;
    setBusy(true);
    setError(null);
    const customSim = effectiveSimSuites.length < SELECTABLE_SUITES.filter((s) => !s.key.startsWith("F")).length;
    const res = await api
      .POST("/api/shelf-local/benchmarks", {
        body: {
          version,
          split,
          shelves: 1,
          per_suite: perSuite,
          suites: customSim ? effectiveSimSuites : [],
        },
      })
      .catch(() => ({ data: undefined, error: { detail: "Mất kết nối tới backend" } }));
    setBusy(false);
    if (res.error || !res.data) {
      setError(errorMessage(res.error, "Backend không nhận job"));
      return;
    }
    setJob({ id: res.data.id, version, split });
    setConfirmed(false);
  }

  return (
    <form onSubmit={submit} className="grid gap-4">
      {inlineEstimate ? (
        <GatewayEstimate
          inline
          lines={[
            {
              label: `Sinh kịch bản ${version} (${split})`,
              low: estMinutes,
              high: estMinutes,
              basis: `${effectiveSimSuites.length} suite × ${perSuite} cảnh khả thi (~1,2 phút/cảnh)`,
            },
          ]}
        />
      ) : null}

      {robots.length > 0 ? (
        <fieldset className="grid gap-1.5">
          <legend className="mb-1.5 text-sm font-medium">Robot</legend>
          <div className="grid grid-cols-3 gap-2 sm:grid-cols-4 lg:grid-cols-5">
            {deck.map((r, i) => (
              <div key={r.id} className={i >= 4 ? "hidden" : i === 3 ? "hidden lg:block" : i === 2 ? "hidden sm:block" : undefined}>
                <RobotCard r={r} n={r.n_datasets} on={robotId === r.id} onPick={pickRobot} />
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
      ) : null}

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
                  on={robotId === r.id}
                  onPick={(id) => {
                    pickRobot(id);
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

      {robotTasks.length > 0 ? (
        <fieldset className="grid gap-2">
          <legend className="mb-1 text-sm font-medium">Tác vụ</legend>
          <div className="grid gap-2 sm:grid-cols-2">
            {robotTasks.map((t) => {
              const on = taskId === t.id;
              const supported = hasScenarioSet(t);
              return (
                <label
                  key={t.id}
                  className={cn(
                    "flex cursor-pointer gap-2.5 rounded-lg border p-3 text-sm transition-colors hover:bg-muted/50",
                    on && "border-primary bg-primary/5",
                  )}
                >
                  <input
                    type="radio"
                    name="noise-task"
                    checked={on}
                    onChange={() => setTaskId(t.id)}
                    className="mt-0.5 accent-primary"
                  />
                  <span className="grid gap-1">
                    <span className="flex flex-wrap items-center gap-2 font-medium">
                      <span>{t.name}</span>
                      <Tag tone={supported ? "pass" : "neutral"}>
                        {supported ? "Hỗ trợ Kịch bản" : "Kiểm tra riêng"}
                      </Tag>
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
                    <span className="mono text-xs text-muted-foreground">{t.id}</span>
                  </span>
                </label>
              );
            })}
          </div>
        </fieldset>
      ) : null}

      {!isShelfSupported ? (
        <Notice tone="warn">
          Hiện tại chức năng sinh Kịch bản tự động mới hỗ trợ tác vụ có kịch bản riêng
          {genLabel ? <> (<strong>{genLabel}</strong>)</> : null}. Các tác vụ khác
          chạy kiểm tra trực tiếp qua luồng <Link href="/?mode=check">Kiểm tra một model</Link>.
        </Notice>
      ) : null}

      <div className="grid gap-4 rounded-xl border bg-muted/20 p-4 sm:grid-cols-3">
        <div className="grid min-w-0 content-start gap-1.5">
          <Label htmlFor="noise-version">Phiên bản</Label>
          <Input
            id="noise-version"
            className="mono w-full min-w-0"
            value={version}
            onChange={(e) => setVersion(e.target.value.trim())}
            pattern="v[0-9]+"
            title="Dạng v1, v2, v3..."
            required
          />
          <span className="break-all text-xs text-muted-foreground">
            {version || "<v1>"} · {split}
          </span>
        </div>
        <fieldset className="grid min-w-0 content-start gap-1.5">
          <legend className="mb-1 text-sm font-medium">Mục đích (split)</legend>
          <label className="flex items-center gap-2 text-sm">
            <input
              type="radio"
              name="noise-split"
              checked={split === "dev"}
              onChange={() => setSplit("dev")}
              className="accent-primary"
            />
            Dev (chạy thử)
          </label>
          <label className="flex items-center gap-2 text-sm">
            <input
              type="radio"
              name="noise-split"
              checked={split === "test"}
              onChange={() => setSplit("test")}
              className="accent-primary"
            />
            Final Test
          </label>
          <span className="text-xs text-muted-foreground">Final Test khóa cho nghiệm thu.</span>
        </fieldset>
        <div className="grid min-w-0 content-start gap-1.5">
          <Label htmlFor="noise-persuite">Số cảnh mỗi suite</Label>
          <Input
            id="noise-persuite"
            type="number"
            min={2}
            max={200}
            value={perSuite}
            onChange={(e) => setPerSuite(Number(e.target.value))}
            required
          />
          <span className="text-xs text-muted-foreground">
            {estMinutes < 60 ? `~${estMinutes} phút` : `~${(estMinutes / 60).toFixed(1)} giờ`} GPU ({effectiveSimSuites.length} suite)
          </span>
        </div>
      </div>

      <div className="rounded-xl border bg-muted/20">
        <button
          type="button"
          onClick={() => setSuitesOpen((v) => !v)}
          aria-expanded={suitesOpen}
          className="flex w-full items-center justify-between px-3.5 py-2.5 text-left text-sm font-medium hover:bg-muted/40"
        >
          <span>
            Tùy chọn các bộ thử nhiễu & Fault Injection{" "}
            <span className="font-normal text-muted-foreground">
              ({enabledKeys.length}/{SELECTABLE_SUITES.length} đang bật)
            </span>
          </span>
          <ChevronDown
            className={cn("size-4 text-muted-foreground transition-transform", suitesOpen && "rotate-180")}
            aria-hidden
          />
        </button>
        {suitesOpen ? (
          <div className="grid gap-2 border-t p-3 sm:grid-cols-2">
            {SUITES.map((s) => {
              const unsupported = s.sim === "no";
              const required = s.key === "E01";
              const checked = required || (!unsupported && enabledKeys.includes(s.key));
              return (
                <label
                  key={s.id}
                  className={cn(
                    "flex items-start gap-2 rounded-lg border bg-background/70 px-2.5 py-2 text-xs",
                    unsupported ? "cursor-not-allowed opacity-50" : required ? "cursor-default" : "cursor-pointer hover:bg-muted/40",
                  )}
                >
                  <input
                    type="checkbox"
                    disabled={unsupported || required}
                    checked={checked}
                    onChange={() => toggleSuite(s.key)}
                    className="mt-0.5 accent-primary"
                  />
                  <span className="grid gap-0.5">
                    <span className="font-medium">
                      <span className="mono">{s.id}</span> · {s.name}
                      {required ? <span className="ml-1.5 text-[11px] font-normal text-primary">(Bắt buộc)</span> : null}
                    </span>
                    <span className="text-muted-foreground">
                      {unsupported ? "Sim chưa hỗ trợ" : required ? "Mốc cảnh chuẩn & Early Stop" : (s.note ?? s.en)}
                    </span>
                  </span>
                </label>
              );
            })}
          </div>
        ) : null}
      </div>

      {alreadyExists ? (
        <Notice tone="warn">
          Phiên bản <span className="mono">{version}</span> đã có split <span className="mono">{split}</span> (không ghi
          đè). Hãy đổi sang phiên bản mới (vd. <span className="mono">{nextVersion}</span>) hoặc chọn split còn lại.
        </Notice>
      ) : null}

      <label className="flex cursor-pointer gap-3 rounded-lg border border-warning/40 bg-warning-soft p-3 text-sm">
        <input
          type="checkbox"
          checked={confirmed}
          onChange={(e) => setConfirmed(e.target.checked)}
          className="mt-0.5 accent-primary"
        />
        <span>
          Tôi xác nhận job dùng GPU của máy để sinh khoảng {effectiveSimSuites.length * perSuite} cảnh ({split}) trong
          Isaac Sim và cho expert kiểm chứng khả thi.
        </span>
      </label>

      {error ? <Notice tone="error">{error}</Notice> : null}
      {job ? (
        <Notice tone="info">
          Đã xếp job{" "}
          <Link href={`/jobs/${job.id}`} className="mono">
            #{job.id}
          </Link>{" "}
          sinh Kịch bản <span className="mono">{job.version}</span> ({job.split}).
        </Notice>
      ) : null}

      <div className="flex justify-end gap-2 border-t pt-3">
        {onCancel ? (
          <Button type="button" onClick={onCancel}>
            Đóng
          </Button>
        ) : null}
        <Button
          kind="primary"
          type="submit"
          disabled={
            !confirmed ||
            busy ||
            alreadyExists ||
            !isShelfSupported ||
            effectiveSimSuites.length === 0 ||
            !/^v\d+$/.test(version)
          }
        >
          {busy ? "Đang gửi…" : "Sinh kịch bản"}
        </Button>
      </div>
    </form>
  );
}
