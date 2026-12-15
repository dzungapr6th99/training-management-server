"use client";

import { CircleCheck, CircleHelp, CircleX, LoaderCircle } from "lucide-react";
import Link from "next/link";
import { useEffect, useState } from "react";

import { Button, Notice, Tag } from "@/components/app";
import { api } from "@/lib/api/client";
import { flowSteps, STEP, type CheckRun } from "@/lib/checks";
import { FLOW_TASK_LABEL, type FlowTask } from "@/lib/flow";
import { formatDateTime, modelHref } from "@/lib/format";
import { reviewHref } from "@/lib/review";
import { cn } from "@/lib/utils";

const POLL_MS = 5000;

const GATE1: Record<string, { label: string; tone: "fail" | "warn" | "neutral" }> = {
  fail: { label: "Không đạt", tone: "fail" },
  warn: { label: "Cảnh báo", tone: "warn" },
  skip: { label: "Chưa kiểm", tone: "neutral" },
};

const ICON = {
  running: { Icon: LoaderCircle, cls: "text-info animate-spin", border: "border-info/30" },
  ready: { Icon: CircleCheck, cls: "text-success", border: "border-success/40" },
  not_ready: { Icon: CircleX, cls: "text-danger", border: "border-danger/40" },
  needs_evidence: { Icon: CircleHelp, cls: "text-warning", border: "border-warning/45" },
} as const;

/**
 * Kết luận trước (người dùng đến, thấy kết quả), rồi bằng chứng: chuỗi kiểm, từng seed của test sim, kiểm tra kiểm tra tĩnh
 * không đạt kèm cách sửa, và quy trình kiểm tra đã dùng. Kết luận do backend tính; trang chỉ hỏi lại mỗi 5 giây khi còn đang kiểm.
 */
export function CheckView({ initial }: { initial: CheckRun }) {
  const [run, setRun] = useState(initial);
  const running = run.verdict.status === "running";

  useEffect(() => {
    if (!running) return;
    const timer = setInterval(async () => {
      const { data } = await api
        .GET("/api/checks/{check_id}", { params: { path: { check_id: run.id } } })
        .catch(() => ({ data: undefined }));
      if (data) setRun(data);
    }, POLL_MS);
    return () => clearInterval(timer);
  }, [running, run.id]);

  const v = run.verdict;
  const icon = ICON[v.status as keyof typeof ICON] ?? ICON.running;
  const sim = v.sim;
  const flow = run.test_flow;
  const bySeed = new Map((run.sim_seeds ?? []).map((s) => [s.seed, s]));
  const seedStart = flow.sim.seed_start ?? 100000;
  const seeds = Array.from({ length: flow.sim.episodes }, (_, i) => seedStart + i);
  const checks = run.gate1_checks ?? [];
  const blocking = [...checks.filter((c) => c.status === "fail"), ...checks.filter((c) => c.status === "warn" || c.status === "skip")];
  const passed = checks.filter((c) => c.status === "pass");
  const canReview = v.status === "ready" || v.status === "needs_evidence";

  return (
    <div className="grid gap-6">
      <p className="text-sm text-muted-foreground">
        <Link href={modelHref(run.model_id)} className="font-mono text-foreground">
          {run.model_id}
        </Link>{" "}
        · {FLOW_TASK_LABEL[run.task_id as FlowTask] ?? run.task_id} · quy trình “{flow.name}” v{flow.version} · bắt đầu{" "}
        {formatDateTime(run.created)}
      </p>

      <section aria-labelledby="verdict" className={cn("grid gap-3 rounded-2xl border-2 bg-card p-6", icon.border)}>
        <div className="flex items-center gap-3">
          <icon.Icon aria-hidden className={cn("size-8 shrink-0", icon.cls)} />
          <h2 id="verdict" className="m-0 text-2xl font-bold">
            {v.headline}
          </h2>
        </div>
        {v.reasons.length > 0 ? (
          <ul className="grid gap-1 pl-5 text-[15px] leading-relaxed">
            {v.reasons.map((r) => (
              <li key={r} className="list-disc">
                {r}
              </li>
            ))}
          </ul>
        ) : null}
        <div className="flex flex-wrap gap-2 pt-1">
          {canReview ? (
            <Button kind="primary" href={reviewHref(run.model_id)}>
              Gửi người duyệt
            </Button>
          ) : null}
          <Button href="/">Kiểm checkpoint khác</Button>
        </div>
      </section>

      <section aria-labelledby="chain" className="grid gap-2">
        <h2 id="chain" className="m-0 text-sm font-semibold text-muted-foreground">
          Chuỗi kiểm tra
        </h2>
        <ol className="grid gap-2">
          {v.steps.map((s, i) => {
            const st = STEP[s.status] ?? STEP.not_run;
            const job =
              s.key === "sim" ? run.simtest_job_id : s.key === "gate2" ? run.gate2_job_id : run.build_job_id;
            return (
              <li key={s.key} className="flex flex-wrap items-center gap-x-4 gap-y-1 rounded-xl border bg-card px-4 py-3 text-sm">
                <span className="min-w-48 font-semibold">
                  {i + 1} · {s.label}
                </span>
                <Tag tone={st.tone}>{st.label}</Tag>
                <span className="min-w-0 flex-1 text-muted-foreground">{s.summary}</span>
                {job ? <Link href={`/jobs/${job}`}>Job #{job}</Link> : null}
              </li>
            );
          })}
          <li className="flex flex-wrap items-center gap-x-4 gap-y-1 rounded-xl border bg-card px-4 py-3 text-sm">
            <span className="min-w-48 font-semibold">4 · Người duyệt</span>
            <Tag tone={canReview ? "review" : "neutral"}>{canReview ? "Chờ duyệt" : "Chờ"}</Tag>
            <span className="min-w-0 flex-1 text-muted-foreground">Ghi quyết định; không gửi lệnh nào tới robot</span>
          </li>
        </ol>
      </section>

      {checks.length > 0 ? (
        <section aria-labelledby="gate1" className="grid gap-2">
          <h2 id="gate1" className="m-0 text-sm font-semibold text-muted-foreground">
            Kiểm tra tĩnh · {passed.length}/{checks.length} kiểm qua
            {blocking.length > 0 ? ` · ${blocking.length} cần xem` : ""}
          </h2>
          {blocking.map((c) => {
            const st = GATE1[c.status] ?? GATE1.warn;
            const details = c.details ?? [];
            const matched = c.matched ?? [];
            return (
              <div key={c.name} className="grid gap-2 rounded-xl border bg-card px-4 py-3 text-sm">
                <div className="flex flex-wrap items-center gap-2">
                  <Tag tone={st.tone}>{st.label}</Tag>
                  <span className="font-semibold">{c.label}</span>
                  <span className="font-mono text-xs text-muted-foreground">{c.name}</span>
                </div>
                <p className="m-0">{c.summary ?? c.reason}</p>
                {details.length > 0 ? (
                  <ul className="m-0 grid gap-1 pl-5 text-muted-foreground">
                    {details.map((d) => (
                      <li key={d} className="list-disc">
                        {d}
                      </li>
                    ))}
                  </ul>
                ) : null}
                {matched.length > 0 ? (
                  <p className="m-0 text-xs text-muted-foreground">Đã khớp: {matched.join(" · ")}</p>
                ) : null}
                {c.next_step ? (
                  <p className="m-0 rounded-lg bg-muted/60 px-3 py-2">
                    <b>Cách sửa:</b> {c.next_step}
                  </p>
                ) : null}
              </div>
            );
          })}
          {passed.length > 0 ? (
            <details className="rounded-xl border bg-card px-4 py-3 text-sm">
              <summary className="cursor-pointer font-medium">{passed.length} kiểm qua</summary>
              <ul className="mt-2 mb-0 grid gap-1 pl-0">
                {passed.map((c) => (
                  <li key={c.name} className="flex flex-wrap gap-x-2">
                    <span className="min-w-56 font-medium">{c.label}</span>
                    <span className="text-muted-foreground">{c.summary ?? c.reason}</span>
                  </li>
                ))}
              </ul>
            </details>
          ) : null}
        </section>
      ) : null}

      {sim ? (
        <section aria-labelledby="seeds" className="grid gap-3 rounded-2xl border bg-card p-5">
          <h2 id="seeds" className="m-0 text-sm font-semibold">
            Test sim · {sim.passed} đạt, {sim.failed} hỏng, {sim.episodes - sim.done} chưa chạy
          </h2>
          <div
            className="flex flex-wrap gap-1.5"
            role="img"
            aria-label={`${flow.sim.episodes} seed: ${sim.passed} đạt, ${sim.failed} hỏng, ${sim.episodes - sim.done} chưa chạy`}
          >
            {seeds.map((seed) => {
              const s = bySeed.get(seed);
              return (
                <span
                  key={seed}
                  title={`seed ${seed}${s?.item ? ` · ${s.item}` : ""}: ${s ? (s.success ? "đạt" : "hỏng") : "chưa chạy"}`}
                  className={cn(
                    "grid size-7 place-items-center rounded-md text-xs font-bold",
                    !s && "border border-dashed border-muted-foreground/40",
                    s?.success && "bg-success text-white",
                    s && !s.success && "bg-danger-soft text-danger ring-1 ring-danger/40",
                  )}
                >
                  {s && !s.success ? "×" : ""}
                </span>
              );
            })}
          </div>
          {running && sim.decided !== "fail" ? (
            <p className="m-0 rounded-lg bg-muted/60 px-3 py-2 text-sm">
              Cần ≥ {flow.sim.min_pass}/{flow.sim.episodes}: còn được hỏng <b>{sim.fails_left}</b> lần.
              {flow.sim.early_stop ? ` Lần hỏng thứ ${flow.sim.episodes - flow.sim.min_pass + 1} thì dừng.` : ""}
            </p>
          ) : null}
          {sim.stopped_early ? (
            <p className="m-0 rounded-lg bg-muted/60 px-3 py-2 text-sm">
              Dừng sớm sau {sim.done}/{sim.episodes} lượt: không thể đạt {flow.sim.min_pass}/{flow.sim.episodes} nữa,
              không chạy {sim.episodes - sim.done} lượt còn lại.
            </p>
          ) : null}
        </section>
      ) : null}

      <section aria-labelledby="flow" className="grid gap-2 rounded-2xl border border-dashed p-5">
        <h2 id="flow" className="m-0 text-sm font-semibold">
          Quy trình kiểm tra đã dùng: {flow.name} v{flow.version}
        </h2>
        <ul className="grid gap-1 text-sm">
          {flowSteps(flow).map((l) => (
            <li key={l.name} className={cn("flex flex-wrap gap-x-2", !l.required && "text-muted-foreground")}>
              <span className="min-w-32 font-medium">{l.name}</span>
              <span>{l.text}</span>
            </li>
          ))}
        </ul>
      </section>

      <Notice tone="info">
        Test sim và kiểm tra trên thiết bị chạy trong sim (kiểm tra trên thiết bị: model trên Jetson, cảnh vẫn là sim). Đây là bằng chứng để người duyệt
        quyết định, không thay một lần thử trên robot thật.
      </Notice>
    </div>
  );
}
