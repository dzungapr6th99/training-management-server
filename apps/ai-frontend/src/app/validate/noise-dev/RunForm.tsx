"use client";

import Link from "next/link";
import { useEffect, useState } from "react";

import { Button, Notice } from "@/components/app";
import { useCopilot } from "@/components/CopilotProvider";
import { api, errorMessage } from "@/lib/api/client";
import { BASELINE_MODELS, isBaselineModel } from "@/lib/shelfSuites";

const ALL_SUITES = ["E01", "E02", "E04", "E07", "E08", "E09", "C1", "C2"];
/** Fault injection (như dev): chạy lại kịch bản E01 qua PerturbProxy; cần checkpoint vì expert không đi qua policy server. */
const FAULT_SUITES = [
  { id: "F01", name: "Trễ điều khiển" },
  { id: "F02", name: "Mờ & nhiễu camera" },
  { id: "F03", name: "Nhiễu khớp & hành động" },
  { id: "F04", name: "Câu lệnh rỗng" },
];
/** Bài test tư thế vật: chạy lại kịch bản E01, sim đổi tư thế vật đích; chỉ cảnh báo. Không chọn sẵn (tick thêm khi cần).
 * P02 (lộn xộn) chỉ có ở Final Test. */
const POSE_SUITES = [{ id: "P01", name: "Tư thế vật đích (nghiêng có điểm tựa, xoay trong giới hạn kẹp)" }];

/** Chạy screening (job GPU) hoặc tạo kịch bản; backend kiểm lại mọi thứ (cổng 1, split dev, kịch bản có sẵn). */
export function RunForm({
  benchmarks,
  candidates,
  initialModel,
  initialVersion,
  initialSuites,
  initialTrials,
  initialThreshold,
  bare = false,
}: {
  benchmarks: { version: string; suites: { suite: string; feasible: number }[] }[];
  candidates: { id: string; label: string }[];
  initialModel?: string;
  initialVersion?: string;
  initialSuites?: string[];
  initialTrials?: number;
  initialThreshold?: number;
  /** Trong modal đã có tiêu đề: bỏ viền thẻ và tiêu đề riêng. */
  bare?: boolean;
}) {
  const { agent } = useCopilot();
  const [version, setVersion] = useState(
    benchmarks.some((b) => b.version === initialVersion) ? initialVersion! : benchmarks.at(-1)?.version ?? "v1",
  );
  const bench = benchmarks.find((b) => b.version === version);
  const suitesHere = bench?.suites.map((s) => s.suite) ?? [];
  const [model, setModel] = useState(initialModel && candidates.some((c) => c.id === initialModel) ? initialModel : (candidates[0]?.id ?? ""));
  const [threshold, setThreshold] = useState(
    initialThreshold && initialThreshold > 0 && initialThreshold < 1 ? initialThreshold * 100 : 80,
  );
  const [trials, setTrials] = useState(
    Number.isInteger(initialTrials) && initialTrials! >= 1 && initialTrials! <= 100 ? initialTrials! : 20,
  );
  const [oodTrials, setOodTrials] = useState(20); // spec 009: phần ngoài khoảng train, chỉ cảnh báo
  const isCheckpoint = Boolean(model) && !isBaselineModel(model); // expert và baseline BT: không qua policy server
  const ood = isCheckpoint ? oodTrials : 0; // OOD so với khoảng train của checkpoint: expert / baseline không có
  const [rounds, setRounds] = useState(true); // spec 009: vòng 10 lần, dừng suite rõ ràng dưới ngưỡng
  const [endAtHandover, setEndAtHandover] = useState(false); // chỉ sàng lọc; Final Test luôn chạy đủ
  const [suites, setSuites] = useState<string[]>(() => {
    const available = [...(suitesHere.length ? suitesHere : ALL_SUITES), ...FAULT_SUITES.map((f) => f.id)];
    const selected = initialSuites?.filter((suite) => available.includes(suite) || POSE_SUITES.some((p) => p.id === suite));
    return initialSuites ? selected ?? [] : available;
  });
  const sent = isCheckpoint ? suites : suites.filter((s) => !s.startsWith("F")); // expert / baseline: không có fault injection
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [job, setJob] = useState<number | null>(null);
  const pendingProposal = agent.screeningProposal;
  useEffect(() => {
    if (!pendingProposal) return;
    const config = pendingProposal.config;
    if (config.model !== initialModel) return;
    agent.clearScreeningProposal(pendingProposal.version);
    const checkpoint = candidates.find((c) => c.id === config.model);
    const benchmark = benchmarks.find((b) => b.version === (config.version ?? version));
    if (!checkpoint || !benchmark) {
      setSuites([]);
      setError("Checkpoint hoặc bộ Dev trong đề xuất chưa khả dụng. Hãy kiểm tra lại.");
      return;
    }
    setModel(checkpoint.id);
    setVersion(benchmark.version);
    if (config.suites) {
      const available = new Set([
        ...benchmark.suites.map((s) => s.suite),
        ...FAULT_SUITES.map((s) => s.id),
        ...POSE_SUITES.map((s) => s.id),
      ]);
      if (config.suites.some((suite) => !available.has(suite))) {
        setSuites([]);
        setError("Bộ Dev chưa hỗ trợ các suite trong đề xuất. Hãy chọn lại suite.");
        return;
      }
      setSuites(config.suites);
    }
    if (config.trials !== undefined) setTrials(config.trials);
    if (config.threshold !== undefined) setThreshold(config.threshold * 100);
    setError(null);
    // Apply each proposal once, including updates on the same page.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pendingProposal, initialModel]);

  async function run() {
    setBusy(true);
    setError(null);
    const { data, error: err } = await api
      .POST("/api/shelf-local/screening", {
        body: {
          version,
          split: "dev",
          model_id: model || null,
          threshold: threshold / 100,
          trials_per_suite: trials,
          ood_trials_per_suite: ood,
          suites: sent,
          rounds,
          end_at_handover: isCheckpoint && endAtHandover,
          early_stop_e01: false, // form này đã dừng theo vòng (rounds); dừng sớm theo E01 chỉ bật từ Pipeline
        },
      })
      .catch(() => ({ data: undefined, error: { detail: "Mất kết nối tới backend" } }));
    setBusy(false);
    if (err || !data) setError(errorMessage(err));
    else setJob(data.id);
  }

  const toggle = (s: string) => setSuites((xs) => (xs.includes(s) ? xs.filter((x) => x !== s) : [...xs, s]));
  const oodSuites = ood
    ? sent.filter((s) => !s.startsWith("F") && !s.startsWith("P") && s !== "E01" && s !== "E09").length
    : 0;
  const total = sent.length * trials + oodSuites * ood;
  const minutes = Math.round((total * 30) / 60);

  return (
    <section aria-labelledby="run-h" className={bare ? "" : "rounded-xl border bg-card p-5"}>
      {bare ? null : (
        <h2 id="run-h" className="mb-4 text-base font-semibold">
          Chạy screening
        </h2>
      )}
      <div className="grid gap-4 sm:grid-cols-2">
        <label className="grid gap-1.5 text-sm font-medium">
          Checkpoint
          <select
            value={model}
            onChange={(e) => setModel(e.target.value)}
            className="h-10 rounded-md border bg-background px-3 font-normal"
          >
            {candidates.map((c) => (
              <option key={c.id} value={c.id}>
                {c.label}
              </option>
            ))}
            <option value="">Expert (mốc so sánh)</option>
            {BASELINE_MODELS.map((b) => (
              <option key={b.id} value={b.id}>
                {b.label}
              </option>
            ))}
          </select>
        </label>
        <label className="grid gap-1.5 text-sm font-medium">
          Kịch bản (dev)
          <select
            value={version}
            onChange={(e) => setVersion(e.target.value)}
            className="h-10 rounded-md border bg-background px-3 font-normal"
          >
            {benchmarks.map((b) => (
              <option key={b.version} value={b.version}>
                {b.version} · {b.suites.map((s) => `${s.suite} ${s.feasible}`).join(", ")}
              </option>
            ))}
            {benchmarks.length === 0 ? <option value="v1">v1 (chưa có, job sẽ tự sinh kịch bản)</option> : null}
          </select>
        </label>
        <label className="grid gap-1.5 text-sm font-medium">
          Ngưỡng (%)
          <input
            type="number"
            min={1}
            max={99}
            value={threshold}
            onChange={(e) => setThreshold(Number(e.target.value))}
            className="h-10 rounded-md border bg-background px-3 font-normal"
          />
        </label>
        <label className="grid gap-1.5 text-sm font-medium">
          Trial mỗi bộ thử
          <input
            type="number"
            min={1}
            max={100}
            value={trials}
            onChange={(e) => setTrials(Number(e.target.value))}
            className="h-10 rounded-md border bg-background px-3 font-normal"
          />
        </label>
        <label className={`grid gap-1.5 text-sm font-medium ${isCheckpoint ? "" : "opacity-50"}`}>
          Trial ngoài khoảng (OOD) mỗi bộ thử
          <input
            type="number"
            min={0}
            max={100}
            value={ood}
            disabled={!isCheckpoint}
            onChange={(e) => setOodTrials(Number(e.target.value))}
            className="h-10 rounded-md border bg-background px-3 font-normal"
          />
          <span className="text-xs font-normal text-muted-foreground">
            Chỉ cảnh báo, không đổi kết luận. {isCheckpoint ? "" : "Cần chọn checkpoint (OOD so với khoảng train của nó)."}
          </span>
        </label>
      </div>
      <fieldset className="mt-4">
        <legend className="mb-2 text-sm font-medium">Bộ thử</legend>
        <div className="flex flex-wrap gap-3 text-sm">
          {ALL_SUITES.map((s) => (
            <label key={s} className="flex items-center gap-1.5">
              <input type="checkbox" checked={suites.includes(s)} onChange={() => toggle(s)} />
              <span className="font-mono">{s}</span>
            </label>
          ))}
        </div>
      </fieldset>
      <fieldset className="mt-4" disabled={!isCheckpoint}>
        <legend className="mb-2 text-sm font-medium">
          Fault injection{" "}
          <span className="font-normal text-muted-foreground">· chạy lại các cảnh chuẩn qua proxy chèn lỗi{isCheckpoint ? "" : " (cần chọn checkpoint)"}</span>
        </legend>
        <div className={`flex flex-wrap gap-3 text-sm ${isCheckpoint ? "" : "opacity-50"}`}>
          {FAULT_SUITES.map((f) => (
            <label key={f.id} className="flex items-center gap-1.5">
              <input type="checkbox" checked={suites.includes(f.id)} onChange={() => toggle(f.id)} />
              <span className="font-mono">{f.id}</span>
              <span className="text-muted-foreground">{f.name}</span>
            </label>
          ))}
        </div>
      </fieldset>
      <fieldset className="mt-4">
        <legend className="mb-2 text-sm font-medium">
          Tư thế vật{" "}
          <span className="font-normal text-muted-foreground">
            · chạy lại kịch bản E01 với vật đích bị nghiêng / xoay; edge case, chỉ cảnh báo, không tính vào Đạt / Không đạt
          </span>
        </legend>
        <div className="flex flex-wrap gap-3 text-sm">
          {POSE_SUITES.map((p) => (
            <label key={p.id} className="flex items-center gap-1.5">
              <input type="checkbox" checked={suites.includes(p.id)} onChange={() => toggle(p.id)} />
              <span className="font-mono">{p.id}</span>
              <span className="text-muted-foreground">{p.name}</span>
            </label>
          ))}
        </div>
      </fieldset>
      <fieldset className="mt-4">
        <legend className="mb-2 text-sm font-medium">Cách chạy</legend>
        <div className="grid gap-2 text-sm">
          <label className="flex items-center gap-1.5">
            <input type="checkbox" checked={rounds} onChange={(e) => setRounds(e.target.checked)} />
            Chạy theo vòng (dừng sớm suite rõ ràng dưới ngưỡng)
            <span className="text-muted-foreground">· sau mỗi 10 lần, chỉ xét tỉ lệ thành công, không xét va kệ</span>
          </label>
          <label className={`flex items-center gap-1.5 ${isCheckpoint ? "" : "opacity-50"}`}>
            <input
              type="checkbox"
              checked={Boolean(model) && endAtHandover}
              disabled={!isCheckpoint}
              onChange={(e) => setEndAtHandover(e.target.checked)}
            />
            Dừng ở bàn giao (chỉ sàng lọc)
            <span className="text-muted-foreground">
              · bỏ qua bước mang vào thùng; Final Test không dùng chế độ này{isCheckpoint ? "" : " (cần chọn checkpoint)"}
            </span>
          </label>
        </div>
      </fieldset>
      <div className="mt-5 flex flex-wrap items-center justify-between gap-3 border-t pt-4">
        <span className="text-sm text-muted-foreground">
          {sent.length} bộ thử × {trials}
          {oodSuites ? ` + ${oodSuites} × ${ood} OOD` : ""} = {total} trial (tối đa, theo số kịch bản còn) · ~{minutes} phút
        </span>
        <Button kind="primary" onClick={run} disabled={busy || sent.length === 0}>
          {busy ? "Đang gửi…" : "Chạy screening"}
        </Button>
      </div>
      {error ? <Notice tone="error">{error}</Notice> : null}
      {job ? (
        <Notice tone="info">
          Đã xếp job #{job}.{" "}
          <Link href={`/jobs/${job}`} className="underline">
            Xem log
          </Link>{" "}
          ·{" "}
          <Link
            href={`/validate/noise-dev?version=${version}&model=${model}&thr=${threshold / 100}`}
            className="underline"
          >
            Xem kết quả
          </Link>
        </Notice>
      ) : null}
    </section>
  );
}
