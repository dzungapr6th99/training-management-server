"use client";

import Link from "next/link";
import { useState } from "react";

import { Notice, Tag } from "@/components/app";
import { api, errorMessage } from "@/lib/api/client";
import { FAILURE_LABEL, type ShelfAnnotationsResponse } from "@/lib/shelfEval";

export function ImproveClient({
  initial,
  benchmark,
  modelId,
}: {
  initial: ShelfAnnotationsResponse;
  benchmark: string;
  modelId: string | undefined;
}) {
  const [data, setData] = useState<ShelfAnnotationsResponse>(initial);
  const [filter, setFilter] = useState<string>("all");
  const [selected, setSelected] = useState<Set<string>>(
    () => new Set(initial.annotations.map((a) => a.scenario)),
  );
  const [datasetName, setDatasetName] = useState(`curated_${benchmark}`);
  const [demos, setDemos] = useState(100);
  const [busyAgent, setBusyAgent] = useState(false);
  const [busyCurate, setBusyCurate] = useState(false);
  const [msg, setMsg] = useState<{ tone: "info" | "error"; text: string } | null>(null);
  const [jobResult, setJobResult] = useState<{ id: number; dataset: string; ranges: Record<string, number[]> } | null>(null);

  const visible = filter === "all" ? data.annotations : data.annotations.filter((a) => a.failure_type === filter);

  async function runAgentAnnotate() {
    setBusyAgent(true);
    setMsg(null);
    const res = await api.GET("/api/shelf/annotations", {
      params: { query: { benchmark, model_id: modelId, annotate: true } },
    });
    setBusyAgent(false);
    if (res.error || !res.data) {
      setMsg({ tone: "error", text: errorMessage(res.error, "Không gọi được agent gắn nhãn") });
      return;
    }
    setData(res.data);
    const llmCount = res.data.annotations.filter((a) => a.mode === "llm").length;
    setMsg({
      tone: "info",
      text:
        llmCount > 0
          ? `Agent đã gắn nhãn ${llmCount}/${res.data.annotations.length} rollout bằng LLM.`
          : "Chưa cấu hình OPENAI_API_KEY nên dùng nhãn theo luật (mock-first).",
    });
  }

  function toggleOne(sid: string) {
    setSelected((prev) => {
      const next = new Set(prev);
      if (next.has(sid)) next.delete(sid);
      else next.add(sid);
      return next;
    });
  }

  async function submitCurate(submit: boolean) {
    if (selected.size === 0) {
      setMsg({ tone: "error", text: "Chọn ít nhất 1 kịch bản lỗi để tuyển chọn." });
      return;
    }
    setBusyCurate(true);
    setMsg(null);
    const res = await api.POST("/api/shelf/curate", {
      body: {
        benchmark,
        scenario_ids: [...selected],
        name: datasetName.trim() || `curated_${benchmark}`,
        demos,
        submit,
      },
    });
    setBusyCurate(false);
    if (res.error || !res.data) {
      setMsg({ tone: "error", text: errorMessage(res.error, "Không tuyển chọn được phạm vi") });
      return;
    }
    const r = res.data;
    if (r.job) {
      setJobResult({ id: r.job.id, dataset: r.dataset_name, ranges: r.ranges });
      setMsg({
        tone: "info",
        text: `Đã gửi job #${r.job.id} sinh ${demos} demo vào ${r.dataset_name} (dải seed train).`,
      });
    } else {
      setMsg({
        tone: "info",
        text: `Phạm vi đề xuất cho ${r.selected_count} lỗi: ${JSON.stringify(r.ranges)}`,
      });
    }
  }

  return (
    <div className="space-y-6">
      {msg ? <Notice tone={msg.tone}>{msg.text}</Notice> : null}

      <div className="grid gap-4 lg:grid-cols-3">
        <div className="rounded-xl border bg-card p-4 lg:col-span-2">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <h2 className="m-0 text-sm font-semibold">
              Phân bố lỗi ({data.failed_count}/{data.total_records} kịch bản thất bại)
            </h2>
            <button
              type="button"
              onClick={runAgentAnnotate}
              disabled={busyAgent || data.failed_count === 0}
              className="rounded-lg border px-3 py-1.5 text-xs font-medium hover:bg-muted disabled:opacity-50"
            >
              {busyAgent ? "Đang phân tích…" : "Gắn nhãn bằng Agent"}
            </button>
          </div>
          {data.failed_count === 0 ? (
            <p className="text-sm text-muted-foreground">Không có kịch bản thất bại trong lượt này.</p>
          ) : (
            <div className="flex flex-wrap gap-2">
              <button
                type="button"
                onClick={() => setFilter("all")}
                className={`rounded-full border px-3 py-1 text-xs ${filter === "all" ? "border-primary bg-primary/10 font-semibold" : "text-muted-foreground"}`}
              >
                Tất cả ({data.failed_count})
              </button>
              {Object.entries(data.failure_counts ?? {}).map(([k, count]) => (
                <button
                  key={k}
                  type="button"
                  onClick={() => setFilter(k)}
                  className={`rounded-full border px-3 py-1 text-xs ${filter === k ? "border-primary bg-primary/10 font-semibold" : "text-muted-foreground"}`}
                >
                  {FAILURE_LABEL[k] ?? k} ({count})
                </button>
              ))}
            </div>
          )}
        </div>

        <div className="rounded-xl border bg-card p-4">
          <h2 className="m-0 mb-2 text-sm font-semibold">Tuyển chọn → Sinh demo nhắm đích</h2>
          <p className="mb-3 text-xs text-muted-foreground">
            Rút khoảng thay đổi cảnh từ {selected.size} lỗi đã chọn để sinh demo expert ở dải seed <strong>train</strong> (không dùng lại cảnh dev).
          </p>
          <div className="space-y-2 text-xs">
            <label className="block">
              <span className="text-muted-foreground">Tên bộ mới (franka_shelf_…)</span>
              <input
                value={datasetName}
                onChange={(e) => setDatasetName(e.target.value)}
                className="mt-1 w-full rounded-md border bg-background px-2.5 py-1.5 font-mono"
              />
            </label>
            <label className="block">
              <span className="text-muted-foreground">Số demo thành công</span>
              <input
                type="number"
                min={10}
                max={1000}
                value={demos}
                onChange={(e) => setDemos(Number(e.target.value) || 100)}
                className="mt-1 w-full rounded-md border bg-background px-2.5 py-1.5 font-mono"
              />
            </label>
            <div className="flex flex-wrap gap-2 pt-1">
              <button
                type="button"
                disabled={busyCurate || selected.size === 0}
                onClick={() => submitCurate(false)}
                className="rounded-lg border px-3 py-1.5 font-medium hover:bg-muted disabled:opacity-50"
              >
                Xem khoảng
              </button>
              <button
                type="button"
                disabled={busyCurate || selected.size === 0}
                onClick={() => submitCurate(true)}
                className="rounded-lg bg-primary px-3 py-1.5 font-medium text-primary-foreground hover:opacity-90 disabled:opacity-50"
              >
                {busyCurate ? "Đang gửi…" : "Sinh demo nhắm đích"}
              </button>
            </div>
            {jobResult ? (
              <div className="pt-2 text-xs">
                <Link href={`/jobs/${jobResult.id}`} className="font-medium underline">
                  Xem job #{jobResult.id}
                </Link>{" "}
                ·{" "}
                <Link href="/train" className="font-medium underline">
                  Sang Huấn luyện tiếp
                </Link>
              </div>
            ) : null}
          </div>
        </div>
      </div>

      {visible.length > 0 ? (
        <div className="space-y-3">
          <div className="flex items-center justify-between text-xs text-muted-foreground">
            <span>Đang hiện {visible.length} rollout thất bại</span>
            <div className="flex gap-3">
              <button type="button" className="underline" onClick={() => setSelected(new Set(visible.map((v) => v.scenario)))}>
                Chọn tất cả đang lọc
              </button>
              <button type="button" className="underline" onClick={() => setSelected(new Set())}>
                Bỏ chọn
              </button>
            </div>
          </div>
          {visible.map((a) => {
            const phases = a.phases ?? [];
            const events = a.events ?? [];
            return (
              <div key={a.scenario} className="rounded-xl border bg-card p-4">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <label className="flex items-start gap-2.5">
                    <input
                      type="checkbox"
                      checked={selected.has(a.scenario)}
                      onChange={() => toggleOne(a.scenario)}
                      className="mt-1"
                    />
                    <div>
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="font-mono text-xs font-semibold">{a.scenario}</span>
                        <Tag tone="fail">{FAILURE_LABEL[a.failure_type] ?? a.failure_type}</Tag>
                        <Tag tone={a.mode === "llm" ? "info" : "neutral"}>{a.mode === "llm" ? "Agent" : "Luật"}</Tag>
                        {a.target ? <span className="text-xs text-muted-foreground">vật đích: {a.target}</span> : null}
                      </div>
                      <p className="mt-1.5 mb-0 text-sm">{a.explanation}</p>
                    </div>
                  </label>
                  <span className="font-mono text-xs text-muted-foreground">stage: {a.stage || "—"}</span>
                </div>

                {phases.length > 0 || events.length > 0 ? (
                  <div className="mt-3 flex flex-wrap gap-4 border-t pt-2.5 text-xs text-muted-foreground">
                    {phases.length > 0 ? (
                      <div>
                        <span className="font-semibold text-foreground">Pha: </span>
                        {phases.map((p) => `${p.name} (${p.start_t}–${p.end_t})`).join(" → ")}
                      </div>
                    ) : null}
                    {events.length > 0 ? (
                      <div>
                        <span className="font-semibold text-foreground">Sự kiện: </span>
                        {events.map((e) => `@${e.t} ${e.detail}`).join(" · ")}
                      </div>
                    ) : null}
                  </div>
                ) : null}
              </div>
            );
          })}
        </div>
      ) : null}
    </div>
  );
}
