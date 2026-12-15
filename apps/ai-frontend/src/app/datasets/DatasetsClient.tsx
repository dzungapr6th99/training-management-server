"use client";

import { Download, GitMerge, X } from "lucide-react";
import Link from "next/link";
import { useMemo, useState } from "react";

import { Button, Notice, Tag } from "@/components/app";
import { HfSource } from "@/components/hf-import/HfSource";
import { seedRange, SplitTag } from "@/components/SplitTag";
import { Input } from "@/components/ui/input";
import { api, errorMessage, type Schema } from "@/lib/api/client";
import { formatBytes, formatInt, statusLabel } from "@/lib/format";
import { SHELF_TASK } from "@/lib/shelfScope";

type Dataset = Schema<"DatasetSummary">;

function mergedPreview(taskId: string | null | undefined, name: string): string {
  const n = name || "<tên>";
  if (taskId === SHELF_TASK) return `franka_shelf_${n}`;
  if (!taskId || taskId === "dual_orca_pick" || taskId === "dual_orca_shop") return `dual_orca_pick_${n}_all`;
  return `${taskId}_${n}`;
}

export function DatasetsClient({
  active,
  old,
  demo,
  sources = {},
}: {
  active: Dataset[];
  old: Dataset[];
  demo: boolean;
  /** Dataset nhập từ Hugging Face (spec 011), theo id: kho @ commit. */
  sources?: Record<string, Schema<"ImportRecord">>;
}) {
  const [anchor, setAnchor] = useState<Dataset | null>(null);
  const [robotFilter, setRobotFilter] = useState("all");
  const [taskFilter, setTaskFilter] = useState("all");
  const [splitFilter, setSplitFilter] = useState("all");
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [name, setName] = useState("");
  const [itemCode, setItemCode] = useState(false);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [job, setJob] = useState<{ id: number; result: string } | null>(null);

  const splitOf = (d: Dataset) => d.split ?? "train";

  const filterOptions = useMemo(() => {
    const robots = [...new Set(active.map((d) => d.robot_id).filter((v): v is string => Boolean(v)))].sort();
    const tasks = [...new Set(active.map((d) => d.task_id).filter((v): v is string => Boolean(v)))].sort();
    const splits = [...new Set(active.map((d) => splitOf(d)))].sort();
    return { robots, tasks, splits };
  }, [active]);

  const visibleActive = useMemo(() => {
    if (anchor) {
      return active.filter(
        (d) =>
          (d.robot_id ?? "") === (anchor.robot_id ?? "") &&
          (d.task_id ?? "") === (anchor.task_id ?? "") &&
          splitOf(d) === splitOf(anchor) &&
          d.data_check?.status !== "fail",
      );
    }
    return active.filter(
      (d) =>
        (robotFilter === "all" || d.robot_id === robotFilter) &&
        (taskFilter === "all" || d.task_id === taskFilter) &&
        (splitFilter === "all" || splitOf(d) === splitFilter),
    );
  }, [active, anchor, robotFilter, taskFilter, splitFilter]);

  const hasFilter = robotFilter !== "all" || taskFilter !== "all" || splitFilter !== "all";

  function startMerge(d: Dataset) {
    setAnchor(d);
    setSelected(new Set([d.id]));
    setName("");
    setItemCode(false);
    setErr(null);
    setJob(null);
  }

  function cancelMerge() {
    setAnchor(null);
    setSelected(new Set());
    setErr(null);
  }

  function toggle(id: string) {
    setSelected((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  }

  const nameOk = /^[A-Za-z0-9][A-Za-z0-9_-]{0,39}$/.test(name);

  async function submitMerge(e: React.FormEvent) {
    e.preventDefault();
    if (!anchor || selected.size < 2 || !nameOk) return;
    setBusy(true);
    setErr(null);
    const { data, error } = await api
      .POST("/api/jobs/combine", {
        body: {
          dataset_ids: [...selected],
          name,
          item_code: anchor.task_id === "dual_orca_shop" ? itemCode : false,
        },
      })
      .catch(() => ({ data: undefined, error: { detail: "Mất kết nối tới backend" } }));
    setBusy(false);
    if (error || !data) {
      setErr(errorMessage(error, "Không gộp được dataset"));
      return;
    }
    setJob({ id: data.id, result: data.result });
    setAnchor(null);
    setSelected(new Set());
  }

  return (
    <div className="space-y-4">
      {job ? (
        <Notice tone="info">
          Đã xếp job gộp <Link href={`/jobs/${job.id}`}>#{job.id}</Link> →{" "}
          <span className="font-mono">{job.result.split("/").at(-1)}</span>.
        </Notice>
      ) : null}
      {err ? <Notice tone="error">{err}</Notice> : null}

      {!anchor ? (
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <select
            aria-label="Lọc theo robot"
            value={robotFilter}
            onChange={(e) => setRobotFilter(e.target.value)}
            className="h-8 rounded-md border bg-background px-2.5 text-xs"
          >
            <option value="all">Mọi robot</option>
            {filterOptions.robots.map((r) => (
              <option key={r} value={r}>
                {r}
              </option>
            ))}
          </select>
          <select
            aria-label="Lọc theo tác vụ"
            value={taskFilter}
            onChange={(e) => setTaskFilter(e.target.value)}
            className="h-8 rounded-md border bg-background px-2.5 text-xs"
          >
            <option value="all">Mọi tác vụ</option>
            {filterOptions.tasks.map((t) => (
              <option key={t} value={t}>
                {t}
              </option>
            ))}
          </select>
          <select
            aria-label="Lọc theo split"
            value={splitFilter}
            onChange={(e) => setSplitFilter(e.target.value)}
            className="h-8 rounded-md border bg-background px-2.5 text-xs"
          >
            <option value="all">Mọi split</option>
            {filterOptions.splits.map((s) => (
              <option key={s} value={s}>
                {s}
              </option>
            ))}
          </select>
          {hasFilter ? (
            <button
              type="button"
              onClick={() => {
                setRobotFilter("all");
                setTaskFilter("all");
                setSplitFilter("all");
              }}
              className="rounded-md px-2 py-1 text-muted-foreground hover:bg-muted hover:text-foreground"
            >
              Xóa lọc ({visibleActive.length}/{active.length})
            </button>
          ) : null}
        </div>
      ) : null}

      {anchor ? (
        <form
          onSubmit={submitMerge}
          className="flex flex-wrap items-center gap-3 rounded-xl border border-primary/30 bg-primary/5 p-3.5 text-sm"
        >
          <div className="min-w-0 flex-1">
            <div className="font-medium">
              Đang lọc các dataset cùng nhóm để gộp ({selected.size} đã chọn)
            </div>
            <div className="mt-0.5 font-mono text-xs text-muted-foreground">
              {[anchor.robot_id, anchor.task_id, splitOf(anchor)].filter(Boolean).join(" · ")}
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <Input
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder="merged_v1"
              aria-label="Tên bộ dataset mới"
              pattern="[A-Za-z0-9][A-Za-z0-9_\-]{0,39}"
              className="mono h-8 w-40"
              required
            />
            <span className="font-mono text-xs text-muted-foreground">
              → {mergedPreview(anchor.task_id, name)}
            </span>
            {anchor.task_id === "dual_orca_shop" ? (
              <label className="flex items-center gap-1.5 text-xs">
                <input
                  type="checkbox"
                  checked={itemCode}
                  onChange={(e) => setItemCode(e.target.checked)}
                  className="accent-primary"
                />
                Mã món
              </label>
            ) : null}
            <Button kind="primary" type="submit" disabled={busy || selected.size < 2 || !nameOk}>
              {busy ? "Đang gửi…" : `Gộp (${selected.size})`}
            </Button>
            <Button onClick={cancelMerge}>
              <X className="size-3.5" aria-hidden />
              Hủy
            </Button>
          </div>
        </form>
      ) : null}

      <DatasetTable
        rows={visibleActive}
        anchor={anchor}
        selected={selected}
        demo={demo}
        sources={sources}
        onToggle={toggle}
        onStartMerge={startMerge}
      />

      {!anchor && old.length > 0 ? (
        <details className="group mt-6">
          <summary className="cursor-pointer list-none text-sm font-medium text-muted-foreground select-none hover:text-foreground">
            <span className="mr-1.5 inline-block transition-transform group-open:rotate-90">›</span>
            {old.length} bản cũ (đã có bản mới hoặc ngừng dùng)
          </summary>
          <div className="mt-3">
            <DatasetTable rows={old} anchor={null} selected={selected} demo={demo} sources={sources} onToggle={toggle} />
          </div>
        </details>
      ) : null}
    </div>
  );
}

const ACTION_BTN =
  "inline-flex items-center gap-1 rounded-md border px-2.5 py-1 text-xs font-medium text-foreground no-underline hover:bg-muted disabled:opacity-40";

function DatasetTable({
  rows,
  anchor,
  selected,
  demo,
  sources,
  onToggle,
  onStartMerge,
}: {
  rows: Dataset[];
  anchor: Dataset | null;
  selected: Set<string>;
  demo: boolean;
  sources: Record<string, Schema<"ImportRecord">>;
  onToggle: (id: string) => void;
  onStartMerge?: (d: Dataset) => void;
}) {
  return (
    <div className="table-wrap">
      <table className="table">
        <thead>
          <tr>
            {anchor ? <th className="w-9" /> : null}
            <th>Dataset</th>
            <th>Split</th>
            <th>Kích thước</th>
            <th className="num">Dung lượng</th>
            <th>Trạng thái</th>
            {!anchor ? <th className="num">Hành động</th> : null}
          </tr>
        </thead>
        <tbody>
          {rows.map((d) => {
            const checked = selected.has(d.id);
            const blocked = d.data_check?.status === "fail";
            return (
              <tr key={d.id} className={checked ? "bg-primary/5" : undefined}>
                {anchor ? (
                  <td>
                    <input
                      type="checkbox"
                      checked={checked}
                      onChange={() => onToggle(d.id)}
                      aria-label={`Chọn ${d.id}`}
                      className="accent-primary"
                    />
                  </td>
                ) : null}
                <td className="min-w-44">
                  <Link href={`/datasets/${encodeURIComponent(d.id)}`} className="mono font-medium">
                    {d.id}
                  </Link>
                  <div className="muted-inline">{[d.robot_id, d.task_id].filter(Boolean).join(" · ") || "—"}</div>
                  <HfSource record={sources[d.id]} />
                </td>
                <td title={seedRange(d.seed_first, d.seed_last) ?? undefined}>
                  <SplitTag split={d.split} />
                </td>
                <td className="text-sm tabular-nums">
                  {d.episodes ?? "—"} episode
                  <div className="muted-inline">
                    {formatInt(d.frames)} frame · {d.fps ?? "—"} fps
                  </div>
                </td>
                <td className="num">{formatBytes(d.size_bytes)}</td>
                <td>
                  <div className="flex flex-wrap gap-1">
                    {d.data_check ? (
                      <Tag tone={d.data_check.status === "pass" ? "pass" : "fail"}>{d.data_check.label}</Tag>
                    ) : (
                      <Tag tone="neutral">Chưa kiểm dữ liệu</Tag>
                    )}
                    {d.status && d.status !== "ok" ? <Tag tone="neutral">{statusLabel(d.status)}</Tag> : null}
                    {d.base ? <Tag tone="info">clone của {d.base}</Tag> : null}
                  </div>
                </td>
                {!anchor ? (
                  <td className="num">
                    <div className="inline-flex gap-1.5">
                      {demo ? (
                        <span
                          title="Bản demo không cho tải dataset"
                          className={`${ACTION_BTN} pointer-events-none opacity-40`}
                          aria-disabled="true"
                        >
                          <Download className="size-3.5" aria-hidden />
                          Tải xuống
                        </span>
                      ) : (
                        // Backend stream cả thư mục dataset thành ZIP (có Content-Length) nên trình duyệt hiện tiến độ tải.
                        <a
                          href={`/api/dataset-download?id=${encodeURIComponent(d.id)}`}
                          download
                          title={`Tải ${d.id} (${formatBytes(d.size_bytes)}) dạng ZIP`}
                          className={ACTION_BTN}
                        >
                          <Download className="size-3.5" aria-hidden />
                          Tải xuống
                        </a>
                      )}
                      {onStartMerge ? (
                        <button
                          type="button"
                          disabled={demo || blocked}
                          onClick={() => onStartMerge(d)}
                          className={ACTION_BTN}
                        >
                          <GitMerge className="size-3.5" aria-hidden />
                          Gộp
                        </button>
                      ) : null}
                    </div>
                  </td>
                ) : null}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
