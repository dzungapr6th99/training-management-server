"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useMemo, useState } from "react";

import { Button, Notice, Tag } from "@/components/app";
import { api, errorMessage, type Schema } from "@/lib/api/client";

type Tasks = Schema<"DatasetTasks">;

const offline = { detail: "Mất kết nối tới backend" };

/**
 * Câu prompt (task) của dataset. Bộ gốc chỉ xem được: clone ra một bản (meta riêng; video, depth và motion là link tới
 * bộ gốc, không chép) rồi sửa câu trên bản clone. Lưu thì ghi đè meta của bản clone, không tạo bản mới.
 */
export function DatasetPromptsSection({ datasetId }: { datasetId: string }) {
  const router = useRouter();
  const [data, setData] = useState<Tasks | null>(null);
  const [draft, setDraft] = useState<Record<number, string>>({});
  const [error, setError] = useState<string | null>(null);
  const [saved, setSaved] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [cloneId, setCloneId] = useState(`${datasetId}_edit`);
  const [find, setFind] = useState("");
  const [replace, setReplace] = useState("");
  const [filter, setFilter] = useState("");

  useEffect(() => {
    let live = true;
    api
      .GET("/api/datasets/{dataset_id}/tasks", { params: { path: { dataset_id: datasetId } } })
      .catch(() => ({ data: undefined, error: offline }))
      .then((res) => {
        if (!live) return;
        if (res.data) {
          setData(res.data);
          setDraft(Object.fromEntries(res.data.tasks.map((t) => [t.task_index, t.task])));
        } else setError(errorMessage(res.error));
      });
    return () => {
      live = false;
    };
  }, [datasetId]);

  const changed = useMemo(
    () => (data ? data.tasks.filter((t) => (draft[t.task_index] ?? t.task).trim() !== t.task) : []),
    [data, draft],
  );
  const shown = useMemo(() => {
    if (!data) return [];
    const q = filter.trim().toLowerCase();
    return q ? data.tasks.filter((t) => (draft[t.task_index] ?? t.task).toLowerCase().includes(q)) : data.tasks;
  }, [data, draft, filter]);
  const distinct = useMemo(() => new Set(Object.values(draft).map((t) => t.trim())).size, [draft]);

  async function cloneNow() {
    if (busy) return;
    setBusy(true);
    setError(null);
    const res = await api
      .POST("/api/datasets/{dataset_id}/clone", {
        params: { path: { dataset_id: datasetId } },
        body: { id: cloneId.trim() },
      })
      .catch(() => ({ data: undefined, error: offline }));
    setBusy(false);
    if (res.data) router.push(`/datasets/${encodeURIComponent(res.data.id)}#prompts`);
    else setError(errorMessage(res.error));
  }

  async function save() {
    if (busy || !changed.length) return;
    setBusy(true);
    setError(null);
    setSaved(null);
    const res = await api
      .PUT("/api/datasets/{dataset_id}/tasks", {
        params: { path: { dataset_id: datasetId } },
        body: { tasks: changed.map((t) => ({ task_index: t.task_index, task: (draft[t.task_index] ?? "").trim() })) },
      })
      .catch(() => ({ data: undefined, error: offline }));
    setBusy(false);
    if (res.data) {
      setData(res.data);
      setDraft(Object.fromEntries(res.data.tasks.map((t) => [t.task_index, t.task])));
      setSaved(`Đã lưu ${changed.length} câu.`);
      router.refresh();
    } else setError(errorMessage(res.error));
  }

  async function remove() {
    if (busy || !window.confirm(`Xóa bản clone ${datasetId}? Bộ gốc ${data?.base ?? ""} giữ nguyên.`)) return;
    setBusy(true);
    const res = await api
      .DELETE("/api/datasets/{dataset_id}", { params: { path: { dataset_id: datasetId } } })
      .catch(() => ({ error: offline, response: undefined }));
    setBusy(false);
    if (res.error) setError(errorMessage(res.error));
    else router.push(data?.base ? `/datasets/${encodeURIComponent(data.base)}` : "/datasets");
  }

  function replaceAll() {
    if (!find) return;
    setDraft((d) => Object.fromEntries(Object.entries(d).map(([k, v]) => [k, v.split(find).join(replace)])));
  }

  if (!data) return error ? <Notice tone="error">{error}</Notice> : <p className="text-sm text-muted-foreground">Đang tải…</p>;

  const cloneForm = (
    <div className="flex flex-wrap items-end gap-2">
      <label className="grid gap-1 text-sm">
        <span className="text-xs text-muted-foreground">Id bản clone</span>
        <input
          className="mono h-9 w-72 rounded-md border bg-background px-2 text-sm"
          value={cloneId}
          onChange={(e) => setCloneId(e.target.value)}
        />
      </label>
      <Button kind={data.editable ? "secondary" : "primary"} onClick={cloneNow} disabled={busy || cloneId.trim().length < 3}>
        {data.editable ? "Clone tiếp từ bản này" : "Clone để sửa prompt"}
      </Button>
    </div>
  );

  return (
    <div className="grid gap-3">
      {data.editable ? (
        <Notice tone="info">
          Bản clone của{" "}
          <Link className="mono" href={`/datasets/${encodeURIComponent(data.base ?? "")}`}>
            {data.base}
          </Link>
          : video, depth và motion dùng chung với bộ gốc (link, không chép). Sửa câu rồi Lưu sẽ ghi đè câu của bản này;
          bộ gốc không đổi.
        </Notice>
      ) : (
        <Notice tone="plain">
          Đây là bộ gốc, câu prompt chỉ xem được. Clone ra một bản để sửa: bản clone chỉ có meta riêng, video, depth và
          motion vẫn đọc từ bộ gốc nên không tốn thêm dung lượng.
        </Notice>
      )}
      {cloneForm}
      {error ? <Notice tone="error">{error}</Notice> : null}
      {saved ? <Notice tone="info">{saved}</Notice> : null}

      <div className="flex flex-wrap items-end gap-2">
        <label className="grid gap-1 text-sm">
          <span className="text-xs text-muted-foreground">Lọc câu</span>
          <input className="h-9 w-56 rounded-md border bg-background px-2 text-sm" value={filter}
                 onChange={(e) => setFilter(e.target.value)} />
        </label>
        {data.editable ? (
          <>
            <label className="grid gap-1 text-sm">
              <span className="text-xs text-muted-foreground">Tìm</span>
              <input className="h-9 w-64 rounded-md border bg-background px-2 text-sm" value={find}
                     onChange={(e) => setFind(e.target.value)} />
            </label>
            <label className="grid gap-1 text-sm">
              <span className="text-xs text-muted-foreground">Thay bằng</span>
              <input className="h-9 w-64 rounded-md border bg-background px-2 text-sm" value={replace}
                     onChange={(e) => setReplace(e.target.value)} />
            </label>
            <Button onClick={replaceAll} disabled={!find}>Thay trong mọi câu</Button>
          </>
        ) : null}
      </div>
      <p className="text-xs text-muted-foreground">
        {data.tasks.length} task_index · {distinct} câu khác nhau
        {data.editable && changed.length ? ` · ${changed.length} câu chưa lưu` : ""}
      </p>

      <div className="max-h-[32rem] overflow-auto rounded-xl border bg-card">
        <table className="w-full text-left text-sm">
          <thead className="sticky top-0 bg-card">
            <tr className="text-muted-foreground">
              <th className="w-16 p-2 font-medium">#</th>
              <th className="w-20 p-2 font-medium">Episode</th>
              <th className="p-2 font-medium">Câu prompt</th>
            </tr>
          </thead>
          <tbody>
            {shown.map((t) => {
              const value = draft[t.task_index] ?? t.task;
              const dirty = value.trim() !== t.task;
              return (
                <tr key={t.task_index} className="border-t align-top">
                  <td className="mono p-2 tabular-nums">{t.task_index}</td>
                  <td className="p-2 tabular-nums">{t.episodes}</td>
                  <td className="p-2">
                    {data.editable ? (
                      <div className="flex items-start gap-2">
                        <textarea
                          rows={Math.min(4, Math.ceil(value.length / 90) || 1)}
                          className="w-full rounded-md border bg-background px-2 py-1 text-sm"
                          value={value}
                          onChange={(e) => setDraft((d) => ({ ...d, [t.task_index]: e.target.value }))}
                        />
                        {dirty ? <Tag tone="warn">sửa</Tag> : null}
                      </div>
                    ) : (
                      value
                    )}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {data.editable ? (
        <div className="flex flex-wrap gap-2">
          <Button kind="primary" onClick={save} disabled={busy || !changed.length}>
            Lưu {changed.length || ""} câu
          </Button>
          <Button
            onClick={() => setDraft(Object.fromEntries(data.tasks.map((t) => [t.task_index, t.task])))}
            disabled={busy || !changed.length}
          >
            Bỏ thay đổi
          </Button>
          <Button kind="danger" onClick={remove} disabled={busy}>
            Xóa bản clone
          </Button>
        </div>
      ) : null}
    </div>
  );
}
