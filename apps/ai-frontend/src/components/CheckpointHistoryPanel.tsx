"use client";

import Link from "next/link";
import { useEffect, useState } from "react";

import { Button, Notice } from "@/components/app";
import { api } from "@/lib/api/client";
import { lineageHref, modelHref } from "@/lib/format";
import { cn } from "@/lib/utils";

export type CheckpointHistoryPayload = {
  model_id: string;
  dataset?: { id: string; episodes: number } | null;
  parent_model_id?: string | null;
  siblings: {
    model_id: string;
    val_loss?: number | null;
    dev_passed?: number | null;
    dev_supported?: number | null;
    dev_rate?: number | null;
  }[];
  notes: { id: number; model_id: string; author: string; note: string; at: string }[];
  events: { kind: string; title: string; detail: string; at: string; href?: string | null }[];
};

export function CheckpointHistoryPanel({
  modelId,
  showLineageLink = false,
  siblingFilter,
  onSelectSibling,
}: {
  modelId: string;
  showLineageLink?: boolean;
  siblingFilter?: (id: string) => boolean;
  onSelectSibling?: (id: string) => void;
}) {
  const [data, setData] = useState<CheckpointHistoryPayload | null>(null);
  const [loading, setLoading] = useState(true);
  const [noteText, setNoteText] = useState("");
  const [noteBusy, setNoteBusy] = useState(false);

  useEffect(() => {
    let active = true;
    setLoading(true);
    setData(null);
    const getFn = api.GET as unknown as (
      url: string,
      opts: unknown,
    ) => Promise<{ data?: CheckpointHistoryPayload }>;
    void getFn("/api/pipeline/history", { params: { query: { model_id: modelId } } })
      .then((res) => {
        if (active) setData(res.data ?? null);
      })
      .catch(() => {
        if (active) setData(null);
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [modelId]);

  async function submitNote(e: React.FormEvent) {
    e.preventDefault();
    if (!noteText.trim() || noteBusy) return;
    setNoteBusy(true);
    const postFn = api.POST as unknown as (
      url: string,
      opts: unknown,
    ) => Promise<{ data?: CheckpointHistoryPayload["notes"][number] }>;
    const res = await postFn("/api/pipeline/notes", {
      body: { model_id: modelId, note: noteText.trim() },
    }).catch(() => ({ data: undefined }));
    setNoteBusy(false);
    if (res.data) {
      const saved = res.data;
      setNoteText("");
      setData((prev) =>
        prev
          ? {
              ...prev,
              notes: [saved, ...prev.notes],
              events: [
                ...prev.events,
                { kind: "note", title: `Ghi chú (${saved.author})`, detail: saved.note, at: saved.at },
              ],
            }
          : prev,
      );
    }
  }

  if (loading) return <Notice>Đang tải lịch sử & nguồn gốc checkpoint…</Notice>;
  if (!data) return <Notice tone="error">Không tải được lịch sử checkpoint.</Notice>;

  const runName = modelId.includes("/") ? modelId.split("/")[0] : modelId;

  return (
    <div className="grid gap-4">
      <div className="grid gap-2 rounded-xl border bg-card p-4 text-xs">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="text-sm font-semibold">Nguồn gốc & Checkpoint anh em</span>
          {showLineageLink ? (
            <Link href={lineageHref(runName)} className="text-primary underline">
              Xem dòng huấn luyện →
            </Link>
          ) : null}
        </div>
        <div className="flex flex-wrap gap-4 text-muted-foreground">
          <span>
            Dataset:{" "}
            <strong className="mono text-foreground">
              {data.dataset ? `${data.dataset.id} (${data.dataset.episodes} ep)` : "—"}
            </strong>
          </span>
          {data.parent_model_id ? (
            <span>
              Fine-tune từ:{" "}
              <Link href={modelHref(data.parent_model_id)} className="mono font-semibold text-foreground underline">
                {data.parent_model_id}
              </Link>
            </span>
          ) : null}
        </div>
        {data.siblings.length > 0 ? (
          <div className="mt-2 grid gap-1.5">
            {data.siblings.map((sb) => {
              const canOpen = sb.model_id !== modelId && (!siblingFilter || siblingFilter(sb.model_id));
              return (
                <div
                  key={sb.model_id}
                  className={cn(
                    "flex flex-wrap items-center justify-between gap-2 rounded-lg border px-3 py-2",
                    sb.model_id === modelId ? "border-primary bg-primary/5" : "bg-muted/20",
                  )}
                >
                  <span className="mono font-medium">{sb.model_id}</span>
                  <div className="flex flex-wrap items-center gap-3">
                    <span className="text-muted-foreground">
                      val_loss: <strong className="text-foreground">{sb.val_loss ?? "—"}</strong>
                    </span>
                    <span className="text-muted-foreground">
                      sim:{" "}
                      <strong className="text-foreground">
                        {sb.dev_passed != null && sb.dev_supported != null
                          ? `${sb.dev_passed}/${sb.dev_supported} (${sb.dev_rate != null ? `${Math.round(sb.dev_rate * 100)}%` : "?"})`
                          : "Chưa đánh giá"}
                      </strong>
                    </span>
                    {canOpen ? (
                      onSelectSibling ? (
                        <button type="button" onClick={() => onSelectSibling(sb.model_id)} className="text-primary underline">
                          Mở →
                        </button>
                      ) : (
                        <Link href={modelHref(sb.model_id)} className="text-primary underline">
                          Mở →
                        </Link>
                      )
                    ) : null}
                  </div>
                </div>
              );
            })}
          </div>
        ) : null}
      </div>

      <form onSubmit={(e) => void submitNote(e)} className="grid gap-2 rounded-xl border bg-card p-4 text-xs">
        <div className="text-sm font-semibold">Ghi chú kỹ thuật</div>
        <div className="flex flex-wrap gap-2">
          <input
            type="text"
            value={noteText}
            onChange={(e) => setNoteText(e.target.value)}
            placeholder="Ghi nhận nguyên nhân lỗi, giả thuyết hoặc bước tiếp theo…"
            className="h-9 min-w-[16rem] flex-1 rounded-md border bg-background px-3 text-xs"
          />
          <Button kind="primary" type="submit" disabled={noteBusy || !noteText.trim()}>
            {noteBusy ? "Đang lưu…" : "Lưu ghi chú"}
          </Button>
        </div>
      </form>

      <div className="grid gap-2 rounded-xl border bg-card p-4 text-xs">
        <div className="text-sm font-semibold">Dòng thời gian ({data.events.length})</div>
        <div className="grid gap-2">
          {data.events.map((ev, i) => (
            <div key={i} className="flex items-start justify-between gap-3 rounded-lg border bg-muted/20 px-3 py-2">
              <div className="grid gap-0.5">
                <span className="font-medium text-foreground">{ev.title}</span>
                <span className="text-muted-foreground">{ev.detail}</span>
              </div>
              <div className="flex shrink-0 items-center gap-2 text-[11px] text-muted-foreground">
                {ev.at ? <span>{ev.at}</span> : null}
                {ev.href ? (
                  <Link href={ev.href} className="text-primary underline">
                    Chi tiết →
                  </Link>
                ) : null}
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
