"use client";

import { useEffect, useMemo, useState } from "react";

import { Tag } from "@/components/app";
import { fcName, suiteName } from "@/lib/shelfSuites";
import { api, errorMessage, type Schema } from "@/lib/api/client";

type Media = Schema<"ShelfLocalMedia">;
type Item = Schema<"ShelfLocalMediaItem">;

// Bản trên Hugging Face (media_hf.py) khi có: prod không giữ file video trên đĩa, phát thẳng từ HF.
const fileUrl = (q: { version: string; split: string; model: string }, it: Item, name: string) =>
  (name === it.video ? it.video_url : name === it.thumb ? it.thumb_url : null) ??
  `/api/shelf-local/media/file?${new URLSearchParams({
    version: q.version,
    split: q.split,
    model_id: q.model,
    run_id: it.run_id,
    name,
  })}`;

/**
 * Video các lượt thử đã lấy mẫu (sim quay mỗi lượt, giữ video theo hạn mức mỗi suite × lớp lỗi, luôn giữ lượt xô / lấy
 * nhầm / làm rơi vật). Lượt không giữ video vẫn có ảnh tóm tắt 6 khung. Chỉ tải danh sách khi mở mục này.
 */
export function MediaPanel({
  version,
  model,
  split = "dev",
  embedded = false,
}: {
  version: string;
  model: string;
  split?: string;
  /** Nơi chứa tự làm mục thu gọn: bỏ khung details và đoạn giải thích, tải ngay. */
  embedded?: boolean;
}) {
  const [open, setOpen] = useState(embedded);
  const [data, setData] = useState<Media | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [suite, setSuite] = useState("all");
  const [onlyVideo, setOnlyVideo] = useState(true);
  const [playing, setPlaying] = useState<Item | null>(null);
  const q = useMemo(() => ({ version, split, model }), [version, split, model]);

  useEffect(() => {
    if (!open || data) return;
    api
      .GET("/api/shelf-local/media", { params: { query: { version, split, model_id: model } } })
      .then((res) => (res.data ? setData(res.data) : setError(errorMessage(res.error))))
      .catch(() => setError("Không gọi được backend"));
  }, [open, data, version, split, model]);

  const items = (data?.items ?? []).filter(
    (it) => (suite === "all" || it.suite === suite) && (!onlyVideo || it.video),
  );
  const suites = [...new Set((data?.items ?? []).map((it) => it.suite))].sort();

  const body = (
      <div className={embedded ? "" : "border-t p-3"}>
        {error ? <p className="text-sm text-destructive">{error}</p> : null}
        {!data && !error ? <p className="text-sm text-muted-foreground">Đang tải…</p> : null}
        {data ? (
          <>
            <p className={embedded ? "hidden" : "mb-2 text-xs text-muted-foreground"}>
              Mỗi suite giữ tối đa {data.per_class} video cho mỗi lớp lỗi và {data.per_success} video thành công (tính
              chung các lần chạy của checkpoint này); luôn giữ lượt xô vật bên cạnh, lấy nhầm, làm rơi hoặc BT làm xê
              dịch ô. Dải màu dưới video: xanh dương = BT, xanh lá = model, vàng = expert.
            </p>
            <div className="mb-3 flex flex-wrap items-center gap-3 text-sm">
              <label className="flex items-center gap-1">
                Suite
                <select className="rounded border bg-background px-1 py-0.5" value={suite} onChange={(e) => setSuite(e.target.value)}>
                  <option value="all">tất cả</option>
                  {suites.map((s) => (
                    <option key={s} value={s}>
                      {suiteName(s)}
                    </option>
                  ))}
                </select>
              </label>
              <label className="flex items-center gap-1">
                <input type="checkbox" checked={onlyVideo} onChange={(e) => setOnlyVideo(e.target.checked)} />
                chỉ lượt có video
              </label>
            </div>
            {playing?.video ? (
              <figure className="mb-4">
                <video
                  key={`${playing.run_id}/${playing.video}`}
                  src={fileUrl(q, playing, playing.video)}
                  controls
                  autoPlay
                  className="w-full max-w-3xl rounded border bg-black"
                />
                <figcaption className="mt-1 text-xs text-muted-foreground">
                  <span className="font-mono">{playing.scenario}</span> · {playing.target ?? ""} ·{" "}
                  {playing.success ? "lấy được" : `${fcName(playing.cls) || playing.cls}${playing.stage ? ` (${playing.stage})` : ""}`} · giữ vì{" "}
                  {playing.reason ?? "—"}{" "}
                  <button type="button" className="underline" onClick={() => setPlaying(null)}>
                    đóng
                  </button>
                </figcaption>
              </figure>
            ) : null}
            {items.length ? (
              <ul className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
                {items.map((it) => (
                  <li key={`${it.run_id}/${it.scenario}`} className="rounded border p-2 text-xs">
                    {it.thumb ? (
                      <button
                        type="button"
                        disabled={!it.video}
                        onClick={() => setPlaying(it)}
                        className="block w-full disabled:cursor-default"
                        title={it.video ? "Bấm để xem video" : "Lượt này chỉ giữ ảnh tóm tắt"}
                      >
                        {/* eslint-disable-next-line @next/next/no-img-element -- ảnh do backend phục vụ, không qua next/image */}
                        <img src={fileUrl(q, it, it.thumb)} alt={`Ảnh tóm tắt ${it.scenario}`} className="w-full rounded" loading="lazy" />
                      </button>
                    ) : null}
                    <div className="mt-1 flex flex-wrap items-center gap-1">
                      <span className="font-mono">{it.scenario}</span>
                      <Tag tone={it.success ? "pass" : "fail"}>{it.success ? "lấy được" : fcName(it.cls) || it.cls}</Tag>
                      {it.video ? <Tag tone="info">video</Tag> : null}
                    </div>
                    <div className="text-muted-foreground">
                      {it.target ?? ""}
                      {it.stage ? ` · ${it.stage}` : ""}
                      {it.reason ? ` · ${it.reason}` : ""}
                    </div>
                  </li>
                ))}
              </ul>
            ) : (
              <p className="text-sm text-muted-foreground">Chưa có lượt nào (các lần chạy trước khi có tính năng video không có ảnh).</p>
            )}
          </>
        ) : null}
      </div>
  );
  if (embedded) return body;
  return (
    <details className="mt-6 rounded-xl border" onToggle={(e) => setOpen((e.target as HTMLDetailsElement).open)}>
      <summary className="cursor-pointer p-3 text-sm font-semibold">
        Video lượt thử (lấy mẫu){" "}
        {data ? (
          <span className="font-normal text-muted-foreground">
            · {data.videos} video / {data.items?.length ?? 0} lượt có ảnh
          </span>
        ) : null}
      </summary>
      {body}
    </details>
  );
}
