"use client";

import { useEffect, useRef, useState } from "react";

import { Notice } from "@/components/app";
import { api, errorMessage, type Schema } from "@/lib/api/client";
import { formatNumber } from "@/lib/format";
import { cn } from "@/lib/utils";

type Detail = Schema<"EpisodeDetail">;
type Video = Schema<"EpisodeVideo">;

const SAMPLES = 4;

/** Chọn `count` episode rải đều trong dataset (đầu, giữa, cuối), cố định để lần mở sau vẫn thấy cùng episode. */
function spread(total: number, count: number): number[] {
  if (total <= count) return Array.from({ length: total }, (_, i) => i);
  return Array.from({ length: count }, (_, i) => Math.round((i * (total - 1)) / (count - 1)));
}

/**
 * Một camera của một episode. Video của dataset LeRobot v3 gộp nhiều episode vào một file mp4; đoạn của episode là
 * [from, to] giây trong file đó. Phát lặp đúng đoạn, không tiếng (để trình duyệt cho tự phát).
 */
function Segment({ camera, video }: { camera: string; video: Video }) {
  const ref = useRef<HTMLVideoElement>(null);
  const from = video.from ?? 0;
  const to = video.to ?? null;

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const start = () => {
      el.currentTime = from;
      void el.play().catch(() => undefined);
    };
    // Quay lại sớm một chút (timeupdate chỉ bắn ~4 lần/giây). Episode cuối của file mp4 kết thúc đúng cuối file: trình duyệt
    // bắn "ended" và dừng trước khi kịp quay lại, nên "ended" cũng phải phát lại, không chỉ tua về đầu.
    const loop = () => {
      if (to !== null && el.currentTime >= to - 0.1) start();
    };
    el.addEventListener("loadedmetadata", start);
    el.addEventListener("timeupdate", loop);
    el.addEventListener("ended", start);
    if (el.readyState >= 1) start();
    return () => {
      el.removeEventListener("loadedmetadata", start);
      el.removeEventListener("timeupdate", loop);
      el.removeEventListener("ended", start);
    };
  }, [from, to, video.url]);

  return (
    <figure className="grid gap-1">
      {video.available ? (
        <video
          ref={ref}
          src={video.url}
          muted
          playsInline
          preload="metadata"
          className="aspect-square w-full rounded-lg border bg-black object-contain"
        />
      ) : (
        <div className="grid aspect-square place-items-center rounded-lg border text-xs text-muted-foreground">
          Không có video trên máy này
        </div>
      )}
      <figcaption className="mono text-xs text-muted-foreground">{camera}</figcaption>
    </figure>
  );
}

/** Vài episode của dataset đã dùng để huấn luyện: xem model học từ dữ liệu như thế nào. Chỉ xem, số do backend trả. */
export function EpisodeSamples({ datasetId }: { datasetId: string }) {
  const [episodes, setEpisodes] = useState<number[] | null>(null);
  const [current, setCurrent] = useState<number | null>(null);
  const [detail, setDetail] = useState<Detail | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let live = true;
    api
      .GET("/api/datasets/{did}/episodes", { params: { path: { did: datasetId }, query: { limit: 1 } } })
      .then(({ data, error: err }) => {
        if (!live) return;
        if (err || !data) return setError(errorMessage(err, "Không đọc được danh sách episode"));
        const picks = spread(data.total, SAMPLES);
        setEpisodes(picks);
        setCurrent(picks[0] ?? null);
      })
      .catch(() => live && setError("Mất kết nối tới backend"));
    return () => {
      live = false;
    };
  }, [datasetId]);

  useEffect(() => {
    if (current === null) return;
    let live = true;
    setDetail(null);
    api
      .GET("/api/datasets/{did}/episodes/{ep}", { params: { path: { did: datasetId, ep: current } } })
      .then(({ data, error: err }) => {
        if (!live) return;
        if (err || !data) return setError(errorMessage(err, "Không đọc được episode"));
        setDetail(data);
      })
      .catch(() => live && setError("Mất kết nối tới backend"));
    return () => {
      live = false;
    };
  }, [datasetId, current]);

  if (error) return <Notice tone="error">{error}</Notice>;
  if (episodes === null) return <p className="text-sm text-muted-foreground">Đang tải episode…</p>;
  if (episodes.length === 0) return <Notice>Dataset chưa có episode.</Notice>;

  const videos = Object.entries(detail?.videos ?? {});
  return (
    <div className="grid gap-3 rounded-xl border p-4">
      <div className="flex flex-wrap items-center gap-2">
        {episodes.map((ep) => (
          <button
            key={ep}
            type="button"
            onClick={() => setCurrent(ep)}
            className={cn(
              "mono rounded-md border px-2.5 py-1 text-xs hover:bg-muted",
              ep === current && "border-primary bg-primary/10 text-primary",
            )}
          >
            episode {ep}
          </button>
        ))}
        {detail ? (
          <span className="text-sm text-muted-foreground">
            “{detail.task ?? "—"}” · {detail.length ?? "?"} bước · {formatNumber(detail.seconds)} s
          </span>
        ) : null}
      </div>
      {detail === null ? (
        <p className="text-sm text-muted-foreground">Đang tải video…</p>
      ) : !detail.has_data || videos.length === 0 ? (
        <Notice>Máy này chỉ có metadata của dataset, không có video.</Notice>
      ) : (
        <div className="grid gap-3 sm:grid-cols-3">
          {videos.map(([camera, video]) => (
            <Segment key={`${current}-${camera}`} camera={camera} video={video} />
          ))}
        </div>
      )}
    </div>
  );
}
