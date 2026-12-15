"use client";

import { useEffect, useMemo, useRef, useState } from "react";

import { Button, Notice } from "@/components/app";
import { api, errorMessage, type Schema } from "@/lib/api/client";
import { formatNumber } from "@/lib/format";
import { cn } from "@/lib/utils";

type List = Schema<"EpisodeList">;
type Detail = Schema<"EpisodeDetail">;
type Series = Schema<"EpisodeSeries">;

const PAGE = 50;
const offline = { detail: "Mất kết nối tới backend" };

/** Tên các chiều của một vector: LeRobot ghi danh sách, hoặc object chứa danh sách (vd {motors: [...]}). */
function dimNames(features: unknown, key: string, size: number): string[] {
  let v = features && typeof features === "object" ? (features as Record<string, unknown>)[key] : null;
  if (v && typeof v === "object" && !Array.isArray(v)) v = Object.values(v).find(Array.isArray);
  const names = Array.isArray(v) && v.length === size ? v.map(String) : [];
  return Array.from({ length: size }, (_, i) => names[i] ?? `chiều ${i}`);
}

/** Toàn bộ episode của dataset: danh sách phân trang, lọc theo prompt / số episode; bấm vào để xem camera và state / action. */
export function EpisodeBrowser({ datasetId }: { datasetId: string }) {
  const [offset, setOffset] = useState(0);
  const [text, setText] = useState("");
  const [q, setQ] = useState("");
  const [list, setList] = useState<List | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [current, setCurrent] = useState<number | null>(null);

  useEffect(() => {
    const timer = setTimeout(() => {
      setQ(text.trim());
      setOffset(0);
    }, 300);
    return () => clearTimeout(timer);
  }, [text]);

  useEffect(() => {
    let live = true;
    api
      .GET("/api/datasets/{did}/episodes", {
        params: { path: { did: datasetId }, query: { offset, limit: PAGE, q: q || undefined } },
      })
      .catch(() => ({ data: undefined, error: offline }))
      .then((res) => {
        if (!live) return;
        setError(res.data ? null : errorMessage(res.error, "Không đọc được danh sách episode"));
        if (!res.data) return;
        setList(res.data);
        const first = res.data.episodes?.[0]?.episode;
        if (first !== undefined) setCurrent((c) => c ?? first);
      });
    return () => {
      live = false;
    };
  }, [datasetId, offset, q]);

  if (!list) return error ? <Notice tone="error">{error}</Notice> : <p className="text-sm text-muted-foreground">Đang tải episode…</p>;
  const rows = list.episodes ?? [];

  return (
    <div className="grid items-start gap-4 lg:grid-cols-[20rem_minmax(0,1fr)]">
      <div className="grid gap-2">
        <input
          aria-label="Tìm episode"
          placeholder="Tìm theo prompt hoặc số episode"
          className="h-9 rounded-md border bg-background px-2 text-sm"
          value={text}
          onChange={(e) => setText(e.target.value)}
        />
        {error ? <Notice tone="error">{error}</Notice> : null}
        <ul className="m-0 max-h-[36rem] list-none divide-y overflow-auto rounded-xl border bg-card p-0">
          {rows.map((e) => (
            <li key={e.episode}>
              <button
                type="button"
                aria-pressed={e.episode === current}
                onClick={() => setCurrent(e.episode)}
                className={cn("grid w-full gap-0.5 px-3 py-2 text-left text-xs hover:bg-muted", e.episode === current && "bg-primary/10")}
              >
                <span className="flex justify-between gap-2">
                  <b className="mono">episode {e.episode}</b>
                  <span className="text-muted-foreground">{formatNumber(e.seconds)} s</span>
                </span>
                <span className="line-clamp-2 text-muted-foreground">{e.task ?? "—"}</span>
              </button>
            </li>
          ))}
          {rows.length === 0 ? <li className="p-3 text-sm text-muted-foreground">Không có episode nào khớp.</li> : null}
        </ul>
        <div className="flex items-center justify-between gap-2 text-xs text-muted-foreground">
          <Button disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE))}>Trước</Button>
          <span className="tabular-nums">
            {rows.length ? `${offset + 1}–${offset + rows.length}` : 0} / {list.total}
          </span>
          <Button disabled={offset + PAGE >= list.total} onClick={() => setOffset(offset + PAGE)}>Sau</Button>
        </div>
      </div>
      {current === null ? null : <EpisodeView key={current} datasetId={datasetId} episode={current} />}
    </div>
  );
}

function EpisodeView({ datasetId, episode }: { datasetId: string; episode: number }) {
  const [detail, setDetail] = useState<Detail | null>(null);
  const [series, setSeries] = useState<Series | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [seriesError, setSeriesError] = useState<string | null>(null);
  const [t, setT] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [broken, setBroken] = useState<string[]>([]);
  const videos = useRef<Record<string, HTMLVideoElement | null>>({});

  useEffect(() => {
    let live = true;
    const params = { path: { did: datasetId, ep: episode } };
    api
      .GET("/api/datasets/{did}/episodes/{ep}", { params })
      .catch(() => ({ data: undefined, error: offline }))
      .then((res) => {
        if (!live) return;
        if (res.data) {
          setDetail(res.data);
          // Tự phát: khung đầu thường là lúc camera chưa nhìn vào vật (ảnh trơn), để đứng yên trông như video hỏng.
          setPlaying(Object.values(res.data.videos ?? {}).some((v) => v.available));
        } else setError(errorMessage(res.error, "Không đọc được episode"));
      });
    api
      .GET("/api/datasets/{did}/episodes/{ep}/series", { params })
      .catch(() => ({ data: undefined, error: offline }))
      .then((res) => {
        if (!live) return;
        if (res.data) setSeries(res.data);
        else setSeriesError(errorMessage(res.error, "Không đọc được state / action"));
      });
    return () => {
      live = false;
    };
  }, [datasetId, episode]);

  const cams = useMemo(() => Object.entries(detail?.videos ?? {}), [detail]);
  const fps = detail?.fps || 25;
  const frames = series?.frames?.length || detail?.length || 1;
  const end = Math.max(0, (frames - 1) / fps);

  // Camera đầu tiên là đồng hồ cho các camera khác và biểu đồ (video nào lệch quá 0,15 s thì kéo về). Không tự đếm giờ theo
  // khung vẽ: trình duyệt vẽ chậm thì video bị kéo lùi, thành quay chậm.
  useEffect(() => {
    if (!playing) return;
    let raf = 0;
    let last = performance.now();
    let now = t >= end ? 0 : t;
    let started = false;
    const each = (fn: (el: HTMLVideoElement, from: number) => void) =>
      cams.forEach(([cam, v]) => {
        const el = videos.current[cam];
        if (el && el.readyState >= 1) fn(el, v.from ?? 0);
      });
    const tick = (at: number) => {
      const lead = cams.map(([cam, v]) => ({ el: videos.current[cam], from: v.from ?? 0 })).find((v) => v.el && !v.el.error);
      if (!lead?.el) now += (at - last) / 1000;
      else if (started && lead.el.ended) now = end;
      else if (started && !lead.el.seeking) now = Math.max(0, lead.el.currentTime - lead.from);
      last = at;
      if (now >= end) {
        each((el) => el.pause());
        setT(end);
        setPlaying(false);
        return;
      }
      each((el, from) => {
        if (Math.abs(el.currentTime - from - now) > 0.15 && !el.seeking) el.currentTime = from + now;
        if (el.paused && !el.ended) void el.play().catch(() => undefined);
      });
      if (lead?.el && lead.el.readyState >= 1) started = true; // đã đặt đúng vị trí ở trên, từ giờ đọc giờ của nó
      setT(now);
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => {
      cancelAnimationFrame(raf);
      each((el) => el.pause());
    };
    // `t` chỉ là điểm bắt đầu phát: không chạy lại effect mỗi khung hình
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [playing, cams, end]);

  function seek(to: number) {
    setPlaying(false);
    setT(to);
    cams.forEach(([cam, v]) => {
      const el = videos.current[cam];
      if (el) el.currentTime = (v.from ?? 0) + to + 0.5 / fps; // giữa khung hình, không rơi về khung trước
    });
  }

  if (error) return <Notice tone="error">{error}</Notice>;
  if (!detail) return <p className="text-sm text-muted-foreground">Đang tải episode {episode}…</p>;
  const frame = Math.min(frames - 1, Math.floor(t * fps + 1e-6));

  return (
    <div className="grid min-w-0 gap-4 rounded-xl border bg-card p-4">
      <div>
        <h3 className="m-0 font-medium">Episode {episode}</h3>
        <p className="mt-1 text-sm">“{detail.task ?? "—"}”</p>
        <p className="mt-1 text-xs text-muted-foreground">
          {detail.length ?? "?"} bước · {formatNumber(detail.seconds)} s · {fps} FPS · {cams.length} camera
        </p>
      </div>
      <div className="flex items-center gap-3">
        <Button kind="primary" onClick={() => setPlaying((p) => !p)}>{playing ? "Dừng" : "Phát"}</Button>
        <input
          type="range"
          aria-label="Khung hình"
          className="min-w-0 flex-1"
          min={0}
          max={frames - 1}
          value={frame}
          onChange={(e) => seek(Number(e.target.value) / fps)}
        />
        <span className="mono text-xs tabular-nums">khung {frame}/{frames - 1} · {formatNumber(t, 2)} s</span>
      </div>
      {cams.length ? (
        <div className={cn("grid gap-3 sm:grid-cols-2", cams.length > 2 && "xl:grid-cols-3")}>
          {cams.map(([cam, v]) => (
            <figure key={cam} className="m-0 grid gap-1">
              {v.available && !broken.includes(cam) ? (
                <video
                  ref={(el) => {
                    videos.current[cam] = el;
                  }}
                  src={v.url}
                  muted
                  playsInline
                  preload="auto"
                  onLoadedMetadata={(e) => {
                    e.currentTarget.currentTime = (v.from ?? 0) + t + 0.5 / fps;
                  }}
                  onError={() => setBroken((b) => [...b, cam])}
                  className="aspect-square w-full rounded-lg border bg-black object-contain"
                />
              ) : (
                <div className="grid aspect-square place-items-center rounded-lg border text-xs text-muted-foreground">
                  {v.available ? "Trình duyệt không phát được video này" : "Không có video trên máy này"}
                </div>
              )}
              <figcaption className="mono text-xs text-muted-foreground">{cam}</figcaption>
            </figure>
          ))}
        </div>
      ) : (
        <Notice>Dataset này không có camera.</Notice>
      )}
      {series ? (
        <StateAction series={series} names={detail.feature_names} frame={frame} fps={fps} onSeek={(f) => seek(f / fps)} />
      ) : seriesError ? (
        <Notice tone="warn">Không có state / action: {seriesError}</Notice>
      ) : (
        <p className="text-sm text-muted-foreground">Đang tải state / action…</p>
      )}
    </div>
  );
}

const W = 720;
const H = 200;
const PAD = { left: 48, right: 10, top: 10, bottom: 22 };

/** Đường state và action của một chiều theo thời gian, và giá trị mọi chiều ở khung đang xem. */
function StateAction({ series, names, frame, fps, onSeek }: {
  series: Series;
  names: unknown;
  frame: number;
  fps: number;
  onSeek: (frame: number) => void;
}) {
  const state = useMemo(() => series.state ?? [], [series]);
  const action = useMemo(() => series.action ?? [], [series]);
  const dims = useMemo(() => {
    const s = dimNames(names, "state", state[0]?.length ?? 0);
    const a = dimNames(names, "action", action[0]?.length ?? 0).map((n) => n.replace(/_target$/, ""));
    // Ghép state với action theo tên; không trùng tên thì mỗi bên một dòng.
    return [
      ...s.map((name, i) => ({ name, s: i, a: a.indexOf(name) })),
      ...a.flatMap((name, i) => (s.includes(name) ? [] : [{ name, s: -1, a: i }])),
    ];
  }, [names, state, action]);
  // Mở sẵn chiều chuyển động nhiều nhất trong episode.
  const busiest = useMemo(() => {
    let best = 0;
    let range = -1;
    dims.forEach((d, i) => {
      const v = d.s >= 0 ? state.map((r) => r[d.s]) : action.map((r) => r[d.a]);
      const spread = Math.max(...v) - Math.min(...v);
      if (spread > range) [best, range] = [i, spread];
    });
    return best;
  }, [dims, state, action]);
  const [picked, setPicked] = useState<number | null>(null);
  const index = picked ?? busiest;
  const dim = dims[index];
  const n = Math.max(state.length, action.length);

  const plot = useMemo(() => {
    if (!dim) return null;
    const s = dim.s >= 0 ? state.map((r) => r[dim.s]) : [];
    const a = dim.a >= 0 ? action.map((r) => r[dim.a]) : [];
    let lo = Math.min(...s, ...a);
    let hi = Math.max(...s, ...a);
    if (hi - lo < 1e-3) [lo, hi] = [lo - 0.01, hi + 0.01];
    const x = (i: number) => PAD.left + (i / Math.max(1, n - 1)) * (W - PAD.left - PAD.right);
    const y = (v: number) => PAD.top + ((hi - v) / (hi - lo)) * (H - PAD.top - PAD.bottom);
    const path = (v: number[]) => v.map((p, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(p).toFixed(1)}`).join("");
    return { lo, hi, x, s: path(s), a: path(a) };
  }, [dim, state, action, n]);

  if (!dim || !plot) return <Notice>Episode này không có state / action.</Notice>;
  return (
    <div className="grid min-w-0 gap-3">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-sm">
        <b className="mono">{dim.name}</b>
        {dim.s >= 0 ? <span className="flex items-center gap-1.5"><span className="h-0.5 w-4 bg-chart-1" />state</span> : null}
        {dim.a >= 0 ? <span className="flex items-center gap-1.5"><span className="h-0.5 w-4 bg-chart-2" />action</span> : null}
        <span className="text-xs text-muted-foreground">Bấm vào biểu đồ để tới khung đó</span>
      </div>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="w-full cursor-crosshair"
        role="img"
        aria-label={`state và action của ${dim.name} theo thời gian`}
        onClick={(e) => {
          const box = e.currentTarget.getBoundingClientRect();
          const px = ((e.clientX - box.left) / box.width) * W;
          const f = ((px - PAD.left) / (W - PAD.left - PAD.right)) * (n - 1);
          onSeek(Math.min(n - 1, Math.max(0, Math.round(f))));
        }}
      >
        {[plot.lo, (plot.lo + plot.hi) / 2, plot.hi].map((v, i) => {
          const y = H - PAD.bottom - (i / 2) * (H - PAD.top - PAD.bottom);
          return (
            <g key={i}>
              <line x1={PAD.left} x2={W - PAD.right} y1={y} y2={y} className="stroke-border" />
              <text x={PAD.left - 6} y={y + 4} textAnchor="end" className="fill-muted-foreground text-[11px]">{formatNumber(v, 2)}</text>
            </g>
          );
        })}
        <text x={PAD.left} y={H - 5} className="fill-muted-foreground text-[11px]">0 s</text>
        <text x={W - PAD.right} y={H - 5} textAnchor="end" className="fill-muted-foreground text-[11px]">{formatNumber((n - 1) / fps)} s</text>
        <path d={plot.a} fill="none" strokeWidth={1.5} className="stroke-chart-2" />
        <path d={plot.s} fill="none" strokeWidth={1.5} className="stroke-chart-1" />
        <line x1={plot.x(frame)} x2={plot.x(frame)} y1={PAD.top} y2={H - PAD.bottom} className="stroke-foreground" />
      </svg>
      <div className="max-h-72 overflow-auto rounded-lg border">
        <table className="w-full text-left text-xs">
          <thead className="sticky top-0 bg-card text-muted-foreground">
            <tr>
              <th className="p-2 font-medium">Chiều ({dims.length})</th>
              <th className="p-2 text-right font-medium">State</th>
              <th className="p-2 text-right font-medium">Action</th>
            </tr>
          </thead>
          <tbody>
            {dims.map((d, i) => (
              <tr key={`${d.name}-${i}`} className={cn("border-t", i === index && "bg-primary/10")}>
                <td className="px-2 py-1">
                  <button type="button" className="mono hover:underline" onClick={() => setPicked(i)}>{d.name}</button>
                </td>
                <td className="mono px-2 py-1 text-right tabular-nums">{d.s >= 0 ? formatNumber(state[frame]?.[d.s], 3) : "—"}</td>
                <td className="mono px-2 py-1 text-right tabular-nums">{d.a >= 0 ? formatNumber(action[frame]?.[d.a], 3) : "—"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
