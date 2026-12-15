"use client";

import { ChevronDown, ListTodo, Loader2 } from "lucide-react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useCallback, useEffect, useRef, useState } from "react";

import { Tag } from "@/components/app";
import { api, type Schema } from "@/lib/api/client";
import { JOB_KIND } from "@/lib/flow";
import { isJobActive } from "@/lib/format";
import { flowSteps, JobSteps as StepList } from "@/components/JobSteps";
import { jobGpu, jobOutcome } from "@/lib/jobs";
import { cn } from "@/lib/utils";
import { announceDropup, useCloseOnOtherDropup } from "@/lib/dropup";

type Job = Schema<"JobSummary">;

const OPEN_KEY = "queue-dock-open";
const SEEN_KEY = "queue-dock-seen";
const FAST_MS = 3000; // có job đang chạy / chờ
const SLOW_MS = 15000; // hàng chờ trống
const RECENT = 4; // job xong gần nhất hiện dưới danh sách
const RECENT_HOURS = 24;

function read(key: string): string | null {
  try {
    return window.localStorage.getItem(key);
  } catch {
    return null;
  }
}

function write(key: string, value: string): void {
  try {
    window.localStorage.setItem(key, value);
  } catch {
    // trình duyệt chặn lưu cục bộ: hộp vẫn chạy, chỉ không nhớ trạng thái
  }
}

/** "12 phút", "1 giờ 05" từ mốc ISO tới bây giờ (giờ máy chủ và máy người xem coi như cùng múi). */
function since(iso: string | null | undefined, now: number): string | null {
  if (!iso) return null;
  const t = Date.parse(iso);
  if (Number.isNaN(t)) return null;
  const min = Math.max(0, Math.round((now - t) / 60000));
  if (min < 60) return `${min} phút`;
  return `${Math.floor(min / 60)} giờ ${String(min % 60).padStart(2, "0")}`;
}

function title(job: Job): string {
  return job.name || `job ${job.id}`;
}

const doneCount = (j: Job) => flowSteps(j).filter((x) => x.state === "done").length;

/**
 * Hàng chờ dạng hộp nổi góc dưới phải, có ở mọi màn: thu gọn thì là một nút đếm job đang chạy / chờ; mở ra thì liệt kê
 * job đang chạy, job chờ (theo thứ tự vào hàng) và vài job vừa xong, mỗi dòng dẫn tới chi tiết job. Lấy từ `GET /api/jobs`
 * (3 giây một lần khi có job, 15 giây khi trống; dừng khi tab ẩn). Màn /jobs đầy đủ vẫn ở "Xem tất cả".
 */
export function QueueDock() {
  const pathname = usePathname();
  const [jobs, setJobs] = useState<Job[] | null>(null);
  const [failed, setFailed] = useState(false);
  const [open, setOpen] = useState(false);
  // Menu tài khoản mở thì đóng hộp (và nhớ là đã đóng), vì hai drop-up nằm chồng chỗ nhau.
  const closeForOther = useCallback(() => {
    setOpen(false);
    write(OPEN_KEY, "0");
  }, []);
  useCloseOnOtherDropup("queue", closeForOther);
  const [seen, setSeen] = useState(0);
  // Mốc "đã thấy" trước lần mở hộp gần nhất: job xong sau mốc này sáng lên khi hộp mở ra.
  const [litSince, setLitSince] = useState(0);
  const [now, setNow] = useState(() => Date.now());
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  // Job vừa chuyển từ đang chạy / chờ sang kết thúc trong lúc trang mở: dòng sáng lên, nút thu gọn nháy vòng.
  const prevActive = useRef<Set<number> | null>(null);
  const [justDone, setJustDone] = useState<Set<number>>(() => new Set());
  // Số bước đã xong của mỗi job đang chạy ở lần cập nhật trước: bước xong thêm sau đó thì vẽ dấu tick.
  const prevDone = useRef<Map<number, number> | null>(null);
  const [drawFrom, setDrawFrom] = useState<Map<number, number>>(() => new Map());

  useEffect(() => {
    setOpen(read(OPEN_KEY) === "1");
    // Lần đầu (chưa lưu mốc): coi mọi job đã xong là đã thấy, không báo chấm cho job cũ.
    const stored = Number(read(SEEN_KEY));
    const start = stored > 0 ? stored : Date.now();
    if (!(stored > 0)) write(SEEN_KEY, String(start));
    setSeen(start);
    setLitSince(start);
  }, []);

  const load = useCallback(async () => {
    const { data, error } = await api.GET("/api/jobs").catch(() => ({ data: undefined, error: true }));
    setNow(Date.now());
    if (error || !data) {
      setFailed(true);
      return null;
    }
    setFailed(false);
    setJobs(data);
    const activeNow = new Set(data.filter((j) => isJobActive(j.status)).map((j) => j.id));
    if (prevActive.current) {
      const ended = data.filter((j) => prevActive.current!.has(j.id) && !activeNow.has(j.id)).map((j) => j.id);
      if (ended.length) setJustDone((cur) => new Set([...cur, ...ended]));
    }
    prevActive.current = activeNow;
    const nowDone = new Map(data.filter((j) => j.status === "running").map((j) => [j.id, doneCount(j)]));
    if (prevDone.current) {
      const prev = prevDone.current;
      setDrawFrom(new Map([...nowDone].filter(([id, n]) => prev.has(id) && n > prev.get(id)!).map(([id]) => [id, prev.get(id)!])));
    }
    prevDone.current = nowDone;
    return data;
  }, []);

  useEffect(() => {
    let stopped = false;
    async function tick() {
      if (document.visibilityState === "hidden") {
        timer.current = setTimeout(tick, SLOW_MS);
        return;
      }
      const data = await load();
      if (stopped) return;
      const busy = (data ?? []).some((j) => isJobActive(j.status));
      timer.current = setTimeout(tick, busy ? FAST_MS : SLOW_MS);
    }
    tick();
    const onVisible = () => {
      if (document.visibilityState === "visible") load();
    };
    document.addEventListener("visibilitychange", onVisible);
    return () => {
      stopped = true;
      if (timer.current) clearTimeout(timer.current);
      document.removeEventListener("visibilitychange", onVisible);
    };
  }, [load]);

  const list = jobs ?? [];
  const running = list.filter((j) => j.status === "running");
  const queued = list.filter((j) => j.status === "queued").sort((a, b) => a.id - b.id);
  const cutoff = now - RECENT_HOURS * 3600_000;
  const recent = list
    .filter((j) => !isJobActive(j.status) && j.ended && Date.parse(j.ended) >= cutoff)
    .sort((a, b) => Date.parse(b.ended ?? "") - Date.parse(a.ended ?? ""))
    .slice(0, RECENT);
  // Job xong sau lần mở hộp gần nhất: chấm báo trên nút thu gọn.
  const fresh = recent.filter((j) => Date.parse(j.ended ?? "") > seen).length;

  function toggle() {
    const next = !open;
    setOpen(next);
    write(OPEN_KEY, next ? "1" : "0");
    if (next) {
      announceDropup("queue"); // mở hộp Hàng chờ thì đóng menu tài khoản
      const t = Date.now();
      setLitSince(seen);
      setSeen(t);
      write(SEEN_KEY, String(t));
    }
  }

  // Màn /jobs đã là hàng chờ đầy đủ: không chồng thêm hộp nổi lên nó.
  if (pathname === "/jobs") return null;

  const active = running.length + queued.length;
  const summary = failed
    ? "không kết nối được"
    : jobs === null
      ? "đang tải…"
      : active === 0
        ? "trống"
        : [running.length ? `${running.length} đang chạy` : "", queued.length ? `${queued.length} chờ` : ""]
            .filter(Boolean)
            .join(" · ");

  return (
    <div className="pointer-events-none fixed bottom-4 left-4 z-30 flex flex-col items-start gap-2 md:left-[96px] print:hidden">
      {open ? (
        <div
          id="queue-dock-panel"
          className="dock-in pointer-events-auto w-[min(22rem,calc(100vw-2rem))] overflow-hidden rounded-lg border bg-background shadow-lg"
        >
          <div className="flex items-center justify-between border-b px-3 py-2">
            <span className="text-sm font-medium">Hàng chờ</span>
            <span className="text-xs text-muted-foreground">{active > 0 ? summary : "mỗi GPU 1 job"}</span>
          </div>
          <div className="max-h-[50vh] overflow-y-auto">
            {failed ? (
              <p className="px-3 py-3 text-sm text-muted-foreground">Không kết nối được backend.</p>
            ) : active === 0 && recent.length === 0 ? (
              <div className="grid justify-items-center gap-1 px-3 py-4 text-center">
                {/* eslint-disable-next-line @next/next/no-img-element -- ảnh minh hoạ SVG tĩnh */}
                <img src="/images/all-done-shelf.svg" alt="" width={112} height={84} className="h-auto w-28" />
                <p className="m-0 text-sm text-muted-foreground">Không có job nào đang chạy hay chờ.</p>
              </div>
            ) : null}
            <ul className="divide-y">
              {[...running, ...queued].map((j, i) => (
                <li key={j.id}>
                  <Link
                    href={`/jobs/${j.id}`}
                    className="flex items-start gap-2 px-3 py-2 text-sm hover:bg-muted/60"
                  >
                    {j.status === "running" ? (
                      <Loader2 aria-hidden className="mt-0.5 size-4 shrink-0 animate-spin text-primary" />
                    ) : (
                      <span className="mt-0.5 w-4 shrink-0 text-center text-xs text-muted-foreground">
                        {i - running.length + 1}
                      </span>
                    )}
                    <span className="min-w-0 flex-1">
                      <span className="mono block truncate">{title(j)}</span>
                      <span className="block text-xs text-muted-foreground">
                        {JOB_KIND[j.type ?? ""] ?? j.type ?? "job"}
                        {jobGpu(j) ? ` · ${jobGpu(j)}` : ""}
                        {j.status === "running"
                          ? ` · đã chạy ${since(j.started, now) ?? "?"}`
                          : ` · chờ từ ${since(j.created, now) ?? "?"} trước`}
                      </span>
                      {/* Job nhiều bước: tick từng bước theo file trạng thái của runner. Job khác không có tiến độ
                          từng phần: chỉ vệt "đang chạy", không giả phần trăm. */}
                      {j.status === "running" ? (
                        flowSteps(j).length ? (
                          <StepList steps={flowSteps(j)} drawFrom={drawFrom.get(j.id)} />
                        ) : (
                          <span aria-hidden className="run-line mt-1.5 block" />
                        )
                      ) : null}
                    </span>
                  </Link>
                </li>
              ))}
            </ul>
            {recent.length > 0 ? (
              <>
                <div className="border-t px-3 pt-2 pb-1 text-xs text-muted-foreground">Vừa xong</div>
                <ul className="divide-y">
                  {recent.map((j) => {
                    const o = jobOutcome(j);
                    const steps = flowSteps(j);
                    const lit = justDone.has(j.id) || Date.parse(j.ended ?? "") > litSince;
                    return (
                      <li key={j.id} className={cn(lit && "row-changed")}>
                        <Link href={`/jobs/${j.id}`} className="block px-3 py-1.5 text-sm hover:bg-muted/60">
                          <span className="flex items-center gap-2">
                            <span className="mono min-w-0 flex-1 truncate">{title(j)}</span>
                            <Tag tone={o.tone}>{o.label}</Tag>
                          </span>
                          {steps.length ? <StepList steps={steps} /> : null}
                        </Link>
                      </li>
                    );
                  })}
                </ul>
              </>
            ) : null}
          </div>
          <div className="border-t px-3 py-2 text-sm">
            <Link href="/jobs">Xem tất cả</Link>
          </div>
        </div>
      ) : null}
      <button
        type="button"
        data-tour="queue"
        onClick={toggle}
        aria-expanded={open}
        aria-controls="queue-dock-panel"
        // Đổi key khi có job vừa xong để vòng nháy chạy lại cho lần báo mới.
        key={!open && justDone.size ? `done-${justDone.size}` : "dock"}
        className={cn(
          "pointer-events-auto relative flex items-center gap-2 rounded-full border bg-background px-3.5 py-2 text-sm shadow-md",
          "transition-colors hover:bg-muted focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none",
          !open && justDone.size > 0 && "ping-once",
        )}
      >
        {running.length ? (
          <Loader2 aria-hidden className="size-4 animate-spin text-primary" />
        ) : (
          <ListTodo aria-hidden className="size-4" />
        )}
        <span className="font-medium">Hàng chờ</span>
        {/* Màn hẹp: chỉ hiện số job đang chạy / chờ để nút nhỏ, ít che nội dung. */}
        <span className="hidden text-muted-foreground sm:inline">{summary}</span>
        {active > 0 ? <span className="font-medium tabular-nums sm:hidden">{active}</span> : null}
        <ChevronDown
          aria-hidden
          className={cn("size-4 transition-transform duration-300 ease-[var(--ease-layout)]", open ? "" : "rotate-180")}
        />
        {!open && fresh > 0 ? (
          <span
            className="absolute -top-1 -right-1 flex size-5 items-center justify-center rounded-full bg-primary text-[11px] font-semibold text-primary-foreground"
            aria-label={`${fresh} job vừa xong`}
          >
            {fresh}
          </span>
        ) : null}
      </button>
    </div>
  );
}
