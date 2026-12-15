"use client";

import { CircleHelp, X } from "lucide-react";
import { usePathname, useRouter } from "next/navigation";
import { createContext, useCallback, useContext, useEffect, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";

import { GUIDE } from "@/lib/nav";
import { TOUR_HINT_KEY, tourFor, tourSeenKey, type TourStep } from "@/lib/tours";
import { cn } from "@/lib/utils";

/**
 * Tour từng màn (phương án A): màn tối đi, vùng sáng khoanh component của bước đang xem, ô giải thích đứng cạnh.
 * Lần đầu vào một màn có tour thì tự chạy; xem xong hay bỏ qua thì lưu "đã xem" theo tài khoản + màn ở localStorage.
 * Nút (?) cạnh AI Copilot chạy lại tour của màn đang mở, màn không có tour thì mở trang Hướng dẫn.
 */

type TourCtx = { start: () => boolean; running: boolean; hint: boolean };

const Ctx = createContext<TourCtx>({ start: () => false, running: false, hint: false });

const AUTO_DELAY_MS = 600;
const WAIT_TARGET_MS = 2500;
const HINT_MS = 4500;

function findTarget(name: string): HTMLElement | null {
  for (const el of document.querySelectorAll<HTMLElement>(`[data-tour="${name}"]`)) {
    const r = el.getBoundingClientRect();
    if (r.width > 0 && r.height > 0) return el;
  }
  return null;
}

/** Element nằm trong lớp ghim (topbar sticky, cụm nút fixed góc phải, sidebar): không cuộn chui dưới topbar. */
function isPinned(el: HTMLElement): boolean {
  for (let n: HTMLElement | null = el; n && n !== document.body; n = n.parentElement) {
    const p = getComputedStyle(n).position;
    if (p === "fixed" || p === "sticky") return true;
  }
  return false;
}

function store(fn: () => void) {
  try {
    fn();
  } catch {
    // localStorage bị chặn (chế độ riêng tư): tour vẫn chạy, chỉ không nhớ đã xem.
  }
}

function readStore(key: string): string | null {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}

export function TourProvider({ user, children }: { user: string | null; children: React.ReactNode }) {
  const pathname = usePathname();
  const [steps, setSteps] = useState<TourStep[] | null>(null);
  const [idx, setIdx] = useState(0);
  const [hint, setHint] = useState(false);
  const pathRef = useRef(pathname);
  pathRef.current = pathname;

  const start = useCallback(() => {
    const all = tourFor(pathRef.current);
    const shown = all?.filter((s) => findTarget(s.target)) ?? [];
    if (!shown.length) return false;
    setHint(false);
    setIdx(0);
    setSteps(shown);
    return true;
  }, []);

  const finish = useCallback(
    (skipped: boolean) => {
      setSteps(null);
      store(() => localStorage.setItem(tourSeenKey(user, pathRef.current), skipped ? "skipped" : "done"));
      if (skipped && !readStore(TOUR_HINT_KEY)) {
        store(() => localStorage.setItem(TOUR_HINT_KEY, "1"));
        setHint(true);
      }
      document.querySelector<HTMLElement>("[data-tour-help]")?.focus({ preventScroll: true });
    },
    [user],
  );

  // Đổi màn: đóng tour đang chạy; màn có tour mà chưa xem thì chờ component hiện ra rồi tự chạy.
  useEffect(() => {
    setSteps(null);
    const all = tourFor(pathname);
    if (!all || readStore(tourSeenKey(user, pathname))) return;
    const began = Date.now();
    let timer = 0;
    const tick = () => {
      const waited = Date.now() - began;
      // Chờ mọi component của tour hiện ra (dữ liệu tải sau), quá hạn thì chạy với những bước đang có.
      const found = all.filter((s) => findTarget(s.target)).length;
      if ((found === all.length || (waited >= WAIT_TARGET_MS && found > 0)) && start()) return;
      if (waited < WAIT_TARGET_MS) timer = window.setTimeout(tick, 250);
    };
    timer = window.setTimeout(tick, AUTO_DELAY_MS);
    return () => window.clearTimeout(timer);
  }, [pathname, user, start]);

  useEffect(() => {
    if (!hint) return;
    const t = window.setTimeout(() => setHint(false), HINT_MS);
    return () => window.clearTimeout(t);
  }, [hint]);

  const value: TourCtx = { start, running: steps !== null, hint };

  return (
    <Ctx.Provider value={value}>
      {children}
      {steps ? (
        <TourOverlay
          steps={steps}
          idx={idx}
          onBack={() => setIdx((i) => Math.max(0, i - 1))}
          onNext={() => (idx >= steps.length - 1 ? finish(false) : setIdx(idx + 1))}
          onSkip={() => finish(true)}
        />
      ) : null}
    </Ctx.Provider>
  );
}

type Box = { x: number; y: number; w: number; h: number; vw: number; vh: number; ceil: number };

const PAD = 6;
const GAP = 14;
const EDGE = 8;
/** Màn hẹp: ô giải thích cách đáy thêm một đoạn, để thanh điều hướng của điện thoại (home indicator) không che. */
const TIP_BOTTOM = "calc(env(safe-area-inset-bottom, 0px) + 28px)";

/** Khung sáng = phần component đang nằm trong vùng nội dung (dưới topbar, chừa EDGE), để cả bốn cạnh viền luôn thấy
 *  được kể cả khi component cao hơn màn hình; cuộn trang thì khung co giãn theo phần đang hiện. Topbar là lớp nằm trên
 *  nội dung, nên phần component chui dưới topbar bị cắt đúng ở mép dưới topbar (ceil). */
function spotRect(b: Box, floor: number | null) {
  const left = Math.max(b.x - PAD, EDGE);
  const top = Math.max(b.y - PAD, b.ceil);
  const right = Math.min(b.x + b.w + PAD, b.vw - EDGE);
  const bottom = Math.min(b.y + b.h + PAD, floor ?? b.vh - EDGE);
  return { left, top, width: Math.max(0, right - left), height: Math.max(0, bottom - top) };
}

function TourOverlay({
  steps,
  idx,
  onBack,
  onNext,
  onSkip,
}: {
  steps: TourStep[];
  idx: number;
  onBack: () => void;
  onNext: () => void;
  onSkip: () => void;
}) {
  const step = steps[idx];
  const last = idx === steps.length - 1;
  const [box, setBox] = useState<Box | null>(null);
  const [moving, setMoving] = useState(false);
  // Màn hẹp, ô giải thích nằm ở đáy: khung sáng dừng ngay trên ô đó để không mất cạnh dưới.
  const [floor, setFloor] = useState<number | null>(null);
  const [pos, setPos] = useState<React.CSSProperties>({ visibility: "hidden" });
  const tipRef = useRef<HTMLDivElement>(null);
  const nextRef = useRef<HTMLButtonElement>(null);

  // Đưa component vào giữa màn nếu đang khuất, rồi bám theo vị trí của nó (cuộn, đổi khổ, nội dung tải thêm).
  useEffect(() => {
    const el = findTarget(step.target);
    if (!el) {
      onNext();
      return;
    }
    // Cuộn cho component vào tầm nhìn: dưới header 56px; màn hẹp thì chừa đáy cho ô giải thích (~240px).
    const r = el.getBoundingClientRect();
    const vh = window.innerHeight;
    const narrow = window.innerWidth < 640;
    const topSafe = 72;
    const bottomSafe = vh - (narrow ? 290 : 16);
    if (r.top < topSafe || r.bottom > bottomSafe) {
      const room = bottomSafe - topSafe;
      const dy = !narrow && r.height < room ? r.top - topSafe - (room - r.height) / 2 : r.top - topSafe;
      const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      window.scrollBy({ top: dy, behavior: reduce ? "auto" : "smooth" });
    }
    const pinned = isPinned(el);
    let frame = 0;
    let prev = "";
    const loop = () => {
      const t = findTarget(step.target);
      if (t) {
        const b = t.getBoundingClientRect();
        // Component trong lớp ghim (nút ?, Copilot, sidebar…) thì không cắt; nội dung cuộn thì luôn cắt ở mép dưới
        // topbar, kể cả khi đã chui hẳn dưới topbar (khung khi đó cao 0, không vẽ gì).
        const bar = document.querySelector("header")?.getBoundingClientRect().bottom ?? 0;
        const ceil = pinned ? EDGE : Math.max(EDGE, bar);
        const next = { x: b.left, y: b.top, w: b.width, h: b.height, vw: window.innerWidth, vh: window.innerHeight, ceil };
        const sig = `${Math.round(next.x)},${Math.round(next.y)},${Math.round(next.w)},${Math.round(next.h)},${next.vw},${next.vh},${Math.round(ceil)}`;
        if (sig !== prev) {
          prev = sig;
          setBox(next);
        }
      }
      frame = requestAnimationFrame(loop);
    };
    loop();
    // Khung chỉ trượt trong lúc chuyển bước (kể cả đoạn trang tự cuộn tới component); sau đó bám sát khi cuộn tay.
    setMoving(true);
    const settle = window.setTimeout(() => setMoving(false), 900);
    return () => {
      cancelAnimationFrame(frame);
      window.clearTimeout(settle);
    };
    // onNext đổi theo idx; chỉ cần chạy lại khi sang bước khác.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [step.target]);

  useEffect(() => {
    nextRef.current?.focus({ preventScroll: true });
  }, [idx]);

  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      if (e.key === "Escape") {
        e.preventDefault();
        onSkip();
      } else if (e.key === "ArrowRight") onNext();
      else if (e.key === "ArrowLeft") onBack();
    }
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [onBack, onNext, onSkip]);

  // Ô giải thích: dưới component, hết chỗ thì lên trên, vẫn không vừa thì sang bên; màn hẹp thì nằm ở đáy.
  useLayoutEffect(() => {
    const tip = tipRef.current;
    if (!tip || !box) return;
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    const w = tip.offsetWidth;
    const h = tip.offsetHeight;
    if (vw < 640) {
      // Màn hẹp: ô giải thích trải ngang ở đáy; component nằm dưới đáy mà trang hết chỗ cuộn thì lên đầu.
      const covered = box.y + box.h + PAD > vh - h - 48;
      setPos(covered && box.y - PAD > 64 + h ? { left: 12, right: 12, top: 64 } : { left: 12, right: 12, bottom: TIP_BOTTOM });
      return;
    }
    let top = box.y + box.h + PAD + GAP;
    let left = box.x;
    if (top + h > vh - EDGE) top = box.y - PAD - GAP - h;
    if (top < EDGE) {
      top = Math.min(Math.max(EDGE, box.y), vh - h - EDGE);
      left = box.x - PAD - GAP - w;
      if (left < EDGE) left = box.x + box.w + PAD + GAP;
    }
    left = Math.min(Math.max(EDGE, left), vw - w - EDGE);
    setPos({ left, top });
  }, [box, idx]);

  useLayoutEffect(() => {
    const tip = tipRef.current;
    setFloor(tip && pos.bottom !== undefined ? tip.getBoundingClientRect().top - EDGE : null);
  }, [pos]);

  return createPortal(
    <>
      {/* Chặn bấm vào app trong lúc xem; Esc hoặc Bỏ qua để thoát. */}
      <div className="fixed inset-0 z-[70]" aria-hidden />
      {box
        ? (() => {
            const rect = spotRect(box, floor);
            return (
              <div
                className="tour-spot fixed z-[71]"
                data-moving={moving ? "" : undefined}
                data-clipped={box.y - PAD < box.ceil ? "" : undefined}
                data-empty={rect.height === 0 || rect.width === 0 ? "" : undefined}
                style={rect}
                aria-hidden
              />
            );
          })()
        : null}
      <div
        ref={tipRef}
        key={idx}
        role="dialog"
        aria-modal="true"
        aria-labelledby="tour-title"
        aria-describedby="tour-text"
        className="tour-tip fixed z-[72] w-80 max-w-[calc(100vw-24px)] rounded-xl border bg-popover p-4 text-popover-foreground shadow-lg max-sm:w-auto"
        style={pos}
      >
        <div className="flex items-center justify-between gap-2">
          <p className="m-0 text-xs font-medium text-muted-foreground">
            Bước {idx + 1}/{steps.length}
          </p>
          <button
            type="button"
            onClick={onSkip}
            aria-label="Đóng hướng dẫn"
            className="-mr-1 grid size-7 place-items-center rounded-md text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
          >
            <X className="size-4" aria-hidden />
          </button>
        </div>
        <p id="tour-title" className="mt-1 mb-1 text-sm font-semibold">
          {step.title}
        </p>
        <p id="tour-text" className="m-0 text-sm text-pretty text-muted-foreground">
          {step.text}
        </p>
        <div className="mt-4 flex items-center gap-2">
          {steps.length > 1 ? (
            <span className="flex items-center gap-1" aria-hidden>
              {steps.map((s, k) => (
                <span
                  key={s.target}
                  className={cn("h-1.5 rounded-full transition-all", k === idx ? "w-4 bg-[image:var(--sim-real)]" : "w-1.5 bg-border")}
                />
              ))}
            </span>
          ) : null}
          <span className="ml-auto" />
          <button
            type="button"
            onClick={idx > 0 ? onBack : onSkip}
            className="h-8 rounded-lg px-2 text-sm text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
          >
            {idx > 0 ? "Quay lại" : "Bỏ qua"}
          </button>
          <button
            ref={nextRef}
            type="button"
            onClick={onNext}
            className="h-8 rounded-lg bg-primary px-3 text-sm font-medium text-primary-foreground transition-opacity hover:opacity-90"
          >
            {last ? "Xong" : "Tiếp"}
          </button>
        </div>
      </div>
    </>,
    document.body,
  );
}

/** Nút (?) bên trái AI Copilot: xem lại tour của màn đang mở, màn không có tour thì mở Hướng dẫn. */
/** Nút (?) xem tour của màn. `className` + `text`: dạng ô trên rail (icon trên, chữ dưới) thay cho nút tròn nổi. */
export function TourHelpButton({ className, text }: { className?: string; text?: string } = {}) {
  const { start, running, hint } = useContext(Ctx);
  const pathname = usePathname();
  const router = useRouter();
  const hasTour = tourFor(pathname) !== null;
  const label = hasTour ? "Xem hướng dẫn màn này" : "Mở trang Hướng dẫn";
  return (
    <span className="relative">
      <button
        type="button"
        data-tour-help
        onClick={() => {
          if (!hasTour || !start()) router.push(GUIDE.href);
        }}
        aria-label={label}
        title={label}
        className={
          className
            ? cn(className, (running || hint) && "bg-white/10 text-white", hint && "tour-help-pulse")
            : cn(
                "relative inline-flex size-8 items-center justify-center rounded-full border bg-card/95 text-muted-foreground shadow-xs backdrop-blur transition-colors hover:bg-muted hover:text-foreground",
                running && "border-primary text-primary",
                hint && "tour-help-pulse text-foreground",
              )
        }
      >
        <CircleHelp className={text ? "size-5" : "size-4"} aria-hidden />
        {text}
      </button>
      {hint ? (
        <span
          role="status"
          className={cn(
            "tour-tip absolute w-60 rounded-lg bg-foreground px-3 py-2 text-xs text-background shadow-lg",
            text ? "top-1/2 left-full z-50 ml-3 -translate-y-1/2" : "top-10 right-0",
          )}
        >
          Xem lại hướng dẫn của màn này bất cứ lúc nào ở nút <b>?</b>
        </span>
      ) : null}
    </span>
  );
}
