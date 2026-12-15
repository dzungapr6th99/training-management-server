"use client";

import { useRef } from "react";

import { type Range, TEST_HI, TEST_LO } from "@/lib/shelfScope";

/** Vạch chéo trắng mờ phủ lên vùng giữ riêng, để phân biệt vùng khóa với vùng chỉnh được (đọc được cả khi không phân biệt màu). */
const HATCH = {
  backgroundImage: "repeating-linear-gradient(135deg, rgb(255 255 255 / 0.55) 0 2px, transparent 2px 6px)",
} as const;

/** Chú thích màu của thanh trượt: train (xanh dương chủ đạo), validation (xanh da trời nhạt), giữ riêng cho Kiểm tra cuối (đỏ, vạch chéo).
 * `gap` (spec 009): thêm mục vùng đệm (vàng, vạch chéo). */
export function AxisLegend({ gap = 0 }: { gap?: number }) {
  return (
    <p className="m-0 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted-foreground">
      <span className="flex items-center gap-1.5">
        <span className="h-2.5 w-4 rounded-full bg-primary" /> Khoảng huấn luyện (train)
      </span>
      <span className="flex items-center gap-1.5">
        <span className="h-2.5 w-4 rounded-full bg-info/25 ring-1 ring-info/40" /> Validation / kiểm tổng quát (OOD, ngoài khoảng train)
      </span>
      <span className="flex items-center gap-1.5">
        <span className="h-2.5 w-4 rounded-full bg-danger/70" style={HATCH} /> Kiểm tra cuối (Final Test), khóa: [0, {TEST_LO}) và ({TEST_HI}, 100]
      </span>
      {gap > 0 ? (
        <span className="flex items-center gap-1.5">
          <span className="h-2.5 w-4 rounded-full bg-warning/50" style={HATCH} /> Vùng đệm {gap}: quanh khoảng train và sát
          vùng Final Test ({TEST_LO}–{TEST_LO + gap}, {TEST_HI - gap}–{TEST_HI}); không train, không tính validation
        </span>
      ) : null}
    </p>
  );
}

/** Trục 0–100 tương tác: kéo hai đầu để đổi biên [lo, hi], hoặc kéo thanh xanh để trượt cả khoảng. `gap` (spec 009): vẽ
 * vùng đệm hai bên khoảng train, nơi kịch bản validation không được tính (không phải train, cũng chưa là OOD). */
export function Axis({ r, onChange, gap = 0 }: { r: Range; onChange: (next: Range) => void; gap?: number }) {
  const trackRef = useRef<HTMLDivElement>(null);
  // spec 009: có đệm thì khoảng train cũng phải cách vùng Final Test một khoảng đệm
  const minLo = TEST_LO + gap;
  const maxHi = TEST_HI - gap;

  function startDrag(mode: "lo" | "hi" | "move", e: React.PointerEvent<HTMLElement>) {
    e.preventDefault();
    e.stopPropagation();
    const track = trackRef.current;
    if (!track) return;
    const rect = track.getBoundingClientRect();
    const startX = e.clientX;
    const initLo = r.lo;
    const initHi = r.hi;
    const width = initHi - initLo;
    const target = e.currentTarget;
    target.setPointerCapture(e.pointerId);

    function onMove(ev: PointerEvent) {
      const dxPct = Math.round(((ev.clientX - startX) / rect.width) * 100);
      if (mode === "lo") {
        const lo = Math.max(minLo, Math.min(initHi - 10, initLo + dxPct));
        onChange({ lo, hi: initHi });
      } else if (mode === "hi") {
        const hi = Math.min(maxHi, Math.max(initLo + 10, initHi + dxPct));
        onChange({ lo: initLo, hi });
      } else {
        const lo = Math.max(minLo, Math.min(maxHi - width, initLo + dxPct));
        onChange({ lo, hi: lo + width });
      }
    }

    function onUp(ev: PointerEvent) {
      target.releasePointerCapture(ev.pointerId);
      target.removeEventListener("pointermove", onMove);
      target.removeEventListener("pointerup", onUp);
      target.removeEventListener("pointercancel", onUp);
    }

    target.addEventListener("pointermove", onMove);
    target.addEventListener("pointerup", onUp);
    target.addEventListener("pointercancel", onUp);
  }

  const pct = (v: number) => `${v}%`;
  return (
    <div
      ref={trackRef}
      className="relative my-1 h-4 select-none overflow-visible rounded-full bg-info/25 touch-none"
      aria-label={`Khoảng biến thiên ${r.lo} đến ${r.hi}`}
    >
      {/* vùng giữ riêng cho Kiểm tra cuối: đỏ có vạch chéo, khóa (không kéo vào được) */}
      <span
        title={`Kiểm tra cuối (Final Test), khóa: [0, ${TEST_LO})`}
        className="pointer-events-none absolute inset-y-0 left-0 rounded-l-full bg-danger/70"
        style={{ width: pct(TEST_LO), ...HATCH }}
      />
      <span
        title={`Kiểm tra cuối (Final Test), khóa: (${TEST_HI}, 100]`}
        className="pointer-events-none absolute inset-y-0 right-0 rounded-r-full bg-danger/70"
        style={{ width: pct(100 - TEST_HI), ...HATCH }}
      />
      {gap > 0 ? (
        <>
          {/* đệm sát vùng Final Test: không train, không tính validation */}
          <span
            title={`Đệm sát Final Test [${TEST_LO}, ${minLo}): không train, không tính validation`}
            className="pointer-events-none absolute inset-y-0 bg-warning/50"
            style={{ left: pct(TEST_LO), width: pct(gap), ...HATCH }}
          />
          <span
            title={`Đệm sát Final Test (${maxHi}, ${TEST_HI}]: không train, không tính validation`}
            className="pointer-events-none absolute inset-y-0 bg-warning/50"
            style={{ left: pct(maxHi), width: pct(gap), ...HATCH }}
          />
          <span
            title={`Vùng đệm ${gap}: không tính vào validation`}
            className="pointer-events-none absolute inset-y-0 bg-warning/50"
            style={{ left: pct(Math.max(0, r.lo - gap)), width: pct(Math.min(gap, r.lo)), ...HATCH }}
          />
          <span
            title={`Vùng đệm ${gap}: không tính vào validation`}
            className="pointer-events-none absolute inset-y-0 bg-warning/50"
            style={{ left: pct(r.hi), width: pct(Math.min(gap, 100 - r.hi)), ...HATCH }}
          />
        </>
      ) : null}
      <div
        role="slider"
        tabIndex={0}
        aria-label="Kéo để trượt khoảng"
        aria-valuemin={minLo}
        aria-valuemax={maxHi}
        aria-valuenow={r.lo}
        onPointerDown={(e) => startDrag("move", e)}
        className="absolute inset-y-0 cursor-grab rounded-full bg-primary active:cursor-grabbing"
        style={{ left: pct(r.lo), width: pct(Math.max(0, r.hi - r.lo)) }}
      >
        <span
          role="slider"
          aria-label="Biên dưới"
          aria-valuemin={minLo}
          aria-valuemax={r.hi - 10}
          aria-valuenow={r.lo}
          onPointerDown={(e) => startDrag("lo", e)}
          className="absolute top-1/2 -left-1.5 size-4 -translate-y-1/2 cursor-ew-resize rounded-full border-2 border-primary bg-background shadow-sm"
        />
        <span
          role="slider"
          aria-label="Biên trên"
          aria-valuemin={r.lo + 10}
          aria-valuemax={maxHi}
          aria-valuenow={r.hi}
          onPointerDown={(e) => startDrag("hi", e)}
          className="absolute top-1/2 -right-1.5 size-4 -translate-y-1/2 cursor-ew-resize rounded-full border-2 border-primary bg-background shadow-sm"
        />
      </div>
    </div>
  );
}
