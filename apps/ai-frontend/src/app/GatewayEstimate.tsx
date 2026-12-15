"use client";

import { ChevronDown, Timer } from "lucide-react";
import { useEffect, useState } from "react";
import { createPortal } from "react-dom";

import { type EstimateLine, formatMinutes, total } from "@/lib/estimates";
import { cn } from "@/lib/utils";

/**
 * Ô ước lượng nổi góc trên phải, ngay dưới thanh đầu trang (h-14), thấy được suốt lúc cuộn form trên mọi cỡ màn hình và
 * không chạm nút Hàng chờ ở góc dưới phải. Thu gọn: tổng thời gian GPU của lựa chọn đang chọn; mở ra: từng phần kèm căn cứ
 * (số đo của các lần chạy trước trên máy này). Bản demo: báo khi có thể vượt giới hạn.
 *
 * Vẽ thẳng vào `document.body` (portal): form nằm trong khối có hiệu ứng trượt (transform), `fixed` bên trong khối đó
 * sẽ bám theo khối chứ không theo màn hình.
 */
export function GatewayEstimate({
  lines,
  limitMinutes,
  inline = false,
}: {
  lines: EstimateLine[];
  limitMinutes?: number | null;
  inline?: boolean;
}) {
  const [open, setOpen] = useState(false);
  const [mounted, setMounted] = useState(false);
  useEffect(() => setMounted(true), []);
  if (!lines.length || (!inline && !mounted)) return null;
  const sum = total(lines);
  const over = limitMinutes != null && sum != null && sum.high > limitMinutes;
  const maybe = over && sum.low <= limitMinutes;

  const card = (
    <div
      className={cn(
        inline
          ? "sticky top-0 z-20 w-fit max-w-full overflow-hidden rounded-xl border"
          : cn(
              // Thu gọn: vừa chữ, che form ít nhất; mở ra: rộng đủ cho từng dòng căn cứ.
              "dock-in fixed top-[4.25rem] left-4 z-30 max-w-[calc(100vw-2rem)] overflow-hidden rounded-xl border md:left-[96px]",
              open ? "w-[min(22rem,calc(100vw-2rem))]" : "w-auto sm:max-w-[22rem]",
            ),
        "bg-card/95 shadow-lg backdrop-blur supports-[backdrop-filter]:bg-card/85 print:hidden",
        over && "border-warning/50",
      )}
      aria-live="polite"
    >
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        aria-expanded={open}
        className="flex w-full items-center gap-3 px-3.5 py-2 text-left"
      >
        <Timer className={cn("size-4 shrink-0", over ? "text-warning" : "text-muted-foreground")} aria-hidden />
        <span className="min-w-0 flex-1 text-sm">
          <span className="text-muted-foreground">Ước lượng GPU: </span>
          <span className="font-semibold tabular-nums">
            {sum ? formatMinutes(sum.low, sum.high) : "chưa có số đo"}
          </span>
          {sum?.partial ? <span className="text-muted-foreground"> + phần chưa đo</span> : null}
          {over ? (
            <span className="block text-xs text-warning">
              {maybe ? "Có thể vượt" : "Vượt"} giới hạn {limitMinutes} phút / job của bản demo: quá giờ job tự dừng
            </span>
          ) : null}
        </span>
        <ChevronDown
          className={cn("size-4 shrink-0 text-muted-foreground transition-transform", open && "rotate-180")}
          aria-label={open ? "Thu gọn" : "Chi tiết"}
        />
      </button>
      {open ? (
        <ul className="grid max-h-[50vh] gap-1.5 overflow-y-auto border-t px-3.5 py-2.5 text-sm">
          {lines.map((l) => (
            <li key={l.label} className="grid grid-cols-[1fr_auto] gap-x-3">
              <span>{l.label}</span>
              <span className="text-right font-medium tabular-nums">
                {l.low != null && l.high != null ? formatMinutes(l.low, l.high) : "chưa có số đo"}
              </span>
              <span className="col-span-2 text-xs text-muted-foreground">{l.basis}</span>
            </li>
          ))}
          <li className="text-xs text-muted-foreground">
            Khoảng thấp nhất – cao nhất của các lần chạy trước trên máy này; chưa tính kích thước dataset và thời gian chờ
            trong hàng.
          </li>
        </ul>
      ) : null}
    </div>
  );

  return inline ? card : createPortal(card, document.body);
}
