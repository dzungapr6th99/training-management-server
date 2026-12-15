"use client";

import { Check, ChevronDown, Route } from "lucide-react";
import Link from "next/link";
import { useEffect, useRef, useState } from "react";

import { FLOW } from "@/lib/nav";
import { cn } from "@/lib/utils";

/**
 * Thanh bước quy trình tham khảo — thu gọn mặc định vì không phải workflow nào cũng đi tuần tự 1→7;
 * bấm để mở rộng khi cần xem tiến độ hoặc chuyển nhanh bước.
 */
export function FlowStepsBar({ current, done }: { current: string; done: string[] }) {
  const [open, setOpen] = useState(false);
  const nav = useRef<HTMLElement>(null);
  useEffect(() => {
    if (!open) return;
    const box = nav.current;
    const el = box?.querySelector<HTMLElement>('[aria-current="step"]');
    if (!box || !el || box.scrollWidth <= box.clientWidth) return;
    box.scrollLeft = el.offsetLeft - (box.clientWidth - el.offsetWidth) / 2;
  }, [current, open]);

  return (
    <div className="mb-4">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        className="inline-flex items-center gap-1.5 rounded-full border bg-muted/30 px-2.5 py-1 text-xs text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
      >
        <Route className="size-3.5" aria-hidden />
        <span>Quy trình gợi ý</span>
        <ChevronDown className={cn("size-3.5 transition-transform", open && "rotate-180")} aria-hidden />
      </button>
      {open ? (
        <nav ref={nav} aria-label="Các bước của quy trình" className="mt-2.5 overflow-x-auto">
      <ol className="m-0 flex min-w-max list-none items-center gap-1 p-0 text-[13px]">
        {FLOW.map((s, i) => {
          const on = s.href === current;
          const ok = done.includes(s.href);
          return (
            <li key={s.href} className="flex items-center gap-1">
              {i > 0 ? (
                <span className={cn("h-px w-5 bg-border", done.includes(FLOW[i - 1].href) && "bg-success/60")} aria-hidden />
              ) : null}
              <Link
                href={s.href}
                aria-current={on ? "step" : undefined}
                className={cn(
                  "flex items-center gap-2 rounded-full border px-3 py-1 text-muted-foreground transition-colors hover:bg-muted hover:no-underline",
                  ok && "text-foreground",
                  on && "border-primary/40 bg-primary/8 font-semibold text-foreground",
                )}
              >
                <span
                  className={cn(
                    "grid size-5 place-items-center rounded-full bg-muted text-[11px] font-bold",
                    ok && "bg-success-soft text-success",
                    on && "bg-primary text-primary-foreground",
                  )}
                >
                  {ok ? <Check className="size-3" strokeWidth={3} aria-hidden /> : i + 1}
                </span>
                {s.label}
                {ok ? <span className="sr-only"> (đã xong)</span> : null}
              </Link>
            </li>
          );
        })}
      </ol>
    </nav>
      ) : null}
    </div>
  );
}
