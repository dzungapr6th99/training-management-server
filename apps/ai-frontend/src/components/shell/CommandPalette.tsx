"use client";

import { Plus, Search } from "lucide-react";
import { useRouter } from "next/navigation";
import { useEffect, useMemo, useRef, useState } from "react";

import { ALL_ITEMS, FLOW, NAV_GROUPS } from "@/lib/nav";
import { cn } from "@/lib/utils";

/**
 * Tìm nhanh (Ctrl/⌘ K): gõ để lọc các trang của app, ↑ ↓ để chọn, Enter để mở, Esc để đóng. Chỉ chuyển trang,
 * không chạy hành động nào khác.
 */
type Entry = {
  href: string;
  label: string;
  group: string;
  icon: React.ComponentType<{ className?: string }>;
  adminOnly?: boolean;
};

const ENTRIES: Entry[] = [
  ...ALL_ITEMS.map((i) => ({
    href: i.href,
    label: i.label,
    group: FLOW.includes(i) ? "Quy trình" : (NAV_GROUPS.find((g) => g.items.includes(i))?.label ?? ""),
    icon: i.icon,
    adminOnly: i.adminOnly,
  })),
  { href: "/jobs/new", label: "Chạy huấn luyện mới", group: "Huấn luyện", icon: Plus },
];

export function CommandPalette({ open, isAdmin = false, onClose }: { open: boolean; isAdmin?: boolean; onClose: () => void }) {
  const router = useRouter();
  const [q, setQ] = useState("");
  const [sel, setSel] = useState(0);
  const input = useRef<HTMLInputElement>(null);
  const back = useRef<HTMLElement | null>(null);

  const list = useMemo(() => {
    const visible = ENTRIES.filter((e) => !e.adminOnly || isAdmin);
    const t = q.trim().toLowerCase();
    return t ? visible.filter((e) => `${e.label} ${e.group}`.toLowerCase().includes(t)) : visible;
  }, [q, isAdmin]);

  useEffect(() => {
    if (open) {
      back.current = document.activeElement as HTMLElement | null;
      setQ("");
      setSel(0);
      requestAnimationFrame(() => input.current?.focus());
    } else {
      back.current?.focus?.();
    }
  }, [open]);

  if (!open) return null;

  function go(e: Entry | undefined) {
    if (!e) return;
    onClose();
    router.push(e.href);
  }

  return (
    <div
      className="fixed inset-0 z-[60] grid place-items-start justify-center bg-black/30 px-4 pt-24"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        role="dialog"
        aria-label="Tìm nhanh"
        className="nav-pop w-full max-w-[560px] overflow-hidden rounded-2xl border bg-card shadow-[0_30px_60px_-24px_rgb(21_27_34/0.5)]"
      >
        <div className="flex items-center gap-3 border-b px-5">
          <Search className="size-4 text-muted-foreground" aria-hidden />
          <input
            ref={input}
            value={q}
            onChange={(e) => {
              setQ(e.target.value);
              setSel(0);
            }}
            onKeyDown={(e) => {
              if (e.key === "ArrowDown") {
                e.preventDefault();
                setSel((s) => Math.min(s + 1, list.length - 1));
              } else if (e.key === "ArrowUp") {
                e.preventDefault();
                setSel((s) => Math.max(s - 1, 0));
              } else if (e.key === "Enter") {
                e.preventDefault();
                go(list[sel]);
              } else if (e.key === "Escape") {
                e.preventDefault();
                onClose();
              }
            }}
            placeholder="Tìm trang…"
            aria-label="Tìm trang"
            aria-controls="palette-list"
            aria-activedescendant={list[sel] ? `palette-${sel}` : undefined}
            className="h-13 w-full bg-transparent text-base outline-none placeholder:text-muted-foreground"
          />
          <kbd className="rounded border px-1.5 font-mono text-[11px] text-muted-foreground">Esc</kbd>
        </div>
        <ul id="palette-list" role="listbox" className="m-0 max-h-80 list-none overflow-auto p-2">
          {list.length === 0 ? <li className="px-3 py-6 text-center text-sm text-muted-foreground">Không có trang nào khớp.</li> : null}
          {list.map((e, i) => (
            <li
              key={e.href}
              id={`palette-${i}`}
              role="option"
              aria-selected={i === sel}
              onMouseEnter={() => setSel(i)}
              onClick={() => go(e)}
              className={cn(
                "flex h-10 cursor-pointer items-center gap-3 rounded-lg px-3 text-[13px]",
                i === sel && "bg-muted",
              )}
            >
              <e.icon className="size-4 text-muted-foreground" />
              <span>{e.label}</span>
              {e.group ? <small className="ml-auto text-xs text-muted-foreground">{e.group}</small> : null}
            </li>
          ))}
        </ul>
      </div>
    </div>
  );
}
