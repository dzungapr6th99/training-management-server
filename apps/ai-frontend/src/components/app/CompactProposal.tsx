"use client";

import { X } from "lucide-react";
import { Dialog } from "radix-ui";
import type { ReactNode } from "react";

export function CompactProposal({ title, summary, children }: {
  title: string;
  summary: string;
  children: ReactNode;
}) {
  return (
    <Dialog.Root modal>
      <Dialog.Trigger asChild>
        <button type="button" className="block w-full min-w-0 max-w-full rounded-md border bg-background/60 px-2 py-1.5 text-left text-xs hover:bg-muted">
          <span className="line-clamp-2 break-words text-muted-foreground [overflow-wrap:anywhere]">{summary}</span>
          <span className="mt-1 block text-[11px] font-medium text-primary">Xem đầy đủ</span>
        </button>
      </Dialog.Trigger>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-[80] bg-black/40" />
        <Dialog.Content
          className="fixed left-1/2 top-1/2 z-[81] grid -translate-x-1/2 -translate-y-1/2 grid-rows-[auto_minmax(0,1fr)] overflow-hidden rounded-xl border bg-popover text-popover-foreground shadow-xl"
          style={{ width: "min(480px, calc(100vw - 2rem))", height: "min(440px, calc(100dvh - 2rem))" }}
        >
          <div className="flex items-center justify-between gap-3 border-b px-4 py-3">
            <Dialog.Title className="min-w-0 text-sm font-semibold">{title}</Dialog.Title>
            <Dialog.Close className="shrink-0 rounded p-1 hover:bg-muted" aria-label="Đóng chi tiết">
              <X className="size-4" aria-hidden />
            </Dialog.Close>
          </div>
          <Dialog.Description className="sr-only">Chi tiết đề xuất. Cuộn để đọc toàn bộ nội dung.</Dialog.Description>
          <div className="min-h-0 overflow-y-auto overflow-x-hidden overscroll-contain p-4 text-xs [overflow-wrap:anywhere]">
            {children}
          </div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
