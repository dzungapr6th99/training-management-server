"use client";

import { ChevronDown } from "lucide-react";
import { useState } from "react";

import { Tag, type TagTone } from "@/components/app";
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible";
import { cn } from "@/lib/utils";

/**
 * Thẻ thu gọn được: tiêu đề + tag trạng thái + một dòng tóm tắt luôn hiện, nội dung mở / đóng bằng cả hàng tiêu đề
 * (bàn phím: Enter / Space trên nút). Dùng ở trang checkpoint cho Pipeline đánh giá và Kết quả huấn luyện.
 */
export function CollapsibleCard({
  id,
  title,
  tag,
  summary,
  defaultOpen = false,
  open: openProp,
  onOpenChange,
  closedLabel = "Mở",
  children,
}: {
  id?: string;
  title: string;
  tag?: { tone: TagTone; label: string };
  summary?: React.ReactNode;
  defaultOpen?: boolean;
  /** Điều khiển từ ngoài (vd. bấm mở thì làm việc khác thay vì mở); bỏ trống thì thẻ tự giữ trạng thái. */
  open?: boolean;
  onOpenChange?: (open: boolean) => void;
  /** Chữ bên phải hàng tiêu đề khi đang đóng. */
  closedLabel?: string;
  children: React.ReactNode;
}) {
  const [ownOpen, setOwnOpen] = useState(defaultOpen);
  const open = openProp ?? ownOpen;
  const setOpen = onOpenChange ?? setOwnOpen;
  return (
    <Collapsible open={open} onOpenChange={setOpen} asChild>
      <section id={id} className="mt-6 scroll-mt-20 rounded-xl border bg-card shadow-xs">
        <CollapsibleTrigger
          className="flex w-full items-start gap-3 rounded-xl px-5 py-4 text-left outline-none hover:bg-muted/40 focus-visible:ring-2 focus-visible:ring-ring"
        >
          <ChevronDown
            className={cn("mt-0.5 size-4 shrink-0 text-muted-foreground transition-transform", open ? "" : "-rotate-90")}
            aria-hidden
          />
          <span className="grid min-w-0 flex-1 gap-1">
            <span className="flex flex-wrap items-center gap-2">
              <h2 className="m-0 text-base font-semibold">{title}</h2>
              {tag ? <Tag tone={tag.tone}>{tag.label}</Tag> : null}
            </span>
            {summary ? <span className="text-sm text-muted-foreground">{summary}</span> : null}
          </span>
          <span className="shrink-0 text-xs text-muted-foreground">{open ? "Thu gọn" : closedLabel}</span>
        </CollapsibleTrigger>
        <CollapsibleContent className="border-t px-5 py-4">{children}</CollapsibleContent>
      </section>
    </Collapsible>
  );
}
