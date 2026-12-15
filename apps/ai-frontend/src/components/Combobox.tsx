"use client";

import { useId, useState } from "react";
import { CheckIcon, ChevronsUpDownIcon } from "lucide-react";
import { cn } from "cn";
import { Command, CommandEmpty, CommandInput, CommandItem, CommandList } from "@/components/ui/command";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";

export type ComboboxOption = { value: string; label: string; hint?: string | null };

/** Bỏ dấu tiếng Việt để gõ "gap hang" vẫn ra "Gắp hàng". */
const fold = (s: string) =>
  s.normalize("NFD").replace(/[̀-ͯ]/g, "").replace(/đ/g, "d").replace(/Đ/g, "D").toLowerCase();

function match(value: string, search: string, keywords?: string[]) {
  const hay = fold([value, ...(keywords ?? [])].join(" "));
  return fold(search).split(/\s+/).filter(Boolean).every((w) => hay.includes(w)) ? 1 : 0;
}

/**
 * Ô chọn có ô lọc ngay trong danh sách (cmdk + Popover), thay `Select` khi danh sách có thể dài.
 * Lọc theo tên, id và gợi ý (vd. robot), không phân biệt dấu.
 */
export function Combobox({
  options,
  value,
  onValueChange,
  placeholder = "Chọn…",
  searchPlaceholder = "Gõ để lọc",
  emptyText = "Không có mục nào khớp.",
  disabled,
  className,
  "aria-label": ariaLabel,
}: {
  options: ComboboxOption[];
  value: string | null | undefined;
  onValueChange: (value: string) => void;
  placeholder?: string;
  searchPlaceholder?: string;
  emptyText?: string;
  disabled?: boolean;
  className?: string;
  "aria-label"?: string;
}) {
  const [open, setOpen] = useState(false);
  const listId = useId();
  const selected = options.find((o) => o.value === value);
  return (
    // modal: cuộn được danh sách khi ô chọn nằm trong Dialog
    <Popover open={open} onOpenChange={setOpen} modal>
      <PopoverTrigger asChild disabled={disabled}>
        <button
          type="button"
          role="combobox"
          aria-expanded={open}
          aria-controls={listId}
          aria-label={ariaLabel}
          className={cn(
            "flex h-10 w-full min-w-0 items-center justify-between gap-2 rounded-lg border border-input bg-card px-2.5 text-left text-sm outline-none transition-colors focus-visible:border-ring focus-visible:ring-3 focus-visible:ring-ring/50 disabled:cursor-not-allowed disabled:opacity-50",
            className
          )}
        >
          {selected ? (
            <span className="min-w-0 truncate">
              {selected.label}
              {selected.hint ? <span className="text-muted-foreground"> · {selected.hint}</span> : null}
            </span>
          ) : (
            <span className="truncate text-muted-foreground">{placeholder}</span>
          )}
          <ChevronsUpDownIcon className="size-4 shrink-0 text-muted-foreground" aria-hidden />
        </button>
      </PopoverTrigger>
      <PopoverContent id={listId} align="start" className="w-(--radix-popover-trigger-width) min-w-56 p-0">
        <Command filter={match} defaultValue={value ?? undefined}>
          <CommandInput placeholder={searchPlaceholder} />
          <CommandList>
            <CommandEmpty className="py-6 text-center text-sm text-muted-foreground">{emptyText}</CommandEmpty>
            {options.map((o) => (
              <CommandItem
                key={o.value}
                value={o.value}
                keywords={[o.label, o.hint ?? ""]}
                onSelect={() => {
                  setOpen(false);
                  if (o.value !== value) onValueChange(o.value);
                }}
              >
                <span className="min-w-0 flex-1 truncate">
                  {o.label}
                  {o.hint ? <span className="text-muted-foreground"> · {o.hint}</span> : null}
                </span>
                <CheckIcon className={cn("size-4", o.value === value ? "opacity-100" : "opacity-0")} aria-hidden />
              </CommandItem>
            ))}
          </CommandList>
        </Command>
      </PopoverContent>
    </Popover>
  );
}
