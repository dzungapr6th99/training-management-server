"use client";

import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";

/** Giá trị "không lọc": Radix Select không nhận value rỗng, nên trang đọc "all" là bỏ bộ lọc. */
export const ALL = "all";

/**
 * Ô lọc trong form GET (màn server): Select của bộ UI, có `name` nên Radix render kèm `<select>` ẩn và form gửi được
 * như ô chọn gốc của trình duyệt.
 */
export function FilterSelect({
  name,
  label,
  value,
  options,
  allLabel = "Tất cả",
  className,
}: {
  name: string;
  label: string;
  value?: string;
  options: { value: string; label: string }[];
  allLabel?: string;
  className?: string;
}) {
  const id = `filter-${name}`;
  return (
    <div className="grid gap-1.5">
      <Label htmlFor={id} className="text-xs text-muted-foreground">
        {label}
      </Label>
      <Select name={name} defaultValue={value || ALL}>
        <SelectTrigger id={id} size="sm" className={className ?? "min-w-40"}>
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          <SelectItem value={ALL}>{allLabel}</SelectItem>
          {options.map((o) => (
            <SelectItem key={o.value} value={o.value}>
              {o.label}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
    </div>
  );
}
