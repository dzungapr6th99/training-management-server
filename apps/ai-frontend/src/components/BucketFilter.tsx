import Link from "next/link";

import { BUCKET, type Bucket } from "@/components/CheckChain";
import { cn } from "@/lib/utils";

/** Hàng tab lọc checkpoint theo trạng thái chuỗi (`?loc=`). Ẩn tab có 0 checkpoint. */
export function BucketFilter({
  base,
  active,
  total,
  counts,
}: {
  base: string;
  active: Bucket | null;
  total: number;
  counts: Map<Bucket, number>;
}) {
  const buckets = (Object.keys(BUCKET) as Bucket[]).filter((b) => counts.get(b));
  return (
    <nav aria-label="Lọc theo trạng thái" className="flex flex-wrap gap-1 rounded-lg bg-muted p-1 text-sm">
      <Tab href={base} on={!active} label="Tất cả" count={total} />
      {buckets.map((b) => (
        <Tab key={b} href={`${base}?loc=${b}`} on={active === b} label={BUCKET[b].label} count={counts.get(b) ?? 0} />
      ))}
    </nav>
  );
}

function Tab({ href, on, label, count }: { href: string; on: boolean; label: string; count: number }) {
  return (
    <Link
      href={href}
      aria-current={on ? "page" : undefined}
      className={cn(
        "rounded-md px-2.5 py-1 font-medium transition-colors hover:no-underline",
        on ? "bg-background text-foreground shadow-xs" : "text-muted-foreground hover:text-foreground",
      )}
    >
      {label} <span className="tabular-nums opacity-70">{count}</span>
    </Link>
  );
}
