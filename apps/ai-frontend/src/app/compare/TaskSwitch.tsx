import Link from "next/link";

import { cn } from "@/lib/utils";

/** Chọn tác vụ ở các bước So sánh / Cải thiện, tên theo danh mục tác vụ của backend (studio_registry). */
export function TaskSwitch({ base, local }: { base: string; local: boolean }) {
  const item = (on: boolean) =>
    cn(
      "rounded-full border px-3 py-1 hover:bg-muted hover:no-underline",
      on && "border-primary/40 bg-primary/8 font-semibold text-foreground",
    );
  return (
    <div className="mb-4 flex flex-wrap items-center gap-1.5 text-xs">
      <span className="font-semibold text-muted-foreground">Tác vụ:</span>
      <Link href={base} className={item(!local)}>
        Lấy hàng từ kệ (shelf picking)
      </Link>
      <Link href={`${base}?task=local`} className={item(local)}>
        Lấy hàng từ kệ và bàn giao cho bộ điều khiển
      </Link>
    </div>
  );
}
