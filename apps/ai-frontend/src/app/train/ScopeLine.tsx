"use client";

import Link from "next/link";
import { useEffect, useState } from "react";

import { loadDraft, oodBands, PRESETS, type ScopeDraft } from "@/lib/shelfScope";

/** Một dòng nhắc phạm vi đã chọn ở bước Chuẩn bị (nháp trong trình duyệt); chưa chọn thì dẫn về bước đó. */
export function ScopeLine() {
  const [d, setD] = useState<ScopeDraft | null | undefined>(undefined);
  useEffect(() => setD(loadDraft()), []);
  if (d === undefined) return null;
  if (!d)
    return (
      <p className="mb-4 text-sm text-muted-foreground">
        Chưa chọn phạm vi huấn luyện. <Link href="/datasets?generate=1">Sinh dataset mới</Link>, hoặc train trên một dataset có sẵn
        bên dưới.
      </p>
    );
  const name = d.preset === "custom" ? "Tùy chỉnh" : (PRESETS.find((p) => p.id === d.preset)?.name ?? d.preset);
  const r = d.ranges.visual;
  return (
    <p className="mb-4 text-sm text-muted-foreground">
      Phạm vi từ bước Chuẩn bị: <b className="font-medium text-foreground">{name}</b>
      {d.preset === "custom" ? "" : ` · huấn luyện ${r.lo}–${r.hi} · kiểm tổng quát ${oodBands(r)}`} · {d.demos} demo · ngưỡng {d.threshold}%.{" "}
      <Link href="/datasets?generate=1">Đổi</Link>
    </p>
  );
}
