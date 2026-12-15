"use client";

import { useRouter } from "next/navigation";
import { useState } from "react";

import { Button, Notice } from "@/components/app";
import { api, errorMessage } from "@/lib/api/client";

/**
 * Đánh dấu bộ thử là development evidence: đã dùng kết quả kiểm tra cuối để phát triển tiếp, nên bộ thử không còn độc lập
 * và không chạy kiểm tra cuối trên nó nữa (đề xuất của Đạt). Không hoàn tác được từ giao diện.
 */
export function RetireButton({ version }: { version: string }) {
  const router = useRouter();
  const [ok, setOk] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function retire() {
    setBusy(true);
    setError(null);
    const { error: err } = await api
      .POST("/api/shelf/benchmarks/{version}/retire", { params: { path: { version } } })
      .catch(() => ({ error: { detail: "Mất kết nối tới backend" } }));
    setBusy(false);
    if (err) {
      setError(errorMessage(err, "Backend không nhận"));
      return;
    }
    router.refresh();
  }

  return (
    <div className="grid gap-2 text-sm">
      <label className="flex cursor-pointer items-start gap-3">
        <input type="checkbox" checked={ok} onChange={(e) => setOk(e.target.checked)} className="mt-0.5 size-4 shrink-0" />
        <span>
          Tôi hiểu: cải thiện tiếp sau khi xem kết quả sẽ biến bộ thử {version} thành development evidence; lần nghiệm thu sau
          cần bộ thử mới.
        </span>
      </label>
      <div>
        <Button disabled={!ok || busy} onClick={retire}>
          {busy ? "Đang gửi…" : `Đánh dấu ${version} là development evidence`}
        </Button>
      </div>
      {error ? <Notice tone="error">{error}</Notice> : null}
    </div>
  );
}
