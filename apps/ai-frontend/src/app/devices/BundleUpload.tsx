"use client";

import { useRouter } from "next/navigation";
import { useState } from "react";

import { Button, Notice } from "@/components/app";
import { errorMessage } from "@/lib/api/client";

export function BundleUpload() {
  const router = useRouter();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [uploaded, setUploaded] = useState<string | null>(null);

  return (
    <form className="grid justify-items-start gap-2" onSubmit={async (event) => {
      event.preventDefault();
      const form = event.currentTarget;
      const file = new FormData(form).get("bundle");
      if (!(file instanceof File) || !file.size) return;
      setBusy(true);
      setError(null);
      setUploaded(null);
      try {
        const response = await fetch(`/api/bundles/${encodeURIComponent(file.name)}`, { method: "PUT", body: file });
        if (!response.ok) {
          setError(errorMessage(await response.json().catch(() => null), `Tải lên thất bại (${response.status})`));
          return;
        }
        form.reset();
        setUploaded(file.name);
        router.refresh();
      } catch {
        setError("Mất kết nối tới backend");
      } finally {
        setBusy(false);
      }
    }}>
      <label className="grid gap-1 text-sm">Chọn bundle ZIP
        <input name="bundle" type="file" accept=".zip" required disabled={busy} />
      </label>
      <Button type="submit" disabled={busy}>{busy ? "Đang tải…" : "Tải lên"}</Button>
      {error ? <Notice tone="error">{error}</Notice> : null}
      {uploaded ? <Notice>Đã tải lên {uploaded}</Notice> : null}
    </form>
  );
}
