"use client";

import { useRouter } from "next/navigation";
import { useState, type FormEvent } from "react";

import { Button, Notice } from "@/components/app";
import { api, errorMessage } from "@/lib/api/client";

export function RunForm({ models }: { models: { id: string; name?: string | null }[] }) {
  const router = useRouter();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  if (!models.length) {
    return <Notice>Chưa có checkpoint LeRobot U8 46 chiều trong Training Studio để chạy FR2 cục bộ.</Notice>;
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const data = new FormData(event.currentTarget);
    setBusy(true);
    setError("");
    try {
      const result = await api.POST("/api/jobs/simtest", {
        body: { task_id: "shop2", model_id: String(data.get("model")),
          episodes: Number(data.get("episodes")) as 10 | 20 | 50, temporal_ensemble: 0 },
      });
      if (!result.data) {
        setError(errorMessage(result.error));
        return;
      }
      router.push(`/jobs/${result.data.id}`);
    } catch {
      setError("Không kết nối được Training Server.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <form className="mb-4 flex flex-wrap items-end gap-3" onSubmit={submit}>
      <label className="grid gap-1 text-sm">
        Checkpoint
        <select className="rounded border bg-background p-2" name="model">
          {models.map((model) => <option key={model.id} value={model.id}>{model.name ?? model.id}</option>)}
        </select>
      </label>
      <label className="grid gap-1 text-sm">
        Số seed
        <select className="rounded border bg-background p-2" name="episodes">
          <option>10</option><option>20</option><option>50</option>
        </select>
      </label>
      <Button type="submit" kind="primary" disabled={busy}>{busy ? "Đang gửi…" : "Chạy FR2 trên GPU"}</Button>
      {error && <Notice tone="error">{error}</Notice>}
    </form>
  );
}
