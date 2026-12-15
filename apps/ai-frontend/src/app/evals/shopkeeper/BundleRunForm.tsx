"use client";

import { useRouter } from "next/navigation";
import { useState, type FormEvent } from "react";

import { Button, Notice } from "@/components/app";
import { api, errorMessage } from "@/lib/api/client";
import type { components } from "@/lib/api/schema";

import { EvalOptions, useEvalOptions } from "./EvalOptions";

type Inputs = components["schemas"]["Shop2Inputs"];
type Kind = "single" | "chain_expert" | "chain_policy";

const KINDS: { value: Kind; label: string; needs: "single" | "chain" }[] = [
  { value: "single", label: "Một món, từ tư thế buông tay (như dữ liệu train)", needs: "single" },
  { value: "chain_expert", label: "Món thứ hai ngay sau khi expert đặt món đầu", needs: "chain" },
  { value: "chain_policy", label: "Policy làm cả hai món liên tiếp", needs: "chain" },
];

const gb = (bytes: number) => `${(bytes / 1e9).toFixed(1)} GB`;

export function BundleRunForm({ inputs }: { inputs: Inputs }) {
  const router = useRouter();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const options = useEvalOptions();
  const [jetson, setJetson] = useState(false);
  const [cases, setCases] = useState(inputs.cases[0]?.file ?? "");

  if (!inputs.bundles.length || !inputs.cases.length) {
    return (
      <Notice>
        Chạy bằng bundle cần một bundle ZIP U8 46 chiều hoặc TwinBelt 49 chiều trong <code>bundles/</code> và một bộ case FR2 trong{" "}
        <code>eval/</code> (<code>shop2_sim.py --fr2-build</code>).
        {!inputs.bundles.length && " Chưa có bundle."}
        {!inputs.cases.length && " Chưa có bộ case."}
      </Notice>
    );
  }
  const chosen = inputs.cases.find((c) => c.file === cases);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const data = new FormData(event.currentTarget);
    const kinds = data.getAll("kinds").map(String) as Kind[];
    if (!kinds.length) {
      setError("Chọn ít nhất một loại lượt chạy.");
      return;
    }
    // episodes: số case do bộ case quyết định; trường này chỉ để hợp schema
    const body = { task_id: "shop2" as const, bundle: String(data.get("bundle")), cases, kinds, episodes: 20 as const };
    if (!jetson && options.problem) {
      setError(options.problem);
      return;
    }
    setBusy(true);
    setError("");
    try {
      const result = jetson
        ? await api.POST("/api/jobs/gate2", { body })
        : await api.POST("/api/jobs/simtest", { body: { ...body, temporal_ensemble: 0, ...options.body } });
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
    <form className="mb-4 grid gap-3 rounded border p-4" onSubmit={submit}>
      <h2 className="font-semibold">Chạy bằng bundle (GR00T) trên bộ case FR2</h2>
      <div className="flex flex-wrap items-end gap-3">
        <label className="grid gap-1 text-sm">
          Bundle
          <select className="rounded border bg-background p-2" name="bundle">
            {inputs.bundles.map((b) => (
              <option key={b.file} value={b.file}>
                {b.id} {b.version}{b.training_steps ? ` · ${b.training_steps} bước` : ""} · {gb(b.size_bytes)}
              </option>
            ))}
          </select>
        </label>
        <label className="grid gap-1 text-sm">
          Bộ case
          <select className="rounded border bg-background p-2" value={cases} onChange={(e) => setCases(e.target.value)}>
            {inputs.cases.map((c) => (
              <option key={c.file} value={c.file}>
                {c.file} · {c.single} một món, {c.chain} hai món
              </option>
            ))}
          </select>
        </label>
      </div>
      <fieldset className="grid gap-1 text-sm">
        <legend className="mb-1">Loại lượt</legend>
        {KINDS.map((k) => {
          const available = (k.needs === "single" ? chosen?.single : chosen?.chain) ?? 0;
          return (
            <label key={k.value} className="flex items-center gap-2">
              <input type="checkbox" name="kinds" value={k.value} defaultChecked={k.value === "single"}
                disabled={!available} />
              {k.label}{!available && " (bộ case này không có)"}
            </label>
          );
        })}
      </fieldset>
      <fieldset className="grid gap-1 text-sm">
        <legend className="mb-1">Chạy ở đâu</legend>
        <label className="flex items-center gap-2">
          <input type="radio" name="where" value="local" checked={!jetson} onChange={() => setJetson(false)} />
          FR2 trên máy này (ONNX, GPU sim)
        </label>
        <label className="flex items-center gap-2">
          <input type="radio" name="where" value="jetson" checked={jetson}
            onChange={() => setJetson(true)} disabled={!inputs.jetson_agent} />
          Cổng 2 trên Jetson: đưa bundle lên qua API upload, cần FR2 một món đạt ≥ 80% trước
          {!inputs.jetson_agent && " (máy này chưa cấu hình STUDIO_JETSON_AGENT_URL)"}
        </label>
      </fieldset>
      <EvalOptions value={options.value} onChange={options.set} disabled={jetson} />
      <div className="flex items-center gap-3">
        <Button type="submit" kind="primary" disabled={busy}>{busy ? "Đang gửi…" : "Chạy"}</Button>
        {error && <Notice tone="error">{error}</Notice>}
      </div>
    </form>
  );
}
