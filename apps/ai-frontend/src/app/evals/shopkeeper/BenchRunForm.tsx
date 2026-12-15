"use client";

import { useRouter } from "next/navigation";
import { useState, type FormEvent } from "react";

import { Button, Notice } from "@/components/app";
import { api, errorMessage } from "@/lib/api/client";
import type { components } from "@/lib/api/schema";

import { EvalOptions, useEvalOptions } from "./EvalOptions";

type Inputs = components["schemas"]["Shop2Inputs"];
type Body = components["schemas"]["Shop2BenchJobRequest"];

export const ITEM_NAMES: Record<string, string> = {
  coca_cola: "Coca", pepsi: "Pepsi", lime_soda: "Lime soda", milk_carton: "Sữa", snack_box: "Snack",
  yakult: "Yakult", brown_coffee: "Cà phê", water_bottle: "Nước",
};
const SUITE_NAMES: Record<string, string> = {
  S01: "S01 · một yêu cầu, mỗi món × mỗi tay, ánh sáng như train",
  S02: "S02 · cảnh S01 với ánh sáng khác (tối / sáng / vàng)",
  R2: "R2 · yêu cầu thứ 2 ngay sau khi đặt xong món đầu",
  R3: "R3 · ba yêu cầu liên tiếp",
  C1: "C1 · cảnh R2 với ánh sáng khác",
};

export function BenchRunForm({ inputs }: { inputs: Inputs }) {
  const router = useRouter();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const options = useEvalOptions();
  const benchmarks = inputs.benchmarks ?? [];
  const [bench, setBench] = useState(benchmarks[0]?.name ?? "");

  if (!benchmarks.length || !inputs.bundles.length) {
    return (
      <Notice>
        Benchmark cần một bundle ZIP U8 46 chiều trong <code>bundles/</code> và một benchmark trong{" "}
        <code>benchmarks/shop2/&lt;version&gt;/&lt;split&gt;</code> (<code>shop2_sim.py --bench-build</code>).
      </Notice>
    );
  }
  const chosen = benchmarks.find((b) => b.name === bench) ?? benchmarks[0];

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const data = new FormData(event.currentTarget);
    const suites = data.getAll("suites").map(String) as Body["suites"];
    if (!suites.length) {
      setError("Chọn ít nhất một suite.");
      return;
    }
    const items = data.getAll("items").map(String) as NonNullable<Body["items"]>;
    const arms = data.getAll("arms").map(String) as NonNullable<Body["arms"]>;
    const body: Body = {
      bundle: String(data.get("bundle")), benchmark: chosen.name, suites,
      // tất cả được chọn = không lọc
      items: items.length === chosen.items.length ? [] : items, arms: arms.length === 2 ? [] : arms,
      limit_per_suite: Number(data.get("limit") || 0), where: data.get("where") === "jetson" ? "jetson" : "local",
      ...options.body,
    };
    if (!items.length || !arms.length) {
      setError("Chọn ít nhất một món và một tay.");
      return;
    }
    if (options.problem) {
      setError(options.problem);
      return;
    }
    setBusy(true);
    setError("");
    try {
      const result = await api.POST("/api/jobs/shop2-bench", { body });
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
      <h2 className="font-semibold">Benchmark (chọn tiêu chí)</h2>
      <p className="text-sm text-muted-foreground">
        Món đặt ngẫu nhiên trong khu của loại đó; món đích là bất kỳ món nào của loại trong tầm với. Mỗi yêu cầu dừng ngay
        khi đặt xong hoặc hỏng một tiêu chí chính, và ghi loại lỗi cùng bước lỗi.
      </p>
      <div className="flex flex-wrap items-end gap-3">
        <label className="grid gap-1 text-sm">
          Bundle
          <select className="rounded border bg-background p-2" name="bundle">
            {inputs.bundles.map((b) => (
              <option key={b.file} value={b.file}>{b.id} {b.version}</option>
            ))}
          </select>
        </label>
        <label className="grid gap-1 text-sm">
          Benchmark
          <select className="rounded border bg-background p-2" value={chosen.name} onChange={(e) => setBench(e.target.value)}>
            {benchmarks.map((b) => (
              <option key={b.name} value={b.name}>{b.name}{b.made ? ` · ${b.made}` : ""}</option>
            ))}
          </select>
        </label>
        <label className="grid gap-1 text-sm">
          Tối đa cảnh mỗi suite (0 = tất cả)
          <input className="w-28 rounded border bg-background p-2" type="number" name="limit" min={0} max={500}
            defaultValue={0} />
        </label>
      </div>
      <fieldset className="grid gap-1 text-sm" key={`s-${chosen.name}`}>
        <legend className="mb-1">Suite</legend>
        {Object.entries(chosen.suites).map(([s, n]) => (
          <label key={s} className="flex items-center gap-2">
            <input type="checkbox" name="suites" value={s} defaultChecked={s === "S01"} disabled={!n} />
            {SUITE_NAMES[s] ?? `${s} · ${chosen.about[s] ?? ""}`} ({n} cảnh)
          </label>
        ))}
      </fieldset>
      <fieldset className="flex flex-wrap gap-3 text-sm" key={`i-${chosen.name}`}>
        <legend className="mb-1 w-full">Món (theo yêu cầu cuối của cảnh)</legend>
        {chosen.items.map((k) => (
          <label key={k} className="flex items-center gap-1">
            <input type="checkbox" name="items" value={k} defaultChecked /> {ITEM_NAMES[k] ?? k}
          </label>
        ))}
      </fieldset>
      <fieldset className="flex flex-wrap gap-3 text-sm">
        <legend className="mb-1 w-full">Tay</legend>
        <label className="flex items-center gap-1"><input type="checkbox" name="arms" value="left" defaultChecked /> Trái</label>
        <label className="flex items-center gap-1"><input type="checkbox" name="arms" value="right" defaultChecked /> Phải</label>
      </fieldset>
      <fieldset className="grid gap-1 text-sm">
        <legend className="mb-1">Chạy ở đâu</legend>
        <label className="flex items-center gap-2">
          <input type="radio" name="where" value="local" defaultChecked /> Máy này (ONNX)
        </label>
        <label className="flex items-center gap-2">
          <input type="radio" name="where" value="jetson" disabled={!inputs.jetson_agent} />
          Jetson: đưa bundle lên qua API upload rồi chạy (không phải cổng 2)
          {!inputs.jetson_agent && " (máy này chưa cấu hình STUDIO_JETSON_AGENT_URL)"}
        </label>
      </fieldset>
      <EvalOptions value={options.value} onChange={options.set} />
      <div className="flex items-center gap-3">
        <Button type="submit" kind="primary" disabled={busy}>{busy ? "Đang gửi…" : "Chạy benchmark"}</Button>
        {error && <Notice tone="error">{error}</Notice>}
      </div>
    </form>
  );
}
