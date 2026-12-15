"use client";

import { useState } from "react";

import { Button, Notice } from "@/components/app";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { api, errorMessage, type Schema } from "@/lib/api/client";
import { FLOW_TASK_LABEL, type FlowTask } from "@/lib/flow";

type GenerateJobRequest = Schema<"GenerateJobRequest">;

// Thời gian đo được (đêm 22–23/11, hai worker): shop ~6 phút mỗi episode mỗi worker; cube nhanh hơn nhiều.
const MIN_PER_EPISODE: Record<FlowTask, number> = { dual_orca_pick: 1.5, dual_orca_shop: 6 };

/**
 * Bản riêng của cổng vào (hộp thoại ở form huấn luyện), tách khỏi form của trang Sinh dataset để chỉnh giao diện riêng.
 * Sinh dataset trong Isaac (spec 005, US1). Hai worker; mỗi worker `clean` episode sạch rồi `dart` episode có nhiễu
 * DART. Dải seed: train 0–39 999 hoặc validation 50 000+; bộ test (100 000+) không chọn được. Backend kiểm lại mọi thứ.
 */
export function GatewayGenerateForm({
  canGenerate,
  initialTask,
  onSubmitted,
}: {
  canGenerate: boolean;
  initialTask?: FlowTask;
  /** Job đã vào hàng chờ: đóng hộp thoại, form huấn luyện báo kèm link job. */
  onSubmitted: (jobId: number) => void;
}) {
  const [form, setForm] = useState<GenerateJobRequest>({
    task_id: initialTask ?? "dual_orca_shop",
    set_name: "",
    clean: 70,
    dart: 30,
    seed_range: "train",
    randomize: false,
  });
  const [confirmed, setConfirmed] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const perWorker = (form.clean ?? 0) + (form.dart ?? 0);
  const hours = (perWorker * MIN_PER_EPISODE[form.task_id]) / 60;

  function set<K extends keyof GenerateJobRequest>(key: K, value: GenerateJobRequest[K]) {
    setForm((f) => ({ ...f, [key]: value }));
  }

  async function submit(event: React.FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError(null);
    const { data, error: err } = await api
      .POST("/api/jobs/generate", { body: form })
      .catch(() => ({ data: undefined, error: { detail: "Mất kết nối tới backend" } }));
    setBusy(false);
    if (err || !data) {
      setError(errorMessage(err, "Backend không nhận job"));
      return;
    }
    onSubmitted(data.id);
  }

  if (!canGenerate) {
    return <Notice>Máy này chưa có Isaac Sim hoặc môi trường train (STUDIO_ISAAC_PYTHON, STUDIO_TRAIN_PYTHON).</Notice>;
  }
  return (
    <form className="grid gap-5" onSubmit={submit}>
      <fieldset className="grid gap-1.5">
        <legend className="mb-1.5 text-sm font-medium">Tác vụ</legend>
        <div className="flex flex-wrap gap-4 text-sm">
          {(Object.keys(FLOW_TASK_LABEL) as FlowTask[]).map((t) => (
            <label key={t} className="flex items-center gap-1.5">
              <input
                type="radio"
                name="task"
                checked={form.task_id === t}
                onChange={() => setForm((f) => ({ ...f, task_id: t, randomize: t === "dual_orca_shop" && f.randomize }))}
              />
              {FLOW_TASK_LABEL[t]}
            </label>
          ))}
        </div>
      </fieldset>

      <div className="grid gap-4 sm:grid-cols-3">
        <div className="grid gap-1.5">
          <Label htmlFor="set">Tên bộ</Label>
          <Input
            id="set"
            className="mono"
            value={form.set_name}
            onChange={(e) => set("set_name", e.target.value)}
            pattern="[A-Za-z0-9][A-Za-z0-9_\-]{0,39}"
            title="Chữ, số, _ hoặc -; bắt đầu bằng chữ hoặc số"
            placeholder="shop_v5"
            required
          />
          <p className="muted text-xs">Dataset: dual_orca_pick_{form.set_name || "<tên>"}_all</p>
        </div>
        <div className="grid gap-1.5">
          <Label htmlFor="clean">Episode sạch mỗi worker</Label>
          <Input id="clean" type="number" min={1} max={500} value={form.clean}
            onChange={(e) => set("clean", Number(e.target.value))} required />
        </div>
        <div className="grid gap-1.5">
          <Label htmlFor="dart">Episode DART mỗi worker</Label>
          <Input id="dart" type="number" min={0} max={500} value={form.dart}
            onChange={(e) => set("dart", Number(e.target.value))} required />
        </div>
      </div>

      <fieldset className="grid gap-1.5">
        <legend className="mb-1.5 text-sm font-medium">Dải seed</legend>
        <div className="flex flex-wrap gap-4 text-sm">
          <label className="flex items-center gap-1.5">
            <input type="radio" name="seeds" checked={form.seed_range === "train"} onChange={() => set("seed_range", "train")} />
            Train (0–39 999)
          </label>
          <label className="flex items-center gap-1.5">
            <input type="radio" name="seeds" checked={form.seed_range === "validation"}
              onChange={() => set("seed_range", "validation")} />
            Validation (50 000+): bố cục không có ở bộ nào khác, để chọn checkpoint
          </label>
        </div>
        <p className="muted text-xs">
          Trong dải đã chọn, app tự lấy khối seed chưa bộ nào dùng, nên sinh thêm dữ liệu không lặp bố cục cũ (gộp các bộ ở
          màn Gộp dataset). Bộ test (100 000+) chỉ dùng cho test sim và kiểm tra trên thiết bị, không sinh dữ liệu train từ đó.
        </p>
      </fieldset>

      {form.task_id === "dual_orca_shop" ? (
        <label className="flex items-center gap-1.5 text-sm">
          <input type="checkbox" checked={Boolean(form.randomize)} onChange={(e) => set("randomize", e.target.checked)} />
          Domain randomization (ánh sáng, màu quầy / khay, vị trí camera đầu; dữ liệu tổng hợp, không có người)
        </label>
      ) : null}

      <label className="flex items-center gap-1.5 text-sm">
        <input type="checkbox" checked={confirmed} onChange={(e) => setConfirmed(e.target.checked)} />
        Dùng GPU khoảng {hours < 1 ? `${Math.round(hours * 60)} phút` : `${hours.toFixed(1)} giờ`} cho {2 * perWorker}{" "}
        episode (2 worker; ước theo lần chạy trước)
      </label>
      {error ? <Notice tone="error">{error}</Notice> : null}
      <div>
        <Button kind="primary" type="submit" disabled={busy || !confirmed}>
          {busy ? "Đang gửi…" : "Sinh dataset"}
        </Button>
      </div>
    </form>
  );
}
