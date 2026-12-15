"use client";

import { useRouter } from "next/navigation";
import { useState } from "react";

import { Button, Notice } from "@/components/app";
import { api, errorMessage, type Schema } from "@/lib/api/client";
import { useUseDenied } from "@/lib/access";
import type { FlowTask, ShopItem } from "@/lib/flow";

type Device = Schema<"DeviceStatus">;

/**
 * Nút chạy test sim / cổng 2 từ web (spec 005). Một model (`modelId`) hoặc ACT + coordinator (`routes`: món → model).
 * Cổng 2 trên máy không cấu hình Jetson: nút tắt, ghi "bỏ qua: máy này không có thiết bị" (backend cũng chặn).
 * Phải tick xác nhận dùng GPU trước khi gửi (HITL, constitution I), như form huấn luyện.
 */
export function FlowRunButton({
  kind,
  taskId,
  modelId,
  routes,
  label,
  device,
}: {
  kind: "simtest" | "gate2";
  taskId: FlowTask;
  modelId?: string;
  routes?: Partial<Record<ShopItem, string>>;
  label?: string;
  device: Device | null;
}) {
  const router = useRouter();
  const [episodes, setEpisodes] = useState<20 | 50>(kind === "gate2" ? 50 : 20);
  // Làm mượt (ACT temporal ensembling) chỉ có ở test sim qua coordinator: 2026-11-25 ACT + coordinator 8/20 → 13/20
  // trên cùng seed (chunk 10 bước đứng yên ở chỗ rẽ nhánh). Backend Jetson chưa có nên cổng 2 không hiện ô này.
  const canSmooth = kind === "simtest" && taskId === "dual_orca_shop" && !!routes && Object.keys(routes).length > 0;
  const [smooth, setSmooth] = useState(true);
  const [confirmed, setConfirmed] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const noDevice = kind === "gate2" && !device?.jetson_configured;
  const noSim = device != null && !device.can_simtest;
  const denied = useUseDenied("model", [modelId, ...Object.values(routes ?? {})]);
  const disabled = busy || !confirmed || noDevice || noSim || !!denied;

  async function submit() {
    setBusy(true);
    setError(null);
    const body = {
      task_id: taskId,
      model_id: modelId ?? null,
      routes: routes ?? {},
      episodes,
      label: label ?? null,
      ...(canSmooth ? { temporal_ensemble: smooth ? 0.01 : 0 } : {}),
    };
    const path = kind === "gate2" ? "/api/jobs/gate2" : "/api/jobs/simtest";
    const { data, error: err } = await api
      .POST(path, { body: body as Schema<"Gate2JobRequest"> & Schema<"SimTestJobRequest"> })
      .catch(() => ({ data: undefined, error: { detail: "Mất kết nối tới backend" } }));
    setBusy(false);
    if (err || !data) {
      setError(errorMessage(err, "Backend không nhận job"));
      return;
    }
    router.push(`/jobs/${data.id}`);
  }

  if (noDevice) {
    return (
      <Notice>
        Bỏ qua: máy này không có thiết bị (chưa cấu hình Jetson). Kiểm tra trên thiết bị chạy trên server của lab có Jetson; kết quả ở máy
        này chỉ để sàng lọc.
      </Notice>
    );
  }
  if (noSim) {
    return <Notice>Máy này chưa có Isaac Sim hoặc môi trường train (STUDIO_ISAAC_PYTHON, STUDIO_TRAIN_PYTHON).</Notice>;
  }
  return (
    <div className="grid gap-2">
      <div className="flex flex-wrap items-center gap-3 text-sm">
        <label className="flex items-center gap-1.5">
          Số episode
          <select
            className="rounded border bg-background px-2 py-1"
            value={episodes}
            onChange={(e) => setEpisodes(Number(e.target.value) as 20 | 50)}
          >
            <option value={20}>20 (so sánh nhanh)</option>
            <option value={50}>50 (số liệu cuối)</option>
          </select>
        </label>
        {canSmooth ? (
          <label className="flex items-center gap-1.5" title="Model dự đoán mỗi bước; hành động là trung bình các dự đoán gần nhất (ACT temporal ensembling, hệ số 0.01)">
            <input type="checkbox" checked={smooth} onChange={(e) => setSmooth(e.target.checked)} />
            Làm mượt (temporal ensembling)
          </label>
        ) : null}
        <label className="flex items-center gap-1.5">
          <input type="checkbox" checked={confirmed} onChange={(e) => setConfirmed(e.target.checked)} />
          Dùng GPU {kind === "gate2" ? "và deploy lên Jetson (chỉ namespace sim)" : ""} khoảng{" "}
          {Math.round((episodes * (taskId === "dual_orca_shop" ? 280 : 60)) / 60)} phút
        </label>
        <Button kind="primary" onClick={submit} disabled={disabled}>
          {busy ? "Đang gửi…" : kind === "gate2" ? "Chạy kiểm tra trên thiết bị" : "Chạy test sim"}
        </Button>
      </div>
      <p className="muted text-xs">
        Seed 100000–{100000 + episodes - 1} (bộ test, không trùng dữ liệu train hay validation).
        {kind === "gate2" && device?.device_label ? ` Thiết bị: ${device.device_label}.` : ""}
      </p>
      {denied ? <Notice tone="warn">{denied}</Notice> : null}
      {error ? <Notice tone="error">{error}</Notice> : null}
    </div>
  );
}
