"use client";

import { useState } from "react";
import { Button, Notice } from "@/components/app";
import { api, errorMessage } from "@/lib/api/client";

type Report = { online: boolean; robotId?: string; error?: string };
type InstalledModel = { id: number; profileId: string; displayName?: string; version: string; status: string; isEnabled: boolean };
type Inventory = { report: Report; models?: InstalledModel[]; error?: string };

export function DeviceInventory({ id }: { id: string }) {
  const [busy, setBusy] = useState(false);
  const [inventory, setInventory] = useState<Inventory | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function refresh() {
    setBusy(true);
    setInventory(null);
    setError(null);
    const params = { path: { did: id } };
    try {
      const status = await api.GET("/api/devices/{did}/status", { params });
      if (!status.response.ok || !status.data) {
        setError(errorMessage(status.error, "Không đọc được trạng thái thiết bị"));
        return;
      }
      const report = status.data as Report;
      if (!report.online) {
        setInventory({ report });
        return;
      }
      const models = await api.GET("/api/devices/{did}/models", { params });
      setInventory(models.response.ok
        ? { report, models: models.data as InstalledModel[] }
        : { report, error: errorMessage(models.error, "Không đọc được model trên thiết bị") });
    } catch {
      setError("Mất kết nối tới backend");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="grid justify-items-start gap-2">
      <Button type="button" disabled={busy} onClick={refresh}>{busy ? "Đang kiểm tra…" : "Kiểm tra kết nối và model"}</Button>
      {error && <Notice tone="error">{error}</Notice>}
      {inventory && (
        <>
          <p role="status">{inventory.report.online
            ? ["Đang kết nối", inventory.report.robotId].filter(Boolean).join(" · ")
            : "Không kết nối được thiết bị"}</p>
          {inventory.report.error && <Notice tone="warn">{inventory.report.error}</Notice>}
          {inventory.error && <Notice tone="error">{inventory.error}</Notice>}
          {inventory.models && (inventory.models.length ? (
            <ul className="grid gap-1 rounded-md border p-2">
              {inventory.models.map((model) => (
                <li key={model.id}>{model.displayName || model.profileId} · {model.version} · {model.status} · {model.isEnabled ? "Đã bật" : "Đã tắt"}</li>
              ))}
            </ul>
          ) : <p>Thiết bị chưa có model.</p>)}
        </>
      )}
    </div>
  );
}
