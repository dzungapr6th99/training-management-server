"use client";

import { useState } from "react";
import { Button, Notice } from "@/components/app";
import { api, errorMessage } from "@/lib/api/client";
import { useIdentity } from "@/lib/identity";
import type { Device } from "./DeviceEditor";

export function BundleDeploy({ bundle, devices }: {
  bundle: { name: string; robot_id?: string; gate?: string; approved?: boolean; valid?: boolean };
  devices: Device[];
}) {
  if (!bundle.valid) return null;
  if (bundle.gate === "unverified") return <span>Xuất lại bundle từ checkpoint để xác minh nguồn.</span>;
  if (!bundle.approved) return <span>Chờ Reviewer đồng ý</span>;
  if (bundle.gate === "warn") return <WarningDeploy name={bundle.name} devices={devices} robotId={bundle.robot_id} />;
  if (bundle.gate !== "passed") return null;
  return <DeployForm name={bundle.name} devices={devices} robotId={bundle.robot_id} />;
}

type DeployProps = { name: string; devices: Device[]; robotId?: string };

function WarningDeploy(props: DeployProps) {
  const me = useIdentity();
  if (!(me?.admin || me?.mode === "dev")) return <span>Jetson Check có cảnh báo, cần Admin xác nhận.</span>;
  return <DeployForm {...props} warn />;
}

function DeployForm({ name, devices, robotId, warn = false }: DeployProps & { warn?: boolean }) {
  const [reason, setReason] = useState("");
  const [deviceId, setDeviceId] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [done, setDone] = useState<string | null>(null);
  const eligible = devices.filter((device) => !device.robot_id || device.robot_id === robotId);
  if (!eligible.length) return <span>Chưa có thiết bị phù hợp</span>;

  return (
    <form className="grid gap-2" onSubmit={async (event) => {
      event.preventDefault();
      const target = eligible.find((device) => device.id === deviceId);
      if (!target || busy || (warn && !reason.trim())) return;
      setBusy(true);
      setError(null);
      setDone(null);
      try {
        const { response, error } = await api.POST("/api/devices/{did}/models", {
          params: { path: { did: target.id } },
          body: { bundle: name, enable: false, force: warn, reason: warn ? reason.trim() : undefined },
        });
        if (response.ok) setDone(target.name);
        else setError(errorMessage(error, `Không đưa được bundle lên thiết bị (${response.status})`));
      } catch {
        setError("Mất kết nối tới backend");
      } finally {
        setBusy(false);
      }
    }}>
      <label className="grid gap-1">Thiết bị đích
        <select className="rounded-md border bg-background p-2" value={deviceId}
          onChange={(event) => { setDeviceId(event.target.value); setDone(null); setError(null); }} disabled={busy} required>
          <option value="">Chọn thiết bị</option>
          {eligible.map((device) => <option key={device.id} value={device.id}>{device.name}</option>)}
        </select>
      </label>
      {warn && <label className="grid gap-1">Lý do vượt cảnh báo Jetson Check
        <textarea value={reason} onChange={(event) => setReason(event.target.value)} required maxLength={2000} />
      </label>}
      <Button type="submit" disabled={!deviceId || busy || (warn && !reason.trim())}>{busy ? "Đang chuyển…" : "Cài bundle ở trạng thái tắt"}</Button>
      {error && <Notice tone="error">{error}</Notice>}
      {done && <Notice>Đã cài bundle lên {done}.</Notice>}
    </form>
  );
}
