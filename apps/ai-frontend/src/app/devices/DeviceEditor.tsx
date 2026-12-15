"use client";

import { useRouter } from "next/navigation";
import { useState } from "react";
import { Button, Notice } from "@/components/app";
import { Input } from "@/components/ui/input";
import { api, errorMessage, type Schema } from "@/lib/api/client";

export type Device = {
  id: string;
  name: string;
  url: string;
  robot_id?: string | null;
  notes?: string | null;
  has_token?: boolean;
};

export function DeviceEditor({ device }: { device?: Device }) {
  const router = useRouter();
  const [open, setOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  if (!open) return <Button type="button" onClick={() => setOpen(true)}>{device ? "Sửa thiết bị" : "Đăng ký thiết bị"}</Button>;

  return (
    <form className="grid max-w-xl gap-3 rounded-lg border p-4" onSubmit={async (event) => {
      event.preventDefault();
      const fields = new FormData(event.currentTarget);
      const read = (key: string) => String(fields.get(key) ?? "").trim();
      const body: Schema<"DeviceBody"> = {
        name: read("name"), url: read("url"), robot_id: read("robot_id") || null, notes: read("notes") || null,
      };
      const token = read("token");
      if (token) body.token = token;
      if (!device) body.id = read("id") || null;
      setBusy(true);
      setError(null);
      try {
        const result = device
          ? await api.PUT("/api/devices/{did}", { params: { path: { did: device.id } }, body })
          : await api.POST("/api/devices", { body });
        if (!result.response.ok) {
          setError(errorMessage(result.error, `Không lưu được thiết bị (${result.response.status})`));
          return;
        }
        setOpen(false);
        router.refresh();
      } catch {
        setError("Mất kết nối tới backend");
      } finally {
        setBusy(false);
      }
    }}>
      {!device && <label className="grid gap-1">ID thiết bị <Input name="id" /></label>}
      <label className="grid gap-1">Tên thiết bị <Input name="name" defaultValue={device?.name} required /></label>
      <label className="grid gap-1">URL robot agent <Input name="url" type="url" defaultValue={device?.url} required /></label>
      <label className="grid gap-1">ID robot <Input name="robot_id" defaultValue={device?.robot_id ?? ""} /></label>
      <label className="grid gap-1">Token robot agent
        <Input name="token" type="password" autoComplete="off" placeholder={device?.has_token ? "Để trống để giữ token hiện tại" : undefined} />
      </label>
      <label className="grid gap-1">Ghi chú <Input name="notes" defaultValue={device?.notes ?? ""} /></label>
      {error && <Notice tone="error">{error}</Notice>}
      <div className="flex gap-2">
        <Button type="submit" kind="primary" disabled={busy}>{busy ? "Đang lưu…" : "Lưu thiết bị"}</Button>
        <Button type="button" disabled={busy} onClick={() => { setOpen(false); setError(null); }}>Hủy</Button>
      </div>
    </form>
  );
}
