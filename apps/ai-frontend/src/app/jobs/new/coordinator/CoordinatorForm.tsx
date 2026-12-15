"use client";

import { useState } from "react";

import { FlowRunButton } from "@/components/FlowRunButton";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import type { Schema } from "@/lib/api/client";
import { SHOP_ITEMS, type ShopItem } from "@/lib/flow";

type Device = Schema<"DeviceStatus">;
type Option = { id: string; dataset: string | null | undefined; shared?: boolean };

const ITEM_LABEL: Record<ShopItem, string> = { cola: "Lon cola", soda: "Lon soda", chips: "Ống snack", teddy: "Gấu bông" };

/**
 * ACT + coordinator (tác vụ shop): một model ACT cho mỗi món; coordinator đọc lời khách và chọn model của món. Test sim
 * và cổng 2 chạy cả nhóm cùng lúc; mỗi model vẫn có kết quả cổng 2 riêng (chỉ các episode của món đó).
 */
export function CoordinatorForm({ options, device }: { options: Record<ShopItem, Option[]>; device: Device | null }) {
  const [routes, setRoutes] = useState<Partial<Record<ShopItem, string>>>(
    Object.fromEntries(SHOP_ITEMS.map((i) => [i, options[i][0]?.id ?? ""])) as Record<ShopItem, string>,
  );
  const [label, setLabel] = useState("");
  const complete = SHOP_ITEMS.every((i) => routes[i]);
  const name = /^[A-Za-z0-9][A-Za-z0-9_-]{2,59}$/.test(label) ? label : undefined;

  return (
    <div className="grid gap-5">
      <div className="grid gap-4 sm:grid-cols-2">
        {SHOP_ITEMS.map((item) => (
          <div key={item} className="grid gap-1.5">
            <Label htmlFor={item}>{ITEM_LABEL[item]}</Label>
            <select
              id={item}
              className="mono rounded border bg-background px-2 py-1.5 text-sm"
              value={routes[item] ?? ""}
              onChange={(e) => setRoutes((r) => ({ ...r, [item]: e.target.value }))}
            >
              {options[item].length === 0 ? <option value="">Chưa có model của món này</option> : null}
              {options[item].map((o) => (
                <option key={o.id} value={o.id}>
                  {o.id}
                  {o.shared ? " (dùng chung)" : ""}
                </option>
              ))}
            </select>
          </div>
        ))}
      </div>
      <div className="grid max-w-sm gap-1.5">
        <Label htmlFor="label">Tên nhóm (tùy chọn)</Label>
        <Input id="label" className="mono" value={label} onChange={(e) => setLabel(e.target.value)} placeholder="act_coord_v3_45k" />
      </div>
      {complete ? (
        <>
          <h2>Test sim</h2>
          <FlowRunButton kind="simtest" taskId="dual_orca_shop" routes={routes} label={name} device={device} />
          <h2>Kiểm tra trên thiết bị</h2>
          <FlowRunButton kind="gate2" taskId="dual_orca_shop" routes={routes} label={name} device={device} />
        </>
      ) : (
        <p className="muted">Chọn đủ một model cho mỗi món để chạy.</p>
      )}
    </div>
  );
}
