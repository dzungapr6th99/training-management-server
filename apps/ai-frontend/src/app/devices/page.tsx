import { Notice, PageHeader } from "@/components/app";
import { api, errorMessage } from "@/lib/api/client";

import { BundleUpload } from "./BundleUpload";
import { BundleDeploy } from "./BundleDeploy";
import { DeviceEditor, type Device } from "./DeviceEditor";
import { DeviceInventory } from "./DeviceInventory";

export const dynamic = "force-dynamic";

type Bundle = { name: string; robot_id?: string; gate?: string; error?: string; valid?: boolean };

export default async function DevicesPage() {
  const [devices, bundles] = await Promise.allSettled([
    api.GET("/api/devices") as Promise<{ data?: Device[]; error?: unknown }>,
    api.GET("/api/bundles") as Promise<{ data?: Bundle[]; error?: unknown }>,
  ]);
  return (
    <section className="grid gap-6">
      <PageHeader title="Robot & bundles" crumbs={[{ label: "Hàng chờ", href: "/jobs" }, { label: "Robot & bundles" }]} />
      <section className="grid gap-3">
        <h2 className="text-lg font-semibold">Thiết bị robot</h2>
        <div><DeviceEditor /></div>
        {devices.status === "rejected" ? <Notice tone="error">Không kết nối được backend</Notice>
          : devices.value.error ? <Notice tone="error">{errorMessage(devices.value.error)}</Notice>
          : devices.value.data?.length ? (
            <ul className="divide-y rounded-lg border">
              {devices.value.data.map((device) => (
                <li key={device.id} className="grid gap-1 p-3 text-sm">
                  <strong>{device.name}</strong>
                  <span>{device.robot_id ?? device.id} · {device.url}</span>
                  {device.notes && <span>{device.notes}</span>}
                  <div><DeviceEditor device={device} /></div>
                  <DeviceInventory id={device.id} />
                </li>
              ))}
            </ul>
          ) : <Notice>Chưa có thiết bị robot đăng ký.</Notice>}
      </section>
      <section className="grid gap-3">
        <h2 className="text-lg font-semibold">Bundle trên server</h2>
        <BundleUpload />
        {bundles.status === "rejected" ? <Notice tone="error">Không kết nối được backend</Notice>
          : bundles.value.error ? <Notice tone="error">{errorMessage(bundles.value.error)}</Notice>
          : bundles.value.data?.length ? (
            <ul className="divide-y rounded-lg border">
              {bundles.value.data.map((bundle) => (
                <li key={bundle.name} className="flex flex-wrap items-center justify-between gap-3 p-3 text-sm">
                  <div className="grid gap-1">
                    <strong>{bundle.name}</strong>
                    <span>{bundle.valid ? [bundle.robot_id, bundle.gate].filter(Boolean).join(" · ") : bundle.error}</span>
                  </div>
                  <a className="underline" href={`/api/bundles/${encodeURIComponent(bundle.name)}/download`} download>Tải bundle</a>
                  <BundleDeploy bundle={bundle} devices={devices.status === "fulfilled" ? devices.value.data ?? [] : []} />
                </li>
              ))}
            </ul>
          ) : <Notice>Chưa có bundle trên server.</Notice>}
      </section>
    </section>
  );
}
