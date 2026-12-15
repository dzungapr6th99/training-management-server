import { Notice, PageHeader } from "@/components/app";
import { api, errorMessage } from "@/lib/api/client";
import { isSharedShopDataset, SHOP_ITEMS, type ShopItem, shopItemOf, taskForDataset } from "@/lib/flow";

import { CoordinatorForm } from "./CoordinatorForm";

/** ACT + coordinator của tác vụ shop (spec 005): chọn model mỗi món, chạy test sim hoặc cổng 2 cho cả nhóm. */
export const dynamic = "force-dynamic";

export default async function CoordinatorPage() {
  const offline = { detail: "Không kết nối được backend: kiểm tra BACKEND_URL và backend đang chạy" };
  const [models, device] = await Promise.all([
    api.GET("/api/models", {}).catch(() => ({ data: undefined, error: offline })),
    api.GET("/api/device", {}).catch(() => ({ data: undefined, error: offline })),
  ]);
  const options = Object.fromEntries(SHOP_ITEMS.map((i) => [i, [] as { id: string; dataset: string | null | undefined; shared?: boolean }[]]));
  for (const m of models.data ?? []) {
    if ((m.model_type ?? "act") !== "act") continue;
    const item = shopItemOf(m.dataset_id);
    if (item && taskForDataset(m.dataset_id) === "dual_orca_shop") {
      options[item].push({ id: m.id, dataset: m.dataset_id });
    } else if (isSharedShopDataset(m.dataset_id)) {
      // một ACT học cả bốn món (dataset gộp, thường có mã món): chọn cùng model cho mọi món
      for (const i of SHOP_ITEMS) options[i].push({ id: m.id, dataset: m.dataset_id, shared: true });
    }
  }
  for (const i of SHOP_ITEMS) options[i].sort((a, b) => b.id.localeCompare(a.id)); // checkpoint mới (số bước lớn) trước

  return (
    <section>
      <PageHeader
        title="ACT + coordinator (bán hàng)"
        subtitle="Một ACT cho mỗi món, hoặc một ACT dùng chung (chọn nó cho cả bốn món); coordinator đọc lời khách và chọn model của món đó."
        crumbs={[{ label: "Hàng chờ", href: "/jobs" }, { label: "ACT + coordinator" }]}
      />
      {models.error ? (
        <Notice tone="error">{errorMessage(models.error)}</Notice>
      ) : (
        <CoordinatorForm options={options as Record<ShopItem, { id: string; dataset: string | null | undefined; shared?: boolean }[]>}
          device={device.data ?? null} />
      )}
    </section>
  );
}
