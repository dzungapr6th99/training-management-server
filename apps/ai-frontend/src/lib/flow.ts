/**
 * Chạy cả luồng từ web (spec 005): tác vụ của model, nhãn loại job. Luật (seed, kiểm tra tĩnh, thiết bị) do backend kiểm;
 * ở đây chỉ chọn nút nào hiện.
 */

export type FlowTask = "dual_orca_pick" | "dual_orca_shop";

export const FLOW_TASK_LABEL: Record<FlowTask, string> = {
  dual_orca_pick: "Gắp vật (hai tay ORCA)",
  dual_orca_shop: "Bán hàng (4 món)",
};

/** Job của spec 005 (và các loại cũ) → nhãn ngắn ở màn Hàng chờ. */
export const JOB_KIND: Record<string, string> = {
  train: "huấn luyện",
  eval: "đánh giá theo protocol nhiễu",
  generate: "sinh dữ liệu (Isaac)",
  combine: "gộp dataset",
  simtest: "test sim, seed cố định",
  gate2: "kiểm tra trên thiết bị: sim + Jetson",
  deploy_build: "kiểm tra tĩnh: so bản nén (ONNX) với bản gốc",
  validate: "chấm checkpoint trên bộ validation (sau huấn luyện)",
  shelfbench: "sinh kịch bản cố định (shelf picking)",
  shelfeval: "đánh giá shelf picking trên kịch bản",
};

export const SHOP_ITEMS = ["cola", "soda", "chips", "teddy"] as const;
export type ShopItem = (typeof SHOP_ITEMS)[number];

/** Tác vụ chạy được từ web cho dataset của model (như `task_for_dataset` của backend); null = chưa hỗ trợ. */
export function taskForDataset(datasetId: string | null | undefined): FlowTask | null {
  if (!datasetId) return null;
  if (datasetId.startsWith("dual_orca_pick_shop")) return "dual_orca_shop";
  if (datasetId.startsWith("dual_orca_pick")) return "dual_orca_pick";
  return null;
}

/** Dataset shop dùng chung mọi món (không tách theo món): model của nó chọn được cho cả bốn món ở coordinator. */
export function isSharedShopDataset(datasetId: string | null | undefined): boolean {
  return taskForDataset(datasetId) === "dual_orca_shop" && shopItemOf(datasetId) === null;
}

/** Món của một dataset tách theo món (`dual_orca_pick_<set>_<món>`), hoặc null. */
export function shopItemOf(datasetId: string | null | undefined): ShopItem | null {
  const last = datasetId?.split("_").pop();
  return SHOP_ITEMS.find((i) => i === last) ?? null;
}

export function isFlowJob(type: string | null | undefined): boolean {
  return (
    type === "generate" ||
    type === "combine" ||
    type === "simtest" ||
    type === "gate2" ||
    type === "deploy_build" ||
    type === "validate" ||
    type === "shelfbench" ||
    type === "shelfeval"
  );
}
