import { redirect } from "next/navigation";

/**
 * Bảng Model đã gộp vào màn Workflow (danh sách model → checkpoint dưới sơ đồ). Giữ đường dẫn cũ, kể cả các tham số mở
 * form huấn luyện (?train=1, ?init=, ?robot=, ?type=, ?dataset=, ?phase=, ?lock=), bằng cách chuyển sang /workflow.
 * Trang một model (/models/[id]) vẫn giữ.
 */
export default async function ModelsPage({
  searchParams,
}: {
  searchParams: Promise<Record<string, string | string[] | undefined>>;
}) {
  const sp = await searchParams;
  const q = new URLSearchParams();
  for (const [k, v] of Object.entries(sp)) if (typeof v === "string") q.set(k, v);
  redirect(q.size > 0 ? `/workflow?${q}` : "/workflow");
}
