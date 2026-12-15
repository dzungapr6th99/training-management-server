import { redirect } from "next/navigation";

/** Bảng Pipeline đã gộp vào màn Workflow; giữ đường dẫn cũ (kể cả ?open=, ?stage=, ?thr=) bằng cách chuyển sang đó. */
export default async function ValidatePage({
  searchParams,
}: {
  searchParams: Promise<Record<string, string | string[] | undefined>>;
}) {
  const sp = await searchParams;
  const q = new URLSearchParams();
  for (const [k, v] of Object.entries(sp)) if (typeof v === "string" && k !== "stage") q.set(k, v);
  redirect(q.size > 0 ? `/workflow?${q}` : "/workflow");
}
