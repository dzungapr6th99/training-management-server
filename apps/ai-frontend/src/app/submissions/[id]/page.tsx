import { redirect } from "next/navigation";

import { api } from "@/lib/api/client";
import { modelHref } from "@/lib/format";

/**
 * Một gói đã nhận (link cũ): chuyển sang trang checkpoint của gói, nơi ghi checkpoint đến từ máy nào. Kết quả kiểm của
 * máy gửi không còn hiện: lab tự kiểm lại qua cổng vào. Không tìm thấy gói thì về cổng vào.
 */
export const dynamic = "force-dynamic";

export default async function SubmissionPage({ params }: { params: Promise<{ id: string }> }): Promise<never> {
  const { id } = await params;
  const res = await api
    .GET("/api/submissions/detail", { params: { query: { id: decodeURIComponent(id) } } })
    .catch(() => ({ data: undefined }));
  redirect(res.data ? `${modelHref(res.data.model_id)}#submit` : "/");
}
