import { api } from "@/lib/api/client";

/** Lý do hiện trên nút / trang của tính năng tắt ở bản demo (backend trả cùng câu khi chặn, 403). */
export const DEMO_OFF = "Tính năng không có trên bản demo";

/** Bản đang chạy có phải bản demo (`DEMO_MODE` của backend) không. Không hỏi được backend thì coi như không phải demo:
 * backend vẫn tự chặn. Gọi từ server component. */
export async function isDemo(): Promise<boolean> {
  const { data } = await api.GET("/api/features", {}).catch(() => ({ data: undefined }));
  return data?.demo ?? false;
}
