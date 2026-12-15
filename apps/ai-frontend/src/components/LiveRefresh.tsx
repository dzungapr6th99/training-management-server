"use client";

import { useRouter } from "next/navigation";
import { useEffect } from "react";

/**
 * Tải lại dữ liệu của trang (Server Component) định kỳ khi còn job đang chạy / chờ, để bảng chuỗi kiểm tra đổi theo
 * backend mà người xem không phải bấm tải lại; dòng nào đổi thì `ChainTable` cho sáng lên. Dừng khi tab ẩn, và không
 * chạy khi không có job nào (dữ liệu khi đó không tự đổi).
 */
export function LiveRefresh({ active, everyMs = 10000 }: { active: boolean; everyMs?: number }) {
  const router = useRouter();
  useEffect(() => {
    if (!active) return;
    const id = setInterval(() => {
      if (document.visibilityState === "visible") router.refresh();
    }, everyMs);
    return () => clearInterval(id);
  }, [active, everyMs, router]);
  return null;
}
