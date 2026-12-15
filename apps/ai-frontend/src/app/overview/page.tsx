import { redirect } from "next/navigation";

/** Trang Tổng quan cũ đã bỏ: mục "Tổng quan" trên rail giờ mở màn đầu. Giữ đường dẫn để link / bookmark cũ vẫn mở được. */
export default function OverviewPage(): never {
  redirect("/");
}
