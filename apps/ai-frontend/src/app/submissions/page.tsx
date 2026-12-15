import { redirect } from "next/navigation";

/**
 * Màn "Gói nộp" cũ (spec 005 US6) đã gộp vào cổng vào: đưa checkpoint từ máy khác lên lab ngay dưới ô Kiểm checkpoint.
 * Giữ đường dẫn để link cũ không gãy.
 */
export default function SubmissionsPage(): never {
  redirect("/");
}
