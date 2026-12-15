import { redirect } from "next/navigation";

/** Đường cũ của trang Kịch bản, giữ để link và bookmark cũ vẫn mở được. */
export default function NoiseSetsRedirect() {
  redirect("/scenarios");
}
