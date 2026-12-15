import { redirect } from "next/navigation";

/**
 * Dataset lên lab chỉ qua Hugging Face (không còn tải zip): link cũ `/datasets/upload?task=` mở màn Bộ dữ liệu với modal
 * "Nhập từ Hugging Face" mở sẵn, tác vụ gắn sẵn nếu có.
 */
export default async function UploadDatasetPage({ searchParams }: { searchParams: Promise<{ task?: string }> }) {
  const { task } = await searchParams;
  redirect(`/workflow?view=datasets&import=1${task ? `&task=${encodeURIComponent(task)}` : ""}`);
}
