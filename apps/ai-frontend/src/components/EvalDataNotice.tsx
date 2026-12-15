import { Notice } from "@/components/app";
import { errorMessage } from "@/lib/api/client";

/**
 * Báo lỗi khi một trong các nguồn của chuỗi kiểm tra (`loadEvalData`) không gọi được. Hiện cả khi vẫn còn dòng để
 * hiện: bước lấy từ nguồn bị lỗi khi đó trông như "chưa chạy", người đọc phải biết là thiếu dữ liệu chứ không phải chưa
 * chạy.
 */
export function EvalDataNotice({ error }: { error: unknown }) {
  if (!error) return null;
  return (
    <Notice tone="error">
      <span className="block max-w-[75ch] text-pretty">
        {errorMessage(error)}. Bước nào lấy từ nguồn bị lỗi sẽ hiện như &quot;chưa chạy&quot; cho tới khi gọi lại được.
      </span>
    </Notice>
  );
}
