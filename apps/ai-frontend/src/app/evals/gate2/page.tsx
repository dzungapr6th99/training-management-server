import { Gate2Table } from "@/components/Gate2Table";
import { Notice, PageHeader } from "@/components/app";
import { api, errorMessage } from "@/lib/api/client";

/**
 * Cổng 2: sim trên máy chủ, Jetson chạy đúng bundle sẽ triển khai (sim + Jetson làm actor). Mọi lượt của mọi checkpoint,
 * mới nhất trước. Kết luận đạt / không đạt do backend tính theo ngưỡng của PRD; màn này chỉ hiện.
 */
export const dynamic = "force-dynamic";

export default async function Gate2Page() {
  const res = await api
    .GET("/api/gate2")
    .catch(() => ({ data: undefined, error: { detail: "Không kết nối được backend: kiểm tra BACKEND_URL và backend đang chạy" } }));
  const runs = res.data ?? [];

  return (
    <section>
      <PageHeader
        title="Kiểm tra trên thiết bị (sim + Jetson)"
        subtitle="Sim chạy trên máy chủ, model chạy trên Jetson đúng như khi triển khai. Đạt khi success ≥ 80% và độ trễ p95 trong ngưỡng của kiến trúc; không đạt thì không lên robot thật."
        crumbs={[{ label: "Lượt đánh giá", href: "/evals" }, { label: "Kiểm tra trên thiết bị" }]}
      />

      <Notice tone="info">
        Các lượt dùng cùng seed nên so được từng episode giữa hai checkpoint hoặc hai Jetson. Kết quả vẫn là sim; Jetson chỉ
        thay chỗ chạy model, không phải robot thật.
      </Notice>

      {res.error ? (
        <Notice tone="error">{errorMessage(res.error)}</Notice>
      ) : runs.length === 0 ? (
        <Notice>
          Chưa có lượt kiểm tra trên thiết bị nào. Kết quả đặt ở results/gate2/ trong thư mục dữ liệu: file episode của lượt chạy và file mô
          tả (checkpoint, Jetson, độ trễ).
        </Notice>
      ) : (
        <Gate2Table runs={runs} />
      )}
    </section>
  );
}
