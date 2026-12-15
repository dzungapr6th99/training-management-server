import { Notice, PageHeader } from "@/components/app";
import { api } from "@/lib/api/client";
import { SHELF_ROBOT } from "@/lib/shelfEval";

import { type Candidate, DecideForm } from "./DecideForm";

/**
 * Bước 4 của luồng: cam kết trước kiểm tra cuối. Ứng viên = checkpoint của Franka FR3 đã có lượt Đánh giá; với mỗi ứng viên
 * lấy kết quả phần phát triển để biết bộ thử nào còn chưa Đạt (lý do bắt buộc khi còn).
 */
export const dynamic = "force-dynamic";

export default async function DecidePage() {
  const [status, models] = await Promise.all([
    api.GET("/api/shelf/status").catch(() => ({ data: undefined })),
    api.GET("/api/models").catch(() => ({ data: undefined })),
  ]);
  const st = status.data;
  const types = new Map((models.data ?? []).filter((m) => m.robot_id === SHELF_ROBOT).map((m) => [m.id, m.model_type ?? "?"]));
  const ids = [...new Set((st?.evaluated ?? []).filter((e) => e.split === "dev" && e.model_id).map((e) => e.model_id!))].filter(
    (id) => types.has(id),
  );
  const frozen = new Set((st?.frozen ?? []).map((f) => String(f.model_id)));
  const candidates: Candidate[] = [];
  for (const id of ids) {
    const r = await api.GET("/api/shelf/evals", { params: { query: { model_id: id } } }).catch(() => ({ data: undefined }));
    const dev = (r.data ?? []).filter((s) => s.split === "dev").at(-1);
    if (!dev) continue;
    candidates.push({
      id,
      model_type: types.get(id) ?? "?",
      benchmark: dev.benchmark,
      passed: dev.passed,
      supported: dev.supported,
      open: dev.suites.filter((s) => s.state !== "pass" && s.state !== "unsupported").map((s) => s.suite),
      frozen: frozen.has(id),
    });
  }
  const testReady = (st?.benchmarks ?? []).filter((b) => b.splits.test && !b.retired).map((b) => b.version);

  return (
    <section>
      <PageHeader
        title="Quyết định"
        subtitle="Chọn checkpoint cuối và cam kết trước khi xem kết quả kiểm tra cuối. Kiểm tra cuối chỉ có giá trị khi checkpoint được chọn trước và không đổi sau đó."
      />
      {!st ? (
        <Notice tone="error">Không đọc được trạng thái đánh giá từ backend (/api/shelf/status).</Notice>
      ) : (
        <DecideForm candidates={candidates} testReady={testReady} />
      )}
    </section>
  );
}
