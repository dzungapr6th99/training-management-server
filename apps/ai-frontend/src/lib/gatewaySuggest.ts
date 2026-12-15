import { checkHref } from "@/lib/checks";

/**
 * Gợi ý ở cổng vào: chỉ dựng từ dữ liệu backend trả về (model, lần kiểm, dataset, quy trình), không đoán. Mỗi gợi ý là
 * một link điền sẵn form bên dưới; người dùng vẫn tự xác nhận GPU và bấm gửi (HITL).
 */
export type Suggestion = { key: string; title: string; why: string; href: string };

type ModelLite = { id: string; run_id?: string | null; checkpoint?: string | null; dataset_id?: string | null };
type CheckLite = { id: string; model_id: string; status: string; test_flow_name: string };
type FlowLite = { id: string; name: string; can_be_ready?: boolean | null };
type DatasetLite = { id: string; episodes?: number | null; blocked: string | null; split?: string | null };

const MAX = 3;

function runOf(m: ModelLite): string {
  return m.run_id ?? m.id.split("/").slice(0, -1).join("/");
}

function stepOf(m: ModelLite): number {
  const n = Number(m.checkpoint ?? m.id.split("/").pop());
  return Number.isFinite(n) ? n : -1;
}

/** Lần kiểm mới nhất của mỗi model (`checks` mới nhất trước, như `GET /api/checks`). */
function latestCheck(checks: CheckLite[]): Map<string, CheckLite> {
  const out = new Map<string, CheckLite>();
  for (const c of checks) if (!out.has(c.model_id)) out.set(c.model_id, c);
  return out;
}

export function checkHrefFor(modelId: string, flowId?: string): string {
  return `/?mode=check&model=${encodeURIComponent(modelId)}${flowId ? `&flow=${encodeURIComponent(flowId)}` : ""}`;
}

/**
 * Nhánh Kiểm tra: (1) lần kiểm đang chạy; (2) bước mới nhất của mỗi run chưa kiểm lần nào; (3) model mà lần kiểm gần
 * nhất dùng quy trình không ra được "sẵn sàng" (Thử nhanh) và chưa lần nào ra "chưa sẵn sàng": kiểm lại theo quy trình
 * đầy đủ.
 */
export function checkSuggestions(
  checkable: string[],
  models: ModelLite[],
  checks: CheckLite[],
  flows: FlowLite[],
): Suggestion[] {
  const out: Suggestion[] = [];
  const running = checks.find((c) => c.status === "running");
  if (running) {
    out.push({ key: `run-${running.id}`, title: "Xem lần kiểm đang chạy", why: running.model_id, href: checkHref(running.id) });
  }

  const listed = new Set(checkable);
  const last = latestCheck(checks);
  const newest = new Map<string, ModelLite>();
  for (const m of models) {
    if (!listed.has(m.id)) continue;
    const run = runOf(m);
    const cur = newest.get(run);
    if (!cur || stepOf(m) > stepOf(cur)) newest.set(run, m);
  }
  for (const m of [...newest.values()].sort((a, b) => stepOf(b) - stepOf(a))) {
    if (last.has(m.id)) continue;
    out.push({ key: `new-${m.id}`, title: `Kiểm ${m.id}`, why: "bước mới nhất của run, chưa kiểm lần nào", href: checkHrefFor(m.id) });
  }

  const failed = new Set(checks.filter((c) => c.status === "not_ready").map((c) => c.model_id));
  const full = flows.find((f) => f.can_be_ready !== false);
  const partial = new Set(flows.filter((f) => f.can_be_ready === false).map((f) => f.name));
  if (full) {
    for (const c of last.values()) {
      if (!listed.has(c.model_id) || failed.has(c.model_id)) continue; // đã có lần ra "chưa sẵn sàng": kiểm lại không giúp
      if (c.status !== "needs_evidence" || !partial.has(c.test_flow_name)) continue;
      out.push({
        key: `full-${c.model_id}`,
        title: `Kiểm ${c.model_id} theo “${full.name}”`,
        why: `lần trước chạy “${c.test_flow_name}”: chưa đủ bằng chứng để kết luận`,
        href: checkHrefFor(c.model_id, full.id),
      });
    }
  }
  return out.slice(0, MAX);
}

/**
 * Nhánh Huấn luyện: (1) dataset dùng được mà chưa có model nào; (2) model đã có lần kiểm ra "chưa sẵn sàng" (và chưa
 * lần nào sau đó ra "sẵn sàng"): train tiếp từ checkpoint đó (ADR-016).
 */
export function trainSuggestions(datasets: DatasetLite[], models: ModelLite[], checks: CheckLite[]): Suggestion[] {
  const out: Suggestion[] = [];
  const trained = new Set(models.map((m) => m.dataset_id).filter(Boolean));
  for (const d of datasets) {
    if (d.blocked || d.split === "validation" || trained.has(d.id)) continue;
    out.push({
      key: `ds-${d.id}`,
      title: `Train trên ${d.id}`,
      why: `${d.episodes ?? "?"} episode, chưa có model nào`,
      href: `/?mode=train&dataset=${encodeURIComponent(d.id)}`,
    });
  }
  const ids = new Set(models.map((m) => m.id));
  const failed = new Set(checks.filter((c) => c.status === "not_ready").map((c) => c.model_id));
  for (const c of latestCheck(checks).values()) {
    if (!failed.has(c.model_id) || c.status === "ready" || !ids.has(c.model_id)) continue;
    out.push({
      key: `cont-${c.model_id}`,
      title: `Train tiếp từ ${c.model_id}`,
      why: "đã có lần kiểm ra “chưa sẵn sàng”",
      href: `/?mode=train&init=${encodeURIComponent(c.model_id)}`,
    });
  }
  return out.slice(0, MAX);
}
