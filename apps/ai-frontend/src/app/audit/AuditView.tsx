"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";

import { Button, Notice, Tag, type TagTone } from "@/components/app";
import { Input } from "@/components/ui/input";
import { api, errorMessage, type Schema } from "@/lib/api/client";
import { formatDateTime, modelHref } from "@/lib/format";

type Event = Schema<"AuditEvent">;
export type AuditFilters = { actor?: string; target?: string; request_id?: string };

const ACTION: Record<string, string> = {
  start_train: "Bắt đầu huấn luyện",
  start_eval: "Chạy kiểm tra độ bền",
  start_generate: "Sinh dataset",
  start_combine: "Gộp dataset",
  start_simtest: "Chạy test sim",
  start_gate2: "Chạy kiểm tra trên thiết bị",
  job_cancel: "Hủy job",
  robot_create: "Tạo robot",
  robot_update: "Sửa robot",
  robot_delete: "Xóa robot",
  robot_restore: "Khôi phục robot",
  assign: "Gán cho robot",
  model_register: "Đăng ký model",
  model_update: "Sửa model",
  model_delete: "Xóa model",
  model_restore: "Khôi phục model",
  upload_package: "Đưa checkpoint lên lab",
  access_share: "Chia sẻ",
  access_owner: "Đổi chủ",
  record_decision: "Ghi quyết định duyệt",
  reindex: "Quét lại dữ liệu",
  login: "Đăng nhập",
  "job.queued": "Job vào hàng chờ",
  "job.started": "Job bắt đầu chạy",
  "job.finished": "Job kết thúc",
};

const OUTCOME: Record<Event["outcome"], [string, TagTone]> = {
  ok: ["ok", "pass"],
  denied: ["bị chặn", "fail"],
  rejected: ["bị từ chối", "warn"],
  error: ["lỗi", "fail"],
};

function targetLink(e: Event) {
  if (!e.target) return "—";
  const href =
    e.kind === "model"
      ? modelHref(e.target)
      : e.kind === "job"
        ? `/jobs/${encodeURIComponent(e.target)}`
        : e.kind === "robot"
          ? `/robots/${encodeURIComponent(e.target)}`
          : e.kind === "dataset"
            ? `/datasets/${encodeURIComponent(e.target)}`
            : e.kind === "run"
              ? `/training/${encodeURIComponent(e.target)}`
              : null;
  const text = `${e.kind ? `${e.kind} ` : ""}${e.target}`;
  return href ? <Link href={href}>{text}</Link> : text;
}

function detailText(e: Event): string {
  const d = (e.detail ?? {}) as Record<string, unknown>;
  const parts: string[] = [];
  if (typeof d.denied === "string") parts.push(d.denied);
  if (Array.isArray(d.claimed)) parts.push(`chủ mới: ${d.claimed.join(", ")}`);
  if (typeof d.decision === "string") parts.push(`quyết định: ${d.decision}`);
  if (typeof d.status === "string") parts.push(`trạng thái: ${d.status}${d.exit_code != null ? ` (mã ${d.exit_code})` : ""}`);
  if (typeof d.by === "string") parts.push(`bấm bởi ${d.by}`);
  if (typeof d.reason === "string") parts.push(d.reason);
  return parts.join(" · ");
}

/**
 * Nhật ký thao tác (spec 006), hỏi từ trình duyệt nên backend biết ai đang xem: kỹ sư thấy request của mình, reviewer /
 * admin thấy hết. Lọc theo mã request = một cú bấm và mọi bước job nó tạo ra, xếp theo thời gian.
 */
export function AuditView({ initial }: { initial: AuditFilters }) {
  const router = useRouter();
  const [form, setForm] = useState<AuditFilters>(initial);
  const [events, setEvents] = useState<Event[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const trace = !!initial.request_id;

  useEffect(() => {
    let live = true;
    setEvents(null);
    const query = Object.fromEntries(Object.entries(initial).filter(([, v]) => v)) as AuditFilters;
    api
      .GET("/api/audit", { params: { query: { ...query, limit: 500 } } })
      .then(({ data, error: err }) => {
        if (!live) return;
        if (err || !data) setError(errorMessage(err, "Không đọc được nhật ký"));
        else setEvents(trace ? [...data].reverse() : data);
      })
      .catch(() => live && setError("Mất kết nối tới backend"));
    return () => {
      live = false;
    };
  }, [initial, trace]);

  function apply(next: AuditFilters) {
    const q = new URLSearchParams(Object.entries(next).filter(([, v]) => v) as [string, string][]);
    router.push(`/audit${q.size ? `?${q}` : ""}`);
  }

  return (
    <div className="grid gap-4">
      <form
        className="flex flex-wrap items-end gap-2"
        onSubmit={(e) => {
          e.preventDefault();
          apply(form);
        }}
      >
        <Input className="mono w-56" placeholder="người (email)" value={form.actor ?? ""}
          onChange={(e) => setForm({ ...form, actor: e.target.value })} />
        <Input className="mono w-56" placeholder="đối tượng (id)" value={form.target ?? ""}
          onChange={(e) => setForm({ ...form, target: e.target.value })} />
        <Input className="mono w-48" placeholder="mã request" value={form.request_id ?? ""}
          onChange={(e) => setForm({ ...form, request_id: e.target.value })} />
        <Button kind="primary" type="submit">Lọc</Button>
        <Button onClick={() => apply({})}>Bỏ lọc</Button>
      </form>
      {trace ? (
        <Notice tone="info">
          Lần vết request <span className="mono">{initial.request_id}</span>: cú bấm và các bước của job nó tạo ra, theo
          thời gian.
        </Notice>
      ) : null}
      {error ? <Notice tone="error">{error}</Notice> : null}
      {events === null && !error ? <p className="muted">Đang tải…</p> : null}
      {events && events.length === 0 ? <Notice>Không có dòng nào.</Notice> : null}
      {events && events.length > 0 ? (
        <div className="table-wrap">
          <table className="table">
            <thead>
              <tr>
                <th>Lúc</th>
                <th>Người</th>
                <th>Việc</th>
                <th>Đối tượng</th>
                <th>Kết quả</th>
                <th>Chi tiết</th>
                <th>Request</th>
              </tr>
            </thead>
            <tbody>
              {events.map((e) => (
                <tr key={e.id}>
                  <td className="mono whitespace-nowrap text-xs">{formatDateTime(e.at)}</td>
                  <td className="mono text-xs">{e.actor}</td>
                  <td>{ACTION[e.action] ?? e.action}</td>
                  <td className="mono text-xs">{targetLink(e)}</td>
                  <td className="whitespace-nowrap">
                    <Tag tone={OUTCOME[e.outcome][1]}>{OUTCOME[e.outcome][0]}</Tag>
                    {e.status_code ? <span className="muted text-xs"> {e.status_code}</span> : null}
                    {e.duration_ms != null ? <span className="muted text-xs"> · {e.duration_ms} ms</span> : null}
                  </td>
                  <td className="text-xs">{detailText(e)}</td>
                  <td className="mono text-xs">
                    {e.request_id ? (
                      <Link href={`/audit?request_id=${encodeURIComponent(e.request_id)}`}>{e.request_id}</Link>
                    ) : (
                      "—"
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : null}
    </div>
  );
}
