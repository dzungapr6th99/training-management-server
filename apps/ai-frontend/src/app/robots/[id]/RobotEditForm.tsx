"use client";

import { useRouter } from "next/navigation";
import { useMemo, useState } from "react";

import { Button, Notice } from "@/components/app";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { deniedReason, useAccess } from "@/lib/access";
import { api, errorMessage, type Schema } from "@/lib/api/client";

type DesignDir = Schema<"DesignDir">;
type RobotBody = Schema<"RobotBody">;

const KINDS = ["arm", "humanoid", "hand", "other"];
const STATUSES: [string, string][] = [
  ["active", "đang dùng"],
  ["design", "đang thiết kế"],
  ["component", "linh kiện"],
  ["deprecated", "ngừng dùng"],
];

type Form = {
  name: string;
  kind: string;
  status: string;
  description: string;
  state_dim: string;
  action_dim: string;
  cameras: string;
  design_dir: string;
  urdf: string;
  usd: string;
  usd_ros: string;
  notes: string;
};

function str(v: unknown): string {
  return v == null ? "" : String(v);
}

function initial(c: Record<string, unknown>): Form {
  return {
    name: str(c.name),
    kind: str(c.kind) || "other",
    status: str(c.status) || "design",
    description: str(c.description),
    state_dim: str(c.state_dim),
    action_dim: str(c.action_dim),
    cameras: Array.isArray(c.cameras) ? c.cameras.join(", ") : "",
    design_dir: str(c.design_dir),
    urdf: str(c.urdf),
    usd: str(c.usd),
    usd_ros: str(c.usd_ros),
    notes: str(c.notes),
  };
}

/** Form thành body PUT: chỉ field đã đổi (backend sửa đúng các field được gửi). */
function patchOf(before: Form, after: Form): RobotBody {
  const out: Record<string, unknown> = {};
  for (const k of Object.keys(after) as (keyof Form)[]) {
    if (after[k] === before[k]) continue;
    const v = after[k].trim();
    if (k === "state_dim" || k === "action_dim") out[k] = v ? Number(v) : null;
    else if (k === "cameras") out[k] = v.split(/[\s,;]+/).filter(Boolean);
    else if (k === "usd_ros") out[k] = v || null;
    else out[k] = v || null;
  }
  return out as RobotBody;
}

/**
 * Sửa robot (chủ hoặc admin, spec 006): thông số, camera, file URDF / USD trong design/. File chọn từ danh sách có trên
 * đĩa (`GET /api/design/dirs`), không gõ tay. Xóa: robot có sẵn bị ẩn (file giữ nguyên); robot tải lên từ web bị xóa cùng
 * thư mục design/<id> của nó (backend chỉ xóa thư mục có dấu tải lên đúng id).
 */
export function RobotEditForm({
  robotId,
  configured,
  dirs,
  embedded = false,
  onDone,
}: {
  robotId: string;
  configured: Record<string, unknown>;
  dirs: DesignDir[];
  /** Trong panel Sửa: form luôn mở, Lưu / Thôi đóng panel qua `onDone`. */
  embedded?: boolean;
  onDone?: () => void;
}) {
  const router = useRouter();
  const { access } = useAccess("robot", robotId);
  const start = useMemo(() => initial(configured), [configured]);
  const [openState, setOpen] = useState(false);
  const open = embedded || openState;
  const close = () => (embedded ? onDone?.() : setOpen(false));
  const [form, setForm] = useState<Form>(start);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const blocked = access?.enforced && !access.can_change ? deniedReason(access, "change") : null;
  const dir = dirs.find((d) => d.dir === form.design_dir);
  const urdfs = dir?.urdf ?? [];
  const usds = dir?.usd ?? [];
  const patch = patchOf(start, form);
  const changed = Object.keys(patch).length > 0;
  const dimsOk = ["state_dim", "action_dim"].every((k) => {
    const v = form[k as "state_dim"].trim();
    return !v || (/^\d+$/.test(v) && Number(v) >= 1 && Number(v) <= 512);
  });

  function set<K extends keyof Form>(k: K, v: Form[K]) {
    setForm((f) => {
      const next = { ...f, [k]: v };
      if (k === "design_dir") {
        // đổi thư mục: chọn sẵn URDF / USD nếu thư mục mới chỉ có một file mỗi loại
        const d = dirs.find((x) => x.dir === v);
        next.urdf = d?.urdf?.length === 1 ? d.urdf[0] : "";
        next.usd = d?.usd?.length === 1 ? d.usd[0] : "";
        next.usd_ros = "";
      }
      return next;
    });
  }

  async function save() {
    setBusy(true);
    setError(null);
    const { error: err } = await api
      .PUT("/api/robots/{robot_id}", { params: { path: { robot_id: robotId } }, body: patch })
      .catch(() => ({ error: { detail: "Mất kết nối tới backend" } }));
    setBusy(false);
    if (err) {
      setError(errorMessage(err, "Không lưu được"));
      return;
    }
    close();
    router.refresh();
  }

  async function remove() {
    if (
      !window.confirm(
        `Xóa robot ${robotId}? Dataset / model gán cho robot bị bỏ gán. Robot tải lên từ web: xóa luôn thư mục ` +
          `design/${robotId}, không khôi phục được. Robot có sẵn: chỉ ẩn, file giữ nguyên.`,
      )
    )
      return;
    setBusy(true);
    const { data, error: err } = await api
      .DELETE("/api/robots/{robot_id}", { params: { path: { robot_id: robotId } } })
      .catch(() => ({ data: undefined, error: { detail: "Mất kết nối tới backend" } }));
    setBusy(false);
    if (err || !data) {
      setError(errorMessage(err, "Không xóa được"));
      return;
    }
    router.push("/robots");
    router.refresh();
  }

  if (blocked) return <p className="muted text-xs">{blocked}</p>;
  if (!open) {
    return (
      <div>
        <Button onClick={() => { setForm(start); setError(null); setOpen(true); }}>Sửa robot</Button>
      </div>
    );
  }

  const text = (k: keyof Form, label: string, props: React.InputHTMLAttributes<HTMLInputElement> = {}) => (
    <div className="grid gap-1.5">
      <Label htmlFor={`r-${k}`}>{label}</Label>
      <Input id={`r-${k}`} value={form[k]} onChange={(e) => set(k, e.target.value)} {...props} />
    </div>
  );
  const select = (k: keyof Form, label: string, options: [string, string][], allowEmpty?: string) => (
    <div className="grid gap-1.5">
      <Label htmlFor={`r-${k}`}>{label}</Label>
      <select id={`r-${k}`} className="mono rounded border bg-background px-2 py-1.5 text-sm" value={form[k]}
        onChange={(e) => set(k, e.target.value)}>
        {allowEmpty !== undefined ? <option value="">{allowEmpty}</option> : null}
        {form[k] && !options.some(([v]) => v === form[k]) ? <option value={form[k]}>{form[k]} (không thấy trên đĩa)</option> : null}
        {options.map(([v, l]) => (
          <option key={v} value={v}>
            {l}
          </option>
        ))}
      </select>
    </div>
  );

  return (
    <div className={embedded ? "grid gap-4" : "grid gap-4 rounded-md border p-4"}>
      <div className="grid gap-4 sm:grid-cols-2">
        {text("name", "Tên")}
        {select("kind", "Loại", KINDS.map((k) => [k, k]))}
        {select("status", "Trạng thái", STATUSES)}
        {text("cameras", "Camera (cách nhau bởi dấu phẩy)", { className: "mono" })}
        {text("state_dim", "Số chiều state", { className: "mono", inputMode: "numeric" })}
        {text("action_dim", "Số chiều action", { className: "mono", inputMode: "numeric" })}
      </div>
      {text("description", "Mô tả")}
      <div className="grid gap-4 sm:grid-cols-2">
        {select("design_dir", "Thư mục trong design/", dirs.map((d) => [d.dir, d.dir]), "— chưa chọn —")}
        {select("urdf", "URDF", urdfs.map((f) => [f, f]), "— chọn —")}
        {select("usd", "USD (sim)", usds.map((f) => [f, f]), "— chưa có —")}
        {select("usd_ros", "USD có ROS (tùy chọn)", usds.map((f) => [f, f]), "— không —")}
      </div>
      {text("notes", "Ghi chú")}
      {!dimsOk ? <Notice tone="warn">Số chiều state / action là số nguyên 1–512 hoặc để trống.</Notice> : null}
      {error ? <Notice tone="error">{error}</Notice> : null}
      <div className="flex flex-wrap gap-2">
        <Button kind="primary" onClick={save} disabled={busy || !changed || !dimsOk}>
          {busy ? "Đang lưu…" : changed ? `Lưu (${Object.keys(patch).length} thay đổi)` : "Chưa có thay đổi"}
        </Button>
        <Button onClick={close} disabled={busy}>
          Thôi
        </Button>
        <span className="ml-auto">
          <Button kind="danger" onClick={remove} disabled={busy}>
            Xóa robot
          </Button>
        </span>
      </div>
      <p className="muted text-xs">
        Robot có sẵn (registry): sửa được lưu thành lớp chỉnh sửa, xóa là ẩn (khôi phục được), file giữ nguyên. Robot tải
        lên từ web: xóa là xóa luôn thư mục design/ của nó.
      </p>
    </div>
  );
}
