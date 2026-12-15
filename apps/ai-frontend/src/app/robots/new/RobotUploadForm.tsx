"use client";

import Link from "next/link";
import { useState } from "react";

import { Button, Notice } from "@/components/app";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { errorMessage, type Schema } from "@/lib/api/client";

type Result = Schema<"RobotUploadResult">;

const KINDS = [
  ["arm", "Cánh tay"],
  ["humanoid", "Humanoid"],
  ["hand", "Bàn tay"],
  ["other", "Khác"],
] as const;

/** Gợi ý id từ tên file: chữ thường, số, _ / -. */
function idFrom(name: string): string {
  return name
    .replace(/\.(zip|urdf)$/i, "")
    .toLowerCase()
    .replace(/[^a-z0-9_-]+/g, "_")
    .replace(/^[^a-z0-9]+/, "")
    .slice(0, 41);
}

/**
 * Thêm robot từ gói mô tả: zip (URDF + mesh, USD nếu có) hoặc một file .urdf. Gửi qua route chuyển theo dòng
 * (`/api/robots/upload`), không qua rewrite (rewrite chỉ giữ 10 MB đầu). Backend kiểm URDF, báo mesh thiếu / file bỏ qua.
 * `onDone`: dùng trong hộp thoại (cổng vào); nút cuối gọi nó thay vì mở trang robot.
 */
export function RobotUploadForm({ onDone }: { onDone?: (robotId: string) => void } = {}) {
  const [file, setFile] = useState<File | null>(null);
  const [id, setId] = useState("");
  const [name, setName] = useState("");
  const [kind, setKind] = useState("arm");
  const [description, setDescription] = useState("");
  const [cameras, setCameras] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<Result | null>(null);
  const idOk = /^[a-z0-9][a-z0-9_-]{1,40}$/.test(id);

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    if (!file || !idOk) return;
    setBusy(true);
    setError(null);
    setResult(null);
    const q = new URLSearchParams({ id, kind, filename: file.name });
    if (name.trim()) q.set("name", name.trim());
    if (description.trim()) q.set("description", description.trim());
    if (cameras.trim()) q.set("cameras", cameras.trim());
    try {
      const res = await fetch(`/api/robots/upload?${q}`, {
        method: "POST",
        headers: { "Content-Type": file.name.toLowerCase().endsWith(".zip") ? "application/zip" : "application/xml" },
        body: file,
      });
      const body = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
      if (!res.ok) setError(errorMessage(body, `Không thêm được robot (HTTP ${res.status})`));
      else setResult(body as Result);
    } catch {
      setError("Mất kết nối tới backend");
    } finally {
      setBusy(false);
    }
  }

  if (result) {
    return (
      <div className="grid gap-3">
        <Notice tone="info">
          Đã thêm robot <Link href={`/robots/${encodeURIComponent(result.id)}`}>{result.id}</Link>: {result.files} file,
          URDF <span className="mono">{result.urdf}</span>
          {result.usd ? (
            <>
              , USD <span className="mono">{result.usd}</span>
            </>
          ) : null}
          , {result.joints} khớp chuyển động.
        </Notice>
        {(result.warnings ?? []).map((w) => (
          <Notice key={w} tone="warn">
            {w}
          </Notice>
        ))}
        {(result.missing_meshes ?? []).length > 0 ? (
          <details>
            <summary>Mesh thiếu ({(result.missing_meshes ?? []).length})</summary>
            <ul className="mono text-xs">
              {(result.missing_meshes ?? []).map((m) => (
                <li key={m}>{m}</li>
              ))}
            </ul>
          </details>
        ) : null}
        {(result.skipped ?? []).length > 0 ? (
          <details>
            <summary>File bỏ qua, không phải mô tả robot ({(result.skipped ?? []).length})</summary>
            <ul className="mono text-xs">
              {(result.skipped ?? []).map((m) => (
                <li key={m}>{m}</li>
              ))}
            </ul>
          </details>
        ) : null}
        <div className="flex gap-2">
          {onDone ? (
            <Button kind="primary" onClick={() => onDone(result.id)}>
              Xong
            </Button>
          ) : (
            <Button kind="primary" href={`/robots/${encodeURIComponent(result.id)}`}>
              Xem robot và mô hình 3D
            </Button>
          )}
          <Button onClick={() => { setResult(null); setFile(null); setId(""); setName(""); }}>Thêm robot khác</Button>
        </div>
      </div>
    );
  }

  return (
    <form onSubmit={submit} className="grid max-w-xl gap-4">
      <div className="grid gap-1.5">
        <Label htmlFor="file">Gói mô tả robot</Label>
        <Input
          id="file"
          type="file"
          accept=".zip,.urdf,application/zip"
          onChange={(e) => {
            const f = e.target.files?.[0] ?? null;
            setFile(f);
            if (f && !id) setId(idFrom(f.name));
          }}
        />
        <span className="muted text-xs">
          .zip chứa file .urdf và thư mục mesh (giữ nguyên cấu trúc gói ROS, vd. <span className="mono">x_description/</span>
          ), có thể kèm USD và embodiment.yaml; hoặc một file .urdf. Chỉ có .xacro thì chuyển sang URDF trước.
        </span>
      </div>
      <div className="grid gap-4 sm:grid-cols-2">
        <div className="grid gap-1.5">
          <Label htmlFor="id">Id</Label>
          <Input id="id" className="mono" value={id} onChange={(e) => setId(e.target.value)} placeholder="vd. my_arm" />
          {id && !idOk ? <span className="inline-error text-xs">chữ thường, số, _ hoặc -, 2–41 ký tự</span> : null}
        </div>
        <div className="grid gap-1.5">
          <Label htmlFor="name">Tên (bỏ trống: lấy từ URDF)</Label>
          <Input id="name" value={name} onChange={(e) => setName(e.target.value)} />
        </div>
        <div className="grid gap-1.5">
          <Label htmlFor="kind">Loại</Label>
          <select id="kind" className="rounded border bg-background px-2 py-1.5 text-sm" value={kind}
            onChange={(e) => setKind(e.target.value)}>
            {KINDS.map(([v, l]) => (
              <option key={v} value={v}>
                {l}
              </option>
            ))}
          </select>
        </div>
        <div className="grid gap-1.5">
          <Label htmlFor="cams">Camera (tùy chọn)</Label>
          <Input id="cams" className="mono" value={cameras} onChange={(e) => setCameras(e.target.value)}
            placeholder="camera1, wrist" />
        </div>
      </div>
      <div className="grid gap-1.5">
        <Label htmlFor="desc">Mô tả (tùy chọn)</Label>
        <Input id="desc" value={description} onChange={(e) => setDescription(e.target.value)} />
      </div>
      <p className="muted text-xs">
        Số chiều state / action lấy theo số khớp chuyển động trong URDF; sửa sau ở màn robot nếu khác. Robot thuộc bạn:
        người khác cần bạn chia sẻ mới dùng được.
      </p>
      <div>
        <Button kind="primary" type="submit" disabled={!file || !idOk || busy}>
          {busy ? "Đang tải lên và kiểm…" : "Thêm robot"}
        </Button>
      </div>
      {error ? <Notice tone="error">{error}</Notice> : null}
    </form>
  );
}
