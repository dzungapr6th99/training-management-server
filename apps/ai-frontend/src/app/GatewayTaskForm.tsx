"use client";

import Link from "next/link";
import { useState } from "react";

import { Button, Notice } from "@/components/app";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { api, errorMessage, type Schema } from "@/lib/api/client";

type Task = Schema<"TaskSummary">;

/** Gợi ý id từ tên: chữ thường không dấu, số, _. */
function idFrom(name: string): string {
  return name
    .normalize("NFD")
    .replace(/[̀-ͯ]/g, "")
    .replace(/đ/gi, "d")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "_")
    .replace(/^_+|_+$/g, "")
    .slice(0, 48);
}

/**
 * Bản riêng của cổng vào (hộp thoại ở form huấn luyện), tách khỏi form của trang Tác vụ để chỉnh giao diện riêng.
 * Thêm tác vụ (ADR-015): id, tên, robot, mô tả. Tác vụ mới chưa có sim nên chạy được kiểm tra dữ liệu, huấn luyện, kiểm
 * tra tĩnh; test sim / kiểm tra độ bền / kiểm tra trên thiết bị cần sim cho tác vụ đó. Backend kiểm id trùng, robot có thật.
 */
export function GatewayTaskForm({
  robots,
  initialRobot,
  onDone,
}: {
  robots: { id: string; name: string }[];
  /** Robot đang chọn ở form huấn luyện; không có trong danh sách thì robot đầu tiên. */
  initialRobot?: string;
  /** Xong: đóng hộp thoại, kèm "upload" nếu người dùng muốn nhập dataset (Hugging Face) cho tác vụ ngay. */
  onDone: (taskId: string, next?: "upload") => void;
}) {
  const [name, setName] = useState("");
  const [id, setId] = useState("");
  const [idTouched, setIdTouched] = useState(false);
  const [robot, setRobot] = useState(
    robots.find((r) => r.id === initialRobot)?.id ?? robots[0]?.id ?? "",
  );
  const [description, setDescription] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [created, setCreated] = useState<Task | null>(null);
  const idOk = /^[a-z0-9][a-z0-9_]{2,47}$/.test(id);

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    if (!idOk || name.trim().length < 2 || !robot) return;
    setBusy(true);
    setError(null);
    const { data, error: err } = await api
      .POST("/api/tasks", {
        body: { id, name: name.trim(), robot_id: robot, description: description.trim() || null },
      })
      .catch(() => ({ data: undefined, error: { detail: "Mất kết nối tới backend" } }));
    setBusy(false);
    if (err || !data) setError(errorMessage(err, "Không thêm được tác vụ"));
    else setCreated(data);
  }

  if (created) {
    return (
      <div className="grid gap-3">
        <Notice tone="info">
          Đã thêm tác vụ <span className="mono">{created.id}</span> ({created.name}) cho robot{" "}
          <Link href={`/robots/${encodeURIComponent(created.robot_id ?? "")}`}>{created.robot_id}</Link>. Tác vụ chưa có
          sim: chạy được kiểm tra dữ liệu, huấn luyện và kiểm tra tĩnh.
        </Notice>
        <div className="flex gap-2">
          <Button kind="primary" onClick={() => onDone(created.id, "upload")}>
            Nhập dataset từ Hugging Face
          </Button>
          <Button onClick={() => onDone(created.id)}>Xong</Button>
        </div>
      </div>
    );
  }

  return (
    <form onSubmit={submit} className="grid max-w-xl gap-4">
      {robots.length === 0 ? (
        <Notice tone="warn">
          Chưa có robot nào. <Link href="/robots/new">Thêm robot</Link> trước, rồi quay lại thêm tác vụ.
        </Notice>
      ) : null}
      <div className="grid gap-4 sm:grid-cols-2">
        <div className="grid gap-1.5">
          <Label htmlFor="name">Tên tác vụ</Label>
          <Input
            id="name"
            value={name}
            onChange={(e) => {
              setName(e.target.value);
              if (!idTouched) setId(idFrom(e.target.value));
            }}
            placeholder="vd. Phân loại linh kiện theo màu"
          />
        </div>
        <div className="grid gap-1.5">
          <Label htmlFor="id">Id</Label>
          <Input
            id="id"
            className="mono"
            value={id}
            onChange={(e) => {
              setIdTouched(true);
              setId(e.target.value);
            }}
            placeholder="vd. sort_parts"
          />
          {id && !idOk ? <span className="inline-error text-xs">chữ thường không dấu, số hoặc _, 3–48 ký tự</span> : null}
        </div>
      </div>
      <div className="grid gap-1.5">
        <Label htmlFor="robot">Robot</Label>
        <select
          id="robot"
          className="rounded border bg-background px-2 py-1.5 text-sm"
          value={robot}
          onChange={(e) => setRobot(e.target.value)}
        >
          {robots.map((r) => (
            <option key={r.id} value={r.id}>
              {r.name} ({r.id})
            </option>
          ))}
        </select>
      </div>
      <div className="grid gap-1.5">
        <Label htmlFor="desc">Mô tả (tùy chọn)</Label>
        <Input
          id="desc"
          value={description}
          onChange={(e) => setDescription(e.target.value)}
          placeholder="Robot làm gì, thế nào là thành công"
        />
      </div>
      <p className="muted text-xs">
        Tác vụ mới chưa có sim: chạy được kiểm tra dữ liệu, huấn luyện và kiểm tra tĩnh. Test sim, kiểm tra độ bền và kiểm
        tra trên thiết bị cần nhóm viết sim cho tác vụ này trước. Tác vụ thuộc bạn.
      </p>
      <div>
        <Button kind="primary" type="submit" disabled={!idOk || name.trim().length < 2 || !robot || busy}>
          {busy ? "Đang thêm…" : "Thêm tác vụ"}
        </Button>
      </div>
      {error ? <Notice tone="error">{error}</Notice> : null}
    </form>
  );
}
