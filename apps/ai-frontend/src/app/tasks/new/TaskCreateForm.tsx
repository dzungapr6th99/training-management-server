"use client";

import { LayoutGrid, Search } from "lucide-react";
import Link from "next/link";
import { useState } from "react";

import { Button, Notice } from "@/components/app";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { api, errorMessage, type Schema } from "@/lib/api/client";
import { type RobotOption } from "@/lib/trainOptions";

import { RobotCard } from "../../GatewayTrainForm";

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
 * Thêm tác vụ (ADR-015): id, tên, robot, mô tả. Tác vụ mới chưa có sim nên chạy được kiểm tra dữ liệu, huấn luyện, kiểm
 * tra tĩnh; test sim / kiểm tra độ bền / kiểm tra trên thiết bị cần sim cho tác vụ đó. Backend kiểm id trùng, robot có thật.
 */
export function TaskCreateForm({
  robots,
  initialRobot,
  onCreated,
  onDraftChange,
}: {
  robots: RobotOption[];
  /** Robot chọn sẵn (`?robot=`); không có trong danh sách thì như mặc định. */
  initialRobot?: string;
  /** Callback khi tạo thành công (dùng trong modal để refresh danh sách). */
  onCreated?: (task: Task) => void;
  /** Đồng bộ nháp hiện tại cho AI Copilot. */
  onDraftChange?: (draft: { name: string; id: string; robot_id: string; description: string }) => void;
}) {
  const [name, setName] = useState("");
  const [id, setId] = useState("");
  const [idTouched, setIdTouched] = useState(false);
  const [robot, setRobot] = useState(robots.find((r) => r.id === initialRobot)?.id ?? robots[0]?.id ?? "");
  const [description, setDescription] = useState("");
  const [deckOpen, setDeckOpen] = useState(false);
  const [robotQuery, setRobotQuery] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [created, setCreated] = useState<Task | null>(null);
  const idOk = /^[a-z0-9][a-z0-9_]{2,47}$/.test(id);

  function notifyDraft(next: { name?: string; id?: string; robot_id?: string; description?: string }) {
    onDraftChange?.({
      name: next.name ?? name,
      id: next.id ?? id,
      robot_id: next.robot_id ?? robot,
      description: next.description ?? description,
    });
  }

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
    else {
      setCreated(data);
      onCreated?.(data);
    }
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
          <Button kind="primary" href={`/workflow?view=datasets&import=1&task=${encodeURIComponent(created.id)}`}>
            Nhập dataset từ Hugging Face
          </Button>
          <Button href="/tasks">Về danh sách tác vụ</Button>
        </div>
      </div>
    );
  }

  const selectedRobot = robots.find((r) => r.id === robot);
  const deck = selectedRobot ? [selectedRobot, ...robots.filter((r) => r.id !== selectedRobot.id)] : robots;
  const rq = robotQuery.trim().toLowerCase();
  const filteredRobots = rq
    ? robots.filter((r) => `${r.name} ${r.id} ${r.kind ?? ""}`.toLowerCase().includes(rq))
    : robots;

  function chooseRobot(nextId: string) {
    setRobot(nextId);
    notifyDraft({ robot_id: nextId });
  }

  return (
    <form onSubmit={submit} className="grid max-w-2xl gap-4">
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
              const nextName = e.target.value;
              const nextId = !idTouched ? idFrom(nextName) : id;
              setName(nextName);
              if (!idTouched) setId(nextId);
              notifyDraft({ name: nextName, id: nextId });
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
              notifyDraft({ id: e.target.value });
            }}
            placeholder="vd. sort_parts"
          />
          {id && !idOk ? <span className="inline-error text-xs">chữ thường không dấu, số hoặc _, 3–48 ký tự</span> : null}
        </div>
      </div>
      {robots.length > 0 ? (
        <fieldset className="grid gap-1.5">
          <legend className="mb-1.5 text-sm font-medium">Robot</legend>
          <div className="grid grid-cols-3 gap-2 sm:grid-cols-4 lg:grid-cols-5">
            {deck.slice(0, 4).map((r, i) => (
              <div key={r.id} className={i === 3 ? "hidden lg:block" : i === 2 ? "hidden sm:block" : undefined}>
                <RobotCard r={r} n={r.n_datasets} on={robot === r.id} onPick={chooseRobot} />
              </div>
            ))}
            <button
              type="button"
              onClick={() => setDeckOpen(true)}
              className="flex min-h-32 flex-col items-center justify-center gap-1 rounded-xl border bg-muted/30 p-2 text-center text-sm transition-colors hover:bg-muted/60"
            >
              <LayoutGrid className="size-6 text-muted-foreground" aria-hidden />
              <span className="font-medium">Xem tất cả</span>
              <span className="text-xs text-muted-foreground">{robots.length} robot</span>
            </button>
          </div>
          <Dialog open={deckOpen} onOpenChange={setDeckOpen}>
            <DialogContent>
              <div className="grid gap-3">
                <div className="grid gap-1">
                  <DialogTitle>Chọn robot</DialogTitle>
                  <DialogDescription>Chọn thân robot thực hiện tác vụ này.</DialogDescription>
                </div>
                <div className="relative">
                  <Search className="pointer-events-none absolute top-1/2 left-3 size-4 -translate-y-1/2 text-muted-foreground" />
                  <Input
                    autoFocus
                    value={robotQuery}
                    onChange={(e) => setRobotQuery(e.target.value)}
                    placeholder="Tìm theo tên, mã hoặc loại robot…"
                    className="pl-9"
                  />
                </div>
                <div className="grid max-h-96 grid-cols-2 gap-2 overflow-y-auto pr-1 sm:grid-cols-3">
                  {filteredRobots.map((r) => (
                    <RobotCard
                      key={r.id}
                      r={r}
                      n={r.n_datasets}
                      on={robot === r.id}
                      onPick={(nextId) => {
                        chooseRobot(nextId);
                        setDeckOpen(false);
                      }}
                    />
                  ))}
                </div>
              </div>
            </DialogContent>
          </Dialog>
        </fieldset>
      ) : null}
      <div className="grid gap-1.5">
        <Label htmlFor="desc">Mô tả (tùy chọn)</Label>
        <Input
          id="desc"
          value={description}
          onChange={(e) => {
            setDescription(e.target.value);
            notifyDraft({ description: e.target.value });
          }}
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
