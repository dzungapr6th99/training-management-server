"use client";

import { Plus, Trash2, Users } from "lucide-react";
import { useCallback, useEffect, useState } from "react";

import { Button, Notice, Tag } from "@/components/app";
import { Input } from "@/components/ui/input";
import { api, errorMessage, type Schema } from "@/lib/api/client";

type Group = Schema<"Group">;
type GroupRole = Schema<"GroupMember">["role"];

const ROLES: { value: GroupRole; label: string; hint: string }[] = [
  { value: "member", label: "Thành viên", hint: "xem và dùng dữ liệu của nhóm" },
  { value: "reviewer", label: "Người duyệt", hint: "duyệt checkpoint, đặt public dữ liệu của nhóm" },
  { value: "manager", label: "Quản lý", hint: "như người duyệt, thêm / bớt thành viên" },
];
const ROLE_LABEL = Object.fromEntries(ROLES.map((r) => [r.value, r.label])) as Record<GroupRole, string>;

/**
 * Nhóm người dùng (spec 010): admin thấy và tạo mọi nhóm; người khác thấy nhóm mình thuộc. Quản lý nhóm (hoặc admin) thêm,
 * bớt thành viên và đổi quyền. Người không thuộc nhóm nào là khách: chỉ xem dữ liệu public.
 */
export function GroupsPanel({ isAdmin }: { isAdmin: boolean }) {
  const [groups, setGroups] = useState<Group[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [newId, setNewId] = useState("");
  const [newName, setNewName] = useState("");

  const load = useCallback(async () => {
    const { data, error: err } = await api
      .GET("/api/groups")
      .catch(() => ({ data: undefined, error: { detail: "Không gọi được backend" } }));
    if (!data) {
      setError(errorMessage(err, "Không tải được danh sách nhóm"));
      return;
    }
    setGroups(data);
  }, []);
  useEffect(() => {
    void load();
  }, [load]);

  async function run(call: Promise<{ data?: unknown; error?: unknown } | null>) {
    setError(null);
    const res = await call.catch(() => null);
    if (!res || res.error) {
      setError(errorMessage(res?.error, "Không lưu được"));
      return false;
    }
    await load();
    return true;
  }

  async function create() {
    const ok = await run(api.POST("/api/groups", { body: { id: newId.trim(), name: newName.trim() } }));
    if (ok) {
      setNewId("");
      setNewName("");
    }
  }

  return (
    <section className="grid gap-4 rounded-2xl border bg-card p-5">
      <div className="flex flex-wrap items-center gap-2">
        <Users className="size-4 text-muted-foreground" aria-hidden />
        <h2 className="m-0 text-base font-semibold">Nhóm</h2>
        <span className="muted text-sm">
          Dữ liệu của nhóm chỉ thành viên nhóm xem được; người duyệt của nhóm duyệt checkpoint và đặt public.
        </span>
      </div>

      {error ? <Notice tone="error">{error}</Notice> : null}
      {groups === null && !error ? <p className="muted text-sm">Đang tải…</p> : null}
      {groups?.length === 0 ? (
        <Notice>Bạn chưa thuộc nhóm nào nên chỉ xem được dữ liệu public. Nhờ admin hoặc quản lý nhóm thêm bạn vào.</Notice>
      ) : null}

      <div className="grid gap-3">
        {groups?.map((g) => (
          <GroupCard key={g.id} group={g} canManage={isAdmin || g.my_role === "manager"} onRun={run} />
        ))}
      </div>

      {isAdmin ? (
        <div className="flex flex-wrap items-center gap-2 border-t pt-4">
          <Input
            className="mono w-40"
            placeholder="mã nhóm, vd. shop"
            value={newId}
            onChange={(e) => setNewId(e.target.value.toLowerCase())}
          />
          <Input className="w-56" placeholder="tên nhóm" value={newName} onChange={(e) => setNewName(e.target.value)} />
          <Button kind="primary" onClick={create} disabled={newId.trim().length < 2 || !newName.trim()}>
            <Plus className="size-4" aria-hidden />
            Tạo nhóm
          </Button>
        </div>
      ) : null}
    </section>
  );
}

function GroupCard({
  group,
  canManage,
  onRun,
}: {
  group: Group;
  canManage: boolean;
  onRun: (call: Promise<{ data?: unknown; error?: unknown } | null>) => Promise<boolean>;
}) {
  const [email, setEmail] = useState("");
  const [role, setRole] = useState<GroupRole>("member");
  const path = { params: { path: { group_id: group.id } } } as const;

  async function add() {
    const ok = await onRun(api.PUT("/api/groups/{group_id}/members", { ...path, body: { email: email.trim(), role } }));
    if (ok) setEmail("");
  }

  return (
    <article className="grid gap-3 rounded-xl border p-4">
      <div className="flex flex-wrap items-center gap-2">
        <b className="text-sm font-semibold">{group.name}</b>
        <span className="mono muted text-xs">{group.id}</span>
        {group.my_role ? <Tag tone="info">Bạn: {ROLE_LABEL[group.my_role]}</Tag> : null}
        <span className="muted ml-auto text-xs">{(group.members ?? []).length} thành viên</span>
      </div>

      <ul className="m-0 grid list-none gap-1 p-0">
        {(group.members ?? []).map((m) => (
          <li key={m.email} className="flex flex-wrap items-center gap-2 rounded-lg px-2 py-1.5 text-sm hover:bg-muted/60">
            <span className="mono min-w-0 flex-1 truncate">{m.email}</span>
            {canManage ? (
              <RolePicker
                value={m.role}
                onChange={(r) =>
                  void onRun(api.PUT("/api/groups/{group_id}/members", { ...path, body: { email: m.email, role: r } }))
                }
              />
            ) : (
              <Tag>{ROLE_LABEL[m.role]}</Tag>
            )}
            {canManage ? (
              <button
                type="button"
                aria-label={`Bớt ${m.email} khỏi nhóm`}
                className="grid size-8 place-items-center rounded-md text-muted-foreground hover:bg-muted hover:text-foreground"
                onClick={() =>
                  void onRun(
                    api.DELETE("/api/groups/{group_id}/members", {
                      params: { path: { group_id: group.id }, query: { email: m.email } },
                    }),
                  )
                }
              >
                <Trash2 className="size-4" aria-hidden />
              </button>
            ) : null}
          </li>
        ))}
      </ul>

      {canManage ? (
        <div className="flex flex-wrap items-center gap-2">
          <Input
            className="mono max-w-xs"
            placeholder="email thành viên mới"
            value={email}
            onChange={(e) => setEmail(e.target.value)}
          />
          <RolePicker value={role} onChange={setRole} />
          <Button onClick={add} disabled={!email.trim()}>
            Thêm
          </Button>
        </div>
      ) : null}
    </article>
  );
}

function RolePicker({ value, onChange }: { value: GroupRole; onChange: (r: GroupRole) => void }) {
  return (
    <span role="radiogroup" aria-label="Quyền trong nhóm" className="inline-flex gap-1 rounded-lg bg-muted p-0.5">
      {ROLES.map((r) => (
        <button
          key={r.value}
          type="button"
          role="radio"
          aria-checked={value === r.value}
          title={r.hint}
          onClick={() => onChange(r.value)}
          className={`h-7 rounded-md px-2.5 text-xs ${value === r.value ? "bg-card font-medium shadow-sm" : "text-muted-foreground hover:text-foreground"}`}
        >
          {r.label}
        </button>
      ))}
    </span>
  );
}
