"use client";

import { Globe, Lock, UserRound, Users } from "lucide-react";
import { useState } from "react";

import { Button, Notice, Tag } from "@/components/app";
import { Input } from "@/components/ui/input";
import { KIND_LABEL, type ResourceKind, useAccess } from "@/lib/access";
import { api, errorMessage } from "@/lib/api/client";
import { useIdentity } from "@/lib/identity";

type Visibility = "private" | "group" | "public";

const SCOPE: Record<Visibility, { label: string; icon: typeof Globe; hint: string }> = {
  private: { label: "Riêng tư", icon: Lock, hint: "chỉ chủ và người được chia sẻ xem được" },
  group: { label: "Trong nhóm", icon: Users, hint: "thành viên nhóm xem được" },
  public: { label: "Public", icon: Globe, hint: "mọi người đã đăng nhập xem được, kể cả khách" },
};

/**
 * Chủ của một robot / dataset / run / model / job (spec 006), chia sẻ, nhóm và phạm vi xem (spec 010). Chủ hoặc admin sửa
 * danh sách chia sẻ và chuyển chủ; admin nhận chủ thứ chưa có chủ. Người duyệt của nhóm (hoặc admin) đặt / bỏ public;
 * chủ hoặc quản lý nhóm chuyển giữa Riêng tư và Trong nhóm. Máy local (không đăng nhập) không kiểm quyền: chỉ hiện một dòng.
 */
export function OwnerPanel({ kind, id }: { kind: ResourceKind; id: string }) {
  const { access, setAccess } = useAccess(kind, id);
  const me = useIdentity();
  const [editing, setEditing] = useState<"share" | "owner" | null>(null);
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  if (!access) return null;
  if (!access.enforced) {
    return <p className="muted text-xs">Máy này không đăng nhập: không kiểm quyền sở hữu.</p>;
  }
  const canClaim = !access.owner && me?.admin;

  function open(mode: "share" | "owner") {
    setEditing(mode);
    setError(null);
    setText(mode === "share" ? (access?.shared_with ?? []).join(", ") : "");
  }

  async function setScope(visibility: Visibility) {
    setBusy(true);
    setError(null);
    const res = await api.PUT("/api/access/scope", { body: { kind, id, visibility } }).catch(() => null);
    setBusy(false);
    if (!res || res.error || !res.data) {
      setError(errorMessage(res?.error, "Không đổi được phạm vi"));
      return;
    }
    setAccess(res.data);
  }

  async function save() {
    setBusy(true);
    setError(null);
    const emails = text.split(/[\s,;]+/).filter(Boolean);
    const res =
      editing === "share"
        ? await api.PUT("/api/access/share", { body: { kind, id, emails } }).catch(() => null)
        : await api.PUT("/api/access/owner", { body: { kind, id, owner: emails[0] ?? "" } }).catch(() => null);
    setBusy(false);
    if (!res || res.error || !res.data) {
      setError(errorMessage(res?.error, "Không lưu được"));
      return;
    }
    setAccess(res.data);
    setEditing(null);
  }

  return (
    <div className="grid gap-2 rounded-md border px-3 py-2 text-sm">
      <div className="flex flex-wrap items-center gap-2">
        <UserRound className="size-3.5 text-muted-foreground" aria-hidden />
        <span>
          Chủ: <span className="mono">{access.owner ?? "chưa có chủ (ai cũng dùng được)"}</span>
          {access.owner_from ? <span className="muted"> · theo {access.owner_from}</span> : null}
        </span>
        {(access.shared_with ?? []).length > 0 ? (
          <span className="muted">· chia sẻ với {(access.shared_with ?? []).join(", ")}</span>
        ) : null}
        {!access.can_use ? <Tag tone="warn">Bạn chưa được dùng {KIND_LABEL[kind]} này</Tag> : null}
        <span className="ml-auto flex gap-2">
          {access.can_change && access.owner ? (
            <>
              <Button onClick={() => open("share")}>Chia sẻ</Button>
              <Button onClick={() => open("owner")}>Chuyển chủ</Button>
            </>
          ) : null}
          {canClaim ? <Button onClick={() => open("owner")}>Đặt chủ</Button> : null}
        </span>
      </div>
      <ScopeRow
        visibility={(access.visibility ?? "group") as Visibility}
        group={access.group_id ?? "lab"}
        groupName={me?.groups?.find((g) => g.id === access.group_id)?.name}
        canPublish={!!access.can_publish}
        canChange={access.can_change}
        busy={busy}
        onChange={setScope}
      />
      {editing ? (
        <div className="flex flex-wrap items-center gap-2">
          <Input
            className="mono max-w-md"
            value={text}
            onChange={(e) => setText(e.target.value)}
            placeholder={editing === "share" ? "email, cách nhau bởi dấu phẩy (để trống: bỏ chia sẻ)" : "email chủ mới"}
          />
          <Button kind="primary" onClick={save} disabled={busy || (editing === "owner" && !text.trim())}>
            {busy ? "Đang lưu…" : "Lưu"}
          </Button>
          <Button onClick={() => setEditing(null)}>Thôi</Button>
          <span className="muted text-xs">
            {editing === "share"
              ? "Người được chia sẻ chạy job trên nó được (train, đánh giá, test sim, kiểm tra trên thiết bị), không sửa / xóa được."
              : "Sau khi chuyển, bạn mất quyền sửa nếu không phải admin."}
          </span>
        </div>
      ) : null}
      {error ? <Notice tone="error">{error}</Notice> : null}
    </div>
  );
}

function ScopeRow({
  visibility,
  group,
  groupName,
  canPublish,
  canChange,
  busy,
  onChange,
}: {
  visibility: Visibility;
  group: string;
  groupName?: string;
  canPublish: boolean;
  canChange: boolean;
  busy: boolean;
  onChange: (v: Visibility) => void;
}) {
  const s = SCOPE[visibility];
  return (
    <div className="flex flex-wrap items-center gap-2">
      <s.icon className="size-3.5 text-muted-foreground" aria-hidden />
      <span>
        {s.label} · nhóm <span className="mono">{groupName ?? group}</span>
        <span className="muted"> · {s.hint}</span>
      </span>
      <span className="ml-auto flex gap-2">
        {canChange && visibility !== "public" ? (
          <Button disabled={busy} onClick={() => onChange(visibility === "private" ? "group" : "private")}>
            {visibility === "private" ? "Cho cả nhóm xem" : "Chỉ mình tôi"}
          </Button>
        ) : null}
        {canPublish ? (
          visibility === "public" ? (
            <Button disabled={busy} onClick={() => onChange("group")}>
              Bỏ public
            </Button>
          ) : (
            <Button disabled={busy} onClick={() => onChange("public")}>
              Đặt public
            </Button>
          )
        ) : null}
      </span>
    </div>
  );
}
