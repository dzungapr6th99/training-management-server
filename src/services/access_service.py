"""Quyền sở hữu và nhật ký thao tác (spec 006); luật ở `src/models/access.py`.

Lưu ở Neon Postgres khi có `DATABASE_URL` và không đặt `ACCESS_DB_PATH`; không thì SQLite riêng (`ACCESS_DB_PATH`, mặc
định `access.db` cạnh DB chỉ mục). DB chỉ mục giữ đúng schema của bản cũ và không tạo bảng lúc khởi động (spec 001
FR-016), nên chủ / chia sẻ / nhật ký không nằm ở đó. Nhật ký chỉ thêm dòng; trên Neon nó được ghi ở luồng nền để request
không phải chờ một lượt đi về mạng.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from src.models.access import (
    DEFAULT_GROUP,
    AccessDeniedError,
    AuditEvent,
    Group,
    GroupCreate,
    GroupMember,
    GroupRename,
    MemberRequest,
    Op,
    OwnerRequest,
    Ownership,
    ResourceInfo,
    ResourceKind,
    ScopeRequest,
    ShareRequest,
)
from src.models.auth import GroupRole, Identity, MyGroup
from src.models.training import StudioInvalidError
from src.services import trace
from src.services.sql_backend import SqlBackend, SqlSession

log = logging.getLogger("studio.audit")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS ownership (
  kind TEXT NOT NULL, id TEXT NOT NULL, owner TEXT NOT NULL, created TEXT NOT NULL, request_id TEXT,
  PRIMARY KEY (kind, id)
);
CREATE TABLE IF NOT EXISTS share (
  kind TEXT NOT NULL, id TEXT NOT NULL, email TEXT NOT NULL, PRIMARY KEY (kind, id, email)
);
CREATE TABLE IF NOT EXISTS audit (
  id INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT NOT NULL, request_id TEXT, actor TEXT NOT NULL, role TEXT,
  action TEXT NOT NULL, method TEXT, path TEXT, kind TEXT, target TEXT, outcome TEXT NOT NULL, status_code INTEGER,
  duration_ms INTEGER, detail TEXT
);
CREATE INDEX IF NOT EXISTS audit_request ON audit (request_id);
CREATE INDEX IF NOT EXISTS audit_target ON audit (kind, target);
CREATE INDEX IF NOT EXISTS audit_actor ON audit (actor);
CREATE TABLE IF NOT EXISTS user_group (
  id TEXT PRIMARY KEY, name TEXT NOT NULL, created TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS group_member (
  group_id TEXT NOT NULL, email TEXT NOT NULL, role TEXT NOT NULL, added TEXT NOT NULL, PRIMARY KEY (group_id, email)
);
CREATE INDEX IF NOT EXISTS group_member_email ON group_member (email);
CREATE TABLE IF NOT EXISTS inbox_state (
  email TEXT NOT NULL, item TEXT NOT NULL, state TEXT NOT NULL, at TEXT NOT NULL, PRIMARY KEY (email, item)
);
CREATE TABLE IF NOT EXISTS resource_scope (
  kind TEXT NOT NULL, id TEXT NOT NULL, group_id TEXT NOT NULL, visibility TEXT NOT NULL, changed TEXT NOT NULL,
  changed_by TEXT, PRIMARY KEY (kind, id)
);
"""

# Cùng bảng trên Postgres; chỉ khác cột tự tăng của nhật ký.
_PG_SCHEMA = _SCHEMA.replace("id INTEGER PRIMARY KEY AUTOINCREMENT", "id BIGSERIAL PRIMARY KEY")

KIND_LABEL = {"robot": "robot", "dataset": "dataset", "run": "run", "model": "model", "job": "job", "task": "tác vụ",
              "eval": "eval"}


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def actor_of(identity: Identity | None) -> str:
    if identity is None:
        return "local"
    return identity.email or "local"


def _member_name(e: str) -> str:
    """Email thành viên nhóm; nhận cả tên tài khoản mặc định không có '@' (`engineer`, `reviewer`, `admin`)."""
    e = e.strip().lower()
    if not e or len(e) > 200 or any(c.isspace() for c in e):
        raise StudioInvalidError(f"email không hợp lệ: {e!r}")
    return e


def _email(e: str) -> str:
    e = e.strip().lower()
    if "@" not in e or len(e) > 200 or any(c.isspace() for c in e):
        raise StudioInvalidError(f"email không hợp lệ: {e!r}")
    return e


class AccessService:
    def __init__(
        self,
        db_path: str | Path | None = None,
        *,
        database_url: str | None = None,
        database_url_unpooled: str | None = None,
    ):
        self._db = SqlBackend(
            db_path,
            sqlite_schema=_SCHEMA,
            postgres_schema=_PG_SCHEMA,
            database_url=database_url,
            database_url_unpooled=database_url_unpooled,
        )
        self.db_path = self._db.sqlite_path
        # Nhật ký trên Neon ghi ở một luồng nền, theo đúng thứ tự gửi; SQLite cục bộ đủ nhanh để ghi ngay.
        self._audit_writer = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="audit") if self._db.is_postgres else None
        )

    @contextmanager
    def _connect(self) -> Iterator[SqlSession]:
        with self._db.session() as con:
            yield con

    # ------------------------------------------------------------------------------------------ chủ
    def enforced(self, identity: Identity) -> bool:
        """Có người đăng nhập thật (Cloudflare Access hoặc đăng nhập bằng email): kiểm quyền. Chế độ dev / fixed thì không."""
        return identity.mode in ("cloudflare", "otp") and bool(identity.email)

    def _owner_row(self, con, kind: str, target: str) -> tuple[dict | None, str, str]:
        """(dòng chủ, kind thật, id thật). Model của run: chủ là chủ run, trừ khi model có chủ riêng (đăng ký tay)."""
        r = con.execute("SELECT * FROM ownership WHERE kind=? AND id=?", (kind, target)).fetchone()
        if r is None and kind == "model" and "/" in target:
            run = target.split("/", 1)[0]
            r2 = con.execute("SELECT * FROM ownership WHERE kind='run' AND id=?", (run,)).fetchone()
            if r2 is not None:
                return dict(r2), "run", run
        return (dict(r) if r else None), kind, target

    def _scope_row(self, con, kind: str, target: str) -> tuple[str, str]:
        """(nhóm, phạm vi). Model kế thừa phạm vi của run, trừ khi có dòng riêng; chưa có dòng thì thuộc nhóm mặc định."""
        r = con.execute("SELECT group_id, visibility FROM resource_scope WHERE kind=? AND id=?", (kind, target)).fetchone()
        if r is None and kind == "model" and "/" in target:
            r = con.execute("SELECT group_id, visibility FROM resource_scope WHERE kind='run' AND id=?",
                            (target.split("/", 1)[0],)).fetchone()
        return (r["group_id"], r["visibility"]) if r else (DEFAULT_GROUP, "group")

    def _roles(self, con, email: str | None) -> dict[str, str]:
        if not email:
            return {}
        return {r["group_id"]: r["role"] for r in con.execute(
            "SELECT group_id, role FROM group_member WHERE email=?", (email.lower(),))}

    def _rights(self, identity: Identity, *, owner: str | None, shared: list[str], group: str, visibility: str,
                roles: dict[str, str]) -> dict[str, bool]:
        """Luật spec 006 + 010 cho một đối tượng, từ dữ liệu đã đọc sẵn (dùng chung cho một đối tượng và cả danh sách)."""
        if not self.enforced(identity) or identity.admin:
            return {"view": True, "change": True, "use": True, "publish": True}
        me = (identity.email or "").lower()
        mine = owner is not None and owner.lower() == me
        is_shared = me in shared
        group_role = roles.get(group)
        view = visibility == "public" or mine or is_shared or (visibility == "group" and group_role is not None)
        change = mine or group_role == "manager" or (owner is None and group_role is not None and visibility != "private")
        # Chạy job: luật spec 006 (chủ, người được chia sẻ); nhóm chỉ quyết định ai xem. Thứ public: ai trong nhóm nào cũng dùng.
        use = change or (view and (is_shared or (visibility == "public" and bool(roles))))
        publish = group_role in ("reviewer", "manager")
        return {"view": view, "change": change, "use": use, "publish": publish}

    def describe(self, identity: Identity, kind: ResourceKind, target: str) -> Ownership:
        with self._connect() as con:
            row, k, t = self._owner_row(con, kind, target)
            shared = [x["email"] for x in con.execute(
                "SELECT email FROM share WHERE kind=? AND id=? ORDER BY email", (k, t))]
            group, visibility = self._scope_row(con, kind, target)
            roles = self._roles(con, identity.email)
        owner = row["owner"] if row else None
        rights = self._rights(identity, owner=owner, shared=shared, group=group, visibility=visibility, roles=roles)
        return Ownership(kind=kind, id=target, owner=owner, owner_from=f"{k} '{t}'" if (k, t) != (kind, target) else None,
                         created=row["created"] if row else None, shared_with=shared, can_change=rights["change"],
                         can_use=rights["use"], enforced=self.enforced(identity), group_id=group, visibility=visibility,
                         can_view=rights["view"], can_publish=rights["publish"],
                         can_review=rights["publish"] and kind in ("model", "run"))

    def can_view(self, identity: Identity, kind: ResourceKind, target: str) -> bool:
        if not self.enforced(identity) or identity.admin:
            return True
        return self.describe(identity, kind, target).can_view

    def can_review(self, identity: Identity, model_id: str) -> bool:
        """Duyệt checkpoint: người duyệt / quản lý của nhóm sở hữu model (qua run), hoặc admin (spec 010 luật 7)."""
        if not self.enforced(identity):
            return identity.role == "reviewer"  # chế độ dev: công tắc vai trò như trước
        return identity.admin or self.describe(identity, "model", model_id).can_review

    def visible_ids(self, identity: Identity, kind: ResourceKind, ids: list[str]) -> set[str]:
        """Lọc một danh sách id theo quyền xem, đọc DB một lần cho cả danh sách."""
        if not self.enforced(identity) or identity.admin:
            return set(ids)
        return self._filter_ids(identity, kind, ids, team=False)

    def team_ids(self, identity: Identity, kind: ResourceKind, ids: list[str]) -> set[str]:
        """Thứ của chính người gọi hoặc của nhóm người gọi là thành viên (số liệu "của tôi" ở màn đầu).

        Khác quyền xem: thứ public của nhóm khác, thứ chỉ được chia sẻ cho mình và cả quyền admin đều không tính.
        Chế độ dev (không biết ai): giữ hết.
        """
        if not self.enforced(identity):
            return set(ids)
        return self._filter_ids(identity, kind, ids, team=True)

    def _filter_ids(self, identity: Identity, kind: ResourceKind, ids: list[str], *, team: bool) -> set[str]:
        me = (identity.email or "").lower()
        kinds = (kind, "run") if kind == "model" else (kind,)
        with self._connect() as con:
            owners: dict[tuple[str, str], str] = {}
            scopes: dict[tuple[str, str], tuple[str, str]] = {}
            for k in kinds:
                for r in con.execute("SELECT id, owner FROM ownership WHERE kind=?", (k,)):
                    owners[(k, r["id"])] = r["owner"]
                for r in con.execute("SELECT id, group_id, visibility FROM resource_scope WHERE kind=?", (k,)):
                    scopes[(k, r["id"])] = (r["group_id"], r["visibility"])
            shared = {(r["kind"], r["id"]) for r in con.execute("SELECT kind, id FROM share WHERE email=?", (me,))}
            roles = self._roles(con, me)
        out = set()
        for i in ids:
            run = i.split("/", 1)[0] if kind == "model" and "/" in i else None
            key = (kind, i)
            okey = key if key in owners or run is None else ("run", run)
            skey = key if key in scopes or run is None else ("run", run)
            group, visibility = scopes.get(skey, (DEFAULT_GROUP, "group"))
            if team:
                owner = owners.get(okey)
                if (owner is not None and owner.lower() == me) or group in roles:
                    out.add(i)
                continue
            rights = self._rights(identity, owner=owners.get(okey), shared=[me] if okey in shared else [],
                                  group=group, visibility=visibility, roles=roles)
            if rights["view"]:
                out.add(i)
        return out

    def require(self, identity: Identity, op: Op, kind: ResourceKind, target: str) -> None:
        if not self.enforced(identity):
            return
        o = self.describe(identity, kind, target)
        ok = o.can_change if op == "change" else o.can_use
        if not ok:
            verb = "sửa / xóa / hủy" if op == "change" else "chạy job trên"
            msg = (f"Không có quyền {verb} {KIND_LABEL[kind]} '{target}': chủ là {o.owner}"
                   + ("" if op == "change" else "; nhờ chủ chia sẻ cho bạn"))
            trace.add_note(denied=msg, kind=kind, target=target)
            raise AccessDeniedError(msg)
        trace.add_note(kind=kind, target=target)

    def claim(self, identity: Identity, kind: ResourceKind, target: str, request_id: str | None = None) -> None:
        """Ghi chủ cho thứ vừa tạo; đã có chủ thì giữ nguyên. Chế độ dev không ghi (không biết ai)."""
        if not identity.email:
            return
        n = trace.note.get()
        if n is not None:
            n.setdefault("claimed", []).append(f"{kind}:{target}")
        with self._connect() as con:
            con.execute("INSERT INTO ownership (kind, id, owner, created, request_id) VALUES (?,?,?,?,?) "
                        "ON CONFLICT (kind, id) DO NOTHING",
                        (kind, target, identity.email, _now(), request_id or trace.request_id.get()))
            # Thuộc nhóm đầu tiên của người tạo, phạm vi nhóm (spec 010 luật 8). Không thuộc nhóm nào: nhóm mặc định.
            first = con.execute("SELECT group_id FROM group_member WHERE email=? ORDER BY added, group_id LIMIT 1",
                                (identity.email.lower(),)).fetchone()
            con.execute("INSERT INTO resource_scope (kind, id, group_id, visibility, changed, changed_by) "
                        "VALUES (?,?,?,?,?,?) ON CONFLICT (kind, id) DO NOTHING",
                        (kind, target, first["group_id"] if first else DEFAULT_GROUP, "group", _now(), identity.email))

    def share(self, identity: Identity, req: ShareRequest) -> Ownership:
        self.require(identity, "change", req.kind, req.id)
        emails = sorted({_email(e) for e in req.emails if e.strip()})
        with self._connect() as con:
            _, k, t = self._owner_row(con, req.kind, req.id)
            con.execute("DELETE FROM share WHERE kind=? AND id=?", (k, t))
            con.executemany("INSERT INTO share (kind, id, email) VALUES (?,?,?)", [(k, t, e) for e in emails])
        return self.describe(identity, req.kind, req.id)

    def set_owner(self, identity: Identity, req: OwnerRequest) -> Ownership:
        """Chuyển chủ: chủ hiện tại hoặc admin. Nhận chủ thứ chưa có chủ: chỉ admin (không thì ai cũng tự nhận được).
        Nhận cả tên tài khoản mặc định (`admin`, `engineer`, `reviewer`) như thành viên nhóm (spec 010)."""
        owner = _member_name(req.owner)
        if self.enforced(identity):
            o = self.describe(identity, req.kind, req.id)
            if not (identity.admin or (o.owner is not None and o.owner == identity.email)):
                raise AccessDeniedError("Chỉ chủ hiện tại hoặc admin đổi được chủ; thứ chưa có chủ thì chỉ admin nhận")
        with self._connect() as con:
            _, k, t = self._owner_row(con, req.kind, req.id)
            con.execute("INSERT INTO ownership (kind, id, owner, created) VALUES (?,?,?,?) "
                        "ON CONFLICT(kind, id) DO UPDATE SET owner=excluded.owner", (k, t, owner, _now()))
        return self.describe(identity, req.kind, req.id)

    # ------------------------------------------------------------------------------------------ phạm vi, nhóm (spec 010)
    def set_scope(self, identity: Identity, req: ScopeRequest) -> Ownership:
        o = self.describe(identity, req.kind, req.id)
        if self.enforced(identity) and not identity.admin:
            if not o.can_view:
                raise AccessDeniedError(f"Không thấy {KIND_LABEL[req.kind]} '{req.id}'")
            if "public" in (req.visibility, o.visibility) and req.visibility != o.visibility and not o.can_publish:
                raise AccessDeniedError("Chỉ người duyệt hoặc quản lý của nhóm (hoặc admin) đặt / bỏ public được")
            if req.visibility != "public" and o.visibility != "public" and not o.can_change:
                raise AccessDeniedError("Chỉ chủ hoặc quản lý của nhóm đổi được phạm vi")
            if req.group_id and req.group_id != o.group_id:
                with self._connect() as con:
                    roles = self._roles(con, identity.email)
                if not o.can_change or req.group_id not in roles:
                    raise AccessDeniedError("Chỉ chuyển sang nhóm mà bạn thuộc, với thứ bạn sửa được")
        group = req.group_id or o.group_id
        with self._connect() as con:
            if not con.execute("SELECT 1 FROM user_group WHERE id=?", (group,)).fetchone() and group != DEFAULT_GROUP:
                raise StudioInvalidError(f"không có nhóm '{group}'")
            con.execute("INSERT INTO resource_scope (kind, id, group_id, visibility, changed, changed_by) VALUES (?,?,?,?,?,?) "
                        "ON CONFLICT (kind, id) DO UPDATE SET group_id=excluded.group_id, visibility=excluded.visibility, "
                        "changed=excluded.changed, changed_by=excluded.changed_by",
                        (req.kind, req.id, group, req.visibility, _now(), actor_of(identity)))
        return self.describe(identity, req.kind, req.id)

    def ensure_defaults(self, *, members: dict[str, GroupRole]) -> None:
        """Nhóm mặc định `lab` luôn có; thêm các thành viên mặc định nếu chưa có (không đổi quyền người đã có)."""
        with self._connect() as con:
            con.execute("INSERT INTO user_group (id, name, created) VALUES (?,?,?) ON CONFLICT (id) DO NOTHING",
                        (DEFAULT_GROUP, "Lab", _now()))
            con.executemany("INSERT INTO group_member (group_id, email, role, added) VALUES (?,?,?,?) "
                            "ON CONFLICT (group_id, email) DO NOTHING",
                            [(DEFAULT_GROUP, _member_name(e), r, _now()) for e, r in members.items() if e.strip()])

    def join_public(self, email: str, group_id: str, name: str = "Người dùng phổ thông") -> None:
        """Tài khoản tự đăng ký vào nhóm public (ADR-027): làm được việc trong hạn mức thay vì là khách chỉ xem."""
        with self._connect() as con:
            con.execute("INSERT INTO user_group (id, name, created) VALUES (?,?,?) ON CONFLICT (id) DO NOTHING",
                        (group_id, name, _now()))
            con.execute("INSERT INTO group_member (group_id, email, role, added) VALUES (?,?,?,?) "
                        "ON CONFLICT (group_id, email) DO NOTHING", (group_id, _member_name(email), "member", _now()))

    def public_only(self, email: str | None, group_id: str) -> bool:
        """Chỉ thuộc nhóm public (không nhóm lab nào): tài khoản bị áp hạn mức. Admin không tính (identity.admin kiểm ở ngoài)."""
        if not email or not group_id:
            return False
        with self._connect() as con:
            groups = {r["group_id"] for r in con.execute("SELECT group_id FROM group_member WHERE email=?",
                                                         (email.lower(),)).fetchall()}
        return groups == {group_id}

    def my_groups(self, identity: Identity) -> list[MyGroup]:
        if not identity.email:
            return []
        with self._connect() as con:
            rows = con.execute("SELECT g.id, g.name, m.role FROM group_member m JOIN user_group g ON g.id = m.group_id "
                               "WHERE m.email=? ORDER BY m.added, g.id", (identity.email.lower(),)).fetchall()
        return [MyGroup(id=r["id"], name=r["name"], role=r["role"]) for r in rows]

    def is_guest(self, identity: Identity) -> bool:
        """Đã đăng nhập mà không thuộc nhóm nào (và không phải admin): chỉ xem dữ liệu public (spec 010)."""
        return self.enforced(identity) and not identity.admin and not self.my_groups(identity)

    def _group(self, con, group_id: str, me: str | None) -> Group:
        g = con.execute("SELECT * FROM user_group WHERE id=?", (group_id,)).fetchone()
        if g is None:
            raise StudioInvalidError(f"không có nhóm '{group_id}'")
        members = [GroupMember(email=r["email"], role=r["role"], added=r["added"]) for r in con.execute(
            "SELECT email, role, added FROM group_member WHERE group_id=? ORDER BY added, email", (group_id,))]
        mine = next((m.role for m in members if me and m.email == me.lower()), None)
        return Group(id=g["id"], name=g["name"], created=g["created"], members=members, my_role=mine)

    def _require_manager(self, con, identity: Identity, group_id: str) -> None:
        if not self.enforced(identity) or identity.admin:
            return
        if self._roles(con, identity.email).get(group_id) != "manager":
            raise AccessDeniedError("Chỉ quản lý của nhóm hoặc admin thêm / bớt thành viên được")

    def _require_admin(self, identity: Identity) -> None:
        if self.enforced(identity) and not identity.admin:
            raise AccessDeniedError("Chỉ admin tạo, đổi tên, xóa nhóm được")

    def list_groups(self, identity: Identity) -> list[Group]:
        with self._connect() as con:
            if not self.enforced(identity) or identity.admin:
                ids = [r["id"] for r in con.execute("SELECT id FROM user_group ORDER BY id")]
            else:
                ids = sorted(self._roles(con, identity.email))
            return [self._group(con, i, identity.email) for i in ids]

    def create_group(self, identity: Identity, req: GroupCreate) -> Group:
        self._require_admin(identity)
        with self._connect() as con:
            if con.execute("SELECT 1 FROM user_group WHERE id=?", (req.id,)).fetchone():
                raise StudioInvalidError(f"đã có nhóm '{req.id}'")
            con.execute("INSERT INTO user_group (id, name, created) VALUES (?,?,?)", (req.id, req.name.strip(), _now()))
            return self._group(con, req.id, identity.email)

    def rename_group(self, identity: Identity, group_id: str, req: GroupRename) -> Group:
        self._require_admin(identity)
        with self._connect() as con:
            self._group(con, group_id, identity.email)
            con.execute("UPDATE user_group SET name=? WHERE id=?", (req.name.strip(), group_id))
            return self._group(con, group_id, identity.email)

    def delete_group(self, identity: Identity, group_id: str) -> None:
        self._require_admin(identity)
        if group_id == DEFAULT_GROUP:
            raise StudioInvalidError("không xóa được nhóm mặc định")
        with self._connect() as con:
            self._group(con, group_id, identity.email)
            if con.execute("SELECT 1 FROM resource_scope WHERE group_id=? LIMIT 1", (group_id,)).fetchone():
                raise StudioInvalidError("nhóm còn sở hữu dữ liệu: chuyển dữ liệu sang nhóm khác trước")
            con.execute("DELETE FROM group_member WHERE group_id=?", (group_id,))
            con.execute("DELETE FROM user_group WHERE id=?", (group_id,))

    def set_member(self, identity: Identity, group_id: str, req: MemberRequest) -> Group:
        email = _member_name(req.email)
        with self._connect() as con:
            self._group(con, group_id, identity.email)
            self._require_manager(con, identity, group_id)
            con.execute("INSERT INTO group_member (group_id, email, role, added) VALUES (?,?,?,?) "
                        "ON CONFLICT (group_id, email) DO UPDATE SET role=excluded.role",
                        (group_id, email, req.role, _now()))
            return self._group(con, group_id, identity.email)

    def remove_member(self, identity: Identity, group_id: str, email: str) -> Group:
        email = _member_name(email)
        with self._connect() as con:
            group = self._group(con, group_id, identity.email)
            self._require_manager(con, identity, group_id)
            managers = [m.email for m in group.members if m.role == "manager"]
            if managers == [email] and not identity.admin and self.enforced(identity):
                raise StudioInvalidError("nhóm phải còn ít nhất một quản lý")
            con.execute("DELETE FROM group_member WHERE group_id=? AND email=?", (group_id, email))
            return self._group(con, group_id, identity.email)

    # ------------------------------------------------------------------------------------------ màn đầu
    def owned_ids(self, identity: Identity, kind: ResourceKind) -> set[str]:
        """Id những thứ loại `kind` có chủ là người gọi (việc "của tôi" ở màn đầu)."""
        if not identity.email:
            return set()
        with self._connect() as con:
            return {r["id"] for r in con.execute("SELECT id FROM ownership WHERE kind=? AND owner=?",
                                                 (kind, identity.email))}

    def inbox_states(self, identity: Identity) -> dict[str, str]:
        with self._connect() as con:
            return {r["item"]: r["state"] for r in con.execute(
                "SELECT item, state FROM inbox_state WHERE email=?", (actor_of(identity).lower(),))}

    def set_inbox_state(self, identity: Identity, item: str, state: str) -> None:
        """Đã xem / bỏ qua một việc ở màn đầu; bỏ qua thắng đã xem (không quay về "đã xem")."""
        with self._connect() as con:
            con.execute("INSERT INTO inbox_state (email, item, state, at) VALUES (?,?,?,?) "
                        "ON CONFLICT (email, item) DO UPDATE SET state=excluded.state, at=excluded.at "
                        "WHERE inbox_state.state <> 'dismissed'",
                        (actor_of(identity).lower(), item, state, _now()))

    # ------------------------------------------------------------------------------------------ nhật ký
    def note(self, **kv: Any) -> None:
        """Route ghi thêm đối tượng / chi tiết vào dòng nhật ký của request (vd. model_id nằm trong body)."""
        trace.add_note(**kv)

    def record(self, *, actor: str, action: str, outcome: str, role: str | None = None, request_id: str | None = None,
               method: str | None = None, path: str | None = None, kind: str | None = None, target: str | None = None,
               status_code: int | None = None, duration_ms: int | None = None, detail: dict[str, Any] | None = None) -> None:
        row = (_now(), request_id, actor, role, action, method, path, kind, target, outcome, status_code, duration_ms,
               json.dumps(detail, ensure_ascii=False, default=str) if detail else None)
        if self._audit_writer is not None:
            self._audit_writer.submit(self._write_audit, row)
        else:
            self._write_audit(row)
        log.info("%s %s %s %s:%s %s %s", request_id, actor, action, kind, target, outcome, status_code)

    def _write_audit(self, row: tuple) -> None:
        try:
            with self._connect() as con:
                con.execute("INSERT INTO audit (at, request_id, actor, role, action, method, path, kind, target, outcome, "
                            "status_code, duration_ms, detail) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", row)
        except Exception as exc:  # nhật ký hỏng không được làm hỏng thao tác; vẫn còn dòng log máy chủ
            log.error("không ghi được nhật ký: %s", exc)

    def flush(self) -> None:
        """Chờ các dòng nhật ký đang xếp hàng ghi xong (đóng app, test)."""
        if self._audit_writer is not None:
            self._audit_writer.submit(lambda: None).result()

    def job_event(self, job: dict[str, Any], event: str, detail: dict[str, Any] | None = None) -> None:
        """Bước đời của job (worker gọi), cùng mã request với cú bấm đã tạo job."""
        trace = (job.get("trace") or {}) if isinstance(job.get("trace"), dict) else {}
        self.record(actor="system", action=f"job.{event}", outcome="ok" if event != "failed" else "error",
                    request_id=trace.get("request_id"), kind="job", target=str(job.get("id")),
                    detail={"type": job.get("type"), "name": job.get("name"), "by": trace.get("actor"), **(detail or {})})

    def summary(self, kind: ResourceKind) -> list[ResourceInfo]:
        """Chủ + lần ghi thành công gần nhất (POST / PUT / PATCH / DELETE trong nhật ký) của mọi thứ loại `kind`."""
        with self._connect() as con:
            owners = {r["id"]: r for r in con.execute("SELECT id, owner, created FROM ownership WHERE kind=?", (kind,))}
            changes = {r["target"]: r["at"] for r in con.execute(
                "SELECT target, MAX(at) at FROM audit WHERE kind=? AND outcome='ok' AND target IS NOT NULL "
                "AND method IN ('POST','PUT','PATCH','DELETE') GROUP BY target", (kind,))}
        out = []
        for rid in sorted(set(owners) | set(changes)):
            o = owners.get(rid)
            out.append(ResourceInfo(kind=kind, id=rid, owner=o["owner"] if o else None,
                                    created=o["created"] if o else None, last_change=changes.get(rid)))
        return out

    def list_audit(self, identity: Identity, *, actor: str | None = None, kind: str | None = None,
                   target: str | None = None, request_id: str | None = None, limit: int = 200) -> list[AuditEvent]:
        """Reviewer / admin / chế độ dev thấy hết; kỹ sư đã đăng nhập thấy request của mình và các bước job của mình."""
        sql, args = "SELECT * FROM audit WHERE 1=1", []
        for col, val in (("actor", actor), ("kind", kind), ("target", target), ("request_id", request_id)):
            if val:
                sql += f" AND {col}=?"
                args.append(val)
        if self.enforced(identity) and not identity.admin and identity.role != "reviewer":
            sql += " AND (actor=? OR request_id IN (SELECT request_id FROM audit WHERE actor=? AND request_id IS NOT NULL))"
            args += [identity.email, identity.email]
        sql += " ORDER BY id DESC LIMIT ?"
        args.append(max(1, min(limit, 1000)))
        with self._connect() as con:
            out = []
            for r in con.execute(sql, args):
                d = dict(r)
                d["detail"] = json.loads(d["detail"]) if d["detail"] else None
                out.append(AuditEvent.model_validate(d))
        return out
