"""Gán chủ và phạm vi xem cho dữ liệu có sẵn (spec 010, ADR-022). Chạy một lần sau khi triển khai nhóm.

    python scripts/assign_default_scopes.py            # liệt kê thứ sẽ đổi, không ghi
    python scripts/assign_default_scopes.py --apply    # ghi

Luật:
- Robot `so101`, `franka_fr3` (đổi bằng `--robots`); tác vụ của các robot đó; dataset của các robot hoặc tác vụ đó:
  chủ `admin`, phạm vi `public`, để khách đã đăng nhập có cái để xem.
- Mọi thứ khác chưa có phạm vi: không ghi gì, theo luật 3 của spec 010 chúng thuộc nhóm mặc định `lab`.
- Không đổi chủ của thứ đã có chủ khác `admin` (chỉ báo ra để người chạy quyết định).

Đọc chỉ mục từ `STUDIO_DB_PATH` / `STUDIO_HOME`, ghi quyền vào nơi lưu của server (Neon khi có `DATABASE_URL`, không thì
`access.db`).
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.access import OwnerRequest, ScopeRequest  # noqa: E402
from src.models.auth import Identity  # noqa: E402

DEFAULT_ROBOTS = ("so101", "franka_fr3")


@dataclass
class Change:
    kind: str
    id: str
    note: str


def plan(reader, robots: tuple[str, ...]) -> list[tuple[str, str]]:
    """(kind, id) sẽ thành của admin và public: robot, tác vụ của robot, dataset của robot hoặc tác vụ."""
    known = {r.id for r in reader.list_robots(include_hidden=True)}
    picked = [r for r in robots if r in known]
    tasks = [t.id for t in reader.list_tasks() if t.robot_id in picked]
    datasets = [d.id for d in reader.list_datasets(include_old=True)
                if d.robot_id in picked or (d.task_id is not None and d.task_id in tasks)]
    return [("robot", r) for r in picked] + [("task", t) for t in tasks] + [("dataset", d) for d in datasets]


def apply_plan(guard, targets: list[tuple[str, str]], *, admin: str, apply: bool) -> list[Change]:
    who = Identity(mode="otp", email=admin, role="reviewer", admin=True)
    out: list[Change] = []
    for kind, rid in targets:
        o = guard.describe(who, kind, rid)
        if o.owner not in (None, admin):
            out.append(Change(kind, rid, f"giữ nguyên: đã có chủ {o.owner}"))
            continue
        if o.owner == admin and o.visibility == "public":
            out.append(Change(kind, rid, "đã đúng"))
            continue
        if apply:
            guard.set_owner(who, OwnerRequest(kind=kind, id=rid, owner=admin))
            guard.set_scope(who, ScopeRequest(kind=kind, id=rid, visibility="public"))
        out.append(Change(kind, rid, "chủ admin, public" + ("" if apply else " (chưa ghi)")))
    return out


def main(argv: list[str] | None = None) -> int:
    from src.config import get_settings  # noqa: PLC0415
    from src.services.access_service import AccessService  # noqa: PLC0415
    from src.services.studio_db import StudioPaths  # noqa: PLC0415
    from src.services.studio_repository import SqliteStudioRepository  # noqa: PLC0415

    s = get_settings()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--robots", default=",".join(DEFAULT_ROBOTS), help="mã robot để public, cách nhau bởi dấu phẩy")
    p.add_argument("--admin", default=s.auth_admin_username, help="chủ mới (mặc định tài khoản admin)")
    p.add_argument("--apply", action="store_true", help="ghi thật; không có cờ này thì chỉ liệt kê")
    a = p.parse_args(argv)
    explicit = bool((s.access_db_path or "").strip())
    guard = AccessService(s.resolved_access_db_path() if explicit or not s.database_url else None,
                          database_url=s.database_url, database_url_unpooled=s.database_url_unpooled)
    reader = SqliteStudioRepository(StudioPaths.from_settings(s))
    changes = apply_plan(guard, plan(reader, tuple(r.strip() for r in a.robots.split(",") if r.strip())),
                         admin=a.admin, apply=a.apply)
    for c in changes:
        print(f"{c.kind:<8} {c.id:<40} {c.note}")
    if not changes:
        print("Không thấy robot nào trong danh sách ở chỉ mục.")
    if not a.apply:
        print("Chưa ghi gì. Chạy lại với --apply để ghi.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
