"""Chụp và khôi phục trạng thái demo, để thao tác tuỳ ý (duyệt, từ chối, huấn luyện lại…) rồi quay về như cũ.

Trạng thái demo nằm ở ba chỗ, cả ba được chụp và khôi phục cùng lúc:
- Neon nhánh `demo`: quyết định duyệt, file kết quả đồng bộ, hf_import… Bản gốc là nhánh `demo-base` (không compute).
  Khôi phục bằng `neon branches restore demo demo-base`: nhánh demo giữ nguyên endpoint nên `.env` không đổi.
- SQLite cục bộ trong STUDIO_HOME: `studio.db` (job, chỉ mục), `review.db`, `access.db`. Chép bằng backup API của
  SQLite nên backend đang chạy vẫn đọc được.
- Thư mục cục bộ `studio/` (file kết quả) và `design/` (robot): rsync --delete.
Bỏ một trong ba thì phần cục bộ cũ sẽ đồng bộ ngược lên Neon, hoặc ngược lại.

Chạy (`.env` trỏ vào nhánh demo, NEON_BRANCH=demo):
    set -a; . ./.env; set +a
    .venv/bin/python scripts/demo_reset.py snapshot          # chụp bản gốc (đã có thì cần --force)
    .venv/bin/python scripts/demo_reset.py reset             # quay về bản gốc
    .venv/bin/python scripts/demo_reset.py status

Chỉ đụng nhánh tên `demo` và `demo-base`; không bao giờ đụng production.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET, BASE = "demo", "demo-base"
DBS = ("studio.db", "review.db", "access.db")
DIRS = ("studio", "design")


def _home() -> Path:
    home = Path(os.environ.get("STUDIO_HOME") or "./data")
    return (ROOT / home).resolve() if not home.is_absolute() else home


def _snap_dir() -> Path:
    return _home() / ".demo-base"


def _guard() -> None:
    if os.environ.get("NEON_BRANCH") != TARGET:
        sys.exit(f"NEON_BRANCH phải là '{TARGET}' (nạp .env của nhánh demo trước): từ chối để không đụng production")


def _neon(*args: str, capture: bool = False, check: bool = True) -> str:
    """Gọi neon CLI; stdout không in ra vì có thể chứa mật khẩu. check=False: lỗi thì trả về "ERR:<stderr>"."""
    project = json.loads((ROOT / ".neon").read_text())["projectId"]
    out = subprocess.run(["neon", *args, "--project-id", project, "-o", "json"], cwd=ROOT, text=True,
                         capture_output=True)
    if out.returncode:
        if not check:
            return "ERR:" + out.stderr.strip()
        sys.exit(f"neon {' '.join(args)} lỗi: {out.stderr.strip()[:300]}")
    return out.stdout if capture else ""


def _stamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def _branches() -> dict[str, dict]:
    data = json.loads(_neon("branches", "list", capture=True))
    items = data if isinstance(data, list) else data.get("branches", [])
    return {b["name"]: b for b in items}


def _sqlite_copy(src: Path, dst: Path) -> None:
    """Chép nhất quán kể cả khi backend đang ghi (backup API giữ khoá đúng cách)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(src) as a, sqlite3.connect(dst) as b:
        a.backup(b)


def _rsync(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    subprocess.run(["rsync", "-a", "--delete", f"{src}/", f"{dst}/"], check=True)


def snapshot(force: bool) -> None:
    home, snap = _home(), _snap_dir()
    have = _branches()
    if BASE in have or snap.exists():
        if not force:
            sys.exit(f"Đã có bản gốc ({BASE}). Chụp đè bằng --force")
        if BASE in have and _neon("branches", "delete", BASE, check=False).startswith("ERR:"):
            # demo đã là con của bản gốc cũ nên không xoá được: đổi tên để nhường tên cho bản mới
            _neon("branches", "rename", BASE, f"{BASE}-old-{_stamp()}")
        shutil.rmtree(snap, ignore_errors=True)
    _neon("branches", "create", "--name", BASE, "--parent", TARGET, "--no-compute")
    for name in DBS:
        if (home / name).is_file():
            _sqlite_copy(home / name, snap / name)
    for name in DIRS:
        if (home / name).is_dir():
            _rsync(home / name, snap / name)
    (snap / "taken_at.txt").write_text(datetime.now().isoformat(timespec="seconds"))
    print(f"Đã chụp bản gốc: Neon {BASE} + {snap}")


def reset() -> None:
    home, snap = _home(), _snap_dir()
    have = _branches()
    if BASE not in have or not snap.is_dir():
        sys.exit("Chưa có bản gốc: chạy `snapshot` trước")
    if have[TARGET].get("parent_id") == have[BASE]["id"]:
        _neon("branches", "restore", TARGET, "^parent")  # đường thường: demo là con của bản gốc
    else:
        # lần đầu sau snapshot: bản gốc là con của demo, Neon buộc giữ trạng thái cũ dưới tên khác; sau lần này demo
        # thành con của bản gốc và các lần sau đi đường thường
        _neon("branches", "restore", TARGET, BASE, "--preserve-under-name", f"{TARGET}-before-reset-{_stamp()}")
    for name in DBS:
        if (snap / name).is_file():
            _sqlite_copy(snap / name, home / name)
    for name in DIRS:
        if (snap / name).is_dir():
            _rsync(snap / name, home / name)
    print(f"Đã quay về bản gốc chụp lúc {(snap / 'taken_at.txt').read_text()}")
    _reindex()


def _reindex() -> None:
    """Báo backend đang chạy đọc lại chỉ mục; backend không chạy thì thôi."""
    api = os.environ.get("DEMO_API", "http://localhost:8000")
    url = api + "/api/reindex"
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor())
    try:
        login = json.dumps({"username": os.environ.get("DEMO_USER", "admin"),
                            "password": os.environ.get("DEMO_PASSWORD", "admin")}).encode()
        opener.open(urllib.request.Request(api + "/api/auth/login", data=login, method="POST",
                                           headers={"Content-Type": "application/json"}), timeout=15).read()
        opener.open(urllib.request.Request(url, method="POST"), timeout=120).read()
        print("Backend đã đọc lại chỉ mục")
    except Exception as e:  # noqa: BLE001
        print(f"Không gọi được {url} ({e.__class__.__name__}): khởi động lại backend để chắc dữ liệu mới")


def status() -> None:
    snap = _snap_dir()
    have = BASE in _branches()
    taken = (snap / "taken_at.txt").read_text() if (snap / "taken_at.txt").is_file() else None
    print(f"Neon {BASE}: {'có' if have else 'chưa có'} · bản cục bộ: {taken or 'chưa có'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("snapshot", "reset", "status"))
    ap.add_argument("--force", action="store_true", help="snapshot: chụp đè bản gốc đã có")
    a = ap.parse_args()
    _guard()
    {"snapshot": lambda: snapshot(a.force), "reset": reset, "status": status}[a.action]()


if __name__ == "__main__":
    main()
