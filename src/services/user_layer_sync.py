"""Đồng bộ phần người dùng tự nhập trong `studio.db` qua Neon (bảng `studio_user_row`).

Vì sao tồn tại: các bảng chỉ mục (robot, model, dataset, …) dựng lại được từ file trên đĩa, còn những gì người dùng
nhập trên web thì chỉ nằm trong `studio.db` của một máy: sửa / ẩn robot và model (`robot_user`, `model_user`), phân
công dataset / model cho robot (`assignment`) và lịch sử phân công (`assignment_history`). Mất ổ đĩa là mất chúng.
Các trang đọc những bảng này bằng JOIN với bảng chỉ mục trong cùng file SQLite, nên chỗ đọc giữ nguyên: mỗi lượt,
từng dòng được đối chiếu với bản trên Neon và với bản hai bên đã thống nhất ở lượt trước (lưu ở `STATE_FILE`):
- chỉ máy này đổi → đẩy lên; chỉ Neon đổi → ghi về SQLite; cả hai cùng đổi → dòng có cột thời gian mới hơn thắng;
- máy này xoá dòng đã thống nhất → ghi dấu xoá lên Neon; Neon có dấu xoá mà máy này chưa sửa dòng đó → xoá ở đây;
- Neon thiếu hẳn một dòng (bảng bị xoá trắng, máy mới) thì không suy ra là xoá: dòng của máy này được đẩy lại.
Không đồng bộ `device` (token và địa chỉ Jetson trong mạng LAN của từng nơi) và `job` (nhật ký; số liệu của job đã
nằm trong file kết quả, đi qua `result_sync.py`).
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.services.result_sync import _ProcessLock
from src.services.sql_backend import SqlBackend
from src.services.studio_db import StudioPaths, rows

log = logging.getLogger(__name__)

# bảng → (cột khoá, cột thời gian dùng khi hai bên cùng sửa). `assignment_history.id` tự tăng riêng ở từng máy nên
# không đồng bộ: khoá là nội dung của lần phân công.
TABLES: dict[str, tuple[tuple[str, ...], str]] = {
    "robot_user": (("id",), "updated"),
    "model_user": (("id",), "updated"),
    "assignment": (("robot_id", "slot"), "updated"),
    "assignment_history": (("robot_id", "slot", "at", "ref_id"), "at"),
}
REINDEX_TABLES = {"robot_user", "model_user"}  # bảng chỉ mục robot / model dựng từ hai bảng này
STATE_FILE = ".user_layer_sync.json"
LOCK_FILE = ".user_layer_sync.lock"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS studio_user_row (
  tbl TEXT NOT NULL, key TEXT NOT NULL, data TEXT, sha256 TEXT, deleted INTEGER NOT NULL DEFAULT 0,
  origin TEXT, synced_at TEXT NOT NULL, PRIMARY KEY (tbl, key)
);
"""


def _row_key(tbl: str, row: dict[str, Any]) -> str:
    return json.dumps([row.get(c) for c in TABLES[tbl][0]], ensure_ascii=False)


def _row_data(tbl: str, row: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in row.items() if not (tbl == "assignment_history" and k == "id")}


def _sha(data: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(data, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


@dataclass
class UserSyncReport:
    pushed: list[str] = field(default_factory=list)
    applied: list[str] = field(default_factory=list)
    deleted_here: list[str] = field(default_factory=list)
    skipped: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {"pushed": self.pushed, "applied": self.applied, "deleted_here": self.deleted_here,
                "skipped": self.skipped}


class UserLayerSync:
    def __init__(self, paths: StudioPaths, *, db_path: Path | None = None, database_url: str | None = None,
                 database_url_unpooled: str | None = None, on_applied: Callable[[], Any] | None = None,
                 origin: str | None = None):
        import socket

        self.paths = paths
        self._db = SqlBackend(db_path, sqlite_schema=_SCHEMA, postgres_schema=_SCHEMA, database_url=database_url,
                              database_url_unpooled=database_url_unpooled)
        self.on_applied = on_applied
        self.origin = origin or socket.gethostname()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._kick = threading.Event()
        self._thread: threading.Thread | None = None

    # ------------------------------------------------------------------ trạng thái đã thống nhất
    def _state_path(self) -> Path:
        return self.paths.require_root() / STATE_FILE

    def _load_state(self) -> dict[str, dict[str, str]]:
        try:
            data = json.loads(self._state_path().read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def _save_state(self, state: dict[str, dict[str, str]]) -> None:
        p = self._state_path()
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(p)

    # ------------------------------------------------------------------ một lượt
    def sync(self) -> UserSyncReport:
        if not self.paths.has_db() or self.paths.data_root is None:
            return UserSyncReport(skipped="chưa có studio.db hoặc data root")
        with self._lock, _ProcessLock(self.paths.require_root() / LOCK_FILE) as held:
            if not held:
                return UserSyncReport(skipped="một tiến trình khác đang đồng bộ")
            return self._sync()

    def _sync(self) -> UserSyncReport:
        rep = UserSyncReport()
        with self._db.session() as con:
            remote_rows = con.execute("SELECT tbl, key, data, sha256, deleted FROM studio_user_row").fetchall()
        remote: dict[str, dict[str, dict[str, Any]]] = {t: {} for t in TABLES}
        for r in remote_rows:
            if r["tbl"] in remote:
                remote[r["tbl"]][r["key"]] = dict(r)
        with self.paths.session() as con:
            local = {t: {_row_key(t, d): d for d in (_row_data(t, x) for x in rows(con, f"SELECT * FROM {t}"))}
                     for t in TABLES}
        state = self._load_state()
        push: list[tuple[str, str, dict[str, Any] | None]] = []  # (bảng, khoá, dòng | None = dấu xoá)
        write: list[tuple[str, str, dict[str, Any] | None]] = []  # ghi vào SQLite máy này
        for tbl, (_, time_col) in TABLES.items():
            base_t = state.setdefault(tbl, {})
            for key in sorted(set(local[tbl]) | set(remote[tbl]) | set(base_t)):
                mine = local[tbl].get(key)
                l_sha = _sha(mine) if mine is not None else None
                r = remote[tbl].get(key)
                r_sha = None if r is None or r["deleted"] else r["sha256"]
                base = base_t.get(key)
                if r is None:  # Neon chưa từng có dòng này: đẩy bản ở đây (không suy ra là xoá)
                    if mine is not None:
                        push.append((tbl, key, mine))
                        base_t[key] = l_sha
                    else:
                        base_t.pop(key, None)
                elif l_sha == r_sha:
                    if l_sha is None:
                        base_t.pop(key, None)
                    else:
                        base_t[key] = l_sha
                elif r_sha is None:  # Neon có dấu xoá
                    if mine is None:
                        base_t.pop(key, None)
                    elif l_sha == base:
                        write.append((tbl, key, None))
                        base_t.pop(key, None)
                    else:  # máy này sửa dòng sau lần thống nhất: giữ và đẩy lại
                        push.append((tbl, key, mine))
                        base_t[key] = l_sha
                elif mine is None:
                    if base is not None and base == r_sha:  # máy này đã xoá dòng hai bên từng thống nhất
                        push.append((tbl, key, None))
                        base_t.pop(key, None)
                    else:
                        write.append((tbl, key, json.loads(r["data"])))
                        base_t[key] = r_sha
                elif base == l_sha:  # chỉ Neon đổi
                    write.append((tbl, key, json.loads(r["data"])))
                    base_t[key] = r_sha
                elif base == r_sha:  # chỉ máy này đổi
                    push.append((tbl, key, mine))
                    base_t[key] = l_sha
                else:  # cả hai cùng đổi: cột thời gian mới hơn thắng, bằng nhau thì lấy bản trên Neon
                    theirs = json.loads(r["data"])
                    if str(mine.get(time_col) or "") > str(theirs.get(time_col) or ""):
                        push.append((tbl, key, mine))
                        base_t[key] = l_sha
                    else:
                        write.append((tbl, key, theirs))
                        base_t[key] = r_sha
        if push:
            stamp = datetime.now(UTC).isoformat(timespec="seconds")
            with self._db.session() as con:
                for tbl, key, data in push:
                    con.execute(
                        "INSERT INTO studio_user_row (tbl, key, data, sha256, deleted, origin, synced_at)"
                        " VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT (tbl, key) DO UPDATE SET data=excluded.data,"
                        " sha256=excluded.sha256, deleted=excluded.deleted, origin=excluded.origin,"
                        " synced_at=excluded.synced_at",
                        (tbl, key, None if data is None else json.dumps(data, ensure_ascii=False),
                         None if data is None else _sha(data), 1 if data is None else 0, self.origin, stamp))
                    rep.pushed.append(f"{tbl} {key}")
        if write:
            with self.paths.session() as con:
                known = {t: {c["name"] for c in rows(con, f"PRAGMA table_info({t})")} for t in TABLES}
                for tbl, key, data in write:
                    cols = TABLES[tbl][0]
                    where = " AND ".join(f"{c} IS ?" for c in cols)
                    con.execute(f"DELETE FROM {tbl} WHERE {where}", tuple(json.loads(key)))
                    if data is None:
                        rep.deleted_here.append(f"{tbl} {key}")
                        continue
                    names = [n for n in data if n in known[tbl] and not (tbl == "assignment_history" and n == "id")]
                    con.execute(f"INSERT INTO {tbl} ({', '.join(names)}) VALUES ({', '.join('?' * len(names))})",
                                tuple(data[n] for n in names))
                    rep.applied.append(f"{tbl} {key}")
        self._save_state(state)
        if write and self.on_applied and any(t in REINDEX_TABLES for t, _, _ in write):
            try:
                self.on_applied()
            except Exception as exc:  # dữ liệu đã nằm trong DB, lần lập chỉ mục sau sẽ áp
                log.warning("user layer sync: không lập chỉ mục lại được: %s", exc)
        return rep

    # ------------------------------------------------------------------ chạy nền
    def kick(self) -> None:
        """Gọi sau mỗi lần người dùng sửa: đồng bộ ngay ở luồng nền, không chờ hết chu kỳ."""
        self._kick.set()

    def start(self, interval_seconds: float) -> None:
        if self._thread is not None or interval_seconds <= 0:
            return

        def loop() -> None:
            while not self._stop.is_set():
                self._kick.clear()
                try:
                    rep = self.sync()
                    if rep.pushed or rep.applied or rep.deleted_here:
                        log.info("user layer sync: đẩy %d, ghi về %d, xoá %d dòng", len(rep.pushed),
                                 len(rep.applied), len(rep.deleted_here))
                except Exception as exc:  # Neon tạm không tới được: thử lại ở vòng sau
                    log.warning("user layer sync lỗi: %s", exc)
                self._kick.wait(interval_seconds)

        self._thread = threading.Thread(target=loop, name="user-layer-sync", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._kick.set()


def main(argv: list[str] | None = None) -> int:
    """`python -m src.services.user_layer_sync`: chạy một lượt bằng cấu hình trong `.env`."""
    import argparse

    from src.config import get_settings

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--studio-db", help="studio.db cần đồng bộ (mặc định STUDIO_DB_PATH của .env)")
    ap.add_argument("--data-root", help="thư mục dữ liệu, nơi lưu trạng thái đồng bộ (mặc định của .env)")
    a = ap.parse_args(argv)
    s = get_settings()
    paths = StudioPaths.from_settings(s)
    if a.studio_db or a.data_root:
        paths = StudioPaths(db=Path(a.studio_db) if a.studio_db else paths.db,
                            data_root=Path(a.data_root) if a.data_root else paths.data_root)
    if not s.database_url:
        print("Cần DATABASE_URL")
        return 2
    rep = UserLayerSync(paths, database_url=s.database_url, database_url_unpooled=s.database_url_unpooled).sync()
    print(json.dumps(rep.as_dict(), ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
