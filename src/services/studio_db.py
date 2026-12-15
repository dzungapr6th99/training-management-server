"""Kết nối DB riêng và đường dẫn dữ liệu của Training app (ADR-012, spec 001).

Vì sao tồn tại: backend cũ (`apps/Training-Management-Server/backend/app/config.py`)
suy mọi đường dẫn từ vị trí code. Backend mới đọc chúng từ cấu hình
(`STUDIO_DB_PATH`, `STUDIO_DATA_ROOT`, `STUDIO_ASSETS_ROOT`, `STUDIO_TRAIN_PYTHON`)
và kiểm lúc dùng chứ không lúc import, để app và test vẫn chạy khi chưa điền.

Quy tắc (spec FR-010, FR-015, FR-016):
- Không fallback về đường dẫn / DB của backend cũ.
- Không tạo DB, không tạo bảng lúc khởi động. `SCHEMA` chỉ để test dựng DB mẫu.
- Endpoint đọc mở `mode=ro`; reindex / quản lý / job mở `mode=rw` (không tạo file).
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.config import Settings
from src.models.training import StudioUnavailableError

REPO_ROOT = Path(__file__).resolve().parents[2]
# DB mặc định của backend cũ; app mới từ chối dùng nó. Chỉ chặn được đường dẫn này: DB mà tiến trình backend cũ
# dùng qua `STUDIO_DB` của riêng nó thì app mới không biết (spec edge case).
OLD_DEFAULT_DB = REPO_ROOT / "apps" / "Training-Management-Server" / "backend" / "data" / "studio.db"

# Câu hướng dẫn kèm mọi lỗi 503 về DB, cho host: app không tự tạo DB (FR-016), host chạy lệnh này (src/STUDIO_DB.md).
# Câu đầy đủ chỉ ghi vào log máy chủ; người dùng chỉ nhận mã lỗi (`StudioUnavailableError.public_message`).
INIT_HINT = "Tạo DB mới: python -m src.services.studio_init_db --reindex (hướng dẫn: src/STUDIO_DB.md)."
# Một biến cho mọi đường dẫn (DB, dữ liệu, design/): các biến riêng chỉ để ghi đè khi cần.
HOME_UNSET = (
    "Chưa cấu hình STUDIO_HOME (thư mục dữ liệu chung, chứa studio.db, stud"
    "io/ và design/). Điền STUDIO_HOME trong .env rồi khởi động lại backend."
)

# Chép nguyên văn từ backend/app/db.py (SCHEMA_VERSION 3) để DB của hai bản tương thích.
SCHEMA_VERSION = 3
INDEX_TABLES = ["robot", "task", "dataset", "train_run", "model", "eval_run", "meta"]
SCHEMA = """
CREATE TABLE IF NOT EXISTS robot (
  id TEXT PRIMARY KEY, name TEXT, kind TEXT, status TEXT, description TEXT,
  state_dim INTEGER, action_dim INTEGER, cameras TEXT, design_dir TEXT, urdf TEXT, usd TEXT,
  embodiment TEXT, notes TEXT, source TEXT DEFAULT 'registry', hidden INTEGER DEFAULT 0, usd_ros TEXT, sensors TEXT
);
CREATE TABLE IF NOT EXISTS task (
  id TEXT PRIMARY KEY, name TEXT, robot_id TEXT, status TEXT, description TEXT,
  levels TEXT, splits TEXT, seeds TEXT, sim_script TEXT
);
CREATE TABLE IF NOT EXISTS dataset (
  id TEXT PRIMARY KEY, path TEXT, robot_id TEXT, task_id TEXT, robot_type TEXT, status TEXT, note TEXT,
  episodes INTEGER, frames INTEGER, fps REAL, n_tasks INTEGER, state_dim INTEGER, action_dim INTEGER,
  cameras TEXT, feature_names TEXT, size_bytes INTEGER, video_files INTEGER, stats TEXT, features TEXT, sensors TEXT
);
CREATE TABLE IF NOT EXISTS train_run (
  id TEXT PRIMARY KEY, model_type TEXT, dataset_id TEXT, init TEXT, steps INTEGER, batch_size INTEGER,
  finished INTEGER, wall_hours REAL, peak_mem_gb REAL, final_loss REAL, loss_first REAL,
  checkpoints TEXT, last_checkpoint TEXT, command TEXT, log TEXT, source TEXT
);
CREATE TABLE IF NOT EXISTS model (
  id TEXT PRIMARY KEY, run_id TEXT, checkpoint TEXT, model_type TEXT, dataset_id TEXT, robot_id TEXT,
  path TEXT, state_dim INTEGER, action_dim INTEGER, cameras TEXT, chunk_size INTEGER, n_action_steps INTEGER,
  status TEXT, size_bytes INTEGER, name TEXT, notes TEXT, source TEXT DEFAULT 'disk', hidden INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS eval_run (
  tag TEXT PRIMARY KEY, kind TEXT, model_id TEXT, run_id TEXT, checkpoint TEXT, task_id TEXT, level INTEGER,
  split TEXT, n INTEGER, k INTEGER, rate REAL, lo REAL, hi REAL, complete INTEGER, exec_steps INTEGER,
  episode_seconds REAL, seed_first INTEGER, seed_last INTEGER, smooth INTEGER, infer_ms REAL, infer_ms_max REAL,
  vram_gib REAL, wall_seconds REAL, started TEXT, policy_type TEXT, file TEXT, wilson_ok INTEGER
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS assignment (
  robot_id TEXT, slot TEXT, ref_id TEXT, note TEXT, updated TEXT, PRIMARY KEY (robot_id, slot)
);
CREATE TABLE IF NOT EXISTS robot_user (
  id TEXT PRIMARY KEY, data TEXT, hidden INTEGER DEFAULT 0, custom INTEGER DEFAULT 0, updated TEXT
);
CREATE TABLE IF NOT EXISTS model_user (
  id TEXT PRIMARY KEY, data TEXT, hidden INTEGER DEFAULT 0, custom INTEGER DEFAULT 0, updated TEXT
);
CREATE TABLE IF NOT EXISTS device (
  id TEXT PRIMARY KEY, name TEXT, url TEXT, robot_id TEXT, token TEXT, notes TEXT, created TEXT, updated TEXT
);
CREATE TABLE IF NOT EXISTS job (
  id INTEGER PRIMARY KEY AUTOINCREMENT, type TEXT, name TEXT, status TEXT, command TEXT, params TEXT, gpu INTEGER,
  pid INTEGER, log TEXT, created TEXT, started TEXT, ended TEXT, exit_code INTEGER, result TEXT
);
CREATE TABLE IF NOT EXISTS assignment_history (
  id INTEGER PRIMARY KEY AUTOINCREMENT, robot_id TEXT, slot TEXT, ref_id TEXT, note TEXT, at TEXT
);
"""


def jload(value: Any, default: Any = None) -> Any:
    if value is None or value == "":
        return default
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return default


def jdump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def rows(con: sqlite3.Connection, sql: str, args: tuple | list = ()) -> list[dict[str, Any]]:
    return [dict(r) for r in con.execute(sql, args).fetchall()]


def one(con: sqlite3.Connection, sql: str, args: tuple | list = ()) -> dict[str, Any] | None:
    r = con.execute(sql, args).fetchone()
    return dict(r) if r else None


def _opt_path(value: str | None) -> Path | None:
    return Path(value) if value and str(value).strip() else None


@dataclass(frozen=True)
class StudioPaths:
    """Đường dẫn đã cấu hình. Thuộc tính `None` = chưa điền; dùng `require_*` để kiểm lúc cần."""

    db: Path | None = None
    data_root: Path | None = None
    assets_root: Path | None = None
    train_python: Path | None = None

    @classmethod
    def from_settings(cls, settings: Settings) -> StudioPaths:
        return cls(
            db=_opt_path(settings.resolved_studio_db_path()),
            data_root=_opt_path(settings.resolved_studio_data_root()),
            assets_root=_opt_path(settings.resolved_studio_assets_root()),
            train_python=_opt_path(settings.studio_train_python),
        )

    # ---------------------------------------------------------------- DB
    def require_db(self) -> Path:
        """DB riêng đã cấu hình và đã có file; không trỏ vào DB mặc định của backend cũ."""
        if self.db is None:
            raise StudioUnavailableError(f"{HOME_UNSET} {INIT_HINT}", code="STUDIO_HOME_UNSET")
        if self.db.resolve() == OLD_DEFAULT_DB.resolve():
            raise StudioUnavailableError(
                f"STUDIO_DB_PATH đang trỏ vào DB của backend cũ ({OLD_DEFAULT_DB}); backend mới phải dùng DB riêng: "
                f"đổi STUDIO_DB_PATH sang đường dẫn khác. {INIT_HINT}",
                code="STUDIO_DB_PATH_OLD_BACKEND",
            )
        if not self.db.is_file():
            raise StudioUnavailableError(
                f"Chưa có chỉ mục: không thấy {self.db} (STUDIO_DB_PATH). {INIT_HINT}", code="STUDIO_DB_PATH_NOT_FOUND"
            )
        return self.db

    def has_db(self) -> bool:
        try:
            self.require_db()
        except StudioUnavailableError:
            return False
        return True

    # ---------------------------------------------------------------- mốc thư mục
    def require_root(self) -> Path:
        """Mốc gốc dữ liệu (thay `ROOT` của bản cũ)."""
        if self.data_root is None:
            raise StudioUnavailableError(HOME_UNSET, code="STUDIO_HOME_UNSET")
        return self.data_root

    def require_assets(self) -> Path:
        """Mốc assets: thư mục CHỨA design/ (thay `REPO` của bản cũ)."""
        if self.assets_root is None:
            raise StudioUnavailableError(HOME_UNSET, code="STUDIO_HOME_UNSET")
        return self.assets_root

    @property
    def datasets(self) -> Path:
        return self.require_root() / "datasets" / "lerobot"

    @property
    def outputs(self) -> Path:
        return self.require_root() / "outputs"

    @property
    def results(self) -> Path:
        return self.require_root() / "results"

    @property
    def logs(self) -> Path:
        return self.require_root() / "logs"

    @property
    def models(self) -> Path:
        return self.require_root() / "models"

    @property
    def humanoid_json(self) -> Path:
        # Bản cũ: ROOT / "scripts" / "data" / "humanoid.json"
        return self.require_root() / "scripts" / "data" / "humanoid.json"

    @property
    def design(self) -> Path:
        return self.require_assets() / "design"

    # ---------------------------------------------------------------- kết nối
    def connect_ro(self) -> sqlite3.Connection:
        """Kết nối chỉ đọc cho endpoint đọc. DB hỏng / thiếu schema → `StudioUnavailableError` (503)."""
        return self._open("ro")

    def connect_rw(self) -> sqlite3.Connection:
        """Kết nối ghi cho reindex / quản lý / job. `mode=rw`: không tạo file khi chưa có DB (FR-016)."""
        return self._open("rw")

    @contextmanager
    def session(self) -> Iterator[sqlite3.Connection]:
        """Như `db.session()` của bản cũ: ghi DB riêng, commit khi xong, lỗi thì bỏ thay đổi. Không tạo DB."""
        con = self.connect_rw()
        try:
            with unusable_db_as_unavailable(self.require_db()):
                yield con
                con.commit()
        finally:
            con.close()

    def _open(self, mode: str) -> sqlite3.Connection:
        db = self.require_db()
        con = sqlite3.connect(db.resolve().as_uri() + f"?mode={mode}", uri=True, check_same_thread=False, timeout=30.0)
        con.row_factory = sqlite3.Row
        try:
            with unusable_db_as_unavailable(db):
                check_schema(con, db)
        except BaseException:
            con.close()
            raise
        return con


# ------------------------------------------------------------------------------------------------ DB không dùng được
# Chỉ hai mã lỗi SQLite này nghĩa là "file không phải / không còn là DB dùng được"; mọi lỗi khác (SQL sai, khóa,
# ràng buộc…) là lỗi lập trình hoặc vận hành khác và phải nổi lên nguyên vẹn.
_UNUSABLE_DB_CODES = frozenset({"SQLITE_NOTADB", "SQLITE_CORRUPT"})


def _expected_columns() -> dict[str, set[str]]:
    con = sqlite3.connect(":memory:")
    try:
        con.executescript(SCHEMA)
        tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        return {
            t: {r[1] for r in con.execute(f"PRAGMA table_info({t})")} for t in tables if not t.startswith("sqlite_")
        }
    finally:
        con.close()


EXPECTED_COLUMNS = _expected_columns()
# Reindex adds these catalog columns to existing Studio databases.
EXPECTED_COLUMNS["dataset"].difference_update({"features", "sensors"})
EXPECTED_COLUMNS["robot"].discard("sensors")


@contextmanager
def unusable_db_as_unavailable(db: Path) -> Iterator[None]:
    """Đổi lỗi "file hỏng / không phải SQLite" thành `StudioUnavailableError`; lỗi khác giữ nguyên."""
    try:
        yield
    except sqlite3.DatabaseError as exc:
        if getattr(exc, "sqlite_errorname", None) not in _UNUSABLE_DB_CODES:
            raise
        raise StudioUnavailableError(
            f"DB tại {db} (STUDIO_DB_PATH) bị hỏng hoặc không phải file SQLite ({exc}). "
            "Backend mới không tự tạo hay sửa DB: thay bằng một bản sao DB hợp lệ, hoặc chuyển file này đi rồi tạo lại. "
            f"{INIT_HINT}",
            code="STUDIO_DB_PATH_CORRUPT",
        ) from exc


def check_schema(con: sqlite3.Connection, db: Path) -> None:
    """DB phải có đủ bảng / cột của schema v3; thiếu → `StudioUnavailableError`. Chỉ đọc, không tạo hay sửa gì."""
    have: dict[str, set[str]] = {}
    for (name,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'"):
        have[name] = {r[1] for r in con.execute(f'PRAGMA table_info("{name}")')}
    missing_tables = sorted(t for t in EXPECTED_COLUMNS if t not in have)
    missing_cols = sorted(
        f"{t}.{c}" for t, cols in EXPECTED_COLUMNS.items() if t in have for c in sorted(cols - have[t])
    )
    if missing_tables or missing_cols:
        parts = []
        if missing_tables:
            parts.append("thiếu bảng " + ", ".join(missing_tables))
        if missing_cols:
            parts.append("thiếu cột " + ", ".join(missing_cols))
        raise StudioUnavailableError(
            f"DB tại {db} (STUDIO_DB_PATH) không đúng schema của Training app: {'; '.join(parts)}. "
            "Backend mới không tự tạo hay sửa DB: thay bằng một bản sao DB hợp lệ, hoặc chuyển file này đi rồi tạo lại. "
            f"{INIT_HINT}",
            code="STUDIO_DB_PATH_BAD_SCHEMA",
        )
