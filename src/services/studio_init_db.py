"""Tạo DB riêng mới cho backend mới của Training app (hướng dẫn: `src/STUDIO_DB.md`).

    python -m src.services.studio_init_db                 # tạo DB rỗng đúng schema tại STUDIO_DB_PATH
    python -m src.services.studio_init_db --reindex       # tạo rồi lập chỉ mục từ STUDIO_DATA_ROOT / STUDIO_ASSETS_ROOT
    python -m src.services.studio_init_db --db D:/x.db    # đường dẫn khác STUDIO_DB_PATH

Schema là `SCHEMA` (chép nguyên văn `backend/app/db.py` của bản cũ, `user_version` = 3), nên DB tạo ra giống DB mà
`db.init()` của bản cũ tạo. Khác `init_db.py` của bản cũ, có chủ đích:
- Chỉ chạy khi người dùng gọi; app không bao giờ tự tạo DB (spec FR-016).
- Không ghi đè, không xoá, không nâng cấp file đã có (bản cũ có `--reset`): file đã tồn tại → dừng, không đụng file.
- Không nhận DB mặc định của backend cũ (hai app dùng DB riêng, ADR-012).
- Thư mục dữ liệu chỉ được đọc khi `--reindex`.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sqlite3
import sys
import tempfile
from pathlib import Path

from src.config import get_settings
from src.models.training import StudioUnavailableError
from src.services.studio_db import OLD_DEFAULT_DB, SCHEMA, SCHEMA_VERSION, StudioPaths, check_schema
from src.services.studio_indexer import StudioIndex


class InitError(Exception):
    """Không tạo DB; thông báo nói cách sửa."""


def _exists_error(db: Path) -> InitError:
    return InitError(
        f"{db} đã tồn tại; script không ghi đè hay sửa DB có sẵn. Nếu file hỏng hoặc sai schema, chuyển nó đi chỗ khác "
        "rồi chạy lại."
    )


def _place_without_overwrite(tmp: Path, db: Path) -> None:
    """Đặt `tmp` vào tên `db` một cách nguyên tử, **không bao giờ ghi đè** (kể cả khi tiến trình khác tạo cùng lúc).

    `os.link` thất bại nếu `db` đã có (NTFS và Linux). Hệ thống file không có hard link thì tạo `db` độc quyền
    (`"xb"`, cũng thất bại nếu đã có) rồi chép nội dung.
    """
    try:
        os.link(tmp, db)
        return
    except FileExistsError:
        raise _exists_error(db) from None
    except OSError:
        pass  # hệ thống file không hỗ trợ hard link
    try:
        with open(db, "xb") as out, open(tmp, "rb") as src:
            shutil.copyfileobj(src, out)
    except FileExistsError:
        raise _exists_error(db) from None


def create_db(db: Path) -> Path:
    """Tạo file SQLite mới đúng schema v3.

    Ghi vào file tạm riêng của lần chạy này (tên ngẫu nhiên, cùng thư mục) rồi đặt vào tên đích không ghi đè, nên:
    lỗi giữa chừng không để lại DB dở; hai tiến trình tạo cùng đường dẫn thì đúng một bên thành công, bên kia nhận
    `InitError` và file của bên thắng không bị đụng.
    """
    db = Path(db)
    if db.resolve() == OLD_DEFAULT_DB.resolve():
        raise InitError(f"{db} là DB của backend cũ; backend mới phải dùng DB riêng (chọn đường dẫn khác).")
    if db.exists():
        raise _exists_error(db)
    db.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=db.name + ".", suffix=".init-tmp", dir=db.parent)
    os.close(fd)
    tmp = Path(name)
    try:
        con = sqlite3.connect(tmp)
        try:
            con.executescript(SCHEMA)
            con.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            con.commit()
            check_schema(con, tmp)
        finally:
            con.close()
        _place_without_overwrite(tmp, db)
    finally:
        tmp.unlink(missing_ok=True)
    return db


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", type=Path, help="đường dẫn DB mới (mặc định: STUDIO_DB_PATH)")
    ap.add_argument("--reindex", action="store_true", help="lập chỉ mục ngay sau khi tạo")
    a = ap.parse_args(argv)
    paths = StudioPaths.from_settings(get_settings())
    db = a.db or paths.db
    if db is None:
        print("[studio_init_db] chưa có đường dẫn DB: điền STUDIO_DB_PATH (.env) hoặc truyền --db.", file=sys.stderr)
        return 2
    try:
        create_db(db)
    except InitError as exc:
        print(f"[studio_init_db] {exc}", file=sys.stderr)
        return 1
    print(f"[studio_init_db] đã tạo {db} (schema v{SCHEMA_VERSION}, chưa có dữ liệu)")
    if not a.reindex:
        print("[studio_init_db] bước tiếp: chạy backend rồi gọi POST /api/reindex để lập chỉ mục")
        return 0
    paths = StudioPaths(db=db, data_root=paths.data_root, assets_root=paths.assets_root, train_python=paths.train_python)
    try:
        r = StudioIndex(paths).reindex()
    except StudioUnavailableError as exc:
        print(f"[studio_init_db] DB đã tạo nhưng chưa lập chỉ mục: {exc}", file=sys.stderr)
        return 1
    print(f"[studio_init_db] đã lập chỉ mục {r.counts} trong {r.seconds} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
