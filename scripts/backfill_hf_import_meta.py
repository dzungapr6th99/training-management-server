"""Điền cột `meta` cho checkpoint đã nhập từ Hugging Face trước khi có cột đó.

Vì sao: máy chủ không giữ file weight dựng model từ bản ghi nhập; thiếu `meta` thì model không có số chiều, camera,
cổng 1 bỏ qua hai phép kiểm đó. Script đọc `config.json` / `train_config.json` ở đúng commit đã ghim của từng bản ghi.
Mặc định chỉ đọc và in, không ghi gì:

    python scripts/backfill_hf_import_meta.py            # xem sẽ điền gì
    python scripts/backfill_hf_import_meta.py --apply    # ghi thật

Nơi lưu chọn như server: `ACCESS_DB_PATH` nếu có, không thì `DATABASE_URL` (Neon); ghi đè bằng `--sqlite` hoặc
`--database-url`. Token: `HF_TOKEN` (hoặc `--token`), cần quyền đọc các kho riêng tư của tổ chức.
Chạy lại an toàn: bản ghi đã có meta thì bỏ qua. Xong thì lập chỉ mục lại (khởi động lại server) để model nhận số chiều.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import get_settings  # noqa: E402
from src.services.hf_import import _PG_SCHEMA, _SCHEMA, backfill_checkpoint_meta  # noqa: E402
from src.services.sql_backend import SqlBackend  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--apply", action="store_true", help="ghi meta vào bảng hf_import (mặc định chỉ xem)")
    ap.add_argument("--sqlite", help="file SQLite của bảng hf_import (mặc định như server)")
    ap.add_argument("--database-url", help="Postgres / Neon (mặc định DATABASE_URL)")
    ap.add_argument("--token", help="token Hugging Face (mặc định HF_TOKEN)")
    args = ap.parse_args(argv)

    s = get_settings()
    sqlite = args.sqlite or (s.resolved_access_db_path() if (s.access_db_path or "").strip() else None)
    url = args.database_url or s.database_url
    if args.database_url and not args.sqlite:
        sqlite = None
    if not sqlite and not url:
        sqlite = s.resolved_access_db_path()
    db = SqlBackend(sqlite, sqlite_schema=_SCHEMA, postgres_schema=_PG_SCHEMA, database_url=url,
                    database_url_unpooled=None if args.database_url else s.database_url_unpooled)
    if not db.is_postgres:  # bảng cũ trên SQLite: thêm cột như service lúc khởi động
        with db.session() as con:
            if "meta" not in {r["name"] for r in con.execute("PRAGMA table_info(hf_import)").fetchall()}:
                con.execute("ALTER TABLE hf_import ADD COLUMN meta TEXT")
    where = "Neon / Postgres" if db.is_postgres else f"SQLite {sqlite}"
    print(f"Nơi lưu: {where} · {'GHI' if args.apply else 'chỉ xem (thêm --apply để ghi)'}")

    rows = backfill_checkpoint_meta(db, token=args.token or s.hf_token, apply=args.apply)
    if not rows:
        print("Không có checkpoint nào thiếu meta.")
        return 0
    failed = 0
    for local_id, meta in rows:
        if isinstance(meta, str):
            failed += 1
            print(f"  LỖI  {local_id}: {meta}")
        else:
            print(f"  {'ghi ' if args.apply else 'xem '} {local_id}: {meta['model_type']} · "
                  f"{meta['state_dim']} state / {meta['action_dim']} action · camera {meta['cameras']} · "
                  f"dataset {meta['dataset_id']}")
    print(f"{len(rows) - failed} điền được, {failed} lỗi.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
