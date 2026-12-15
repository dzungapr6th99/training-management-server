"""`scripts/seed_studio_db.py` dựng được `studio.db` mẫu mà backend mới đọc được (ADR-012).

Dữ liệu mẫu là thứ màn frontend dùng khi máy không có dữ liệu thật, nên kiểm hai điều:
file đúng schema của app cũ (repository đọc được) và khoảng tin cậy Wilson khớp `eval_harness.py`.
"""

import importlib.util
import sqlite3
from pathlib import Path

import pytest

from src.services.studio_db import StudioPaths
from src.services.studio_repository import SqliteStudioRepository

ROOT = Path(__file__).resolve().parents[2]


def load_seed_module():
    spec = importlib.util.spec_from_file_location("seed_studio_db", ROOT / "scripts" / "seed_studio_db.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def seeded_db(tmp_path):
    seed = load_seed_module()
    out = tmp_path / "studio.db"
    assert seed.main(["--out", str(out)]) == 0
    return seed, out


def test_repository_reads_seeded_datasets(seeded_db):
    _, out = seeded_db
    # Gộp dev 17/11: đọc metadata qua `SqliteStudioMetadata` trên DB riêng (`StudioPaths`) của nền nhánh 001.
    repo = SqliteStudioRepository(StudioPaths(db=out))
    ids = [d.id for d in repo.list_datasets()]
    assert ids[0] in {"real-ep-600", "sim-gen-v3"}  # dataset `ok` lên trước
    assert set(ids) == {"sim-gen-v3", "sim-gen-v2", "real-ep-600", "pallet-v3"}
    detail = repo.get_dataset("sim-gen-v3")
    assert detail is not None
    assert [r.id for r in detail.trained_runs] == ["run-0715", "run-0716"]
    assert repo.get_dataset("real-ep-600").stats is None  # thiếu thống kê chuẩn hóa: ca cổng 1 phải chặn


def test_seeded_wilson_matches_eval_harness_formula(seeded_db):
    seed, out = seeded_db
    con = sqlite3.connect(out)
    try:
        rows = con.execute("SELECT n, k, lo, hi FROM eval_run").fetchall()
    finally:
        con.close()
    assert rows
    for n, k, lo, hi in rows:
        assert (lo, hi) == seed.wilson(k, n)
        assert lo <= k / n <= hi
    assert seed.wilson(0, 0) == (0.0, 1.0)


@pytest.fixture()
def settings_env(monkeypatch):
    """Đặt biến STUDIO_* cho `src.config` rồi xóa cache, để `main([])` đọc đúng giá trị của test."""
    from src.config import get_settings

    def apply(**env):
        for key in ("STUDIO_DB_PATH", "STUDIO_DATA_ROOT"):
            monkeypatch.delenv(key, raising=False)
        for key, value in env.items():
            monkeypatch.setenv(key, value)
        get_settings.cache_clear()

    yield apply
    get_settings.cache_clear()


def test_default_paths_follow_backend_settings(tmp_path, settings_env):
    """Không truyền --out: DB vào STUDIO_DB_PATH, log job vào <STUDIO_DATA_ROOT>/logs/studio (chỗ StudioJobs đọc)."""
    seed = load_seed_module()
    db, root = tmp_path / "studio.db", tmp_path / "root"
    settings_env(STUDIO_DB_PATH=str(db), STUDIO_DATA_ROOT=str(root))
    assert seed.main([]) == 0
    assert db.exists()
    assert sorted(p.name for p in (root / "logs" / "studio").glob("job_*.log"))


def test_missing_db_path_is_reported_not_crashing(settings_env, monkeypatch, tmp_path):
    seed = load_seed_module()
    monkeypatch.chdir(tmp_path)  # Settings đọc .env theo thư mục hiện tại: thư mục trống thì không có .env của máy dev
    settings_env()
    assert seed.main([]) == 2


def test_refuses_to_overwrite_without_force(seeded_db):
    seed, out = seeded_db
    assert seed.main(["--out", str(out)]) == 1
    assert seed.main(["--out", str(out), "--force"]) == 0
