"""Đồng bộ file kết quả qua Neon (`src/services/result_sync.py`); một file SQLite đứng thay Neon, hai thư mục là hai máy."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from src.services.result_sync import ResultSync, allowed, needs_reindex

RUNS = "results/shelfpicking_local_data/v2/dev/franka_x_020000/runs"


def _write(root: Path, rel: str, text: str, mtime: float | None = None) -> Path:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    if mtime is not None:
        os.utime(p, (mtime, mtime))
    return p


@pytest.fixture
def machines(tmp_path):
    db = tmp_path / "neon.db"
    jobs: dict[int, dict] = {}
    gpu = ResultSync(tmp_path / "gpu", db_path=db, job_lookup=jobs.get, origin="gpu")
    pulled: list[int] = []
    prod = ResultSync(tmp_path / "prod", db_path=db, origin="prod", on_train_pulled=lambda: pulled.append(1))
    (tmp_path / "prod").mkdir()
    return gpu, prod, jobs, pulled


def test_allowed_paths():
    assert allowed(f"{RUNS}/r1.json")
    assert allowed(f"{RUNS}/r1.jsonl")
    assert allowed("results/train_franka_x.json")
    assert allowed("benchmarks/shelfpicking_local_data/v2/dev/scenes/E01.jsonl")
    assert not allowed(f"{RUNS}/r1.used.json")
    assert not allowed(f"{RUNS}/r1.server.log")
    assert not allowed("results/shelfpicking_local_data/v2/dev/../../../x/runs/r.json")
    assert not allowed(".env")


def test_allowed_paths_beyond_shelf_runs():
    for rel in ("results/shelfpicking_local_data/v2/test/freezes.jsonl", "results/act_x_n50.json",
                "results/orin32_gate2_x.episodes.jsonl", "results/validation/run_a.json",
                "results/deploy_build/franka_x_020000.json", "results/gate2/act__agx-orin-64__20261120.json",
                "results/gate2/act__agx-orin-64__20261120.episodes.jsonl", "results/evalproto/r1/report.json",
                "results/evalproto/r1/suites/nominal.json", "results/evalproto/r1/episodes/nominal.proxy.jsonl",
                "results/shelf/v1/dev/m_020000.jsonl", "results/shelf/v1/dev/m_020000.meta.json", "lineages.json"):
        assert allowed(rel), rel
    for rel in ("results/evalproto/r1/server.log", "results/evalproto/r1/episodes/nominal.sim.log",
                "results/shelf/v1/dev/m_020000.server.log", "results/shelf/v1/dev/m_020000.traces/E01-dev-1.json",
                "results/gate2/x.log", "studio.db", "access.db", ".user_layer_sync.json"):
        assert not allowed(rel), rel


def test_media_index_syncs_but_not_the_videos():
    assert allowed(f"{RUNS}/media/r1/index.jsonl")
    assert not allowed(f"{RUNS}/media/r1/E01-dev-0.mp4")
    assert not allowed(f"{RUNS}/media/r1/E01-dev-0.jpg")
    assert not needs_reindex(f"{RUNS}/media/r1/index.jsonl")


def test_media_index_reaches_prod(machines):
    gpu, prod, _jobs, pulled = machines
    _write(gpu.root, f"{RUNS}/media/r1/index.jsonl", '{"scenario": "E01-dev-0", "video_url": "https://x/a.mp4"}\n')
    _write(gpu.root, f"{RUNS}/media/r1/E01-dev-0.mp4", "video")
    gpu.sync()
    prod.sync()
    assert (prod.root / RUNS / "media/r1/index.jsonl").is_file()
    assert not (prod.root / RUNS / "media/r1/E01-dev-0.mp4").exists()
    assert not pulled


def test_pulled_validation_file_triggers_reindex(machines):
    gpu, prod, _, pulled = machines
    _write(gpu.root, "results/validation/run_a.json", '{"ok": true}')
    _write(gpu.root, "lineages.json", '{"names": {"a": "A"}, "hidden": []}')
    gpu.sync()
    rep = prod.sync()
    assert sorted(rep.pulled) == ["lineages.json", "results/validation/run_a.json"]
    assert pulled == [1]


def test_run_without_job_goes_to_prod_unchanged(machines):
    gpu, prod, _, pulled = machines
    run = {"run_id": "r1", "status": "done", "model_id": "franka_x/020000"}
    _write(gpu.root, f"{RUNS}/r1.json", json.dumps(run))
    _write(gpu.root, f"{RUNS}/r1.jsonl", '{"scenario": "E01-dev-1", "success": true}\n')
    _write(gpu.root, "results/train_franka_x.json", '{"run": "franka_x"}')
    _write(gpu.root, f"{RUNS}/r1.server.log", "log")  # không đồng bộ

    rep = gpu.sync()
    assert sorted(rep.pushed) == [f"{RUNS}/r1.json", f"{RUNS}/r1.jsonl", "results/train_franka_x.json"]
    rep = prod.sync()
    assert sorted(rep.pulled) == [f"{RUNS}/r1.json", f"{RUNS}/r1.jsonl", "results/train_franka_x.json"]
    assert json.loads((prod.root / RUNS / "r1.json").read_text(encoding="utf-8")) == run
    assert not (prod.root / RUNS / "r1.server.log").exists()
    assert pulled == [1]  # có tóm tắt run train mới: lập chỉ mục lại
    # lượt sau không còn gì để làm ở cả hai phía
    assert not gpu.sync().pushed and not prod.sync().pulled and not prod.sync().pushed


def test_run_with_job_waits_until_finished_then_carries_status(machines):
    gpu, prod, jobs, _ = machines
    _write(gpu.root, f"{RUNS}/r2.json", json.dumps({"run_id": "r2", "job_id": 7, "status": "running"}))
    jobs[7] = {"status": "running", "ended": None}
    rep = gpu.sync()
    assert f"{RUNS}/r2.json" in rep.skipped and not rep.pushed

    jobs[7] = {"status": "succeeded", "ended": "2026-12-11T04:52:00"}
    assert gpu.sync().pushed == [f"{RUNS}/r2.json"]
    prod.sync()
    run = json.loads((prod.root / RUNS / "r2.json").read_text(encoding="utf-8"))
    assert run["status"] == "done" and run["job_id"] is None and run["origin_job_id"] == 7
    assert run["finished"] == "2026-12-11T04:52:00"
    # file gốc trên máy GPU vẫn giữ job_id, nhưng so theo bản đã chốt nên không bị coi là khác
    assert not gpu.sync().pushed


def test_newer_side_wins(machines):
    gpu, prod, _, _ = machines
    _write(gpu.root, f"{RUNS}/r3.jsonl", "a\n", mtime=1_000_000)
    gpu.sync()
    prod.sync()
    _write(prod.root, f"{RUNS}/r3.jsonl", "b\n", mtime=1_000_100)  # chấm lại trên prod
    assert prod.sync().pushed == [f"{RUNS}/r3.jsonl"]
    assert gpu.sync().pulled == [f"{RUNS}/r3.jsonl"]
    assert (gpu.root / RUNS / "r3.jsonl").read_text(encoding="utf-8") == "b\n"


def test_benchmark_never_overwritten(machines):
    gpu, prod, _, _ = machines
    rel = "benchmarks/shelfpicking_local_data/v2/dev/manifest.json"
    _write(gpu.root, rel, '{"map": "a"}', mtime=1_000_000)
    _write(prod.root, rel, '{"map": "b"}', mtime=2_000_000)
    gpu.sync()
    rep = prod.sync()
    assert rel in rep.conflicts and not rep.pushed
    assert json.loads((gpu.root / rel).read_text(encoding="utf-8")) == {"map": "a"}
    assert json.loads((prod.root / rel).read_text(encoding="utf-8")) == {"map": "b"}


def test_scene_file_grown_by_appending_moves_both_ways(machines):
    gpu, prod, _, _ = machines
    rel = "benchmarks/shelfpicking_local_data/v2/dev/scenes/E02.jsonl"
    _write(gpu.root, rel, '{"id": "E02-dev-0"}\n', mtime=1_000_000)
    gpu.sync()
    prod.sync()
    _write(gpu.root, rel, '{"id": "E02-dev-0"}\n{"id": "E02-dev-1"}\n', mtime=900_000)  # mtime cũ hơn vẫn đẩy
    assert rel in gpu.sync().pushed
    assert rel in prod.sync().pulled
    assert (prod.root / rel).read_text(encoding="utf-8").count("\n") == 2
    _write(prod.root, rel, '{"id": "E02-dev-0"}\n{"id": "E02-dev-9"}\n', mtime=3_000_000)  # sửa dòng: không ghi đè
    rep = prod.sync()
    assert rel in rep.conflicts and not rep.pushed


def test_second_process_skips_while_one_syncs(machines):
    from src.services.result_sync import LOCK_FILE, TASK, _ProcessLock

    gpu, _, _, _ = machines
    _write(gpu.root, f"results/{TASK}/v2/dev/m/runs/r1.json", json.dumps({"run_id": "r1", "status": "done"}), mtime=1)
    with _ProcessLock(gpu.root / LOCK_FILE) as held:  # như một worker khác đang giữ lượt
        assert held
        rep = gpu.sync()
        assert not rep.pushed and "*" in rep.skipped
    assert gpu.sync().pushed
