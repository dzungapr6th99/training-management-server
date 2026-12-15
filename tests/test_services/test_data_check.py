"""Kiểm tra dữ liệu (UI flow v5): luật thống kê chuẩn hóa, dùng trong cổng 1.

`studio.db` mẫu (`scripts/seed_studio_db.py`): `real-ep-600` thiếu meta/stats.json, `sim-gen-v3` đủ.

Gộp dev 17/11 (spec 001 FR-007b, chốt theo Khoa): `data_check` có trên danh sách / chi tiết dataset, cổng 1 dùng cùng
luật, và `POST /api/jobs/train` từ chối dataset không đạt. Các test giữ ý của Khoa; phần chặn job viết lại cho worker của
nhánh này (`StudioJobs`) thay cho `DataCheckedJobRunner` bọc proxy job.
"""

import importlib.util
import json
from pathlib import Path

import pytest

from src.models.training import StudioInvalidError, StudioUnavailableError
from src.services.data_check import check_dataset
from src.services.gate1_service import MetadataGate1Checker
from src.services.studio_db import StudioPaths
from src.services.studio_indexer import StudioIndex
from src.services.studio_jobs import StudioJobs
from src.services.studio_metadata import SqliteStudioMetadata
from src.services.studio_repository import SqliteStudioRepository

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture()
def repo(tmp_path):
    spec = importlib.util.spec_from_file_location("seed_studio_db", ROOT / "scripts" / "seed_studio_db.py")
    seed = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(seed)
    seed.seed(tmp_path / "studio.db")
    return SqliteStudioMetadata(StudioPaths(db=tmp_path / "studio.db"))


def test_check_dataset():
    missing = check_dataset("d", None)
    assert missing.status == "fail" and "meta/stats.json" in missing.reason and missing.next_step
    assert check_dataset("d", {"action": {"mean": [0.0]}}).status == "pass"


def test_gate1_uses_same_data_check(repo):
    for dataset_id, model_id in (("sim-gen-v3", "run-0715/ckpt-15"),):
        dataset = repo.get_dataset(dataset_id)
        expected = check_dataset(dataset.id, dataset.stats)
        check = next(c for c in MetadataGate1Checker(repo).check(model_id).checks if c.name == "dataset_stats")
        assert check.status == expected.status and check.reason == expected.reason


@pytest.fixture()
def studio_repo(repo):
    return SqliteStudioRepository(repo.paths)


def _jobs(paths):
    calls = []
    runner = StudioJobs(paths, StudioIndex(paths), launcher=lambda *a: calls.append(a), gpu_probe=lambda: None)
    return runner, calls


def _submit(runner, dataset_id):
    # Train local trên máy test (không có Python train): mặc định "runner" của `submit_train` bỏ qua kiểm đó.
    return runner.submit_train(dataset_id, "smolvla", 100, 8, "run-test", target="local")


def test_dataset_list_and_detail_carry_data_check(studio_repo):
    by_id = {d.id: d.data_check for d in studio_repo.list_datasets()}
    assert by_id["real-ep-600"].status == "fail" and by_id["real-ep-600"].label == "Thiếu thống kê chuẩn hóa"
    assert by_id["sim-gen-v3"].status == "pass"
    assert studio_repo.get_dataset("real-ep-600").data_check.status == "fail"


def test_robot_detail_datasets_carry_same_data_check(studio_repo):
    detail = studio_repo.get_robot("yellowarm_b")
    by_id = {d.id: d.data_check for d in detail.datasets}
    assert by_id["real-ep-600"].status == "fail" and by_id["real-ep-600"].label == "Thiếu thống kê chuẩn hóa"
    assert all(d.data_check is not None for d in studio_repo.get_robot("yellowarm").datasets)


def test_job_on_dataset_failing_data_check_is_rejected_before_runner(repo):
    runner, calls = _jobs(repo.paths)
    with pytest.raises(StudioInvalidError) as exc:
        _submit(runner, "real-ep-600")
    assert "kiểm tra dữ liệu không đạt" in str(exc.value) and "meta/stats.json" in str(exc.value)
    assert calls == [] and not runner.started


def test_job_on_good_or_unknown_dataset_is_not_blocked_by_data_check(repo):
    """Dataset đạt hoặc không có trong chỉ mục: không bị chặn ở kiểm dữ liệu, các kiểm của bản cũ trả lý do của nó."""
    runner, calls = _jobs(repo.paths)
    for dataset_id in ("sim-gen-v3", "khong-co"):
        with pytest.raises(StudioInvalidError) as exc:  # máy test không có Python train / dữ liệu thật
            _submit(runner, dataset_id)
        assert "kiểm tra dữ liệu không đạt" not in str(exc.value)
    assert calls == []


def test_missing_index_is_503(tmp_path):
    runner, _ = _jobs(StudioPaths(db=tmp_path / "none.db"))
    with pytest.raises(StudioUnavailableError):
        _submit(runner, "sim-gen-v3")


# ------------------------------------------------------------------------------------------------ spec 004 (X03, X10, X11)
from src.services.data_check import validate_norm_stats  # noqa: E402

GOOD = {"action": {"min": [0.0, -1.0], "max": [1.0, 1.0], "mean": [0.5, 0.0], "std": [0.2, 0.4]},
        "observation.state": {"min": [0.0, -1.0], "max": [1.0, 1.0], "mean": [0.5, 0.0], "std": [0.2, 0.4]}}


def _with(key, field, value):
    stats = json.loads(json.dumps(GOOD))
    stats[key][field] = value
    return stats


def test_valid_norm_stats_pass_and_partial_fields_are_not_errors():
    assert validate_norm_stats(GOOD)[0] == "pass"
    only_mean_std = {"action": {"mean": [0.0], "std": [1.0]}}  # G14: thiếu min / max vẫn đúng định dạng
    assert validate_norm_stats(only_mean_std)[0] == "pass"


@pytest.mark.parametrize(
    ("stats", "needle"),
    [
        ({"garbage": True}, "không có mục action / observation.state"),  # X03
        ({"action": {**GOOD["action"], "min": [0.8, -1.0], "max": [0.2, 1.0]}}, "min > max"),  # X10
        (_with("action", "min", [float("nan"), -1.0]), "không hữu hạn"),  # X11
        (_with("action", "min", ["not-a-number", -1.0]), "không phải số"),  # B01
        (_with("action", "min", 0.5), "cần danh sách số"),  # B02
        (_with("action", "std", [0.2, -0.1]), "std có giá trị âm"),
        (_with("observation.state", "mean", [0.0]), "độ dài lệch nhau"),
        (_with("action", "max", [True, 1.0]), "không phải số"),
        ([1, 2], "cần object JSON"),
    ],
)
def test_malformed_norm_stats_fail_with_reason(stats, needle):
    status, why = validate_norm_stats(stats)
    assert status == "fail" and needle in why, why


def test_legacy_pallet_coverage_report_warns_not_fails():
    status, why = validate_norm_stats({"coverage": {"red": 2, "blue": 1}})
    assert status == "warn" and "độ phủ" in why


def test_check_dataset_applies_structure_rule():
    """X03 (chốt 20/11): luật chung kiểm cả cấu trúc stats; thiếu hẳn stats vẫn fail như cũ."""
    for stats in ({"garbage": True}, {"action": {**GOOD["action"], "min": [0.8, -1.0], "max": [0.2, 1.0]}}):
        c = check_dataset("d", stats)
        assert c.status == "fail" and c.label == "Thống kê chuẩn hóa sai định dạng" and c.next_step
    assert check_dataset("d", {}).status == "fail"
    assert check_dataset("d", {"action": {"mean": [0.0], "std": [1.0]}}).status == "pass"  # một phần trường vẫn đạt
    legacy = check_dataset("d", {"coverage": {"red": 2}})
    assert legacy.status == "pass" and "chưa kiểm được" in legacy.reason  # bộ pallet cũ: không chặn, nói rõ


def _set_stats(repo, dataset_id, stats):
    with repo.paths.session() as con:  # DB mẫu trong tmp_path của test
        con.execute("UPDATE dataset SET stats=? WHERE id=?", (json.dumps(stats), dataset_id))


def test_malformed_stats_same_verdict_on_datasets_gate1_and_train(repo, studio_repo):
    """X03: cùng một dataset, màn Datasets / cổng 1 / chặn train cùng một kết quả và một câu."""
    _set_stats(repo, "sim-gen-v3", {"garbage": True})
    data = studio_repo.get_dataset("sim-gen-v3").data_check
    gate = next(c for c in MetadataGate1Checker(repo).check("run-0715/ckpt-15").checks if c.name == "dataset_stats")
    assert data.status == gate.status == "fail" and data.reason == gate.reason
    assert "không có mục action / observation.state" in gate.reason
    runner, calls = _jobs(repo.paths)
    with pytest.raises(StudioInvalidError) as exc:
        _submit(runner, "sim-gen-v3")
    assert "kiểm tra dữ liệu không đạt" in str(exc.value) and "sai định dạng" in str(exc.value)
    assert calls == [] and not runner.started


def test_partial_stats_still_not_blocked(repo, studio_repo):
    _set_stats(repo, "sim-gen-v3", {"action": {"mean": [0.0], "std": [1.0]}})
    assert studio_repo.get_dataset("sim-gen-v3").data_check.status == "pass"
    runner, calls = _jobs(repo.paths)
    with pytest.raises(StudioInvalidError) as exc:  # máy test không có Python train: lỗi khác, không phải kiểm dữ liệu
        _submit(runner, "sim-gen-v3")
    assert "kiểm tra dữ liệu không đạt" not in str(exc.value) and calls == []
