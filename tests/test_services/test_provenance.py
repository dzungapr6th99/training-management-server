"""ADR-015: seed test riêng của lab, dấu vân tay chuẩn hóa checkpoint ↔ dataset, nhãn split của dataset.

Không cần GPU / Isaac: checkpoint là file safetensors tự ghi (cùng định dạng với `test_normalizer_check`), dataset là cây
mẫu của `tests.studio_sample`.
"""

from __future__ import annotations

import json
import sqlite3

import pytest
from pydantic import ValidationError

from src.config import Settings
from src.models.eval_protocol import Protocol
from src.models.review import ModelMeta
from src.models.training import DatasetDetail
from src.services.dataset_origin import ORIGIN_FILE, read_origin, write_origin
from src.services.eval_protocol import load_protocol
from src.services.eval_runner import build_plan
from src.services.fingerprint_check import NAME, check_fingerprint
from src.services.gate1_service import MetadataGate1Checker
from src.services.studio_indexer import StudioIndex
from src.services.studio_jobs import StudioJobs
from tests.studio_sample import _lerobot_dataset, make_db, make_sample_tree
from tests.test_services.test_normalizer_check import FILE, write_safetensors

STATE_MEAN, STATE_STD = [0.1, -0.2, 0.3], [0.5, 0.25, 0.125]
ACT_MEAN, ACT_STD = [1.0, 2.0], [0.4, 0.8]
STATS = {"observation.state": {"mean": STATE_MEAN, "std": STATE_STD, "min": [-1, -1, -1], "max": [1, 1, 1]},
         "action": {"mean": ACT_MEAN, "std": ACT_STD}}


def ckpt(tmp_path, state_mean=STATE_MEAN, state_std=STATE_STD, act_mean=ACT_MEAN, act_std=ACT_STD):
    d = tmp_path / "pretrained_model"
    d.mkdir(parents=True, exist_ok=True)
    write_safetensors(d / FILE, {"observation.state.mean": state_mean, "observation.state.std": state_std,
                                 "action.mean": act_mean, "action.std": act_std})
    return d


# ------------------------------------------------------------------------------------------- dấu vân tay chuẩn hóa
def test_fingerprint_passes_when_checkpoint_was_normalized_with_the_declared_dataset(tmp_path):
    r = check_fingerprint(ckpt(tmp_path), "ds_v1", STATS)
    assert r.name == NAME and r.status == "pass" and "10 giá trị" in r.reason  # 3+3 state, 2+2 action


def test_fingerprint_warns_on_other_dataset_stats_and_names_the_values(tmp_path):
    r = check_fingerprint(ckpt(tmp_path, act_mean=[1.0, 2.5]), "ds_v1", STATS)
    assert r.status == "warn" and "action.mean[1]" in r.reason and "dataset 2" in r.reason
    assert "fine-tune" in r.next_step


def test_fingerprint_tolerates_float32_rounding(tmp_path):
    r = check_fingerprint(ckpt(tmp_path, state_std=[0.5 * (1 + 4e-4), 0.25, 0.125]), "ds_v1", STATS)
    assert r.status == "pass"


def test_fingerprint_ignores_masked_state_dims(tmp_path):
    """Bản đã che lỗi phương sai 0 đặt std = 10⁶ cho chiều bị che: không phải dấu hiệu dataset khác."""
    r = check_fingerprint(ckpt(tmp_path, state_std=[1e6, 0.25, 0.125]), "ds_v1", STATS)
    assert r.status == "pass" and "bỏ qua 1 chiều state đã che" in r.reason


def test_fingerprint_warns_on_dimension_mismatch(tmp_path):
    r = check_fingerprint(ckpt(tmp_path, act_mean=[1.0], act_std=[0.4]), "ds_v1", STATS)
    assert r.status == "warn" and "checkpoint 1 chiều, dataset 2 chiều" in r.reason


def test_fingerprint_skips_without_inputs(tmp_path):
    assert check_fingerprint(ckpt(tmp_path), "ds_v1", None).status == "skip"
    empty = tmp_path / "empty"
    empty.mkdir()
    assert check_fingerprint(empty, "ds_v1", STATS).status == "skip"
    assert check_fingerprint(ckpt(tmp_path), "ds_v1", {"other": {}}).status == "skip"  # không có gì chung để so


def test_static_check_runs_fingerprint_on_the_declared_dataset(tmp_path):
    root = tmp_path / "root"
    ckpt(root / "outputs" / "run")
    model = ModelMeta(id="run/000100", dataset_id="ds_v1", path="outputs/run/pretrained_model")
    dataset = DatasetDetail(id="ds_v1", path="datasets/lerobot/ds_v1", stats=STATS)

    class Reader:
        def get_model(self, mid):
            return model

        def get_dataset(self, did):
            return dataset if did == "ds_v1" else None

        def get_robot(self, rid):
            return None

    checks = {c.name: c for c in MetadataGate1Checker(Reader(), data_root=root).check("run/000100").checks}
    assert checks["stats_fingerprint"].status == "pass"
    model.dataset_id = "ds_other"  # khai sai dataset: không có trong chỉ mục → skip kèm hướng dẫn, không đoán
    checks = {c.name: c for c in MetadataGate1Checker(Reader(), data_root=root).check("run/000100").checks}
    assert checks["stats_fingerprint"].status == "skip" and "Gắn đúng dataset" in checks["stats_fingerprint"].next_step


# ------------------------------------------------------------------------------------------- split của dataset
def test_origin_roundtrip_and_rejects_unknown_split(tmp_path):
    write_origin(tmp_path, task_id="dual_orca_shop", split="validation", randomize=True, job_id=7)
    assert read_origin(tmp_path) == {"split": "validation", "task_id": "dual_orca_shop", "seed_first": 50_000,
                                     "seed_last": 99_999, "randomize": True, "source": "generate"}
    write_origin(tmp_path, task_id="dual_orca_shop", split="train", source="upload", seeds_known=False, synthetic=True)
    up = read_origin(tmp_path)
    assert up["source"] == "upload" and up["seed_first"] is None and up["seed_last"] is None
    with pytest.raises(ValueError):
        write_origin(tmp_path, task_id="dual_orca_shop", split="test")


def test_origin_missing_or_broken_file_is_unknown(tmp_path):
    assert read_origin(tmp_path) is None
    (tmp_path / ORIGIN_FILE).parent.mkdir(parents=True)
    (tmp_path / ORIGIN_FILE).write_text("{not json", encoding="utf-8")
    assert read_origin(tmp_path) is None
    (tmp_path / ORIGIN_FILE).write_text(json.dumps({"split": "test"}), encoding="utf-8")
    assert read_origin(tmp_path) is None  # không có split "test": bộ test không bao giờ là dataset


def test_generated_dataset_gets_its_origin_and_task_from_the_job(tmp_path):
    """Job sinh dữ liệu shop đặt tên `dual_orca_pick_<set>_all` (như dataset gắp): file nguồn gốc giữ đúng tác vụ + split."""
    tree = make_sample_tree(tmp_path / "sample")
    _lerobot_dataset(tree.data_root, "dual_orca_pick_v5_all", "yellowarm_orca_dual", 4, ["head"], [("pick", 2)])
    db = make_db(tmp_path / "studio.db")
    paths = tree.paths(db)
    jobs = StudioJobs(paths, StudioIndex(paths), gpu_probe=lambda: None)
    jobs._mark_origin(9, {"result": "datasets/lerobot/dual_orca_pick_v5_all", "task_id": "dual_orca_shop",
                          "seed_range": "validation", "randomize": False})
    StudioIndex(paths).reindex()
    con = sqlite3.connect(db)
    try:
        task = con.execute("SELECT task_id FROM dataset WHERE id='dual_orca_pick_v5_all'").fetchone()[0]
    finally:
        con.close()
    assert task == "dual_orca_shop"
    origin = read_origin(tree.data_root / "datasets" / "lerobot" / "dual_orca_pick_v5_all")
    assert origin["split"] == "validation" and origin["seed_first"] == 50_000


def test_mark_origin_skips_a_dataset_that_was_not_converted(tmp_path):
    tree = make_sample_tree(tmp_path / "sample")
    paths = tree.paths(make_db(tmp_path / "studio.db"))
    jobs = StudioJobs(paths, StudioIndex(paths), gpu_probe=lambda: None)
    jobs._mark_origin(3, {"result": "datasets/lerobot/never_made", "task_id": "dual_orca_pick", "seed_range": "train"})
    assert not (tree.data_root / "datasets" / "lerobot" / "never_made").exists()


# ------------------------------------------------------------------------------------------- seed test của lab
def _plan(protocol: Protocol, test_seed):
    return build_plan(protocol, report_id="r", model_id="m", checkpoint="c", policy_type="act", uses_language=False,
                      level="screening", confirm_suites=None, server_cmd=[], sim_cmd=[], estimate_hours=1.0,
                      test_seed=test_seed)


def test_robustness_plan_uses_the_lab_seed_when_set():
    p = load_protocol("dual_orca_pick")
    public, lab = _plan(p, None), _plan(p, 812_000)
    assert {s["seed_first"] for s in public["suites"]} == {p.seeds.test_first} and public["test_seeds"] == "public"
    assert {s["seed_first"] for s in lab["suites"]} == {812_000} and lab["test_seeds"] == "lab"


def test_test_seed_setting_blank_is_unset_and_must_stay_above_validation(monkeypatch):
    monkeypatch.setenv("STUDIO_TEST_SEED_BASE", "")
    assert Settings(_env_file=None).studio_test_seed_base is None
    monkeypatch.setenv("STUDIO_TEST_SEED_BASE", "640000")
    assert Settings(_env_file=None).studio_test_seed_base == 640_000
    monkeypatch.setenv("STUDIO_TEST_SEED_BASE", "60000")  # trong dải validation
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
