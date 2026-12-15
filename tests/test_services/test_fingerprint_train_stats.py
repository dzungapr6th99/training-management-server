"""Cổng 1 `stats_fingerprint`: run train trên một phần episode (holdout validation / lọc DR) được so với stats của các
episode train (`outputs/<run>.train_stats.json`), không phải `meta/stats.json` của cả dataset."""

from __future__ import annotations

from src.models.review import ModelMeta
from src.models.training import DatasetDetail
from src.services.fingerprint_check import check_fingerprint
from src.services.gate1_service import MetadataGate1Checker
from src.services.train_stats import record_path, write_record
from tests.test_services.test_provenance import ACT_STD, STATS, ckpt

# stats.json của cả dataset (gồm cả episode validation): khác stats của các episode train mà checkpoint đã dùng
FULL = {"observation.state": {"mean": [0.9, 0.9, 0.9], "std": [2.0, 2.0, 2.0]},
        "action": {"mean": [5.0, 5.0], "std": [3.0, 3.0]}}


def _reader(model, dataset):
    class Reader:
        def get_model(self, mid):
            return model

        def get_dataset(self, did):
            return dataset if did == dataset.id else None

        def get_robot(self, rid):
            return None

    return Reader()


def _fingerprint(root, model, dataset):
    checks = MetadataGate1Checker(_reader(model, dataset), data_root=root).check(model.id).checks
    return next(c for c in checks if c.name == "stats_fingerprint")


def _setup(tmp_path):
    root = tmp_path / "root"
    ckpt(root / "outputs" / "run_sub" / "checkpoints" / "000100")  # chuẩn hóa bằng STATS (stats của episode train)
    model = ModelMeta(id="run_sub/000100", run_id="run_sub", dataset_id="ds_v1",
                      path="outputs/run_sub/checkpoints/000100/pretrained_model")
    dataset = DatasetDetail(id="ds_v1", path="datasets/lerobot/ds_v1", stats=FULL)
    return root, model, dataset


def test_subset_run_is_compared_with_its_train_episode_stats(tmp_path):
    root, model, dataset = _setup(tmp_path)
    assert _fingerprint(root, model, dataset).status == "warn"  # chưa có bản ghi: so với cả dataset → lệch
    write_record(record_path(root / "outputs", "run_sub"), "ds_v1", range(140), STATS)
    r = _fingerprint(root, model, dataset)
    assert r.status == "pass" and "140 episode train của dataset 'ds_v1'" in r.reason


def test_record_still_catches_a_checkpoint_with_other_stats(tmp_path):
    root, model, dataset = _setup(tmp_path)
    other = {**STATS, "action": {"mean": [1.0, 2.5], "std": ACT_STD}}
    write_record(record_path(root / "outputs", "run_sub"), "ds_v1", range(140), other)
    r = _fingerprint(root, model, dataset)
    assert r.status == "warn" and "140 episode train" in r.reason and "action.mean[1]" in r.reason


def test_model_declared_on_another_dataset_ignores_the_record(tmp_path):
    root, model, _ = _setup(tmp_path)
    write_record(record_path(root / "outputs", "run_sub"), "ds_v1", range(140), STATS)
    other_ds = DatasetDetail(id="ds_v2", path="datasets/lerobot/ds_v2", stats=FULL)
    model.dataset_id = "ds_v2"  # gắn dataset khác: so với dataset được khai mới bắt được khai sai
    r = _fingerprint(root, model, other_ds)
    assert r.status == "warn" and "dataset 'ds_v2'" in r.reason and "episode train" not in r.reason


def test_without_train_episodes_the_message_is_unchanged(tmp_path):
    r = check_fingerprint(ckpt(tmp_path), "ds_v1", STATS)
    assert r.status == "pass" and r.reason.endswith("khớp dataset 'ds_v1'")
