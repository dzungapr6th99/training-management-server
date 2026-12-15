"""Stats chuẩn hóa chỉ từ episode train (không rò rỉ từ episode validation / ngoài bộ lọc DR), và dataset root riêng
của run: dựng đúng, xóa sạch, dataset gốc không bị đụng."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.services.train_stats import (
    MARKER,
    aggregate,
    episode_stats,
    prepare_train_root,
    remove_train_root,
    stats_json,
    train_stats,
    write_record,
)

QUANTILES = {"q01": 0.01, "q50": 0.50, "q99": 0.99}
LENGTHS = (40, 25, 60, 33)
HELD_OUT = 3  # episode giữ lại làm validation: giá trị lệch hẳn, nếu lọt vào stats train sẽ thấy ngay
CAMERA = "observation.images.front"


def frames(e: int, n: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(e)
    shift = 100.0 if e == HELD_OUT else 0.0
    return {"observation.state": rng.normal(e + shift, 1 + e, (n, 3)),
            "action": rng.uniform(-1 - e, 1 + e + shift, (n, 2)),
            CAMERA: rng.uniform(0, 1, (n, 3))}


def stats_of(x: np.ndarray) -> dict[str, np.ndarray]:
    return {"min": x.min(0), "max": x.max(0), "mean": x.mean(0), "std": x.std(0), "count": np.array([len(x)]),
            **{k: np.quantile(x, q, axis=0) for k, q in QUANTILES.items()}}


@pytest.fixture
def dataset(tmp_path):
    """Dataset LeRobot v3 nhỏ: meta/ (info, stats.json của mọi episode, stats từng episode chia hai file parquet),
    data/ và videos/ có file thật để kiểm link."""
    root = tmp_path / "datasets" / "ds"
    data = {e: frames(e, n) for e, n in enumerate(LENGTHS)}
    (root / "meta").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps({"codebase_version": "v3.0", "fps": 30}))
    (root / "meta" / "tasks.jsonl").write_text('{"task_index": 0, "task": "pick"}\n')
    full = {f: {k: v.tolist() for k, v in stats_of(np.concatenate([data[e][f] for e in data])).items()}
            for f in data[0]}
    full["timestamp"] = {"min": [0.0], "max": [2.0]}  # feature không có stats từng episode: giữ như bản gốc
    (root / "meta" / "stats.json").write_text(json.dumps(full))
    for chunk, eps in enumerate(((0, 1), (2, 3))):
        cols: dict[str, list] = {"episode_index": list(eps), "length": [LENGTHS[e] for e in eps]}
        for e in eps:
            for feature, x in data[e].items():
                for stat, v in stats_of(x).items():
                    cols.setdefault(f"stats/{feature}/{stat}", []).append(v.tolist())
        d = root / "meta" / "episodes" / f"chunk-{chunk:03d}"
        d.mkdir(parents=True)
        pq.write_table(pa.table(cols), d / "file-000.parquet")
    (root / "data" / "chunk-000").mkdir(parents=True)
    (root / "data" / "chunk-000" / "file-000.parquet").write_bytes(b"frames")
    (root / "videos" / CAMERA / "chunk-000").mkdir(parents=True)
    (root / "videos" / CAMERA / "chunk-000" / "file-000.mp4").write_bytes(b"video")
    (root / "README.md").write_text("dataset card")
    return root, data


def snapshot(root: Path) -> dict[str, str]:
    """Mọi file của dataset gốc và hash nội dung: so trước / sau để chắc không bị đụng."""
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


# ------------------------------------------------------------------------------------------------ gộp stats
def test_train_stats_match_frames_of_train_episodes_only(dataset):
    root, data = dataset
    train = [0, 1, 2]
    got = train_stats(root, train)
    for feature in ("observation.state", "action"):
        x = np.concatenate([data[e][feature] for e in train])
        np.testing.assert_allclose(got[feature]["mean"], x.mean(0))
        np.testing.assert_allclose(got[feature]["std"], x.std(0))
        np.testing.assert_allclose(got[feature]["min"], x.min(0))
        np.testing.assert_allclose(got[feature]["max"], x.max(0))
        assert int(got[feature]["count"][0]) == sum(LENGTHS[e] for e in train)
    assert got["observation.state"]["max"].max() < 50  # episode giữ lại (lệch +100) không lọt vào


def test_every_episode_gives_the_full_dataset_stats(dataset):
    root, _ = dataset
    full = json.loads((root / "meta" / "stats.json").read_text())
    got = train_stats(root, range(len(LENGTHS)))
    for feature in ("observation.state", "action", CAMERA):
        for stat in ("mean", "std", "min", "max"):
            np.testing.assert_allclose(got[feature][stat], full[feature][stat])


def test_quantiles_are_count_weighted_like_lerobot(dataset):
    root, data = dataset
    got = train_stats(root, [0, 2])
    n0, n2 = LENGTHS[0], LENGTHS[2]
    for q, p in QUANTILES.items():
        want = (np.quantile(data[0]["action"], p, 0) * n0 + np.quantile(data[2]["action"], p, 0) * n2) / (n0 + n2)
        np.testing.assert_allclose(got["action"][q], want)


def test_episode_order_and_duplicates_do_not_matter(dataset):
    root, _ = dataset
    a, b = train_stats(root, [2, 0, 1]), train_stats(root, [0, 1, 2, 2])
    for feature in a:
        for stat in a[feature]:
            np.testing.assert_allclose(a[feature][stat], b[feature][stat])


def test_missing_episode_or_stats_is_an_error(dataset, tmp_path):
    root, _ = dataset
    with pytest.raises(ValueError, match=r"episodes \[7\]"):
        episode_stats(root, [0, 7])
    with pytest.raises(ValueError, match="no meta/episodes"):
        train_stats(tmp_path / "empty", [0])
    with pytest.raises(ValueError, match="no stats to aggregate"):
        aggregate([])


def test_stats_json_replaces_per_episode_features_and_keeps_the_rest(dataset):
    root, _ = dataset
    got = stats_json(root, [0, 1])
    np.testing.assert_allclose(got["action"]["max"], train_stats(root, [0, 1])["action"]["max"])
    assert got["timestamp"] == {"min": [0.0], "max": [2.0]}
    json.dumps(got)  # ghi được thành stats.json


# ------------------------------------------------------------------------------------------------ dataset root của run
def test_train_root_has_train_stats_and_links_to_original_data(dataset, tmp_path):
    root, _ = dataset
    dest = prepare_train_root(root, [0, 1, 2], tmp_path / "outputs" / "run1.dataset")
    stats = json.loads((dest / "meta" / "stats.json").read_text())
    want = train_stats(root, [0, 1, 2])["observation.state"]["mean"]
    np.testing.assert_allclose(stats["observation.state"]["mean"], want)
    assert (dest / "meta" / "info.json").read_text() == (root / "meta" / "info.json").read_text()
    assert len(list((dest / "meta" / "episodes").rglob("*.parquet"))) == 2  # stats từng episode vẫn đọc được
    assert (dest / "data" / "chunk-000" / "file-000.parquet").read_bytes() == b"frames"
    assert (dest / "videos" / CAMERA / "chunk-000" / "file-000.mp4").read_bytes() == b"video"
    assert (dest / "README.md").read_text() == "dataset card"
    assert (dest / "data").resolve() == (root / "data").resolve()  # link, không chép dữ liệu


def test_remove_deletes_only_the_run_folder_never_the_original(dataset, tmp_path):
    root, _ = dataset
    before = snapshot(root)
    dest = prepare_train_root(root, [0, 1], tmp_path / "outputs" / "run1.dataset")
    assert snapshot(root) == before  # dựng không đổi gì ở dataset gốc (kể cả stats.json)
    assert remove_train_root(dest) is True and not dest.exists()
    assert snapshot(root) == before  # xóa không đụng dataset gốc: mọi file còn nguyên nội dung


def test_remove_refuses_folders_without_marker(dataset, tmp_path):
    root, _ = dataset
    before = snapshot(root)
    assert remove_train_root(root) is False and snapshot(root) == before  # dataset gốc không có file đánh dấu
    other = tmp_path / "other"
    other.mkdir()
    (other / "keep.txt").write_text("x")
    assert remove_train_root(other) is False and (other / "keep.txt").exists()


def test_remove_stops_on_a_real_folder_with_content(dataset, tmp_path):
    root, _ = dataset
    dest = prepare_train_root(root, [0], tmp_path / "run.dataset")
    (dest / "extra").mkdir()
    (dest / "extra" / "file.txt").write_text("not a link")
    with pytest.raises(OSError):
        remove_train_root(dest)
    assert (dest / "extra" / "file.txt").exists()


def test_prepare_rebuilds_and_refuses_folder_inside_dataset(dataset, tmp_path):
    root, _ = dataset
    dest = prepare_train_root(root, [0], tmp_path / "run.dataset")
    dest = prepare_train_root(root, [0, 1], dest)  # job chạy lại: dựng lại từ đầu
    assert json.loads((dest / MARKER).read_text())["episodes"] == 2
    with pytest.raises(ValueError, match="nằm trong dataset gốc"):
        prepare_train_root(root, [0], root / "inside")


def test_record_keeps_episodes_and_stats(tmp_path):
    f = tmp_path / "run1.train_stats.json"
    write_record(f, "ds", [3, 1, 1], {"action": {"mean": [0.5]}})
    assert json.loads(f.read_text()) == {"dataset": "ds", "episodes": [1, 3], "stats": {"action": {"mean": [0.5]}}}


def test_read_record_only_for_the_same_dataset_and_safe_run_names(tmp_path):
    from src.services.train_stats import read_record, record_path

    write_record(record_path(tmp_path, "run1"), "ds", [0, 1], {"action": {"mean": [0.5]}})
    assert read_record(tmp_path, "run1", "ds")["episodes"] == [0, 1]
    assert read_record(tmp_path, "run1", "other_ds") is None  # model gắn dataset khác: so với dataset được khai
    assert read_record(tmp_path, "run2", "ds") is None  # run train trên cả dataset: không có bản ghi
    assert read_record(tmp_path, None, "ds") is None
    assert read_record(tmp_path, "../run1", "ds") is None
    record_path(tmp_path, "broken").write_text("{not json")
    assert read_record(tmp_path, "broken", "ds") is None
