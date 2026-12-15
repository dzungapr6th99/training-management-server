"""Clone dataset để sửa prompt: meta riêng, data/ (motion) và videos/ (RGB, depth) là link tới bộ gốc."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.models.training import StudioConflictError, StudioInvalidError
from src.services.dataset_clone import DatasetCloneService, derive_clone_groot, read_clone, read_tasks

TASKS = ["zones: a. put the coca on the counter, grasp it from the side", "zones: b. put the milk on the counter"]
EP_TASK = [0, 1, 0]  # task_index của 3 episode


def make_base(datasets: Path, name: str = "base_ds") -> Path:
    d = datasets / name
    (d / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    (d / "data" / "chunk-000").mkdir(parents=True)
    for cam in ("camera1", "camera1_depth"):
        v = d / "videos" / f"observation.images.{cam}" / "chunk-000"
        v.mkdir(parents=True)
        (v / "file-000.mp4").write_bytes(b"video-" + cam.encode())
    (d / "meta" / "info.json").write_text(json.dumps({"codebase_version": "v3.0", "total_tasks": 2, "features": {}}))
    (d / "meta" / "stats.json").write_text("{}")
    # như pandas ghi `DataFrame(index=Index(TASKS, name="task"))`: cột `task` + metadata pandas
    meta = {b"pandas": json.dumps({"index_columns": ["task"], "columns": []}).encode()}
    pq.write_table(pa.table({"task_index": [0, 1], "task": TASKS}).replace_schema_metadata(meta),
                   d / "meta" / "tasks.parquet")
    pq.write_table(pa.table({"episode_index": [0, 1, 2], "tasks": [[TASKS[t]] for t in EP_TASK], "length": [2, 2, 2]}),
                   d / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    pq.write_table(pa.table({"episode_index": [e for e in range(3) for _ in range(2)],
                             "task_index": [EP_TASK[e] for e in range(3) for _ in range(2)],
                             "action": [[0.1 * i] for i in range(6)]}),
                   d / "data" / "chunk-000" / "file-000.parquet")
    return d


@pytest.fixture
def env(tmp_path):
    datasets = tmp_path / "datasets" / "lerobot"
    datasets.mkdir(parents=True)
    base = make_base(datasets)
    index = SimpleNamespace(calls=0)
    index.reindex = lambda: setattr(index, "calls", index.calls + 1)
    svc = DatasetCloneService(SimpleNamespace(datasets=datasets), index, groot_root=tmp_path / "datasets" / "groot")
    return svc, datasets, base


def snapshot(d: Path) -> dict[str, bytes]:
    return {p.relative_to(d).as_posix(): p.read_bytes() for p in sorted(d.rglob("*")) if p.is_file()}


def test_clone_has_own_meta_and_links_data_and_videos(env):
    svc, datasets, base = env
    out = svc.clone("base_ds", "base_ds_loc")
    c = datasets / "base_ds_loc"
    assert out.base == "base_ds" and out.tasks == 2
    assert read_clone(c)["base"] == "base_ds"
    # motion và video đọc được qua bản clone, nhưng không phải bản chép
    assert (c / "videos/observation.images.camera1_depth/chunk-000/file-000.mp4").read_bytes() == b"video-camera1_depth"
    assert pq.read_table(c / "data/chunk-000/file-000.parquet").num_rows == 6
    for item in ("data", "videos"):
        assert (c / item).resolve() == (base / item).resolve()
    assert not (c / "meta").resolve() == (base / "meta").resolve()


def test_edit_prompt_changes_clone_only(env):
    svc, datasets, base = env
    before = snapshot(base)
    svc.clone("base_ds", "cl1")
    with pytest.raises(StudioInvalidError):
        svc.set_tasks("base_ds", {0: "x"})  # bộ gốc không sửa
    res = svc.set_tasks("cl1", {0: "the coca is on the left wing. put the coca on the counter"})
    assert res.editable and [t.episodes for t in res.tasks] == [2, 1]
    assert read_tasks(datasets / "cl1")[0] == (0, "the coca is on the left wing. put the coca on the counter")
    assert pq.read_schema(datasets / "cl1/meta/tasks.parquet").metadata == pq.read_schema(
        base / "meta/tasks.parquet").metadata  # LeRobot vẫn đọc index `task` bằng pandas
    eps = pq.read_table(datasets / "cl1/meta/episodes/chunk-000/file-000.parquet").to_pydict()
    assert [t[0] for t in eps["tasks"]] == [
        "the coca is on the left wing. put the coca on the counter", TASKS[1],
        "the coca is on the left wing. put the coca on the counter"]
    assert snapshot(base) == before
    with pytest.raises(StudioInvalidError):
        svc.set_tasks("cl1", {9: "x"})


def test_two_tasks_may_share_one_text(env):
    svc, datasets, _ = env
    svc.clone("base_ds", "cl1")
    svc.set_tasks("cl1", {0: "same", 1: "same"})
    assert read_tasks(datasets / "cl1") == [(0, "same"), (1, "same")]


def test_clone_of_clone_points_to_base_and_keeps_edits(env):
    svc, datasets, base = env
    svc.clone("base_ds", "cl1")
    svc.set_tasks("cl1", {1: "milk text"})
    out = svc.clone("cl1", "cl2")
    assert out.base == "base_ds" and out.source == "cl1"
    assert (datasets / "cl2" / "videos").resolve() == (base / "videos").resolve()
    assert read_tasks(datasets / "cl2")[1] == (1, "milk text")


def test_conflicts_and_bad_ids(env):
    svc, _, _ = env
    svc.clone("base_ds", "cl1")
    with pytest.raises(StudioConflictError):
        svc.clone("base_ds", "cl1")
    with pytest.raises(StudioInvalidError):
        svc.clone("base_ds", "../evil")
    with pytest.raises(StudioInvalidError):
        svc.clone("missing", "cl2")


def test_delete_clone_keeps_base(env):
    svc, datasets, base = env
    before = snapshot(base)
    svc.clone("base_ds", "cl1")
    with pytest.raises(StudioInvalidError):
        svc.delete("base_ds")
    svc.delete("cl1")
    assert not (datasets / "cl1").exists()
    assert snapshot(base) == before


def make_groot(groot: Path, name: str) -> Path:
    g = groot / name
    (g / "meta").mkdir(parents=True)
    (g / "videos" / "chunk-000").mkdir(parents=True)
    (g / "videos" / "chunk-000" / "episode_000000.mp4").write_bytes(b"groot-video")
    (g / "data").mkdir()
    (g / "meta" / "modality.json").write_text("{}")
    (g / "meta" / "tasks.jsonl").write_text("".join(json.dumps({"task_index": i, "task": t}) + "\n"
                                                    for i, t in enumerate(TASKS)))
    (g / "meta" / "episodes.jsonl").write_text("".join(json.dumps({"episode_index": e, "tasks": [TASKS[t]], "length": 2})
                                                       + "\n" for e, t in enumerate(EP_TASK)))
    return g


def groot_tasks(g: Path) -> list[str]:
    return [json.loads(line)["task"] for line in (g / "meta" / "tasks.jsonl").read_text().splitlines()]


def test_groot_prep_reused_from_base(env):
    svc, datasets, _ = env
    groot = svc.groot_root()
    base_g = make_groot(groot, "base_ds")
    make_groot(groot, "base_ds__abc")
    svc.clone("base_ds", "cl1")
    for name in ("cl1", "cl1__abc"):
        g = groot / name
        assert (g / "videos").is_dir() and (g / "videos").resolve() == (groot / name.replace("cl1", "base_ds") / "videos").resolve()
    svc.set_tasks("cl1", {0: "new coca"})
    assert groot_tasks(groot / "cl1") == ["new coca", TASKS[1]]
    eps = [json.loads(line)["tasks"][0] for line in (groot / "cl1/meta/episodes.jsonl").read_text().splitlines()]
    assert eps == ["new coca", TASKS[1], "new coca"]
    assert groot_tasks(base_g) == TASKS  # bản GR00T của bộ gốc không đổi
    svc.delete("cl1")
    assert not (groot / "cl1").exists() and (base_g / "videos/chunk-000/episode_000000.mp4").is_file()


def test_groot_derived_later_when_base_prepared_after_clone(env):
    svc, datasets, _ = env
    groot = svc.groot_root()
    groot.mkdir(parents=True)
    svc.clone("base_ds", "cl1")
    svc.set_tasks("cl1", {1: "milk later"})
    assert not derive_clone_groot(datasets / "cl1", groot / "cl1", groot)  # bộ gốc chưa có bản GR00T
    make_groot(groot, "base_ds")
    assert derive_clone_groot(datasets / "cl1", groot / "cl1", groot)
    assert groot_tasks(groot / "cl1") == [TASKS[0], "milk later"]
    assert not derive_clone_groot(datasets / "base_ds", groot / "base_ds_x", groot)  # bộ gốc không phải clone
