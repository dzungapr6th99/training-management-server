"""Nhập robot, kịch bản, dataset từ Hugging Face (spec 011). Kho Hugging Face giả bằng thư mục trên đĩa: không gọi mạng."""

from __future__ import annotations

import dataclasses
import json
import shutil
import sqlite3
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.deps import get_access_guard, get_hf_importer, get_identity
from src.api.import_routes import router
from src.models.auth import Identity
from src.models.hf_import import ImportInspectRequest, ImportRequest
from src.models.training import StudioConflictError, StudioInvalidError
from src.services import shelf_local as sl
from src.services.access_service import AccessService
from src.services.dataset_origin import read_origin
from src.services.hf_import import HfImportService
from src.services.hf_sync import HfRepoState, HfRepoUnreadableError
from src.services.studio_indexer import StudioIndex
from src.services.studio_manage import StudioManage
from src.services.studio_repository import SqliteStudioRepository
from tests.studio_sample import make_db, make_sample_tree

REPO_ROOT = Path(__file__).resolve().parents[2]
FRANKA = REPO_ROOT / "tests" / "fixtures" / "robot-resource" / "franka_fr3"
SHA = "8f3c2a1" + "0" * 33
JOINTS = [f"fr3_joint{i}" for i in range(1, 8)] + ["gripper_width"]
TASK = sl.TASK  # shelfpicking_local_data, robot franka_fr3


class FakeHub:
    """Mỗi kho là một thư mục; `revision` nào cũng ghim về SHA."""

    def __init__(self, base: Path):
        self.base = base
        self.read_calls: list[str] = []

    def repo(self, name: str) -> Path:
        d = self.base / name
        d.mkdir(parents=True, exist_ok=True)
        return d

    def resolve(self, repo_id, revision, repo_types, *, token=None):
        d = self.base / repo_id
        if not d.is_dir():
            raise HfRepoUnreadableError(f"Không thấy kho {repo_id}")
        files = {f.relative_to(d).as_posix(): f.stat().st_size for f in d.rglob("*") if f.is_file()}
        return HfRepoState(repo_id=repo_id, repo_type=repo_types[0], sha=SHA, files=files)

    def read(self, state, path, *, token=None):
        self.read_calls.append(path)
        f = self.base / state.repo_id / path
        return f.read_bytes() if f.is_file() else None

    def download(self, repo_id, *, revision, repo_type, local_dir, token=None, allow_patterns=None):
        shutil.copytree(self.base / repo_id, local_dir, dirs_exist_ok=True)
        return Path(local_dir)


@pytest.fixture
def env(tmp_path):
    tree = make_sample_tree(tmp_path / "sample")
    db = make_db(tmp_path / "studio.db")
    paths = tree.paths(db)
    index = StudioIndex(paths)
    index.reindex()
    manager = StudioManage(paths, index)
    franka = paths.design / "franka_fr3"
    franka.mkdir(parents=True)
    for f in ("embodiment.yaml", "franka_fr3.urdf"):
        shutil.copy(FRANKA / f, franka / f)
    manager.create_robot({"id": "franka_fr3", "name": "Franka FR3", "kind": "arm", "status": "design",
                          "design_dir": "franka_fr3", "urdf": "franka_fr3.urdf", "state_dim": 8, "action_dim": 8,
                          "cameras": ["front", "wrist"]}, require_usd=False)
    reader = SqliteStudioRepository(paths)
    hub = FakeHub(tmp_path / "hub")
    svc = HfImportService(paths, reader, manager, index, db_path=tmp_path / "access.db",
                          resolve=hub.resolve, read_file=hub.read, download=hub.download)
    return svc, hub, paths, reader, tmp_path


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def make_dataset(hub: FakeHub, name: str, *, joints=JOINTS, cams=("front", "wrist"), fps=30, origin=None) -> str:
    repo = f"lab/{name}"
    d = hub.repo(repo)
    feats = {"observation.state": {"dtype": "float32", "shape": [len(joints)], "names": list(joints)},
             "action": {"dtype": "float32", "shape": [len(joints)], "names": list(joints)}}
    feats |= {f"observation.images.{c}": {"dtype": "video", "shape": [3, 240, 320]} for c in cams}
    write_json(d / "meta" / "info.json", {"codebase_version": "v3.0", "fps": fps, "total_episodes": 12,
                                          "robot_type": "franka_fr3_gripper_isaac", "features": feats})
    n = len(joints)
    write_json(d / "meta" / "stats.json", {k: {"min": [0.0] * n, "max": [0.04] * n, "mean": [0.01] * n,
                                               "std": [0.01] * n} for k in ("observation.state", "action")})
    (d / "data" / "chunk-000").mkdir(parents=True)
    (d / "data" / "chunk-000" / "file-000.parquet").write_bytes(b"PAR1")
    if origin is not None:
        write_json(d / "meta" / "studio.json", origin)
    return repo


def make_scenario(hub: FakeHub, name: str, *, version="v4", split="test", seed_base=2_090_000, **extra) -> str:
    repo = f"lab/{name}"
    d = hub.repo(repo)
    m = {"task_id": TASK, "version": version, "split": split, "suites": ["E01"], "seed_base": seed_base,
         "map": "m1", "fc_version": "fc2", "embodiment": "franka_fr3_gripper_isaac@1",
         "sim_version": f"m1+fc2+{sl.SIM_REVISION}+{sl.TRIAL_RULE_VERSION}"} | extra
    write_json(d / "manifest.json", m)
    (d / "scenes").mkdir()
    (d / "scenes" / "E01.jsonl").write_text(json.dumps({"id": "E01-0", "seed": seed_base}) + "\n", encoding="utf-8")
    return repo


def checks(p) -> dict[str, str]:
    return {(c.key or c.title): c.result for c in p.checks}


# ------------------------------------------------------------------------------------------------ dataset
def test_dataset_preview_links_task_from_studio_json_and_pins_commit(env):
    svc, hub, *_ = env
    repo = make_dataset(hub, "shelf-v3", origin={"task_id": TASK, "split": "train", "seed_first": 40_000,
                                                 "seed_last": 41_999})
    p = svc.inspect(ImportInspectRequest(kind="dataset", repo=repo, revision="main"), email=None)
    assert p.commit == SHA and p.revision == "main"
    assert p.task_id == TASK and p.linked_from == "metadata" and p.embodiment == "franka_fr3_gripper_isaac@1"
    assert checks(p)["K1"] == "pass" and checks(p)["K3"] == "pass"
    assert p.can_import and p.local_id == "shelf-v3" and "seed 40.000–41.999" in p.summary


def test_dataset_import_places_files_writes_origin_and_record(env):
    svc, hub, paths, reader, _ = env
    repo = make_dataset(hub, "shelf-v3", origin={"task_id": TASK, "split": "train", "seed_first": 40_000,
                                                 "seed_last": 41_999})
    rec = svc.run(ImportRequest(kind="dataset", repo=repo, commit=SHA, data_consent=True), email="ks@lab.vn")
    target = paths.datasets / "shelf-v3"
    assert (target / "meta" / "info.json").is_file() and not (target / ".cache").exists()
    origin = read_origin(target)
    assert origin["source"] == "hf" and origin["task_id"] == TASK and origin["seed_first"] == 40_000
    raw = json.loads((target / "meta" / "studio.json").read_text(encoding="utf-8"))
    assert raw["hf"] == {"repo": repo, "commit": SHA} and raw["embodiment"] == "franka_fr3_gripper_isaac@1"
    assert reader.get_dataset("shelf-v3").task_id == TASK
    assert rec.local_id == "shelf-v3" and rec.imported_by == "ks@lab.vn"
    assert [r.local_id for r in svc.records("dataset")] == ["shelf-v3"] and svc.records("robot") == []


def test_dataset_without_studio_json_needs_a_chosen_task(env):
    svc, hub, *_ = env
    repo = make_dataset(hub, "teleop")
    p = svc.inspect(ImportInspectRequest(kind="dataset", repo=repo), email=None)
    assert p.task_id is None and p.linked_from == "none" and not p.can_import
    assert "meta/studio.json" in p.missing_link and checks(p)["K1"] == "none"
    p = svc.inspect(ImportInspectRequest(kind="dataset", repo=repo, task_id=TASK), email=None)
    assert p.linked_from == "chosen" and p.can_import and checks(p)["K1"] == "pass"
    with pytest.raises(StudioConflictError, match="chọn tác vụ"):
        svc.run(ImportRequest(kind="dataset", repo=repo, commit=SHA, data_consent=True), email=None)


def test_k1_blocks_dataset_of_another_robot(env):
    svc, hub, *_ = env
    so101 = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
    repo = make_dataset(hub, "so101-cube", joints=so101, cams=("front",), origin={"task_id": TASK, "split": "train"})
    p = svc.inspect(ImportInspectRequest(kind="dataset", repo=repo), email=None)
    k1 = next(c for c in p.checks if c.key == "K1")
    assert k1.result == "fail" and "wrist" in k1.detail and not p.can_import
    assert p.checks[0].result == "fail"  # chặn đứng đầu
    with pytest.raises(StudioConflictError, match="Dataset ↔ robot"):
        svc.run(ImportRequest(kind="dataset", repo=repo, commit=SHA, data_consent=True), email=None)


def test_without_assets_root_k1_compares_dimensions_only(env):
    svc, hub, paths, reader, tmp = env
    bare = HfImportService(dataclasses.replace(paths, assets_root=None), reader, svc.manager, svc.index,
                           db_path=tmp / "access2.db", resolve=hub.resolve, read_file=hub.read, download=hub.download)
    repo = make_dataset(hub, "dims", origin={"task_id": TASK, "split": "train"})
    k1 = next(c for c in bare.inspect(ImportInspectRequest(kind="dataset", repo=repo), email=None).checks if c.key == "K1")
    assert k1.result == "warn" and "chỉ so được số chiều" in k1.detail


def test_robot_import_blocked_when_server_has_no_design_folder(env):
    svc, hub, paths, reader, tmp = env
    bare = HfImportService(dataclasses.replace(paths, assets_root=None), reader, svc.manager, svc.index,
                           db_path=tmp / "access3.db", resolve=hub.resolve, read_file=hub.read, download=hub.download)
    p = bare.inspect(ImportInspectRequest(kind="robot", repo=make_robot(hub, "fr3-nodesign", version=3)), email=None)
    assert not p.can_import and "Máy chủ chưa có nơi lưu robot" in {c.short for c in p.checks}


def test_single_image_key_counts_as_camera(env):
    svc, hub, *_ = env
    repo = make_dataset(hub, "one-cam", cams=())
    info_path = hub.base / repo / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    info["features"]["observation.image"] = {"dtype": "image", "shape": [96, 96, 3]}
    write_json(info_path, info)
    p = svc.inspect(ImportInspectRequest(kind="dataset", repo=repo, task_id=TASK), email=None)
    assert "1 camera" in p.summary


def test_k3_dataset_overlapping_test_scenario_blocks_dev_warns(env):
    svc, hub, paths, *_ = env
    for split, base in (("test", 2_000_000), ("dev", 1_000_000)):
        write_json(paths.data_root / "benchmarks" / TASK / "v1" / split / "manifest.json",
                   {"version": "v1", "split": split, "suites": ["E01"], "seed_base": base})
    test_hit = make_dataset(hub, "bad-seeds", origin={"task_id": TASK, "split": "train", "seed_first": 1_999_000,
                                                      "seed_last": 2_000_499})
    p = svc.inspect(ImportInspectRequest(kind="dataset", repo=test_hit), email=None)
    assert checks(p)["K3"] == "fail" and "v1 test (500 cảnh)" in next(c.detail for c in p.checks if c.key == "K3")
    dev_hit = make_dataset(hub, "dev-seeds", origin={"task_id": TASK, "split": "train", "seed_first": 1_000_000,
                                                     "seed_last": 1_000_119})
    p = svc.inspect(ImportInspectRequest(kind="dataset", repo=dev_hit), email=None)
    assert checks(p)["K3"] == "warn" and p.can_import
    no_seeds = make_dataset(hub, "no-seeds", origin={"task_id": TASK, "split": "train"})
    p = svc.inspect(ImportInspectRequest(kind="dataset", repo=no_seeds), email=None)
    assert checks(p)["K3"] == "warn" and "chưa biết phạm vi" in next(c.detail for c in p.checks if c.key == "K3")


def test_every_block_has_a_short_phrase_for_the_summary(env):
    svc, hub, *_ = env
    so101 = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
    repo = make_dataset(hub, "dual_orca_pick_v1", joints=so101, cams=("front",), origin={"task_id": TASK, "split": "train"})
    p = svc.inspect(ImportInspectRequest(kind="dataset", repo=repo), email=None)
    blocks = [c for c in p.checks if c.result == "fail"]
    assert len(blocks) == 2 and all(c.short for c in blocks)
    assert {c.short for c in blocks} == {"App đã có dataset dual_orca_pick_v1", "Dataset không khớp robot của tác vụ"}
    assert all(c.short is None for c in p.checks if c.result != "fail")


def test_dataset_name_taken_blocks(env):
    svc, hub, *_ = env
    repo = make_dataset(hub, "dual_orca_pick_v1", origin={"task_id": TASK, "split": "train"})
    p = svc.inspect(ImportInspectRequest(kind="dataset", repo=repo), email=None)
    assert checks(p)["Tên dataset"] == "fail" and not p.can_import


def test_repo_without_identifying_file_is_rejected(env):
    svc, hub, *_ = env
    hub.repo("lab/empty").joinpath("README.md").write_text("x", encoding="utf-8")
    with pytest.raises(StudioInvalidError, match="meta/info.json"):
        svc.inspect(ImportInspectRequest(kind="dataset", repo="lab/empty"), email=None)
    with pytest.raises(StudioInvalidError, match="Không thấy kho"):
        svc.inspect(ImportInspectRequest(kind="dataset", repo="lab/missing"), email=None)


# ------------------------------------------------------------------------------------------------ kịch bản
def test_scenario_import_checks_and_places_version(env):
    svc, hub, paths, *_ = env
    repo = make_scenario(hub, "scen-v4")
    p = svc.inspect(ImportInspectRequest(kind="scenario", repo=repo), email=None)
    assert p.local_id == "v4/test" and p.task_id == TASK
    assert checks(p)["K2"] == "pass" and checks(p)["K4"] == "pass" and checks(p)["K3"] == "pass" and p.can_import
    svc.run(ImportRequest(kind="scenario", repo=repo, commit=SHA, data_consent=True), email=None)
    assert (paths.data_root / "benchmarks" / TASK / "v4" / "test" / "scenes" / "E01.jsonl").is_file()
    p = svc.inspect(ImportInspectRequest(kind="scenario", repo=repo), email=None)
    assert checks(p)["Phiên bản"] == "fail"  # phiên bản không ghi đè


def test_scenario_blocks_on_other_sim_and_robot_and_train_overlap(env):
    svc, hub, *_ = env
    seeds = make_dataset(hub, "shelf-train", origin={"task_id": TASK, "split": "train", "seed_first": 2_090_000,
                                                     "seed_last": 2_090_100})
    svc.run(ImportRequest(kind="dataset", repo=seeds, commit=SHA, data_consent=True), email=None)
    repo = make_scenario(hub, "scen-bad", sim_version="m1+fc2+sim1+old", embodiment="so101_follower@2")
    p = svc.inspect(ImportInspectRequest(kind="scenario", repo=repo), email=None)
    assert checks(p)["K4"] == "fail" and checks(p)["K2"] == "fail" and checks(p)["K3"] == "fail"
    assert not p.can_import


def test_scenario_missing_fields_warn(env):
    svc, hub, *_ = env
    repo = make_scenario(hub, "scen-old", split="dev", seed_base=1_090_000)
    m = json.loads((hub.base / repo / "manifest.json").read_text())
    for k in ("embodiment", "sim_version"):
        m.pop(k)
    write_json(hub.base / repo / "manifest.json", m)
    p = svc.inspect(ImportInspectRequest(kind="scenario", repo=repo), email=None)
    assert checks(p)["K2"] == "warn" and checks(p)["K4"] == "warn" and p.can_import


# ------------------------------------------------------------------------------------------------ robot
def make_robot(hub: FakeHub, name: str, *, version=2, urdf=True, usd=False) -> str:
    repo = f"lab/{name}"
    d = hub.repo(repo)
    emb = json.loads((FRANKA / "embodiment.yaml").read_text(encoding="utf-8"))
    emb["version"] = version
    if usd:
        emb["usd"] = "fr3.usd"
        (d / "fr3.usd").write_text("#usda 1.0\n", encoding="utf-8")
    write_json(d / "embodiment.yaml", emb)
    if urdf:
        shutil.copy(FRANKA / "franka_fr3.urdf", d / "franka_fr3.urdf")
    return repo


def test_robot_same_version_blocks_new_version_imports(env):
    svc, hub, paths, reader, _ = env
    p = svc.inspect(ImportInspectRequest(kind="robot", repo=make_robot(hub, "fr3-v1", version=1)), email=None)
    assert checks(p)["So với robot đang có"] == "fail"
    repo = make_robot(hub, "fr3-v2", version=2)
    p = svc.inspect(ImportInspectRequest(kind="robot", repo=repo), email=None)
    assert p.title == "franka_fr3_gripper_isaac@2" and checks(p)["So với robot đang có"] == "pass"
    assert checks(p)["Đủ file robot"] == "warn" and p.can_import  # chưa có USD
    rec = svc.run(ImportRequest(kind="robot", repo=repo, commit=SHA, data_consent=True), email=None)
    robot = reader.get_robot(rec.local_id)
    assert robot is not None and robot.robot.embodiment["version"] == 2
    assert (paths.design / rec.local_id / "franka_fr3.urdf").is_file()


def test_robot_without_urdf_blocks(env):
    svc, hub, *_ = env
    p = svc.inspect(ImportInspectRequest(kind="robot", repo=make_robot(hub, "fr3-nourdf", urdf=False)), email=None)
    assert checks(p)["Đủ file robot"] == "fail" and not p.can_import


# ------------------------------------------------------------------------------------------------ API
def _client(svc, tmp_path, *, admin: bool):
    app = FastAPI()
    app.include_router(router, prefix="/api")
    app.dependency_overrides[get_hf_importer] = lambda: svc
    app.dependency_overrides[get_access_guard] = lambda: AccessService(tmp_path / "access-api.db")
    app.dependency_overrides[get_identity] = lambda: Identity(mode="cloudflare", email="ks@lab.vn",
                                                             role="engineer", admin=admin)
    return TestClient(app)


def test_api_robot_and_scenario_are_admin_only_dataset_is_not(env):
    svc, hub, *_, tmp = env
    engineer = _client(svc, tmp, admin=False)
    r = engineer.post("/api/imports/inspect", json={"kind": "robot", "repo": make_robot(hub, "fr3-x")})
    assert r.status_code == 403 and "Chỉ admin" in r.json()["detail"]
    r = engineer.post("/api/imports/inspect", json={"kind": "scenario", "repo": make_scenario(hub, "scen-x")})
    assert r.status_code == 403
    repo = make_dataset(hub, "shelf-api", origin={"task_id": TASK, "split": "train"})
    r = engineer.post("/api/imports/inspect", json={"kind": "dataset", "repo": repo})
    assert r.status_code == 200 and r.json()["commit"] == SHA
    r = engineer.post("/api/imports", json={"kind": "dataset", "repo": repo, "commit": SHA, "data_consent": True})
    assert r.status_code == 201 and r.json()["local_id"] == "shelf-api"
    assert engineer.get("/api/imports?kind=dataset").json()[0]["repo"] == repo


def test_api_blocked_import_is_409(env):
    svc, hub, *_, tmp = env
    admin = _client(svc, tmp, admin=True)
    repo = make_robot(hub, "fr3-dup", version=1)
    r = admin.post("/api/imports", json={"kind": "robot", "repo": repo, "commit": SHA, "data_consent": True})
    assert r.status_code == 409 and "đã có" in r.json()["detail"]
    r = admin.post("/api/imports/inspect", json={"kind": "dataset", "repo": "not a repo"})
    assert r.status_code == 422


# ------------------------------------------------------------------------------------------------ checkpoint
def make_checkpoint(hub: FakeHub, name: str, *, mtype="act", dim=8, cams=("front", "wrist"), dataset=None,
                    steps=20_000, weights=True) -> str:
    repo = f"lab/{name}"
    d = hub.repo(repo)
    inp = {"observation.state": {"type": "STATE", "shape": [dim]}}
    inp |= {f"observation.images.{c}": {"type": "VISUAL", "shape": [3, 240, 320]} for c in cams}
    write_json(d / "config.json", {"type": mtype, "input_features": inp,
                                   "output_features": {"action": {"type": "ACTION", "shape": [dim]}}})
    if dataset is not None:
        write_json(d / "train_config.json", {"dataset": {"repo_id": f"lab/{dataset}"}, "steps": steps})
    if weights:
        (d / "model.safetensors").write_bytes(b"\0" * 16)
    (d / "README.md").write_text("model card", encoding="utf-8")
    return repo


@pytest.fixture
def ckpt_env(env):
    """Lab có sẵn dataset shelf-v3 của tác vụ (robot franka_fr3) để checkpoint gắn vào."""
    svc, hub, *_ = env
    repo = make_dataset(hub, "shelf-v3", origin={"task_id": TASK, "split": "train", "seed_first": 40_000,
                                                 "seed_last": 41_999})
    svc.run(ImportRequest(kind="dataset", repo=repo, commit=SHA, data_consent=True), email=None)
    return env


def test_checkpoint_preview_links_task_through_lab_dataset_from_train_config(ckpt_env):
    svc, hub, *_ = ckpt_env
    repo = make_checkpoint(hub, "act-shelf", dataset="shelf-v3")
    p = svc.inspect(ImportInspectRequest(kind="checkpoint", repo=repo), email=None)
    assert p.task_id == TASK and p.linked_from == "metadata" and p.dataset_id == "shelf-v3"
    assert p.robot_id == "franka_fr3" and p.local_id == "hf_act-shelf/020000"
    assert checks(p)["K1"] == "pass" and checks(p)["Dataset huấn luyện"] == "pass" and p.can_import


def test_checkpoint_import_places_like_a_submission_and_indexes(ckpt_env):
    svc, hub, paths, reader, _ = ckpt_env
    repo = make_checkpoint(hub, "act-shelf", dataset="shelf-v3")
    rec = svc.run(ImportRequest(kind="checkpoint", repo=repo, commit=SHA, data_consent=True), email="ks@lab.vn")
    pm = paths.outputs / "hf_act-shelf" / "checkpoints" / "020000" / "pretrained_model"
    assert sorted(f.name for f in pm.iterdir()) == ["config.json", "model.safetensors", "train_config.json"]  # README bị bỏ
    assert json.loads((paths.outputs / "hf_act-shelf" / "HF_IMPORTED.json").read_text())["commit"] == SHA
    model = reader.get_model("hf_act-shelf/020000")
    assert model is not None and model.model.dataset_id == "shelf-v3" and model.model.robot_id == "franka_fr3"
    assert rec.local_id == "hf_act-shelf/020000" and [r.local_id for r in svc.records("checkpoint")] == [rec.local_id]
    assert not (paths.outputs / ".incoming").exists()


def test_checkpoint_trained_elsewhere_links_a_chosen_task_without_dataset(ckpt_env):
    """Train ở máy khác trên dữ liệu lab không có: chọn tác vụ là nhập được; robot ghi thẳng cho index."""
    svc, hub, paths, reader, _ = ckpt_env
    repo = make_checkpoint(hub, "act-local", dataset="my_local_mix")
    p = svc.inspect(ImportInspectRequest(kind="checkpoint", repo=repo), email=None)
    assert p.task_id is None and not p.can_import and "Chọn tác vụ" in p.missing_link
    assert checks(p)["K1"] == "none" and checks(p)["Dataset huấn luyện"] == "none"
    p = svc.inspect(ImportInspectRequest(kind="checkpoint", repo=repo, task_id=TASK), email=None)
    assert p.linked_from == "chosen" and p.can_import and p.dataset_id is None and p.robot_id == "franka_fr3"
    ds_check = next(c for c in p.checks if c.title == "Dataset huấn luyện")
    assert ds_check.result == "warn" and "my_local_mix" in ds_check.detail
    with pytest.raises(StudioConflictError, match="chọn tác vụ"):
        svc.run(ImportRequest(kind="checkpoint", repo=repo, commit=SHA, data_consent=True), email=None)
    svc.run(ImportRequest(kind="checkpoint", repo=repo, commit=SHA, task_id=TASK, data_consent=True), email=None)
    model = reader.get_model("hf_act-local/020000")
    # train_config.json ghi dataset ở máy khác: không gắn (cổng 1 không đi tìm một dataset lab không có)
    assert model.model.dataset_id is None and model.model.robot_id == "franka_fr3"
    train = json.loads((paths.results / "train_hf_act-local.json").read_text())
    assert train["task"] == TASK and train["robot"] == "franka_fr3" and train["dataset"] is None


@pytest.mark.parametrize(("name", "dataset", "task", "want_ds"), [("act-shelf", "shelf-v3", None, "shelf-v3"),
                                                                  ("act-local", "my_local_mix", TASK, None)])
def test_checkpoint_record_meta_rebuilds_model_without_files(ckpt_env, name, dataset, task, want_ds):
    """Máy chủ không giữ file weight (prod): model dựng lại từ bản ghi nhập, đủ số chiều và camera cho cổng 1,
    và chỉ gắn dataset mà checkpoint thật sự train trên đó (không đoán theo tác vụ)."""
    svc, hub, paths, reader, _ = ckpt_env
    repo = make_checkpoint(hub, name, dataset=dataset)
    rec = svc.run(ImportRequest(kind="checkpoint", repo=repo, commit=SHA, task_id=task, data_consent=True),
                  email=None)
    assert rec.meta["state_dim"] == 8 and rec.meta["cameras"] == ["front", "wrist"]
    assert svc.records("checkpoint")[0].meta == rec.meta
    shutil.rmtree(paths.outputs / f"hf_{name}")
    (paths.results / f"train_hf_{name}.json").unlink()
    svc.index.hf_records = svc.records
    svc.index.reindex()
    m = reader.get_model(f"hf_{name}/020000").model
    assert (m.model_type, m.state_dim, m.action_dim, m.cameras) == ("act", 8, 8, ["front", "wrist"])
    assert m.dataset_id == want_ds and m.robot_id == "franka_fr3"


def test_record_table_from_before_meta_gets_the_column(env):
    svc, hub, paths, reader, tmp_path = env
    db = tmp_path / "old-access.db"
    with sqlite3.connect(db) as con:
        con.execute("CREATE TABLE hf_import (kind TEXT NOT NULL, local_id TEXT NOT NULL, repo TEXT NOT NULL,"
                    " commit_sha TEXT NOT NULL, task_id TEXT, embodiment TEXT, imported_by TEXT,"
                    " imported_at TEXT NOT NULL, checks TEXT NOT NULL, PRIMARY KEY (kind, local_id))")
        con.execute("INSERT INTO hf_import VALUES ('checkpoint','hf_old/000100','lab/old',?,NULL,NULL,NULL,"
                    "'2026-12-01T00:00:00','[]')", (SHA,))
    old = HfImportService(paths, reader, svc.manager, svc.index, db_path=db)
    assert [r.meta for r in old.records()] == [{}]


def test_checkpoint_blocks_on_robot_mismatch_missing_weights_and_taken_run(ckpt_env):
    svc, hub, paths, *_ = ckpt_env
    p = svc.inspect(ImportInspectRequest(kind="checkpoint", repo=make_checkpoint(
        hub, "wrong-arm", dim=6, cams=("front",), dataset="shelf-v3")), email=None)
    assert checks(p)["K1"] == "fail" and "wrist" in next(c.detail for c in p.checks if c.key == "K1")
    p = svc.inspect(ImportInspectRequest(kind="checkpoint", repo=make_checkpoint(
        hub, "no-weights", dataset="shelf-v3", weights=False)), email=None)
    assert checks(p)["Đủ file checkpoint"] == "fail" and not p.can_import
    p = svc.inspect(ImportInspectRequest(kind="checkpoint", repo=make_checkpoint(
        hub, "pi", mtype="pi0", dataset="shelf-v3")), email=None)
    assert checks(p)["Loại model"] == "warn" and p.can_import
    (paths.outputs / "hf_pi").mkdir(parents=True)
    p = svc.inspect(ImportInspectRequest(kind="checkpoint", repo="lab/pi"), email=None)
    assert checks(p)["Tên checkpoint"] == "fail" and all(c.short for c in p.checks if c.result == "fail")


# ------------------------------------------------------------------------------------------------ quy định dữ liệu
def test_repo_outside_project_org_needs_data_consent_and_records_it(ckpt_env):
    svc, hub, *_ = ckpt_env
    repo = make_checkpoint(hub, "act-shelf", dataset="shelf-v3")
    assert svc.inspect(ImportInspectRequest(kind="checkpoint", repo=repo), email=None).needs_consent
    with pytest.raises(StudioInvalidError, match="xác nhận quyền"):
        svc.run(ImportRequest(kind="checkpoint", repo=repo, commit=SHA), email="ks@lab.vn")
    rec = svc.run(ImportRequest(kind="checkpoint", repo=repo, commit=SHA, data_consent=True), email="ks@lab.vn")
    consent = next(c for c in rec.checks if c.title == "Quyền dữ liệu")
    assert consent.result == "pass" and "ks@lab.vn" in consent.detail and "GraspTransfer" in consent.detail
    assert any(c.title == "Quyền dữ liệu" for c in svc.records("checkpoint")[0].checks)


def test_repo_in_project_org_needs_no_consent(ckpt_env):
    svc, hub, *_ = ckpt_env
    repo = "aia-k5-t005-grasp-transfer/act-shelf"
    shutil.copytree(hub.base / make_checkpoint(hub, "act-shelf", dataset="shelf-v3"), hub.base / repo)
    assert not svc.inspect(ImportInspectRequest(kind="checkpoint", repo=repo), email=None).needs_consent
    rec = svc.run(ImportRequest(kind="checkpoint", repo=repo, commit=SHA), email=None)
    assert not any(c.title == "Quyền dữ liệu" for c in rec.checks)


def test_backfill_fills_meta_for_checkpoints_imported_before_the_column(ckpt_env):
    """Bản ghi cũ không có meta: đọc lại config.json ở commit đã ghim; chỉ xem thì không ghi, chạy lại thì bỏ qua."""
    from src.services.hf_import import backfill_checkpoint_meta

    svc, hub, *_ = ckpt_env
    svc.run(ImportRequest(kind="checkpoint", repo=make_checkpoint(hub, "act-shelf", dataset="shelf-v3"), commit=SHA,
                          data_consent=True), email=None)
    svc.run(ImportRequest(kind="checkpoint", repo=make_checkpoint(hub, "gone", dataset="shelf-v3"), commit=SHA,
                          data_consent=True), email=None)
    with svc._db.session() as con:
        con.execute("UPDATE hf_import SET meta=NULL WHERE kind='checkpoint'")
    (hub.base / "lab/gone" / "config.json").unlink()  # kho bị sửa / mất file: báo lỗi dòng đó, không chặn dòng khác

    def run(apply):
        return dict(backfill_checkpoint_meta(svc._db, token=None, apply=apply, resolve=hub.resolve, read_file=hub.read))

    dry = run(False)
    assert dry["hf_act-shelf/020000"]["state_dim"] == 8 and dry["hf_act-shelf/020000"]["dataset_id"] == "shelf-v3"
    assert isinstance(dry["hf_gone/020000"], str)
    assert all(r.meta == {} for r in svc.records("checkpoint"))
    run(True)
    svc.refresh()  # backfill ghi thẳng vào bảng, không qua service: cache 30 s chưa biết
    meta = {r.local_id: r.meta for r in svc.records("checkpoint")}
    assert meta["hf_act-shelf/020000"]["cameras"] == ["front", "wrist"] and meta["hf_gone/020000"] == {}
    assert list(run(True)) == ["hf_gone/020000"]


def test_checkpoint_folder_finds_the_step_in_older_repo_layouts():
    from src.services.hf_import import _checkpoint_folder

    assert _checkpoint_folder({"config.json": 1, "model.safetensors": 1}, "020000") == ""
    tree = {f"outputs/run-001/checkpoints/{s}/pretrained_model/config.json": 1 for s in ("010000", "020000", "last")}
    assert _checkpoint_folder(tree, "020000") == "outputs/run-001/checkpoints/020000/pretrained_model/"
    assert _checkpoint_folder({"040000/pretrained_model/config.json": 1}, "040000") == "040000/pretrained_model/"
    assert _checkpoint_folder({"040000/pretrained_model/config.json": 1}, "000000") == "040000/pretrained_model/"
    assert _checkpoint_folder(tree, "030000") is None and _checkpoint_folder({"README.md": 1}, "1") is None


# ------------------------------------------------------------------------------------------------ GR00T gốc, bộ case FR2
def make_groot(hub: FakeHub, name: str, *, dim=8, cams=("front", "wrist"), step=20_000, shards=2, drop_shard=False,
               bundle: str | None = None) -> str:
    """Thư mục checkpoint-<step> của Isaac-GR00T như kho trên Hugging Face: không có config.json, chỉ experiment_cfg/."""
    repo = f"lab/{name}"
    d = hub.repo(repo)
    names = [f"model-{i:05d}-of-{shards:05d}.safetensors" for i in range(1, shards + 1)]
    write_json(d / "model.safetensors.index.json", {"weight_map": {f"w{i}": n for i, n in enumerate(names)}})
    for n in names[: -1 if drop_shard else None]:
        (d / n).write_bytes(b"\0" * 8)
    write_json(d / "processor_config.json", {"processor_kwargs": {"modality_configs": {"new_embodiment": {
        "video": {"modality_keys": list(cams)}, "action": {"delta_indices": list(range(16))}}}}})
    write_json(d / "statistics.json", {"new_embodiment": {"state": {"joints": {"min": [0.0] * dim}},
                                                          "action": {"joints": {"min": [0.0] * dim}}}})
    write_json(d / "trainer_state.json", {"global_step": step})
    write_json(d / "experiment_cfg" / "final_model_config.json", {"model_type": "Gr00tN1d7", "action_horizon": 40})
    (d / "README.md").write_text("model card", encoding="utf-8")
    if bundle:
        (d / "bundle").mkdir()
        (d / "bundle" / bundle).write_bytes(b"PK")
    return repo


def test_native_groot_checkpoint_imports_as_lab_run_with_its_bundle(env):
    svc, hub, paths, reader, _ = env
    repo = make_groot(hub, "groot-shop", bundle="groot-shop.zip")
    p = svc.inspect(ImportInspectRequest(kind="checkpoint", repo=repo, task_id=TASK), email=None)
    assert p.local_id == "hf_groot-shop/020000" and "groot" in p.title
    assert checks(p)["K1"] == "pass" and checks(p)["Đủ file checkpoint"] == "pass"
    assert checks(p)["Loại model"] == "pass" and p.can_import
    rec = svc.run(ImportRequest(kind="checkpoint", repo=repo, commit=SHA, task_id=TASK, data_consent=True), email=None)
    assert (rec.meta["model_type"], rec.meta["state_dim"], rec.meta["chunk_size"]) == ("groot", 8, 16)
    assert rec.meta["bundles"] == ["groot-shop.zip"]
    ck = paths.outputs / "hf_groot-shop" / "checkpoint-020000"
    assert (ck / "experiment_cfg" / "final_model_config.json").is_file() and not (ck / "README.md").exists()
    assert (paths.data_root / "bundles" / "groot-shop.zip").is_file()
    m = reader.get_model("hf_groot-shop/020000").model
    assert (m.model_type, m.state_dim, m.action_dim, m.cameras, m.robot_id) == (
        "groot", 8, 8, ["front", "wrist"], "franka_fr3")
    p = svc.inspect(ImportInspectRequest(kind="checkpoint", repo=repo, task_id=TASK), email=None)
    assert checks(p)["Tên checkpoint"] == "fail" and checks(p)["Bundle ONNX"] == "fail"


def test_native_groot_blocks_on_missing_shard_and_warns_without_bundle(env):
    svc, hub, *_ = env
    p = svc.inspect(ImportInspectRequest(kind="checkpoint", repo=make_groot(hub, "g-broken", drop_shard=True),
                                         task_id=TASK), email=None)
    assert checks(p)["Đủ file checkpoint"] == "fail" and not p.can_import
    assert checks(p)["Loại model"] == "warn"  # không kèm bundle ONNX
    p = svc.inspect(ImportInspectRequest(kind="checkpoint", repo=make_groot(hub, "g-wide", dim=46), task_id=TASK),
                    email=None)
    assert checks(p)["K1"] == "fail"


def make_fr2_cases(hub: FakeHub, name: str, files=("fr2_a.json",), *, schema="shop2-fr2-cases/1") -> str:
    repo = f"lab/{name}"
    d = hub.repo(repo)
    for f in files:
        write_json(d / "cases" / f, {"schema": schema, "scene": {"layout": "half"},
                                     "cases": [{"id": "s0", "kind": "single"}, {"id": "c0", "kind": "chain"}]})
    return repo


def test_fr2_case_repo_imports_into_eval_for_shop2(env):
    svc, hub, paths, *_ = env
    repo = make_fr2_cases(hub, "shop2-fr2", files=("fr2_a.json", "fr2_b.json"))
    p = svc.inspect(ImportInspectRequest(kind="scenario", repo=repo), email=None)
    assert p.local_id == "fr2/shop2-fr2" and p.task_id == "shop2" and p.linked_from == "metadata"
    assert "2 bộ case · 2 single · 2 chain" in p.summary and checks(p)["Đủ file cảnh"] == "pass" and p.can_import
    svc.run(ImportRequest(kind="scenario", repo=repo, commit=SHA, data_consent=True), email=None)
    assert sorted(f.name for f in (paths.data_root / "eval").iterdir()) == ["fr2_a.json", "fr2_b.json"]
    assert checks(svc.inspect(ImportInspectRequest(kind="scenario", repo=repo), email=None))["Tên bộ case"] == "fail"


def test_fr2_cases_with_wrong_schema_or_other_task_block(env):
    svc, hub, *_ = env
    p = svc.inspect(ImportInspectRequest(kind="scenario", repo=make_fr2_cases(hub, "bad", schema="x")), email=None)
    assert checks(p)["Đủ file cảnh"] == "fail" and not p.can_import
    p = svc.inspect(ImportInspectRequest(kind="scenario", repo=make_fr2_cases(hub, "other"), task_id=TASK), email=None)
    assert checks(p)["Tác vụ chạy được kịch bản"] == "fail"


def test_robot_id_from_embodiment_robot_id_field(env):
    """embodiment.yaml ghi robot_id (id tác vụ trỏ tới) thì robot nhập mang id đó, không phải id embodiment dài của sim."""
    svc, hub, *_ = env
    d = hub.repo("lab/robot-pantilt")
    shutil.copy(FRANKA / "franka_fr3.urdf", d / "arm.urdf")
    emb = {"id": "yellowarm_two_orca_u8_as5047p_pan_tilt", "robot_id": "yellowarm_orca_dual_u8_pantilt", "version": 1,
           "urdf": "arm.urdf", "joint_groups": {"arm": ["fr3_joint1"]}, "cameras": {"camera1": "head"},
           "control_hz": 25}
    (d / "embodiment.yaml").write_text(json.dumps(emb), encoding="utf-8")
    p = svc.inspect(ImportInspectRequest(kind="robot", repo="lab/robot-pantilt"), email=None)
    assert p.local_id == "yellowarm_orca_dual_u8_pantilt"


def test_checkpoint_task_reads_import_records_and_caches(monkeypatch):
    """`checkpoint_task`: tác vụ của checkpoint đã nhập, đọc bảng `hf_import` một lần cho nhiều lần hỏi."""
    from types import SimpleNamespace

    from src.services.hf_import import HfImportService

    calls = []
    svc = HfImportService.__new__(HfImportService)

    def records(kind=None):
        calls.append(kind)
        return [SimpleNamespace(local_id="a/020000", task_id="shelfpicking_local_data"),
                SimpleNamespace(local_id="b/010000", task_id=None)]

    monkeypatch.setattr(svc, "records", records)
    assert svc.checkpoint_task("a/020000") == "shelfpicking_local_data"
    assert svc.checkpoint_task("b/010000") is None
    assert svc.checkpoint_task("missing") is None
    assert calls == ["checkpoint"]


def test_records_are_cached_and_a_local_import_is_seen_at_once(env):
    """Kiểm tra tĩnh hỏi bảng nhập cho từng checkpoint: đọc bảng một lần trong 30 s, nhưng lượt nhập của máy này hiện ngay."""
    svc, hub, *_ = env
    reads = []
    real = svc._read_records
    svc._read_records = lambda kind: reads.append(kind) or real(kind)
    assert svc.records("dataset") == [] and svc.records("dataset") == []
    assert reads == ["dataset"]
    repo = make_dataset(hub, "shelf-v3", origin={"task_id": TASK, "split": "train", "seed_first": 40_000,
                                                 "seed_last": 41_999})
    svc.run(ImportRequest(kind="dataset", repo=repo, commit=SHA, data_consent=True), email="ks@lab.vn")
    assert [r.local_id for r in svc.records("dataset")] == ["shelf-v3"]
