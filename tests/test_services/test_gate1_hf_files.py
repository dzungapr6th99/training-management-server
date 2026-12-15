"""Kiểm tra tĩnh với checkpoint chỉ có trên Hugging Face (`model.path` = `hf:<repo>@<commit>`).

Hugging Face là bản giả trong bộ nhớ: không gọi mạng. Kiểm: tải đúng file nhỏ (không tải trọng số), kho phẳng và kho lồng
`<step>/pretrained_model/`, dataset lấy từ train_config.json, các mục trước đây bị bỏ qua nay có kết luận thật, lỗi mạng chỉ
làm mục đó tạm bỏ qua.
"""

from __future__ import annotations

import json
from pathlib import Path

from src.models.review import ModelMeta
from src.services.gate1_service import MetadataGate1Checker
from src.services.hf_files import HfSmallFiles, parse_hf_path
from tests.test_services.test_normalizer_check import FILE, write_safetensors

COMMIT = "a" * 40
DS_COMMIT = "b" * 40
STATS = {"observation.state": {"mean": [0.1, 0.2], "std": [0.5, 0.25], "min": [-1, -1], "max": [1, 1]},
         "action": {"mean": [1.0, 2.0], "std": [0.4, 0.8], "min": [-1, -1], "max": [1, 1]}}
INFO = {"features": {"observation.state": {"dtype": "float32", "shape": [2], "names": ["j0", "j1"]},
                     "action": {"dtype": "float32", "shape": [2]},
                     "observation.images.front": {"dtype": "video", "shape": [240, 320, 3]}}}
CONFIG = {"type": "act", "input_features": {"observation.state": {"type": "STATE", "shape": [2]},
                                            "observation.images.front": {"type": "VISUAL", "shape": [3, 240, 320]}},
          "output_features": {"action": {"type": "ACTION", "shape": [2]}}}


class FakeHub:
    """Kho giả: {repo: {đường dẫn: bytes}}; đếm lần tải để kiểm không tải trọng số."""

    def __init__(self, tmp: Path, prefix: str = "", dataset_in_config: bool = True, std=(0.5, 0.25)):
        norm = tmp / "norm.safetensors"
        write_safetensors(norm, {"observation.state.mean": [0.1, 0.2], "observation.state.std": list(std),
                                 "action.mean": [1.0, 2.0], "action.std": [0.4, 0.8]})
        tcfg = {"dataset": {"repo_id": "org/ds", "revision": None}} if dataset_in_config else {"dataset": {}}
        self.repos = {
            "org/ckpt": {f"{prefix}config.json": json.dumps(CONFIG).encode(),
                         f"{prefix}train_config.json": json.dumps(tcfg).encode(),
                         f"{prefix}model.safetensors": b"WEIGHTS",
                         f"{prefix}{FILE}": norm.read_bytes(), ".gitattributes": b""},
            "org/ds": {"meta/info.json": json.dumps(INFO).encode(), "meta/stats.json": json.dumps(STATS).encode()},
        }
        self.downloaded: list[str] = []
        self.fail = False

    def list_files(self, repo, revision, repo_type):
        if self.fail:
            raise ConnectionError("mất mạng")
        return list(self.repos[repo])

    def download(self, repo, filename, revision, repo_type, local_dir: Path) -> Path:
        if self.fail:
            raise ConnectionError("mất mạng")
        self.downloaded.append(filename)
        out = local_dir / filename
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(self.repos[repo][filename])
        return out

    def sha(self, repo, revision, repo_type):
        return DS_COMMIT

    def files(self, root: Path) -> HfSmallFiles:
        return HfSmallFiles(root, list_files=self.list_files, download=self.download, resolve_sha=self.sha,
                            background=False)


class Reader:
    def __init__(self, model: ModelMeta):
        self.model = model

    def list_models(self):
        return [self.model]

    def get_model(self, mid):
        return self.model if mid == self.model.id else None

    def get_robot(self, rid):
        return None

    def get_dataset(self, did):
        return None


def _model() -> ModelMeta:
    return ModelMeta(id="hf_ckpt/020000", state_dim=2, action_dim=2, cameras=["front"], path=f"hf:org/ckpt@{COMMIT}")


def _checks(tmp_path, hub: FakeHub) -> dict:
    checker = MetadataGate1Checker(Reader(_model()), data_root=tmp_path / "data", hf_files=hub.files(tmp_path / "c"))
    res = checker.check("hf_ckpt/020000")
    return {c.name: c for c in res.checks} | {"_result": res}


def test_parse_hf_path():
    assert parse_hf_path(f"hf:org/repo-1@{COMMIT}") == ("org/repo-1", COMMIT)
    assert parse_hf_path("outputs/run/checkpoints/020000/pretrained_model") is None
    assert parse_hf_path(None) is None


def test_hf_checkpoint_gets_real_verdicts_instead_of_skips(tmp_path):
    hub = FakeHub(tmp_path)
    c = _checks(tmp_path, hub)
    for name in ("dataset_stats", "dataset_current", "image_resolution", "state_variance", "stats_fingerprint"):
        assert c[name].status == "pass", (name, c[name].reason)
    assert "org/ds" in c["dataset_current"].reason and "Hugging Face" in c["dataset_current"].reason
    assert c["_result"].dataset_id == "org/ds"
    assert "model.safetensors" not in hub.downloaded  # không bao giờ tải trọng số


def test_nested_repo_layout_is_found(tmp_path):
    c = _checks(tmp_path, FakeHub(tmp_path, prefix="020000/pretrained_model/"))
    assert c["state_variance"].status == "pass" and c["stats_fingerprint"].status == "pass"


def test_fingerprint_catches_checkpoint_normalized_with_other_stats(tmp_path):
    c = _checks(tmp_path, FakeHub(tmp_path, std=(0.9, 0.25)))
    assert c["stats_fingerprint"].status == "warn"


def test_without_train_dataset_variance_still_runs_and_skip_says_why(tmp_path):
    c = _checks(tmp_path, FakeHub(tmp_path, dataset_in_config=False))
    assert c["state_variance"].status == "pass"
    assert c["stats_fingerprint"].status == "skip" and "train_config.json" in c["stats_fingerprint"].reason
    assert c["dataset_stats"].status == "skip"


def test_network_error_only_skips_with_pending_reason_and_is_not_retried_every_call(tmp_path):
    hub = FakeHub(tmp_path)
    hub.fail = True
    files = hub.files(tmp_path / "c")
    checker = MetadataGate1Checker(Reader(_model()), data_root=tmp_path / "data", hf_files=files)
    c = {x.name: x for x in checker.check("hf_ckpt/020000").checks}
    assert c["state_variance"].status == "skip" and "Hugging Face" in c["state_variance"].reason
    hub.fail = False
    c = {x.name: x for x in checker.check("hf_ckpt/020000").checks}  # trong 10 phút sau lỗi: không gọi lại
    assert c["state_variance"].status == "skip" and hub.downloaded == []


def test_cache_is_reused_without_network(tmp_path):
    hub = FakeHub(tmp_path)
    _checks(tmp_path, hub)
    n = len(hub.downloaded)
    hub.fail = True  # đã có trong cache theo commit: không cần mạng nữa
    c = _checks(tmp_path, hub)
    assert c["state_variance"].status == "pass" and len(hub.downloaded) == n


def test_prefetch_downloads_checkpoint_and_dataset(tmp_path):
    hub = FakeHub(tmp_path)
    files = hub.files(tmp_path / "c")
    files.prefetch([(f"hf:org/ckpt@{COMMIT}", "020000"), ("outputs/local", "010000")])
    assert "meta/stats.json" in hub.downloaded and FILE in hub.downloaded


def _hub_with_train_name(tmp_path, name: str, episodes=None) -> FakeHub:
    hub = FakeHub(tmp_path)
    ds = {"repo_id": name} | ({"episodes": episodes} if episodes else {})
    hub.repos["org/ckpt"]["train_config.json"] = json.dumps({"dataset": ds}).encode()
    return hub


def test_train_machine_name_resolves_to_imported_dataset(tmp_path):
    hub = _hub_with_train_name(tmp_path, "local/shelf_local_pool2000")
    hub.repos["org/shelf-local-pool2000"] = hub.repos.pop("org/ds")
    files = HfSmallFiles(tmp_path / "c", list_files=hub.list_files, download=hub.download, resolve_sha=hub.sha,
                         repo_exists=lambda r, t: False,
                         known_datasets=lambda: [("shelf-local-pool2000", "org/shelf-local-pool2000", DS_COMMIT)],
                         background=False)
    c = {x.name: x for x in MetadataGate1Checker(Reader(_model()), data_root=tmp_path / "d", hf_files=files)
         .check("hf_ckpt/020000").checks}
    assert c["stats_fingerprint"].status == "pass" and "org/shelf-local-pool2000" in c["dataset_current"].reason


def test_train_machine_name_falls_back_to_same_org_repo_with_dash(tmp_path):
    hub = _hub_with_train_name(tmp_path, "local/my_ds")
    hub.repos["org/my-ds"] = hub.repos.pop("org/ds")
    files = HfSmallFiles(tmp_path / "c", list_files=hub.list_files, download=hub.download, resolve_sha=hub.sha,
                         repo_exists=lambda r, t: r == "org/my-ds", background=False)
    c = {x.name: x for x in MetadataGate1Checker(Reader(_model()), data_root=tmp_path / "d", hf_files=files)
         .check("hf_ckpt/020000").checks}
    assert c["dataset_stats"].status == "pass" and c["image_resolution"].status == "pass"


def test_unknown_train_name_is_not_guessed(tmp_path):
    hub = _hub_with_train_name(tmp_path, "local/pair_overfit")
    files = HfSmallFiles(tmp_path / "c", list_files=hub.list_files, download=hub.download, resolve_sha=hub.sha,
                         repo_exists=lambda r, t: False, background=False)
    c = {x.name: x for x in MetadataGate1Checker(Reader(_model()), data_root=tmp_path / "d", hf_files=files)
         .check("hf_ckpt/020000").checks}
    assert c["stats_fingerprint"].status == "skip" and c["state_variance"].status == "pass"


def test_subset_training_does_not_compare_with_full_dataset_stats(tmp_path):
    hub = _hub_with_train_name(tmp_path, "org/ds", episodes=[0, 1, 2])
    c = _checks(tmp_path, hub)
    assert c["stats_fingerprint"].status == "skip" and "3 episode" in c["stats_fingerprint"].reason
    assert c["dataset_stats"].status == "pass"


def test_pretrained_model_folder_at_repo_root_is_found(tmp_path):
    c = _checks(tmp_path, FakeHub(tmp_path, prefix="pretrained_model/"))
    assert c["state_variance"].status == "pass"


def test_native_groot_checkpoint_says_not_applicable_instead_of_pending(tmp_path):
    hub = FakeHub(tmp_path)
    hub.repos["org/ckpt"] = {"processor_config.json": b"{}", "statistics.json": b"{}", "model.safetensors.index.json": b"{}"}
    c = _checks(tmp_path, hub)
    assert c["state_variance"].status == "skip" and "GR00T" in c["state_variance"].reason
    assert "Đang tải" not in c["state_variance"].reason


# ------------------------------------------------------------------ robot từ Hugging Face (quy ước khớp, asset)
def test_joint_convention_uses_imported_robot_embodiment_when_no_design_folder(tmp_path):
    from tests.test_services.test_embodiment_check import DUAL, NAMES, V1_MAX, V1_MIN

    hub = FakeHub(tmp_path)
    spec = json.loads(DUAL.read_text(encoding="utf-8"))
    hub.repos["org/robot-dual"] = {"embodiment.yaml": DUAL.read_bytes(),
                                   spec["urdf"]: (DUAL.parent / spec["urdf"]).read_bytes(), "meshes/a.stl": b""}
    hub.repos["org/ds"]["meta/info.json"] = json.dumps({"fps": 25, "features": {
        "observation.state": {"shape": [18], "names": NAMES},
        "action": {"shape": [18], "names": [f"{n}_target" for n in NAMES]}}}).encode()
    hub.repos["org/ds"]["meta/stats.json"] = json.dumps({"action": {"min": V1_MIN, "max": V1_MAX}}).encode()
    files = HfSmallFiles(tmp_path / "c", list_files=hub.list_files, download=hub.download, resolve_sha=hub.sha,
                         known_robots=lambda: [("yellowarm_two_orca", "org/robot-dual", "c" * 40, "yellowarm_two_orca_isaac@1")],
                         robot_alias=lambda x: {"yellowarm_two_orca_isaac": "yellowarm_orca_dual"}.get(x, x),
                         background=False)
    model = ModelMeta(id="hf_dual/045000", robot_id="yellowarm_orca_dual", state_dim=18, action_dim=18,
                      path=f"hf:org/ckpt@{COMMIT}")
    c = {x.name: x for x in MetadataGate1Checker(Reader(model), data_root=tmp_path / "d", hf_files=files)
         .check("hf_dual/045000").checks}
    assert c["joint_convention"].status in ("pass", "warn"), c["joint_convention"].reason
    assert "design" not in c["joint_convention"].reason
    assert "org/robot-dual" in c["robot_assets"].reason and "USD" in c["robot_assets"].reason  # có URDF, thiếu USD


def test_ambiguous_robot_match_is_not_guessed(tmp_path):
    hub = FakeHub(tmp_path)
    files = HfSmallFiles(tmp_path / "c", list_files=hub.list_files, download=hub.download, resolve_sha=hub.sha,
                         known_robots=lambda: [("a", "org/r1", "c" * 40, "t@1"), ("b", "org/r2", "d" * 40, "t@1")],
                         robot_alias=lambda x: "franka_fr3" if x == "t" else x, background=False)
    assert files.robot("franka_fr3") is None
