"""Job train trên một phần episode (holdout validation / lọc DR): lerobot đọc dataset root riêng của run với stats
chuẩn hóa chỉ từ các episode train; thư mục dựng khi job chạy, xóa khi xong; Colab nhận stats qua claim."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from src.models.training import StudioInvalidError
from src.services.colab_worker import ColabWorkerService
from src.services.train_stats import train_stats
from tests.lerobot_episode_stats import add_episode_stats
from tests.test_services.test_studio_jobs import FakeLauncher, env, job, runners, submit, wait_status  # noqa: F401

DS = "datasets/lerobot/yellowarm_pallet_l1"


@pytest.fixture
def stats_env(env):  # noqa: F811
    """`env` của test_studio_jobs, dataset train có stats từng episode."""
    add_episode_stats(env[2].require_root() / DS)
    return env


def flag(cmd, name):
    return next(c.split("=", 1)[1] for c in cmd if c.startswith(f"{name}="))


class SeeingLauncher(FakeLauncher):
    """Ghi lại lúc khởi động train: thư mục `--dataset.root` có tồn tại không, stats.json trong đó là gì."""

    def __init__(self):
        super().__init__()
        self.seen: dict[str, dict] = {}

    def __call__(self, cmd, cwd, env_, out):
        root = flag(cmd, "--dataset.root")
        stats = os.path.join(root, "meta", "stats.json")
        self.seen[flag(cmd, "--job_name")] = {
            "root": root,
            "stats": json.loads(open(stats, encoding="utf-8").read()) if os.path.isfile(stats) else None,
            "data": os.path.isdir(os.path.join(root, "data")),
        }
        return super().__call__(cmd, cwd, env_, out)


def test_whole_dataset_command_unchanged(env):  # noqa: F811
    _, db, paths, _, make = env
    r = make()
    jid = submit(r, "run_all")
    params = json.loads(job(db, jid)["params"])
    assert flag(json.loads(job(db, jid)["command"]), "--dataset.root") == str(paths.require_root() / DS)
    assert "normalization" not in params


def test_episode_subset_trains_on_run_root_with_train_stats(stats_env):
    _, db, paths, _, make = stats_env
    r = make()
    seeing = SeeingLauncher()
    r.launcher = seeing
    jid = submit(r, "run_sub", episodes=[0, 2])
    cmd, params = json.loads(job(db, jid)["command"]), json.loads(job(db, jid)["params"])
    assert params["normalization"] == "train_episodes"
    assert flag(cmd, "--dataset.root") == str(r.train_root_path("run_sub"))
    assert paths.outputs not in r.train_root_path("run_sub").parents  # chỉ mục coi mọi thư mục trong outputs/ là run
    assert flag(cmd, "--dataset.episodes") == "[0,2]"
    wait_status(db, jid, "succeeded")
    seen = seeing.seen["run_sub"]
    src = paths.require_root() / DS
    want = train_stats(src, [0, 2])
    assert seen["data"] and seen["stats"] is not None  # thư mục có sẵn khi lerobot khởi động
    np.testing.assert_allclose(seen["stats"]["observation.state"]["mean"], want["observation.state"]["mean"])
    assert not r.train_root_path("run_sub").exists()  # job xong: thư mục tạm đã xóa
    assert (src / "meta" / "info.json").is_file() and (src / "data").is_dir()  # dataset gốc còn nguyên
    record = json.loads(r.train_stats_path("run_sub").read_text())  # bản ghi lâu dài còn lại
    assert record["episodes"] == [0, 2] and record["dataset"] == "yellowarm_pallet_l1"


def test_holdout_validation_uses_train_stats_without_held_out_episodes(stats_env):
    _, db, paths, _, make = stats_env
    r = make()
    seeing = SeeingLauncher()
    r.launcher = seeing
    jid = submit(r, "run_hold", validation_holdout=0.3)
    params = json.loads(job(db, jid)["params"])
    held, kept = params["validation"]["episodes"], params["episodes"]
    assert held and not set(held) & set(kept)
    wait_status(db, jid, "succeeded")
    src = paths.require_root() / DS
    got = seeing.seen["run_hold"]["stats"]["observation.state"]["mean"]
    np.testing.assert_allclose(got, train_stats(src, kept)["observation.state"]["mean"])
    assert not np.allclose(got, train_stats(src, kept + held)["observation.state"]["mean"])


def test_missing_per_episode_stats_fails_before_training(env):  # noqa: F811
    _, db, paths, _, make = env
    r = make()
    seeing = SeeingLauncher()
    r.launcher = seeing
    jid = submit(r, "run_nostats", episodes=[0, 1])
    for f in (paths.require_root() / DS / "meta" / "episodes").rglob("*.parquet"):
        f.unlink()  # dataset không có stats từng episode
    wait_status(db, jid, "failed")
    assert "run_nostats" not in seeing.seen  # không train với stats gồm cả episode ngoài phần train
    assert "stats chuẩn hóa" in json.loads(job(db, jid)["result"])["error"]
    assert not r.train_root_path("run_nostats").exists()


def test_colab_claim_sends_train_stats_and_keeps_original_root(stats_env):
    _, db, paths, _, make = stats_env
    r = make()
    jid = submit(r, "run_colab", episodes=[1, 2], target="colab")
    cmd = json.loads(job(db, jid)["command"])
    assert flag(cmd, "--dataset.root") == str(paths.require_root() / DS)  # Colab tự dựng thư mục, lệnh local không dùng
    claimed = ColabWorkerService(r).claim()
    assert claimed["id"] == jid and claimed["params"]["normalization"] == "train_episodes"
    want = train_stats(paths.require_root() / DS, [1, 2])
    np.testing.assert_allclose(claimed["train_stats"]["action"]["mean"], want["action"]["mean"])
    assert json.loads(r.train_stats_path("run_colab").read_text())["episodes"] == [1, 2]


# --- phía Colab worker (scripts/colab_worker.py): dựng / xóa thư mục riêng của run bằng symlink (Linux trên Colab)
def _symlinks_work(tmp_path) -> bool:
    try:
        (tmp_path / "probe_dir").mkdir()
        os.symlink(tmp_path / "probe_dir", tmp_path / "probe_link", target_is_directory=True)
        return True
    except OSError:
        return False


def test_worker_train_root_uses_server_stats_and_leaves_cache_intact(env, tmp_path):  # noqa: F811
    import sys
    from pathlib import Path

    if not _symlinks_work(tmp_path):
        pytest.skip("máy này không tạo được symlink (Windows không bật Developer Mode); Colab chạy Linux")
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    import colab_worker as cw

    _, _, paths, _, _ = env
    cache = paths.require_root() / DS
    before = sorted(p.relative_to(cache).as_posix() for p in cache.rglob("*"))
    stats = {"action": {"mean": [9.0]}}
    dest = cw.make_train_root(cache, stats, tmp_path / "train_roots" / "r1")
    assert json.loads((dest / "meta" / "stats.json").read_text()) == stats
    assert (dest / "data").resolve() == (cache / "data").resolve()
    cw.remove_train_root(dest)
    assert not dest.exists()
    assert sorted(p.relative_to(cache).as_posix() for p in cache.rglob("*")) == before
    cw.remove_train_root(cache)  # không có file đánh dấu: không xóa gì
    assert (cache / "meta" / "info.json").is_file()


def test_policy_commands_configs_use_train_root_and_write_record(stats_env, tmp_path, monkeypatch):
    """Đường train mới của policy_commands.py (cấu hình train LeRobot, GR00T) đi qua prepare_train_root / write_record
    khi train trên một phần episode (holdout_every hoặc validation_holdout / episodes). pi0/pi05 (OpenPI) và Xiaomi không
    nhận danh sách episode: dataset root của run vẫn link đủ mọi episode, nên chọn tập con thì bị từ chối ngay."""
    import sys

    from src.services.policy_commands import linux_path
    from src.services.studio_jobs import launch_process

    _, db, paths, _, make = stats_env
    root = paths.require_root()
    src = root / DS

    # Dựng fixture giả cho GR00T, OpenPI (pi0) và Xiaomi để submit_train local đi trọn vẹn qua _run()
    groot_repo = tmp_path / "Isaac-GR00T"
    (groot_repo / "gr00t/experiment").mkdir(parents=True)
    (groot_repo / "gr00t/experiment/launch_finetune.py").write_text("", encoding="utf-8")
    groot_base = tmp_path / "groot_base"
    groot_base.mkdir()
    (groot_base / "config.json").write_text("{}", encoding="utf-8")
    groot_prep = root / "datasets" / "groot" / "yellowarm_pallet_l1"
    (groot_prep / "meta").mkdir(parents=True)
    (groot_prep / "data").mkdir(parents=True)
    (groot_prep / "meta/info.json").write_text("{}", encoding="utf-8")
    (groot_prep / "meta/modality.json").write_text("{}", encoding="utf-8")
    (groot_prep / "meta/stats.json").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("STUDIO_GROOT_REPO", str(groot_repo))
    monkeypatch.setenv("STUDIO_GROOT_BASE", str(groot_base))

    openpi_repo = tmp_path / "openpi"
    (openpi_repo / "scripts").mkdir(parents=True)
    (openpi_repo / "scripts/train.py").write_text("", encoding="utf-8")
    (openpi_repo / "scripts/train_pytorch.py").write_text("", encoding="utf-8")
    monkeypatch.setenv("STUDIO_OPENPI_REPO", str(openpi_repo))
    monkeypatch.setenv("STUDIO_OPENPI_PYTHON", sys.executable)

    xiaomi_repo = tmp_path / "xiaomi"
    (xiaomi_repo / "tools").mkdir(parents=True)
    (xiaomi_repo / "train.py").write_text("", encoding="utf-8")
    (xiaomi_repo / "tools/train.py").write_text("", encoding="utf-8")
    (paths.models / "xiaomi").mkdir(parents=True, exist_ok=True)
    (paths.models / "xiaomi/pytorch_model.pt").write_bytes(b"pt")
    (src / "data/json").mkdir(parents=True, exist_ok=True)
    (src / "data/json/0.json").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("STUDIO_XIAOMI_REPO", str(xiaomi_repo))
    monkeypatch.setenv("STUDIO_XIAOMI_PYTHON", sys.executable)

    observed: dict[str, dict] = {}

    def capture_launcher(cmd, cwd, env_, out):
        # Đọc stats.json tại chính đường dẫn dataset mà lệnh nhận được
        if any(c.startswith("--dataset.root=") for c in cmd):
            ds_arg = flag(cmd, "--dataset.root")
            run = flag(cmd, "--job_name")
        elif any(c.startswith("--data.repo-id=") for c in cmd):
            ds_arg = flag(cmd, "--data.repo-id")
            run = flag(cmd, "--exp-name")
        elif "--dataset-path" in cmd:
            out_dir = cmd[cmd.index("--output-dir") + 1]
            run = os.path.basename(out_dir.rstrip("/\\"))
            ds_arg = str(r.train_root_path(run))
        elif any(c.startswith("data.params.train_datasets.train_path=") for c in cmd):
            raw = flag(cmd, "data.params.train_datasets.train_path")
            ann = json.loads(raw[1:-1])
            ds_arg = str(os.path.dirname(os.path.dirname(ann)))
            run = flag(cmd, "trainer.exp_name")
        else:
            ds_arg = flag(cmd, "--data_path")
            run = os.path.basename(flag(cmd, "--output_dir").rstrip("/\\"))
        stats_file = os.path.join(ds_arg, "meta", "stats.json")
        observed[run] = {
            "cmd": cmd,
            "stats": json.loads(open(stats_file, encoding="utf-8").read()) if os.path.isfile(stats_file) else None,
        }
        return launch_process([sys.executable, "-c", "pass"], cwd, env_, out)

    r = make()
    r.launcher = capture_launcher

    # 1) Cấu hình train LeRobot (act + mode_id) với episodes=[0, 2]
    j_act = r.submit_train("yellowarm_pallet_l1", "act", steps=2, batch_size=2, run_name="cfg_act",
                           mode_id="standard_act", episodes=[0, 2], target="local")
    # 2) GR00T dùng holdout_every=2 (dataset mẫu có 4 episode: giữ lại ep 1, 3 -> train trên [0, 2])
    j_groot = r.submit_train("yellowarm_pallet_l1", "groot", steps=2, batch_size=2, run_name="cfg_groot",
                             params={"holdout_every": 2}, target="local")
    # 3) pi0 (openpi_native) và Xiaomi Robotics-0 (external_cmd): lọc episode / giữ lại validation bị từ chối
    for mtype, kw in (("pi0", {"episodes": [0, 2]}), ("xiaomi_robotics_0", {"episodes": [0, 2]}),
                      ("pi0", {"validation_holdout": 0.25})):
        with pytest.raises(StudioInvalidError, match="chỉ hỗ trợ LeRobot và GR00T"):
            r.submit_train("yellowarm_pallet_l1", mtype, steps=2, batch_size=2, run_name=f"cfg_{mtype}_sub",
                           target="local", **kw)

    # 4) Xiaomi Robotics-0 trên cả dataset (không lọc episode): lệnh external_cmd chạy local
    j_xm = r.submit_train("yellowarm_pallet_l1", "xiaomi_robotics_0", steps=2, batch_size=2, run_name="cfg_xm",
                          target="local")
    groot_cmd = json.loads(job(db, j_groot)["command"])
    assert groot_cmd[groot_cmd.index("--dataset-path") + 1] == linux_path(r.train_root_path("cfg_groot"))
    xiaomi_cmd = json.loads(job(db, j_xm)["command"])
    assert f"model.params.pretrained={paths.models / 'xiaomi/pytorch_model.pt'}" in xiaomi_cmd
    xiaomi_output = flag(xiaomi_cmd, "trainer.default_root_dir")
    assert flag(xiaomi_cmd, "hydra.run.dir") == str(Path(xiaomi_output) / "hydra")
    assert flag(xiaomi_cmd, "trainer.save_interval") == "2"

    want_mean = train_stats(src, [0, 2])["observation.state"]["mean"]
    for jid, run in ((j_act, "cfg_act"), (j_groot, "cfg_groot")):
        wait_status(db, jid, "succeeded")
        assert observed[run]["stats"] is not None
        np.testing.assert_allclose(observed[run]["stats"]["observation.state"]["mean"], want_mean)
        assert not r.train_root_path(run).exists()
        rec = json.loads(r.train_stats_path(run).read_text(encoding="utf-8"))
        assert rec["dataset"] == "yellowarm_pallet_l1" and rec["episodes"] == [0, 2]

    (paths.models / "xiaomi/pytorch_model.pt").unlink()
    preview = r.preview_train("yellowarm_pallet_l1", "xiaomi_robotics_0", steps=2, batch_size=1, target="local")
    assert preview["cmd"][:2] == ["bash", "-ec"]
    assert "prepare_xiaomi_weights.py" in preview["cmd"][2]
    assert "&& exec " in preview["cmd"][2]

    with paths.session() as con:
        con.execute("UPDATE dataset SET robot_id='franka_fr3' WHERE id='yellowarm_pallet_l1'")
    smoke = r.preview_train(
        "yellowarm_pallet_l1", "xiaomi_robotics_0", mode_id="franka_optimizer_smoke", target="local",
    )
    assert "--nproc_per_node=1" in smoke["cmd"][2]
    assert "--optimizer-smoke" in smoke["cmd"][2]
    assert "--max-episodes 4" in smoke["cmd"][2]
    assert "trainer.max_steps=1 " in smoke["cmd"][2]
    with pytest.raises(StudioInvalidError, match="đúng một bước"):
        r.preview_train("yellowarm_pallet_l1", "xiaomi_robotics_0", steps=2,
                        mode_id="franka_optimizer_smoke", target="local")


def test_xiaomi_u8_command_prepares_widened_46_joint_run(env):  # noqa: F811
    """Yellowarm + ORCA (U8, 46 joints): its own annotations, a widened checkpoint and a 46-wide trainer."""
    _, _, paths, _, make = env
    r = make()
    fingers = ["thumb_mcp", "thumb_abd", "thumb_pip", "thumb_dip", "index_abd", "index_mcp", "index_pip",
               "middle_abd", "middle_mcp", "middle_pip", "ring_abd", "ring_mcp", "ring_pip",
               "pinky_abd", "pinky_mcp", "pinky_pip"]
    arm = [*(f"yellowarm_joint{i}" for i in range(1, 6)), "wrist"]
    u8_names = [*(f"{s}_{n}" for s in ("left", "right") for n in (*arm, *fingers)),
                "head_camera_pan_joint", "head_camera_tilt_joint"]
    with paths.session() as con:
        con.execute("UPDATE dataset SET robot_id='yellowarm_orca_u8_pantilt', feature_names=? "
                    "WHERE id='yellowarm_pallet_l1'", (json.dumps({"state": u8_names}),))
    u8 = r.preview_train("yellowarm_pallet_l1", "xiaomi_robotics_0", steps=2, batch_size=1, target="local")["cmd"][2]
    prep, weights, widen, train = (u8.index(k) for k in (
        "prepare_xiaomi_u8_data.py", "prepare_xiaomi_weights.py", "widen_xiaomi_weights.py", "train_xiaomi_u8.py"))
    assert prep < weights < widen < train
    assert f"model.params.pretrained={paths.models / 'xiaomi/pytorch_model_u8_46.pt'}" in u8
    assert "train_xiaomi_franka.py" not in u8 and "data=earphone" not in u8
    assert "--cameras camera1 " in u8
    assert "offload_optimizer" in u8 and "--freeze-vlm" not in u8
    frozen = r.preview_train("yellowarm_pallet_l1", "xiaomi_robotics_0", mode_id="frozen_vlm")["cmd"][2]
    assert "--freeze-vlm" in frozen and "offload_optimizer" not in frozen
