"""Job huấn luyện của backend mới (US3, tasks T038). Lệnh train thay bằng tiến trình Python giả; không cần GPU.

Điều kiện `build_train` và câu chữ như bản cũ (data-model.md), trừ FR-007a.2 (thiếu Python train). Tiến trình giả
chạy qua `launch_process` thật nên phần theo hệ điều hành (nhóm tiến trình, hủy cả cây) được kiểm trên máy chạy test.
"""

from __future__ import annotations

import json
import sqlite3
import sys
import time
from pathlib import Path

import pytest

from src.models.training import StudioConflictError, StudioInvalidError, StudioUnavailableError
from src.services import studio_jobs
from src.services.studio_indexer import StudioIndex
from src.services.studio_jobs import APP_ID, LEGACY_JOB_RESULT, NO_TRAIN_ENV, StudioJobLogs, StudioJobs, TrainLaunch
from tests.lerobot_episode_stats import add_episode_stats
from tests.studio_sample import make_db, make_sample_tree, seed_user_rows
from tests.test_services.test_studio_indexer import table

# Tiến trình giả: in dòng log dạng lerobot, tạo checkpoint `<steps>` trong outputs/<run> (cwd = STUDIO_DATA_ROOT).
OK = """
import pathlib, sys, time
run, steps = sys.argv[1], sys.argv[2]
print("step:1 smpl:1 ep:1 epch:1 loss:0.5 grdn:1.0 mem_gb:3.73", flush=True)
time.sleep(float(sys.argv[3]))
(pathlib.Path("outputs") / run / "checkpoints" / steps.zfill(6)).mkdir(parents=True)
print("step:2 smpl:2 ep:1 epch:1 loss:0.25 grdn:1.0 mem_gb:3.71", flush=True)
"""
FAIL = "import sys; print('step:1 smpl:1 ep:1 epch:1 loss:0.5', flush=True); sys.exit(2)"
# Sinh thêm một tiến trình con ngủ dài; ghi pid của mình và của con để test kiểm cả hai đã dừng.
TREE = """
import os, pathlib, subprocess, sys, time
pid_file, ignore_term = pathlib.Path(sys.argv[1]), sys.argv[2] == "1"
child_src = (
    "import os, pathlib, signal, sys, time\\n"
    "if sys.argv[2] == '1' and hasattr(signal, 'SIGTERM'): signal.signal(signal.SIGTERM, signal.SIG_IGN)\\n"
    "pathlib.Path(sys.argv[1]).write_text(str(os.getpid()))\\n"
    "time.sleep(120)\\n"
)
child = subprocess.Popen(
    [sys.executable, "-c", child_src, str(pid_file) + ".child", sys.argv[2]],
    start_new_session=len(sys.argv) > 3,
)
pid_file.write_text(str(os.getpid()))
print("step:1 smpl:1 ep:1 epch:1 loss:0.5", flush=True)
time.sleep(120)
"""


def pid_alive(pid: int) -> bool:
    if sys.platform == "win32":
        import ctypes

        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        try:
            k32.GetExitCodeProcess(h, ctypes.byref(code))
            return code.value == 259  # STILL_ACTIVE
        finally:
            k32.CloseHandle(h)
    stat = Path(f"/proc/{pid}/stat")
    if stat.exists():
        return stat.read_text().split(") ", 1)[1][0] != "Z"  # tiến trình zombie coi như đã dừng
    import os

    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def wait_for(predicate, timeout: float = 30.0, step: float = 0.1):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(step)
    raise AssertionError("hết thời gian chờ")


class FakeLauncher:
    """Thay lệnh train bằng một script Python giả, vẫn chạy qua `launch_process` thật (nhóm tiến trình riêng)."""

    def __init__(self, script: str = OK, args=("0.3",)):
        self.script, self.args = script, list(args)
        self.calls: list[list[str]] = []
        self.per_run: dict[str, tuple[str, list[str]]] = {}

    def __call__(self, cmd, cwd, env, out):
        self.calls.append(cmd)
        opt = {a.split("=", 1)[0]: a.split("=", 1)[1] for a in cmd if a.startswith("--") and "=" in a}
        run = opt["--job_name"]
        script, args = self.per_run.get(run, (self.script, self.args))
        if script is OK:
            args = [run, opt["--steps"], *args]
        return studio_jobs.launch_process([sys.executable, "-c", script, *args], cwd, env, out)


@pytest.fixture
def runners():
    made: list[StudioJobs] = []
    yield made
    for r in made:
        for p in list(r._procs.values()):
            studio_jobs.stop_process_tree(p)
        r.stop()


@pytest.fixture
def env(tmp_path, runners):
    """Cây mẫu + DB đã lập chỉ mục + Python train giả. Trả (tree, db, paths, launcher, tạo runner)."""
    tree = make_sample_tree(tmp_path / "sample")
    db = make_db(tmp_path / "studio.db")
    seed_user_rows(db)
    py = tmp_path / "env" / "python"
    py.parent.mkdir()
    py.write_text("")
    paths = tree.paths(db, train_python=py)
    StudioIndex(paths).reindex()
    launcher = FakeLauncher()

    def make(gpu=lambda: None, p=paths, launch=None) -> StudioJobs:
        r = StudioJobs(p, StudioIndex(p), launcher=launcher, gpu_probe=gpu, launch=launch)
        runners.append(r)
        return r

    return tree, db, paths, launcher, make


def job(db, jid):
    return next(j for j in table(db, "job") if j["id"] == jid)


def wait_status(db, jid, *statuses, timeout=30.0):
    return wait_for(lambda: (j := job(db, jid))["status"] in statuses and j, timeout)


def submit(r: StudioJobs, run: str, **over) -> int:
    # Mặc định của `submit_train` là "runner" (GPU Runner tự nhận job, 4d75bc0); test ở đây kiểm worker local của máy này.
    args = {"dataset_id": "yellowarm_pallet_l1", "model_type": "act", "steps": 2, "batch_size": 8, "run_name": run,
            "target": "local"}
    return r.submit_train(**{**args, **over})


# ------------------------------------------------------------------------------------------------ build_train
@pytest.mark.parametrize(
    ("over", "message"),
    [
        ({"dataset_id": "nope"}, "dataset 'nope' không tồn tại"),
        (
            {"dataset_id": "dual_orca_pick_v1"},
            "dataset 'dual_orca_pick_v1' trên máy này chỉ có metadata (không có data/video) nên không train được",
        ),
        ({"dataset_id": "yellowarm_pallet_l1_dropframes"}, "dataset là bản cũ đã được thay thế"),
        ({"model_type": "diffusion"}, "model_type hiện chỉ hỗ trợ 'act', 'smolvla' và 'turbovla'"),
        ({"run_name": "ab"}, "tên run phải gồm chữ/số/_/- (3–60 ký tự)"),
        ({"run_name": "_abc"}, "tên run phải gồm chữ/số/_/- (3–60 ký tự)"),
        ({"run_name": "a" * 61}, "tên run phải gồm chữ/số/_/- (3–60 ký tự)"),
        (
            {"run_name": "smolvla_pallet_l1"},
            "outputs/smolvla_pallet_l1 đã tồn tại; chọn tên khác (app không ghi đè kết quả cũ)",
        ),
        ({"steps": 0}, "steps phải 1–200000 và batch_size 1–64"),
        ({"steps": 200001}, "steps phải 1–200000 và batch_size 1–64"),
        ({"batch_size": 65}, "steps phải 1–200000 và batch_size 1–64"),
        ({"model_type": "smolvla"}, "không có base SmolVLA cho state 16-D"),
    ],
)
def test_build_train_rejects_like_old_backend(env, over, message):
    *_, make = env
    r = make()
    args = {"dataset_id": "yellowarm_pallet_l1", "model_type": "act", "steps": 100, "batch_size": 8, "run_name": "run1",
            "target": "local"}
    with pytest.raises(StudioInvalidError) as exc:
        r.build_train(**{**args, **over})
    assert str(exc.value) == message


def test_train_limits_from_config(env):
    """Trần steps / batch theo cấu hình (`STUDIO_TRAIN_MAX_STEPS` / `_BATCH`, như backend cũ sau PR #27 của Dũng).

    Gộp dev 17/11: thay 3 test `test_job_limits.py` của Khoa (bọc `TrainLimitsJobRunner` quanh proxy job, đã bỏ); luật
    nay nằm trong worker của nhánh. Câu lỗi theo bản cũ đã sửa; với mặc định 200000 / 64 trùng nguyên văn bản cũ.
    """
    tree, db, paths, launcher, _ = env
    r = StudioJobs(paths, StudioIndex(paths), launcher=launcher, gpu_probe=lambda: None, max_steps=1000, max_batch=16)
    args = {"dataset_id": "yellowarm_pallet_l1", "model_type": "act", "steps": 1000, "batch_size": 16, "run_name": "run1"}
    cmd, params = r.build_train(**args)
    assert params["steps"] == 1000 and params["batch_size"] == 16
    for over in ({"steps": 1001}, {"batch_size": 17}, {"steps": 0}):
        with pytest.raises(StudioInvalidError) as exc:
            r.build_train(**{**args, **over})
        assert str(exc.value) == "steps phải 1–1000 và batch_size 1–16"


def test_train_limits_read_from_settings_and_wired(env, monkeypatch):
    from fastapi import FastAPI

    from src.config import Settings
    from src.main import wire_training

    assert (Settings().studio_train_max_steps, Settings().studio_train_max_batch) == (200_000, 64)
    monkeypatch.setenv("STUDIO_TRAIN_MAX_STEPS", "5000")
    monkeypatch.setenv("STUDIO_TRAIN_MAX_BATCH", "32")
    s = Settings()
    assert (s.studio_train_max_steps, s.studio_train_max_batch) == (5000, 32)
    _, _, paths, _, _ = env
    target = FastAPI()
    wire_training(target, paths, max_steps=s.studio_train_max_steps, max_batch=s.studio_train_max_batch)
    assert (target.state.job_runner.max_steps, target.state.job_runner.max_batch) == (5000, 32)


def test_missing_train_python_fr_007a_2(env):
    tree, db, paths, _, make = env
    for py in (None, paths.train_python.parent / "khong_co"):
        r = make(p=tree.paths(db, train_python=py))
        with pytest.raises(StudioInvalidError) as exc:
            submit(r, "run1")
        assert str(exc.value) == NO_TRAIN_ENV
        assert "STUDIO_TRAIN_PYTHON" in NO_TRAIN_ENV and "env\\python.exe" not in NO_TRAIN_ENV
        assert "app chỉ dùng để xem dữ liệu, không chạy được job train" in NO_TRAIN_ENV
        assert not r.started
    assert [j["id"] for j in table(db, "job")] == [1, 2]  # không ghi job


def test_build_train_command_and_env(env):
    tree, _, paths, _, make = env
    r = make()
    cmd, params = r.build_train("yellowarm_pallet_l1", "act", 100, 8, "run1")
    root = tree.data_root
    assert cmd[:3] == [str(paths.train_python), "-m", "lerobot.scripts.lerobot_train"]
    assert cmd[3:5] == ["--policy.type=act", "--policy.device=cuda"]
    assert f"--dataset.root={root / 'datasets/lerobot/yellowarm_pallet_l1'}" in cmd
    assert f"--output_dir={root / 'outputs' / 'run1'}" in cmd and "--log_freq=10" in cmd and "--save_freq=100" in cmd
    assert params == {
        "run": "run1",
        "dataset": "yellowarm_pallet_l1",
        "model": "act",
        "steps": 100,
        "batch_size": 8,
        "init": "scratch (lerobot defaults)",
        "dataset_path": "datasets/lerobot/yellowarm_pallet_l1",
    }
    (root / "models" / "smolvla_base_humanoid").mkdir(parents=True)
    cmd, params = r.build_train("yellowarm_pallet_l1", "smolvla", 100, 8, "run1")
    assert cmd[3] == f"--policy.path={root / 'models' / 'smolvla_base_humanoid'}"
    assert params["init"] == "models/smolvla_base_humanoid"
    e = r.hf_env()
    assert e["HF_HOME"] == str(root / "models" / "hf_home") and e["HF_HUB_OFFLINE"] == "1"
    assert e["HF_DATASETS_CACHE"] == str(Path(root.anchor) / "hfds")
    assert (e["PYTHONUTF8"], e["PYTHONIOENCODING"], e["TOKENIZERS_PARALLELISM"]) == ("1", "utf-8", "false")


def _turbovla_env(tmp_path, paths):
    py = tmp_path / "tv" / "python"
    py.parent.mkdir()
    py.write_text("")
    for name in ("bert-base-uncased", "dinov3-vitb16-pretrain-lvd1689m"):
        (paths.models / "turbovla" / name).mkdir(parents=True)
    return TrainLaunch(turbovla_python=py), py


def test_turbovla_train_uses_its_python_script_and_encoders(env, tmp_path):
    """TurboVLA: Python riêng (STUDIO_TURBOVLA_PYTHON) chạy `scripts/turbovla_policy.py train` với cùng cờ lerobot,
    encoder nền ở models/turbovla; mọi job nhận Python đó qua env để policy_server / score_validation chuyển sang."""
    tree, _, paths, _, make = env
    launch, py = _turbovla_env(tmp_path, paths)
    r = make(launch=launch)
    cmd, params = r.build_train("yellowarm_pallet_l1", "turbovla", 100, 8, "run1")
    root = tree.data_root
    assert cmd[:4] == [str(py), "-u", str(r.scripts_dir / "turbovla_policy.py"), "train"]
    assert "--policy.device=cuda" in cmd and f"--policy.weights_dir={paths.models / 'turbovla'}" in cmd
    assert f"--output_dir={root / 'outputs' / 'run1'}" in cmd and "--steps=100" in cmd and "--batch_size=8" in cmd
    assert not any(a.startswith("--policy.type") or a.startswith("--policy.path") for a in cmd)
    assert params["model"] == "turbovla" and params["init"].startswith("pretrained encoders")
    e = r.hf_env()
    assert e["STUDIO_TURBOVLA_PYTHON"] == str(py) and e["STUDIO_TURBOVLA_WEIGHTS"] == str(paths.models / "turbovla")


def test_turbovla_without_its_python_or_encoders_says_why(env, tmp_path):
    _, db, paths, _, make = env
    with pytest.raises(StudioInvalidError) as exc:
        submit(make(), "run1", model_type="turbovla")
    assert "STUDIO_TURBOVLA_PYTHON" in str(exc.value)
    py = tmp_path / "tv2" / "python"
    py.parent.mkdir()
    py.write_text("")
    with pytest.raises(StudioInvalidError) as exc:
        submit(make(launch=TrainLaunch(turbovla_python=py)), "run1", model_type="turbovla")
    assert "bert-base-uncased" in str(exc.value) and "dinov3-vitb16-pretrain-lvd1689m" in str(exc.value)
    assert [j["id"] for j in table(db, "job")] == [1, 2]  # không ghi job


def test_turbovla_log_lines_feed_summary_and_preflight(env, tmp_path):
    """Dòng log của turbovla_policy.py cùng dạng lerobot: tóm tắt huấn luyện (loss, bộ nhớ) và chạy thử (s/bước) đọc được."""
    from src.services.train_preflight import step_seconds_from_log

    lines = b"".join(
        f"step:{s} smpl:{s * 8} ep:0 epch:0.00 loss:{0.3 - s / 1000:.4f} grdn:1.300 lr:4.7e-05 updt_s:0.480 "
        f"data_s:0.020 mem_gb:4.56\n".encode() for s in range(10, 60, 10))
    assert step_seconds_from_log(lines, 0)[0] == pytest.approx(0.5)
    tree, _, paths, _, make = env
    r = make()
    (r.job_logs).mkdir(parents=True, exist_ok=True)
    (r.job_logs / "job_77.log").write_bytes(lines)
    ck = paths.outputs / "tvrun" / "checkpoints" / "000050"
    ck.mkdir(parents=True)
    s = r._write_train_summary({"id": 77, "command": "[]"}, {"run": "tvrun", "model": "turbovla", "init": "x",
                                                           "dataset": "d", "steps": 50, "batch_size": 8}, 0, 60.0)
    assert s["finished"] and s["final_loss"] == pytest.approx(0.27, abs=1e-4)
    summary = json.loads((paths.results / "train_tvrun.json").read_text(encoding="utf-8"))
    assert summary["peak_mem_gb_logged"] == 4.56 and summary["last_logged_step"] == "50"


def test_smolvla_base_falls_back_to_generic_within_its_padding(env):
    """Robot chưa có base chuyển riêng (vd hai tay ORCA, 18 chiều) dùng `models/smolvla_base` gốc nếu vừa giới hạn đệm."""
    _, _, paths, _, make = env
    r = make()
    models = paths.models
    assert r.resolve_smolvla_base(18, 18) is None  # chưa có base nào

    generic = models / "smolvla_base"
    generic.mkdir(parents=True)
    (generic / "config.json").write_text(json.dumps({"max_state_dim": 32, "max_action_dim": 32}), encoding="utf-8")
    assert r.resolve_smolvla_base(18, 18) == generic
    assert r.resolve_smolvla_base(18, None) == generic
    assert r.resolve_smolvla_base(40, 18) is None  # vượt max_state_dim
    assert r.resolve_smolvla_base(18, 33) is None  # vượt max_action_dim

    specific = models / "smolvla_base_humanoid"
    specific.mkdir()
    assert r.resolve_smolvla_base(16, 16) == specific  # bản chuyển riêng được ưu tiên

    (generic / "config.json").write_text("{not json", encoding="utf-8")
    assert r.resolve_smolvla_base(18, 18) is None  # config hỏng thì từ chối, không đoán


def test_duplicate_run_conflict_writes_nothing(env):
    _, db, _, launcher, make = env
    con = sqlite3.connect(db)
    con.execute("INSERT INTO job (type, name, status, params) VALUES ('train','run1','running','{\"run\": \"run1\"}')")
    con.commit()
    con.close()
    r = make()
    n = len(table(db, "job"))
    with pytest.raises(StudioConflictError) as exc:
        submit(r, "run1")
    assert str(exc.value) == f"đã có job train 'run1' đang chờ/chạy (#{n})"
    assert len(table(db, "job")) == n and launcher.calls == [] and not r.started


# ------------------------------------------------------------------------------------------------ hàng đợi
def test_two_jobs_run_one_at_a_time_and_finish(env):
    tree, db, _, launcher, make = env
    r = make()
    a, b = submit(r, "run_a"), submit(r, "run_b")
    seen_running = []
    wait_for(lambda: seen_running.append(sum(j["status"] == "running" for j in table(db, "job"))) or (
        job(db, b)["status"] == "succeeded"
    ))
    assert max(seen_running) == 1  # không lúc nào hai job cùng chạy
    ja, jb = job(db, a), job(db, b)
    assert ja["status"] == jb["status"] == "succeeded" and ja["exit_code"] == jb["exit_code"] == 0
    assert ja["ended"] <= jb["started"] and len(launcher.calls) == 2
    assert ja["log"] == f"logs/studio/job_{a}.log" and ja["pid"]
    # kết quả ghi đúng chỗ như bản cũ, run mới xuất hiện sau reindex
    summary = json.loads((tree.data_root / "results" / "train_run_a.json").read_text(encoding="utf-8"))
    assert summary["finished"] is True and summary["checkpoints"] == ["000002"]
    assert summary["final_loss_mean_last5_logs"] == 0.375 and summary["last_logged_step"] == "2"
    assert summary["log"] == f"logs/studio/job_{a}.log" and summary["mode"] == "studio"
    # số liệu của LeRobot: đỉnh `mem_gb` trong log; tốc độ = số bước / thời gian chạy (như train_pipeline.py)
    assert summary["peak_mem_gb_logged"] == 3.73 and summary["steps_per_s"] > 0
    assert json.loads(ja["result"]) == {
        "summary": "results/train_run_a.json",
        "finished": True,
        "checkpoints": ["000002"],
        "final_loss": 0.375,
    }
    # như bản cũ: `succeeded` được ghi trước, reindex chạy ngay sau đó
    wait_for(lambda: {"run_a", "run_b"} <= {t["id"] for t in table(db, "train_run")}, timeout=10)
    lines = StudioJobLogs(r.paths).tail_log(a).lines
    assert lines[0].startswith("[studio] ") and "step:2 smpl:2" in lines[-1]


def test_failed_process_is_failed_with_exit_code(env):
    _, db, _, launcher, make = env
    launcher.per_run["bad_run"] = (FAIL, [])
    r = make()
    jid = submit(r, "bad_run")
    j = wait_status(db, jid, "failed")
    assert j["exit_code"] == 2 and json.loads(j["result"])["finished"] is False


def test_demo_time_limit_stops_gpu_job_and_says_why(env, runners, tmp_path):
    """Bản demo (`max_gpu_seconds`): job GPU chạy quá giới hạn thì dừng cả cây tiến trình, ghi `failed` kèm lý do; tóm tắt
    huấn luyện vẫn ghi như khi hủy."""
    tree, db, paths, launcher, _ = env
    pid_file = tmp_path / "slow.pid"
    launcher.per_run["slow_run"] = (TREE, [str(pid_file), "0"])
    r = StudioJobs(paths, StudioIndex(paths), launcher=launcher, gpu_probe=lambda: None, max_gpu_seconds=1.5)
    runners.append(r)
    jid = submit(r, "slow_run")
    j = wait_status(db, jid, "failed", "succeeded", "cancelled")
    assert j["status"] == "failed"
    result = json.loads(j["result"])
    assert result["stage"] == "time_limit" and result["error"] == "Bản demo: job dùng GPU tối đa 0.025 phút, đã dừng"
    assert result["finished"] is False  # tóm tắt huấn luyện vẫn có
    log = (tree.data_root / "logs" / "studio" / f"job_{jid}.log").read_text(encoding="utf-8")
    assert "đã dừng" in log
    child_file = Path(str(pid_file) + ".child")
    pids = [int(pid_file.read_text())] + ([int(child_file.read_text())] if child_file.exists() else [])
    wait_for(lambda: not any(pid_alive(p) for p in pids), timeout=15)


def test_gpu_busy_fails_without_running(env):
    tree, db, _, launcher, make = env
    r = make(gpu=lambda: 2.5)
    jid = submit(r, "gpu_run")
    j = wait_status(db, jid, "failed")
    assert j["exit_code"] == 3 and j["result"] is None and launcher.calls == []
    log = (tree.data_root / "logs" / "studio" / f"job_{jid}.log").read_text(encoding="utf-8")
    assert "GPU chỉ còn 2.5 GiB trống (cần ≥ 4)" in log


def test_auto_train_waits_then_launches_on_selected_gpu(env, monkeypatch):
    tree, db, _, _, make = env
    selected = {"index": 1, "uuid": "GPU-test-one", "free_gib": 2.0}
    monkeypatch.setattr(studio_jobs, "gpu_info", lambda: selected)
    r = make(gpu=studio_jobs.gpu_free_gib)
    r.stop()
    jid = submit(r, "gpu_auto")
    assert r._next_job() is None
    assert job(db, jid)["status"] == "queued"
    selected.update(index=0, uuid="GPU-test-zero", free_gib=12.0)
    claimed = r._next_job()
    assert claimed["id"] == jid
    launch = r.launcher
    received = []

    def capture(cmd, cwd, env, out):
        received.append(env["CUDA_VISIBLE_DEVICES"])
        return launch(cmd, cwd, env, out)

    r.launcher = capture
    r._run(claimed)
    assert received == ["GPU-test-zero"]
    assert job(db, jid)["status"] == "succeeded"


def test_launch_settings_reach_command_and_gpu_check(env):
    """`STUDIO_TRAIN_NUM_WORKERS` / `STUDIO_POLICY_DEVICE` / `STUDIO_GPU_MIN_FREE_GIB` (máy chủ của lab chỉnh được)."""
    tree, db, _, launcher, make = env
    default_cmd, _ = make().build_train("yellowarm_pallet_l1", "act", 100, 8, "run1")
    assert "--num_workers=4" in default_cmd and "--policy.device=cuda" in default_cmd
    custom = TrainLaunch(num_workers=0, policy_device="cuda:1", gpu_min_free_gib=2.0)
    cmd, _ = make(launch=custom).build_train("yellowarm_pallet_l1", "act", 100, 8, "run1")
    assert "--num_workers=0" in cmd and "--policy.device=cuda:1" in cmd and "--num_workers=4" not in cmd
    # 2.5 GiB trống: đủ với ngưỡng 2, nên job không bị chặn vì GPU (khác test ở trên với ngưỡng mặc định 4)
    jid = submit(make(gpu=lambda: 2.5, launch=custom), "gpu_ok")
    wait_status(db, jid, "succeeded", "failed")
    log = (tree.data_root / "logs" / "studio" / f"job_{jid}.log").read_text(encoding="utf-8")
    assert "GPU chỉ còn" not in log and launcher.calls


def test_gpu_probe_parses_nvidia_smi(monkeypatch):
    class R:
        stdout = "6144, 8192\n"

    monkeypatch.setattr(studio_jobs.subprocess, "run", lambda *a, **k: R())
    assert studio_jobs.gpu_free_gib() == 2.0
    monkeypatch.setattr(studio_jobs.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError()))
    assert studio_jobs.gpu_free_gib() is None  # không có nvidia-smi → không chặn


# ------------------------------------------------------------------------------------------------ hủy
def test_cancel_queued_and_running_stops_whole_tree(env, tmp_path):
    tree, db, _, launcher, make = env
    pid_file = tmp_path / "tree.pid"
    launcher.per_run["tree_run"] = (TREE, [str(pid_file), "0"])
    r = make()
    running, queued = submit(r, "tree_run"), submit(r, "later_run")
    wait_status(db, running, "running")
    child_file = Path(str(pid_file) + ".child")
    wait_for(lambda: pid_file.exists() and child_file.exists() and child_file.read_text())
    pids = [job(db, running)["pid"], int(pid_file.read_text()), int(child_file.read_text())]
    assert all(pid_alive(p) for p in pids)

    assert r.cancel(queued) == "cancelled"
    assert job(db, queued)["status"] == "cancelled" and job(db, queued)["ended"]
    assert r.cancel(running) == "cancelling"
    j = wait_status(db, running, "cancelled", "failed", "succeeded")
    assert j["status"] == "cancelled"
    wait_for(lambda: not any(pid_alive(p) for p in pids), timeout=15)  # cả tiến trình con đã dừng
    assert StudioJobLogs(r.paths).tail_log(running).lines  # log vẫn đọc được
    assert (tree.data_root / "results" / "train_tree_run.json").exists()  # như bản cũ: hủy vẫn ghi tóm tắt
    assert r.cancel(running) == "cancelled"  # job đã xong: trả trạng thái hiện tại
    assert r.cancel(999) is None
    assert len(launcher.calls) == 1  # job đã hủy lúc chờ không chạy


@pytest.mark.skipif(sys.platform != "linux", reason="Linux process groups and procfs")
@pytest.mark.parametrize("detached", [False, True])
def test_linux_child_ignoring_sigterm_is_killed_after_grace(env, tmp_path, monkeypatch, detached):
    _, db, _, launcher, make = env
    monkeypatch.setattr(studio_jobs, "KILL_GRACE_SECONDS", 1.0)
    pid_file = tmp_path / "tree.pid"
    launcher.per_run["stubborn"] = (TREE, [str(pid_file), "1", *(["detached"] if detached else [])])
    r = make()
    jid = submit(r, "stubborn")
    child_file = Path(str(pid_file) + ".child")
    wait_for(lambda: child_file.exists() and child_file.read_text())
    child = int(child_file.read_text())
    assert r.cancel(jid) == "cancelling"
    assert wait_status(db, jid, "cancelled", "failed")["status"] == "cancelled"
    wait_for(lambda: not pid_alive(child), timeout=10)


# ------------------------------------------------------------------------------------------------ khởi động
def test_db_prepared_after_startup_runs_job_without_restart(tmp_path, runners):
    """US3 kịch bản 6: chưa có DB lúc gửi → 503, không ghi gì; có DB rồi → job chạy tới cuối, cùng runner."""
    tree = make_sample_tree(tmp_path / "sample")
    py = tmp_path / "python"
    py.write_text("")
    db = tmp_path / "later.db"
    paths = tree.paths(db, train_python=py)
    launcher = FakeLauncher()
    r = StudioJobs(paths, StudioIndex(paths), launcher=launcher, gpu_probe=lambda: None)
    runners.append(r)
    with pytest.raises(StudioUnavailableError, match="STUDIO_DB_PATH"):
        submit(r, "late_run")
    with pytest.raises(StudioUnavailableError):
        r.ensure_started()
    assert not db.exists() and not r.started

    make_db(db)
    StudioIndex(paths).reindex()
    jid = submit(r, "late_run")
    assert r.started
    assert wait_status(db, jid, "succeeded", "failed", timeout=30)["status"] == "succeeded"


def _insert_jobs(db, *statuses):
    con = sqlite3.connect(db)
    cmd = json.dumps(["python", "-m", "lerobot.scripts.lerobot_train", "--job_name=old", "--steps=2"])
    ids = []
    for i, s in enumerate(statuses):
        cur = con.execute(
            "INSERT INTO job (type, name, status, command, params, gpu, created) VALUES (?,?,?,?,?,?,?)",
            ("train", f"old_{i}", s, cmd, json.dumps({"run": f"old_{i}", "steps": 2}), 1, "2026-11-01T00:00:00"),
        )
        ids.append(cur.lastrowid)
    con.commit()
    con.close()
    return ids


def pragma(db, name):
    con = sqlite3.connect(db)
    try:
        return con.execute(f"PRAGMA {name}").fetchone()[0]
    finally:
        con.close()


def test_jobs_from_previous_db_never_run_fr_008a(env):
    """US3 kịch bản 7: DB chưa có dấu → job queued / running có sẵn thành interrupted, không job nào được chạy."""
    _, db, _, launcher, make = env
    assert pragma(db, "application_id") == 0
    queued, running = _insert_jobs(db, "queued", "running")
    seeded_queued = next(j["id"] for j in table(db, "job") if j["name"] == "run_cho")
    r = make()
    r.start()
    for jid in (queued, running, seeded_queued):
        j = job(db, jid)
        assert j["status"] == "interrupted" and j["ended"]
        assert json.loads(j["result"]) == LEGACY_JOB_RESULT
    assert job(db, 1)["status"] == "succeeded"  # job đã xong giữ nguyên
    assert pragma(db, "application_id") == APP_ID and pragma(db, "user_version") == 3
    time.sleep(2.5)  # quá một chu kỳ chờ của worker
    assert launcher.calls == []

    jid = submit(r, "new_run")  # job mới sau đó chạy bình thường
    assert wait_status(db, jid, "succeeded", "failed")["status"] == "succeeded"
    assert [c for c in launcher.calls if "--job_name=old" in c] == []


def test_restart_on_marked_db_keeps_queued_and_interrupts_running(env):
    """DB đã có dấu: như bản cũ, chỉ `running` → interrupted; job `queued` do app mới tạo vẫn chạy."""
    _, db, _, launcher, make = env
    first = make()
    first.start()  # lần đầu: nhận DB, đặt dấu
    first.stop()  # "dừng app"
    con = sqlite3.connect(db)
    con.execute("UPDATE job SET result=NULL WHERE status='interrupted'")
    con.commit()
    con.close()
    cmd_q = ["x", "--job_name=queued_new", "--steps=2"]
    queued, running = _insert_jobs(db, "queued", "running")
    con = sqlite3.connect(db)
    con.execute("UPDATE job SET command=?, params=? WHERE id=?", (json.dumps(cmd_q), '{"run":"queued_new","steps":2,'
                '"model":"act","init":"x","dataset":"d","batch_size":8}', queued))
    con.commit()
    con.close()

    r2 = make()  # "khởi động lại": runner mới trên cùng DB
    r2.start()
    j = job(db, running)
    assert j["status"] == "interrupted" and j["ended"] and j["result"] is None
    assert wait_status(db, queued, "succeeded", "failed")["status"] == "succeeded"
    assert launcher.calls == [cmd_q]
    assert pragma(db, "application_id") == APP_ID and pragma(db, "user_version") == 3


def test_start_runs_once_per_runner(env):
    _, db, _, _, make = env
    r = make()
    r.start()
    thread = r._thread
    queued = _insert_jobs(db, "running")[0]
    r.start()
    r.ensure_started()
    assert r._thread is thread
    assert job(db, queued)["status"] == "running"  # lần gọi sau không ghi trạng thái lại


def test_corrupt_db_is_unavailable_and_untouched(tmp_path, runners):
    tree = make_sample_tree(tmp_path / "sample")
    db = tmp_path / "bad.db"
    db.write_bytes(b"not a sqlite file " * 40)
    py = tmp_path / "python"
    py.write_text("")
    r = StudioJobs(tree.paths(db, train_python=py), StudioIndex(tree.paths(db)), gpu_probe=lambda: None)
    runners.append(r)
    with pytest.raises(StudioUnavailableError, match="STUDIO_DB_PATH"):
        r.start()
    with pytest.raises(StudioUnavailableError, match="STUDIO_DB_PATH"):
        submit(r, "run1")
    assert not r.started and db.read_bytes() == b"not a sqlite file " * 40


def test_generic_smolvla_base_gets_dataset_features_copy(env):
    """Base gốc khai state 6-D (SO-100): train từ bản có input / output_features rỗng để LeRobot lấy số chiều của dataset,
    không để config.json của checkpoint giữ 6-D. Trọng số dùng chung (liên kết cứng hoặc chép), tạo lại được."""
    _, _, paths, _, make = env
    r = make()
    generic = paths.models / "smolvla_base"
    generic.mkdir(parents=True)
    base_cfg = {"type": "smolvla", "max_state_dim": 32, "max_action_dim": 32,
                "input_features": {"observation.state": {"type": "STATE", "shape": [6]}},
                "output_features": {"action": {"type": "ACTION", "shape": [6]}}}
    (generic / "config.json").write_text(json.dumps(base_cfg), encoding="utf-8")
    (generic / "model.safetensors").write_bytes(b"weights")
    (generic / "policy_preprocessor.json").write_text("{}", encoding="utf-8")
    (generic / "README.md").write_text("not copied", encoding="utf-8")

    out = r.dataset_features_base(generic)
    cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert cfg["input_features"] == {} and cfg["output_features"] == {} and cfg["max_state_dim"] == 32
    assert (out / "model.safetensors").read_bytes() == b"weights"
    assert (out / "policy_preprocessor.json").exists() and not (out / "README.md").exists()
    assert json.loads((generic / "config.json").read_text(encoding="utf-8")) == base_cfg  # base gốc không đổi
    assert r.dataset_features_base(generic) == out  # gọi lại: dùng lại, không lỗi


def test_two_workers_on_one_db_never_take_the_same_job(env):
    """Spec 005, US4: dev và prod cùng một DB thì mỗi job chỉ một worker chạy (không hai job GPU vì cùng một job)."""
    _, db, paths, _, make = env
    a, b = make(), make()
    jid = a.submit("generate", "shop_v9", [sys.executable, "-c", "pass"], {"set": "shop_v9"})
    a.stop()  # chỉ kiểm bước giành job, không để worker nền chạy job
    b.stop()
    with sqlite3.connect(db) as con:
        con.execute("UPDATE job SET status='queued', started=NULL WHERE id=?", (jid,))
    first, second = a._next_job(), b._next_job()
    assert first is not None and first["id"] == jid and second is None
    with sqlite3.connect(db) as con:
        assert con.execute("SELECT status FROM job WHERE id=?", (jid,)).fetchone()[0] == "running"


def test_job_carries_request_trace_and_reports_lifecycle(env):
    """Spec 006: job ghi mã request + người bấm (trong params, không đổi schema), dòng đầu log có mã request, và worker báo
    queued → started → finished cho nhật ký."""
    from src.services import trace

    _, db, paths, _, make = env
    r = make()
    events = []
    r.on_event = lambda j, e, d: events.append((e, j["id"], j["trace"], d))
    t1, t2 = trace.request_id.set("req-abc12345"), trace.actor.set("dat@example.com")
    try:
        jid = submit(r, "traced_run")
    finally:
        trace.request_id.reset(t1)
        trace.actor.reset(t2)
    done = wait_status(db, jid, "succeeded", "failed")
    assert json.loads(done["params"])["_trace"] == {"request_id": "req-abc12345", "actor": "dat@example.com"}
    wait_for(lambda: [e for e in events if e[0] == "finished"])
    assert [e[0] for e in events] == ["queued", "started", "finished"]
    assert all(e[1] == jid and e[2]["request_id"] == "req-abc12345" for e in events)
    assert events[-1][3]["status"] == done["status"]
    log = (paths.data_root / done["log"]).read_text(encoding="utf-8")
    assert "request req-abc12345 by dat@example.com" in log


def test_cancel_queued_job_reports_finished(env):
    _, db, _, _, make = env
    r = make()
    r.stop()
    r.ensure_started = lambda: None  # job ở lại hàng chờ
    events = []
    r.on_event = lambda j, e, d: events.append((e, d))
    jid = submit(r, "never_runs")
    assert r.cancel(jid) == "cancelled"
    assert events == [("queued", None), ("finished", {"status": "cancelled", "while": "queued"})]


# ------------------------------------------------------------------------------------------------ validation after training
def test_validation_set_checked_and_scored_after_training(env, runners, tmp_path):
    """Bộ validation đi cùng (không dùng để train): kiểm lúc gửi; train xong thì job `validate` chấm checkpoint của run."""
    import shutil

    from src.services.dataset_origin import write_origin

    tree, db, paths, launcher, _ = env
    lerobot = tree.data_root / "datasets" / "lerobot"
    shutil.copytree(lerobot / "yellowarm_pallet_l1", lerobot / "yellowarm_pallet_l1_val")
    write_origin(lerobot / "yellowarm_pallet_l1_val", task_id="yellowarm_pallet", split="validation")
    StudioIndex(paths).reindex()

    scored: list[list[str]] = []

    def fake(cmd, cwd, env_, out):
        if any(a.startswith("--job_name=") for a in cmd):
            return launcher(cmd, cwd, env_, out)
        scored.append(cmd)
        res = cmd[cmd.index("--out") + 1]
        body = {"best": {"checkpoint": "000002", "val_loss": 0.1}, "scores": [{"checkpoint": "000002"}], "complete": True}
        code = f"import json, pathlib; p = pathlib.Path({res!r}); p.parent.mkdir(parents=True, exist_ok=True); " \
               f"p.write_text(json.dumps({body!r}))"
        return studio_jobs.launch_process([sys.executable, "-c", code], cwd, env_, out)

    r = StudioJobs(paths, StudioIndex(paths), launcher=fake, gpu_probe=lambda: None)
    runners.append(r)
    r.scripts_dir = tmp_path / "scripts"
    r.scripts_dir.mkdir()
    (r.scripts_dir / "score_validation.py").write_text("")

    with pytest.raises(StudioInvalidError, match="phải khác bộ huấn luyện"):
        submit(r, "run_v0", validation_dataset_id="yellowarm_pallet_l1")
    with pytest.raises(StudioInvalidError, match="không phải bộ validation"):
        submit(r, "run_v0", validation_dataset_id="dual_orca_pick_v1")  # không có meta/studio.json: không phải validation
    assert not [j for j in table(db, "job") if j["name"] == "run_v0"]  # đầu vào sai: không ghi job

    jid = submit(r, "run_v", validation_dataset_id="yellowarm_pallet_l1_val")
    assert json.loads(job(db, jid)["params"])["validation"]["id"] == "yellowarm_pallet_l1_val"
    wait_status(db, jid, "succeeded")
    val = wait_for(lambda: next((j for j in table(db, "job") if j["type"] == "validate" and j["status"] == "succeeded"),
                                None))
    assert json.loads(val["params"]) == {"run": "run_v", "validation": "yellowarm_pallet_l1_val",
                                         "result": "results/validation/run_v.json"}
    assert json.loads(val["result"])["best"] == {"checkpoint": "000002", "val_loss": 0.1}
    cmd = scored[0]
    assert cmd[cmd.index("--repo-id") + 1] == "local/yellowarm_pallet_l1_val"
    assert cmd[cmd.index("--run-dir") + 1].endswith("run_v")


def test_no_validation_job_without_a_validation_set(env):
    tree, db, _, _, make = env
    r = make()
    jid = submit(r, "run_nv")
    wait_status(db, jid, "succeeded")
    time.sleep(0.5)
    assert not [j for j in table(db, "job") if j["type"] == "validate"]


def test_holdout_episodes_spread_evenly():
    from src.services.studio_jobs import holdout_episodes

    held = holdout_episodes(200, 0.1)
    assert len(held) == 20 and held[0] == 5 and held[-1] == 195  # rải đều, không dồn về cuối (dataset gộp xếp theo món)
    assert len(holdout_episodes(47, 0.1)) == 5 and holdout_episodes(3, 0.1) == [1]
    assert holdout_episodes(1, 0.1) == [] and holdout_episodes(0, 0.1) == []  # không còn gì để train


def test_holdout_trains_on_the_rest_and_scores_the_held_out_part(env, runners, tmp_path):
    """Không có bộ validation đi cùng: giữ lại một phần episode; train trên phần còn lại; job `validate` chấm phần giữ lại."""
    tree, db, paths, launcher, _ = env
    # train trên một phần episode cần stats từng episode (LeRobot v3 có sẵn; dataset mẫu viết tay thì sinh trong test)
    add_episode_stats(paths.require_root() / "datasets" / "lerobot" / "yellowarm_pallet_l1")
    scored: list[list[str]] = []

    def fake(cmd, cwd, env_, out):
        if any(a.startswith("--job_name=") for a in cmd):
            return launcher(cmd, cwd, env_, out)
        scored.append(cmd)
        return studio_jobs.launch_process([sys.executable, "-c", "pass"], cwd, env_, out)

    r = StudioJobs(paths, StudioIndex(paths), launcher=fake, gpu_probe=lambda: None)
    runners.append(r)
    r.scripts_dir = tmp_path / "scripts"
    r.scripts_dir.mkdir()
    (r.scripts_dir / "score_validation.py").write_text("")

    with pytest.raises(StudioInvalidError, match="không cả hai"):
        submit(r, "run_h0", validation_dataset_id="x", validation_holdout=0.1)
    with pytest.raises(StudioInvalidError, match=r"\(0; 0,3\]"):
        submit(r, "run_h0", validation_holdout=0.5)

    jid = submit(r, "run_h", validation_holdout=0.3)
    params = json.loads(job(db, jid)["params"])
    held = params["validation"]["episodes"]
    assert params["validation"]["id"] == "yellowarm_pallet_l1" and held
    train_cmd = json.loads(job(db, jid)["command"])
    listed = next(a for a in train_cmd if a.startswith("--dataset.episodes="))
    kept = [int(e) for e in listed.split("=", 1)[1].strip("[]").split(",")]
    assert not set(kept) & set(held) and sorted(kept + held) == list(range(len(kept) + len(held)))
    wait_status(db, jid, "succeeded")
    wait_for(lambda: scored)
    cmd = scored[0]
    assert cmd[cmd.index("--episodes") + 1] == ",".join(map(str, held))
    assert cmd[cmd.index("--repo-id") + 1] == "local/yellowarm_pallet_l1"

    # lọc DR (spec 008) + giữ lại: phần giữ lại lấy trong các episode khớp bộ lọc, train trên phần còn lại của chúng
    jid = submit(r, "run_hf", validation_holdout=0.2, episodes=[1, 3, 5, 7, 9, 11, 13, 15, 17, 19])
    held = json.loads(job(db, jid)["params"])["validation"]["episodes"]
    listed = next(a for a in json.loads(job(db, jid)["command"]) if a.startswith("--dataset.episodes="))
    kept = [int(e) for e in listed.split("=", 1)[1].strip("[]").split(",")]
    assert len(held) == 2 and set(held) <= set(range(1, 20, 2)) and sorted(kept + held) == list(range(1, 20, 2))

def test_concurrent_submissions_queue_one_export(env, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    *_, make = env
    runner = make()
    monkeypatch.setattr(runner, "ensure_started", lambda: None)
    barrier = Barrier(2)

    def submit_export():
        barrier.wait(timeout=10)
        try:
            return runner.submit("export_bundle", "same_export", [], {}, gpu=False)
        except StudioConflictError:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = [pool.submit(submit_export) for _ in range(2)]
        assert sum(future.result() is not None for future in results) == 1

def test_native_policy_paths_are_confined_to_their_root(tmp_path):
    from src.services.policy_commands import _wsl_prefix, catalog_path, dataset_directory

    assert dataset_directory(tmp_path, "robot.v2") == tmp_path / "robot.v2"
    with pytest.raises(ValueError):
        dataset_directory(tmp_path, "nested/dataset")
    with pytest.raises(ValueError):
        catalog_path(tmp_path, tmp_path.parent)
    with pytest.raises(ValueError):
        _wsl_prefix(tmp_path, "invalid unit name")
