"""Chạy thử ước lượng GPU-giờ trước khi train (spec 002). Không cần GPU, lerobot hay dữ liệu thật.

Phần đầu: hàm thuần của `src/services/train_preflight.py`. Phần sau: worker `StudioJobs` với tiến trình lerobot giả
(`LEROBOT`) chạy qua `launch_process` thật, để kiểm chặn / đạt / quá giờ / lỗi / hủy trên máy chạy test.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from src.services import studio_jobs
from src.services.studio_indexer import StudioIndex, StudioLossCurves
from src.services.studio_jobs import StudioJobs
from src.services.train_preflight import (
    OVER_BUDGET_EXIT,
    PREFLIGHT_TIMEOUT_EXIT,
    PreflightConfig,
    PreflightEstimate,
    estimate,
    max_steps_within_budget,
    needs_preflight,
    over_budget_message,
    preflight_command,
    step_seconds_from_log,
)
from tests.studio_sample import make_db, make_sample_tree, seed_user_rows
from tests.test_services.test_studio_jobs import job, pid_alive, submit, wait_for, wait_status

CFG = PreflightConfig()


def line(step: str, updt: float, data: float = 0.0) -> bytes:
    return f"step:{step} smpl:8 ep:1 epch:0.01 loss:0.5 grdn:1.0 lr:1.0e-05 updt_s:{updt} data_s:{data}\n".encode()


# ------------------------------------------------------------------------------------------------ hàm thuần
def test_command_overrides_and_keeps_other_args(tmp_path):
    cmd = ["py", "-m", "lerobot.scripts.lerobot_train", "--policy.type=act", "--batch_size=8", "--steps=200000",
           "--log_freq=200", "--save_freq=10000", "--output_dir=/o/run", "--job_name=run"]
    out = preflight_command(cmd, CFG, tmp_path / "out", "preflight_7")
    assert out[:5] == cmd[:5]
    opt = {a.split("=", 1)[0]: a.split("=", 1)[1] for a in out if a.startswith("--")}
    assert opt["--steps"] == "30" and opt["--log_freq"] == "1" and opt["--save_freq"] == "30"
    assert opt["--save_checkpoint"] == "false" and opt["--output_dir"] == str(tmp_path / "out")
    assert opt["--job_name"] == "preflight_7" and opt["--batch_size"] == "8" and opt["--policy.type"] == "act"
    assert len([a for a in out if a.startswith("--steps=")]) == 1  # không trùng khóa


def test_command_adds_missing_args(tmp_path):
    out = preflight_command(["py", "--batch_size=4"], CFG, tmp_path, "p")
    assert "--save_checkpoint=false" in out and "--log_freq=1" in out and "--steps=30" in out


def test_step_seconds_skip_warmup_and_suffix():
    log = line("1", 9.0) + line("10", 9.0) + line("11", 0.2, 0.05) + line("12", 0.3, 0.05) + b"noise\n"
    assert step_seconds_from_log(log, 10) == (pytest.approx(0.3), 2)
    assert step_seconds_from_log(line("1.2K", 0.5) + line("2M", 0.7), 10) == (pytest.approx(0.6), 2)
    assert step_seconds_from_log(b"step:20 smpl:8 loss:0.5\n", 10) is None


def test_estimate_formula_and_wall_fallback():
    log = b"".join(line(str(s), 0.2) for s in range(1, 31))
    est = estimate(log, CFG, 100_000, wall_seconds=90.0)
    assert est.method == "log" and est.measured_steps == 20
    assert est.hours == pytest.approx(0.2 * 100_000 * 1.3 / 3600)
    wall = estimate(b"no step lines", CFG, 1000, wall_seconds=60.0)
    assert wall.method == "wall" and wall.step_seconds == pytest.approx(2.0) and wall.measured_steps == 30


def test_budget_edge_and_suggestion():
    est = PreflightEstimate(step_seconds=0.5, hours=24.0, method="log", measured_steps=20)
    assert not est.over(CFG)  # bằng ngân sách thì cho chạy
    assert PreflightEstimate(0.5, 24.01, "log", 20).over(CFG)
    fit = max_steps_within_budget(est, CFG)
    assert fit == int(24 * 3600 / (0.5 * 1.3))
    assert estimate(b"".join(line(str(s), 0.5) for s in range(11, 31)), CFG, fit, 1.0).hours <= 24
    msg = over_budget_message(PreflightEstimate(0.5, 31.2, "log", 20), CFG, 200_000, 8)
    assert "Bước nên làm" in msg and f"≤ {fit}" in msg and "batch_size (hiện 8)" in msg


def test_needs_preflight():
    assert not needs_preflight(None, 10_000)
    assert not needs_preflight(CFG, 30)
    assert needs_preflight(CFG, 31)


def test_as_result_fields():
    r = PreflightEstimate(0.123456, 1.23456, "log", 20).as_result(CFG, 98.76)
    assert r == {"estimate_hours": 1.23, "budget_hours": 24.0, "step_seconds": 0.1235, "method": "log",
                 "measured_steps": 20, "preflight_steps": 30, "safety": 1.3, "preflight_seconds": 98.8}


# ------------------------------------------------------------------------------------------------ tiến trình giả
# Lerobot giả: đọc tham số `--k=v` như lerobot; `--fake_*` do `PreflightLauncher` thêm. Như lerobot thật: từ chối khi
# `--output_dir` đã có; lưu checkpoint `<output_dir>/checkpoints/<steps>` trừ khi `--save_checkpoint=false`.
LEROBOT = """
import pathlib, sys, time
o = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--") and "=" in a)
out = pathlib.Path(o["output_dir"])
if out.exists():
    print("FileExistsError: output_dir already exists", flush=True); sys.exit(9)
time.sleep(float(o.get("fake_sleep", "0")))
steps, lf = int(o["steps"]), max(1, int(o.get("log_freq", "1")))
for s in range(1, steps + 1):
    if s % lf == 0:
        print(f"step:{s} smpl:{s * 8} ep:1 epch:0.1 loss:{o.get('fake_loss', '0.5')} grdn:1.0 lr:1e-05 "
              f"updt_s:{o.get('fake_updt', '0.2')} data_s:0.001 mem_gb:{o.get('fake_mem', '3.0')}", flush=True)
time.sleep(float(o.get("fake_hang", "0")))
code = int(o.get("fake_exit", "0"))
if code:
    sys.exit(code)
if o.get("save_checkpoint", "true") != "false":
    (out / "checkpoints" / f"{steps:06d}").mkdir(parents=True)
"""


class PreflightLauncher:
    """Chạy `LEROBOT` với tham số của lệnh thật; lần chạy thử (`--save_checkpoint=false`) và train thật cấu hình riêng."""

    def __init__(self, pre: dict | None = None, real: dict | None = None):
        self.pre = {"updt": "0.2", "loss": "9.9", "mem": "5.5", **(pre or {})}
        self.real = {"updt": "0.2", "loss": "0.5", "mem": "3.0", **(real or {})}
        self.calls: list[list[str]] = []

    def __call__(self, cmd, cwd, env, out):
        self.calls.append(list(cmd))
        fake = self.pre if "--save_checkpoint=false" in cmd else self.real
        args = [a for a in cmd if a.startswith("--")] + [f"--fake_{k}={v}" for k, v in fake.items()]
        return studio_jobs.launch_process([sys.executable, "-c", LEROBOT, *args], cwd, env, out)

    @property
    def preflights(self) -> list[list[str]]:
        return [c for c in self.calls if "--save_checkpoint=false" in c]


@pytest.fixture
def pf(tmp_path):
    """Cây mẫu + DB + Python train giả. `pf.make(cfg, launcher)` tạo runner có chạy thử."""
    tree = make_sample_tree(tmp_path / "sample")
    db = make_db(tmp_path / "studio.db")
    seed_user_rows(db)
    py = tmp_path / "env" / "python"
    py.parent.mkdir()
    py.write_text("")
    paths = tree.paths(db, train_python=py)
    StudioIndex(paths).reindex()
    made: list[StudioJobs] = []

    class Env:
        pass

    e = Env()
    e.tree, e.db, e.paths = tree, db, paths

    def make(cfg: PreflightConfig | None = CFG, launcher=None, gpu=lambda: None) -> StudioJobs:
        r = StudioJobs(paths, StudioIndex(paths), launcher=launcher or PreflightLauncher(), gpu_probe=gpu, preflight=cfg)
        made.append(r)
        return r

    e.make = make
    yield e
    for r in made:
        for p in list(r._procs.values()):
            studio_jobs.stop_process_tree(p)
        r.stop()


def result_of(db, jid) -> dict | None:
    raw = job(db, jid)["result"]
    return json.loads(raw) if raw else None


def job_log(paths, jid) -> str:
    return (paths.logs / "studio" / f"job_{jid}.log").read_text(encoding="utf-8", errors="replace")


def no_preflight_dirs(paths) -> bool:
    return not list((paths.logs / "studio").glob("preflight_*"))


def test_fake_lerobot_refuses_existing_output_dir(pf, tmp_path):
    """Tiến trình giả giữ đúng hành vi lerobot mà thiết kế dựa vào (research R8)."""
    import subprocess

    out = tmp_path / "exists"
    out.mkdir()
    r = subprocess.run([sys.executable, "-c", LEROBOT, f"--output_dir={out}", "--steps=1"], capture_output=True)
    assert r.returncode == 9


# ------------------------------------------------------------------------------------------------ US1: chặn
def test_over_budget_job_fails_with_reason_and_no_training(pf):
    launcher = PreflightLauncher()
    r = pf.make(PreflightConfig(budget_hours=0.005), launcher)
    jid = submit(r, "run_over", steps=1000)
    j = wait_status(pf.db, jid, "failed", "succeeded", "cancelled")
    assert j["status"] == "failed" and j["exit_code"] == OVER_BUDGET_EXIT
    res = result_of(pf.db, jid)
    assert set(res) == {"error", "preflight"} and "Bước nên làm" in res["error"]
    assert set(res["preflight"]) == {"estimate_hours", "budget_hours", "step_seconds", "method", "measured_steps",
                                     "preflight_steps", "safety", "preflight_seconds"}
    assert res["preflight"]["estimate_hours"] > 0.005 and res["preflight"]["method"] == "log"
    assert len(launcher.calls) == 1 and launcher.preflights == launcher.calls  # chỉ chạy thử, không train thật
    opt = {a.split("=", 1)[0]: a.split("=", 1)[1] for a in launcher.calls[0] if a.startswith("--")}
    assert Path(opt["--output_dir"]).parent == pf.paths.logs / "studio" / f"preflight_{jid}"
    assert opt["--steps"] == "30" and opt["--job_name"] == f"preflight_{jid}"
    assert not (pf.paths.outputs / "run_over").exists()
    assert not (pf.paths.results / "train_run_over.json").exists()
    text = job_log(pf.paths, jid)
    assert "[studio] preflight" in text and "vượt ngân sách" in text and "loss:9.9" in text  # giữ log chạy thử


def test_resubmit_with_suggested_steps_passes(pf):
    """SC-002: gửi lại với số bước được gợi ý thì qua chạy thử và train thật chạy."""
    launcher = PreflightLauncher()
    r = pf.make(PreflightConfig(budget_hours=0.005), launcher)
    first = submit(r, "run_try1", steps=1000)
    wait_status(pf.db, first, "failed")
    suggested = int(result_of(pf.db, first)["error"].split("≤ ")[1].split(" ")[0])
    assert 30 < suggested < 1000
    again = submit(r, "run_try2", steps=suggested)
    j = wait_status(pf.db, again, "succeeded", "failed", timeout=60)
    assert j["status"] == "succeeded", job_log(pf.paths, again)
    assert len(launcher.calls) == 3  # chặn (1 lần) + chạy thử và train thật của lần gửi lại


def test_gpu_busy_still_refused_before_preflight(pf):
    """FR-012: kiểm GPU trống đi trước chạy thử (mã 3 như cũ). Ước lượng bằng ngân sách: xem test_budget_edge_and_suggestion."""
    launcher = PreflightLauncher()
    r = pf.make(CFG, launcher, gpu=lambda: 1.0)
    jid = submit(r, "run_busy", steps=1000)
    j = wait_status(pf.db, jid, "failed")
    assert j["exit_code"] == 3 and launcher.calls == []


def test_blocked_job_keeps_log_and_record(pf):
    """FR-009, FR-016: thư mục tạm bị xóa nhưng log chạy thử còn trong log job; bản ghi job còn sau reindex."""
    r = pf.make(PreflightConfig(budget_hours=0.005))
    jid = submit(r, "run_keep", steps=1000, batch_size=4)
    wait_status(pf.db, jid, "failed")
    assert no_preflight_dirs(pf.paths)
    assert job_log(pf.paths, jid).count("loss:9.9") == 30
    StudioIndex(pf.paths).reindex()
    j = job(pf.db, jid)
    params = json.loads(j["params"])
    assert (params["model"], params["dataset"], params["steps"], params["batch_size"]) == ("act", "yellowarm_pallet_l1", 1000, 4)
    assert result_of(pf.db, jid)["preflight"]["estimate_hours"] > 0.005 and j["exit_code"] == OVER_BUDGET_EXIT


# ------------------------------------------------------------------------------------------------ US2: đạt
def test_passing_job_trains_from_scratch_with_estimate(pf):
    launcher = PreflightLauncher()
    r = pf.make(CFG, launcher)
    jid = submit(r, "run_ok", steps=100)
    j = wait_status(pf.db, jid, "succeeded", "failed", timeout=60)
    assert j["status"] == "succeeded", job_log(pf.paths, jid)
    assert len(launcher.calls) == 2 and launcher.calls[0] in launcher.preflights
    assert launcher.calls[1] == json.loads(j["command"])  # train thật đúng lệnh gốc, từ bước 0
    res = result_of(pf.db, jid)
    assert {"summary", "finished", "checkpoints", "final_loss", "preflight"} <= set(res)
    assert res["finished"] is True and res["checkpoints"] == ["000100"]
    assert res["preflight"]["estimate_hours"] < CFG.budget_hours
    assert no_preflight_dirs(pf.paths)
    assert j["pid"] and j["started"]


def test_passing_job_log_summary_and_loss_curve_not_mixed(pf):
    """Research R5: dòng `step:` của chạy thử (loss 9.9, mem 5.5) không lẫn vào tóm tắt huấn luyện và đường loss."""
    r = pf.make(CFG, PreflightLauncher())
    jid = submit(r, "run_clean", steps=100)
    wait_status(pf.db, jid, "succeeded", timeout=60)
    text = job_log(pf.paths, jid)
    assert "loss:9.9" not in text and "[studio] preflight:" in text and ": đạt" in text
    assert text.index("[studio] preflight:") < text.index(" start: ")
    summary = json.loads((pf.paths.results / "train_run_clean.json").read_text(encoding="utf-8"))
    assert summary["loss_first_log"] == 0.5 and summary["peak_mem_gb_logged"] == 3.0
    assert summary["last_logged_step"] == "100"
    curve = StudioLossCurves(pf.paths).loss_curve("run_clean")
    assert curve.points and all(loss == 0.5 for _, loss in curve.points)


def test_wall_hours_counts_only_real_training(pf):
    launcher = PreflightLauncher(pre={"sleep": "3"})
    r = pf.make(CFG, launcher)
    jid = submit(r, "run_wall", steps=100)
    wait_status(pf.db, jid, "succeeded", timeout=60)
    summary = json.loads((pf.paths.results / "train_run_wall.json").read_text(encoding="utf-8"))
    assert summary["wall_hours"] * 3600 < result_of(pf.db, jid)["preflight"]["preflight_seconds"]


def test_short_job_runs_without_preflight(pf):
    """FR-010: job không dài hơn lần chạy thử thì chạy thẳng."""
    launcher = PreflightLauncher()
    r = pf.make(CFG, launcher)
    jid = submit(r, "run_short", steps=20)
    wait_status(pf.db, jid, "succeeded", timeout=60)
    assert len(launcher.calls) == 1 and not launcher.preflights
    assert "[studio] preflight" not in job_log(pf.paths, jid) and "preflight" not in result_of(pf.db, jid)


# ------------------------------------------------------------------------------------------------ US3: quá giờ, lỗi, hủy
def test_preflight_timeout_stops_process_and_fails(pf):
    launcher = PreflightLauncher(pre={"hang": "60"})
    r = pf.make(PreflightConfig(timeout_s=1.5), launcher)
    jid = submit(r, "run_timeout", steps=100)
    j = wait_status(pf.db, jid, "failed", "succeeded", "cancelled", timeout=60)
    assert j["status"] == "failed" and j["exit_code"] == PREFLIGHT_TIMEOUT_EXIT
    res = result_of(pf.db, jid)
    assert res["stage"] == "preflight" and "quá" in res["error"] and "Bước nên làm" in res["error"]
    assert len(launcher.calls) == 1
    wait_for(lambda: not pid_alive(j["pid"]), timeout=20)
    assert no_preflight_dirs(pf.paths) and "loss:9.9" in job_log(pf.paths, jid)


def test_preflight_error_fails_and_keeps_log(pf):
    launcher = PreflightLauncher(pre={"exit": "2"})
    r = pf.make(CFG, launcher)
    jid = submit(r, "run_err", steps=100)
    j = wait_status(pf.db, jid, "failed", "succeeded", timeout=60)
    assert j["status"] == "failed" and j["exit_code"] == 2 and len(launcher.calls) == 1
    res = result_of(pf.db, jid)
    assert res["stage"] == "preflight" and "mã thoát 2" in res["error"]
    assert job_log(pf.paths, jid).count("loss:9.9") == 30 and no_preflight_dirs(pf.paths)
    assert not (pf.paths.results / "train_run_err.json").exists()


def test_cancel_during_preflight(pf):
    """FR-008 + FR-009 (phần hủy của T040): hủy khi đang chạy thử → cancelled, không train thật, log chạy thử còn."""
    launcher = PreflightLauncher(pre={"hang": "60"})
    r = pf.make(CFG, launcher)
    jid = submit(r, "run_cancel", steps=100)
    wait_for(lambda: job(pf.db, jid)["status"] == "running" and launcher.calls)
    wait_for(lambda: b"step:30" in (pf.paths.logs / "studio" / f"preflight_{jid}" / "preflight.log").read_bytes())
    pid = job(pf.db, jid)["pid"]
    assert r.cancel(jid) == "cancelling"
    j = wait_status(pf.db, jid, "cancelled", "failed", "succeeded", timeout=60)
    assert j["status"] == "cancelled" and len(launcher.calls) == 1
    wait_for(lambda: not pid_alive(pid), timeout=20)
    assert no_preflight_dirs(pf.paths) and job_log(pf.paths, jid).count("loss:9.9") == 30
    assert result_of(pf.db, jid) is None and not (pf.paths.outputs / "run_cancel").exists()


def test_cancel_between_preflight_and_training(pf):
    """Research R7: lệnh hủy đến đúng lúc chạy thử vừa đạt → không khởi động train thật."""
    launcher = PreflightLauncher()
    r = pf.make(CFG, launcher)
    original = r._run_preflight

    def preflight_then_cancel(job_row, *a):
        out = original(job_row, *a)
        with r._lock:
            r._cancel.add(job_row["id"])
        return out

    r._run_preflight = preflight_then_cancel
    jid = submit(r, "run_between", steps=100)
    j = wait_status(pf.db, jid, "cancelled", "failed", "succeeded", timeout=60)
    assert j["status"] == "cancelled" and len(launcher.calls) == 1
    assert not (pf.paths.outputs / "run_between").exists()


def test_start_removes_leftover_preflight_dirs(pf):
    left = pf.paths.logs / "studio" / "preflight_99"
    (left / "out").mkdir(parents=True)
    (left / "preflight.log").write_text("x")
    pf.make(CFG).start()
    assert not left.exists()


# ------------------------------------------------------------------------------------------------ US4: cấu hình
PREFLIGHT_ENV = ("STUDIO_PREFLIGHT_ENABLED", "STUDIO_PREFLIGHT_STEPS", "STUDIO_PREFLIGHT_SKIP", "STUDIO_PREFLIGHT_SAFETY",
                 "STUDIO_GPU_HOURS_BUDGET", "STUDIO_PREFLIGHT_TIMEOUT_S")


@pytest.fixture
def clean_env(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # Settings đọc .env theo thư mục hiện tại: thư mục trống thì không có .env của máy dev
    for k in PREFLIGHT_ENV:
        monkeypatch.delenv(k, raising=False)
    return monkeypatch


def test_settings_defaults_and_overrides(clean_env):
    from src.config import Settings
    from src.main import preflight_from_settings

    assert preflight_from_settings(Settings()) == PreflightConfig()  # mặc định = contracts/configuration.md
    for k, v in zip(PREFLIGHT_ENV, ("true", "40", "5", "1.5", "12", "300"), strict=True):
        clean_env.setenv(k, v)
    assert preflight_from_settings(Settings()) == PreflightConfig(steps=40, skip=5, safety=1.5, budget_hours=12.0,
                                                                  timeout_s=300.0)
    clean_env.setenv("STUDIO_PREFLIGHT_ENABLED", "false")
    assert preflight_from_settings(Settings()) is None


@pytest.mark.parametrize(("key", "value"), [("STUDIO_PREFLIGHT_STEPS", "1"), ("STUDIO_PREFLIGHT_SAFETY", "0.5"),
                                            ("STUDIO_GPU_HOURS_BUDGET", "0"), ("STUDIO_PREFLIGHT_TIMEOUT_S", "0")])
def test_settings_out_of_range_rejected(clean_env, key, value):
    from pydantic import ValidationError

    from src.config import Settings

    clean_env.setenv(key, value)
    with pytest.raises(ValidationError):
        Settings()


def test_wire_training_passes_preflight_and_disabled_runs_like_old_backend(pf):
    from fastapi import FastAPI

    from src.main import wire_training

    target = FastAPI()
    wire_training(target, pf.paths)
    assert target.state.job_runner.preflight is None  # mặc định của test / bộ đối chiếu
    wire_training(target, pf.paths, preflight=CFG)
    assert target.state.job_runner.preflight == CFG
    launcher = PreflightLauncher()
    r = pf.make(None, launcher)  # tắt chạy thử
    jid = submit(r, "run_off", steps=100)
    wait_status(pf.db, jid, "succeeded", timeout=60)
    assert len(launcher.calls) == 1 and "preflight" not in result_of(pf.db, jid)
