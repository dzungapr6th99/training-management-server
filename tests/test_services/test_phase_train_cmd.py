"""Lệnh train khi bật lấy mẫu theo khâu (spec 009 US2, T064): phase_plan.json + launcher, tắt thì lệnh như cũ;
chunk_size theo loại model / checkpoint cha; báo cáo tỉ lệ khâu đọc vào trang run. Không GPU."""

from __future__ import annotations

import json

from src.services import studio_jobs
from src.services.studio_indexer import phase_report
from tests.test_services.test_studio_jobs import env, runners  # noqa: F401  (fixture)

ARGS = {"dataset_id": "yellowarm_pallet_l1", "model_type": "act", "steps": 100, "batch_size": 8}
PS = {"enabled": True, "method": "gripper-event-v1", "k": {"squeeze": 3.69}, "lead_in_frames": {"squeeze": 15},
      "shares_after": {"reach": 0.45, "squeeze": 0.25, "extract": 0.30}, "lead_in_share": 0.25,
      "episodes": [{"episode_index": 0, "weights": [[44, 74, 3.69]]}]}


def capture(r):
    got = {}

    def submit(jtype, name, cmd, params, gpu=True):
        got.update(cmd=cmd, params=params)
        return 1

    r.submit = submit
    return got


def test_phase_sampling_writes_plan_and_uses_launcher(env):  # noqa: F811
    _, _, paths, _, make = env
    r = make()
    got = capture(r)
    r.submit_train(**ARGS, run_name="plain")
    plain = got["cmd"]
    assert plain[1:3] == studio_jobs.TRAIN_MODULE and "phase_sampling" not in got["params"]
    r.submit_train(**ARGS, run_name="phased", extra_params={"phase_sampling": PS})
    cmd, params = got["cmd"], got["params"]
    plan_file = paths.outputs / "phased.phase_plan.json"
    assert cmd[1] == str(r.scripts_dir / "phase_train.py") and cmd[2] == f"--phase-plan={plan_file}"
    assert [c.replace("phased", "plain") for c in cmd[3:]] == plain[3:]  # cùng mọi cờ
    plan = json.loads(plan_file.read_text())
    assert plan["episodes"] and plan["batch_size"] == 8
    assert "episodes" not in params["phase_sampling"] and params["phase_sampling"]["k"] == {"squeeze": 3.69}
    assert not (paths.outputs / "phased").exists()  # lerobot từ chối output_dir đã có


def test_plain_command_unchanged_when_off(env):  # noqa: F811
    *_, make = env
    r = make()
    got = capture(r)
    cmd0, _ = r.build_train(**ARGS, run_name="same")
    r.submit_train(**ARGS, run_name="same", extra_params={"phase_sampling": {"enabled": False}})
    assert got["cmd"] == cmd0


def test_turbovla_gets_flag_on_its_own_script(env, monkeypatch):  # noqa: F811
    _, _, paths, _, make = env
    r = make()
    cmd = [str(paths.train_python), "-u", "turbovla_policy.py", "train", "--steps=10"]
    out, slim = r._with_phase_plan(cmd, "turbovla", "tv1", 8, PS)
    assert out[:-1] == cmd and out[-1] == f"--phase-plan={paths.outputs / 'tv1.phase_plan.json'}"
    assert slim["plan_file"].endswith("tv1.phase_plan.json")


def test_chunk_size_defaults_and_parent_checkpoint(env):  # noqa: F811
    _, _, paths, _, make = env
    r = make()
    assert r.chunk_size_for("act") == 100 and r.chunk_size_for("smolvla") == 50 and r.chunk_size_for("turbovla") == 16
    with paths.session() as con:
        m = con.execute("SELECT id, path FROM model LIMIT 1").fetchone()
    cfg = paths.require_root() / m[1] / "config.json"
    old = cfg.read_text(encoding="utf-8") if cfg.is_file() else None
    data = json.loads(old) if old else {}
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text(json.dumps({**data, "chunk_size": 42}), encoding="utf-8")
    try:
        assert r.chunk_size_for("act", m[0]) == 42
    finally:
        if old is not None:
            cfg.write_text(old, encoding="utf-8")
    assert r.chunk_size_for("act", "no/such") == 100


def test_indexer_reads_phase_report(tmp_path):
    (tmp_path / "run1").mkdir()
    (tmp_path / "run1" / "phase_report.json").write_text(json.dumps({"achieved_epoch1": {"squeeze": 0.25}}))
    assert phase_report(tmp_path, "run1") == {"achieved_epoch1": {"squeeze": 0.25}}
    assert phase_report(tmp_path, "run2") is None


# --- launcher phase_train.py với lerobot giả (không GPU): thay sampler, ghi phase_report, sai phiên bản thì thoát 2
def _fake_lerobot(monkeypatch, version, seen):
    import sys
    import types

    pkg = types.ModuleType("lerobot")
    pkg.__version__ = version
    scripts = types.ModuleType("lerobot.scripts")
    lt = types.ModuleType("lerobot.scripts.lerobot_train")

    class EpisodeAwareSampler:  # bản gốc: không được dùng khi launcher đã thay
        def __init__(self, *a, **k):
            raise AssertionError("sampler gốc của lerobot vẫn được dùng")

    def main():
        s = lt.EpisodeAwareSampler([0, 140, 276], [140, 276, 430], shuffle=True, seed=0)
        seen["order"] = list(iter(s))
        seen["argv"] = list(sys.argv[1:])

    lt.EpisodeAwareSampler, lt.main = EpisodeAwareSampler, main
    for name, m in (("lerobot", pkg), ("lerobot.scripts", scripts), ("lerobot.scripts.lerobot_train", lt)):
        monkeypatch.setitem(sys.modules, name, m)


def _plan_file(tmp_path):
    from tests.test_services.test_phase_sampler import plan

    f = tmp_path / "run.phase_plan.json"
    f.write_text(json.dumps(plan()), encoding="utf-8")
    return f


def test_launcher_patches_sampler_and_writes_report(tmp_path, monkeypatch):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "apps" / "Training-Management-Server" / "scripts"))
    import phase_train

    seen = {}
    _fake_lerobot(monkeypatch, "0.6.1", seen)
    out = tmp_path / "out"
    code = phase_train.main([f"--phase-plan={_plan_file(tmp_path)}", "--steps=200", "--batch_size=8",
                             f"--output_dir={out}", "--policy.type=act"])
    assert code == 0 and "--phase-plan" not in " ".join(seen["argv"]) and "--policy.type=act" in seen["argv"]
    assert set(seen["order"]) == set(range(430)) and len(seen["order"]) > 430  # khung kẹp được lặp
    rep = json.loads((out / "phase_report.json").read_text())
    assert rep["achieved_run"]["squeeze"] > 0.2


def test_launcher_refuses_other_lerobot_version(tmp_path, monkeypatch):
    import phase_train

    _fake_lerobot(monkeypatch, "0.7.0", {})
    assert phase_train.main([f"--phase-plan={_plan_file(tmp_path)}", "--steps=10"]) == 2
