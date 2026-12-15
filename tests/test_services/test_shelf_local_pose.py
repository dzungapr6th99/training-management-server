"""Bài test tư thế vật P01 / P02: hình học (shelf_local_pose.py, không cần Isaac), chạy lại E01 trong shelf_local_eval.py,
và chấm chỉ cảnh báo (không vào bảng Đạt / Không đạt, phễu, chỉ số nghiệp vụ)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from src.services import shelf_local as sl

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "apps" / "Training-Management-Server" / "scripts"))
import shelf_local_eval as sle  # noqa: E402
import shelf_local_pose as lp  # noqa: E402

SUGAR = ("box", (0.08, 0.065, 0.16))
CRACKER = ("box", (0.10, 0.07, 0.12))
CAN = ("cyl", (0.07, 0.07, 0.11))


def test_suite_lists_stay_in_sync():
    assert lp.POSE_SUITES == sl.POSE_SUITES == sle.POSE_SUITES
    assert not set(sl.POSE_SUITES) & set(sl.SUITE_ORDER)  # no slot seeds: they replay E01


def test_yaw_limit_follows_the_open_gripper():
    assert lp.yaw_limit_deg(*CAN) is None  # any turn fits a cylinder
    assert lp.yaw_limit_deg(*CRACKER) < lp.UPRIGHT  # 7 cm wide already: no dev turn
    lim = lp.yaw_limit_deg(*SUGAR)
    assert 7.0 <= lim <= 8.0
    a = np.radians(lim)
    assert 0.08 * np.sin(a) + 0.065 * np.cos(a) <= lp.GRIP_OPEN - lp.GRIP_MARGIN + 1e-9


def test_kinds_per_split_and_item():
    assert lp.kinds("P01", "dev", *SUGAR, True) == ("lean", "lean", "yaw")
    assert lp.kinds("P01", "dev", *CRACKER, True) == ("lean", "lean")  # no turn the gripper can take
    assert "yaw_wide" not in lp.kinds("P01", "test", *CAN, True)  # any turn fits a cylinder
    assert lp.kinds("P02", "dev", *SUGAR, True) == ()  # P02 is test only
    assert lp.kinds("P02", "test", *SUGAR, False) == ("jumbled",)  # nothing to lean onto the target


def test_draws_repeat_per_scene_and_differ_between_scenes():
    a, b = lp.stress_rng("P01", "E01-dev-3"), lp.stress_rng("P01", "E01-dev-3")
    assert a.random() == b.random()
    assert lp.stress_rng("P01", "E01-dev-3").random() != lp.stress_rng("P01", "E01-dev-4").random()


def test_dev_yaw_stays_graspable_and_test_yaw_goes_past_it():
    rng = np.random.default_rng(0)
    lim = lp.yaw_limit_deg(*SUGAR)
    assert all(abs(lp.yaw_for("yaw", *SUGAR, rng)) <= lim for _ in range(50))
    assert all(lim < abs(lp.yaw_for("yaw_wide", *SUGAR, rng)) <= 90.0 for _ in range(50))


def test_lean_pose_touches_the_support_and_rests_on_the_floor():
    pos, q = lp.lean_pose(*SUGAR, (0.60, 0.0, 1.0), 20.0, 0.0, 1.0, 0.10, 0.95, 0.56)
    pts = lp.world_points(*SUGAR, pos, q)
    assert lp.tilt_deg(q) == pytest.approx(20.0)
    assert pts[:, 1].max() == pytest.approx(0.099)  # 1 mm short of the support face
    assert pts[:, 2].min() == pytest.approx(0.951)  # 1 mm above the floor
    assert pts[:, 0].min() >= 0.56 - 1e-9
    # the other way: top toward -y
    pos, q = lp.lean_pose(*SUGAR, (0.60, 0.0, 1.0), 20.0, 0.0, -1.0, -0.10, 0.95, 0.56)
    assert lp.world_points(*SUGAR, pos, q)[:, 1].min() == pytest.approx(-0.099)


def test_measured_class_and_reached():
    assert [lp.measured_class(t) for t in (2, 20, 90, 175)] == ["upright", "lean", "lying", "upside_down"]
    assert lp.reached("lean", 20.0, 0.0, 0.0, *SUGAR) and not lp.reached("lean", 40.0, 0.0, 0.0, *SUGAR)
    assert lp.reached("yaw", 1.0, 5.0, 5.0, *SUGAR) and not lp.reached("yaw", 1.0, 20.0, 20.0, *SUGAR)
    assert lp.reached("yaw_wide", 1.0, 30.0, 30.0, *SUGAR)
    assert lp.reached("lying", 90.0, 0.0, 0.0, *CAN) and not lp.reached("lying", 60.0, 0.0, 0.0, *CAN)
    assert lp.reached("upside_down", 179.0, 0.0, 0.0, *SUGAR)


def test_graspable_upright_lying_and_turned():
    grip_z = 0.95 + 0.085
    up = lp.graspable(*SUGAR, (0.6, 0.0, 0.95 + 0.08), (1.0, 0.0, 0.0, 0.0), grip_z)
    assert up["feasible"] and up["section_width_m"] == pytest.approx(0.065, abs=1e-3)
    across = lp.quat_axis_angle((1.0, 0.0, 0.0), 90.0)  # lying across the bin: 16 cm across the fingers, 6.5 cm high
    flat = lp.graspable(*SUGAR, (0.6, 0.0, 0.95 + 0.0325), across, grip_z)
    assert not flat["feasible"]
    wide = lp.graspable(*SUGAR, (0.6, 0.0, 1.03), lp.quat_axis_angle((0.0, 0.0, 1.0), 60.0), grip_z)
    assert not wide["feasible"]
    assert lp.graspable(*CAN, (0.6, 0.0, 0.95 + 0.055), lp.quat_axis_angle((0.0, 0.0, 1.0), 60.0), grip_z)["feasible"]


# ------------------------------------------------------------------------------------------------ eval script
class FakeProc:
    def __init__(self, cmd, stdout=None, **kw):
        self.cmd, self.pid = cmd, 1
        if hasattr(stdout, "write"):
            stdout.write(b"listening\n")
            stdout.flush()

    def poll(self):
        return None


def test_pose_suites_replay_e01_with_the_run_controller_and_no_rounds(monkeypatch, tmp_path):
    scenes = tmp_path / "bench" / "scenes"
    scenes.mkdir(parents=True)
    (scenes / "E01.jsonl").write_text("\n".join(json.dumps({"id": f"E01-dev-{i}", "feasible": True}) for i in range(5)),
                                      encoding="utf-8")
    used = tmp_path / "used.json"
    used.write_text(json.dumps(["P01:E01-dev-0", "F01:E01-dev-1"]), encoding="utf-8")
    cmds = []

    def popen(cmd, **kw):
        cmds.append(cmd)
        if "--pose-stress" in cmd:  # the sim writes its E01 records; the script renames them
            out = Path(cmd[cmd.index("--results-json") + 1])
            skip = json.loads(Path(cmd[cmd.index("--skip-used") + 1]).read_text(encoding="utf-8"))
            assert skip == ["E01-dev-0"]
            out.write_text(json.dumps({"scenario": "E01-dev-2", "suite": "E01", "success": False}) + "\n",
                           encoding="utf-8")
        return FakeProc(cmd, **kw)

    monkeypatch.setattr(sle.subprocess, "Popen", popen)
    monkeypatch.setattr(sle, "stream", lambda p: 0)
    monkeypatch.setattr(sle, "kill_tree", lambda p: None)
    results = tmp_path / "r.jsonl"
    monkeypatch.setattr(sys, "argv", ["shelf_local_eval.py", "--isaac", "isaac.bat", "--bench-dir", str(tmp_path / "bench"),
                                      "--version", "v1", "--split", "dev", "--suites", "P01:2", "--skip-used", str(used),
                                      "--results", str(results), "--run-id", "R", "--checkpoint", str(tmp_path),
                                      "--round", "10", "--stop-below", "0.8"])
    assert sle.main() == 0
    (sim,) = [c for c in cmds if "shelf_local_sim.py" in c]
    s = " ".join(sim)
    assert "--trials-per-suite E01:2" in s and "--pose-stress P01" in s and "--mode policy" in s
    assert "--round" not in s and "--stop-below" not in s  # warnings only: no early stop
    (rec,) = [json.loads(x) for x in results.read_text(encoding="utf-8").splitlines()]
    assert (rec["suite"], rec["scenario"]) == ("P01", "P01:E01-dev-2")


# ------------------------------------------------------------------------------------------------ chấm
KEY = {"task": sl.TASK, "label": "act_v1", "version": "v1", "split": "dev", "sim_version": "s1", "threshold": 0.8}


def _t(sc, suite, ok, pose=None, **kw):
    return {"scenario": sc, "suite": suite, "split": "dev", "success": ok, "stage": "placed" if ok else "handoff",
            "scope": {}, "fc": {k: False for k in sl.FC_KEYS}, **({"pose_stress": pose} if pose else {}), **kw}


def test_pose_trials_are_warnings_outside_the_verdict():
    run = {"run_id": "r1", "kind": "screening", "suites": {"E01": 3, "P01": 4}, "started": "2026-12-07T10:00",
           "status": "done", **KEY}
    rows = [_t(f"E01-dev-{i}", "E01", True) for i in range(3)]
    rows += [_t("P01:E01-dev-0", "P01", True, {"kind": "lean", "feasible": True}),
             _t("P01:E01-dev-1", "P01", False, {"kind": "lean", "feasible": True}, dragged=["soup can"]),
             _t("P01:E01-dev-2", "P01", False, {"kind": "yaw", "feasible": False}),
             _t("P01:E01-dev-3", "P01", False, {"kind": "yaw", "ok": False}, stage="refused")]  # pose not reached
    out = sl.pool([run], {"r1": rows}, KEY)
    assert [s["suite"] for s in out["suites"] if s["n"]] == ["E01"]
    assert all(s["suite"] not in sl.POSE_SUITES for s in out["suites"])
    assert out["progress"]["n"] == 3 and out["metrics"]["overall_n"] == 3  # P01 not in the funnel or the metrics
    (p01,) = out["pose_suites"]
    assert p01["suite"] == "P01" and p01["n"] == 3 and p01["infeasible_n"] == 1
    assert (p01["feasible"]["k"], p01["feasible"]["n"]) == (1, 2)
    assert (p01["safe"]["k"], p01["safe"]["n"]) == (2, 3)  # the dragged trial is not a safe failure
    assert {k["kind"]: (k["n"], k["success"], k["feasible_n"], k["safe"]) for k in p01["by_kind"]} == {
        "lean": (2, 1, 2, 1), "yaw": (1, 0, 0, 1)}


def test_no_pose_trials_no_pose_table():
    run = {"run_id": "r1", "kind": "screening", "suites": {"E01": 1}, "started": "2026-12-07T10:00", "status": "done",
           **KEY}
    assert sl.pool([run], {"r1": [_t("E01-dev-0", "E01", True)]}, KEY)["pose_suites"] == []
