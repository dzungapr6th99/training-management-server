"""F01–F04 / P01–P02 với khoảng train của checkpoint: như E01 (bố cục đã lưu + nhiễu rút trong khoảng train) cộng phần riêng
của suite, không lọc kịch bản E01 đã lưu theo khoảng. Lỗi cũ: checkpoint train lệch khỏi giá trị đã lưu (visual 15–40, kịch
bản ~50) thì F0x / P0x không còn lượt nào và bị bỏ âm thầm. Không có khoảng train (expert, baseline): chạy lại như đã lưu."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from src.models.shelf_local import ShelfLocalScreeningRequest
from tests.test_services.test_flow_jobs import make  # noqa: F401  (fixture `make`)
from tests.test_services.test_shelf_local_jobs import local  # noqa: F401  (fixture `local`)
from tests.test_services.test_shelf_local_pose import FakeProc

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "apps" / "Training-Management-Server" / "scripts"))
import shelf_local_eval as sle  # noqa: E402

AWAY = {"visual": [15, 40], "spatial": [30, 70], "physical": [30, 70]}  # trained away from the saved visual 50
SAVED = {"visual": 50.0, "spatial": 50.0, "physical": 50.0}


def write_saved(root, n=4):
    d = root / "benchmarks" / "shelfpicking_local_data" / "v1" / "dev"
    (d / "scenes").mkdir(parents=True, exist_ok=True)
    (d / "manifest.json").write_text(json.dumps({"map": "local-map-v1", "fc_version": "fc-v1", "suites": ["E01"]}))
    (d / "scenes" / "E01.jsonl").write_text("".join(
        json.dumps({"id": f"E01-dev-{i}", "suite": "E01", "slot": i, "seed": 100 + i, "feasible": True, "scope": SAVED,
                    "target": "soup can", "items": ["soup can"], "task": "pick"}) + "\n" for i in range(n)))


def _cmd(jobs):
    return jobs.jobs[-1]["cmd"]


def test_fault_and_pose_suites_draw_noise_inside_the_train_range(local, monkeypatch):  # noqa: F811
    svc, jobs, root = local
    monkeypatch.setattr(svc, "_train_ranges", lambda m: AWAY)
    write_saved(root)
    svc.submit_screening(ShelfLocalScreeningRequest(version="v1", model_id="act_local/030000",
                                                    suites=["E01", "F01", "P01"], trials_per_suite=2))
    cmd = _cmd(jobs)
    assert cmd[cmd.index("--suites") + 1] == "E01:2,F01:2,P01:2"  # before: F01 / P01 dropped (short 0)
    plan = json.loads(Path(cmd[cmd.index("--trial-plan") + 1]).read_text())
    by_suite = {s: [t for t in plan if t["suite"] == s] for s in ("E01", "F01", "P01")}
    assert all(len(v) == 2 for v in by_suite.values())
    for s in ("F01", "P01"):
        assert all(t["id"].startswith(f"id:{s}:") and t["part"] == "id" for t in by_suite[s])
        assert all(15 <= t["scope"]["visual"] <= 40 and 30 <= t["scope"]["physical"] <= 70 for t in by_suite[s])
    run = svc.list_runs("v1", "dev", "act_local/030000")[0]
    assert run.suites == {"E01": 2, "F01": 2, "P01": 2} and not run.short
    # chạy tiếp: không lặp trial đã đặt chỗ
    svc.submit_screening(ShelfLocalScreeningRequest(version="v1", model_id="act_local/030000", suites=["P01"],
                                                    trials_per_suite=2))
    again = json.loads(Path(_cmd(jobs)[_cmd(jobs).index("--trial-plan") + 1]).read_text())
    assert again and not {t["id"] for t in again} & {t["id"] for t in by_suite["P01"]}


def test_without_train_range_pose_suites_replay_the_saved_scenes(local):  # noqa: F811
    svc, jobs, root = local
    write_saved(root)
    svc.submit_screening(ShelfLocalScreeningRequest(version="v1", suites=["E01", "P01"], trials_per_suite=2))
    cmd = _cmd(jobs)
    assert "--trial-plan" not in cmd and cmd[cmd.index("--suites") + 1] == "E01:2,P01:2"


def test_screening_reuses_layouts_with_distant_dr_once_fresh_ones_run_out(local, monkeypatch):  # noqa: F811
    svc, jobs, root = local
    monkeypatch.setattr(svc, "_train_ranges", lambda m: AWAY)
    write_saved(root, n=1)  # one saved layout, three trials asked per suite
    svc.submit_screening(ShelfLocalScreeningRequest(version="v1", model_id="act_local/030000", suites=["E01", "P01"],
                                                    trials_per_suite=3))
    cmd = _cmd(jobs)
    plan = json.loads(Path(cmd[cmd.index("--trial-plan") + 1]).read_text())
    run = svc.list_runs("v1", "dev", "act_local/030000")[0]
    assert run.suites == {"E01": 3, "P01": 3} and not run.short
    for s in ("E01", "P01"):
        rows = [t for t in plan if t["suite"] == s]
        assert {t["layout"] for t in rows} == {"E01-dev-0"} and sum(":dr:" in t["id"] for t in rows) == 2
        for a in rows:  # every pair differs by at least min_dr_delta on a drawn factor
            for b in rows:
                if a is not b:
                    assert max(abs(a["scope"][k] - b["scope"][k]) for k in ("visual", "physical")) >= svc.min_dr_delta


# ------------------------------------------------------------------------------------------------ eval script
def test_eval_runs_planned_replay_suites_in_their_own_launch(monkeypatch, tmp_path):
    bench = tmp_path / "bench"
    (bench / "scenes").mkdir(parents=True)
    (bench / "scenes" / "E01.jsonl").write_text("", encoding="utf-8")  # no saved E01 scene: nothing to build or replay
    items = [{"id": f"id:{s}:E07-dev-0", "suite": s, "part": "id", "seed": 1, "scope": SAVED} for s in ("E01", "P01")]
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(items), encoding="utf-8")
    cmds = []

    def popen(cmd, **kw):
        cmds.append(cmd)
        if "shelf_local_sim.py" in cmd:
            sub = json.loads(Path(cmd[cmd.index("--trial-plan") + 1]).read_text(encoding="utf-8"))
            if "--pose-stress" in cmd:
                assert [x["suite"] for x in sub] == ["P01"] and "--trials-per-suite" not in cmd
                Path(cmd[cmd.index("--results-json") + 1]).write_text(
                    json.dumps({"scenario": "id:P01:E07-dev-0", "suite": "P01", "success": True}) + "\n", encoding="utf-8")
            else:
                assert [x["suite"] for x in sub] == ["E01"]  # the normal pass never runs a replay suite's items
        return FakeProc(cmd, **kw)

    monkeypatch.setattr(sle.subprocess, "Popen", popen)
    monkeypatch.setattr(sle, "stream", lambda p: 0)
    monkeypatch.setattr(sle, "kill_tree", lambda p: None)
    results = tmp_path / "r.jsonl"
    monkeypatch.setattr(sys, "argv", ["shelf_local_eval.py", "--isaac", "isaac.bat", "--bench-dir", str(bench),
                                      "--version", "v1", "--split", "dev", "--suites", "E01:1,P01:1",
                                      "--trial-plan", str(plan), "--results", str(results), "--run-id", "R",
                                      "--checkpoint", str(tmp_path), "--media-dir", str(tmp_path / "m")])
    assert sle.main() == 0
    sims = [c for c in cmds if "shelf_local_sim.py" in c]
    assert len(sims) == 2 and not any("scenarios" in c for c in sims)  # no scene building for planned suites
    (rec,) = [json.loads(x) for x in results.read_text(encoding="utf-8").splitlines()]
    assert (rec["suite"], rec["scenario"]) == ("P01", "id:P01:E07-dev-0")  # id carries the suite: no second prefix


def test_replay_pick_falls_back_to_saved_scenes(tmp_path):
    items = [{"id": "id:F01:E01-dev-0", "suite": "F01"}]
    pick, planned = sle.replay_pick("F01", 2, set(), items, tmp_path)
    assert planned and pick[0] == "--trial-plan"
    pick, planned = sle.replay_pick("F02", 2, {"F02:E01-dev-1", "F01:E01-dev-0"}, items, tmp_path)
    assert not planned and pick[:2] == ["--trials-per-suite", "E01:2"]
    assert json.loads(Path(pick[pick.index("--skip-used") + 1]).read_text()) == ["E01-dev-1"]
