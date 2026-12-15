"""shelf_local_eval.py nhận và chuyển các cờ spec 009 (--round/--stop-below/--end-at-handover/--render) sang sim;
render_parity_check so sánh đúng (bỏ qua wall_s). Không cần Isaac: Popen giả."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "apps" / "Training-Management-Server" / "scripts"))
import render_parity_check as rpc  # noqa: E402
import shelf_local_eval as sle  # noqa: E402


class FakeProc:
    def __init__(self, cmd, stdout=None, **kw):
        self.cmd, self.pid = cmd, 1
        if hasattr(stdout, "write"):  # policy server: báo đã sẵn sàng vào file log
            stdout.write(b"listening\n")
            stdout.flush()

    def poll(self):
        return None


@pytest.fixture
def bench(tmp_path):
    d = tmp_path / "bench" / "scenes"
    d.mkdir(parents=True)
    (d / "E02.jsonl").write_text("\n".join(json.dumps({"id": f"E02-dev-{i}", "feasible": True}) for i in range(5)),
                                 encoding="utf-8")
    return tmp_path / "bench"


def run(monkeypatch, tmp_path, bench, extra):
    cmds = []

    def popen(cmd, **kw):
        p = FakeProc(cmd, **kw)
        cmds.append(cmd)
        return p

    monkeypatch.setattr(sle.subprocess, "Popen", popen)
    monkeypatch.setattr(sle, "stream", lambda p: 0)
    monkeypatch.setattr(sle, "kill_tree", lambda p: None)
    monkeypatch.setattr(sys, "argv", ["shelf_local_eval.py", "--isaac", "isaac.bat", "--bench-dir", str(bench),
                                      "--version", "v2", "--split", "dev", "--suites", "E02:3", "--results",
                                      str(tmp_path / "r.jsonl"), "--run-id", "R", *extra])
    assert sle.main() == 0
    return [c for c in cmds if "shelf_local_sim.py" in c]


def test_policy_run_forwards_all_flags(monkeypatch, tmp_path, bench):
    (sim,) = run(monkeypatch, tmp_path, bench, ["--checkpoint", str(tmp_path), "--round", "10", "--stop-below", "0.8",
                                                "--end-at-handover", "--render", "on-demand"])
    s = " ".join(sim)
    assert "--round 10 --stop-below 0.8" in s and "--end-at-handover" in s and "--render on-demand" in s
    assert "--mode policy" in s


def test_expert_baseline_keeps_render_and_controller(monkeypatch, tmp_path, bench):
    (sim,) = run(monkeypatch, tmp_path, bench, ["--round", "10", "--stop-below", "0.8", "--end-at-handover",
                                                "--render", "on-demand"])
    s = " ".join(sim)
    assert "--round 10" in s and "--mode expert" in s
    assert "--render" not in s and "--end-at-handover" not in s  # sim từ chối hai cờ này ở mode expert


def test_without_flags_command_is_unchanged(monkeypatch, tmp_path, bench):
    (sim,) = run(monkeypatch, tmp_path, bench, [])
    assert not any(f in sim for f in ("--round", "--stop-below", "--end-at-handover", "--render"))


def test_parity_compare_ignores_wall_time():
    obs = [{"t": 1, "sha256": ["a", "b"]}]
    rec = [{"scenario": "s1", "success": True, "wall_s": 3.0}]
    assert rpc.compare(obs, obs, rec, [{**rec[0], "wall_s": 9.9}]) == []
    d = rpc.compare(obs, [{"t": 1, "sha256": ["a", "c"]}], rec, [{**rec[0], "success": False}])
    assert any("observation 0" in x for x in d) and any("success" in x for x in d)


def test_parity_picks_scenes_by_seed(tmp_path):
    m = tmp_path / "m.json"
    m.write_text(json.dumps({"scenarios": [{"id": i, "feasible": i % 2 == 0, "split": "dev"} for i in range(20)]}))
    a = rpc.pick_scenes(m, "dev", 5, 0)
    assert len(a) == 5 and all(s["feasible"] for s in a) and a == rpc.pick_scenes(m, "dev", 5, 0)


def test_expert_range_forwarded_to_sim(monkeypatch, tmp_path, bench):
    (sim,) = run(monkeypatch, tmp_path, bench, ["--expert-range", "er-v2.json"])
    assert sim[sim.index("--expert-range") + 1] == "er-v2.json"
