"""Phần sim của spec 009 chạy KHÔNG cần Isaac / GPU (T018/T019/T050/T051/T052): nạp `shelf_local_sim.py` với các module
Isaac thay bằng MagicMock, `FakeSim` kế thừa `Sim` thật (giữ nguyên `step`, `_sample`, `start/stop_telemetry`, `settle`)
và chỉ thay vật lý bằng kịch bản theo bước. Chạy `policy_skill` / `score` / `main()` thật, ghi bản ghi trial v2 vào file
kết quả của một lượt screening tạo qua API, rồi đọc lại qua route `/api/shelf-local/results` với service thật.

Không chứng minh: vật lý, camera, báo cáo tiếp xúc PhysX, độ giống nhau của render theo nhu cầu (render_parity_check.py).
"""

from __future__ import annotations

import importlib
import json
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

SCRIPTS = Path(__file__).resolve().parents[2] / "apps" / "Training-Management-Server" / "scripts"
STUBS = ["isaacsim", "isaacsim.core", "isaacsim.core.experimental", "isaacsim.core.experimental.utils",
         "isaacsim.core.experimental.utils.stage", "isaacsim.core.experimental.prims", "isaacsim.core.simulation_manager",
         "isaacsim.sensors", "isaacsim.sensors.experimental", "isaacsim.sensors.experimental.rtx", "omni", "omni.timeline",
         "omni.usd", "omni.physx", "pxr"]


@pytest.fixture
def sim_mod(monkeypatch, tmp_path):
    """`shelf_local_sim` nạp mới với Isaac giả, mode policy, gripper."""
    for name in STUBS:
        monkeypatch.setitem(sys.modules, name, MagicMock(name=name))
    urdf = tmp_path / "robot.urdf"
    urdf.write_text("<robot/>")
    monkeypatch.setenv("SHELF_FRANKA_URDF", str(urdf))
    monkeypatch.syspath_prepend(str(SCRIPTS))
    monkeypatch.setattr(sys, "argv", ["shelf_local_sim.py", "--headless", "--mode", "policy", "--skill-seconds", "4"])
    sys.modules.pop("shelf_local_sim", None)
    mod = importlib.import_module("shelf_local_sim")
    yield mod
    sys.modules.pop("shelf_local_sim", None)


IN_BIN = np.array([0.75, 0.0, 0.85])
TOTE = np.array([0.30, -0.60, 0.45])


def make_fake(mod, script):
    """`script`: "good" (kẹp ở 1,0 s, kéo ra tới 2,0 s), "nohold" (không bao giờ giữ), "late" (giữ ở 3,9 s, không kịp ra)."""

    class FakeSim(getattr(mod, "RealSim", None) or mod.Sim):
        def __init__(self):  # không dựng stage
            self.t, self.frames, self.rec, self.tel, self.tool_cmd = 0, None, None, None, 0.0
            self.suction, self.contacts_ok, self.last_target = None, False, np.zeros(7)
            self.skill_t0, self.handover_t, self.infer_ms = None, None, []
            self.renders, self.physics_only, self.released, self.target_name = [], 0, False, None
            self.hand = MagicMock()
            self.video, self.phase, self.park_shift_cm = None, "", None
            self.hand.get_world_poses.return_value = (None, types.SimpleNamespace(
                numpy=lambda: np.array([[0.7071, 0.0, 0.7071, 0.0]])))  # trục z dụng cụ nằm ngang, hướng +x
            self.tl = MagicMock()
            self.script = script

        # -- vật lý theo kịch bản (thời gian sim tính từ lúc bắt đầu kỹ năng)
        def _skill_s(self):
            return (self.t - (self.t0 or 0)) / mod.PHYSICS_HZ if getattr(self, "t0", None) is not None else -1

        def _held(self):
            s = self._skill_s()
            return {"good": s >= 1.0, "late": s >= 3.9, "nohold": False}[self.script]

        def tip_world(self):
            s = self._skill_s()
            x = mod.FACE_X + 0.15
            if self._held() and self.script == "good":
                x = mod.FACE_X + 0.15 - 0.25 * min(1.0, max(0.0, s - 1.0))  # kéo ra 25 cm trong 1 s
            return np.array([x, 0.0, 0.86]), np.array([1.0, 0.0, 0.0])

        def held_item(self, candidates):
            return self.target_name if self._held() and not self.released else None

        def pos(self, name):
            if name != self.target_name:
                return IN_BIN + np.array([0.0, 0.15, 0.0])
            if self.released:
                return TOTE.copy()
            return self.tip_world()[0] + np.array([0.01, 0.0, 0.0]) if self._held() else IN_BIN.copy()

        def pose(self, name):
            return self.pos(name), np.array([1.0, 0.0, 0.0, 0.0])

        def in_tote(self, name):
            return name == self.target_name and self.released

        def in_bin(self, name, r, c):
            return not (name == self.target_name and (self.released or self._held()))

        def gap(self):
            return 0.06

        def state(self):
            return np.zeros(8, np.float32)

        def arm_q(self):
            return np.zeros(7)

        def target(self, q):
            self.last_target = np.asarray(q)

        def grab(self):
            return [np.zeros((8, 8, 3), np.uint8), np.zeros((8, 8, 3), np.uint8)]

        def sync_visuals(self):
            pass

        def _read_contacts(self):
            pass

        def _physics_only(self):
            self.physics_only += 1

        def step(self, render=False):
            self.renders.append(render)
            super().step(render)

        def release_tool(self):
            pass

        def plan(self, start, segments, seeds=60, seed_q=None):
            return [(np.zeros(7), "carry")]

        def apply_scope(self, scope):
            pass

        def set_arm(self, q, fingers=0.0):
            pass

        def place_scenario(self, sc):
            self.target_name = sc["target"]
            return 0, 1, [sc["target"], "sugar box"]

    return FakeSim()


@pytest.fixture
def wired(sim_mod, monkeypatch):
    """Socket / BT / bộ điều khiển giả quanh kỹ năng policy."""
    calls = {"infer": 0}

    def recv(sock):  # policy giả: mở kẹp, đóng ở 0,9 s (như policy thật: mở rồi mới đóng)
        sim = calls.get("sim")
        s = sim._skill_s() if sim is not None else -1
        return {"actions": [[0.0] * 7 + [0.08 if 0 <= s < 0.9 else 0.0]] * 10}

    def send(sock, msg):
        if msg.get("cmd") == "infer":
            calls["infer"] += 1
        if msg.get("cmd") == "reset":
            sim = calls["sim"]
            sim.t0 = sim.t  # kỹ năng bắt đầu ngay sau reset

    def release(sim, above):
        sim.released = True
        return "placed", {}

    monkeypatch.setattr(sim_mod, "send_msg", send)
    monkeypatch.setattr(sim_mod, "recv_msg", recv)
    monkeypatch.setattr(sim_mod, "bt_park", lambda sim, r, c, target=None, placed=(): True)
    monkeypatch.setattr(sim_mod, "transfer_segments", lambda tip: ([], None))
    monkeypatch.setattr(sim_mod, "release", release)
    return calls


def run_skill(mod, calls, script, **flags):
    sim = make_fake(mod, script)
    sim.target_name = "soup can"
    calls["sim"] = sim
    for k, v in flags.items():
        setattr(mod.args, k, v)
    sim.start_telemetry("soup can", ["soup can", "sugar box"])
    stage, detail = mod.policy_skill(sim, 0, 1, {"soup can": IN_BIN, "sugar box": IN_BIN}, None, "pick", "soup can")
    return sim, stage, detail, sim.stop_telemetry()


# ------------------------------------------------------------------------------------------------ T018 / T051 / T052
def test_policy_skill_records_skill_start_handover_and_tip_pose(sim_mod, wired):
    sim, stage, detail, tel = run_skill(sim_mod, wired, "good")
    assert stage == "placed" and sim.released and detail["extracted_target"]
    assert sim.skill_t0 is not None and sim.handover_t is not None
    assert 1.0 < sim.handover_t - sim.skill_t0 < 2.2  # giữ ở 1,0 s, ra khỏi kệ 6 cm sau ~0,4 s nữa
    assert len(tel["tip_pos"]) == len(tel["t"]) == len(tel["tip_quat"]) > 0
    assert tel["tip_quat"][0] == [0.7071, 0.0, 0.7071, 0.0]


class FakeJetson:
    """`JetsonAgent` giả (Jetson Check): một lệnh mỗi kỹ năng, mỗi chunk `exec_steps` mục tiêu khớp, như policy giả ở trên."""

    def __init__(self, calls):
        self.calls, self.begun, self.ended, self.chunks = calls, [], 0, 0

    def begin(self, task):
        self.begun.append(task)
        sim = self.calls["sim"]
        sim.t0 = sim.t

    def chunk(self, state, images, exec_steps):
        assert len(state) == 8 and len(images) == 2
        self.chunks += 1
        s = self.calls["sim"]._skill_s()
        return [[0.0] * 7 + [0.08 if 0 <= s < 0.9 else 0.0]] * exec_steps

    def end(self):
        self.ended += 1
        return None


def test_jetson_agent_drives_the_skill_and_its_command_always_ends(sim_mod, wired, monkeypatch):
    """--agent-url: chunk đến từ robot-agent trên Jetson thay vì policy server; lệnh được dừng khi kỹ năng kết thúc,
    kể cả khi kỹ năng lỗi giữa chừng (không để Jetson chạy tiếp)."""
    monkeypatch.setattr(sim_mod.args, "agent_url", "http://jetson:8080/api/vla")
    monkeypatch.setattr(sim_mod, "send_msg", lambda *a, **k: pytest.fail("policy server dùng ở chế độ Jetson"))
    agent = FakeJetson(wired)
    sim = make_fake(sim_mod, "good")
    sim.target_name = "soup can"
    wired["sim"] = sim
    sim.start_telemetry("soup can", ["soup can", "sugar box"])
    stage, detail, _ = sim_mod.run_skill(sim, 0, 1, {"soup can": IN_BIN, "sugar box": IN_BIN}, "soup can", "pick", agent)
    assert stage == "placed" and detail["extracted_target"]
    assert agent.begun == ["pick"] and agent.chunks > 0 and agent.ended == 1

    def broken(*a, **k):
        raise TimeoutError("No Jetson command")

    agent.chunk = broken
    sim = make_fake(sim_mod, "good")
    wired["sim"] = sim
    sim.start_telemetry("soup can", ["soup can", "sugar box"])
    with pytest.raises(TimeoutError):
        sim_mod.run_skill(sim, 0, 1, {"soup can": IN_BIN, "sugar box": IN_BIN}, "soup can", "pick", agent)
    assert agent.ended == 2


def test_end_at_handover_skips_the_controller(sim_mod, wired):
    sim, stage, detail, _ = run_skill(sim_mod, wired, "good", end_at_handover=True)
    assert stage == "handover" and not sim.released and sim.handover_t is not None
    assert detail["extracted_target"] and "reason" not in detail


def test_timeout_has_no_handover(sim_mod, wired):
    sim, stage, detail, _ = run_skill(sim_mod, wired, "nohold")
    assert stage == "handoff" and detail["reason"] == "skill timed out" and sim.handover_t is None


def test_on_demand_renders_only_before_each_observation(sim_mod, wired):
    sim_mod.ON_DEMAND = True
    sim, _, _, _ = run_skill(sim_mod, wired, "nohold")
    n_render = sum(sim.renders)
    # một lần render trước ảnh đầu (cuối settle) + một lần ở cuối mỗi chunk; chunk cuối hết giờ nên render đó thừa
    assert n_render == wired["infer"] + 1
    assert sim.physics_only == len(sim.renders) - n_render > 0
    assert sim_mod.simulation_app.update.call_count >= n_render


def test_always_mode_renders_every_step(sim_mod, wired):
    sim_mod.ON_DEMAND = False
    sim, _, _, _ = run_skill(sim_mod, wired, "nohold")
    assert sim.physics_only == 0


# ------------------------------------------------------------------------------------------------ T018 / T019 score()
EXPERT_RANGE = {"range_version": "er-v1", "tilt_deg": {"lo": -5, "hi": 5, "n": 60}, "height_m": {"lo": 0.8, "hi": 0.9, "n": 60},
                "offset_mm": {a: {"lo": -50, "hi": 50, "n": 60} for a in "xyz"}}


def score(mod, sim, stage, detail, tel):
    placed = {"soup can": IN_BIN, "sugar box": IN_BIN + np.array([0.0, 0.15, 0.0])}
    poses0 = {n: (tuple(p), (1.0, 0.0, 0.0, 0.0)) for n, p in placed.items()}
    return mod.score(sim, 0, 1, placed, "soup can", stage, 0, sim.t if stage == "placed" else None, detail, poses0, tel)


def test_score_is_fc_v2_with_handover_in_expert_range(sim_mod, wired, monkeypatch):
    monkeypatch.setattr(sim_mod, "EXPERT_RANGE", EXPERT_RANGE)
    sim, stage, detail, tel = run_skill(sim_mod, wired, "good")
    out = score(sim_mod, sim, stage, detail, tel)
    assert out["fc_version"] == "fc-v2" and out["first_attempt_success"] and out["success"]
    h = out["handover"]
    assert h["ok"] and h["in_range"] is True and h["range_version"] == "er-v1"
    assert "tip_pos" in out["telemetry"] and "tip_quat" in out["telemetry"]
    assert out["fc"]["FC08"] is False and out["fc"]["FC02"] is False


def test_score_without_range_file_leaves_in_range_null(sim_mod, wired):
    sim, stage, detail, tel = run_skill(sim_mod, wired, "good")
    assert score(sim_mod, sim, stage, detail, tel)["handover"]["in_range"] is None


def test_score_handover_stage_is_not_a_success(sim_mod, wired):
    sim, stage, detail, tel = run_skill(sim_mod, wired, "good", end_at_handover=True)
    out = score(sim_mod, sim, stage, detail, tel)
    assert out["handover"]["ok"] and not out["success"] and not out["first_attempt_success"]


def test_save_rule_is_unchanged(sim_mod):
    """Luật lưu demo vẫn là first_attempt_success (chỉ lô DART bỏ thêm demo chạm kệ FC04); save_episode giữ đúng các
    khóa cũ."""
    import inspect

    src = inspect.getsource(sim_mod.main)
    assert ('if out_dir and ep_rec and rec["first_attempt_success"] and not (noisy and rec["fc"].get("FC04")):'
            in src)
    assert 'noisy = dart or args.mode == "dagger"' in src
    save = inspect.getsource(sim_mod.save_episode)
    for k in ("state=", "action=", "front=", "wrist=", "task=task", "fps=", "names=", "meta="):
        assert k in save


# ------------------------------------------------------------------------------------------------ main(): T050 + API
def scenes(suite, script, n):
    return [{"id": f"{suite}-dev-{i}", "suite": suite, "split": "dev", "seed": 1000 + i, "scope": {},
             "target": "soup can", "task": "pick", "items": [], "script": script} for i in range(n)]


def run_main(mod, calls, monkeypatch, results, run_id, todo, **flags):
    """main() thật trên một danh sách cảnh; mỗi cảnh chọn kịch bản vật lý theo `script`."""
    for k, v in {"results_json": str(results), "run_id": run_id, **flags}.items():
        setattr(mod.args, k, v)
    current = {}

    def factory():
        sim = make_fake(mod, "nohold")
        current["sim"] = sim
        calls["sim"] = sim
        orig = sim.place_scenario

        def place(sc):
            sim.script, sim.released, sim.t0 = sc["script"], False, None
            return orig(sc)

        sim.place_scenario = place
        return sim

    monkeypatch.setattr(mod, "RealSim", getattr(mod, "RealSim", None) or mod.Sim, raising=False)
    monkeypatch.setattr(mod, "Sim", factory)
    monkeypatch.setattr(mod, "episodes", lambda ranges: ((sc["seed"], sc["scope"], [], sc) for sc in todo))
    import socket

    monkeypatch.setattr(socket, "create_connection", lambda *a, **k: MagicMock())
    mod.main()
    return [json.loads(x) for x in Path(results).read_text(encoding="utf-8").splitlines()]


def test_rounds_stop_a_hopeless_suite_and_write_suite_stop(sim_mod, wired, monkeypatch, tmp_path):
    todo = scenes("E02", "nohold", 12) + scenes("E01", "good", 3)
    rows = run_main(sim_mod, wired, monkeypatch, tmp_path / "r.jsonl", "R1", todo, round=10, stop_below=0.8)
    trials = [r for r in rows if r.get("scenario")]
    stop = [r for r in rows if r.get("suite_stop")]
    assert sum(1 for r in trials if r["suite"] == "E02") == 10  # 2 cảnh còn lại bị bỏ
    assert stop == [{"suite_stop": "E02", "k": 0, "n": 10, "upper": 0.278, "threshold": 0.8, "run_id": "R1",
                     "sim_version": sim_mod.SIM_VERSION}]
    assert sum(1 for r in trials if r["suite"] == "E01") == 3  # E01 (3 thành công) không bị đụng tới
    r = trials[-1]
    for k in ("skill_t0", "handover_t", "sim_s", "infer_s", "wall_s", "fc_version", "handover", "tote"):
        assert k in r, k
    assert r["tote"] == "run" and "+fc-v2+" in r["sim_version"]


# ------------------------------------------------------------------------------------------------ records → API route
@pytest.fixture
def api(make, tmp_path):  # noqa: F811
    from src.api.shelf_local_routes import router
    from src.services.shelf_local_jobs import ShelfLocalJobs
    from tests.test_services.test_flow_jobs import model

    for s in ("shelf_local_sim.py", "shelf_local_eval.py", "shelf_local_pipeline.py"):
        (tmp_path / "scripts" / s).write_text("")
    flow, jobs, root = make(models={"act_local/030000": model("act_local", robot="franka_fr3")})
    d = root / "benchmarks" / "shelfpicking_local_data" / "v1" / "dev"
    (d / "scenes").mkdir(parents=True)
    (d / "manifest.json").write_text(json.dumps({"map": "local-map-v2", "fc_version": "fc-v2", "suites": ["E01", "E02"]}))
    for s in ("E01", "E02"):
        (d / "scenes" / f"{s}.jsonl").write_text("".join(
            json.dumps({"id": f"{s}-dev-{i}", "suite": s, "slot": i, "feasible": True, "scope": {}}) + "\n" for i in range(12)))
    rng = root / "benchmarks" / "shelfpicking_local_data" / "expert_range"
    rng.mkdir(parents=True)
    (rng / "er-v1.json").write_text(json.dumps(EXPERT_RANGE))
    app = FastAPI()
    app.include_router(router, prefix="/api")
    app.state.shelf_local = ShelfLocalJobs(flow)
    return TestClient(app), jobs, root


from tests.test_services.test_flow_jobs import make  # noqa: E402,F401  (fixture)


def test_sim_records_through_api_route(sim_mod, wired, monkeypatch, api):
    client, jobs, root = api
    r = client.post("/api/shelf-local/screening", json={"version": "v1", "split": "dev", "model_id": "act_local/030000",
                                                       "suites": ["E01", "E02"], "trials_per_suite": 12})
    assert r.status_code == 200, r.text
    cmd = jobs.jobs[-1]["cmd"]
    assert cmd[cmd.index("--round") + 1] == "10" and cmd[cmd.index("--stop-below") + 1] == "0.8"
    assert cmd[cmd.index("--expert-range") + 1].endswith("er-v1.json")
    results, run_id = cmd[cmd.index("--results") + 1], cmd[cmd.index("--run-id") + 1]

    # "sim" chạy: E01 8 tốt + 4 hết giờ; E02 0/10 rồi dừng sớm
    monkeypatch.setattr(sim_mod, "EXPERT_RANGE", EXPERT_RANGE)
    todo = scenes("E01", "good", 8) + scenes("E01", "nohold", 4)
    todo = [{**sc, "id": f"E01-dev-{i}"} for i, sc in enumerate(todo)] + scenes("E02", "nohold", 12)
    run_main(sim_mod, wired, monkeypatch, results, run_id, todo, round=10, stop_below=0.8)

    res = client.get("/api/shelf-local/results", params={"version": "v1", "split": "dev",
                                                        "model_id": "act_local/030000", "threshold": 0.8})
    assert res.status_code == 200, res.text
    j = res.json()
    assert j["scoring_version"] == "fc-v2" and not j.get("excluded_runs")
    assert (j["handover"]["k"], j["handover"]["n"]) == (8, 22) and j["handover"]["in_range_measured"]
    assert {f["key"]: (f["k"], f["n"]) for f in j["funnel"]}["handover"] == (8, 22)
    assert j["stopped_suites"][0]["suite"] == "E02" and j["stopped_suites"][0]["status"] == "Không đạt"
    e02 = next(s for s in j["suites"] if s["suite"] == "E02")
    assert e02["state"] != "weak"  # dừng sớm: state gộp vẫn incomplete; Không đạt đọc ở stopped_suites
    ph = {p["phase"]: p for p in j["phase_timing"]}
    assert ph["extract"]["policy"] is not None and ph["reach"]["source"] == "measured"
    assert j["grasp_offset_mm"]["n"] == 22  # mọi trial có đóng kẹp trong ô, kể cả trial hỏng
    assert j["controller_after_good_handover"]["k"] == 8
    assert j["timing"]["sim_s_median"] is not None and j["timing"]["infer_s_median"] is not None


def test_end_at_handover_records_through_api(sim_mod, wired, monkeypatch, api):
    client, jobs, root = api
    r = client.post("/api/shelf-local/screening", json={"version": "v1", "split": "dev", "model_id": "act_local/030000",
                                                       "suites": ["E01"], "trials_per_suite": 5, "rounds": False,
                                                       "end_at_handover": True})
    cmd = jobs.jobs[-1]["cmd"]
    assert r.status_code == 200 and "--end-at-handover" in cmd and "--round" not in cmd
    run_main(sim_mod, wired, monkeypatch, cmd[cmd.index("--results") + 1], cmd[cmd.index("--run-id") + 1],
             scenes("E01", "good", 5), round=0, stop_below=None, end_at_handover=True)
    j = client.get("/api/shelf-local/results", params={"version": "v1", "split": "dev", "model_id": "act_local/030000",
                                                      "threshold": 0.8}).json()
    assert (j["handover"]["k"], j["handover"]["n"]) == (5, 5)
    assert j["controller_after_good_handover"] is None  # tote "not run": không đo bộ điều khiển
    ft = client.post("/api/shelf-local/final-test", json={"version": "v1", "model_id": "act_local/030000", "threshold": 0.8,
                                                         "reason": "x", "confirmations": [True, True, True],
                                                         "end_at_handover": True})
    assert ft.status_code == 400


def test_dart_noise_moves_the_arm_but_not_the_recorded_action(sim_mod):
    """DART (record --dart-noise): nhiễu cộng vào lệnh thực thi, nhãn ghi lại vẫn là đường của robot mẫu, nhiễu tắt dần
    về 0 ở cuối đoạn nên kẹp đóng đúng tư thế đã lập."""

    class S(sim_mod.Sim):
        def __init__(self):  # không dựng stage
            self.arm, self.fingers, self.tool_cmd = np.arange(7), np.array([7, 8]), 0.0
            self.art, self.sent, self.recorded = MagicMock(), [], []
            self.art.get_dof_positions.return_value.numpy.return_value = np.zeros((1, 9))
            self.art.set_dof_position_targets.side_effect = lambda full: self.sent.append(np.array(full[:7]))

        def step(self, render=False):
            self.recorded.append(self.last_target.copy())

    qs = [np.full(7, 0.01 * k) for k in range(120)]
    sim, dart = S(), sim_mod.Dart(np.random.default_rng(0), 0.02, 0.25, 0.3)
    sim.stream(qs, dart=dart)
    assert all(np.array_equal(r, q) for r, q in zip(sim.recorded, qs, strict=True))
    off = [np.abs(s - q).max() for s, q in zip(sim.sent, qs, strict=True)]
    assert max(off[:90]) > 0.005 and dart.peak == pytest.approx(max(off))
    assert off[-1] == 0.0 and np.isscalar(sim.dart_off) and sim.dart_off == 0.0
    sim.sent.clear()
    sim.stream(qs[:3])  # không truyền dart: không nhiễu
    assert all(np.array_equal(s, q) for s, q in zip(sim.sent, qs[:3], strict=True))


class _TipSim:
    """Chỉ những gì luật cầm lái của DAgger đọc: đầu kẹp, lệnh kẹp, thời gian skill."""

    def __init__(self, mod, tip, tool_cmd=0.08, t_s=1.0):
        self.mod, self.tip, self.tool_cmd = mod, np.asarray(tip, float), tool_cmd
        self.skill_t0, self.t = 0.0, int(t_s * mod.PHYSICS_HZ)
        self.planned = None

    def tip_world(self):
        return self.tip, np.array([1.0, 0.0, 0.0])

    def arm_q(self):
        return np.zeros(7)

    def plan(self, start, segments, seed_q=None):
        self.planned = segments
        return [(np.zeros(7), "start")]


def test_dagger_takes_over_in_the_wrong_lane_or_at_the_random_time_never_once_closed(sim_mod):
    placed = {"soup can": np.array([0.8, -0.05, 0.8]), "mustard bottle": np.array([0.8, -0.16, 0.8])}
    front = ["mustard bottle", "soup can"]
    in_bin = sim_mod.FACE_X + 0.01
    sim = _TipSim(sim_mod, [in_bin, -0.15, 0.8])  # trong ô, ở làn của chai mù tạt
    watch, why = sim_mod.takeover_watch(sim, "soup can", placed, front, t_random=5.0)
    assert watch() and why["trigger"] == "wrong_lane"
    sim = _TipSim(sim_mod, [sim_mod.FACE_X - 0.10, -0.15, 0.8])  # còn ngoài kệ: chưa tính là sai làn
    watch, why = sim_mod.takeover_watch(sim, "soup can", placed, front, t_random=5.0)
    assert not watch() and not why
    sim.t = int(5.0 * sim_mod.PHYSICS_HZ)
    assert watch() and why["trigger"] == "random"
    sim = _TipSim(sim_mod, [in_bin, -0.15, 0.8], tool_cmd=0.0)  # kẹp đã đóng: policy tự làm tiếp
    watch, why = sim_mod.takeover_watch(sim, "soup can", placed, front, t_random=0.0)
    assert not watch() and not why


def test_dagger_backs_out_before_changing_lane(sim_mod):
    grasp = np.array([sim_mod.FACE_X + 0.03, -0.05, 0.8])
    sim = _TipSim(sim_mod, [sim_mod.FACE_X + 0.01, -0.15, 0.81])
    sim_mod.takeover_path(sim, {"grasp": grasp})
    first, second = sim.planned[0][0], sim.planned[1][0]
    assert first[0] == pytest.approx(sim_mod.FACE_X - 0.06) and first[1] == pytest.approx(-0.15)  # thẳng ra, cùng làn
    assert second[1] == pytest.approx(grasp[1])  # rồi sang làn của món cần lấy, ngoài ô
    assert [t for *_, t in sim.planned[:5]] == ["reach", "reach", "reach", "extract", "extract"]
    sim = _TipSim(sim_mod, [sim_mod.FACE_X - 0.10, -0.15, 0.81])  # còn ngoài ô: tới điểm trước khi gắp
    sim_mod.takeover_path(sim, {"grasp": grasp})
    assert sim.planned[0][0][1] == pytest.approx(grasp[1]) and len([t for *_, t in sim.planned if t == "reach"]) == 2


def test_hard_target_keeps_only_scenes_with_a_taller_front_neighbour(sim_mod, monkeypatch):
    monkeypatch.setattr(sim_mod.args, "hard_target", True)
    sim = types.SimpleNamespace(items={n: {"dims": d} for n, (_, d) in sim_mod.CATALOG.items()},
                                last_front=["soup can", "coffee can"])
    stage, detail, _ = sim_mod.run_skill(sim, 0, 0, {}, "soup can", "t", None)
    assert stage == "refused" and "--hard-target" in detail["reason"]
