"""shop2_sim.bench_stage với vật lý giả: tiêu chí chính dừng cảnh, tiêu chí phụ chỉ ghi lại, capture đến 5 s sau lỗi.

shop2_sim.py mở Isaac Sim lúc import, nên lấy đúng mã nguồn của các hàm cần thử ra chạy với các hàm sim thay thế.
"""

import ast
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "apps" / "Training-Management-Server" / "scripts"
sys.path.insert(0, str(SCRIPTS))
from eval_capture import DEFAULT_CRITERIA, EvalRecorder, parse_criteria, role_of  # noqa: E402

HZ, TOP, FRONT_Y = 25, 1.1, 0.19
TREE = ast.parse((SCRIPTS / "shop2_sim.py").read_text(encoding="utf-8"))
WANTED = {"bench_stage", "BenchStop", "tilt_deg", "settle"}


def wanted(node):
    if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
        return node.name in WANTED
    return isinstance(node, ast.Assign) and any(
        isinstance(t, ast.Name) and (t.id.startswith("BENCH_") or t.id == "STEP_VERB") for t in node.targets)


class World:
    """Món 0 = pepsi (đích), món 1 = yakult. `path(k)` cho vị trí hai món ở bước k."""

    def __init__(self, path, tmp_path, criteria, capture):
        self.k, self.path, self.sent = 0, path, 0
        self.cap = EvalRecorder(tmp_path / "cap", HZ) if capture else None
        if self.cap:
            self.cap.start("case")
            self.cap.frames = 1
            self.cap.step = lambda _image: setattr(self.cap, "k", self.cap.k + 1)
        quat = np.tile([1.0, 0, 0, 0], (2, 1))
        self.g = {
            "np": np, "time": time, "HZ": HZ, "DEC": 1, "TOP": TOP, "FRONT_Y": FRONT_Y, "OTHERS_OK_M": 0.02,
            "ITEM_PATHS": [0, 1], "ITEM_KEY": ["pepsi", "yakult"], "TYPES": {"pepsi": (["pepsi"],), "yakult": (["yakult"],)},
            "SIDES": ("left",), "FINGERS": {"left": []}, "ALL": ["arm", "pan", "tilt"], "NAMES": ["arm"],
            "idx": {"pan": 1, "tilt": 2}, "PAN": "pan", "TILT": "tilt", "PAN_LIM": (-1, 1), "TILT_LIM": (-1, 1),
            "lo_all": np.array([-1e9]), "hi_all": np.array([1e9]), "tgt": np.zeros(3), "CRIT": criteria, "CAP": self.cap,
            "role_of": role_of, "item_positions": lambda: (np.array(self.path(self.k), float), quat),
            "head_pose": lambda: (np.zeros(3), np.zeros(3)), "look_at_quat": lambda *_: np.zeros(4),
            "XformPrim": lambda _p: SimpleNamespace(set_world_poses=lambda **_: None), "send": lambda _q: None,
            "simulation_app": SimpleNamespace(update=lambda: None), "grab_policy": list, "q_full": list,
            "capture_image": None, "args": SimpleNamespace(exec_steps=16)}
        exec(compile(ast.Module([n for n in TREE.body if wanted(n)], []), "shop2_sim", "exec"), self.g)

    def episode(self, _task, steps, _exec_steps, _observe, apply, **_):
        for k in range(steps):
            self.k = k + 1
            apply([0.01 * k, 0, 0])  # tay luôn chuyển động: không bị coi là đứng yên
            self.sent += 1
        return steps

    def run(self, steps=20 * HZ):
        stage = {"target": "pepsi", "side": "left", "grasp": "side", "task": "put the pepsi on the front counter"}
        return self.g["bench_stage"](self, True, 1, stage, steps)


def deliver(k, bump_at=None):
    """Nhấc từ giây 2, sang quầy trước, đặt xuống giây 8; `bump_at`: giây món bên cạnh bị đẩy 5 cm."""
    t = k / HZ
    z = TOP + (0.1 if 2 <= t < 8 else 0)
    y = 0.0 if t < 4 else min(0.3, 0.1 * (t - 4))
    return [[0, y, z], [0.5 + (0.05 if bump_at is not None and t >= bump_at else 0), 0, TOP]]


@pytest.mark.parametrize("capture", [False, True])
def test_main_failure_ends_the_scene(tmp_path, capture):
    w = World(lambda k: deliver(k, bump_at=3), tmp_path, DEFAULT_CRITERIA, capture)
    r = w.run()
    assert (r["success"], r["fc"], r["fail_step"], r["stopped_early"]) == (False, "FC06", "lift", True)
    assert r["control_steps"] == 3 * HZ  # quay thêm 5 s không đổi số bước và kết quả chấm
    if capture:
        assert w.cap.fail_k == 3 * HZ and w.cap.remaining() == 0 and w.sent >= 8 * HZ


def test_secondary_failure_is_noted_and_the_scene_goes_on(tmp_path):
    crit = parse_criteria("finish,place,hold,item", "neighbors")
    w = World(lambda k: deliver(k, bump_at=3), tmp_path, crit, True)
    r = w.run()
    assert r["success"] and r["fc"] is None and r["stop"] == "delivered"
    assert r["secondary"] == [{"fc": "FC06", "fail_step": "lift", "cause": "pushed a yakult 5.0 cm", "t_s": 3.0}]
    assert w.cap.fail_k is None and w.cap.last_k == 3 * HZ


def test_unscored_criterion_is_ignored(tmp_path):
    r = World(lambda k: deliver(k, bump_at=3), tmp_path, parse_criteria("finish"), True).run()
    assert r["success"] and r["secondary"] == []


def test_not_delivered_is_recorded_5_s_past_the_end(tmp_path):
    w = World(lambda k: [[0, 0, TOP], [0.5, 0, TOP]], tmp_path, DEFAULT_CRITERIA, True)
    r = w.run(steps=4 * HZ)
    assert (r["fc"], r["fail_step"]) == ("FC03", "reach") and w.cap.fail_k == 4 * HZ
    assert 0 < w.cap.remaining() < w.cap.post  # write_case quay nốt phần này


def test_drop_as_secondary_still_fails_finish(tmp_path):
    def path(k):
        t = k / HZ
        return [[0, 0.05, TOP + 0.1 if 2 <= t < 4 else (TOP if t < 2 else 0.0)], [0.5, 0, TOP]]

    r = World(path, tmp_path, parse_criteria("finish", "hold"), False).run(steps=10 * HZ)
    assert not r["success"] and r["fc"] == "FC08" and [e["fc"] for e in r["secondary"]] == ["FC05"]
    assert r["control_steps"] == 10 * HZ  # làm rơi là lỗi phụ: cảnh không dừng ở đó
