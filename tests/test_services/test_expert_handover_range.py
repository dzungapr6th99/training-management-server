"""Dải bàn giao của expert (spec 009 US0, T021/T066): tư thế dụng cụ từ góc khớp, độ lệch vật theo khung dụng cụ,
cận p2,5–p97,5 + n, thiếu trial thì thoát mã 3. Chuỗi động học giả: không cần URDF hay Isaac."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "apps" / "Training-Management-Server" / "scripts"))
import expert_handover_range as ehr  # noqa: E402
import shelf_local_fc as lfc  # noqa: E402


class FakeChain:
    """q[0] = độ nghiêng trục tiếp cận (độ, quanh trục y), q[1] = độ cao đầu kẹp so với đế."""

    def fk(self, q, base):
        a = np.radians(q[0])
        t = np.eye(4)
        t[:3, :3] = [[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]  # z dụng cụ = (sin, 0, cos)
        t[:3, 3] = [0.6, 0.0, q[1]]
        return base @ t, [], []


def joints(tilt, height):
    return np.array([tilt, height, 0, 0, 0, 0, 0, 0.02])


def test_tool_pose_from_joint_angles():
    # trục tiếp cận nằm ngang khi xoay 90°: nghiêng 0° so với mặt phẳng ngang; xoay 60° → nghiêng 30°
    p = ehr.demo_poses([joints(90, 0.3), joints(60, 0.25)], FakeChain())
    assert p[0]["tilt_deg"] == pytest.approx(0.0, abs=1e-6) and p[0]["height_m"] == pytest.approx(1.0)
    assert p[1]["tilt_deg"] == pytest.approx(30.0, abs=1e-3) and p[1]["height_m"] == pytest.approx(0.95)


def test_quat_roundtrip_matches_fc_rotation():
    rng = np.random.default_rng(0)
    for _ in range(20):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        r = lfc._rot(q)
        assert np.allclose(lfc._rot(ehr.quat_wxyz(r)), r, atol=1e-9)


def trial(off_mm, h=2.0):
    t = [round(0.1 * i, 2) for i in range(30)]
    tip = [[0.5, 0.0, 1.0]] * 30
    quat = [[1.0, 0.0, 0.0, 0.0]] * 30  # khung dụng cụ = khung thế giới
    pos = [[0.5 + off_mm[0] / 1000, off_mm[1] / 1000, 1.0 + off_mm[2] / 1000]] * 30
    return {"run_id": "exp1", "handover_t": h, "telemetry": {"t": t, "tip_pos": tip, "tip_quat": quat,
                                                             "target_pos": pos}}


def test_offsets_bounds_and_n():
    rows = [trial((10 + i % 7, -2 + i % 3, 5)) for i in range(60)] + [{"handover_t": None, "telemetry": {}}]
    off = ehr.expert_offsets(rows)
    assert len(off) == 60 and off[0]["offset_mm"] == {"x": 10.0, "y": -2.0, "z": 5.0}
    demo = ehr.demo_poses([joints(90 - i % 5, 0.3 + 0.001 * i) for i in range(40)], FakeChain())
    rng = ehr.build(demo, off, "er-v1", {"demos": ["d"], "expert_run": "exp1"})
    assert rng["offset_mm"]["x"]["n"] == 60 and rng["tilt_deg"]["n"] == 40
    assert rng["offset_mm"]["z"] == {"lo": 5.0, "hi": 5.0, "n": 60}
    assert rng["offset_mm"]["x"]["lo"] >= 10 and rng["offset_mm"]["x"]["hi"] <= 16
    # p2,5–p97,5: ít nhất 95% mẫu dùng để dựng dải nằm trong dải, và trung vị luôn nằm trong
    inside = [lfc.in_expert_range({**d, "offset_mm": o["offset_mm"]}, rng) for d, o in zip(demo, off)]
    assert sum(inside) / len(inside) >= 0.9
    med = {"tilt_deg": float(np.median([d["tilt_deg"] for d in demo])),
           "height_m": float(np.median([d["height_m"] for d in demo])),
           "offset_mm": {a: float(np.median([o["offset_mm"][a] for o in off])) for a in "xyz"}}
    assert lfc.in_expert_range(med, rng)


def test_cli_writes_range_file(tmp_path, monkeypatch):
    run = tmp_path / "expert.jsonl"
    run.write_text("\n".join(json.dumps(trial((12, 0, 4))) for _ in range(55)) + "\n"
                   + json.dumps({"suite_stop": "E01", "k": 0, "n": 10}) + "\n", encoding="utf-8")
    monkeypatch.setattr(ehr, "last_frames", lambda d: [joints(88, 0.3), joints(85, 0.31)])
    out = tmp_path / "expert_range" / "er-v2.json"
    code = ehr.main(["--demos", str(tmp_path / "ds"), "--expert-run", str(run), "--out", str(out)], chain=FakeChain())
    assert code == 0
    rng = json.loads(out.read_text())
    assert rng["range_version"] == "er-v2" and rng["sources"] == {"demos": ["ds"], "expert_run": "exp1"}
    assert rng["offset_mm"]["x"] == {"lo": 12.0, "hi": 12.0, "n": 55}


def test_too_few_expert_trials_exits_3(tmp_path, capsys):
    run = tmp_path / "expert.jsonl"
    run.write_text("\n".join(json.dumps(trial((12, 0, 4))) for _ in range(49)), encoding="utf-8")
    code = ehr.main(["--demos", "x", "--expert-run", str(run), "--out", str(tmp_path / "o.json")], chain=FakeChain())
    assert code == 3 and "49" in capsys.readouterr().err and not (tmp_path / "o.json").exists()


def test_last_frames_reads_lerobot_state(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    d = tmp_path / "ds" / "data" / "chunk-000"
    d.mkdir(parents=True)
    states = [[float(e * 10 + i)] * 8 for e in range(2) for i in range(3)]
    tbl = pa.table({"episode_index": [0, 0, 0, 1, 1, 1], "frame_index": [0, 1, 2, 0, 1, 2],
                    "observation.state": states})
    pq.write_table(tbl, d / "file-000.parquet")
    last = ehr.last_frames(tmp_path / "ds")
    assert [float(v[0]) for v in last] == [2.0, 12.0]


URDF = Path("D:/Isaac/isaacsim/isaac-sim-standalone-6.0.1-windows-x86_64/exts/isaacsim.robot_motion.cumotion/"
            "robot_configurations/franka/robot.urdf")
FULL_V1 = Path("D:/workplace/learnings/vinAI/Training-Management-Server/datasets/lerobot/shelf_local_full_v1")


@pytest.mark.skipif(not (URDF.is_file() and FULL_V1.is_dir()), reason="cần URDF Franka của Isaac và dataset full_v1")
def test_real_urdf_on_full_v1_demo_end_frames():
    """Động học thật (URDF Franka, không Isaac) trên khung cuối của demo full_v1: dụng cụ gần nằm ngang khi rút ra khỏi kệ."""
    poses = ehr.demo_poses(ehr.last_frames(FULL_V1), ehr.load_chain(str(URDF)))
    tilt = np.array([p["tilt_deg"] for p in poses])
    height = np.array([p["height_m"] for p in poses])
    assert len(poses) == 200
    assert np.median(tilt) < 15  # expert giữ ngón kẹp nằm ngang
    assert 0.5 < np.median(height) < 1.5  # đầu kẹp ở độ cao các ô kệ
    print("tilt p2.5/50/97.5", np.percentile(tilt, [2.5, 50, 97.5]).round(2),
          "height", np.percentile(height, [2.5, 50, 97.5]).round(3))
