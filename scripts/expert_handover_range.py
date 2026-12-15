"""Expert handover range (spec 009 US0, contracts/sim-and-train-scripts.md, data-model "ExpertHandoverRange").

    python expert_handover_range.py --demos <lerobot dataset dir>... --expert-run <runs jsonl> \\
        --out <data_root>/benchmarks/shelfpicking_local_data/expert_range/er-v1.json [--urdf <franka robot.urdf>]

- Tool tilt and tip height: the last frame of each demo (recording stops at the end of extract), joint angles
  `observation.state[:7]` -> tool pose with the sim's own kinematic chain (`shelf_reach_scan.Chain`, the Franka URDF,
  hand -> pad centre 0.1034 m, base at z 0.70: the same numbers as `shelf_local_sim.py --tool gripper`).
- Item offset from the tip, in the tool frame (mm): the expert run's telemetry (`target_pos - tip_pos` at `handover_t`),
  through `shelf_local_fc.handover_pose`, the function the sim scores the policy with.
- Bounds are p2.5-p97.5 with the sample count. Fewer than 50 expert trials with tip telemetry: warns and exits 3 (FR-S07).

Pure Python + numpy (+ pyarrow to read the demos): no Isaac needed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import shelf_local_fc as lfc  # noqa: E402

HAND_TO_TIP = 0.1034  # = shelf_local_sim.py, gripper tool
BASE_Z = 0.70
MIN_EXPERT_TRIALS = 50
LO_P, HI_P = 2.5, 97.5


def quat_wxyz(r: np.ndarray) -> list[float]:
    """Quaternion (wxyz) of a rotation matrix (Shepperd's method)."""
    m = np.asarray(r, float)
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    return [float(v) for v in q]


def base_frame() -> np.ndarray:
    t = np.eye(4)
    t[2, 3] = BASE_Z
    return t


def demo_poses(joint_sets: list[np.ndarray], chain: Any, base: np.ndarray | None = None) -> list[dict[str, Any]]:
    """Tilt / height of the tool for each joint vector, scored with `lfc.handover_pose` (offset unused here)."""
    base = base_frame() if base is None else base
    out = []
    for q in joint_sets:
        t = chain.fk(np.asarray(q, float)[:7], base)[0]
        tip = t[:3, 3]
        out.append(lfc.handover_pose(tip, quat_wxyz(t[:3, :3]), tip))
    return out


def last_frames(dataset_dir: Path) -> list[np.ndarray]:
    """`observation.state` of the last frame of every episode of a LeRobot v3 dataset."""
    import pyarrow.parquet as pq

    last: dict[int, tuple[int, np.ndarray]] = {}
    files = sorted((Path(dataset_dir) / "data").rglob("*.parquet"))
    if not files:
        raise SystemExit(f"{dataset_dir}: no parquet files")
    for f in files:
        t = pq.read_table(f, columns=["episode_index", "frame_index", "observation.state"])
        ep, fr = t.column("episode_index").to_numpy(), t.column("frame_index").to_numpy()
        st = t.column("observation.state").to_pylist()
        for e, i, s in zip(ep, fr, st):
            if int(e) not in last or int(i) > last[int(e)][0]:
                last[int(e)] = (int(i), np.asarray(s, float))
    return [last[e][1] for e in sorted(last)]


def expert_offsets(trials: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Handover pose of every expert trial that has tip telemetry and a handover time."""
    out = []
    for r in trials:
        tel = r.get("telemetry") or {}
        t, tip, quat, pos = tel.get("t"), tel.get("tip_pos"), tel.get("tip_quat"), tel.get("target_pos")
        h = r.get("handover_t")
        if h is None or not (t and tip and quat and pos):
            continue
        i = min(range(len(t)), key=lambda k: abs(float(t[k]) - float(h)))
        if i < len(tip) and i < len(quat) and i < len(pos):
            out.append(lfc.handover_pose(tip[i], quat[i], pos[i]))
    return out


def bounds(values: list[float]) -> dict[str, Any]:
    v = np.asarray(values, float)
    return {"lo": round(float(np.percentile(v, LO_P)), 4), "hi": round(float(np.percentile(v, HI_P)), 4),
            "n": int(v.size)}


def build(demo: list[dict[str, Any]], expert: list[dict[str, Any]], version: str,
          sources: dict[str, Any]) -> dict[str, Any]:
    if not demo:
        raise ValueError("no demo frames")
    if not expert:
        raise ValueError("no expert trials with tip telemetry")
    return {"range_version": version, "sources": sources,
            "tilt_deg": bounds([p["tilt_deg"] for p in demo]),
            "height_m": bounds([p["height_m"] for p in demo]),
            "offset_mm": {a: bounds([p["offset_mm"][a] for p in expert]) for a in ("x", "y", "z")},
            "percentiles": [LO_P, HI_P]}


def read_trials(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if not r.get("suite_stop"):
                rows.append(r)
    return rows


def load_chain(urdf: str | None):
    from shelf_reach_scan import Chain

    path = urdf or os.environ.get("SHELF_FRANKA_URDF")
    if not path or not Path(path).is_file():
        raise SystemExit("Franka URDF not found: pass --urdf or set SHELF_FRANKA_URDF (Isaac ships it under "
                         "exts/isaacsim.robot_motion.cumotion/robot_configurations/franka/robot.urdf)")
    return Chain(str(path), "panda_hand", HAND_TO_TIP)


def main(argv: list[str] | None = None, chain: Any = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demos", nargs="+", required=True, help="LeRobot dataset dirs of expert demos")
    ap.add_argument("--expert-run", required=True, help="expert run jsonl with tip telemetry (sim fc-v2)")
    ap.add_argument("--out", required=True, help="<root>/benchmarks/shelfpicking_local_data/expert_range/er-vN.json")
    ap.add_argument("--urdf", default="")
    a = ap.parse_args(argv)
    trials = read_trials(Path(a.expert_run))
    expert = expert_offsets(trials)
    if len(expert) < MIN_EXPERT_TRIALS:
        print(f"[expert-range] only {len(expert)} expert trials with tip telemetry (need {MIN_EXPERT_TRIALS}); "
              "run the expert on more scenes with the fc-v2 sim first", file=sys.stderr)
        return 3
    chain = chain or load_chain(a.urdf or None)
    joints = [q for d in a.demos for q in last_frames(Path(d))]
    out = Path(a.out)
    rng = build(demo_poses(joints, chain), expert, out.stem,
                {"demos": [Path(d).name for d in a.demos],
                 "expert_run": next((r.get("run_id") for r in trials if r.get("run_id")), Path(a.expert_run).stem)})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rng, indent=1), encoding="utf-8")
    print(json.dumps({"out": str(out), "demos": len(joints), "expert_trials": len(expert)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
