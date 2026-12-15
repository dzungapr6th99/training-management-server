"""Hand synergy (open / closed posture) and approach direction from the user's own grasp takes (wilor_record_ui).

Each take folder holds wilor.npz: per frame 21 MediaPipe-order keypoints (wrist-relative, camera frame) and joints_cam
(the same joints with the camera translation, so the wrist moves). Every frame is retargeted onto the ORCA v2 hand of
the U8 with orca_teleop's adaptive analytical retargeter (the same one egodex_grasp_library.py uses). Per take:
  open   = the most open hand before the grasp (lowest finger curl before the hold),
  closed = the most curled hand (the hold),
  approach = wrist motion over the 0.4 s before the fingers start closing, in hand axes: along the fingers (wrist ->
             middle MCP), along the palm normal (palm side), across the hand (toward the thumb side).
Writes a dual_orca_kin synergy json (medians over the takes) like egodex_grasp_library.write_synergy. Run in the
orca_teleop env:

  python human_take_grasp.py --takes <root>/<object> --teleop-dir <training-management-server>/teleop \
      --orca-model <orca_core>/models/v1/orcahand-right/config.yaml --out data/human_synergy_side_can.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

FINGERS4 = ("index", "middle", "ring", "pinky")


def hand_axes(kp):
    """Unit axes of a right hand from keypoints (21,3): f along the fingers, n palm normal (palm side), s = n x f."""
    f = kp[9] - kp[0]
    f /= np.linalg.norm(f)
    a, b = kp[5] - kp[0], kp[17] - kp[0]
    n = np.cross(a, b)
    n /= np.linalg.norm(n)
    return f, n, np.cross(n, f)


def analyse(take, retargeter, TargetPose, joint_order):
    z = np.load(take / "wilor.npz")
    kp, jc, det = z["keypoints"].astype(float), z["joints_cam"].astype(float), z["detected"].astype(bool)
    t = (z["t_ns"] - z["t_ns"][0]) / 1e9
    ok = det & np.isfinite(kp).all(axis=(1, 2))
    retargeter.reset()
    for k in kp[ok][:30]:
        retargeter.retarget(TargetPose(joint_positions=k))
    retargeter.reset_tracking()
    q = np.full((len(kp), len(joint_order)), np.nan)
    last = None
    for i in range(len(kp)):
        if ok[i]:
            out = retargeter.retarget(TargetPose(joint_positions=kp[i]))
            if out is not None:
                d = out.as_dict()
                last = np.array([d[j] for j in joint_order], float)
        if last is not None:
            q[i] = last
    idx = {j: i for i, j in enumerate(joint_order)}
    curl = np.nanmean([q[:, idx[f"{f}_mcp"]] + q[:, idx[f"{f}_pip"]] for f in FINGERS4], axis=0)
    k_cl = int(np.nanargmax(curl[: max(2, int(0.7 * len(q)))]))
    k_op = int(np.nanargmin(curl[: k_cl + 1]))
    # closing starts where the curl first passes 20 % of the way from open to closed
    thr = curl[k_op] + 0.2 * (curl[k_cl] - curl[k_op])
    k_c = k_op + int(np.argmax(curl[k_op:k_cl + 1] > thr))
    k0 = int(np.searchsorted(t, t[k_c] - 0.4))
    w = jc[:, 0]
    v = w[k_c] - w[k0]
    f, n, s = hand_axes(kp[k_c])
    app = np.array([v @ f, v @ n, v @ s])
    return dict(take=take.name, frames=len(kp), open_i=k_op, close_start_i=k_c, closed_i=k_cl,
                approach_cm=(app * 100).round(1).tolist(), approach_dir=(app / (np.linalg.norm(app) + 1e-9)).round(2).tolist(),
                q_open=q[k_op], q_closed=q[k_cl]), joint_order


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--takes", type=Path, required=True, help="folder of take folders (one object)")
    ap.add_argument("--teleop-dir", type=Path, required=True)
    ap.add_argument("--orca-model", type=Path, required=True)
    ap.add_argument("--hand", default="right")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--close-gain", type=float, default=1.3)
    a = ap.parse_args(argv)
    sys.path.insert(0, str(a.teleop_dir))
    from orca_teleop.retargeting.adaptive_analytical import AdaptiveAnalyticalRetargeter
    from orca_teleop.retargeting.retargeter import TargetPose
    rt = AdaptiveAnalyticalRetargeter.from_paths(model_path=str(a.orca_model),
                                                 urdf_path=str(a.teleop_dir / f"orcahand_v2_{a.hand}_u8.urdf"),
                                                 config_path=str(a.teleop_dir / "adaptive_analytical_orca_v2_u8.yaml"))
    joint_order = [j for j in rt._hand.config.joint_ids if j != "wrist"]
    res = []
    for take in sorted(p for p in a.takes.iterdir() if (p / "wilor.npz").exists()):
        r, names = analyse(take, rt, TargetPose, joint_order)
        res.append(r)
        print(r["take"], "open", r["open_i"], "close start", r["close_start_i"], "closed", r["closed_i"],
              "approach cm (along fingers, palm normal, across)", r["approach_cm"])
    pre = np.radians(np.nanmedian([r["q_open"] for r in res], 0))
    cl = np.radians(np.nanmedian([r["q_closed"] for r in res], 0))
    flex = {f"{f}_{j}" for f in FINGERS4 for j in ("mcp", "pip")}
    a.out.write_text(json.dumps(dict(
        synergy="human_takes", units="rad, ORCA v2 U8 URDF joint convention",
        source=f"{len(res)} takes of the user's own grasp ({a.takes.name}), WiLoR; human_take_grasp.py",
        close_gain=a.close_gain, grasp_obj_offset=[-0.035, 0.0, 0.0],
        open={n: float(v) for n, v in zip(names, pre)},  # human open V (not opened further: the V is the point)
        closed={n: (float(v) * a.close_gain if n in flex else float(v)) for n, v in zip(names, cl)},
        approach=[dict(take=r["take"], approach_cm=r["approach_cm"], approach_dir=r["approach_dir"]) for r in res]),
        indent=1))
    print("wrote", a.out)
    for n_, o, c in zip(names, pre, cl):
        print(f"  {n_:12s} open {o:+.2f} closed {c:+.2f}")


if __name__ == "__main__":
    main()
