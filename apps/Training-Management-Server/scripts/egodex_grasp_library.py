"""Human grasp library from Apple EgoDex for the U8 / ORCA v2 expert.

For each EgoDex pick episode (one hand), this script
  1. maps the ARKit hand joints to MediaPipe-21 keypoints (training-management-server/teleop/egodex_replay.py),
  2. retargets every frame offline onto the ORCA v2 hand of the U8 with orca_teleop's adaptive analytical retargeter
     (the same retargeter + config the user checked live in the viewer),
  3. measures, in a gravity-aligned frame (ARKit world: +y up), what the scripted expert gets wrong:
       * palm orientation at contact: angle between the palm normal and straight down (0 deg = top grasp,
         90 deg = side grasp),
       * approach: elevation of the wrist velocity in the 0.3 s before contact (-90 = straight down, 0 = horizontal),
       * timing: when the thumb and the four fingers reach half of their closing motion, relative to contact,
  4. saves one npz per episode (joint trajectory in URDF radians, wrist pose, the measures) plus a summary json.

Contact = the lowest wrist point in the first 70 % of the episode (reach -> grasp -> lift; the lift starts there).

EgoDex is CC-BY-NC-ND-4.0: the derived library is for internal, non-commercial training only and must not be
redistributed. Run in the orca_teleop env (needs h5py, orca_teleop, orca_core):

  python egodex_grasp_library.py --egodex E:/datasets/egodex/test --teleop-dir <training-management-server>/teleop \
      --out <dir> [--objects cup,bottle,can] [--hand right] [--limit 50]
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path

import numpy as np

log = logging.getLogger("egodex_grasps")

FINGERS4 = ("index", "middle", "ring", "pinky")
THUMB = ("thumb_mcp", "thumb_abd", "thumb_pip", "thumb_dip")
CYLINDER_WORDS = ("cup", "mug", "bottle", "can", "jar", "tube", "glass", "sanitizer", "spray", "purell", "tumbler",
                  "container", "shaker", "lotion", "soda", "drink", "coke", "cola", "beer", "soapbottle")
FPS = 30.0


def episode_meta(h5):
    import h5py
    with h5py.File(h5, "r") as f:
        a = dict(f.attrs)
    objs = [str(o) for o in a.get("llm_objects", [])]
    env = str(a.get("environment", ""))
    hand = "right" if "hand:right" in env else "left" if "hand:left" in env else ""
    desc = str(a.get("llm_description", ""))
    return dict(objects=objs, hand=hand, description=desc, task=str(a.get("task", h5.parent.name)),
                verbs=[str(v) for v in a.get("llm_verbs", [])])


def world_keypoints(h5, side):
    """(N,21,3) MediaPipe-order joints in the ARKit world frame (+y up) and (N,3,3) wrist rotations."""
    import h5py
    from egodex_replay import mediapipe_joint_names
    names = mediapipe_joint_names(side)
    with h5py.File(h5, "r") as f:
        tfs = np.stack([f[f"transforms/{n}"][()] for n in names], axis=1)
        conf = (np.stack([f[f"confidences/{n}"][()] for n in names], axis=1) if "confidences" in f
                else np.ones(tfs.shape[:2]))
    return tfs[..., :3, 3], tfs[:, 0, :3, :3], conf


def half_time(x, t, t0):
    """Time (s, relative to t0) when x first reaches half way between its start value and its max/min over the episode
    in the direction it moves most; nan if it hardly moves (< 10 deg)."""
    lo, hi = x[: max(3, len(x) // 10)].mean(), None
    amp_up, amp_dn = x.max() - lo, lo - x.min()
    if max(amp_up, amp_dn) < 10.0:
        return np.nan
    if amp_up >= amp_dn:
        hi = lo + 0.5 * amp_up
        idx = np.argmax(x >= hi)
    else:
        hi = lo - 0.5 * amp_dn
        idx = np.argmax(x <= hi)
    return float(t[idx] - t0)


def _smooth(x, k=5):
    ker = np.ones(k) / k
    pad = np.pad(x, ((k // 2, k // 2),) + ((0, 0),) * (x.ndim - 1), mode="edge")
    return np.stack([np.convolve(pad[:, i], ker, "valid") for i in range(x.shape[1])], 1) if x.ndim == 2 \
        else np.convolve(pad, ker, "valid")


def contact_index(wrist, h):
    """Grasp moment = start of the lift: walk back from the fastest upward wrist motion (first 80 % of the episode) to
    the last frame that was not yet rising. EgoDex clips often start mid-reach and the resting hand is the lowest
    point, so neither "lowest wrist" nor "left the rest pose" works. Needs a real lift (>= 4 cm)."""
    n = len(wrist)
    vz = np.gradient(_smooth(h, 7)) * FPS
    end = max(3, int(0.8 * n))
    k_peak = int(np.argmax(vz[:end]))
    if vz[k_peak] < 0.08:
        return None
    k = k_peak
    while k > 0 and vz[k] > 0.02:
        k -= 1
    if h[k:].max() - h[k] < 0.04:
        return None
    return k


def analyse(h5, side, retargeter, TargetPose, joint_order):
    pts_w, R_w, conf = world_keypoints(h5, side)
    n = len(pts_w)
    if n < 20:
        return None, "too short"
    # wrist-relative keypoints in the camera frame are what the live teleop sends; the retargeter normalises the hand
    # frame itself, so world-frame wrist-relative keypoints are equivalent (a rotation)
    kp = (pts_w - pts_w[:, :1]).astype(np.float64)
    palm = np.linalg.norm(kp[:, 9], axis=1)
    good = (conf[:, 0] >= 0.3) & (palm > 0.03) & (palm < 0.25)
    if good.mean() < 0.8:
        return None, f"low confidence ({good.mean():.0%} usable)"

    retargeter.reset()
    for k in kp[good][:40]:  # hand-size calibration (first frames), then replay from the start
        retargeter.retarget(TargetPose(joint_positions=k))
    retargeter.reset_tracking()
    q = np.full((n, len(joint_order)), np.nan)
    last = None
    for i in range(n):
        if good[i]:
            out = retargeter.retarget(TargetPose(joint_positions=kp[i]))
            if out is not None:
                d = out.as_dict()
                last = np.array([d[j] for j in joint_order], float)
        if last is not None:
            q[i] = last
    if np.isnan(q).all():
        return None, "retarget failed"
    first = np.argmax(~np.isnan(q[:, 0]))
    q[:first] = q[first]

    t = np.arange(n) / FPS
    wrist = pts_w[:, 0]
    up = np.array([0.0, 1.0, 0.0])
    h = wrist @ up
    k_c = contact_index(wrist, h)
    if k_c is None:
        return None, "no reach/lift found"
    t_c = t[k_c]
    # palm normal (towards the palm side) from wrist, index MCP, pinky MCP; sign: right hand = (index x pinky)
    a, b = pts_w[k_c, 5] - pts_w[k_c, 0], pts_w[k_c, 17] - pts_w[k_c, 0]
    nrm = np.cross(a, b) if side == "right" else np.cross(b, a)
    nrm /= np.linalg.norm(nrm) + 1e-9
    palm_down_deg = float(np.degrees(np.arccos(np.clip(nrm @ -up, -1, 1))))
    k0 = max(0, k_c - int(0.3 * FPS))
    v = wrist[k_c] - wrist[k0]
    approach_elev = float(np.degrees(np.arcsin(np.clip((v @ up) / (np.linalg.norm(v) + 1e-9), -1, 1)))) \
        if np.linalg.norm(v) > 0.01 else np.nan
    idx = {j: i for i, j in enumerate(joint_order)}
    curl = np.mean([q[:, idx[f"{f}_mcp"]] + q[:, idx[f"{f}_pip"]] for f in FINGERS4], axis=0)
    thumb_flex = q[:, idx["thumb_mcp"]] + q[:, idx["thumb_pip"]] + q[:, idx["thumb_dip"]]
    res = dict(
        frames=n, contact_s=float(t_c), duration_s=float(t[-1]),
        palm_down_deg=palm_down_deg, approach_elev_deg=approach_elev,
        fingers_half_s=half_time(curl, t, t_c), thumb_half_s=half_time(thumb_flex, t, t_c),
        thumb_abd_half_s=half_time(q[:, idx["thumb_abd"]], t, t_c),
        reach_cm=float(np.linalg.norm(wrist[k_c] - wrist[0]) * 100),
        lift_cm=float((h[k_c:].max() - h[k_c]) * 100),
    )
    arrays = dict(t=t, q_deg=q, joint_names=np.array(joint_order), wrist_pos_world=wrist, wrist_rot_world=R_w,
                  keypoints_world=pts_w, contact_index=k_c)
    return (res, arrays), ""


def write_synergy(lib, summary, out, close_gain):
    """egodex_v2 synergy for dual_orca_kin: medians over the pick episodes of
       pre  = the most open hand before the grasp (the clips start at the object, so the fingers are already partly
              curled; the expert opens them fully for its approach: finger mcp/pip = 0, thumb and abduction = human),
       closed = the most curled hand in the first 70 % (the hold): thumb and abduction = human, finger mcp/pip =
              human x close_gain (position targets past the surface squeeze the item, as power_v1 did)."""
    pre, cl, names = [], [], None
    for s in summary:
        d = np.load(lib / f"{s['id']}.npz")
        q, names = d["q_deg"], [str(n) for n in d["joint_names"]]
        curl = np.mean([q[:, names.index(f"{f}_mcp")] + q[:, names.index(f"{f}_pip")] for f in FINGERS4], axis=0)
        k = int(np.nanargmax(curl[: max(2, int(0.7 * len(q)))]))
        k0 = int(np.nanargmin(curl[: k + 1]))
        pre.append(q[k0])
        cl.append(q[k])
    pre, cl = np.radians(np.nanmedian(pre, 0)), np.radians(np.nanmedian(cl, 0))
    flex = {f"{f}_{j}" for f in FINGERS4 for j in ("mcp", "pip")}
    open_ = {n: (0.0 if n in flex else float(v)) for n, v in zip(names, pre)}
    closed = {n: (float(v) * close_gain if n in flex else float(v)) for n, v in zip(names, cl)}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(
        synergy="egodex_v2", units="rad, ORCA v2 U8 URDF joint convention",
        source=f"{len(summary)} EgoDex right-hand pick episodes ({lib.name}); egodex_grasp_library.py write_synergy",
        license="derived from Apple EgoDex (CC-BY-NC-ND-4.0): internal non-commercial use, do not redistribute",
        close_gain=close_gain, grasp_obj_offset=[-0.035, 0.0, 0.0],
        open=open_, closed=closed,
        human_pre=dict(zip(names, map(float, pre))), human_closed=dict(zip(names, map(float, cl)))), indent=1))
    log.info("wrote %s", out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--egodex", type=Path, required=True, help="EgoDex split folder (e.g. .../egodex/test)")
    ap.add_argument("--teleop-dir", type=Path, required=True,
                    help="training-management-server/teleop (egodex_replay.py, ORCA v2 U8 URDF + retarget config)")
    ap.add_argument("--orca-model", type=Path, required=True, help="orca_core models/v1/orcahand-<side>/config.yaml")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tasks", default="basic_pick_place", help="comma list of EgoDex task folders, or 'all'")
    ap.add_argument("--objects", default="cylinder", help="'cylinder' (cups/bottles/cans...), 'all' or comma words")
    ap.add_argument("--hand", choices=["right", "left"], default="right")
    ap.add_argument("--verb", default="pick", help="keep episodes whose llm_verbs contain this ('' = any)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--unlabelled-hand", action="store_true",
                    help="also analyse --hand in episodes whose metadata names no hand (most tasks besides "
                         "basic_pick_place); contact detection then picks that hand's own lowest point")
    ap.add_argument("--synergy-out", type=Path, help="also write the egodex_v2 hand synergy (dual_orca_kin) here")
    ap.add_argument("--close-gain", type=float, default=1.3,
                    help="closed finger flexion = human closed x this (targets past contact squeeze the item)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    sys.path.insert(0, str(args.teleop_dir))
    from orca_teleop.retargeting.adaptive_analytical import AdaptiveAnalyticalRetargeter
    from orca_teleop.retargeting.retargeter import TargetPose
    urdf = args.teleop_dir / f"orcahand_v2_{args.hand}_u8.urdf"
    cfg = args.teleop_dir / "adaptive_analytical_orca_v2_u8.yaml"
    retargeter = AdaptiveAnalyticalRetargeter.from_paths(model_path=str(args.orca_model), urdf_path=str(urdf),
                                                         config_path=str(cfg))
    joint_order = [j for j in retargeter._hand.config.joint_ids if j != "wrist"]

    words = CYLINDER_WORDS if args.objects == "cylinder" else None if args.objects == "all" else \
        tuple(w.strip() for w in args.objects.split(","))
    tasks = None if args.tasks == "all" else set(args.tasks.split(","))
    files = sorted(p for p in args.egodex.rglob("*.hdf5") if tasks is None or p.parent.name in tasks)
    args.out.mkdir(parents=True, exist_ok=True)
    summary, skipped = [], {}
    for h5 in files:
        m = episode_meta(h5)
        if m["hand"] not in ((args.hand, "") if args.unlabelled_hand else (args.hand,)) or (args.verb and args.verb not in m["verbs"]):
            continue
        text = " ".join(m["objects"] + [m["description"]]).lower()
        if words and not any(re.search(rf"\b{w}s?\b", text) for w in words):
            continue
        r, why = analyse(h5, args.hand, retargeter, TargetPose, joint_order)
        if r is None:
            skipped[why] = skipped.get(why, 0) + 1
            continue
        res, arrays = r
        ep_id = f"{h5.parent.name}_{h5.stem}"
        np.savez_compressed(args.out / f"{ep_id}.npz", **arrays, description=m["description"])
        summary.append(dict(id=ep_id, source=str(h5.relative_to(args.egodex)), **m, **res))
        log.info("%-28s palm-down %5.1f deg  approach %6.1f deg  fingers %+.2fs thumb %+.2fs  | %s", ep_id,
                 res["palm_down_deg"], res["approach_elev_deg"], res["fingers_half_s"], res["thumb_half_s"],
                 m["description"][:60])
        if args.limit and len(summary) >= args.limit:
            break
    (args.out / "summary.json").write_text(json.dumps(dict(
        source="Apple EgoDex (CC-BY-NC-ND-4.0, internal non-commercial use only, do not redistribute)",
        split=str(args.egodex), hand=args.hand, objects=args.objects, episodes=summary, skipped=skipped,
        joint_units="degrees, ORCA v2 U8 URDF joint convention (v1 joint names)"), indent=1, default=float))

    if summary and args.synergy_out:
        write_synergy(args.out, summary, args.synergy_out, args.close_gain)
    if summary:
        def stat(k):
            v = np.array([s[k] for s in summary], float)
            v = v[np.isfinite(v)]
            return f"median {np.median(v):+.2f}  IQR [{np.percentile(v, 25):+.2f}, {np.percentile(v, 75):+.2f}]  n={len(v)}"
        print(f"\n{len(summary)} episodes kept, skipped: {skipped}")
        for k in ("palm_down_deg", "approach_elev_deg", "fingers_half_s", "thumb_half_s", "thumb_abd_half_s",
                  "reach_cm", "lift_cm"):
            print(f"  {k:18s} {stat(k)}")
        side = np.mean([s["palm_down_deg"] > 50 for s in summary])
        early = np.mean([s["thumb_half_s"] < s["fingers_half_s"] - 0.1 for s in summary
                         if np.isfinite(s["thumb_half_s"]) and np.isfinite(s["fingers_half_s"])])
        print(f"  side grasps (palm > 50 deg from down): {side:.0%}   thumb closes >0.1 s before fingers: {early:.0%}")


if __name__ == "__main__":
    main()
