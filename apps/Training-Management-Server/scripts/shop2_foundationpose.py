"""6D item poses + item type from FoundationPose, on top of the objects shop2_perception.py --batch found.

For every object LocateAnything found (episode_XXXX.perception.npz: box + "may be" type bits), FoundationPose
registers each candidate item mesh (shop2_item_meshes.py) in the head RGB-D frame; the scorer's best score picks the
type, so this also settles which item it is. Writes episode_XXXX.foundationpose.npz next to the frames.npz, in the
same object slots as the perception sidecar. Resumable; runs in the FoundationPose venv on the Jetson:

  cd ~/perception/fp && venv/bin/python shop2_foundationpose.py --batch ../pack/shop2_reach_v3_depth
  ... --eval EPISODE.npz --perception EPISODE.perception.npz --frames 100,231,400   (score against sim ground truth)

Frames: the head camera pose (head_camera_to_robot) is OpenGL-style (x right, y up, looking down -z) with pixel
centres at u + 0.5; FoundationPose wants OpenCV (y down, looking down +z) with pixel centres at u.
"""

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np

FP_ROOT = Path(os.environ.get("FP_ROOT", Path(__file__).resolve().parent))
sys.path.insert(0, str(FP_ROOT / "repo"))  # NVlabs/FoundationPose; its weights in repo/weights/<run>/
sys.path.insert(0, str(FP_ROOT / "shim"))  # pytorch3d's pure-Python transforms (the CUDA build fails on torch 2.15)
MESHES = FP_ROOT / "meshes"
GL_FROM_CV = np.diag([1.0, -1.0, -1.0, 1.0])
SURFACE_TOL = 0.04  # m: an item base this close to the surface below its box stands on it
GENERATOR = "NVlabs/FoundationPose@a1b694b (no_diffusion weights, model-based, shop2 item meshes) (shop2_foundationpose.py)"


def load_estimators(type_names):
    import nvdiffrast.torch as dr
    import trimesh
    from estimater import FoundationPose, PoseRefinePredictor, ScorePredictor

    logging.disable(logging.INFO)
    scorer, refiner, glctx = ScorePredictor(), PoseRefinePredictor(), dr.RasterizeCudaContext()
    est = {}
    for t in type_names:
        mesh = trimesh.load(MESHES / f"{t}.ply")
        est[t] = FoundationPose(model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh, scorer=scorer,
                                refiner=refiner, glctx=glctx, debug=0, debug_dir="/tmp/fp_debug")
    return est


def cv_intrinsics(K, depth_shape, rgb_shape):
    fx, fy, cx, cy = (float(k) for k in K)
    if depth_shape != rgb_shape:  # strided depth: back to the RGB size
        s = depth_shape[0] / rgb_shape[0]
        fx, fy, cx, cy = fx / s, fy / s, (cx - 0.5) / s + 0.5, (cy - 0.5) / s + 0.5
    return np.array([[fx, 0, cx - 0.5], [0, fy, cy - 0.5], [0, 0, 1]])


def object_mask(depth_m, box, band=0.08):
    """Box pixels whose depth is within band of the box centre's median depth (the item, not the counter behind)."""
    h, w = depth_m.shape
    u0, v0, u1, v1 = (int(round(x)) for x in box)
    u0, v0, u1, v1 = max(u0, 0), max(v0, 0), min(u1, w - 1), min(v1, h - 1)
    if u1 - u0 < 3 or v1 - v0 < 3:
        return None
    cu, cv, hu, hv = (u0 + u1) // 2, (v0 + v1) // 2, max(1, (u1 - u0) // 4), max(1, (v1 - v0) // 4)
    core = depth_m[cv - hv:cv + hv + 1, cu - hu:cu + hu + 1]
    core = core[core > 0]
    if not len(core):
        return None
    d0 = float(np.median(core))
    m = np.zeros((h, w), bool)
    box_d = depth_m[v0:v1 + 1, u0:u1 + 1]
    m[v0:v1 + 1, u0:u1 + 1] = (box_d > 0) & (np.abs(box_d - d0) < band)
    return m if m.sum() >= 30 else None


def depth_full(depth_mm, rgb_shape):
    d = depth_mm.astype(np.float32) / 1000.0
    if d.shape != rgb_shape:
        h, w = rgb_shape
        d = d[np.arange(h) * d.shape[0] // h][:, np.arange(w) * d.shape[1] // w]
    return d


def surface_z(depth_m, K_cv, cam_to_robot, box, rows=12):
    """Robot-frame height of the surface just below the box (the counter the item stands on), or None."""
    h, w = depth_m.shape
    u0, v0, u1, v1 = (int(round(x)) for x in box)
    u0, u1 = max(u0, 0), min(u1, w - 1)
    vb0, vb1 = min(max(v1 + 2, 0), h - 1), min(v1 + 2 + rows, h)
    if vb1 - vb0 < 2 or u1 - u0 < 3:
        return None
    vv, uu = np.mgrid[vb0:vb1, u0:u1 + 1]
    d = depth_m[vv, uu]
    ok = d > 0
    if ok.sum() < 20:
        return None
    x = (uu[ok] - K_cv[0, 2]) / K_cv[0, 0] * d[ok]
    y = (vv[ok] - K_cv[1, 2]) / K_cv[1, 1] * d[ok]
    p_cv = np.stack([x, y, d[ok], np.ones(ok.sum())])
    return float(np.median((cam_to_robot @ GL_FROM_CV @ p_cv)[2]))


def upright_grid(cam_to_robot, n_yaw):
    """Object-in-camera (OpenCV) rotations of an item standing upright on the counter, turned in n_yaw steps."""
    import torch

    R_cv_robot = (cam_to_robot @ GL_FROM_CV)[:3, :3].T
    grid = np.tile(np.eye(4), (n_yaw, 1, 1))
    for i, a in enumerate(np.linspace(0, 2 * np.pi, n_yaw, endpoint=False)):
        c, s = np.cos(a), np.sin(a)
        grid[i, :3, :3] = R_cv_robot @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return torch.as_tensor(grid, device="cuda", dtype=torch.float)


def fit(est, type_names, rgb, depth_m, K_cv, cam_to_robot, box, bits, iters, n_yaw=0):
    """Best (type, robot-frame 4x4 pose, score) over the candidate types (bits; all types when none). n_yaw > 0:
    start only from upright poses (items stand on the counter) instead of FoundationPose's 252-view grid."""
    mask = object_mask(depth_m, box)
    if mask is None:
        return None
    cands = [t for t, b in zip(type_names, bits) if b > 0] or list(type_names)
    fits = []
    for t in cands:
        if n_yaw:
            est[t].rot_grid = upright_grid(cam_to_robot, n_yaw)
        pose_cv = est[t].register(K=K_cv, rgb=rgb, depth=depth_m, ob_mask=mask, iteration=iters)
        fits.append((t, cam_to_robot @ GL_FROM_CV @ pose_cv, float(est[t].scores[0])))
    # The scorer prefers the bigger mesh (it sinks into the counter to match the visible top), so when the item
    # stands on a surface, the type is the one whose base sits on it; otherwise (held in the hand) the best score.
    zc = surface_z(depth_m, K_cv, cam_to_robot, box)
    if zc is not None:
        gap = [abs(f[1][2, 3] - zc) for f in fits]
        if min(gap) < SURFACE_TOL:
            return fits[int(np.argmin(gap))]
    return max(fits, key=lambda f: f[2])


def rot6(R):
    return np.r_[R[:, 0], R[:, 1]]


def batch(args):
    files = sorted(Path(args.batch).rglob("episode_*.frames.npz"))
    todo = []
    for f in files:
        perc = f.with_name(f.name.replace(".frames.", ".perception."))
        out = f.with_name(f.name.replace(".frames.", ".foundationpose."))
        if perc.exists() and not out.exists():
            todo.append((f, perc, out))
    print(f"[fp] {len(files)} packs, {len(todo)} to do", flush=True)
    if args.reverse:
        todo.reverse()
    est, done = [None], 0  # estimators load on the first claimed episode
    for n, (f, perc, out) in enumerate(todo):
        if args.max and done >= args.max:
            return
        if args.stop_file and Path(args.stop_file).exists():
            print("[fp] stop file found, pausing", flush=True)
            return
        lock = claim(out)
        if lock is None:
            continue
        try:
            fit_episode(args, f, perc, out, est, f"{n + 1}/{len(todo)}")
        finally:
            lock.unlink(missing_ok=True)
        done += 1


LOCK_STALE_S = 900  # an episode takes 1-3 min; a lock this old belongs to a killed worker


def claim(out):
    """Claim one episode for this worker (several workers may share the pack dir); None if done or taken."""
    lock = out.with_name(out.name + ".lock")
    if out.exists():
        return None
    try:
        if lock.exists() and time.time() - lock.stat().st_mtime > LOCK_STALE_S:
            lock.unlink(missing_ok=True)
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return None
    os.write(fd, f"{os.environ.get('COMPUTERNAME') or os.uname().nodename} {os.getpid()}".encode())
    os.close(fd)
    if out.exists():  # finished by another worker between the check and the claim
        lock.unlink(missing_ok=True)
        return None
    return lock


def fit_episode(args, f, perc, out, est_box, label):
    t0 = time.time()
    z, p = np.load(f), np.load(perc)
    type_names = [str(t) for t in p["type_names"]]
    if est_box[0] is None:
        est_box[0] = load_estimators(type_names)
    est = est_box[0]
    S, M = p["valid"].shape
    pose = np.tile(np.eye(4, dtype=np.float32), (S, M, 1, 1))
    score = np.zeros((S, M), np.float32)
    tid = np.full((S, M), -1, np.int16)
    for j in range(S):
        rgb = z["camera1"][j]
        K = cv_intrinsics(z["depth_intrinsics"], z["depth_mm"][j].shape, rgb.shape[:2])
        d = depth_full(z["depth_mm"][j], rgb.shape[:2])
        for k in np.nonzero(p["valid"][j] > 0)[0]:
            r = fit(est, type_names, rgb, d, K, z["head_camera_to_robot"][j], p["box"][j, k], p["types"][j, k],
                    args.iters, args.upright)
            if r:
                tid[j, k], pose[j, k], score[j, k] = type_names.index(r[0]), r[1], r[2]
    tmp = out.with_name("tmp_" + out.name)
    np.savez_compressed(tmp, t=p["t"], n_frames=p["n_frames"], pose=pose, score=score, type_id=tid,
                        type_names=np.array(type_names), generator=GENERATOR)
    tmp.replace(out)
    dt = time.time() - t0
    n = int((tid >= 0).sum())
    print(f"[fp] {label} {f.parent.name}/{f.name}: {n} poses in {S} frames, {dt:.0f} s ({dt / max(n, 1):.1f} s/pose)",
          flush=True)


def evaluate(args):
    z, p = np.load(args.eval), np.load(args.perception)
    type_names = [str(t) for t in p["type_names"]]
    est = load_estimators(type_names)
    gt_types = [str(t) for t in z["obj_types"]]
    rows = []
    for t in [int(s) for s in args.frames.split(",")]:
        j = int(np.argmin(np.abs(p["t"] - t)))
        t = int(p["t"][j])
        rgb = z["camera1"][t]
        K = cv_intrinsics(z["depth_intrinsics"], z["depth_mm"][t].shape, rgb.shape[:2])
        d = depth_full(z["depth_mm"][t], rgb.shape[:2])
        gp = z["obj_pose_robot"][t]
        inside = np.nonzero(gp[:, 2] > -1)[0]
        for k in np.nonzero(p["valid"][j] > 0)[0]:
            t0 = time.time()
            r = fit(est, type_names, rgb, d, K, z["head_camera_to_robot"][t], p["box"][j, k], p["types"][j, k],
                    args.iters, args.upright)
            dt = time.time() - t0
            if r is None:
                rows.append({"t": t, "slot": int(k), "fit": None})
                continue
            typ, P, sc = r
            e = np.linalg.norm(gp[inside, :2] - P[:2, 3], axis=1)
            n = inside[e.argmin()]
            # tilt error: angle between the item's up axis and the ground-truth up axis
            w, x, y, zq = gp[n, 3:7]
            up_gt = np.array([2 * (x * zq + w * y), 2 * (y * zq - w * x), 1 - 2 * (x * x + y * y)])
            tilt = float(np.degrees(np.arccos(np.clip(P[:3, 2] @ up_gt, -1, 1))))
            row = {"t": t, "slot": int(k), "type": typ, "gt_type": gt_types[n], "score": round(sc, 2),
                   "xy_err_cm": round(100 * float(e.min()), 1), "z_err_cm": round(100 * float(P[2, 3] - gp[n, 2]), 1),
                   "tilt_err_deg": round(tilt, 1), "la_xy_err_cm": round(100 * float(np.linalg.norm(
                       gp[n, :2] - p["xyz"][j, k, :2])), 1), "cands": int((p["types"][j, k] > 0).sum()),
                   "s": round(dt, 1)}
            rows.append(row)
            print(json.dumps(row), flush=True)
    ok = [r for r in rows if r.get("type")]
    print(json.dumps({"fits": len(ok), "type_right": sum(r["type"] == r["gt_type"] for r in ok),
                      "xy_err_cm_median": float(np.median([r["xy_err_cm"] for r in ok])) if ok else None,
                      "la_xy_err_cm_median": float(np.median([r["la_xy_err_cm"] for r in ok])) if ok else None,
                      "s_per_fit": float(np.mean([r["s"] for r in ok])) if ok else None}), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--batch", help="dir of *.frames.npz + *.perception.npz")
    mode.add_argument("--eval", help="raw episode npz (with --scene-labels ground truth)")
    ap.add_argument("--perception", help="--eval: that episode's perception sidecar")
    ap.add_argument("--frames", default="100,231,400")
    ap.add_argument("--iters", type=int, default=3, help="refiner iterations (FoundationPose default 5)")
    ap.add_argument("--stop-file", default="", help="--batch: stop between episodes when this file exists")
    ap.add_argument("--upright", type=int, default=12,
                    help="start from N upright yaw poses (items stand on the counter); 0 = FoundationPose's full grid")
    ap.add_argument("--max", type=int, default=0, help="--batch: at most N episodes this run (0 = all)")
    ap.add_argument("--reverse", action="store_true", help="--batch: work from the last episode (a second machine)")
    args = ap.parse_args()
    batch(args) if args.batch else evaluate(args)


if __name__ == "__main__":
    main()
