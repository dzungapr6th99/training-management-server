"""Find the top grasp of each item in MuJoCo: where the hand sits over the item and how far thumb and fingers open / close.

  .venv-mujoco\\Scripts\\python.exe twinbelt_tune_grasp.py --items pepsi,yakult --gens 6 --out grip.json
Each trial: real shop layout of a seed (neighbours included), arm set over the item, down, close, lift 22 cm, short waist shake. Score = held, upright,
item not pushed on the way down, neighbours untouched, and how much finger surface lies on the item (cm2, all five fingers; Dung 2026-12-12:
"gap tren nen tang tiet dien tiep xuc ngon tay voi vat"). Cross-entropy search. The winners go into twinbelt_expert.GRIP by hand.
"""
import argparse
import json
import multiprocessing as mp
import sys

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--items", default="coca_cola,yakult,brown_coffee,milk_carton,water_bottle,snack_box")
ap.add_argument("--gens", type=int, default=6)
ap.add_argument("--pop", type=int, default=48)
ap.add_argument("--jobs", type=int, default=10)
ap.add_argument("--out", default="grip.json")
#        name            mean   sd    lo     hi
SPACE = [("off_x", -0.030, 0.012, -0.07, 0.03), ("off_y", 0.030, 0.008, 0.005, 0.055), ("off_z", 0.0, 0.010, -0.035, 0.035),
         ("under", 0.055, 0.012, 0.020, 0.095), ("pitch", 22.0, 9.0, 0.0, 60.0),
         ("o_thumb_mcp", -0.35, 0.25, -0.78, 0.2), ("o_thumb_abd", 0.1, 0.25, -0.3, 0.9), ("o_mcp", 0.2, 0.3, -0.43, 1.1), ("o_pip", 0.7, 0.4, 0.0, 1.5),
         ("c_thumb_mcp", 0.50, 0.15, -0.2, 0.57), ("c_thumb_abd", 0.0, 0.3, -0.31, 0.9), ("c_thumb_pip", 0.4, 0.3, 0.0, 1.5), ("c_thumb_dip", 0.5, 0.3, 0.0, 1.2),
         ("c_mcp", 1.2, 0.3, 0.3, 1.74), ("c_pip", 0.9, 0.45, 0.0, 1.86), ("spread", 0.0, 0.15, -0.35, 0.35), ("c_pinky", 0.0, 0.2, -0.5, 0.5)]
MEAN, SD, LO, HI = (np.array([r[i] for r in SPACE]) for i in (1, 2, 3, 4))
FINGERS = ("index", "middle", "ring", "pinky")
ABD = {"index": -0.33, "middle": -0.28, "ring": -0.21, "pinky": -0.06}          # as the approved top hand
SPREAD = {"index": 1.0, "middle": 0.33, "ring": -0.33, "pinky": -1.0}              # fingers fan out (+) or together (-)
NEAR = 0.003                # m: skin this close to the item counts as touching (the rubber tips give about this much)
G = {}


def grip(x):
    v = dict(zip([r[0] for r in SPACE], [round(float(a), 4) for a in x]))
    op = {"thumb_mcp": v["o_thumb_mcp"], "thumb_abd": v["o_thumb_abd"], "thumb_dip": 0.0}
    cl = {f"thumb_{j}": v[f"c_thumb_{j}"] for j in ("mcp", "abd", "pip", "dip")}
    for f in FINGERS:
        op.update({f"{f}_mcp": v["o_mcp"], f"{f}_pip": v["o_pip"]})
        cl.update({f"{f}_mcp": min(1.74, v["c_mcp"] + (v["c_pinky"] if f in ("ring", "pinky") else 0.0)), f"{f}_pip": v["c_pip"]})
        op[f"{f}_abd"] = cl[f"{f}_abd"] = round(ABD[f] + SPREAD[f] * v["spread"], 4)
    return {"off": [v["off_x"], v["off_y"], v["off_z"]], "under": v["under"], "pitch": v["pitch"], "open": op, "closed": cl}


def init():
    sys.argv = ["tune"]
    import twinbelt_mujoco as Z
    import twinbelt_expert as X
    import twinbelt_plan as TP

    TP.LANES = (0.42, 0.36, 0.48)
    Z.PLAIN = None
    ready = [np.zeros(7), np.radians([94, 104, 9, -127, 20, -16, 30])]
    X.bind(Z, {"left": ready, "right": ready})
    G.update(Z=Z, X=X)


def skin(Z):
    """points spread evenly over every finger link and the palm: {side: [(body id, finger, points, cm2 per point)]}."""
    import trimesh
    from xml.etree import ElementTree as ET
    from pathlib import Path

    K, out = Z.K, {s: [] for s in Z.SIDES}
    base = Path(K.DUAL_URDF).parent
    for ln in ET.parse(str(K.DUAL_URDF)).getroot().findall("link"):
        n = ln.get("name")
        f = next((f for f in ("thumb", *FINGERS, "palm") if f in n), None)
        if f is None or not n.startswith(("left_", "right_")):
            continue
        for c in ln.findall("collision"):
            m = c.find("geometry/mesh")
            if m is None:
                continue
            t = trimesh.load(str(base / m.get("filename")), force="mesh")
            t.apply_scale([float(v) for v in m.get("scale", "1 1 1").split()])
            t = t.convex_hull
            p = np.asarray(trimesh.sample.sample_surface(t, 1200, seed=0)[0])
            T = K._T(c.find("origin"))
            out[n.split("_")[0]].append((Z.M.body(n).id, f, p @ T[:3, :3].T + T[:3, 3], 1e4 * t.area / len(p)))
    return out


def contact_area(Z, side, n_t, key):
    """({finger: cm2 on the item}, total of the fingers)."""
    if "skin" not in G:
        G["skin"] = skin(Z)
    pos, quat = Z.item_positions()
    R = np.zeros(9)
    Z.mujoco.mju_quat2Mat(R, quat[n_t])
    R = R.reshape(3, 3)
    fp, h = Z.TYPES[key][1], Z.TYPES[key][2]
    a = {}
    for b, f, p, w in G["skin"][side]:
        q = (p @ Z.D.xmat[b].reshape(3, 3).T + Z.D.xpos[b] - pos[n_t]) @ R
        d = (np.linalg.norm(q[:, :2], axis=1) - fp[0] / 2 if fp[0] == fp[1] else np.max(np.abs(q[:, :2]) - np.array(fp) / 2, axis=1))
        a[f] = a.get(f, 0.0) + w * float(np.sum(np.maximum(d, q[:, 2] - h) < NEAR))
    return a, sum(v for k, v in a.items() if k != "palm")


def pad_report(Z, side, n_t, key):
    """{finger: (pad angle to the surface deg, gap mm, cm under the top)} in the running simulation; 0 deg = fingerprint side flat on the item."""
    import twinbelt_pad_grasp as PG

    if "pads" not in G:
        G["pads"] = PG.pads()
    pos, quat = Z.item_positions()
    R = np.zeros(9)
    Z.mujoco.mju_quat2Mat(R, quat[n_t])
    R, out = R.reshape(3, 3), {}
    fp, h = Z.TYPES[key][1], Z.TYPES[key][2]
    for f, t in PG.TIP.items():
        b = Z.M.body(f"{side}_{t}").id
        B = Z.D.xmat[b].reshape(3, 3)
        p, n = G["pads"][side, f]
        p, n = R.T @ (B @ p + Z.D.xpos[b] - pos[n_t]), R.T @ B @ n
        if fp[0] == fp[1]:
            q = np.hypot(*p[:2])
            m, gap = np.r_[p[:2] / q, 0.0], q - fp[0] / 2
        else:
            e = np.abs(p[:2]) - np.array(fp) / 2
            i = int(np.argmax(e))
            m, gap = np.eye(3)[i] * np.sign(p[i]), e[i]
        out[f] = (round(float(np.degrees(np.arccos(np.clip(-n @ m, -1, 1))))), round(1000 * float(gap), 1), round(100 * (h - p[2]), 1))
    return out


def scenes(key, n=3):
    """seeds whose layout has `key` beside the robot: one per arm first."""
    X, out, s = G["X"], [], 0
    while len(out) < n:
        sel = X.pick_target(s, key)
        if sel is not None and (len(out) != 1 or sel[4] != out[0][4]):
            out.append(sel)
        s += 1
    return out


def trial(Z, X, sel):
    """(score, text) of one grasp."""
    pos, yaw, key, n_t, side = sel
    M, D, mj = Z.M, Z.D, Z.mujoco
    mj.mj_resetData(M, D)
    o, why = X.make_plan(key, n_t, side, pos, yaw)
    if o is None:
        return -3.0, "no plan " + why[-150:]
    Z.YAW_WANT[0] = o["yaw"]
    col = o["column"]
    idle = {s: np.zeros(Z.BLK) for s in Z.SIDES}
    Z.tgt[:] = [Z.HOME.get(n, 0.0) for n in Z.ALL]
    Z.tgt[Z.idx["waist_yaw"]] = o["yaw"]
    Z.tgt[:] = Z.syn_to_full(Z.a14(side, col[10], 0.0, idle), Z.tgt)
    Z.set_items(pos, yaw)
    Z.send(Z.tgt, teleport=True)
    step = lambda q, g, n=1: [Z.control_step(Z.a14(side, q, g, idle)) for _ in range(n)]  # noqa: E731
    step(col[10], 0.0, 12)
    p0 = Z.item_positions()[0]
    for q in col[:10][::-1]:
        step(q, 0.0, 2)
    step(col[0], 0.0, 5)
    p1 = Z.item_positions()[0]
    push = float(np.linalg.norm(p1[n_t] - p0[n_t]))
    for i in range(1, 24):
        step(col[0], i / 23)
    step(col[0], 1.0, 15)
    for q in col[1:]:
        step(q, 1.0, 2)
    step(col[-1], 1.0, 8)
    p2, q2 = Z.item_positions()
    a = o["yaw"]
    for t in np.linspace(0, 2 * np.pi, 50):              # shake: the waist swings 8 deg
        Z.YAW_WANT[0] = a + 0.14 * np.sin(t)
        step(col[-1], 1.0)
    p3, q3 = Z.item_positions()
    lift = float(np.clip((p3[n_t, 2] - p0[n_t, 2]) / 0.22, 0, 1))
    lift2 = float(np.clip((p2[n_t, 2] - p0[n_t, 2]) / 0.22, 0, 1))
    tilt = float(Z.tilt_deg(q3[n_t]))
    oth = [n for n in range(len(pos)) if n != n_t and pos[n, 2] > 0]
    moved = float(np.max(np.linalg.norm(p3[oth] - p0[oth], axis=1)))
    ok = lift > 0.9 and tilt < 12 and moved < 0.015
    area, tot = contact_area(Z, side, n_t, key)
    touch = sum(v > 0.4 for k, v in area.items() if k != "palm")
    grip_sc = (1.2 * min(tot / 25, 1.6) + 0.15 * touch + 0.3 * min(area["thumb"] / 6, 1)) if lift > 0.9 else 0.0
    sc = grip_sc + 1.5 * lift + 0.8 * lift2 + (1 - min(tilt, 60) / 60 if lift > 0.5 else 0) - 12 * min(push, 0.05) - 8 * min(moved, 0.1) + 0.7 * ok
    return sc, f"lift {22 * lift:.0f} cm tilt {tilt:.0f} push {100 * push:.1f} others {100 * moved:.1f} area {tot:.0f} cm2 {touch} fingers {'OK' if ok else '--'}"


def job(a):
    key, x, n = a
    Z, X = G["Z"], G["X"]
    if key not in G:
        G[key] = scenes(key, 6)
    X.GRIP[key] = grip(x)
    r = []
    for sel in G[key][:n]:
        try:
            r.append(trial(Z, X, sel))
        except Exception as e:  # a diverged simulation counts as a failed grasp
            r.append((-4.0, f"error {e}"))
        if n <= 2 and r[-1][0] < -1:
            r += [(-3.0, "skipped")] * (n - len(r))
            break
    s = [v[0] for v in r]
    return float(np.mean(s) + 0.5 * np.min(s)) / 1.5, [v[1] for v in r]


if __name__ == "__main__":
    a = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    out = {}
    with mp.Pool(a.jobs, initializer=init) as pool:
        for key in a.items.split(","):
            rng = np.random.default_rng(0)
            m, sd, best = MEAN.copy(), SD.copy(), (-9, None, None)
            if key == "brown_coffee" or key == "yakult":
                m[0], m[3] = -0.03, 0.04
            for gen in range(a.gens):
                xs = np.clip(m + sd * rng.normal(size=(a.pop, len(m))), LO, HI)
                if best[1] is not None:
                    xs[0] = best[1]
                res = pool.map(job, [(key, x, 2) for x in xs], chunksize=1)
                o = np.argsort([-r[0] for r in res])
                el = xs[o[:8]]
                m, sd = 0.2 * m + 0.8 * el.mean(0), np.maximum(0.3 * sd + 0.7 * el.std(0), 0.08 * SD)
                if res[o[0]][0] > best[0]:
                    best = (res[o[0]][0], xs[o[0]], res[o[0]][1])
                print(f"{key} gen {gen}: best {best[0]:.2f} {best[2]}; {sum(all('OK' in t for t in r[1]) for r in res)}/{a.pop} hold on both arms", flush=True)
            final = pool.map(job, [(key, x, 6) for x in (best[1], m, *xs[o[1:7]])], chunksize=1)       # more scenes: the robust one wins
            i = int(np.argmax([sum("OK" in t for t in r[1]) + 0.1 * r[0] for r in final]))
            x = (best[1], m, *xs[o[1:7]])[i]
            out[key] = grip(x)
            print(f"== {key}: {sum('OK' in t for t in final[i][1])}/6 {final[i][1]}", flush=True)
            json.dump(out, open(a.out, "w"), indent=1)
