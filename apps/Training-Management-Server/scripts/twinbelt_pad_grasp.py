"""Top grasp with the finger PADS (the fingerprint side, not the tip next to the nail) flat on the item: solved, not searched.

Dung 2026-12-12: "tang tiet dien tung ngon ... mat tiep xuc nen la phan tam dau ngon tay (cho van tay), khong phai phan da gan mong tay".
For an item size this finds hand joints, item position in the grasp frame and hand pitch with: pad centres on the item's side, pad normals square to
it, thumb opposite the fingers, nothing else of the hand in the item. The closed command = contact joints + J^T F / kp, so the spring-like hand drives
press square on the pad. The open command = the pads backed off from the item.
  .venv-mujoco\\Scripts\\python.exe twinbelt_pad_grasp.py --out pad_grips.json
"""
import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import twinbelt_plan as TP

import dual_orca_kin as K  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import least_squares, nnls  # noqa: E402

FINGERS = ("index", "middle", "ring", "pinky")
TIP = {"thumb": "thumb_dp", **{f: f"{f}_ip" for f in FINGERS}}
JOINTS = {"thumb": ("mcp", "abd", "pip", "dip"), **{f: ("abd", "mcp", "pip") for f in FINGERS}}
# centre height of the pad on its link (m from the last joint), read off the meshes: thumb 30 mm long, fingers 45, pinky 38
PAD_Z = {"thumb": 0.0195, "index": 0.0325, "middle": 0.0325, "ring": 0.0325, "pinky": 0.0270}
HAND_KP = 2.0              # Nm/rad of the hand drives (both simulators)


def flexion(links, tip):
    """+1 / -1: the x side of the tip link that closes (its last joint's + direction moves the tip that way)."""
    J = {j.find("child").get("link"): j for j in ET.parse(str(K.DUAL_URDF)).getroot().findall("joint")}
    W, q = K.Kin().fk({}), tip
    while J[q].get("type") == "fixed":
        q = J[q].find("parent").get("link")
    ax = W[tip][:3, :3].T @ W[q][:3, :3] @ np.array([float(v) for v in J[q].find("axis").get("xyz").split()])
    return float(np.sign(np.cross(ax, [0.0, 0.0, 1.0])[0]))


def pads():
    """{finger: (pad centre, outward normal) in the tip link frame}, from the right hand's tip meshes: the point on the flexion side (-x) at
    PAD_Z, the normal averaged over 6 mm around it."""
    import trimesh

    out, base = {}, Path(K.DUAL_URDF).parent
    links = {ln.get("name"): ln for ln in ET.parse(str(K.DUAL_URDF)).getroot().findall("link")}
    for side in K.SIDES:
        for f, t in TIP.items():
            c = links[f"{side}_{t}"].find("collision")
            m = c.find("geometry/mesh")
            me = trimesh.load(str(base / m.get("filename")), force="mesh")
            me.apply_scale([float(v) for v in m.get("scale", "1 1 1").split()])
            me.apply_transform(K._T(c.find("origin")))
            C, N, A = me.triangles_center, me.face_normals, me.area_faces
            sg = flexion(links, f"{side}_{t}")                       # which x side is the palm side (the left hand is mirrored)
            k = (np.abs(C[:, 1]) < 0.003) & (np.abs(C[:, 2] - PAD_Z[f]) < 0.002) & (sg * N[:, 0] > 0.5)
            p = C[k][np.argmax(sg * C[k][:, 0])]
            near = (np.linalg.norm(C - p, axis=1) < 0.006) & (sg * N[:, 0] > 0.3)
            n = (N[near] * A[near, None]).sum(0)
            n[1] = 0.0
            out[side, f] = (p, n / np.linalg.norm(n))
    return out


class Hand:
    def __init__(self, side="right"):
        self.side, self.kin, self.pad = side, K.Kin(), pads()
        self.lim = {n: self.kin.limits[f"{side}_{n}"] for f in JOINTS for n in [f"{f}_{j}" for j in JOINTS[f]]}
        rng = np.random.default_rng(0)
        pl = TP.Planner(self.kin, 1.1, [])
        self.pts = {n: v[rng.choice(len(v), min(len(v), 160), replace=False)] for n, v in pl.mesh[side].items()
                    if any(t in n for t in ("palm", "thumb", *FINGERS, "tower"))}

    def frames(self, h):
        """link poses in the grasp frame for hand joints h {name: rad}."""
        W = self.kin.fk({f"{self.side}_{n}": v for n, v in h.items()})
        p, R = self.kin.palm(self.side, {}, W)
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R.T, -R.T @ p
        return {n: T @ M for n, M in W.items() if n.startswith(self.side + "_")}

    def pad_at(self, F, f):
        M = F[f"{self.side}_{TIP[f]}"]
        p, n = self.pad[self.side, f]
        return M[:3, :3] @ p + M[:3, 3], M[:3, :3] @ n


def item_frame(x, psi=0.0):
    """(item axis point, down, across, row) in the grasp frame: row = along the item's grasped faces = grasp z (finger row) turned by psi about
    the vertical, across = horizontal, from thumb to fingers."""
    o, pitch = x[:3], x[3]
    down = np.array([np.sin(pitch), np.cos(pitch), 0.0])
    z = np.array([0.0, 0.0, 1.0])
    row = np.cos(psi) * z + np.sin(psi) * np.cross(down, z)
    ac = np.cross(row, down)
    return o, down, (ac if ac[0] > 0 else -ac), row


def solve(hand, size, height, used=("index", "middle"), round_=True, starts=12, depth=0.036, level=0.010, seed=0, verbose=True):
    """size: (length along the finger row, width between thumb and fingers) or the diameter twice."""
    names = [f"{f}_{j}" for f in ("thumb", *used) for j in JOINTS[f]]
    free = [f for f in FINGERS if f not in used]
    ps = 0 if round_ else 1                                  # boxes: one more unknown at the end, the turn psi between hand and box
    lo = np.r_[[-0.10, 0.0, -0.05, np.radians(5)], [hand.lim[n][0] + 0.03 for n in names]]
    hi = np.r_[[0.08, 0.14, 0.05, np.radians(50)], [hand.lim[n][1] - 0.03 for n in names]]
    L, Wd = size
    nj = 4 + len(names)
    lo, hi = np.r_[lo, [-0.9] * ps], np.r_[hi, [0.9] * ps]
    tucked = {f"{f}_{j}": v for f in free for j, v in (("mcp", -0.25), ("pip", 0.15), ("abd", 0.0))}

    def parts(x):
        h = {**tucked, **dict(zip(names, x[4:nj]))}
        F = hand.frames(h)
        o, dn, ac, row = item_frame(x, x[-1] if ps else 0.0)
        return h, F, o, dn, ac, row

    def res(x):
        h, F, o, dn, ac, row = parts(x)
        r, azi, hs = [], [], []
        for f in ("thumb", *used):
            p, n = hand.pad_at(F, f)
            d = p - o
            z, u, v = d @ dn, d @ ac, d @ row
            sg = -1.0 if f == "thumb" else 1.0
            if round_:
                q = np.hypot(u, v) + 1e-9
                m = (u * ac + v * row) / q
                r += [(q - Wd / 2) / 0.002]
                r += [min(0.0, sg * u / q - 0.45) * 8]                                # fingers on the far half, thumb on the near half
            else:
                m = sg * ac
                r += [(sg * u - Wd / 2) / 0.002, max(0.0, abs(v) - (L / 2 - 0.008)) / 0.002]
            r += list((n + m) * (5.0 if f != "ring" else 3.0))                          # pad normal square into the surface
            hs.append(z)
            azi.append(m)
        r += [(z - hs[0]) / level for z in hs[1:]] + [(np.mean(hs) - depth) / 0.006]      # pads level with each other, `depth` under the top (o = top)
        r += list((azi[0] + np.mean(azi[1:], 0) / (np.linalg.norm(np.mean(azi[1:], 0)) + 1e-9)) * 4)   # thumb opposite the fingers
        if not round_:
            vt = (hand.pad_at(F, "thumb")[0] - o) @ row
            r += [(vt - np.mean([(hand.pad_at(F, f)[0] - o) @ row for f in used])) / 0.006]
        for n, v in hand.pts.items():                                                  # nothing inside the item
            M = F[n]
            d = v @ M[:3, :3].T + M[:3, 3] - o
            z, u, w = d @ dn, d @ ac, d @ row
            side_ = np.hypot(u, w) - Wd / 2 if round_ else np.maximum(np.abs(u) - Wd / 2, np.abs(w) - L / 2)
            dist = np.maximum(side_, -z).min()
            r.append(min(0.0, dist + (0.0015 if any(n.endswith(TIP[f]) for f in ("thumb", *used)) else -0.004)) / 0.002)
        tips = [hand.pad_at(F, f)[0] for f in used]                                      # fingers do not cross
        r += [min(0.0, np.linalg.norm(a - b) - 0.018) / 0.003 for a, b in zip(tips, tips[1:])]
        mid = (lo + hi) / 2
        r += list(0.06 * (x[4:nj] - mid[4:nj]) / (hi[4:nj] - lo[4:nj]))
        return np.array(r)

    rng, best = np.random.default_rng(seed), None
    guess = {"thumb_mcp": 0.0, "thumb_abd": 0.2, "thumb_pip": 0.3, "thumb_dip": 0.3, "mcp": 0.9, "pip": 0.6, "abd": -0.2}
    for i in range(starts):
        x0 = np.r_[[-0.02, 0.055, 0.0, np.radians(22)], [guess.get(n, guess.get(n.split("_")[1], 0.0)) for n in names], [0.0] * ps]
        x0 = np.clip(x0 + (rng.normal(size=len(x0)) * np.r_[[0.02, 0.02, 0.01, 0.2], np.full(len(names) + ps, 0.35)] if i else 0), lo + 1e-3, hi - 1e-3)
        s = least_squares(res, x0, bounds=(lo, hi), max_nfev=60, x_scale=np.r_[[0.02, 0.02, 0.02, 0.3], np.full(len(names) + ps, 0.4)])
        if best is None or s.cost < best.cost:
            best = s
    x = best.x
    h, F, o, dn, ac, row = parts(x)
    rep, P, N, Jn = {}, {}, {}, {}
    for f in ("thumb", *used):
        p, n = hand.pad_at(F, f)
        d = p - o
        u, v = d @ ac, d @ row
        m = (u * ac + v * row) / np.hypot(u, v) if round_ else (-ac if f == "thumb" else ac)
        gap = (np.hypot(u, v) if round_ else abs(u)) - Wd / 2
        rep[f] = (round(float(np.degrees(np.arccos(np.clip(-n @ m, -1, 1)))), 1), round(1000 * float(gap), 1), round(100 * float(d @ dn), 1))
        P[f], N[f] = p, -m
    if verbose:
        print(f"cost {best.cost:.2f} pitch {np.degrees(x[3]):.0f} deg turn {np.degrees(x[-1]) if ps else 0:.0f}; pad angle deg / gap mm / depth cm: {rep}", flush=True)
    # ---- pressing forces: along the surface normals, horizontal sum zero ----
    fs = list(used)
    tot = sum(N[f] for f in fs)
    A = np.array([N[f] for f in ("thumb", *fs)]).T
    w, _ = nnls(np.vstack([A * 10, np.ones((1, len(fs) + 1))]), np.r_[0, 0, 0, 1.0])
    w = w / w[0] if w[0] > 1e-6 else np.r_[1.0, np.full(len(fs), 1 / len(fs))]
    return dict(psi=float(x[-1]) if ps else None, x=x, h=h, names=names, used=fs, P=P, N=N, w=dict(zip(("thumb", *fs), w)), o=o, dn=dn, ac=ac, row=row, rep=rep, cost=float(best.cost), tot=tot)


def commands(hand, g, squeeze=8.0, back=0.020):
    """(open joints, closed command joints): closed = contact + J^T F / kp, open = pads `back` m away from the item."""
    h = g["h"]
    op, cl = dict(h), dict(h)
    for f in ("thumb", *g["used"]):
        js = [f"{f}_{j}" for j in JOINTS[f]]

        def pad(q):
            return hand.pad_at(hand.frames({**h, **dict(zip(js, q))}), f)

        q0 = np.array([h[n] for n in js])
        p0 = pad(q0)[0]
        J = np.array([(pad(q0 + 1e-4 * np.eye(len(js))[i])[0] - p0) / 1e-4 for i in range(len(js))]).T
        dq = J.T @ (g["N"][f] * squeeze * g["w"][f]) / HAND_KP
        for n, q in zip(js, q0 + dq):
            cl[n] = float(np.clip(q, hand.lim[n][0] + 1e-3, hand.lim[n][1] - 1e-3))
        lo, hi = (np.array([hand.lim[n][i] for n in js]) for i in (0, 1))
        want = p0 - g["N"][f] * back - g["dn"] * 0.0
        s = least_squares(lambda q: np.r_[(pad(q)[0] - want) / 0.002, 0.8 * (q - q0)], np.clip(q0, lo + 0.02, hi - 0.02), bounds=(lo + 0.005, hi - 0.005), max_nfev=40)
        for n, q in zip(js, s.x):
            op[n] = float(q)
    return op, cl


def grip(hand, g, **kw):
    op, cl = commands(hand, g, **kw)
    r = lambda d: {k: round(float(v), 3) for k, v in d.items()}  # noqa: E731
    return dict(off=[round(float(v), 4) for v in g["o"] + g["dn"] * 0.035], under=0.035, pitch=round(float(np.degrees(g["x"][3])), 1), open=r(op), closed=r(cl),
                contact=r(g["h"]), **({} if g["psi"] is None else {"psi": round(g["psi"], 3)}))


ITEMS = {  # key: (size (row, across), height, round, fingers used, pad depth under the top)
    "can": ((0.066, 0.066), 0.12, True, ("index", "middle"), 0.034),
    "yakult": ((0.046, 0.046), 0.075, True, ("index", "middle"), 0.028),
    "brown_coffee": ((0.052, 0.052), 0.094, True, ("index", "middle"), 0.032),
    "water_bottle": ((0.0304, 0.0304), 0.194, True, ("index", "middle"), 0.012, 0.003),     # by the cap: below it the neck widens like a cone to 6 cm
    "milk_carton": ((0.052, 0.040), 0.124, False, ("index", "middle"), 0.034),       # thumb and fingers on the 5.2 cm wide faces
    "milk_carton_b": ((0.040, 0.052), 0.124, False, ("index", "middle"), 0.034),     # ... on the 4.0 cm wide faces
    "snack_box": ((0.104, 0.046), 0.15, False, ("index", "middle"), 0.034),
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default=",".join(ITEMS))
    ap.add_argument("--starts", type=int, default=10)
    ap.add_argument("--out", default="pad_grips.json")
    a = ap.parse_args()
    hand, out = Hand(), {}
    for (s, f), (p, n) in hand.pad.items():
        if s == "right":
            print(f"pad {f}: centre {np.round(1000 * p, 1).tolist()} mm, normal {np.round(n, 2).tolist()}")
    for k in a.items.split(","):
        size, height, rnd, used, depth, *lv = ITEMS[k]
        print(k, end=": ", flush=True)
        g = solve(hand, size, height, used, rnd, a.starts, depth, *lv)
        out[k] = grip(hand, g, squeeze=16.0 if k == "water_bottle" else 8.0)    # 0.5 kg on a small cap: 8 N slipped, 28 N pushed it out
        if k == "water_bottle":
            out[k]["under"] = 0.040                                             # 5 mm deeper: best middle of the MuJoCo scan 2026-12-12
        json.dump(out, open(a.out, "w"), indent=1)
    sys.exit()
