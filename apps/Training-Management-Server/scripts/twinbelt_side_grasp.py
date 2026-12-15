"""Side grip of an upright can with the finger PADS: twinbelt_pad_grasp.py's solver for a hand whose palm stands vertical (grasp z along the can).

Finds hand joints and the can's axis in the grasp frame with the pads of the fingers flat on the far side, the thumb's pad flat on the near side,
opposite them and at their mean height, nothing of the hand inside the can. Open hand: fingers straight, thumb out, so the can comes in from the palm side.
  .venv-mujoco\\Scripts\\python.exe twinbelt_side_grasp.py            prints the "side" grip of twinbelt_grips.json
"""
import argparse
import json

import twinbelt_pad_grasp as PG  # sets the embodiment

import numpy as np  # noqa: E402
from scipy.optimize import least_squares  # noqa: E402

JOINTS, TIP = PG.JOINTS, PG.TIP


def solve(hand, r=0.033, up=0.050, down=0.070, used=("index", "middle", "ring"), starts=10, seed=0):
    """up / down: how far the can reaches above / below the grasp point (m)."""
    s = hand.kin._index_up(hand.side)
    names = [f"{f}_{j}" for f in ("thumb", *used) for j in JOINTS[f]]
    tucked = {f"{f}_{j}": v for f in PG.FINGERS if f not in used for j, v in (("mcp", -0.1), ("pip", 0.15), ("abd", 0.0))}
    lo = np.r_[[-0.09, 0.02], [hand.lim[n][0] + 0.03 for n in names]]
    hi = np.r_[[0.07, 0.11], [hand.lim[n][1] - 0.03 for n in names]]

    def parts(x):
        h = {**tucked, **dict(zip(names, x[2:]))}
        return h, hand.frames(h), np.r_[x[:2], 0.0]

    def res(x):
        h, F, o = parts(x)
        out, ms, zs = [], [], []
        for f in ("thumb", *used):
            p, n = hand.pad_at(F, f)
            d = p - o
            q = np.hypot(d[0], d[1]) + 1e-9
            m = np.array([d[0] / q, d[1] / q, 0.0])
            out += [(q - r) / 0.002, *((n + m) * 5.0)]
            ms.append(m)
            zs.append(s * d[2])
        fm = np.mean(ms[1:], 0)
        out += list((ms[0] + fm / (np.linalg.norm(fm) + 1e-9)) * 4)                       # thumb opposite the fingers
        out += [(zs[0] - np.mean(zs[1:])) / 0.006]                                         # ... and at their mean height
        out += [min(0.0, up - 0.012 - z) / 0.002 for z in zs] + [min(0.0, z + down - 0.012) / 0.002 for z in zs]
        for n, v in hand.pts.items():
            M = F[n]
            d = v @ M[:3, :3].T + M[:3, 3] - o
            z = s * d[:, 2]
            dist = np.max(np.stack([np.hypot(d[:, 0], d[:, 1]) - r, z - up, -down - z]), axis=0).min()
            out.append(min(0.0, dist + (0.0015 if any(n.endswith(TIP[f]) for f in ("thumb", *used)) else -0.004)) / 0.002)
        tips = [hand.pad_at(F, f)[0] for f in used]
        out += [min(0.0, np.linalg.norm(a - b) - 0.018) / 0.003 for a, b in zip(tips, tips[1:])]
        mid = (lo + hi) / 2
        out += list(0.06 * (x[2:] - mid[2:]) / (hi[2:] - lo[2:]))
        return np.array(out)

    rng, best = np.random.default_rng(seed), None
    guess = {"thumb_mcp": 0.0, "thumb_abd": 0.2, "thumb_pip": 0.3, "thumb_dip": 0.3, "mcp": 0.9, "pip": 0.6, "abd": -0.1}
    for i in range(starts):
        x0 = np.r_[[-0.02, 0.06], [guess.get(n, guess.get(n.split("_")[1], 0.0)) for n in names]]
        x0 = np.clip(x0 + (rng.normal(size=len(x0)) * np.r_[[0.02, 0.015], np.full(len(names), 0.35)] if i else 0), lo + 1e-3, hi - 1e-3)
        t = least_squares(res, x0, bounds=(lo, hi), max_nfev=60, x_scale=np.r_[[0.02, 0.02], np.full(len(names), 0.4)])
        if best is None or t.cost < best.cost:
            best = t
    h, F, o = parts(best.x)
    N, rep = {}, {}
    for f in ("thumb", *used):
        p, n = hand.pad_at(F, f)
        d = p - o
        q = np.hypot(d[0], d[1])
        m = np.array([d[0] / q, d[1] / q, 0.0])
        N[f] = -m
        rep[f] = (round(float(np.degrees(np.arccos(np.clip(-n @ m, -1, 1)))), 1), round(1000 * float(q - r), 1), round(100 * float(s * d[2]), 1),
                  round(float(np.degrees(np.arctan2(m[1], m[0])))))
    w = np.r_[1.0, np.full(len(used), 1 / len(used))]          # every finger its share: they stand nearly in one line
    print(f"{used}: cost {best.cost:.2f}, axis {np.round(100 * o, 1).tolist()} cm; pad angle deg / gap mm / height cm / round the can deg: {rep}; force share {np.round(w, 2).tolist()}", flush=True)
    return dict(h=h, o=o, used=list(used), N=N, w=dict(zip(("thumb", *used), w)), dn=np.zeros(3), cost=float(best.cost))


def grip(hand, g, squeeze):
    op, cl = PG.commands(hand, g, squeeze=squeeze)
    for f in PG.FINGERS:                      # straight fingers: the can passes in front of them
        op.update({f"{f}_mcp": -0.10, f"{f}_pip": 0.10, f"{f}_abd": g["h"].get(f"{f}_abd", 0.0)})
    rd = lambda d: {k: round(float(v), 3) for k, v in d.items()}  # noqa: E731
    return dict(off=[round(float(v), 4) for v in g["o"]], open=rd(op), closed=rd(cl), contact=rd(g["h"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--squeeze", type=float, default=10.0, help="N on the thumb")
    ap.add_argument("--fingers", default="index,middle,ring")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    hand_ = PG.Hand()
    out = grip(hand_, solve(hand_, used=tuple(a.fingers.split(","))), a.squeeze)
    print(json.dumps(out))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)
