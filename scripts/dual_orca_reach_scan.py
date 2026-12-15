"""Reachable grasp points of the right hand (palm down, fingers forward), for laying out a new tabletop scene.

For each grid point (grasp centre x, y, z) checks what a top-down pick needs: IK to the grasp point, the pre-grasp point
PRE_DZ above and the lift point LIFT_DZ above, within the position / orientation tolerances and the gravity-load limit
that dual_orca_pick_plan.plan_episode uses. numpy only (no Isaac). Writes a JSON grid and prints a per-height map.

    python dual_orca_reach_scan.py --out reach.json [--workers 10]
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

XS = np.round(np.arange(-0.05, 0.451, 0.05), 3)
YS = np.round(np.arange(0.27, 0.541, 0.03), 3)
ZS = np.round(np.arange(0.36, 0.571, 0.03), 3)


def check(point):
    import dual_orca_pick_plan as P

    x, y, z = point
    g = np.array([x, y, z])
    q, pe, re, load = P.ik_right(g, q0=P.ready_pose())
    ok_g = pe <= 3e-3 and re <= 0.08 and load <= P.LOAD_MAX
    if not ok_g:
        return [x, y, z, 0]
    qp, pe, re, lp = P.ik_right(g + [0, 0, P.PRE_DZ], q0=q)
    ok_pre = pe <= 3e-3 and re <= 0.08 and lp <= P.LOAD_MAX
    ql, pe, re, ll = P.ik_right(g + [0, 0, P.LIFT_DZ], q0=q)
    ok_lift = pe <= 5e-3 and re <= 0.1 and ll <= P.LOAD_MAX
    return [x, y, z, 1 + int(ok_pre) + int(ok_lift)]  # 3 = grasp, pre-grasp and lift all reachable


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    pts = [(float(x), float(y), float(z)) for z in ZS for y in YS for x in XS]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(check, pts, chunksize=4))
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump({"xs": XS.tolist(), "ys": YS.tolist(), "zs": ZS.tolist(), "points": res}, f)
    grid = {(r[0], r[1], r[2]): r[3] for r in res}
    for z in ZS:
        print(f"z={z:.2f}  (rows y, cols x {XS[0]:.2f}..{XS[-1]:.2f}; #=pick ok, +=grasp only, .=no)")
        for y in YS:
            row = "".join("#" if grid[(float(x), float(y), float(z))] == 3 else
                          "+" if grid[(float(x), float(y), float(z))] else "." for x in XS)
            print(f"  y={y:.2f} {row}")


if __name__ == "__main__":
    main()
