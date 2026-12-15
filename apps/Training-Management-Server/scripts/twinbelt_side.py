"""Side grasp of the cans for the TwinBelt robot (Dung 2026-12-13: "coca pepsi lay kieu ngang va uu tien lay o ria ben ngoai").

The palm stands vertical on the free side of the can at the end of its row, fingers level, index on top. The hand comes down over the aisle
behind the can, slides in, closes; the arm lifts straight up, the waist turns to the front counter, the same way down, the hand opens and slides
back out. Both hands keep their back to the robot's back (world -y) when the waist is turned to its wing: so the free side is the end of the row
with the lowest y.
"""
import dual_orca_kin as K
import numpy as np
from twinbelt_plan import J1_SHARE, JUMP, LIFT, MARGIN, STEP, rot2

LANES = (0.54, 0.48, 0.60)      # m: |x| of the can in the robot frame
HEIGHTS = (0.070, 0.080)              # m: grasp point over the counter
PALM = (180, 160)                     # deg from outward: direction the palm faces in the robot frame (180: the middle of the robot)
BACK, OUT, MID = 0.10, 0.05, 0.08     # m: the open hand starts BACK behind and OUT beside the can, passes MID before it on the V's bisector
UP = 0.22                             # m: ... and came down there from this much higher
POS_TOL, TILT_TOL = 3e-3, 0.08
W = np.array([0.1, 0.4, 0.5, 0.2, 0.6, 0.6, 0.4])
# degrees; arm postures of the grasp from a scan of 2000 random starts, the same values for both arms
SEEDS = [np.radians(s) for s in ([50, 74, -2, -79, 89, -46, -9], [52, 66, 1, -75, 85, -40, -14], [39, 73, 11, -81, 81, -44, -34], [57, 82, -19, -83, 96, -55, -2],
                                 [42, 82, -2, -85, 89, -55, -27])]


def _ik(pl, side, p, q0, ang):
    a, sg = np.radians(ang), 1.0 if side == "right" else -1.0
    return pl.kin.ik_side(side, p, q0=q0, heading=(sg * np.cos(a), np.sin(a)), w_head=0.1, iters=120)


def _line(pl, side, a, b, q, ang):
    """joint poses along the straight line a -> b (one per STEP), starting near q; a string when it stops."""
    out, n = [], max(1, int(np.ceil(np.linalg.norm(b - a) / STEP)))
    for t in np.linspace(0, 1, n + 1)[1:]:
        q2, pe, tl = _ik(pl, side, a + (b - a) * t, q, ang)
        if pe > POS_TOL or tl > TILT_TOL or np.max(np.abs(q2 - q)) > JUMP:
            return f"stops at {100 * t * np.linalg.norm(b - a):.0f} of {100 * np.linalg.norm(b - a):.0f} cm"
        out.append(q2)
        q = q2
    return out


def _way(pl, side, g, q_g, ang):
    """{"slide": grasp .. beside the can, "down": ... .. UP above there, "lift": grasp .. LIFT above it}; a string when one is out of reach."""
    _, R = pl.kin.palm(side, dict(zip(pl.kin.chain(side), q_g)))
    n, f = R[:, 1] * [1, 1, 0], R[:, 0] * [1, 1, 0]
    n, f = n / np.linalg.norm(n), f / np.linalg.norm(f)
    mid = g - MID * (f + n) / np.linalg.norm(f + n)
    pre = g - BACK * f - OUT * n
    s1 = _line(pl, side, g, mid, q_g, ang)
    s2 = s1 if isinstance(s1, str) else _line(pl, side, mid, pre, s1[-1], ang)
    if isinstance(s2, str):
        return "slide " + s2
    slide = [q_g, *s1, *s2]
    down = _line(pl, side, pre, pre + [0, 0, UP], slide[-1], ang)
    if isinstance(down, str):
        return "from above " + down
    lift = _line(pl, side, g, g + [0, 0, LIFT], q_g, ang)
    if isinstance(lift, str):
        return "lift " + lift
    return {"slide": slide, "down": [slide[-1], *down], "lift": [q_g, *lift]}


def plan(pl, side, item, base_z, open_hand, closed_hand, obj_offset, others=(), front_y=(-9.0, 9.0), held=0.0, seeds=None, lanes=LANES, palms=PALM,
         heights=HEIGHTS, first=True):
    """As Planner.plan (world offset coordinates, others = [(xy, radius, z_top)]); base_z = z the can stands on. -> (dict or None, why)"""
    item = np.asarray(item, float)[:2]
    r, th = float(np.linalg.norm(item)), float(np.arctan2(item[1], item[0]))
    sgn = 1.0 if side == "right" else -1.0
    off0, K.GRASP_OBJ_OFFSET = K.GRASP_OBJ_OFFSET, obj_offset
    whys, best = [], None
    try:
        for lane in lanes:
            ahead = np.arctan2(np.sqrt(max(r * r - lane * lane, 1e-9)), sgn * lane)
            yaw = (th - ahead + np.pi) % (2 * np.pi) - np.pi
            if not pl.waist[0] <= yaw <= pl.waist[1]:
                whys.append(f"lane {lane:.2f}: waist {np.degrees(yaw):+.0f} deg")
                continue
            for h in heights:
                for ang in palms:
                    tag = f"lane {lane:.2f} h {100 * h:.0f} palm {ang}"
                    g = np.r_[sgn * lane, np.sqrt(r * r - lane * lane), base_z + h]
                    c = None
                    for s0 in SEEDS if seeds is None else seeds:
                        q, pe, tl = _ik(pl, side, g, s0, ang)
                        if pe > POS_TOL or tl > TILT_TOL:
                            continue
                        ld = pl.load_j1(side, q, held) / pl.tau1
                        lo, li = pl.clearance(side, q, yaw, open_hand, others)
                        if ld > J1_SHARE or lo < 0.003:
                            continue
                        v = float(np.sum(W * np.abs(q))) + 2 * max(ld, 0.6) - 60 * min(li, 0.01)
                        if c is None or v < c[0]:
                            c = (v, q)
                    if c is None:
                        whys.append(f"{tag}: no pose")
                        continue
                    w = _way(pl, side, g, c[1], ang)
                    if isinstance(w, str):
                        whys.append(f"{tag}: {w}")
                        continue
                    load = max(pl.load_j1(side, q_, held) for q_ in w["lift"][::4]) / pl.tau1
                    if load > J1_SHARE + 0.04:
                        whys.append(f"{tag}: joint1 {100 * load:.0f}%")
                        continue
                    cl = [pl.clearance(side, q_, yaw, open_hand, others) for q_ in (*w["slide"][::2], *w["down"][::4])]
                    cl.append(pl.clearance(side, w["lift"][0], yaw, closed_hand, others))
                    low, gap = min(a for a, _ in cl), min(b for _, b in cl)
                    if low < 0.002 or gap < 0.003:
                        whys.append(f"{tag}: {100 * low:.1f} cm to the counter, {100 * gap:.1f} cm to the next item")
                        continue
                    # set-down: same arm poses when the spot fits on the slab, else a new grasp pose at the nearest distance that does
                    ws, why_p = None, ""
                    for rp in dict.fromkeys(float(np.clip(x, *front_y)) for x in (r, r - 0.04, r - 0.08, r - 0.12)):
                        yp = np.pi / 2 - np.arctan2(np.sqrt(max(rp ** 2 - lane * lane, 1e-9)), sgn * lane)
                        gp = np.r_[sgn * lane, np.sqrt(rp ** 2 - lane * lane), g[2] + 0.004]
                        qp, pe, tl = _ik(pl, side, gp, c[1], ang)
                        wp = _way(pl, side, gp, qp, ang) if pe < POS_TOL and tl < TILT_TOL else "no pose"
                        if isinstance(wp, str):
                            why_p = wp
                            continue
                        lp = min(pl.clearance(side, q_, yp, open_hand)[0] for q_ in (*wp["slide"][::2], *wp["down"][::4], *wp["lift"][::5]))
                        if lp < 0.002:
                            why_p = f"{100 * lp:.1f} cm to the counter"
                            continue
                        ws = (rp, float(yp), gp, wp)
                        break
                    if ws is None:
                        whys.append(f"{tag}: set-down {why_p}")
                        continue
                    ready = pl.raise_path(side, open_hand)[-1]
                    via = None
                    for k in (None, 8, 16, 25):
                        pts = [ready, w["down"][-1]] if k is None else [ready, 0.5 * (ready + w["down"][-1]) + np.radians([k, 0, 0, 0, 0, 0, 0]), w["down"][-1]]
                        pp = [*pts[:-1], ws[3]["down"][-1]]
                        if pl.clear_path(side, pts, yaw, open_hand) and pl.clear_path(side, pp, ws[1], open_hand):
                            via = (pts, pp)
                            break
                    if via is None:
                        whys.append(f"{tag}: no clear move from ready")
                        continue
                    q = w["lift"][0]
                    o = dict(kind="side", side=side, lane=lane, yaw=float(yaw), yaw_place=ws[1], way=w, way_place=ws[3], out=via[0], out_place=via[1], g=g,
                             g_place=ws[2], off=obj_offset, palm=ang, height=h, spot=np.array([0.0, ws[0]]), low=float(low), gap=float(gap), load=float(load),
                             twist=float(np.degrees(np.abs(q[[2, 4]]).sum())), q=q)
                    score = min(gap, 0.02) * 100 - 0.01 * o["twist"] - 5 * max(load - 0.8, 0)
                    if best is None or score > best[0]:
                        best = (score, o)
                    if first:
                        break
                if best is not None and first:
                    break
            if best is not None and first:
                break
    finally:
        K.GRASP_OBJ_OFFSET = off0
    if best is None:
        return None, "; ".join(whys)
    o = best[1]
    return o, (f"ok, side grasp {100 * o['height']:.0f} cm up, waist {np.degrees(o['yaw']):+.0f} deg, lane {o['lane']:.2f}, palm {o['palm']}, arm twist {o['twist']:.0f} deg, "
               f"joint1 {100 * o['load']:.0f}%, {100 * o['low']:.1f} cm over the counter, {100 * o['gap']:+.1f} cm to the next item, set down {o['spot'][1]:.2f} m ahead")


def set_down(pl, p, held, hand_open):
    """way_place moved so that the can, not the planned point, comes down on the spot (held: can minus planned point, robot frame, m)."""
    side, g = p["side"], p["g_place"] - np.r_[held, 0.0]
    off0, K.GRASP_OBJ_OFFSET = K.GRASP_OBJ_OFFSET, p["off"]
    try:
        q0 = p["way_place"]["slide"][0]
        q, pe, tl = _ik(pl, side, g, q0, p["palm"])
        w = _way(pl, side, g, q, p["palm"]) if pe < POS_TOL and tl < TILT_TOL and np.max(np.abs(q - q0)) < 0.35 else "out of reach"
    finally:
        K.GRASP_OBJ_OFFSET = off0
    if not isinstance(w, str) and min(pl.clearance(side, q_, p["yaw_place"], hand_open)[0] for q_ in w["slide"][::2]) < 0.0:
        w = "counter"
    if isinstance(w, str):
        print(f"[twin] set-down correction skipped ({w})", flush=True)
        return p["way_place"]
    return w
