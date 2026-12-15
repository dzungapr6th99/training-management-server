"""Two open cabinets (no doors) in place of the side counters, and the side grasp out of them (Dung 2026-12-13: "2 ben do la 2 tu dung do,
khong co canh ... do trong tu thi chi co cach cam ngang la toi uu"). SHOP2_SCENE=cabinet150; scene files: build_cabinet_shop.py.

The hand goes straight into the cabinet beside the can at the free (low y) end of the front row, fingers level, slides onto it, closes, lifts it a
little, comes straight back out with it; then up, the waist turns to the front counter and the can is set down as in twinbelt_side.py.
numpy only. World frame: robot at STAND, cabinets at |x| >= bay / 2.
"""
import dual_orca_kin as K
import numpy as np
import twinbelt_side as S
from twinbelt_plan import J1_SHARE, LIFT

SHELVES = (1.10, 1.42)                 # m: tops of the two boards the robot takes items from
BOARDS = (0.14, 0.46, 0.78, 1.10, 1.42, 1.76)   # m: tops of all boards, the last one is the roof
T = 0.02                               # m: board thickness
DEPTH, Y0, Y1 = 0.39, -0.92, 0.10      # m: depth, ends along y (outer faces of the side walls)
ROWS_Y = (-0.62, -0.24)                # m: centres of the two item groups of a shelf
SLOTS = [(sd, z, y) for sd in ("left", "right") for z in SHELVES for y in ROWS_Y]
PITCH_Y, MIN_PITCH_X, EDGE = 0.10, 0.10, 0.012   # m: 2 columns along y, up to 3 rows deep, first row this far behind the front edge
SHIFT_X, SHIFT_Y, YAW_RAND = 0.02, 0.03, np.radians(12)

LANES = (0.54, 0.60, 0.48, 0.66)
PALMS = (150, 165, 135, 180, 120)      # deg, as twinbelt_side.PALM: smaller = fingers turned further outward, squarer into the cabinet
HEIGHTS = (0.070, 0.080)
LIFT_IN = 0.025                        # m: lifted inside the cabinet
CARRY = 0.14                           # m: the can is at least this high over the front counter while the waist turns
R_MAX = 0.88                           # m from the waist axis


def boxes(bay_half):
    """[(name, x0, x1, y0, y1, z0, z1)] of both cabinets, world frame."""
    out = []
    for sd, sg in (("left", -1), ("right", 1)):
        a, b = bay_half, bay_half + DEPTH
        add = lambda n, u0, u1, *r, s=sg, d=sd: out.append((f"{d}_{n}", *sorted((s * u0, s * u1)), *r))  # noqa: E731
        add("wall_rear", a, b, Y0, Y0 + T, 0.0, BOARDS[-1])
        add("wall_front", a, b, Y1 - T, Y1, 0.0, BOARDS[-1])
        add("back", b - 0.012, b, Y0 + T, Y1 - T, 0.0, BOARDS[-1])
        add("plinth", a + 0.03, b - 0.012, Y0 + T, Y1 - T, 0.0, BOARDS[0] - T)
        for i, z in enumerate(BOARDS):
            add(f"board{i}", a, b - 0.012, Y0 + T, Y1 - T, z - T, z)
    return out


def planner_boxes(bay_half, stand, top):
    """world offset coordinates: front counter (solid below its top) + cabinet parts."""
    sx, sy = float(stand[0]), float(stand[1])
    out = [(-bay_half - 0.39 - sx, bay_half + 0.39 - sx, 0.19 - sy, 0.57 - sy, -1.0, top)]
    return out + [(x0 - sx, x1 - sx, y0 - sy, y1 - sy, z0, z1) for _, x0, x1, y0, y1, z0, z1 in boxes(bay_half)]


def layout(rng, types, item_key, bay_half, park):
    """-> (slot -> type, pos, yaw). types: shop2_sim.TYPES; park(n) = parking place of an item that is not in the scene."""
    keys = list(types)
    slot_type = {s: keys[k] for s, k in enumerate(rng.permutation(len(keys)))}
    pos, yaw = np.array([park(n) for n in range(len(item_key))], float), np.zeros(len(item_key))
    for s, key in slot_type.items():
        side, z, yc = SLOTS[s]
        fx, fy = types[key][1]
        turn = 0.0
        if key == "snack_box":
            turn = 0.0                                    # long side into the cabinet (x)
        px = max(MIN_PITCH_X, fx + 0.02)
        deep = min(3, 1 + int((DEPTH - 0.012 - EDGE - SHIFT_X - fx - 0.006) / px))
        dx, dy = rng.uniform(0, SHIFT_X), rng.uniform(-SHIFT_Y, SHIFT_Y)
        for i in range(2 * deep):
            n = item_key.index(key) + i
            x = bay_half + EDGE + fx / 2 + dx + px * (i // 2) + rng.uniform(-0.003, 0.003)
            y = yc + dy + PITCH_Y * (i % 2 - 0.5) + rng.uniform(-0.003, 0.003)
            pos[n] = [x if side == "right" else -x, y, z + 0.001]
            yaw[n] = turn + rng.uniform(-YAW_RAND, YAW_RAND) * (0.4 if fx != fy else 1)
    return slot_type, pos, yaw


def task_text(slot_type, names, key, style="zones"):
    """The request. names: key -> word. style (SHOP2_PROMPT): zones = what each cabinet holds + request + how to grasp (Dung 2026-12-14),
    loc_grasp = the item's cabinet + request + how to grasp, loc = the item's cabinet + request (first 32 episodes of shop2_cabinet_v1)."""
    held = {sd: [k for s, k in slot_type.items() if SLOTS[s][0] == sd] for sd in ("left", "right")}
    ask = f"put the {names[key]} on the front counter"
    grasp = ", grasp it from the side"                # the only grasp out of a cabinet
    if style == "zones":
        return "zones: " + "; ".join(f"{sd} cabinet has {', '.join(names[k] for k in ks)}" for sd, ks in held.items()) + f". {ask}{grasp}"
    side = next(sd for sd, ks in held.items() if key in ks)
    return f"the {names[key]} is in the {side} cabinet. {ask}" + (grasp if style == "loc_grasp" else "")


def slot_types(seed, keys):
    """slot -> type of a seed: the first draw of layout()."""
    return {s: keys[k] for s, k in enumerate(np.random.default_rng(seed).permutation(len(keys)))}


def shelf_of(z):
    return min(SHELVES, key=lambda s: abs(s - z))


def target_of(ids, pos, side):
    """the wanted item of a group: front row, free side of the hand (lowest y)."""
    front = min(abs(pos[n, 0]) for n in ids)
    return min((n for n in ids if abs(pos[n, 0]) < front + 0.04), key=lambda n: pos[n, 1])


def _sweep(pl, side, q, a, b, hand):
    """smallest clearance while the waist turns a -> b with the arm still."""
    n = max(2, int(abs(b - a) / np.radians(8)))
    return min(pl.clearance(side, q, y, hand)[0] for y in np.linspace(a, b, n + 1))


def plan(pl, side, item, shelf_z, top, bay_half, stand, open_hand, closed_hand, obj_offset, others=(), front_y=(-9.0, 9.0), held=0.0):
    """As twinbelt_side.plan: item xy and others in world offset coordinates. -> (dict or None, why)"""
    item = np.asarray(item, float)[:2]
    r, th = float(np.linalg.norm(item)), float(np.arctan2(item[1], item[0]))
    sgn = 1.0 if side == "right" else -1.0
    front_x = bay_half - sgn * float(stand[0])
    whys, off0 = [], K.GRASP_OBJ_OFFSET
    K.GRASP_OBJ_OFFSET = obj_offset
    ready = pl.raise_path(side, open_hand)[-1]
    try:
        for ang in PALMS:
            for lane in LANES:
                if r <= lane:
                    continue
                ahead = np.arctan2(np.sqrt(r * r - lane * lane), sgn * lane)
                yaw = (th - ahead + np.pi) % (2 * np.pi) - np.pi
                into = np.degrees(sgn * yaw) + ang - 90.0          # deg between the fingers and the cabinet's depth direction, 0 = square
                if not pl.waist[0] <= yaw <= pl.waist[1] or abs(into) > 50:
                    continue
                for h in HEIGHTS:
                    tag = f"palm {ang} lane {lane:.2f} h {100 * h:.0f}"
                    o = _one(pl, side, sgn, r, lane, yaw, ang, h, shelf_z, top, front_x, ready, open_hand, closed_hand, obj_offset, others, front_y, held)
                    if isinstance(o, str):
                        whys.append(f"{tag}: {o}")
                        if "no pose" in o or "stops" in o:
                            break
                        continue
                    o["into"] = float(into)
                    return o, (f"ok, cabinet side grasp {100 * h:.0f} cm over the {shelf_z:.2f} m shelf, waist {np.degrees(yaw):+.0f} deg, lane {lane:.2f}, palm {ang}, "
                               f"{into:+.0f} deg to the cabinet's depth, joint1 {100 * o['load']:.0f}%, {100 * o['low']:.1f} cm to the boards, "
                               f"{100 * o['gap']:+.1f} cm to the next item, set down {o['spot'][1]:.2f} m ahead")
    finally:
        K.GRASP_OBJ_OFFSET = off0
    return None, "; ".join(whys) or "out of the waist's range"


def _one(pl, side, sgn, r, lane, yaw, ang, h, shelf_z, top, front_x, ready, open_hand, closed_hand, off, others, front_y, held):
    g = np.r_[sgn * lane, np.sqrt(r * r - lane * lane), shelf_z + h]
    c = None
    for s0 in S.SEEDS:
        q, pe, tl = S._ik(pl, side, g, s0, ang)
        if pe > S.POS_TOL or tl > S.TILT_TOL:
            continue
        ld = pl.load_j1(side, q, held) / pl.tau1
        lo, li = pl.clearance(side, q, yaw, open_hand, others)
        if ld > J1_SHARE or lo < 0.003:
            continue
        v = float(np.sum(S.W * np.abs(q))) + 2 * max(ld, 0.6) - 60 * min(li, 0.01)
        if c is None or v < c[0]:
            c = (v, q, ld)
    if c is None:
        return "no pose"
    q_g, load = c[1], c[2]
    _, R = pl.kin.palm(side, dict(zip(pl.kin.chain(side), q_g)))
    n, f = R[:, 1] * [1, 1, 0], R[:, 0] * [1, 1, 0]
    n, f = n / np.linalg.norm(n), f / np.linalg.norm(f)
    mid, pre = g - S.MID * (f + n) / np.linalg.norm(f + n), g - S.BACK * f - S.OUT * n
    ins = [q_g]
    for a, b in ((g, mid), (mid, pre)):
        s = S._line(pl, side, a, b, ins[-1], ang)
        if isinstance(s, str):
            return "slide " + s
        ins += s
    # straight back until the whole open hand is out of the cabinet
    rot = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])

    def outside(q, hand):
        W = pl.kin.fk({**dict(zip(pl.kin.chain(side), q)), **hand})
        return max(float((sgn * ((v @ W[m][:2, :3].T + W[m][:2, 3]) @ rot.T)[:, 0]).max()) for m, v in pl.mesh[side].items()) < front_x - 0.02

    def back(p0, q0, hand):
        out, d = [], 0.0
        while not outside(out[-1] if out else q0, hand):
            s = S._line(pl, side, p0 - d * f, p0 - (d + 0.02) * f, out[-1] if out else q0, ang)
            if isinstance(s, str) or d > 0.34:
                return f"way out stops at {100 * d:.0f} cm", None
            out, d = out + s, d + 0.02
        return out, p0 - d * f

    s, _ = back(pre, ins[-1], open_hand)
    if isinstance(s, str):
        return s
    ins += s
    up = S._line(pl, side, g, g + [0, 0, LIFT_IN], q_g, ang)
    if isinstance(up, str):
        return "lift " + up
    bk, e = back(g + [0, 0, LIFT_IN], up[-1], closed_hand)
    if isinstance(bk, str):
        return bk
    z_carry = max(e[2], top + h + CARRY)
    ra = S._line(pl, side, e, np.r_[e[:2], z_carry], bk[-1] if bk else up[-1], ang)
    if isinstance(ra, str):
        return "raise " + ra
    cl = [pl.clearance(side, q_, yaw, open_hand, others) for q_ in ins[::2]] + [pl.clearance(side, q_, yaw, closed_hand, others) for q_ in (q_g, *up, *bk[::3], *ra[::4])]
    low, gap = min(a for a, _ in cl), min(b for _, b in cl)
    if low < 0.004 or gap < 0.003:
        return f"{100 * low:.1f} cm to the boards, {100 * gap:.1f} cm to the next item"
    load = max([load] + [pl.load_j1(side, q_, held) / pl.tau1 for q_ in (*up, *bk[::4])])
    if load > J1_SHARE + 0.04:
        return f"joint1 {100 * load:.0f}%"
    carry = ra[-1]
    ws, why = None, ""
    for rp in dict.fromkeys(float(np.clip(x, *front_y)) for x in (r, r - 0.04, r - 0.08, r - 0.12)):
        yp = np.pi / 2 - np.arctan2(np.sqrt(max(rp ** 2 - lane * lane, 1e-9)), sgn * lane)
        gp = np.r_[sgn * lane, np.sqrt(rp ** 2 - lane * lane), top + h + 0.004]
        q0 = q_g if abs(shelf_z - top) < 0.01 else S.SEEDS[0]
        for s0 in (q0, *S.SEEDS):
            qp, pe, tl = S._ik(pl, side, gp, s0, 180)
            if pe < S.POS_TOL and tl < S.TILT_TOL and pl.load_j1(side, qp, held) / pl.tau1 < J1_SHARE + 0.02:
                break
        else:
            why = "no pose"
            continue
        wp = S._way(pl, side, gp, qp, 180)
        if isinstance(wp, str):
            why = wp
            continue
        lp = min(pl.clearance(side, q_, yp, open_hand)[0] for q_ in (*wp["slide"][::2], *wp["down"][::4], *wp["lift"][::5]))
        if lp < 0.002:
            why = f"{100 * lp:.1f} cm to the counter"
            continue
        if not pl.clear_path(side, [carry, wp["lift"][-1]], yp, closed_hand):
            why = "no clear move to over the counter"
            continue
        ws = (rp, float(yp), gp, wp)
        break
    if ws is None:
        return f"set-down {why}"
    if _sweep(pl, side, ready, 0.0, yaw, open_hand) < 0.008 or _sweep(pl, side, carry, yaw, ws[1], closed_hand) < 0.008:
        return "the turning arm meets a cabinet or the counter"
    via = None
    for k in (None, 8, 16, -10):
        bend = lambda a, b: [a, b] if k is None else [a, 0.5 * (a + b) + np.radians([k, 0, 0, 0, 0, 0, 0]), b]  # noqa: E731, B023
        pts, pp = bend(ready, ins[-1]), bend(ready, ws[3]["down"][-1])
        if pl.clear_path(side, pts, yaw, open_hand, margin=0.008) and pl.clear_path(side, pp, ws[1], open_hand):
            via = (pts, pp)
            break
    if via is None:
        return "no clear move from ready"
    return dict(kind="cabinet", side=side, lane=lane, yaw=float(yaw), yaw_place=ws[1], into_path=ins[::-1], up=[q_g, *up], back=[*bk, *ra], way_place=ws[3], out=via[0],
                out_place=via[1], g=g, g_place=ws[2], off=off, palm=180, palm_pick=ang, height=h, shelf=shelf_z, spot=np.array([0.0, ws[0]]), low=float(low), gap=float(gap),
                load=float(load), twist=float(np.degrees(np.abs(q_g[[2, 4]]).sum())), f=f, q=q_g)
