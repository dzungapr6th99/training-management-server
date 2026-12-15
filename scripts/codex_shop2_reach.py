"""Counter and staged reach used only by the Codex Shop2 trial."""
import numpy as np
from pxr import Usd, UsdGeom, Vt

WING = 0.30
ORIGINAL_WING = 0.39
REACH_ELBOW_MAX_DEG = -60.0


class ReachBlocked(Exception):
    """A staged reach would intersect the counter."""


def resize_counter(sim):
    inner = sim.BAY_HALF
    outer = inner + WING
    scale = WING / ORIGINAL_WING
    for prim in list(Usd.PrimRange(sim.stage.GetPrimAtPath("/World/shop/BarCounter"))):
        if prim.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(prim)
            matrix = np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)).T
            xyz = np.asarray(mesh.GetPointsAttr().Get())
            world = matrix @ np.column_stack((xyz, np.ones(len(xyz)))).T
            x = world[0]
            x[:] -= np.sign(x) * np.maximum(abs(x) - inner, 0) * (1 - scale)
            local = np.linalg.solve(matrix, world)[:3].T
            mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(local, dtype=np.float32)))
            mesh.GetExtentAttr().Set(UsdGeom.Boundable.ComputeExtentFromPlugins(UsdGeom.Boundable(prim), 0))
        elif prim.GetName() in ("Back", "LeftReturn", "RightReturn") and "Colliders" in str(prim.GetPath()):
            prim.SetActive(False)
    for name in ("wing_r", "wing_l", "back"):
        sim.stage.GetPrimAtPath("/World/col/" + name).SetActive(False)
    for sign, name in ((1, "right"), (-1, "left")):
        sim.box("/World/codex_counter/" + name, (sign * (inner + WING / 2), -0.24, sim.TOP / 2),
                (WING, 1.62, sim.TOP))
    sim.box("/World/codex_counter/back", (0, 0.38, sim.TOP / 2), (2 * inner, 0.38, sim.TOP))
    return outer


def level_reach(sim, side, start, path, stand, hz):
    """Adjust forearm roll and wrist only. Keep the elbow path and both endpoints."""
    from scipy.optimize import least_squares
    from scipy.sparse import lil_matrix

    kin = sim.KIN
    chain = kin.chain(side)
    poses = np.vstack([start, path])
    n = len(poses)
    # Factor FK into a fixed prefix and the last two axis rotations for each step.
    joints = []
    link = side + "_palm"
    while link in kin.parent_joint:
        joint = kin.parent_joint[link]
        link, _, origin, axis = kin.joints[joint]
        joints.append((joint, origin[:3, :3], axis))
    prefix = np.tile(np.eye(3), (n, 1, 1))
    suffix = []

    def rotations(axis, angles):
        x, y, z = axis / np.linalg.norm(axis)
        skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        return np.eye(3) + np.sin(angles)[:, None, None]*skew + (1-np.cos(angles))[:, None, None]*(skew @ skew)

    for joint, origin, axis in reversed(joints):
        if suffix or joint == chain[-2]:
            suffix.append((joint, origin, axis))
        else:
            prefix = prefix @ origin
            if joint in chain:
                prefix = prefix @ rotations(axis, poses[:, chain.index(joint)])
    reference = poses[:, -2:].copy()

    def residual(x):
        angles = np.vstack((reference[0], x.reshape(-1, 2), reference[-1]))
        orientation = prefix
        for joint, origin, axis in suffix:
            orientation = orientation @ origin
            if joint in chain[-2:]:
                orientation = orientation @ rotations(axis, angles[:, chain[-2:].index(joint)])
        up = (orientation @ kin._palm_local[side][:3, :3])[:, 2, 1]
        return np.column_stack((8 * np.maximum(0, up[1:-1] - 0.035),
                                0.09 * (angles[1:-1] - reference[1:-1]),
                                3 * np.diff(angles, n=2, axis=0))).ravel()

    count = n - 2
    pattern = lil_matrix((5 * count, 2 * count))
    for i in range(count):
        pattern[5*i:5*i+5, max(0, 2*i-2):min(2*count, 2*i+4)] = 1
    bounds = np.array([kin.limits[j] for j in chain[-2:]]).T
    fit = least_squares(residual, reference[1:-1].ravel(), bounds=np.tile(bounds, count),
                        jac_sparsity=pattern.tocsr(), max_nfev=60)
    poses[1:-1, -2:] = fit.x.reshape(-1, 2)
    # Slow any adjusted wrist movement to the existing speed limit.
    checked = []
    for a, b in zip(poses, poses[1:]):
        steps = max(1, int(np.ceil(np.max(abs(b-a) / sim.P.V_ARM) * hz)))
        for q in np.linspace(a, b, steps+1)[1:]:
            if sim.counter_hit(side, q, stand):
                raise ReachBlocked(f"{side} wrist lacks counter clearance")
            checked.append(q)
    return checked


def configure(sim, grasp_mode="alternate"):
    outer = resize_counter(sim)
    tucked = sim.COCKED.copy()
    tucked[0] -= np.deg2rad(10)
    tucked[1] = 0.0
    goal = {}
    ready = {side: np.array([sim.HOME[j] for j in sim.KIN.chain(side)]) for side in sim.SIDES}
    sim.S.ready_pose = ready.__getitem__
    sim.K.set_side_hand(True, can=True)
    top_grasp = set(sim.S.TOP_GRASP)
    modes = {}
    original_episode = sim.run_episode

    def run_episode(seed):
        modes["active"] = ("side" if seed % 2 == 0 else "top") if grasp_mode == "alternate" else grasp_mode
        rec, info = original_episode(seed)
        if isinstance(info, dict):
            info["grasp_mode"] = modes["active"]
            info["reach_elbow_max_deg"] = REACH_ELBOW_MAX_DEG
        return rec, info
    for side in sim.SIDES:
        joint = sim.P.KIN.chain(side)[1]
        lower, upper = sim.P.KIN.limits[joint]
        sim.P.KIN.limits[joint] = (lower, min(upper, np.deg2rad(50)))
        elbow = sim.P.KIN.chain(side)[3]
        lower, _ = sim.P.KIN.limits[elbow]
        sim.P.KIN.limits[elbow] = (lower, np.deg2rad(REACH_ELBOW_MAX_DEG))
        # The live placement/retreat solver uses a separate Kin instance.
        sim.KIN.limits[elbow] = sim.P.KIN.limits[elbow]

    def plan_for(item_world, side, rng, all_pos=None):
        # Fixed-camera Shop v2: vertical palm, level fingers, thumb open before contact.
        stand = sim.STAND.copy()
        rel = np.r_[item_world[:2] - stand, sim.TOP]
        key = sim.ITEM_NOW[0]
        top = modes.get("active", "side") == "top"
        sim.S.TOP_GRASP = top_grasp if top else set()
        sim.K.set_side_hand(not top, top=top, can=not top)
        g = sim.S.grasp_center(rel, key)
        offset = sim.S.TOP_OBJ_OFFSET if top else sim.K.GRASP_OBJ_OFFSET
        from scipy.optimize import least_squares
        kin = sim.P.KIN
        chain = kin.chain(side)
        limits = np.array([kin.limits[j] for j in chain]).T
        index_up = kin._index_up(side)
        # Only the six arm axes affect the palm pose.
        transforms = []
        link = side + "_palm"
        while link in kin.parent_joint:
            joint = kin.parent_joint[link]
            link, _, origin, axis = kin.joints[joint]
            transforms.append((origin, axis, chain.index(joint) if joint in chain else None))
        transforms.reverse()

        def pose_at(q):
            m = np.eye(4)
            for origin, axis, i in transforms:
                m = m @ origin
                if i is not None:
                    m[:3, :3] = m[:3, :3] @ sim.K._rot(axis, q[i])
            m = m @ kin._palm_local[side]
            return m[:3, 3] + m[:3, :3] @ offset, m[:3, :3]

        def vertical_axis(axes):
            return -axes[:, 1] if top else index_up * axes[:, 2]

        def solve(target, start):
            def errors(q):
                pt, r = pose_at(q)
                return np.r_[pt - target, 0.18 * (vertical_axis(r) - [0, 0, 1]),
                             0.001 * (q - start)]
            result = least_squares(errors, np.clip(start, *limits), bounds=limits, max_nfev=65)
            pt, axes = pose_at(result.x)
            if np.linalg.norm(pt - target) < 0.0025 and vertical_axis(axes)[2] > np.cos(np.deg2rad(5)):
                return result.x
            return None

        for start in [tucked, *sim.P.SEEDS[:24]]:
            q = solve(g, start)
            if q is None:
                continue
            _, axes = sim.KIN.palm(side, dict(zip(chain, q)))
            finger, normal = axes[:, 0].copy(), axes[:, 1].copy()
            finger[2] = normal[2] = 0
            # Approach along the opening between the thumb and fingers, as in Shop v2.
            approach = finger + normal
            approach /= np.linalg.norm(approach)
            entry = g + [0, 0, 0.09] if top else g - 0.045 * approach
            pre = entry if top else entry + [0, 0, 0.045]
            def segment(start, a, b, duration):
                path = []
                current = start
                for fraction in np.linspace(0, 1, max(4, int(np.ceil(np.linalg.norm(b-a)/0.014))))[1:]:
                    next_q = solve(a + fraction * (b-a), current)
                    if next_q is None or np.max(np.abs(next_q-current)) > 0.55:
                        return None
                    path.extend(sim.P.joint_traj(current, next_q, sim.HZ, min_s=duration * 0.014 / max(0.014, np.linalg.norm(b-a))))
                    current = next_q
                return path
            back = segment(q, g, entry, 0.75)
            if back is not None and not top:
                raise_open = segment(back[-1], entry, pre, 0.5)
                back = back + raise_open if raise_open is not None else None
            if back is None:
                continue
            above = g + [0, 0, 0.09]
            lift = segment(q, g, above, 0.85)
            if lift is None:
                continue
            for tray in sim.tray_candidates(rel, side, rng, stand, all_pos):
                if abs(tray[0] + stand[0]) + sim.TRAY_SZ[0] / 2 > outer:
                    continue
                place = np.r_[tray[:2], g[2] + 0.004]
                over = place + [0, 0, 0.09]
                carry = segment(lift[-1], above, over, 1.1)
                if carry is None:
                    continue
                lower = segment(carry[-1], over, place, 0.85)
                if lower is None:
                    continue
                _, released = sim.KIN.palm(side, dict(zip(chain, lower[-1])))
                retreat_point = place + [0, 0, 0.09] if top else place - 0.06 * released[:, 1] + [0, 0, 0.04]
                retreat = segment(lower[-1], place, retreat_point, 0.8)
                if retreat is None:
                    continue
                ready[side] = back[-1]
                goal[side] = g
                home = np.array([sim.HOME[j] for j in chain])
                try:
                    arm_path(side, home, ready[side], stand, sim.HZ)
                except ReachBlocked:
                    continue
                sim.S.TRAY = tray
                reach = back + lift + carry + lower + retreat
                elbow_deg = np.degrees(np.asarray(reach)[:, 3])
                print(f"[{modes.get('active', 'side')} grasp] {side} palm elevation "
                      f"{np.degrees(np.arcsin(axes[2, 1])):.1f} deg, J4 "
                      f"{elbow_deg.min():.1f} to {elbow_deg.max():.1f} deg", flush=True)
                return (dict(transit=[back[-1]] * round(0.45 * sim.HZ), down=back[-2::-1] + [q], up=lift, carry=carry,
                             lower=lower, retreat=retreat, grasp_point=g, grasp_mode="top" if top else "side"),
                        stand, tray + [stand[0], stand[1], 0])
        return None, None, None

    def arm_path(side, start, end, stand, hz):
        chain = sim.KIN.chain(side)
        # Aim the fingers at the actual target while the upper arm stays tucked.
        choices = []
        for roll in np.linspace(-0.8, 0.8, 9):
            for wrist in np.linspace(-0.6, 0.6, 7):
                pose = tucked.copy()
                pose[4:] += (roll, wrist)
                if any(not sim.KIN.limits[j][0] <= v <= sim.KIN.limits[j][1] for j, v in zip(chain, pose)):
                    continue
                p, axes = sim.KIN.palm(side, dict(zip(chain, pose)))
                direction = goal[side] - p
                opening = axes[:, 0] + axes[:, 1]
                alignment = (opening @ direction / (np.linalg.norm(opening) * np.linalg.norm(direction))
                             - 3.0 * abs(axes[2, 1]) - abs(axes[2, 0]))
                choices.append((alignment, pose))
        aiming = max(choices, key=lambda entry: entry[0])[1]
        raised = aiming.copy()
        raised[0] = ready[side][0]
        middle = [tucked, aiming, raised]
        home = np.array([sim.HOME[j] for j in chain])
        if np.linalg.norm(end - home) < np.linalg.norm(start - home):
            middle.reverse()
        short_route = [pose for pose in middle if pose is not raised]
        for waypoints in (short_route, middle):
            path = []
            current = start
            for waypoint in waypoints + [end]:
                leg = sim._leg(side, current, waypoint, stand, hz)
                if leg is None:
                    break
                path.extend(leg)
                current = waypoint
            else:
                try:
                    return level_reach(sim, side, start, path, stand, hz)
                except ReachBlocked:
                    continue
        raise ReachBlocked(f"{side} arm lacks counter clearance")

    sim.run_episode = run_episode
    sim.plan_for = plan_for
    sim.arm_path = arm_path
    print(f"[codex] wings {WING:.2f} m, bay {2 * sim.BAY_HALF:.2f} m, "
          f"preparation J1/J2 {np.degrees(tucked[:2])} deg", flush=True)
