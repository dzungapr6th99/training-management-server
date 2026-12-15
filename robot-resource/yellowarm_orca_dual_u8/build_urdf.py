"""Compose the sim URDF of the latest dual-arm CAD (U8 motors + AS5047P, ORCA v2 forearm box with 16 STS3215 mounted lengthwise, on J5). Python + numpy.

Inputs : cad_extract.json + meshes/ (from extract_cad.py), vendor ORCA URDFs, the previous dual URDF (joint limits).
Output : YellowArm_Two_ORCA_U8.urdf, embodiment.yaml, provenance.json, meshes/orcahand/...

Kinematics follow the CAD:  dual_base -> link0 (J0 Fixed) -J1..J5-> link5 -fixed-> tower (CAD mesh, ORCA v2 + STS3215) -wrist-> palm.
The CAD Q6 pivot is the ORCA wrist bearing, so the wrist joint is the arm's 6th DOF. Palm and fingers come from the vendor ORCA v2 URDF
(visual meshes only there, used as collision too): joint names/order and link names are those of the v1 URDF (<side>_wrist,
<side>_thumb_mcp/abd/pip/dip, <side>_<finger>_abd/mcp/pip) so the embodiment contract keeps its names. Vendor inertias are in kg*cm^2 about
the link origin, so mass/COM/inertia are recomputed from the meshes with the vendor masses. CAD Q7 has no parts and no joint.
Arm q equals CAD Q in radians for joint1..5.
"""
from pathlib import Path
import copy
import hashlib
import json
import math
import shutil
import struct
import xml.etree.ElementTree as ET

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
HAND = ROOT / "design/orcahand/urdf_usd/orcahand_description"
HAND_VER = "v2"
PREVIOUS = HERE.parent / "YellowArm_Two_ORCA.urdf"
NAME = "YellowArm_Two_ORCA_U8"


def fmt(v):
    return " ".join(f"{x:.12g}" for x in v)


def rpy(m):
    p = math.asin(max(-1.0, min(1.0, -m[2][0])))
    if abs(math.cos(p)) > 1e-8:
        return math.atan2(m[2][1], m[2][2]), p, math.atan2(m[1][0], m[0][0])
    return 0.0, p, math.atan2(-m[0][1], m[1][1])


def origin(parent, m):
    r = rpy(m)
    r = [0.0 if abs(x) < 1e-12 else x for x in r]
    xyz = [0.0 if abs(m[i][3]) < 1e-12 else m[i][3] for i in range(3)]
    return ET.SubElement(parent, "origin", xyz=fmt(xyz), rpy=fmt(r))


def clean(v, eps=1e-9):
    return [0.0 if abs(x) < eps else x for x in v]


def color(e, name, rgba):
    mat = ET.SubElement(e, "material", name=name)
    ET.SubElement(mat, "color", rgba=rgba)


def box(link, name, size, xyz):
    for tag in ("visual", "collision"):
        e = ET.SubElement(link, tag, name=name)
        ET.SubElement(e, "origin", xyz=xyz, rpy="0 0 0")
        ET.SubElement(ET.SubElement(e, "geometry"), "box", size=size)
        if tag == "visual":
            color(e, "stand_grey", "0.48 0.57 0.65 1")


SHOULDER_DZ = 0.45   # arms lifted: shoulder (J1 axis) from z = 0.95 m (CAD) to 1.40 m
SHELF_TOP = 1.476   # top of the camera shelf (top of the shoulder adapters)
# Head camera moved forward and tilted down (2026-11-25, training side): on the shelf the lens sat 3.5 cm above and 3.25 cm
# behind the shelf's front edge (y 0.095), which hid every view steeper than ~47 deg, and the counter (top 0.96 m, items at
# y ~0.48) is 48-58 deg below the lens. 4 cm forward puts the lens ahead of the edge; 52 deg down centres the item row in
# the Astra Pro's 49.5 deg vertical field of view (covers 27-76 deg below horizontal). The tilt pivots about the lens.
CAM_FWD = 0.040      # m along +Y (robot front)
CAM_PITCH = math.radians(52.0)  # down
STAND_BOXES = [   # name, size (m), centre xyz (m), rgba, collision.  Stand of design/yellowarm_orca_dual/stand, floor z = 0, front = +Y (ORCA thumbs +Y, right arm at +X; user confirmed 2026-11-24); column raised so the head is at 1.5 m
    ("stand_base_front", (0.400, 0.030, 0.030), (0, -0.185, 0.045), "0.78 0.80 0.84 1", True),
    ("stand_base_back", (0.400, 0.030, 0.030), (0, 0.185, 0.045), "0.78 0.80 0.84 1", True),
    ("stand_base_left", (0.030, 0.340, 0.030), (-0.185, 0, 0.045), "0.78 0.80 0.84 1", True),
    ("stand_base_right", (0.030, 0.340, 0.030), (0.185, 0, 0.045), "0.78 0.80 0.84 1", True),
    ("stand_ballast", (0.400, 0.400, 0.020), (0, 0, 0.070), "0.42 0.44 0.47 1", True),
    ("stand_base_plate", (0.160, 0.160, 0.010), (0, 0, 0.085), "0.78 0.80 0.84 1", True),
    ("stand_column", (0.060, 0.060, 1.374), (0, 0, 0.777), "0.78 0.80 0.84 1", True),
    ("stand_adapter_right", (0.005, 0.160, 0.236), (0.0325, 0, 0.908 + SHOULDER_DZ), "0.78 0.80 0.84 1", True),
    ("stand_adapter_left", (0.005, 0.160, 0.236), (-0.0325, 0, 0.908 + SHOULDER_DZ), "0.78 0.80 0.84 1", True),
    ("stand_cap", (0.080, 0.080, 0.006), (0, 0, SHELF_TOP - 0.009), "0.78 0.80 0.84 1", True),
    ("stand_camera_shelf", (0.180, 0.135, 0.006), (0, 0.0275, SHELF_TOP - 0.003), "0.78 0.80 0.84 1", True),
]


def stand(base, robot):
    for name, size, xyz, rgba, coll in STAND_BOXES:
        for tag in (("visual", "collision") if coll else ("visual",)):
            e = ET.SubElement(base, tag, name=name)
            ET.SubElement(e, "origin", xyz=fmt(xyz), rpy="0 0 0")
            ET.SubElement(ET.SubElement(e, "geometry"), "box", size=fmt(size))
            if tag == "visual":
                color(e, name, rgba)
    # head camera frame: ROS body convention (x forward = robot front = world +Y, z up), at the middle lens
    cam = ET.SubElement(robot, "link", name="head_camera_link")
    j = ET.SubElement(robot, "joint", name="head_camera_mount", type="fixed")
    # head_camera_link = middle lens (user-confirmed camera hole) of design/Sensors/Astra/astra.stl; x forward = world +Y (robot front: ORCA thumbs point +Y, right arm at +X), z up.
    # STL axes (mm): lens face = +Z (front plane z = -7.47), +X = camera left (3 lenses at x = -58.2, -11.3, +15.3, y = -42.2),
    # +Y = camera up (body y -57.2..-27.2, foot below it y -77.2..-57.2, foot x -51.4..8.6, z -72.6..-12.3).
    # p_link = (p_z, p_x, p_y) + T  (rpy pi/2 0 pi/2) puts the middle lens at the link origin.
    LENS = (-11.3e-3, -42.2e-3, -7.47e-3)               # STL x, y, z
    FOOT = (-21.4e-3, -42.45e-3, -77.19e-3)             # STL foot centre x, centre z, bottom y
    T = (-LENS[2], -LENS[0], -LENS[1])
    SHELF_Y = 0.0275                                    # shelf centre y; foot centre placed there
    jx = (FOOT[0] + T[1])          # robot front = +Y: the whole camera assembly is the -Y version turned 180 deg about the column axis
    jy = SHELF_Y - (FOOT[1] + T[0])
    jz = SHELF_TOP - (FOOT[2] + T[2])
    jy += CAM_FWD
    ET.SubElement(j, "origin", xyz=fmt([jx, jy, jz]), rpy=fmt([0.0, CAM_PITCH, math.pi / 2]))
    ET.SubElement(j, "parent", link="dual_base")
    ET.SubElement(j, "child", link="head_camera_link")
    # The camera mesh is a visual of dual_base (not of head_camera_link): the importer bakes a visual offset into the link frame and a
    # dynamic body with that offset made the camera fall/flip. head_camera_link stays an empty frame at the lens.
    # World pose of the mesh = J + Rz(-90) T, rotation Rz(-90) * Rx(90)Rz(90)... = Rx(90)
    # Tilt: the mesh turns with the lens about the world X axis (nose down): offset (dx, dy, dz) from the lens becomes
    # (dx, dy cos p + dz sin p, -dy sin p + dz cos p), and the mesh roll grows by p.
    dx, dy, dz = -T[1], T[0], T[2]
    c, s = math.cos(CAM_PITCH), math.sin(CAM_PITCH)
    vis = ET.SubElement(base, "visual", name="astra_camera")
    ET.SubElement(vis, "origin", xyz=fmt([jx + dx, jy + dy * c + dz * s, jz - dy * s + dz * c]),
                  rpy=fmt([math.pi / 2 + CAM_PITCH, 0.0, math.pi]))
    ET.SubElement(ET.SubElement(vis, "geometry"), "mesh", filename="meshes/astra_camera.stl", scale="0.001 0.001 0.001")
    color(vis, "astra_black", "0.06 0.06 0.07 1")


def arm_link(robot, side, i, data):
    link = ET.SubElement(robot, "link", name=f"{side}_yellowarm_link{i}")
    ine = data["inertial"]
    I = ine["inertia_kgm2"]
    # Symmetrise and keep the tensor strictly positive for PhysX.
    floor = 1e-7
    inertial = ET.SubElement(link, "inertial")
    ET.SubElement(inertial, "origin", xyz=fmt(clean(ine["com_m"])), rpy="0 0 0")
    ET.SubElement(inertial, "mass", value=f"{ine['mass_kg']:.6g}")
    ET.SubElement(inertial, "inertia", ixx=f"{max(I[0][0], floor):.6g}", iyy=f"{max(I[1][1], floor):.6g}",
                  izz=f"{max(I[2][2], floor):.6g}", ixy=f"{(I[0][1] + I[1][0]) / 2:.6g}",
                  ixz=f"{(I[0][2] + I[2][0]) / 2:.6g}", iyz=f"{(I[1][2] + I[2][1]) / 2:.6g}")
    for tag, key in (("visual", "visual"), ("collision", "collision")):
        e = ET.SubElement(link, tag, name=f"cad_{key}")
        ET.SubElement(e, "origin", xyz="0 0 0", rpy="0 0 0")
        ET.SubElement(ET.SubElement(e, "geometry"), "mesh", filename="meshes/" + data[key]["file"])
        if tag == "visual":
            color(e, f"{side}_yellowarm_cad", "0.80 0.82 0.85 1")
    return link


# ---------------------------------------------------------------- hand: vendor ORCA v2 URDF, re-wired to the v1 joint/link names
EXT_M = np.array([[1, 0, 0, 0.00975], [0, 0, -1, 0.0], [0, 1, 0, 0.1247], [0, 0, 0, 1.0]])   # v2 STEP frame -> link5 frame (right, J6 at z 0.217)
BASE_J6_Z = 0.217    # J5 -> wrist distance of the unlengthened ORCA tower; a longer CAD forearm box moves the whole hand with J6
MIRROR = np.diag([-1.0, 1.0, 1.0, 1.0])


def tf(xyz, rpy_):
    r, p, y = rpy_
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    m = np.eye(4)
    m[:3, :3] = [[cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr], [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr], [-sp, cp*sr, cp*cr]]
    m[:3, 3] = xyz
    return m


def origin_of(e):
    o = e.find("origin")
    g = lambda k: [float(v) for v in (o.get(k, "0 0 0") if o is not None else "0 0 0").split()]
    return tf(g("xyz"), g("rpy"))


def stl_tris(path, scale):
    d = path.read_bytes()
    if d[:5] == b"solid" and b"facet" in d[:600]:
        v = np.array([[float(x) for x in l.split()[1:4]] for l in d.decode(errors="ignore").splitlines() if l.strip().startswith("vertex")])
        return v.reshape(-1, 3, 3) * scale
    n = struct.unpack_from("<I", d, 80)[0]
    a = np.frombuffer(d, dtype=np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]), count=n, offset=84)
    return a["v"].reshape(-1, 3, 3).astype(float) * scale


def mass_props(tris, mass):
    """COM and inertia tensor about the COM (uniform density scaled to `mass`) of a closed triangle mesh, link frame, SI."""
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    v6 = np.einsum("ij,ij->i", a, np.cross(b, c))                  # 6 * signed tetra volume
    vol = v6.sum() / 6.0
    if vol < 0:
        v6, vol = -v6, -vol
    com = ((a + b + c) * v6[:, None]).sum(0) / (24.0 * vol)
    pts = np.stack([a, b, c], 1)

    def cov(i, j):                                                  # integral of x_i x_j dV over the tetra fan (origin, a, b, c)
        s = (pts[:, :, i] * pts[:, :, j]).sum(1) + pts[:, :, i].sum(1) * pts[:, :, j].sum(1)
        return (v6 * s).sum() / 120.0
    C = np.array([[cov(i, j) for j in range(3)] for i in range(3)])
    rho = mass / vol
    Ct = C - vol * np.outer(com, com)
    I = rho * (np.trace(Ct) * np.eye(3) - Ct)
    return com, I


def read_vendor(side):
    f = HAND / f"{HAND_VER}/models/urdf/orcahand_{side}.urdf"
    root = ET.parse(f).getroot()
    links = {l.get("name"): l for l in root.findall("link")}
    joints = {j.get("name"): j for j in root.findall("joint")}
    kids = {}
    for j in joints.values():
        kids.setdefault(j.find("parent").get("link"), []).append(j)
    return f, root, links, joints, kids


def tower_link(robot, side, data):
    link = ET.SubElement(robot, "link", name=f"{side}_tower")
    ine = data["inertial"]
    I = ine["inertia_kgm2"]
    floor = 1e-7
    inertial = ET.SubElement(link, "inertial")
    ET.SubElement(inertial, "origin", xyz=fmt(clean(ine["com_m"])), rpy="0 0 0")
    ET.SubElement(inertial, "mass", value=f"{ine['mass_kg']:.6g}")
    ET.SubElement(inertial, "inertia", ixx=f"{max(I[0][0], floor):.6g}", iyy=f"{max(I[1][1], floor):.6g}",
                  izz=f"{max(I[2][2], floor):.6g}", ixy=f"{(I[0][1] + I[1][0]) / 2:.6g}",
                  ixz=f"{(I[0][2] + I[2][0]) / 2:.6g}", iyz=f"{(I[1][2] + I[2][1]) / 2:.6g}")
    for tag in ("visual", "collision"):
        e = ET.SubElement(link, tag, name=f"cad_{tag}_tower")
        ET.SubElement(e, "origin", xyz="0 0 0", rpy="0 0 0")
        ET.SubElement(ET.SubElement(e, "geometry"), "mesh", filename="meshes/" + data[tag]["file"])
        if tag == "visual":
            color(e, f"{side}_orca_tower_cad", "0.86 0.86 0.88 1")
    return link


def virtual_link(robot, name):
    link = ET.SubElement(robot, "link", name=name)
    i = ET.SubElement(link, "inertial")
    ET.SubElement(i, "origin", xyz="0 0 0", rpy="0 0 0")
    ET.SubElement(i, "mass", value="0.001")
    ET.SubElement(i, "inertia", ixx="1e-09", iyy="1e-09", izz="1e-09", ixy="0", ixz="0", iyz="0")
    return link


def attach_hand_v2(robot, side, arm, report):
    """Tower (CAD) + wrist + palm + fingers (vendor v2) under <side>_yellowarm_link5. Returns (hand joint names, vendor file, mount info)."""
    f, vroot, vlinks, vjoints, vkids = read_vendor(side)
    child_links = {j.find("child").get("link") for j in vjoints.values()}
    forearm = next(n for n in vlinks if n not in child_links)
    fixed = vkids[forearm][0]
    toptower = fixed.find("child").get("link")
    wr = next(j for j in vkids[toptower] if j.get("type") == "revolute")
    palm_v = wr.find("child").get("link")
    # vendor forearm -> link5 (right: Rx(+90) + shift; the left tower of the CAD is the X mirror, so is its vendor frame)
    j6 = np.array(arm["joints"][5]["origin"])
    ext = EXT_M.copy()
    ext[2, 3] += j6[2, 3] - BASE_J6_Z                            # lengthened forearm
    f2l = ext if side == "right" else MIRROR @ ext @ MIRROR
    w_old = f2l @ origin_of(fixed) @ origin_of(wr)              # palm frame at q = 0 in link5
    assert np.allclose(j6[:3, :3], np.eye(3), atol=1e-9), "CAD J6 frame is not axis-aligned"
    d = w_old[:3, 3] - j6[:3, 3]
    assert abs(d[1]) < 2e-5 and abs(d[2]) < 2e-5 and abs(d[0]) < 5e-4, (side, d)   # hinge along X: an X offset does not change the motion
    axis_v = np.array([float(v) for v in wr.find("axis").get("xyz").split()])
    a5 = w_old[:3, :3] @ axis_v
    assert abs(abs(a5[0]) - 1) < 1e-6, a5
    sign = 1 if a5[0] > 0 else -1
    lim = wr.find("limit")
    tower_link(robot, side, arm["tower"])
    j = ET.SubElement(robot, "joint", name=f"{side}_yellowarm_orca_mount", type="fixed")
    ET.SubElement(j, "origin", xyz="0 0 0", rpy="0 0 0")
    ET.SubElement(j, "parent", link=f"{side}_yellowarm_link5")
    ET.SubElement(j, "child", link=f"{side}_tower")
    # wrist: joint frame = CAD J6 frame, fixed offset to the vendor palm frame
    j = ET.SubElement(robot, "joint", name=f"{side}_wrist", type="revolute")
    origin(j, j6.tolist())
    ET.SubElement(j, "parent", link=f"{side}_tower")
    ET.SubElement(j, "child", link=f"{side}_wrist_jointbody")
    ET.SubElement(j, "axis", xyz=fmt([float(round(a5[0])), 0.0, 0.0]))
    ET.SubElement(j, "limit", lower=lim.get("lower"), upper=lim.get("upper"), effort="100", velocity="100")
    virtual_link(robot, f"{side}_wrist_jointbody")
    off = np.linalg.inv(j6) @ w_old
    j = ET.SubElement(robot, "joint", name=f"{side}_wrist_offset", type="fixed")
    origin(j, off.tolist())
    ET.SubElement(j, "parent", link=f"{side}_wrist_jointbody")
    ET.SubElement(j, "child", link=f"{side}_palm")
    # fingers: identified by the AP link prefix; of the two M-AP the one closer to the pinky is the ring finger
    first = vkids[palm_v]

    def by_prefix(pre):
        return [x for x in first if x.find("child").get("link").startswith(pre)]
    pinky = by_prefix("P-AP")[0]
    mids = by_prefix("M-AP")
    px = np.array([float(v) for v in pinky.find("origin").get("xyz").split()])
    mids.sort(key=lambda x: np.linalg.norm(np.array([float(v) for v in x.find("origin").get("xyz").split()]) - px))
    roles = {"thumb": by_prefix("T-TP")[0], "index": by_prefix("I-AP")[0], "middle": mids[1], "ring": mids[0], "pinky": pinky}
    plan = {"thumb": [("mcp", "mp"), ("abd", "pp"), ("pip", "ip"), ("dip", "dp")]}
    for fn in ("index", "middle", "ring", "pinky"):
        plan[fn] = [("abd", "mp"), ("mcp", "pp"), ("pip", "ip")]
    real = {palm_v: f"{side}_palm"}
    tips = {}
    pending = []                                              # (vendor joint, joint name, real link name)
    for fn in ("thumb", "index", "middle", "ring", "pinky"):
        jv = roles[fn]
        for k, (role, lk) in enumerate(plan[fn]):
            pending.append((jv, f"{side}_{fn}_{role}", f"{side}_{fn}_{lk}"))
            real[jv.find("child").get("link")] = f"{side}_{fn}_{lk}"
            nxt = vkids.get(jv.find("child").get("link"), [])
            if k == len(plan[fn]) - 1:
                assert not nxt, (fn, nxt)
                tips[fn] = jv.find("child").get("link")
                break
            jv = nxt[0]
    hand_names = [f"{side}_wrist"]
    for jv, jname, lname in pending:
        parent_real = real[jv.find("parent").get("link")]
        j = ET.SubElement(robot, "joint", name=jname, type="revolute")
        j.append(copy.deepcopy(jv.find("origin")))
        ET.SubElement(j, "parent", link=parent_real)
        ET.SubElement(j, "child", link=f"{jname}_jointbody")
        j.append(copy.deepcopy(jv.find("axis")))
        l2 = jv.find("limit")
        ET.SubElement(j, "limit", lower=l2.get("lower"), upper=l2.get("upper"), effort="100", velocity="100")
        virtual_link(robot, f"{jname}_jointbody")
        j = ET.SubElement(robot, "joint", name=f"{jname}_offset", type="fixed")
        ET.SubElement(j, "origin", xyz="0 0 0", rpy="0 0 0")
        ET.SubElement(j, "parent", link=f"{jname}_jointbody")
        ET.SubElement(j, "child", link=lname)
        hand_names.append(jname)
    # real links: vendor mass, COM and inertia from the mesh, visual + collision = the vendor mesh
    for vname, lname in real.items():
        vl = vlinks[vname]
        link = ET.SubElement(robot, "link", name=lname)
        mass = float(vl.find("inertial/mass").get("value"))
        vis = vl.find("visual")
        mesh = vis.find("geometry/mesh")
        uri = mesh.get("filename")
        scale = float(mesh.get("scale", "1 1 1").split()[0])
        rel = uri[len("package://orcahand_description/"):]
        om = origin_of(vis)
        tris = stl_tris(HAND / rel, scale)
        tr = tris.reshape(-1, 3) @ om[:3, :3].T + om[:3, 3]
        com, I = mass_props(tr.reshape(-1, 3, 3), mass)
        ine = ET.SubElement(link, "inertial")
        ET.SubElement(ine, "origin", xyz=fmt(clean(com.tolist())), rpy="0 0 0")
        ET.SubElement(ine, "mass", value=f"{mass:.6g}")
        ET.SubElement(ine, "inertia", ixx=f"{I[0,0]:.6g}", iyy=f"{I[1,1]:.6g}", izz=f"{I[2,2]:.6g}",
                      ixy=f"{I[0,1]:.6g}", ixz=f"{I[0,2]:.6g}", iyz=f"{I[1,2]:.6g}")
        for tag in ("visual", "collision"):
            e = ET.SubElement(link, tag, name=f"{lname}_{tag}")
            e.append(copy.deepcopy(vis.find("origin")))
            g = ET.SubElement(e, "geometry")
            m = ET.SubElement(g, "mesh", filename=uri)
            if mesh.get("scale"):
                m.set("scale", mesh.get("scale"))
            if tag == "visual":
                color(e, f"{side}_orca_white", "0.96 0.96 0.94 1")
        report.setdefault(side, {})[lname] = dict(mass_kg=mass, com_m=[round(float(v), 6) for v in com],
                                                  eig_inertia_kgm2=[float(f"{v:.4g}") for v in np.linalg.eigvalsh(I)])
        # fingertip frame: centroid of the distal 1.5 mm of the last finger link (link z is the finger axis)
        for fn, vt in tips.items():
            if vt == vname and fn != "thumb":
                zmax = tr[:, 2].max()
                sel = tr[tr[:, 2] > zmax - 0.0015]
                pos = fmt([sel[:, 0].mean(), sel[:, 1].mean(), zmax])
                lk = ET.SubElement(robot, "link", name=f"{side}_{fn}_fingertip")
                ti = ET.SubElement(lk, "inertial")
                ET.SubElement(ti, "origin", xyz="0 0 0", rpy="0 0 0")
                ET.SubElement(ti, "mass", value="0.0")
                ET.SubElement(ti, "inertia", ixx="0.0", iyy="0.0", izz="0.0", ixy="0", ixz="0", iyz="0")
                jt = ET.SubElement(robot, "joint", name=f"{side}_{fn}_ip2{side}_{fn}_fingertip_fixed_offset", type="fixed")
                ET.SubElement(jt, "origin", xyz=pos, rpy="0 0 0")
                ET.SubElement(jt, "parent", link=lname)
                ET.SubElement(jt, "child", link=f"{side}_{fn}_fingertip")
    mount = dict(wrist_pivot_in_link5_m=j6[:3, 3].tolist(), vendor_pivot_minus_cad_pivot_m=d.tolist(),
                 wrist_axis_in_link5=[float(round(a5[0])), 0.0, 0.0], wrist_sign_vs_cad_q6=sign,
                 wrist_limit_rad=[float(lim.get("lower")), float(lim.get("upper"))])
    return hand_names, f, mount


def previous_limits():
    prev = ET.parse(PREVIOUS).getroot()
    out = {}
    for j in prev.findall("joint"):
        lim = j.find("limit")
        if lim is not None and "yellowarm_joint" in j.get("name"):
            o = j.find("origin")
            out[j.get("name")] = dict(limit=dict(lim.attrib), xyz=[float(x) for x in o.get("xyz").split()],
                                      axis=[float(x) for x in j.find("axis").get("xyz").split()])
    return out


def main():
    cad = json.loads((HERE / "cad_extract.json").read_text(encoding="utf-8"))
    limits = previous_limits()
    robot = ET.Element("robot", name="yellowarm_two_orca_u8_as5047p")
    base = ET.SubElement(robot, "link", name="dual_base")
    stand(base, robot)
    groups, mounts, mesh_log = {}, {}, {}
    hand_files = []
    hand_report = {}
    for side in ("left", "right"):
        arm = cad["arms"][side]
        for i in range(6):
            arm_link(robot, side, i, arm["links"][str(i)])
        j = ET.SubElement(robot, "joint", name=f"{side}_shoulder_mount", type="fixed")
        root = [list(r) for r in arm["root"]]
        root[2][3] += SHOULDER_DZ
        origin(j, root)
        ET.SubElement(j, "parent", link="dual_base")
        ET.SubElement(j, "child", link=f"{side}_yellowarm_link0")
        names = []
        for joint in arm["joints"][:5]:
            i = joint["index"]
            name = f"{side}_yellowarm_joint{i}"
            prev = limits[name]
            # The arm frames are unchanged from the previous CAD reference: same origin and axis, same Q convention.
            assert max(abs(prev["xyz"][k] - joint["origin"][k][3]) for k in range(3)) < 1e-9, name
            assert max(abs(prev["axis"][k] - joint["axis"][k]) for k in range(3)) < 1e-9, name
            j = ET.SubElement(robot, "joint", name=name, type="revolute")
            origin(j, joint["origin"])
            ET.SubElement(j, "parent", link=f"{side}_yellowarm_link{i-1}")
            ET.SubElement(j, "child", link=f"{side}_yellowarm_link{i}")
            ET.SubElement(j, "axis", xyz=fmt(clean(joint["axis"])))
            lim = dict(prev["limit"])
            jl = json.loads((HERE / "joint_limits_u8.json").read_text(encoding="utf-8"))["joints"][str(i)]
            lim["effort"], lim["velocity"] = str(jl["effort"]), str(jl["velocity"])
            ET.SubElement(j, "limit", **lim)
            names.append(name)
        hand_names, hand_file, mounts[side] = attach_hand_v2(robot, side, arm, hand_report)
        hand_files.append(hand_file)
        groups[f"{side}_arm"] = names
        groups[f"{side}_hand"] = hand_names
    # Copy vendor ORCA meshes next to the URDF (relative paths, no package:// lookup in Isaac).
    for mesh in robot.iter("mesh"):
        uri = mesh.get("filename")
        if not uri.startswith("package://"):
            continue
        package, rel = uri[len("package://"):].split("/", 1)
        assert package == "orcahand_description", uri
        src = HAND / rel
        dst = HERE / "meshes/orcahand" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            shutil.copy2(src, dst)
        mesh.set("filename", dst.relative_to(HERE).as_posix())
        mesh_log[dst.relative_to(HERE).as_posix()] = rel
    ET.indent(robot, space="  ")
    urdf = HERE / f"{NAME}.urdf"
    ET.ElementTree(robot).write(urdf, encoding="utf-8", xml_declaration=True)
    arm_mass = {s: sum(cad["arms"][s]["links"][str(i)]["inertial"]["mass_kg"] for i in range(6)) for s in ("left", "right")}
    spec = dict(id="yellowarm_two_orca_u8_as5047p", version=2, urdf=urdf.name, usd="usd/YellowArm_Two_ORCA_U8_sim.usda",
                joint_groups=groups, action_spaces=dict(joint_full=dict(groups=list(groups))), control_hz=25,
                limits=dict(from_urdf=True, vel_scale=1.0),
                angle_convention="joint1..5 = CAD Q1..Q5 (rad); wrist = vendor ORCA v2 sign (wrist_sign_vs_cad_q6 in provenance.json mounts); CAD Q7 unused",
                arm_dof_per_side=5, replaces="yellowarm_two_orca_u8_as5047p STS3215Stretch tower; now forearm box STS3215VertCompact, wrist at the CAD J6")
    (HERE / "embodiment.yaml").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    prov = dict(cad=cad["source"], cad_sha256=cad["source_sha256"],
                cad_extract_sha256=hashlib.sha256((HERE / "cad_extract.json").read_bytes()).hexdigest(),
                arm_geometry="CAD tessellation per CAD joint group (visual 0.5 mm, collision 3 mm), link frame = CAD frame",
                arm_inertia="CAD solid volumes x assumed densities; motors 0.287 kg each (U8 Pro unconfirmed)",
                densities_kg_m3=cad["densities_kg_m3"], arm_mass_kg_without_hand=arm_mass,
                joint_limits_effort_velocity="computed from CAD transmission + U8 II Pro 31 A peak + 24 V bus (compute_joint_limits.py, joint_limits_u8.json); position limits copied from previous URDF",
                hand="vendor ORCA v2 URDF palm+fingers (inertia recomputed from meshes); tower = CAD YellowArm_Two_ORCAv2_U8_STS3215VertCompact (STS3215 0.055 kg each, unconfirmed)", mounts=mounts,
                hand_links=hand_report,
                vendor_hand_sources={p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                                     for p in hand_files},
                orca_meshes=len(mesh_log), confirmed_on_hardware=False)
    (HERE / "provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
    shutil.copy2(HAND / "LICENSE", HERE / "ORCA_LICENSE.txt")
    print(urdf, "arm mass (kg):", {k: round(v, 3) for k, v in arm_mass.items()},
          "movable:", sum(len(v) for v in groups.values()))


if __name__ == "__main__":
    main()
