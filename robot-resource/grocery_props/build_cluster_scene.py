"""Build grocery_shop.usda: the C counter widened to a 1.5 m robot bay, and 8 item types in clusters (6 each).

Run with any python that has pxr (usd-core / Isaac python):
  python build_cluster_scene.py
Writes c_bar_counter_long.usdc (from c_bar_counter_tri.usdc, the n-gon-fixed copy) and grocery_shop.usda.
The original c_bar_counter.usdc / grocery_demo.usda are not touched.

Counter x map (the bay between the wings was 0.78 m wide, x +-0.39): |x| <= 0.39 is stretched to +-BAY/2, the wings move
outward by (BAY - 0.78) / 2. Depth, height and everything in y / z stay as modelled.
The wings are also lengthened by EXTEND m toward the robot's back (-y), so the robot can stand further back and walk along
them. Items stand ONLY on the two wings (the back slab stays empty). Zones (what the robot's system prompt says about
where things are): LEFT wing = coca, snack, milk, yakult; RIGHT wing = pepsi, coffee, water, lime soda; 4 clusters of 6
per wing along its length, 3 along y x 2 along x.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdGeom, Vt

HERE = Path(__file__).resolve().parent
BAY = 1.30  # inner width of the C (m), was 0.78. User 2026-12-02: arms hanging and spread 30 deg from vertical touch both wings (palm x = +-0.65 m)
OLD_HALF = 0.39
SHIFT = (BAY - 2 * OLD_HALF) / 2
TOP_Z = 1.25  # counter top
N_PER_TYPE = 6
EXTEND = 0.60  # wings longer toward -y (m); the old front edge is y = -0.45
Y_CUT = -0.40  # points of the counter (except doors / handles) with y below this move by -EXTEND

# item footprints (x, y) from the meshes' bounding boxes; z up from the base at 0
ITEMS = {
    "coca_cola": dict(fp=(0.066, 0.066), zone="left"),
    "snack_box": dict(fp=(0.104, 0.046), zone="left"),
    "milk_carton": dict(fp=(0.052, 0.040), zone="left"),
    "yakult": dict(fp=(0.046, 0.046), zone="left"),
    "pepsi": dict(fp=(0.066, 0.066), zone="right"),
    "brown_coffee": dict(fp=(0.052, 0.052), zone="right"),
    "water_bottle": dict(fp=(0.064, 0.064), zone="right"),
    "lime_soda": dict(fp=(0.066, 0.066), zone="right"),
}
WING = OLD_HALF + SHIFT + 0.09  # x of the cluster centre line; rows at WING +- 0.04 stay fully on the wing (inner edge x = BAY / 2)
# cluster centre (x, y); 3 items along y x 2 along x. Left wing / right wing, front (-y) to back
CLUSTERS = {
    "coca_cola": dict(c=(-WING, -0.85)), "snack_box": dict(c=(-WING, -0.45)),
    "milk_carton": dict(c=(-WING, 0.13)), "yakult": dict(c=(-WING, 0.42)),
    "brown_coffee": dict(c=(WING, -0.85)), "pepsi": dict(c=(WING, -0.45)),
    "lime_soda": dict(c=(WING, 0.13)), "water_bottle": dict(c=(WING, 0.42)),
}
COUNTER_FILE = f"c_bar_counter_bay{round(BAY * 100)}_col.usdc"  # one file per bay width (an open Isaac Sim locks the old one)
GAP_Y = 0.04  # along the wing (y): the slots at y 0.13 / 0.42 must not touch
GAP = 0.05  # between neighbours: the hand slides in beside the picked item (was 0.016)


def widen_counter():
    src, dst = HERE / "c_bar_counter_tri.usdc", HERE / COUNTER_FILE
    import shutil

    shutil.copy(src, dst)
    st = Usd.Stage.Open(str(dst))

    def fx(x):
        a = np.abs(x)
        return np.where(a <= OLD_HALF, x * (BAY / 2) / OLD_HALF, x + np.sign(x) * SHIFT)

    for p in st.Traverse():
        if not p.IsA(UsdGeom.Mesh):
            continue
        m = UsdGeom.Mesh(p)
        pts = np.array(m.GetPointsAttr().Get(), float)
        M = np.array(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(0)).T  # column-vector form
        w = (M @ np.c_[pts, np.ones(len(pts))].T).T[:, :3]
        w[:, 0] = fx(w[:, 0])
        if not any(s in p.GetName() for s in ("door", "Handle")):  # lengthen the wings toward -y
            w[:, 1] = np.where(w[:, 1] <= Y_CUT, w[:, 1] - EXTEND, w[:, 1])
        loc = (np.linalg.inv(M) @ np.c_[w, np.ones(len(w))].T).T[:, :3]
        m.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(loc.astype(np.float32)))
        m.GetExtentAttr().Set(UsdGeom.Boundable.ComputeExtentFromPlugins(UsdGeom.Boundable(p), 0))
    # the asset also has three hidden collider boxes (Colliders/Back, LeftReturn, RightReturn, purpose guide) at the
    # ORIGINAL 0.78 m bay: left as they were they stood inside the new bay as invisible walls (the robot's arms could
    # not swing out, 2026-12-02). Fit them to the widened, lengthened C (full height, floor to top).
    outer, inner = BAY / 2 + 0.39, BAY / 2
    back_y0, y_end = 0.19, 0.57
    boxes = {"Back": ((-outer, back_y0, 0.0), (outer, y_end, TOP_Z)),
             "LeftReturn": ((-outer, -0.45 - EXTEND, 0.0), (-inner, back_y0, TOP_Z)),
             "RightReturn": ((inner, -0.45 - EXTEND, 0.0), (outer, back_y0, TOP_Z))}
    for p in st.Traverse():
        if p.GetName() in boxes and p.IsA(UsdGeom.Cube) and "Colliders" in p.GetPath().pathString:
            lo, hi = np.array(boxes[p.GetName()][0]), np.array(boxes[p.GetName()][1])
            size = UsdGeom.Cube(p).GetSizeAttr().Get() or 2.0
            M = np.array(UsdGeom.Xformable(p.GetParent()).ComputeLocalToWorldTransform(0)).T
            c_loc = (np.linalg.inv(M) @ np.r_[(lo + hi) / 2, 1.0])[:3]
            x = UsdGeom.Xformable(p)
            x.ClearXformOpOrder()
            x.AddTranslateOp().Set(Gf.Vec3d(*c_loc.tolist()))
            x.AddScaleOp().Set(Gf.Vec3f(*((hi - lo) / size).tolist()))
    st.GetRootLayer().Save()
    bc = UsdGeom.BBoxCache(0, ["default", "render"])
    r = bc.ComputeWorldBound(st.GetDefaultPrim() or st.GetPseudoRoot()).ComputeAlignedRange()
    print("[wide] counter bbox", [round(v, 3) for v in r.GetMin()], [round(v, 3) for v in r.GetMax()])


def build_scene(seed=0):
    rng = np.random.default_rng(seed)
    L = ['#usda 1.0\n(\n    defaultPrim = "World"\n    kilogramsPerUnit = 1\n    metersPerUnit = 1\n    upAxis = "Z"\n)\n',
         'def Xform "World"\n{',
         '    def PhysicsScene "PhysicsScene"\n    {\n        vector3f physics:gravityDirection = (0, 0, -1)\n        float physics:gravityMagnitude = 9.81\n    }\n',
         '    def Cube "Floor" (\n        prepend apiSchemas = ["PhysicsCollisionAPI"]\n    )\n    {\n        color3f[] primvars:displayColor = [(0.2, 0.23, 0.26)]\n        double size = 1\n        float3 xformOp:scale = (4.4, 3.4, 0.06)\n        double3 xformOp:translate = (0, 0, -0.03)\n        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]\n    }\n',
         '    def Xform "BarCounter" (\n        prepend references = @./' + COUNTER_FILE + '@\n    )\n    {\n    }\n',
         '    def Xform "SellerPosition"\n    {\n        double3 xformOp:translate = (0, -0.15, 0)\n        uniform token[] xformOpOrder = ["xformOp:translate"]\n    }\n',
         '    def Xform "items"\n    {']
    layout = {}
    for key, cfg in CLUSTERS.items():
        fx_, fy_ = ITEMS[key]["fp"]
        nx, ny = 2, 3  # rows along x, columns along y
        px, py = fx_ + GAP, fy_ + GAP_Y
        layout[key] = []
        k = 0
        for r in range(nx):
            for c in range(ny):
                x = cfg["c"][0] + (r - (nx - 1) / 2) * px + rng.uniform(-0.004, 0.004)
                y = cfg["c"][1] + (c - (ny - 1) / 2) * py + rng.uniform(-0.004, 0.004)
                yaw = rng.uniform(-12, 12)
                name = f"{key}_{k:02d}"
                L.append(f'        def Xform "{name}" (\n            prepend references = @./{key}.usdc@\n        )\n        {{\n'
                         f'            float xformOp:rotateZ = {yaw:.1f}\n'
                         f'            double3 xformOp:translate = ({x:.4f}, {y:.4f}, {TOP_Z})\n'
                         f'            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateZ"]\n        }}')
                layout[key].append([round(x, 4), round(y, 4), round(yaw, 1)])
                k += 1
    L.append("    }")
    L += ['    def DistantLight "KeyLight"\n    {\n        float inputs:angle = 14\n        float inputs:intensity = 2100\n        float3 xformOp:rotateXYZ = (37, -22, -16)\n        uniform token[] xformOpOrder = ["xformOp:rotateXYZ"]\n    }',
          '    def DistantLight "FillLight"\n    {\n        float inputs:angle = 32\n        float inputs:intensity = 870\n        float3 xformOp:rotateXYZ = (-32, 37, 45)\n        uniform token[] xformOpOrder = ["xformOp:rotateXYZ"]\n    }', "}"]
    (HERE / "grocery_shop.usda").write_text("\n".join(L) + "\n", encoding="utf-8")
    zones = {z: [k for k, v in ITEMS.items() if v["zone"] == z] for z in ("left", "right")}
    (HERE / "grocery_shop_layout.json").write_text(
        json.dumps({"bay_m": BAY, "per_type": N_PER_TYPE, "zones": zones, "clusters": layout}, indent=1), encoding="utf-8")
    print("[scene] wrote grocery_shop.usda:", {k: len(v) for k, v in layout.items()})


if __name__ == "__main__":
    widen_counter()
    build_scene(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
