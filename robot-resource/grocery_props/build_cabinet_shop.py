"""Shop with two open cabinets (no doors) instead of the side counters (Dung 2026-12-13), for the TwinBelt robot.

  D:\\Isaac\\isaacsim\\python.bat build_cabinet_shop.py
Front counter, items and lights of grocery_shop_bay150.usda, wings cut off; cabinet sizes from scripts/twinbelt_cabinet.py (the planner uses the same
boxes). Writes c_front_counter_bay150.usdc, grocery_shop_cabinet150.usda, grocery_shop_layout_cabinet150.json. Use: SHOP2_SCENE=cabinet150.
"""
import json
import re
import shutil
import sys
from pathlib import Path

try:
    import pxr  # noqa: F401
except ImportError:
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True})
import numpy as np
from pxr import Gf, Usd, UsdGeom, Vt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "apps/Training-Management-Server/scripts"))
import twinbelt_cabinet as C  # noqa: E402

TAG, FRONT_Y = "cabinet150", 0.19
COLOR = {"wall": (0.36, 0.23, 0.14), "back": (0.62, 0.56, 0.47), "board": (0.70, 0.63, 0.52), "plinth": (0.05, 0.05, 0.055)}


def front_counter(dst):
    """the C counter without its wings: meshes of the wings removed, the long ones cut at the front edge of the slab."""
    shutil.copy(HERE / "c_bar_counter_bay150_col.usdc", dst)
    st = Usd.Stage.Open(str(dst))
    bc = UsdGeom.BBoxCache(0, ["default", "render", "guide"])
    drop = []
    for p in st.Traverse():
        if p.GetName() in ("LeftReturn", "RightReturn"):
            drop.append(p.GetPath())
        if not p.IsA(UsdGeom.Mesh):
            continue
        r = bc.ComputeWorldBound(p).ComputeAlignedRange()
        if r.GetMax()[1] < FRONT_Y:
            drop.append(p.GetPath())
        elif r.GetMin()[1] < FRONT_Y - 0.02:
            m = UsdGeom.Mesh(p)
            pts = np.array(m.GetPointsAttr().Get(), float)
            M = np.array(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(0)).T
            w = (M @ np.c_[pts, np.ones(len(pts))].T).T[:, :3]
            w[:, 1] = np.maximum(w[:, 1], FRONT_Y + (0.03 if "toe" in p.GetName() else 0.0))
            m.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy((np.linalg.inv(M) @ np.c_[w, np.ones(len(w))].T).T[:, :3].astype(np.float32)))
            m.GetExtentAttr().Set(UsdGeom.Boundable.ComputeExtentFromPlugins(UsdGeom.Boundable(p), 0))
    for path in drop:
        st.RemovePrim(path)
    st.GetRootLayer().Save()


def cabinets():
    L = ['    def Xform "Cabinets"\n    {', '        def Scope "Looks"\n        {']
    for k, c in COLOR.items():
        L.append(f'            def Material "{k}"\n            {{\n                token outputs:surface.connect = </World/Cabinets/Looks/{k}/s.outputs:surface>\n'
                 f'                def Shader "s"\n                {{\n                    uniform token info:id = "UsdPreviewSurface"\n'
                 f'                    color3f inputs:diffuseColor = {c}\n                    float inputs:roughness = 0.55\n                    token outputs:surface\n                }}\n            }}')
    L.append("        }")
    for n, x0, x1, y0, y1, z0, z1 in C.boxes(0.75):
        k = next(k for k in COLOR if k in n)
        L.append(f'        def Cube "{n}" (\n            prepend apiSchemas = ["PhysicsCollisionAPI", "MaterialBindingAPI"]\n        )\n        {{\n'
                 f'            rel material:binding = </World/Cabinets/Looks/{k}>\n            double size = 1\n            float3[] extent = [(-0.5, -0.5, -0.5), (0.5, 0.5, 0.5)]\n'
                 f'            double3 xformOp:translate = ({(x0 + x1) / 2:.4f}, {(y0 + y1) / 2:.4f}, {(z0 + z1) / 2:.4f})\n'
                 f'            float3 xformOp:scale = ({x1 - x0:.4f}, {y1 - y0:.4f}, {z1 - z0:.4f})\n'
                 f'            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]\n        }}')
    return "\n".join(L + ["    }\n"])


front_counter(HERE / "c_front_counter_bay150.usdc")
s = (HERE / "grocery_shop_bay150.usda").read_text(encoding="utf-8")
s, n = re.subn(r"c_bar_counter_bay150_col\.usdc", "c_front_counter_bay150.usdc", s)
assert n == 1, n
i = s.index('    def Xform "SellerPosition"')
(HERE / f"grocery_shop_{TAG}.usda").write_text(s[:i] + cabinets() + s[i:], encoding="utf-8")
d = json.loads((HERE / "grocery_shop_layout_bay150.json").read_text(encoding="utf-8"))
d["cabinet"] = True
(HERE / f"grocery_shop_layout_{TAG}.json").write_text(json.dumps(d, indent=1), encoding="utf-8")
st = Usd.Stage.Open(str(HERE / f"grocery_shop_{TAG}.usda"))
print("[cabinet shop]", sum(p.GetPath().pathString.startswith("/World/Cabinets/") and p.IsA(UsdGeom.Cube) for p in st.Traverse()), "boxes,",
      "counter", UsdGeom.BBoxCache(0, ["default", "render"]).ComputeWorldBound(st.GetPrimAtPath("/World/BarCounter")).ComputeAlignedRange(), flush=True)
