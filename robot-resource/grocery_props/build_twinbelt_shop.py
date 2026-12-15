"""Wider shop for the TwinBelt robot (Dung 2026-12-12: "tay dai hon thi noi chieu rong ban ra").

  D:\\Isaac\\isaacsim\\python.bat build_twinbelt_shop.py [bay_m]       default 1.50 (the old shop: 1.30)
Same counter, items and slots as build_cluster_scene.py, the two wings further out. Writes new files only:
c_bar_counter_bay150_col.usdc, grocery_shop_bay150.usda, grocery_shop_layout_bay150.json. The old shop stays as it is.
"""
import re
import shutil
import sys
import tempfile
from pathlib import Path

try:
    import pxr  # noqa: F401
except ImportError:                                    # Isaac's python has pxr only inside a SimulationApp
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True})
import build_cluster_scene as B  # noqa: E402


def bottle_neck(path):
    """The bottles' collider is one convex hull: a cone from cap to shoulder, the neck is gone. Split it, so that the hand can hold the cap."""
    s = path.read_text(encoding="utf-8")
    add = ('            over "Collider"\n            {\n                uniform token physics:approximation = "convexDecomposition"\n            }\n')
    s, n = re.subn(r'(def Xform "water_bottle_\d+" \(.*?\n        \{\n)(?!            over "Collider")', lambda m: m.group(1) + add, s, flags=re.S)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(s, encoding="utf-8")
    tmp.replace(path)
    return n


HERE = B.HERE
bay = float(sys.argv[1]) if len(sys.argv) > 1 else 1.50
if abs(bay - 1.30) < 1e-6:
    raise SystemExit("1.30 m is the old shop")
tag = f"bay{round(bay * 100)}"
d = (bay - B.BAY) / 2                                  # the wings and everything on them move out by this
B.BAY, B.SHIFT, B.WING = bay, B.SHIFT + d, B.WING + d
for c in B.CLUSTERS.values():
    c["c"] = (c["c"][0] + (d if c["c"][0] > 0 else -d), c["c"][1])
B.COUNTER_FILE = f"c_bar_counter_{tag}_col.usdc"
B.widen_counter()
with tempfile.TemporaryDirectory() as tmp:            # build_scene writes the old names: keep them out of this folder
    B.HERE = Path(tmp)
    B.build_scene(0)
    shutil.copy(Path(tmp) / "grocery_shop.usda", HERE / f"grocery_shop_{tag}.usda")
    shutil.copy(Path(tmp) / "grocery_shop_layout.json", HERE / f"grocery_shop_layout_{tag}.json")
bottle_neck(HERE / f"grocery_shop_{tag}.usda")
print("wrote", f"grocery_shop_{tag}.usda")
