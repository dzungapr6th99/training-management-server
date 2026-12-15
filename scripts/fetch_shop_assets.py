"""Download the shop task's item meshes (YCB scans from the public Isaac Sim asset server) into STUDIO_SHOP_ASSETS_DIR.

The YCB object set (Calli et al., CC BY 4.0) is a standard manipulation benchmark. Only the visual mesh is used: the sim
scales it over the item's collision cylinder, so physics and the expert do not change. Textures are downsized to
1024 px (the cameras are 256 px); run with Isaac's python, which has Pillow, or any python with Pillow.

    python fetch_shop_assets.py [--out DIR] [--tex 1024]
"""
from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.config import SHOP_ASSETS  # noqa: E402

BASE = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/Props/YCB/Axis_Aligned"
MESHES = ["005_tomato_soup_can", "002_master_chef_can"]  # cola, soda (dual_orca_shop_plan.ITEMS[...]["visual"])


def fetch(url, dest):
    if dest.is_file() and dest.stat().st_size > 0:
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=120) as r, open(dest, "wb") as f:
        f.write(r.read())
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(SHOP_ASSETS))
    ap.add_argument("--tex", type=int, default=1024, help="texture size in px (0 keeps the 4096 px originals)")
    a = ap.parse_args()
    out = Path(a.out) / "ycb"
    for m in MESHES:
        got = fetch(f"{BASE}/{m}.usd", out / f"{m}.usd")
        tex = out / "Materials" / "Textures" / f"{m}_COLOR.png"
        got |= fetch(f"{BASE}/Materials/Textures/{m}_COLOR.png", tex)
        if got and a.tex:
            try:
                from PIL import Image
            except ImportError:
                print("Pillow missing: textures stay at 4096 px")
            else:
                Image.open(tex).resize((a.tex, a.tex), Image.LANCZOS).save(tex, optimize=True)
        print(f"{m}: {'downloaded' if got else 'already there'} -> {out}")


if __name__ == "__main__":
    main()
