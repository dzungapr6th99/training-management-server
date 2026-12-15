"""Pack the TwinBelt generator for another machine (Docker): python pack.py OUT.tar.gz
Contents: this folder's Docker files + only the scripts, data files, robot and scene that twinbelt_shop_sim.py uses."""
import io
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from mhh_paths import ROOT  # noqa: E402
APP = "apps/Training-Management-Server/"
FILES = [APP + "backend/app/" + f for f in ("__init__.py", "config.py")]
FILES += [APP + f"scripts/{m}.py" for m in (
    "twinbelt_generate_parallel", "twinbelt_shop_sim", "twinbelt_expert", "twinbelt_plan", "shop2_generate_parallel",
    "shop2_sim", "shop2_reach", "shop2_depth", "shelf_perception", "embodiment",
    "dual_orca_kin", "dual_orca_rig", "dual_orca_pick_plan", "dual_orca_shop_plan")]
FILES += [f.relative_to(ROOT).as_posix() for f in sorted((ROOT / APP / "scripts/data").glob("*.json"))]
G = "robot-resource/grocery_props/"
FILES += [G + f for f in ("grocery_shop_bay150.usda", "grocery_shop_layout_bay150.json", "c_bar_counter_bay150_col.usdc")]
FILES += [G + k + ".usdc" for k in ("brown_coffee", "coca_cola", "lime_soda", "milk_carton", "pepsi", "snack_box", "water_bottle", "yakult")]
FILES += [f.relative_to(ROOT).as_posix() for f in sorted((ROOT / G / "textures").iterdir()) if f.is_file()]
BOT = ROOT / "robot-resource/yellowarm_orca_dual_u8_twinbelt"
FILES += [f.relative_to(ROOT).as_posix() for f in sorted(BOT.rglob("*")) if f.is_file() and f.suffix != ".png"]

out, top = Path(sys.argv[1]), "twinbelt_gen/"
with tarfile.open(out, "w:gz", compresslevel=6) as tar:
    for src, name in [("Dockerfile", "Dockerfile"), ("docker-compose.yml", "docker-compose.yml"), ("run.py", "run.py"),
                      ("env.example", ".env"), ("README.md", "README.md")]:
        data = (HERE / src).read_bytes().replace(b"\r\n", b"\n")
        info = tarfile.TarInfo(top + name)
        info.size, info.mode = len(data), 0o644
        tar.addfile(info, io.BytesIO(data))
    for f in FILES:
        tar.add(ROOT / f, top + "P-005/" + f)
print(f"{len(FILES)} files -> {out} ({out.stat().st_size / 1e6:.0f} MB)")
