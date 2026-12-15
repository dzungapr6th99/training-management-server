"""Build a train and a validation LeRobot dataset from a subset of the fixed data pool (spec 008, shelfpicking_local_data).

The pool (`datasets/raw/shelf_local_pool`, built once by `shelf_local_pipeline.py --no-convert`) keeps every raw episode
with its domain-randomization values. The backend picks the episodes (filter by ranges, shuffle, split); this script only
links those raw files into two staging folders and converts each with `npz_to_lerobot.py`, then writes `meta/scope.json`
(coverage of the subset) and `meta/selection.json` (pool, ranges, seed, chosen files). No simulation, no GPU work beyond
video encoding.

    python shelf_local_select.py --pool <raw pool dir> --selection <selection.json> --root <data root>
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from shelf_local_pipeline import coverage  # noqa: E402


def stage(pool: Path, files: list[str], dest: Path) -> None:
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    for i, name in enumerate(files):
        src = pool / name
        if not src.is_file():
            raise SystemExit(f"[select] missing pool episode {name}")
        link = dest / f"episode_{i:06d}.npz"
        try:
            os.link(src, link)  # same drive: no copy
        except OSError:
            shutil.copy2(src, link)


def build(pool: Path, files: list[str], out: Path, repo_id: str, ranges: dict, sel: dict, part: str, vcodec: str) -> int:
    staging = out.parent.parent / "raw" / f"{out.name}__staging"
    stage(pool, files, staging)
    code = subprocess.call([sys.executable, "-u", "npz_to_lerobot.py", "--raw", str(staging), "--out", str(out),
                            "--repo-id", repo_id, "--robot-type", "franka_fr3_gripper_isaac", "--vcodec", vcodec],
                           cwd=HERE)
    if code != 0 or not (out / "meta" / "info.json").is_file():
        print(f"[select] convert {part} failed (exit {code})", flush=True)
        return code or 1
    cov = coverage(staging, ranges, "local-map-v1")
    (out / "meta" / "scope.json").write_text(json.dumps(cov, indent=1), encoding="utf-8")
    (out / "meta" / "selection.json").write_text(json.dumps({**sel, "part": part, "files": files}, indent=1),
                                                 encoding="utf-8")
    shutil.rmtree(staging, ignore_errors=True)
    print(f"[select] {part}: {len(files)} episodes -> {out}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True, help="raw pool directory (episode_*.npz + pool_index.json)")
    ap.add_argument("--selection", required=True, help="JSON written by the backend: train / val files, names, ranges")
    ap.add_argument("--root", required=True, help="STUDIO_DATA_ROOT")
    ap.add_argument("--vcodec", default="h264_nvenc")
    a = ap.parse_args()
    pool, root = Path(a.pool), Path(a.root)
    sel = json.loads(Path(a.selection).read_text(encoding="utf-8"))
    base = {k: sel[k] for k in ("pool", "ranges", "seed", "available", "demos", "val_ratio")}
    for part in ("train", "val"):
        if not sel.get(f"{part}_files"):  # validation = screening sau train: không có bộ val
            continue
        name = sel[f"{part}_set"]
        out = root / "datasets" / "lerobot" / name
        code = build(pool, sel[f"{part}_files"], out, f"local/{name}", sel["ranges"], base, part, a.vcodec)
        if code:
            return code
    print("[select] done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
