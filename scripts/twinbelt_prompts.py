"""Requests of recorded cabinet episodes in one wording, for npz_to_lerobot.py --prompts. The .npz files are only read.
  python twinbelt_prompts.py E:/AI-20K/datasets/shop2_cabinet_v1 [--style zones]   -> <dir>/prompts_<style>.json
Every text is checked against the scene in the file: each item type must really stand in the cabinet the text names.
"""
import argparse
import ast
import json
from pathlib import Path

import numpy as np
import twinbelt_cabinet as CAB


def item_words():
    """key -> word, in the order of shop2_sim.TYPES (importing shop2_sim would start Isaac Sim)."""
    tree = ast.parse(Path(__file__).with_name("shop2_sim.py").read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "TYPES")
    return {k: v[0][0] for k, v in ast.literal_eval(node.value).items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    ap.add_argument("--style", choices=("zones", "loc_grasp", "loc"), default="zones")
    args = ap.parse_args()
    names, out = item_words(), {}
    for f in sorted(args.dir.glob("*/episode_*.npz")):
        if f.name.count(".") > 1:
            continue
        with np.load(f) as d:
            meta, types, pose, root = json.loads(str(d["meta"])), d["obj_types"].astype(str), d["obj_pose_robot"][0], d["robot_root_world"]
        slots = CAB.slot_types(meta["seed"], list(names))
        world = pose[:, :3] @ root[:3, :3].T + root[:3, 3]
        for s, key in slots.items():
            side, z, _ = CAB.SLOTS[s]
            p = world[(types == key) & np.isfinite(pose[:, 0])]
            p = p[np.abs(p[:, 0]) < 1.5]              # the rest is parked
            if not len(p) or not np.all(np.sign(p[:, 0]) == (-1 if side == "left" else 1)):
                raise SystemExit(f"{f}: {key} is not in the {side} cabinet: {p.round(2).tolist()}")
        if CAB.SLOTS[next(s for s, k in slots.items() if k == meta["target"])][0] != meta["side"]:
            raise SystemExit(f"{f}: target side differs from the layout")
        out[f"{f.parent.name}/{f.name}"] = CAB.task_text(slots, names, meta["target"], args.style)
    p = args.dir / f"prompts_{args.style}.json"
    p.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"{len(out)} episodes, {len(set(out.values()))} texts -> {p}")


if __name__ == "__main__":
    main()
