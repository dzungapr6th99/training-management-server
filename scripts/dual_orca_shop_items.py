"""Shop task, ACT + coordinator: split a shop dataset by requested item and train one ACT per item.

Input: the merged raw episodes of a shop run (dual_orca_pipeline.py --task shop --set S --stop-after convert leaves them
in datasets/raw/dual_orca_pick_<S>_all). Each episode's meta.item says which item the customer asked for.
  1. split    hard links into datasets/raw/dual_orca_pick_<S>_<item>
  2. convert  -> datasets/lerobot/dual_orca_pick_<S>_<item>
  3. train    ACT from scratch per item (lerobot defaults, batch 8), --parallel at a time
              -> outputs/act_dual_orca_pick_<S>_<item>, results/train_act_dual_orca_pick_<S>_<item>.json
Then serve all four behind the coordinator: shop_router_server.py --route cola=... soda=... chips=... teddy=...
Re-running skips what is done. Run with the env python:

    python dual_orca_shop_items.py --set shop_v2 [--steps 15000] [--parallel 2]
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))  # app.config: paths from .env
from app.config import DATASETS as LR  # noqa: E402
from app.config import HF_DATASETS_CACHE, HF_HOME, HF_HUB_OFFLINE, LEROBOT_TRAIN, LOGS, RAW, ROOT  # noqa: E402
from app.config import OUTPUTS as OUT
from app.config import RESULTS as RES
from app.config import TRAIN_PYTHON as ENV_PY  # noqa: E402

ENV = {**os.environ, "HF_HOME": str(HF_HOME), "HF_HUB_OFFLINE": HF_HUB_OFFLINE, "HF_DATASETS_CACHE": str(HF_DATASETS_CACHE),
       "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def split(src, set_name):
    by_item = {}
    for f in sorted(src.glob("episode_*.npz")):
        with np.load(f) as z:
            by_item.setdefault(json.loads(str(z["meta"]))["item"], []).append(f)
    out = {}
    for item, files in sorted(by_item.items()):
        dst = RAW / f"dual_orca_pick_{set_name}_{item}"
        if dst.exists():
            shutil.rmtree(dst)
        dst.mkdir(parents=True)
        for k, f in enumerate(files):
            os.link(f, dst / f"episode_{k:04d}.npz")
        out[item] = (dst, len(files))
        log(f"[split] {item}: {len(files)} episodes -> {dst.name}")
    return out


def convert(raw, n):
    ds = LR / raw.name
    info = ds / "meta" / "info.json"
    if info.exists() and json.loads(info.read_text(encoding="utf-8"))["total_episodes"] == n:
        log(f"[convert] {ds.name} already converted ({n})")
        return ds
    cmd = [ENV_PY, "-u", ROOT / "scripts" / "npz_to_lerobot.py", "--raw", raw, "--out", ds, "--repo-id",
           f"local/{ds.name}", "--robot-type", "yellowarm_two_orca_isaac", "--overwrite"]
    with open(LOGS / f"convert_{ds.name}.log", "w", encoding="utf-8", errors="replace") as f:
        rc = subprocess.call([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT, env=ENV, cwd=ROOT)
    if rc:
        sys.exit(f"convert failed: logs/convert_{ds.name}.log")
    log(f"[convert] {ds.name}: {n} episodes")
    return ds


def train(ds, steps):
    run = f"act_{ds.name}"
    out = OUT / run
    final = out / "checkpoints" / f"{steps:06d}" / "pretrained_model"
    if final.exists():
        log(f"[train] {run} done")
        return final
    if out.exists():
        shutil.rmtree(out)
    cmd = [*LEROBOT_TRAIN, "--policy.type=act", "--policy.device=cuda", "--policy.push_to_hub=false",
           f"--dataset.repo_id=local/{ds.name}", f"--dataset.root={ds}", "--dataset.video_backend=pyav",
           "--batch_size=8", "--num_workers=4", "--log_freq=200", "--wandb.enable=false", f"--steps={steps}",
           f"--save_freq={steps}", f"--output_dir={out}", f"--job_name={run}"]
    tlog = LOGS / f"train_{run}.log"
    log(f"[train] {run}: {steps} steps (log {tlog.name})")
    t0 = time.time()
    with open(tlog, "w", encoding="utf-8", errors="replace") as f:
        subprocess.call([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT, env=ENV, cwd=ROOT)
    losses = [float(m.group(1)) for m in re.finditer(r"step:\S+.*?loss:([0-9.]+)", tlog.read_text("utf-8", "replace"))]
    res = {"generated_by": "scripts/dual_orca_shop_items.py", "run": run, "model": "act", "init": "scratch",
           "dataset": str(ds.relative_to(ROOT)), "steps": steps, "batch_size": 8,
           "wall_hours": round((time.time() - t0) / 3600, 3), "finished": final.exists(),
           "final_loss_mean_last5_logs": round(sum(losses[-5:]) / len(losses[-5:]), 4) if losses else None,
           "command": " ".join(map(str, cmd)), "log": f"logs/{tlog.name}"}
    RES.mkdir(exist_ok=True)
    (RES / f"train_{run}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    log(f"[train] {run}: finished={res['finished']} loss {res['final_loss_mean_last5_logs']} "
        f"({res['wall_hours']} h)")
    return final if final.exists() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, help="shop run name, e.g. shop_v2")
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--parallel", type=int, default=2, help="ACT trainings at once on the GPU")
    a = ap.parse_args()
    src = RAW / f"dual_orca_pick_{a.set}_all"
    if not src.exists():
        sys.exit(f"no {src}: run dual_orca_pipeline.py --task shop --set {a.set} --stop-after convert first")
    parts = split(src, a.set)
    dss = {item: convert(raw, n) for item, (raw, n) in parts.items()}
    with ThreadPoolExecutor(a.parallel) as ex:
        finals = dict(zip(dss, ex.map(lambda ds: train(ds, a.steps), dss.values())))
    route = " ".join(f"{k}={v}" for k, v in finals.items() if v)
    log(f"done. serve with: shop_router_server.py --route {route}")
    if not all(finals.values()):
        sys.exit("some trainings did not finish, see logs/train_act_*.log")


if __name__ == "__main__":
    main()
