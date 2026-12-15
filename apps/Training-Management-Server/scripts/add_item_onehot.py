"""Append the requested item, one-hot, to observation.state of a shop LeRobot dataset (a copy, or in place).

ACT in lerobot takes no language input, so one shared ACT for every item cannot tell "chips" from "cola". The item
the coordinator reads from each episode's task (shop_coordinator.route) is appended to the state as 4 values in ITEMS
order; shop_router_server.py --item-onehot appends the same values at inference. Videos are copied unchanged.

    python add_item_onehot.py SRC_DIR DST_DIR      (copy)
    combine_datasets.py --item-code                (in place, after merging)
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from shop_coordinator import route  # noqa: E402

ITEMS = ["chips", "cola", "soda", "teddy"]  # one-hot order; shop_router_server.py uses the same list


def onehot(item):
    v = np.zeros(len(ITEMS), np.float32)
    v[ITEMS.index(item)] = 1.0
    return v


def main(src, dst):
    src, dst = Path(src), Path(dst)
    if dst.exists():
        sys.exit(f"{dst} exists")
    shutil.copytree(src, dst)
    add_in_place(dst)


def add_in_place(dst):
    """Rewrite dst's state column, info.json and stats; every task must name exactly one shop item."""
    dst = Path(dst)
    info0 = json.loads((dst / "meta/info.json").read_text())
    if any(str(n).startswith("item_") for n in info0["features"]["observation.state"].get("names") or []):
        sys.exit(f"{dst} already has the item code")
    tasks = pd.read_parquet(dst / "meta/tasks.parquet")
    task_item = {}
    for task, row in tasks.iterrows():
        item = route(task)
        if item not in ITEMS:
            sys.exit(f"task {task!r} names no single shop item ({item!r}): the item code is for the shop task only")
        task_item[int(row["task_index"])] = item

    ep_item = {}
    for f in sorted((dst / "data").rglob("*.parquet")):
        d = pd.read_parquet(f)
        for ep, ti in d.groupby("episode_index")["task_index"].unique().items():
            items = {task_item[int(t)] for t in ti}
            assert len(items) == 1, (ep, items)
            ep_item[int(ep)] = items.pop()
        d["observation.state"] = [np.concatenate([np.asarray(s, np.float32), onehot(task_item[int(t)])])
                                  for s, t in zip(d["observation.state"], d["task_index"])]
        d.to_parquet(f)
    counts = {i: sum(v == i for v in ep_item.values()) for i in ITEMS}
    print("episodes per item:", counts)

    info = json.loads((dst / "meta/info.json").read_text())
    feat = info["features"]["observation.state"]
    feat["shape"] = [feat["shape"][0] + len(ITEMS)]
    feat["names"] = list(feat["names"]) + [f"item_{i}" for i in ITEMS]
    (dst / "meta/info.json").write_text(json.dumps(info, indent=4))

    # whole-dataset stats of the one-hot part
    n_frames = info["total_frames"]
    frames = {i: 0 for i in ITEMS}
    for f in sorted((dst / "data").rglob("*.parquet")):
        d = pd.read_parquet(f, columns=["task_index"])
        for t, c in d["task_index"].value_counts().items():
            frames[task_item[int(t)]] += int(c)
    p = np.array([frames[i] / n_frames for i in ITEMS])
    oh = {"min": np.zeros(4), "max": np.ones(4), "mean": p, "std": np.sqrt(p * (1 - p)),
          "q01": np.zeros(4), "q10": np.zeros(4), "q50": (p > 0.5).astype(float),
          "q90": (p >= 0.1).astype(float), "q99": (p >= 0.01).astype(float)}
    stats = json.loads((dst / "meta/stats.json").read_text())
    s = stats["observation.state"]
    for k, v in oh.items():
        s[k] = list(s[k]) + [float(x) for x in v]
    (dst / "meta/stats.json").write_text(json.dumps(stats, indent=4))

    # per-episode stats: the one-hot is constant within an episode
    for f in sorted((dst / "meta/episodes").rglob("*.parquet")):
        e = pd.read_parquet(f)
        for k in ["min", "max", "mean", "q01", "q10", "q50", "q90", "q99"]:
            col = f"stats/observation.state/{k}"
            e[col] = [np.concatenate([np.asarray(v, np.float64), onehot(ep_item[int(ep)]).astype(np.float64)])
                      for v, ep in zip(e[col], e["episode_index"])]
        col = "stats/observation.state/std"
        e[col] = [np.concatenate([np.asarray(v, np.float64), np.zeros(4)]) for v in e[col]]
        e.to_parquet(f)
    print("done:", dst)


if __name__ == "__main__":
    main(*sys.argv[1:3])
