"""Merge LeRobot v3 datasets into one (lerobot.datasets.dataset_tools.merge_datasets), optionally adding the item code.

Used by the web app's "combine datasets" job (POST /api/jobs/combine). The sources must share features, fps and robot
type (lerobot checks). --item-code appends the shop item named by each episode's task, one-hot, to observation.state
(add_item_onehot.py): lerobot's ACT has no language input, so one ACT shared by all items needs it.

    python combine_datasets.py --src DIR DIR [DIR ...] --out DIR --repo-id local/NAME [--item-code]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--item-code", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        sys.exit(f"{out} exists: the app does not overwrite datasets")
    if len(a.src) < 2:
        sys.exit("need at least 2 datasets")

    from lerobot.datasets.dataset_tools import merge_datasets
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    sources = []
    for s in a.src:
        info = json.loads((Path(s) / "meta" / "info.json").read_text())
        print(f"[combine] {s}: {info['total_episodes']} episodes, {info['total_frames']} frames", flush=True)
        sources.append(LeRobotDataset(f"local/{Path(s).name}", root=s))
    merge_datasets(sources, output_repo_id=a.repo_id, output_dir=out)
    info = json.loads((out / "meta" / "info.json").read_text())
    print(f"[combine] merged: {info['total_episodes']} episodes, {info['total_frames']} frames -> {out}", flush=True)
    if a.item_code:
        from add_item_onehot import add_in_place
        add_in_place(out)
    LeRobotDataset(a.repo_id, root=out)  # loads, or raises
    print("[combine] done", flush=True)


if __name__ == "__main__":
    main()
