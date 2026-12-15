"""Score every checkpoint of a training run on its validation dataset (the result of a run, not part of training).

For each `checkpoints/<step>/pretrained_model`: the policy in eval mode predicts on every `--stride`-th frame of the
validation set and the loss the policy reports against the recorded actions is averaged (ACT: masked L1 of the action
chunk; other policies: their own loss, seed fixed). Lower is better. Loss is a screening number, not a pass mark: the
sim test decides (ADR-015); this picks which checkpoint to send to it.

    python score_validation.py --run-dir OUTPUTS/<run> --dataset-root DATASETS/<val> --repo-id local/<val> --out FILE
           [--episodes 3,14,25] [--stride 3] [--batch 8] [--device cuda]

`--episodes`: the dataset is the training set itself; score only these episodes, which the train job left out
(`--dataset.episodes` lists the rest). The backend picks them, spread evenly over the dataset.

Writes the JSON after every checkpoint (`complete: false` until the last), so a stopped job keeps what it scored.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import torch  # noqa: E402
from torch.utils.data import DataLoader, Subset  # noqa: E402
from turbovla_policy import is_turbovla, relaunch_if_needed  # noqa: E402


def score(path, meta, root, repo_id, stride, batch, device, episodes=None):
    if is_turbovla(path):  # not a LeRobot policy: its own training loss (masked L1 of the normalised chunk)
        from turbovla_policy import val_loss

        return val_loss(path, root, repo_id, episodes, stride, batch, device)
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets.factory import resolve_delta_timestamps
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    cfg = PreTrainedConfig.from_pretrained(path)
    cfg.device = device
    policy = get_policy_class(cfg.type).from_pretrained(path, config=cfg).to(device).eval()
    pre, _ = make_pre_post_processors(cfg, pretrained_path=str(path))
    ds = LeRobotDataset(repo_id, root=root, episodes=episodes, delta_timestamps=resolve_delta_timestamps(cfg, meta),
                        video_backend="pyav")
    dl = DataLoader(Subset(ds, list(range(0, len(ds), stride))), batch_size=batch, shuffle=False, num_workers=2)
    torch.manual_seed(0)
    total, n = 0.0, 0
    with torch.no_grad():
        for b in dl:
            for k in ds.meta.camera_keys:
                if k in b and b[k].dtype == torch.uint8:
                    b[k] = b[k].float() / 255.0
            b = pre(b)
            if cfg.type == "act":  # masked L1 per sample, like ACT's own loss, without the KL term
                b = dict(b)
                b["observation.images"] = [b[k] for k in policy.config.image_features]
                hat, _ = policy.model(b)
                mask = ~b["action_is_pad"].unsqueeze(-1)
                l1 = torch.abs(b["action"] - hat) * mask
                per = l1.sum(dim=(1, 2)) / (mask.sum(dim=(1, 2)) * l1.shape[-1]).clamp_min(1)
                total += per.sum().item()
                n += len(per)
            else:
                loss, _ = policy.forward(b)
                k = len(next(v for v in b.values() if torch.is_tensor(v)))
                total += float(loss) * k
                n += k
    del policy
    if device == "cuda":
        torch.cuda.empty_cache()
    return total / max(n, 1), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--dataset-root", required=True)
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", default=None, help="comma-separated episode indices (held-out part)")
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

    run = Path(a.run_dir)
    steps = sorted(p.name for p in (run / "checkpoints").iterdir() if p.name.isdigit() and (p / "pretrained_model").is_dir())
    if not steps:
        raise SystemExit(f"no checkpoints under {run / 'checkpoints'}")
    if any(is_turbovla(run / "checkpoints" / s / "pretrained_model") for s in steps):
        relaunch_if_needed([str(Path(__file__).resolve()), *sys.argv[1:]])  # under STUDIO_TURBOVLA_PYTHON if needed
    meta = LeRobotDatasetMetadata(a.repo_id, root=a.dataset_root)
    episodes = [int(e) for e in a.episodes.split(",")] if a.episodes else None
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    res = {"run": run.name, "validation": a.repo_id.split("/", 1)[-1], "stride": a.stride, "metric": "val_loss",
           "lower_is_better": True, "scores": [], "best": None, "complete": False,
           "episodes": episodes}
    for s in steps:
        t0 = time.time()
        loss, frames = score(run / "checkpoints" / s / "pretrained_model", meta, a.dataset_root, a.repo_id, a.stride,
                             a.batch, a.device, episodes)
        res["scores"].append({"checkpoint": s, "val_loss": round(loss, 5), "frames": frames,
                              "seconds": round(time.time() - t0, 1)})
        best = min(res["scores"], key=lambda r: r["val_loss"])
        res["best"] = {"checkpoint": best["checkpoint"], "val_loss": best["val_loss"]}
        print(f"[validate] {s}: val_loss {loss:.5f} on {frames} frames ({time.time() - t0:.0f}s)", flush=True)
        out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    res["complete"] = True
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"[validate] best {res['best']['checkpoint']} val_loss {res['best']['val_loss']}", flush=True)


if __name__ == "__main__":
    main()
