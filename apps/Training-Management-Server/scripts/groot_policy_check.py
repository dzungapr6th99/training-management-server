"""Offline check of a native GR00T checkpoint on real dataset frames (no sim, no robot).

  error    mean |predicted - recorded action| of the first 16 steps, % of each moving joint's q01-q99 range, on the
           held-out and on the trained episodes; `hold` = the same for a policy that just keeps the current state
  prompt   how far the predicted actions move when only the request text changes, divided by how far they move when only
           the sampling noise changes. About 1 = the request is ignored.

It is not a success rate: only closed-loop sim evaluation gives one. Result: <output-dir>/studio_policy_check.json"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
TAG = "new_embodiment"
STEPS = 16


def held_out(index, every):
    return every > 0 and index % every == every - 1


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--holdout-every", type=int, default=0)
    ap.add_argument("--max-episodes", type=int, default=20)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    import numpy as np
    import pandas as pd
    import torch
    from export_groot_native import offline_tokenizer_fix
    from torchcodec.decoders import VideoDecoder

    offline_tokenizer_fix()
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.policy.gr00t_policy import Gr00tPolicy

    def lines(name):
        text = (a.dataset / "meta" / name).read_text(encoding="utf-8")
        return [json.loads(x) for x in text.splitlines() if x.strip()]

    info, modality = read_json(a.dataset / "meta/info.json"), read_json(a.dataset / "meta/modality.json")
    episodes, tasks = lines("episodes.jsonl"), {t["task_index"]: t["task"] for t in lines("tasks.jsonl")}
    cfg = read_json(a.checkpoint / "processor_config.json")["processor_kwargs"]["modality_configs"][TAG]
    views, lang = cfg["video"]["modality_keys"], cfg["language"]["modality_keys"][0]
    skeys, akeys = cfg["state"]["modality_keys"], cfg["action"]["modality_keys"]
    horizon = len(cfg["action"]["delta_indices"])
    n = min(STEPS, horizon)
    stats = read_json(a.checkpoint / "statistics.json")[TAG]["action"]
    span = np.concatenate([np.subtract(stats[k]["q99"], stats[k]["q01"]) for k in akeys])
    moving = span > 0.02
    order = np.concatenate([np.arange(modality["action"][k]["start"], modality["action"][k]["end"]) for k in akeys])
    policy = Gr00tPolicy(EmbodimentTag.NEW_EMBODIMENT, str(a.checkpoint), device="cuda:0")

    def load(i):
        ep = int(episodes[i]["episode_index"])
        at = {"episode_chunk": ep // info.get("chunks_size", 1000), "episode_index": ep}
        df = pd.read_parquet(a.dataset / info["data_path"].format(**at))
        dec = []
        for v in views:
            path = info["video_path"].format(video_key=modality["video"][v]["original_key"], **at)
            dec.append(VideoDecoder(str(a.dataset / path), dimension_order="NHWC"))
        state = {
            key: np.stack(df[group.get("original_key", "observation.state")]).astype(np.float32)[
                :, group["start"]:group["end"]
            ]
            for key, group in modality["state"].items()
        }
        return (state, np.stack(df["action"]).astype(np.float32),
                tasks[int(df["task_index"].iloc[0])], dec)

    def predict(ep, t, task, seed=0):
        state, _, _, dec = ep
        torch.manual_seed(seed)
        joints = {k: state[k][t][None, None] for k in skeys}
        act, _ = policy.get_action({"video": {v: d[t].numpy()[None, None] for v, d in zip(views, dec)},
                                    "state": joints, "language": {lang: [[task]]}})
        return np.concatenate([np.asarray(act[k])[0] for k in akeys], axis=-1)

    def pct(diff):
        return float((np.abs(diff)[:, moving] / span[moving]).mean() * 100)

    usable = [i for i in range(len(episodes)) if int(episodes[i]["length"]) > horizon]
    groups = {"heldout": [i for i in usable if held_out(i, a.holdout_every)],
              "train": [i for i in usable if not held_out(i, a.holdout_every)]}
    result = {"checkpoint": a.checkpoint.name, "holdout_every": a.holdout_every, "error_steps": n}
    rng = np.random.default_rng(0)
    for name, idx in groups.items():
        if not idx:
            continue
        idx = [idx[int(j)] for j in np.unique(np.linspace(0, len(idx) - 1, min(len(idx), a.max_episodes)).astype(int))]
        err, hold, text, noise = [], [], [], []
        for i in idx:
            ep = load(i)
            states, action, task, _ = ep
            state = states[skeys[0]]
            for frac in (0.0, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0):
                t = int(frac * (len(action) - horizon))
                truth = action[t:t + n, order]
                err.append(pct(predict(ep, t, task)[:n] - truth))
                if state.shape[1] == action.shape[1]:
                    hold.append(pct(state[t, order][None] - truth))
            others = [x for x in tasks.values() if x != task]
            if others and (name == "heldout" or not groups["heldout"]):
                picks = [others[int(j)] for j in rng.permutation(len(others))[:6]]
                for frac in (0.05, 0.15):  # before the demonstrated arm has committed to an item
                    t = int(frac * (len(action) - horizon))
                    base = predict(ep, t, task)
                    text += [pct(predict(ep, t, p) - base) for p in picks]
                    noise += [pct(predict(ep, t, task, seed=s + 1) - base) for s in range(len(picks))]
        result[name] = {"episodes": len(idx), "error_pct": round(float(np.mean(err)), 2),
                        "hold_pct": round(float(np.mean(hold)), 2) if hold else None}
        if text:
            result["prompt_effect"] = round(float(np.mean(text) / max(np.mean(noise), 1e-9)), 2)
            result["prompt_change_pct"] = round(float(np.mean(text)), 2)
            result["noise_change_pct"] = round(float(np.mean(noise)), 2)
    a.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("[studio-check] " + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
