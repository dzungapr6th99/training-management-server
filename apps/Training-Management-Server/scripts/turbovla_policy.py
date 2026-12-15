"""TurboVLA (H-EmbodVis/TurboVLA, Apache-2.0) for the studio: train, serve and score, laid out like a LeRobot policy.

TurboVLA is a small VLA: DINOv3 ViT-B/16 (vision, fine-tuned) + frozen BERT (instruction) + 6 fusion layers + an
ACT-style action-chunk head, trained with a masked L1 loss. Not a LeRobot policy, so this module gives it the same
outside shape as one, and the app treats it like ACT / SmolVLA:

  train   same flags as `lerobot.scripts.lerobot_train` that the backend passes (`--dataset.root=...`, `--steps=...`,
          `--dataset.episodes=[...]`, `--output_dir=...`), same log lines (`step:.. loss:.. updt_s:.. data_s:..
          mem_gb:..`, read by the training summary, the loss curve and the GPU-hours preflight) and the same layout:
          `<output_dir>/checkpoints/<step>/pretrained_model/{config.json, model.safetensors, train_config.json}`.
          config.json has `type: turbovla` and LeRobot-style `input_features` / `output_features`, so the indexer reads
          the model's dims and cameras unchanged.
  serve   the sim wire protocol (wire.py), same flags as policy_server.py (which hands TurboVLA checkpoints over here).
  score   masked L1 on a validation set, for score_validation.py.

Needs a Python with lerobot, timm and the `turbovla` package (STUDIO_TURBOVLA_PYTHON); policy_server.py and
score_validation.py run under the training Python and relaunch themselves with it (`relaunch_if_needed`). The two
pretrained encoders come from a local folder (`--policy.weights_dir`, or STUDIO_TURBOVLA_WEIGHTS), holding
`bert-base-uncased/` and `dinov3-vitb16-pretrain-lvd1689m/` (DINOv3 is gated on Hugging Face under Meta's DINOv3
licence: each lab downloads it with its own account; it is not shipped with the repo).

Checkpoints leave out the frozen BERT (~420 MB): it is rebuilt from the weights folder on load.

Differences from the paper recipe, for one 12 GB GPU: fusion layers start from random weights (no GroundingDINO
init), batch 8 without gradient accumulation; LR 5e-5, warmup 10% then cosine to 10%. On SO-101 pick-orange
(LeIsaac teleop, 54 episodes) 20k steps took 2 h 40 min on an RTX 3060 at 4.6 GB, and passed 8/30 sim seeds where
ACT (30k steps) passed 5/30 (29/11).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

TYPE = "turbovla"
PYTHON_ENV = "STUDIO_TURBOVLA_PYTHON"
WEIGHTS_ENV = "STUDIO_TURBOVLA_WEIGHTS"
TEXT_MODEL = "bert-base-uncased"
VISION_MODEL = "dinov3-vitb16-pretrain-lvd1689m"
IMAGE_SIZE = 256
HORIZON = 16  # = the sims' exec steps (16 actions per call)
LR = 5e-5
# GroundingDINO's sub-sentence masks (TurboVLA's default) split a prompt at "." into phrases like "cat . dog .". Our
# instructions have no ".", so every token attended only to itself at position 0: the frozen BERT saw unrelated words
# ("row 4, column 1" equal to "row 1, column 4") and the policy ignored the item name (08/12 probe: swapping the item
# moved the predicted chunk by 0.003 rad against 0.1 rad of motion). Train reads the whole sentence; checkpoints keep
# what they were trained with (config.json), so old runs still serve as before.
TEXT_SUB_SENTENCE = False
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


# ------------------------------------------------------------------------------------------------ light helpers
def is_turbovla(path: str | Path) -> bool:
    """True when `path` (a pretrained_model folder) holds a TurboVLA checkpoint. Needs only the standard library."""
    try:
        return json.loads((Path(path) / "config.json").read_text(encoding="utf-8")).get("type") == TYPE
    except (OSError, ValueError, AttributeError):
        return False


def relaunch_if_needed(argv: list[str]) -> None:
    """Run `argv` (a script and its arguments) under STUDIO_TURBOVLA_PYTHON unless this Python can already import
    `turbovla`; exits with the child's code. Called by policy_server.py / score_validation.py before they load LeRobot."""
    try:
        import timm  # noqa: F401
        import turbovla  # noqa: F401
        return
    except ImportError:
        pass
    py = os.environ.get(PYTHON_ENV)
    if not py or not Path(py).is_file():
        sys.exit(f"[turbovla] TurboVLA checkpoint, but {PYTHON_ENV} is not set to a Python with turbovla + timm")
    if Path(py).resolve() == Path(sys.executable).resolve():
        sys.exit(f"[turbovla] {PYTHON_ENV} ({py}) cannot import turbovla / timm")
    sys.exit(subprocess.call([py, "-u", *argv]))


def _weights_dir(explicit: str | None, recorded: str | None = None) -> Path:
    for cand in (explicit, os.environ.get(WEIGHTS_ENV), recorded):
        if cand and (Path(cand) / VISION_MODEL).is_dir() and (Path(cand) / TEXT_MODEL).is_dir():
            return Path(cand)
    raise SystemExit(f"[turbovla] no weights folder with {TEXT_MODEL}/ and {VISION_MODEL}/ "
                     f"(--policy.weights_dir, {WEIGHTS_ENV}, or the one recorded in the checkpoint: {recorded})")


# ------------------------------------------------------------------------------------------------ model
def _patch_bert() -> None:
    """TurboVLA's BERT wrapper (from GroundingDINO) uses transformers-4 internals; the LeRobot venv has transformers 5.
    Same maths with the stock BertModel and a 4-D additive mask (checked equal to the original on transformers 4.56:
    max abs difference 0.0)."""
    import torch
    import turbovla.models.text_encoder as te
    from torch import nn
    from transformers.modeling_outputs import BaseModelOutputWithPoolingAndCrossAttentions

    if getattr(te.BertModelWarper, "_studio", False):
        return

    class BertModelWarperV5(nn.Module):
        _studio = True

        def __init__(self, bert_model):
            super().__init__()
            self.bert_model = bert_model
            self.config = bert_model.config

        def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None, **_):
            if attention_mask is None:
                attention_mask = torch.ones_like(input_ids)
            if attention_mask.dim() == 3:
                dtype = self.bert_model.embeddings.word_embeddings.weight.dtype
                mask = (1.0 - attention_mask[:, None, :, :].to(dtype)) * torch.finfo(dtype).min
            else:
                mask = attention_mask
            out = self.bert_model(input_ids=input_ids, attention_mask=mask, token_type_ids=token_type_ids,
                                  position_ids=position_ids, return_dict=True)
            return BaseModelOutputWithPoolingAndCrossAttentions(last_hidden_state=out.last_hidden_state,
                                                                pooler_output=out.pooler_output)

    te.BertModelWarper = BertModelWarperV5


def _build(tcfg: dict, weights: Path):
    """TurboVLA model from the `turbovla` section of config.json, encoders read from `weights`."""
    _patch_bert()
    from turbovla.models.configuration import TurboVLAConfig
    from turbovla.models.turbovla import TurboVLA

    cfg = TurboVLAConfig.from_mapping(tcfg)
    cfg.text.model_name_or_path = str(weights / TEXT_MODEL)
    cfg.vision.model_name_or_path = str(weights / VISION_MODEL)
    return TurboVLA(cfg)


def _frozen_keys(model) -> set[str]:
    return {k for k, p in model.named_parameters() if not p.requires_grad}


NORMALIZER_FILE = "policy_preprocessor_step_3_normalizer_processor.safetensors"


def _save(model, path: Path, config: dict, train_config: dict, stats: dict) -> None:
    """`stats`: dataset mean / std / min / max of state and action, also written as a LeRobot-named normaliser file so
    the static check (fingerprint vs the dataset, state variance) reads it like an ACT / SmolVLA checkpoint."""
    from safetensors.torch import save_file

    path.mkdir(parents=True, exist_ok=True)
    frozen = _frozen_keys(model)
    sd = {k: v.detach().contiguous().cpu() for k, v in model.state_dict().items() if k not in frozen}
    save_file(sd, str(path / "model.safetensors"))
    save_file(stats, str(path / NORMALIZER_FILE))
    (path / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (path / "train_config.json").write_text(json.dumps(train_config, indent=2), encoding="utf-8")


def load_policy(path: str | Path, weights_dir: str | None = None, device: str | None = None):
    """(model, config) of a saved checkpoint; frozen encoder weights come from the weights folder."""
    import torch
    from safetensors.torch import load_file

    path = Path(path)
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    model = _build(config["turbovla"], _weights_dir(weights_dir, config.get("weights_dir")))
    missing, unexpected = model.load_state_dict(load_file(str(path / "model.safetensors")), strict=False)
    stray = set(missing) - _frozen_keys(model)
    if stray or unexpected:
        raise SystemExit(f"[turbovla] checkpoint does not match the model: missing {sorted(stray)[:5]} "
                         f"unexpected {sorted(unexpected)[:5]}")
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    return model.to(dev).eval(), config


class Norm:
    """Dataset normalisation in config.json: state standardised (mean / std), actions min-max to [-1, 1]."""

    def __init__(self, n: dict):
        import torch

        self.s_mean = torch.tensor(n["state_mean"], dtype=torch.float32)
        self.s_std = torch.tensor(n["state_std"], dtype=torch.float32)
        self.a_min = torch.tensor(n["action_min"], dtype=torch.float32)
        self.a_max = torch.tensor(n["action_max"], dtype=torch.float32)

    def state(self, s):
        return (s - self.s_mean.to(s.device)) / (self.s_std.to(s.device) + 1e-6)

    def action(self, a):
        lo, hi = self.a_min.to(a.device), self.a_max.to(a.device)
        return (2 * (a - lo) / (hi - lo + 1e-6) - 1).clamp(-1, 1)

    def unaction(self, a):
        lo, hi = self.a_min.to(a.device), self.a_max.to(a.device)
        return (a.clamp(-1, 1) + 1) / 2 * (hi - lo + 1e-6) + lo


def _images(frames, size: int):
    """[B, V, 3, H, W] floats in 0..1 -> resized, ImageNet-normalised."""
    import torch
    import torch.nn.functional as F

    b, v = frames.shape[:2]
    x = F.interpolate(frames.flatten(0, 1).float(), size=(size, size), mode="bilinear", antialias=True,
                      align_corners=False).view(b, v, 3, size, size)
    mean = torch.tensor(MEAN, device=x.device).view(1, 1, 3, 1, 1)
    std = torch.tensor(STD, device=x.device).view(1, 1, 3, 1, 1)
    return (x - mean) / std


def _masked_l1(pred, target, pad):
    m = (~pad).unsqueeze(-1).float()
    per = (abs(pred.float() - target) * m).sum(dim=(1, 2)) / (m.sum(dim=(1, 2)) * target.shape[-1]).clamp_min(1.0)
    return per


def _augment(frames, state, aug: dict):
    """Training-only robustness to the F02 / F03 faults of the eval proxy (`src/services/eval_proxy.py`), per sample:
    box blur of radius 1..blur_max px (same filter as the proxy), Gaussian pixel noise of std U(0, noise_max) (0..1 scale),
    and Gaussian joint noise of std `state_noise` rad on the 7 arm joints (the gripper width is left as measured).
    `frames` [B, V, 3, H, W] floats in 0..1, `state` [B, S] raw. Off (all zero) by default."""
    import torch
    import torch.nn.functional as F

    b = frames.shape[0]
    dev = frames.device
    if aug.get("blur_p") and aug.get("blur_max"):
        radius = torch.randint(1, int(aug["blur_max"]) + 1, (b,), device=dev)
        radius = torch.where(torch.rand(b, device=dev) < aug["blur_p"], radius, torch.zeros_like(radius))
        for r in radius.unique().tolist():
            if r == 0:
                continue
            idx = (radius == r).nonzero(as_tuple=True)[0]
            x = frames[idx].flatten(0, 1).float()
            x = F.avg_pool2d(F.pad(x, (r, r, r, r), mode="replicate"), 2 * r + 1, stride=1)
            frames[idx] = x.view(len(idx), *frames.shape[1:]).to(frames.dtype)
    if aug.get("noise_p") and aug.get("noise_max"):
        on = (torch.rand(b, device=dev) < aug["noise_p"]).float() * torch.rand(b, device=dev) * aug["noise_max"]
        frames = (frames.float() + torch.randn_like(frames.float()) * on.view(b, 1, 1, 1, 1)).clamp(0, 1)
    if aug.get("state_noise"):
        on = (torch.rand(b, 1, device=dev) < aug.get("state_noise_p", 1.0)).float()
        noise = torch.randn_like(state) * aug["state_noise"] * on
        noise[:, 7:] = 0
        state = state + noise
    return frames, state


def _batch(batch, cams, norm: Norm, size: int, dev, aug: dict | None = None):
    frames = __import__("torch").stack([batch[k] for k in cams], dim=1).to(dev, non_blocking=True)
    raw_state = batch["observation.state"].to(dev, non_blocking=True)
    if aug:
        frames, raw_state = _augment(frames.float(), raw_state.float(), aug)
    state = norm.state(raw_state)
    act = norm.action(batch["action"].to(dev, non_blocking=True))
    return list(batch["task"]), _images(frames, size), state, act, batch["action_is_pad"].to(dev, non_blocking=True)


# ------------------------------------------------------------------------------------------------ train
def _train_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="turbovla_policy.py train", allow_abbrev=False)
    a = p.add_argument
    a("--dataset.repo_id", required=True)
    a("--dataset.root", required=True)
    a("--dataset.episodes", default=None, help="[0,1,2] like lerobot: train on these episodes only")
    a("--dataset.video_backend", default="pyav")
    a("--policy.path", default=None, help="continue from this TurboVLA pretrained_model folder (weights only)")
    a("--policy.weights_dir", default=None, help=f"folder with {TEXT_MODEL}/ and {VISION_MODEL}/")
    a("--policy.device", default="cuda")
    a("--policy.push_to_hub", default="false")  # accepted for lerobot parity; never pushes
    a("--policy.image_size", type=int, default=IMAGE_SIZE)
    a("--policy.horizon", type=int, default=HORIZON)
    a("--policy.lr", type=float, default=LR)
    a("--batch_size", type=int, default=8)
    a("--num_workers", type=int, default=4)
    a("--steps", type=int, required=True)
    a("--log_freq", type=int, default=200)
    a("--save_freq", type=int, default=10000)
    a("--save_checkpoint", default="true")
    a("--output_dir", required=True)
    a("--job_name", default=None)
    a("--seed", type=int, default=1000)
    a("--wandb.enable", default="false")
    a("--phase-plan", default=None, help="spec 009: phase_plan.json; samples with PhaseBalancedSampler")
    a("--aug.blur_p", type=float, default=0.0, help="share of samples box-blurred (radius 1..blur_max px)")
    a("--aug.blur_max", type=int, default=3)
    a("--aug.noise_p", type=float, default=0.0, help="share of samples with Gaussian pixel noise, std U(0, noise_max)")
    a("--aug.noise_max", type=float, default=0.08)
    a("--aug.state_noise", type=float, default=0.0, help="std (rad) of Gaussian noise on the arm joints of the state")
    a("--aug.state_noise_p", type=float, default=1.0, help="share of samples with joint noise")
    return p.parse_args(argv)


def _episodes(text: str | None) -> list[int] | None:
    if not text:
        return None
    return [int(x) for x in text.strip().strip("[]").split(",") if x.strip()]


def train(argv: list[str]) -> None:
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata

    a = vars(_train_args(argv))
    out = Path(a["output_dir"])
    if out.exists():  # like lerobot: never write into an existing run
        raise SystemExit(f"[turbovla] output_dir {out} already exists")
    save_ckpt = str(a["save_checkpoint"]).lower() != "false"
    torch.manual_seed(a["seed"])
    root, repo = Path(a["dataset.root"]), a["dataset.repo_id"]
    meta = LeRobotDatasetMetadata(repo_id=repo, root=root)
    cams = sorted(k for k in meta.features if k.startswith("observation.images."))
    state_dim = meta.features["observation.state"]["shape"][0]
    act_dim = meta.features["action"]["shape"][0]

    parent = None
    if a["policy.path"]:
        parent = json.loads((Path(a["policy.path"]) / "config.json").read_text(encoding="utf-8"))
        if parent.get("type") != TYPE:
            raise SystemExit(f"[turbovla] {a['policy.path']} is not a TurboVLA checkpoint")
        tcfg = parent["turbovla"]
        if [tcfg["action"]["state_dim"], tcfg["action"]["action_dim"], tcfg["vision"]["num_views"]] != \
                [state_dim, act_dim, len(cams)]:
            raise SystemExit("[turbovla] parent checkpoint and dataset differ in state / action dims or cameras")
        horizon, size = tcfg["action"]["horizon"], tcfg["vision"]["image_size"]
        # Read the instruction as one sentence (see TEXT_SUB_SENTENCE): a parent trained with GroundingDINO's sub-sentence
        # masks continues with whole-sentence text features, so its fusion layers re-learn on the new features.
        tcfg["text"]["sub_sentence_present"] = TEXT_SUB_SENTENCE
    else:
        horizon, size = a["policy.horizon"], a["policy.image_size"]
        from turbovla.models.configuration import (
            ActionHeadConfig,
            InteractionConfig,
            TextEncoderConfig,
            TurboVLAConfig,
            VisionEncoderConfig,
        )

        tcfg = TurboVLAConfig(
            text=TextEncoderConfig(model_name_or_path=TEXT_MODEL, frozen=True, sub_sentence_present=TEXT_SUB_SENTENCE),
            vision=VisionEncoderConfig(model_name_or_path=VISION_MODEL, image_size=size, num_views=len(cams),
                                       frozen=False, compute_precision="bf16_autocast"),
            interaction=InteractionConfig(),
            action=ActionHeadConfig(action_dim=act_dim, state_dim=state_dim, horizon=horizon),
        ).to_dict()
    weights = _weights_dir(a["policy.weights_dir"], (parent or {}).get("weights_dir"))

    episodes = _episodes(a["dataset.episodes"])
    ds = LeRobotDataset(repo_id=repo, root=root, episodes=episodes,
                        delta_timestamps={"action": [i / meta.fps for i in range(horizon)]},
                        video_backend=a["dataset.video_backend"])
    stats = meta.stats
    norm_d = {"state_mean": list(map(float, stats["observation.state"]["mean"])),
              "state_std": list(map(float, stats["observation.state"]["std"])),
              "action_min": list(map(float, stats["action"]["min"])),
              "action_max": list(map(float, stats["action"]["max"]))}
    norm = Norm(norm_d)
    stats_t = {f"{feat}.{f}": torch.as_tensor(stats[feat][f], dtype=torch.float32).flatten().contiguous()
               for feat in ("observation.state", "action") for f in ("mean", "std", "min", "max")}
    tasks = sorted(map(str, meta.tasks.index))
    n_eps = len(episodes) if episodes is not None else meta.total_episodes

    dev = torch.device(a["policy.device"] if torch.cuda.is_available() else "cpu")
    model = _build(tcfg, weights)
    if parent:
        from safetensors.torch import load_file

        model.load_state_dict(load_file(str(Path(a["policy.path"]) / "model.safetensors")), strict=False)
    model.to(dev).train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a["policy.lr"], weight_decay=1e-10)
    steps = a["steps"]
    warm = max(1, steps // 10)

    def lr_at(s: int) -> float:
        if s < warm:
            return (s + 1) / warm
        t = (s - warm) / max(1, steps - warm)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, t)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    sampler = None
    if a.get("phase_plan"):  # spec 009 US2: phase-balanced sampling, no repeated frame inside a batch
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from phase_sampler import PhaseBalancedSampler

        plan = json.loads(Path(a["phase_plan"]).read_text(encoding="utf-8"))
        sampler = PhaseBalancedSampler(meta.episodes["dataset_from_index"], meta.episodes["dataset_to_index"],
                                       episode_indices_to_use=episodes, shuffle=True, seed=a["seed"],
                                       absolute_to_relative_idx=getattr(ds, "absolute_to_relative_idx", None),
                                       plan=plan, batch_size=a["batch_size"])
        out.mkdir(parents=True, exist_ok=True)
        (out / "phase_report.json").write_text(json.dumps(sampler.report(steps, a["batch_size"]), indent=1),
                                               encoding="utf-8")
    loader = torch.utils.data.DataLoader(ds, batch_size=a["batch_size"], shuffle=sampler is None,
                                         sampler=sampler, num_workers=a["num_workers"],
                                         drop_last=True, persistent_workers=a["num_workers"] > 0,
                                         pin_memory=dev.type == "cuda")
    config = {
        "type": TYPE,
        "input_features": {"observation.state": {"type": "STATE", "shape": [state_dim]},
                           **{k: {"type": "VISUAL", "shape": [3, *meta.features[k]["shape"][:2]]} for k in cams}},
        "output_features": {"action": {"type": "ACTION", "shape": [act_dim]}},
        "chunk_size": horizon, "n_action_steps": horizon, "image_size": size,
        "tasks": tasks, "normalization": norm_d, "weights_dir": str(weights), "turbovla": tcfg,
        "source": "H-EmbodVis/TurboVLA (Apache-2.0); DINOv3 weights under Meta's DINOv3 licence",
    }
    aug = {k: a[f"aug.{k}"] for k in ("blur_p", "blur_max", "noise_p", "noise_max", "state_noise", "state_noise_p")}
    aug = aug if (aug["blur_p"] or aug["noise_p"] or aug["state_noise"]) else None
    train_config = {"dataset": {"repo_id": repo, "root": str(root), "episodes": episodes}, "steps": steps, "augment": aug,
                    "batch_size": a["batch_size"], "seed": a["seed"], "job_name": a["job_name"],
                    "policy": {"type": TYPE, "path": a["policy.path"], "lr": a["policy.lr"]}}
    n_total = sum(p.numel() for p in model.parameters())
    print(f"[turbovla] dataset {repo}: {n_eps} episodes, {len(ds)} frames, cams {cams}, state {state_dim}, "
          f"action {act_dim}; params {n_total / 1e6:.1f}M (trainable {sum(p.numel() for p in params) / 1e6:.1f}M); "
          f"init {a['policy.path'] or 'pretrained encoders, fusion + head from scratch'}", flush=True)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    step, losses, grads, upd, dat = 0, [], [], [], []
    t_data = time.perf_counter()
    while step < steps:
        for batch in loader:
            t0 = time.perf_counter()
            dat.append(t0 - t_data)
            text, imgs, state, act, pad = _batch(batch, cams, norm, size, dev, aug)
            loss = _masked_l1(model(text, imgs, state), act, pad).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            step += 1
            losses.append(loss.item())
            grads.append(float(gn))
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t_data = time.perf_counter()
            upd.append(t_data - t0)
            if step % a["log_freq"] == 0 or step == steps:
                smpl = step * a["batch_size"]
                mem = torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else 0.0
                # lerobot's log line: the backend's summary, loss curve and preflight parse these fields
                print(f"step:{step} smpl:{smpl} ep:{smpl * n_eps / max(1, len(ds)):.0f} epch:{smpl / max(1, len(ds)):.2f} "
                      f"loss:{sum(losses) / len(losses):.4f} grdn:{sum(grads) / len(grads):.3f} "
                      f"lr:{sched.get_last_lr()[0]:.1e} updt_s:{sum(upd) / len(upd):.3f} "
                      f"data_s:{sum(dat) / len(dat):.3f} mem_gb:{mem:.2f}", flush=True)
                losses, grads, upd, dat = [], [], [], []
            if save_ckpt and (step % a["save_freq"] == 0 or step == steps):
                _save(model, out / "checkpoints" / f"{step:06d}" / "pretrained_model", config,
                      {**train_config, "step": step}, stats_t)
                print(f"[turbovla] checkpoint {step:06d} saved", flush=True)
            if step >= steps:
                break
    out.mkdir(parents=True, exist_ok=True)
    print(f"[turbovla] done: {steps} steps", flush=True)


# ------------------------------------------------------------------------------------------------ serve
class Server:
    """Inference for the sim wire protocol, mirroring training preprocessing."""

    def __init__(self, checkpoint: str, n_action_steps: int = 0):
        import torch

        self.model, self.cfg = load_policy(checkpoint)
        self.dev = next(self.model.parameters()).device
        self.norm = Norm(self.cfg["normalization"])
        self.keys = [k for k in self.cfg["input_features"] if k.startswith("observation.images.")]
        self.size = int(self.cfg["image_size"])
        self.n = min(int(n_action_steps or self.cfg["n_action_steps"]), int(self.cfg["chunk_size"]))
        tasks = self.cfg.get("tasks") or []
        # one training sentence: always use it (the sims send their own wording); several: use the client's
        self.task = tasks[0] if len(tasks) == 1 else None
        self.state_dim = self.cfg["input_features"]["observation.state"]["shape"][0]
        self.action_dim = self.cfg["output_features"]["action"]["shape"][0]
        self.torch = torch
        print(f"[server] checkpoint={checkpoint} type={TYPE} device={self.dev} image_keys={self.keys} "
              f"chunk={self.cfg['chunk_size']} n_action_steps={self.n} task={self.task or '<from request>'!r}",
              flush=True)

    def infer(self, req: dict):
        import numpy as np

        torch = self.torch
        names = req.get("cam_names") or []
        by_name = {f"observation.images.{n}": img for n, img in zip(names, req["images"])}
        imgs = [by_name[k] for k in self.keys] if all(k in by_name for k in self.keys) else req["images"][: len(self.keys)]
        frames = torch.stack([torch.from_numpy(np.ascontiguousarray(i)).permute(2, 0, 1) for i in imgs])[None]
        x = _images(frames.to(self.dev).float() / 255.0, self.size)
        s = self.norm.state(torch.as_tensor(np.asarray(req["state"], np.float32), device=self.dev))[None]
        text = self.task or str(req.get("task") or "")
        with torch.inference_mode():
            pred = self.model([text], x, s).float()[0]
        return self.norm.unaction(pred)[: self.n].cpu().numpy().astype(np.float32)

    def info(self) -> dict:
        cuda = self.dev.type == "cuda"
        torch = self.torch
        return {"ok": True, "policy_type": TYPE, "image_keys": self.keys, "n_action_steps": self.n,
                "state_dim": self.state_dim, "action_dim": self.action_dim, "uses_task": self.task is None,
                "vram_gib": round(torch.cuda.memory_allocated() / 2**30, 3) if cuda else 0.0,
                "vram_peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3) if cuda else 0.0}


def serve(argv: list[str]) -> None:
    import socket

    import numpy as np

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from wire import HOST, PORT, recv_msg, send_msg

    p = argparse.ArgumentParser(prog="turbovla_policy.py serve")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--port", type=int, default=PORT)
    p.add_argument("--n-action-steps", type=int, default=0)
    p.add_argument("--selftest", action="store_true")
    args, ignored = p.parse_known_args(argv)  # policy_server.py flags for other policies (noise, RTC) do not apply
    if ignored:
        print(f"[server] ignoring flags that do not apply to TurboVLA: {ignored}", flush=True)
    srv_policy = Server(args.checkpoint, args.n_action_steps)
    if args.selftest:
        req = {"state": np.zeros(srv_policy.state_dim, np.float32), "task": "pick up the red cube",
               "images": [np.random.randint(0, 255, (256, 256, 3), np.uint8) for _ in srv_policy.keys]}
        for i in range(3):
            t = time.perf_counter()
            out = srv_policy.infer(req)
            print(f"[selftest] run {i}: actions {out.shape} in {1000 * (time.perf_counter() - t):.0f} ms; "
                  f"first={np.round(out[0], 3)}")
        print(f"[selftest] peak VRAM {srv_policy.info()['vram_peak_gib']:.2f} GiB")
        return
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((HOST, args.port))
    srv.listen(1)
    print(f"[server] listening on {HOST}:{args.port}", flush=True)
    while True:
        conn, addr = srv.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        print(f"[server] client {addr} connected", flush=True)
        try:
            while True:
                req = recv_msg(conn)
                cmd = req.get("cmd", "infer")
                if cmd == "infer":
                    t = time.perf_counter()
                    actions = srv_policy.infer(req)
                    ms = 1000 * (time.perf_counter() - t)
                    send_msg(conn, {"actions": actions, "infer_ms": ms, "ms": ms})
                elif cmd == "reset":
                    send_msg(conn, {"ok": True})
                elif cmd == "info":
                    send_msg(conn, srv_policy.info())
        except (ConnectionError, OSError) as e:
            print(f"[server] client disconnected: {e}", flush=True)
        finally:
            conn.close()


# ------------------------------------------------------------------------------------------------ score
def val_loss(path, root, repo_id, episodes, stride, batch, device) -> tuple[float, int]:
    """Masked L1 of the normalised action chunk (the training loss) on every `stride`-th validation frame."""
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
    from torch.utils.data import DataLoader, Subset

    model, cfg = load_policy(path, device=device)
    dev = next(model.parameters()).device
    meta = LeRobotDatasetMetadata(repo_id, root=root)
    ds = LeRobotDataset(repo_id, root=root, episodes=episodes, video_backend="pyav",
                        delta_timestamps={"action": [i / meta.fps for i in range(int(cfg["chunk_size"]))]})
    cams = [k for k in cfg["input_features"] if k.startswith("observation.images.")]
    norm, size = Norm(cfg["normalization"]), int(cfg["image_size"])
    dl = DataLoader(Subset(ds, list(range(0, len(ds), stride))), batch_size=batch, shuffle=False, num_workers=2)
    total, n = 0.0, 0
    with torch.inference_mode():
        for b in dl:
            text, imgs, state, act, pad = _batch(b, cams, norm, size, dev)
            per = _masked_l1(model(text, imgs, state), act, pad)
            total += per.sum().item()
            n += len(per)
    del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return total / max(n, 1), n


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    cmd, rest = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 1 else ("", [])
    if cmd == "train":
        train(rest)
    elif cmd == "serve":
        serve(rest)
    else:
        sys.exit("usage: turbovla_policy.py {train|serve} [args]  (scoring: score_validation.py)")
