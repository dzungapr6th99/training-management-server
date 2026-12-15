"""Launch the official XR-0 trainer with the prepared Franka dataset adapter."""

import argparse
import json
import os
import runpy
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import torch
from decord import VideoReader
from mibot.data.datasets.json_dataset import JsonDataset
from mibot.utils.io import normalize_action
from PIL import Image


def franka_sample(self, index):
    sample = self.samples[index]
    trajectory = self._read_json(sample["file"])
    frame = sample["frame_index"]
    state = np.asarray(trajectory["proprios"]["franka_joint_gripper"][frame], dtype=np.float32)
    stop = frame + self.action_length
    targets = np.asarray(trajectory["actions"]["franka_joint_gripper"][frame:stop], dtype=np.float32)
    if targets.shape != (self.action_length, 8):
        raise ValueError(f"Incomplete Franka action window in {sample['file']} at frame {frame}")
    slots = [7, 8, 9, 10, 11, 12, 13, 6]
    action = np.zeros((self.action_length, 32), dtype=np.float32)
    mask = np.zeros(action.shape, dtype=np.int32)
    packed_state = np.zeros((1, 32), dtype=np.float32)
    action[:, slots] = targets - state
    mask[:, slots] = 1
    packed_state[:, slots] = state
    prompt = self._prompt(trajectory)
    images = []
    for camera in ("front", "wrist"):
        video, = trajectory["observations"][camera]
        image = VideoReader(video["path"], num_threads=2)[video["start"] + frame]
        images.append(Image.fromarray(image.asnumpy()))
    return {"messages": self._messages(prompt["conversations"], self._augment(images)),
            "action": torch.from_numpy(normalize_action(action, self.mean, self.std)),
            "action_mask": torch.from_numpy(mask),
            "state": torch.from_numpy(packed_state)}


def run(xr0_repo, prepared, stats_name, sample, trainer_args, optimizer_smoke=False, extra_args=()):
    """Start the official XR-0 trainer on prepared annotations, with `sample` as JsonDataset.__getitem__."""
    stats = json.loads((prepared / stats_name).read_text(encoding="utf-8"))
    annotations = prepared.resolve() / "data" / "json"
    if len(list(annotations.glob("*.json"))) != stats["episodes"]:
        raise ValueError(f"Incomplete annotations in {annotations}")
    train = xr0_repo.resolve() / "tools" / "train.py"
    work_dir = prepared.resolve() / "runtime"
    # The upstream trainer also dumps a copy to ./assets/config.py.
    (work_dir / "assets").mkdir(parents=True, exist_ok=True)
    os.chdir(work_dir)
    JsonDataset.__getitem__ = sample
    # The Studio image uses PyTorch SDPA for the trainer's Qwen backbone.
    xr0 = import_module("mibot.models.VLA.XR0")

    class StudioQwen(xr0.Qwen3VLForConditionalGeneration):
        @classmethod
        def from_pretrained(cls, *model_args, **kwargs):
            kwargs["attn_implementation"] = "sdpa"
            return super().from_pretrained(*model_args, **kwargs)

    xr0.Qwen3VLForConditionalGeneration = StudioQwen
    os.environ.setdefault("WANDB_MODE", "disabled")
    # XR-0 logs its loss only to wandb (disabled here): print it in the dict form Studio's loss chart reads.
    runner = import_module("mibot.models.runner.base_runner").BaseRunner
    training_step = runner.training_step

    def logged_step(self, *step_args, **step_kwargs):
        result = training_step(self, *step_args, **step_kwargs)
        step = self.global_step
        if step % 20 == 0 and self.global_rank == 0:
            loss = result["loss"] if isinstance(result, dict) else result
            optimizers = self.trainer.optimizers
            lr = optimizers[0].param_groups[0]["lr"] if optimizers else float("nan")
            print({"loss": round(float(loss), 6), "learning_rate": lr, "step": step}, flush=True)
        return result

    runner.training_step = logged_step
    # Upstream keeps save_last=True: a second ~21 GB copy at every save, written to the Studio HDD. The step
    # checkpoints already hold the same state, so drop the duplicate.
    from lightning.pytorch.callbacks import ModelCheckpoint

    checkpoint_init = ModelCheckpoint.__init__

    def checkpoint_without_last(self, *ckpt_args, **ckpt_kwargs):
        ckpt_kwargs["save_last"] = False
        checkpoint_init(self, *ckpt_args, **ckpt_kwargs)

    ModelCheckpoint.__init__ = checkpoint_without_last
    if optimizer_smoke:
        import lightning
        from lightning.pytorch.callbacks import ModelCheckpoint

        class OptimizerSmokeTrainer(lightning.Trainer):
            def __init__(self, *trainer_args, callbacks=None, **kwargs):
                super().__init__(
                    *trainer_args,
                    callbacks=[cb for cb in (callbacks or []) if not isinstance(cb, ModelCheckpoint)],
                    enable_checkpointing=False,
                    **kwargs,
                )

            def fit(self, *fit_args, **kwargs):
                super().fit(*fit_args, **kwargs)
                if self.global_step != 1:
                    raise RuntimeError(f"Expected one completed optimizer step, got {self.global_step}")
                print("[xr0-smoke] One optimizer step completed", flush=True)

        lightning.Trainer = OptimizerSmokeTrainer
    # Hydra's upstream recipe supplies loader defaults. Override the annotations
    # and normalization with the prepared data before starting its trainer.
    data = "data.params.train_datasets"
    sys.argv = [str(train), "data=earphone", *trainer_args, *extra_args,
                f"{data}.train_path={json.dumps([str(annotations)])}",
                f"{data}.mean={json.dumps(stats['mean'], separators=(',', ':'))}",
                f"{data}.std={json.dumps(stats['std'], separators=(',', ':'))}"]
    runpy.run_path(str(train), run_name="__main__")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xr0-repo", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--optimizer-smoke", action="store_true")
    args, trainer_args = parser.parse_known_args()
    run(args.xr0_repo, args.prepared, "franka_stats.json", franka_sample, trainer_args, args.optimizer_smoke)


if __name__ == "__main__":
    main()
