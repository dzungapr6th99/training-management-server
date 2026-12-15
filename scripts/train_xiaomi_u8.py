"""Launch the official XR-0 trainer on prepared Yellowarm + ORCA (U8) annotations with 46-wide actions."""

import argparse
from importlib import import_module
from pathlib import Path

import mibot.data.datasets.json_dataset as json_dataset
import mibot.utils.io as xr0_io
import numpy as np
import torch
from decord import VideoReader
from mibot.utils.io import normalize_action
from PIL import Image
from train_xiaomi_franka import run
from xr0_u8 import DIM, HORIZON


def u8_sample(self, index):
    sample = self.samples[index]
    trajectory = self._read_json(sample["file"])
    frame = sample["frame_index"]
    state = np.asarray(trajectory["proprios"]["u8_joints"][frame], dtype=np.float32)
    targets = np.asarray(trajectory["actions"]["u8_joints"][frame:frame + self.action_length], dtype=np.float32)
    if targets.shape != (self.action_length, DIM):
        raise ValueError(f"Incomplete U8 action window in {sample['file']} at frame {frame}")
    prompt = self._prompt(trajectory)
    images = []
    for key in prompt["images"]:  # "observations.<camera>", in prompt order
        video, = trajectory["observations"][key.split(".", 1)[1]]
        images.append(Image.fromarray(VideoReader(video["path"], num_threads=2)[video["start"] + frame].asnumpy()))
    return {"messages": self._messages(prompt["conversations"], self._augment(images)),
            "action": torch.from_numpy(normalize_action(targets - state, self.mean, self.std)),
            "action_mask": torch.ones((self.action_length, DIM), dtype=torch.int32),
            "state": torch.from_numpy(state[None])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xr0-repo", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--freeze-vlm", action="store_true",
                        help="train only the DiT and projections (like GR00T's Act DiT mode); fits one GPU")
    args, trainer_args = parser.parse_known_args()
    if args.freeze_vlm:
        runner = import_module("mibot.models.runner.base_runner").BaseRunner
        configure = runner.configure_model

        def configure_frozen(self, *a, **kw):
            result = configure(self, *a, **kw)  # builds XR0 and loads the pretrained weights
            for param in self.model.vlm.parameters():
                param.requires_grad_(False)
            trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            print(f"[xr0-u8] VLM frozen; {trainable / 1e6:.0f} M trainable parameters", flush=True)
            return result

        runner.configure_model = configure_frozen
    # XR-0 checks mean/std against its 32 native slots; the U8 model is 46 wide.
    for module in (xr0_io, json_dataset):
        for name in ("ACTION_DIM", "STATE_DIM"):
            if hasattr(module, name):
                setattr(module, name, DIM)
    run(args.xr0_repo, args.prepared, "u8_stats.json", u8_sample, trainer_args,
        extra_args=[f"model.params.model.action_shape=[{HORIZON},{DIM}]",
                    f"model.params.model.state_shape=[1,{DIM}]"])


if __name__ == "__main__":
    main()
