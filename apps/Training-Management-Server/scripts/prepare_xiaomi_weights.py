"""Prepare the pinned official XR-0 checkpoint in Xiaomi's training format."""

import fcntl
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from transformers import AutoModel


def prepare(output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if output.is_file():
            return
        model = AutoModel.from_pretrained(
            "XiaomiRobotics/Xiaomi-Robotics-0-Pretrain",
            revision="50276c277f7d5c9b1a52fcecdea79045568c6916",
            trust_remote_code=True,
            # This CPU conversion only loads and saves tensors. MiBoT
            # rejects SDPA, so use its supported eager implementation.
            attn_implementation="eager",
            dtype=torch.bfloat16,
        )
        # Match tools/weight_convert.py in the pinned Xiaomi repository.
        checkpoint = {"module": {f"model.{key}": value for key, value in model.state_dict().items()}}
        with TemporaryDirectory(dir=output.parent) as tmp:
            staged = Path(tmp) / output.name
            torch.save(checkpoint, staged)
            staged.replace(output)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
