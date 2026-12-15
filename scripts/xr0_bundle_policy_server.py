"""Serve a Xiaomi XR-0 bundle (manifest "family": "xr0") for fr2_bundle_job.py, with the XR-0 runtime (Linux; WSL on a Windows PC).

Bundle folder: manifest.json, config.py, u8_stats.json, epoch=*-step=*.ckpt/checkpoint/mp_rank_00_model_states.pt, xr0/ (the mibot code).
The vision-language part is built from its config and filled from the checkpoint, so the separate Qwen weights are not needed.
Stops when stdin closes, so the model leaves the GPU even when the job is cancelled.
"""
import argparse
import json
import os
import runpy
import sys
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent


def stop_with_parent():
    while sys.stdin.buffer.read(1):
        pass
    os._exit(0)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--port", type=int, required=True)
    args = ap.parse_args()
    threading.Thread(target=stop_with_parent, daemon=True).start()
    dim = json.loads((args.bundle / "manifest.json").read_text(encoding="utf-8"))["state_dim"]
    os.environ["XR0_U8_LAYOUT"] = {46: "u8", 49: "twinbelt"}[dim]
    sys.path[:0] = [str(args.bundle / "xr0"), str(HERE)]

    import torch
    from mibot.models.VLM import qwen3vl
    from transformers import AutoConfig

    base = qwen3vl.Qwen3VLForConditionalGeneration

    @classmethod
    def from_config_only(cls, name, *_, **kwargs):
        return cls._from_config(AutoConfig.from_pretrained(name), torch_dtype=kwargs.get("dtype", torch.bfloat16),
                                attn_implementation="sdpa")

    base.from_pretrained = from_config_only
    sys.argv = ["xr0_u8_policy_server.py", "--model-dir", str(args.bundle), "--stats", str(args.bundle / "u8_stats.json"),
                "--host", "0.0.0.0", "--port", str(args.port)]
    runpy.run_path(str(HERE / "xr0_u8_policy_server.py"), run_name="__main__")


if __name__ == "__main__":
    main()
