"""Serve a Yellowarm + ORCA (U8) XR-0 checkpoint over the Sim Test socket protocol (shop2_sim.py --port).

Run with the XR-0 runtime (STUDIO_XIAOMI_PYTHON, PYTHONPATH=<xr0 repo>) on a GPU. The request carries the 46-D state,
the head image and the task; the reply carries absolute 46-D joint targets (state + denormalized delta chunk).
"""

import argparse
import json
import socket
import time
from importlib import import_module
from pathlib import Path

import numpy as np
import torch
from mmengine import Config
from PIL import Image
from wire import HOST, recv_msg, send_msg
from xr0_u8 import CAMERA, DIM, HORIZON, prompt

ACTION_EPS = 1e-6  # mibot.utils.io.ACTION_EPS
PROCESSOR = "Qwen/Qwen3-VL-4B-Instruct"  # hardcoded the same way in XR-0's collate and client


def load_model(model_dir, checkpoint, device):
    """mibot/server/deploy.py load_model, with the SDPA backbone the Studio trainer used."""
    xr0 = import_module("mibot.models.VLA.XR0")

    class StudioQwen(xr0.Qwen3VLForConditionalGeneration):
        @classmethod
        def from_pretrained(cls, *model_args, **kwargs):
            kwargs["attn_implementation"] = "sdpa"
            return super().from_pretrained(*model_args, **kwargs)

    xr0.Qwen3VLForConditionalGeneration = StudioQwen
    from mibot.models import MIMODEL

    cfg = Config.fromfile(str(model_dir / "config.py"))
    shape = list(cfg.model.params.model.get("action_shape", []))
    if shape != [HORIZON, DIM]:
        raise ValueError(f"Checkpoint action_shape {shape} is not the U8 [{HORIZON}, {DIM}]")
    model = MIMODEL.build(cfg.model.params.model).to(torch.bfloat16)
    ckpt = torch.load(model_dir / checkpoint / "checkpoint" / "mp_rank_00_model_states.pt", map_location="cpu")
    weights = {key[len("model."):]: value for key, value in ckpt["module"].items() if key.startswith("model.")}
    model.load_state_dict(weights, assign=True)
    return model.eval().to(device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True,
                        help="<run output>/project_xr0/<run name>: holds config.py and last.ckpt")
    parser.add_argument("--checkpoint", default="",
                        help="checkpoint folder inside --model-dir (default: the highest epoch=*-step=*.ckpt)")
    parser.add_argument("--stats", type=Path, required=True, help="u8_stats.json from prepare_xiaomi_u8_data.py")
    parser.add_argument("--host", default=HOST, help="0.0.0.0 when the sim runs on another machine")
    parser.add_argument("--port", type=int, default=5560)
    args = parser.parse_args()
    from mibot.data.datasets.json_dataset import JsonDataset
    from mibot.utils.io import resize_image
    from transformers import AutoProcessor

    device = "cuda:0"
    stats = json.loads(args.stats.read_text(encoding="utf-8"))
    mean = torch.tensor(stats["mean"], dtype=torch.float32, device=device)
    std = torch.tensor(stats["std"], dtype=torch.float32, device=device)
    if mean.shape != (HORIZON, DIM) or std.shape != mean.shape:
        raise ValueError(f"Unexpected U8 stats shape {tuple(mean.shape)}")
    cameras = stats.get("cameras") or [CAMERA]  # run shop2_sim.py with --agent-cameras in this order
    print(f"[xr0-u8] views: {','.join(cameras)}", flush=True)
    processor = AutoProcessor.from_pretrained(PROCESSOR)
    processor.tokenizer.padding_side = "right"
    checkpoint = args.checkpoint or max((p.name for p in args.model_dir.glob("*step=*.ckpt")),
                                        key=lambda name: int(name.rsplit("step=", 1)[1].split(".")[0]))
    print(f"[xr0-u8] checkpoint {checkpoint}", flush=True)
    model = load_model(args.model_dir, checkpoint, device)

    @torch.no_grad()
    def infer(request):
        state = np.asarray(request["state"], dtype=np.float32)
        if state.shape != (DIM,):
            raise ValueError(f"Expected {DIM}-D state, got {state.shape}")
        frames = dict(zip(request["cam_names"], request["images"]))
        images = [resize_image(Image.fromarray(np.asarray(frames[camera], dtype=np.uint8)), factor=32, max_pixels=90000)
                  for camera in cameras]
        # The same conversation as training: JsonDataset._prompt adds ' /no_cot' and the '<cot></cot>' answer.
        turns = JsonDataset._prompt({"instruction": {"general": [prompt(request["task"], cameras)]}})["conversations"]
        batch = processor.apply_chat_template([JsonDataset._messages(turns, images)], tokenize=True,
                                              return_dict=True, return_tensors="pt", padding=True,
                                              images_kwargs={"do_resize": False})
        batch = {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in batch.items()}
        batch["state"] = torch.from_numpy(state).to(device).view(1, 1, DIM)
        batch["action"] = torch.zeros((1, HORIZON, DIM), device=device, dtype=torch.bfloat16)
        batch["action_mask"] = torch.ones((1, HORIZON, DIM), device=device, dtype=torch.int32)
        delta = model.generate(batch)[0].float() * (std + ACTION_EPS) + mean
        actions = state[None] + delta.cpu().numpy()
        return actions[:max(1, int(request.get("exec_steps") or HORIZON))]

    with socket.socket() as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((args.host, args.port))
        server.listen(1)
        print(f"[xr0-u8] {args.model_dir.name} ready on {args.host}:{args.port}", flush=True)
        while True:
            conn, _ = server.accept()
            with conn:
                try:
                    while True:
                        req = recv_msg(conn)
                        cmd = req.get("cmd", "infer")
                        if cmd == "reset":
                            if req.get("seed") is not None:
                                torch.manual_seed(int(req["seed"]))
                            send_msg(conn, {"ok": True})
                        elif cmd == "info":
                            send_msg(conn, {"ok": True, "policy_type": "xr0_u8", "device": device,
                                            "state_dim": DIM, "action_dim": DIM})
                        elif cmd == "infer":
                            start = time.perf_counter()
                            try:
                                actions = infer(req)
                            except (KeyError, ValueError) as exc:
                                send_msg(conn, {"error": str(exc)})
                                continue
                            ms = 1000 * (time.perf_counter() - start)
                            print(f"[xr0-u8] {ms:.0f} ms per chunk", flush=True)
                            send_msg(conn, {"actions": actions.astype(np.float32), "infer_ms": ms})
                        else:
                            raise ValueError(f"Unknown command: {cmd}")
                except (ConnectionError, OSError):
                    pass


if __name__ == "__main__":
    main()
