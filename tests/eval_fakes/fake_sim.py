"""Sim giả (giao thức wire.py) cho test / báo cáo minh họa của spec 003. Không phải mô phỏng thật.

Tham số như sim thật (`--port --episodes --seed --exec-steps --episode-seconds --results-json [--perturb-json]
[--split] [--level]`) + `--task pallet|dual`, `--steps K`, `--die-after N` (test: thoát giữa chừng). Mỗi episode:
`reset{seed}`, K lần `infer` (ảnh / trạng thái / câu lệnh gốc; bộ chèn nhiễu thật làm nhiễu trên đường đi). Xác suất
thành công tính từ giá trị nhiễu của episode (cùng hàm lấy mẫu với bộ chèn → cùng giá trị) theo vị trí so với dải train /
OOD, trọng số riêng mỗi yếu tố, cộng split / level / ngôn ngữ. Ghi một dòng JSONL mỗi episode như sim demo.
"""

from __future__ import annotations

import argparse
import json
import math
import socket
import time

import numpy as np
from fake_common import recv_msg, ref_image, send_msg, task_text

from src.services.eval_protocol import load_protocol, sample, u_of

ap = argparse.ArgumentParser()
ap.add_argument("--headless", action="store_true")
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--episodes", type=int, default=1)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--exec-steps", type=int, default=8)
ap.add_argument("--episode-seconds", type=float, default=10)
ap.add_argument("--results-json", default="")
ap.add_argument("--perturb-json", default="")
ap.add_argument("--split", default="train")
ap.add_argument("--level", type=int, default=1)
ap.add_argument("--task", default="pallet")
ap.add_argument("--steps", type=int, default=3)
ap.add_argument("--die-after", type=int, default=0)
args, _ = ap.parse_known_args()

WEIGHT = {"image_noise": 0.5, "image_blur": 0.6, "image_brightness": 1.0, "image_color_shift": 0.45,
          "image_shift": 0.9, "obs_noise": 0.7, "action_noise": 0.55, "action_delay": 1.1, "light_intensity": 0.9,
          "light_color_temp": 0.35, "camera_pose": 1.2, "part_friction": 0.7, "part_mass": 1.0}
SPLIT = {"heldout_color": 0.62, "heldout_shape": 0.5, "wide": 0.66}
LANG = {"train": 1.0, "heldout": 0.88, "empty": 0.75, "vi": 0.6}
PERTURB = json.load(open(args.perturb_json, encoding="utf-8")) if args.perturb_json else None
PROTOCOL = load_protocol({"pallet": "humanoid_pallet", "dual": "dual_orca_pick"}[args.task])
IMGS = [ref_image(c) for c in range(3)]


def factor_penalty(seed: int) -> tuple[float, dict]:
    """Nhân tử thành công từ mọi yếu tố liên tục: trong dải train trừ nhẹ theo khoảng cách tới giá trị chuẩn, ra ngoài
    trừ mạnh theo khoảng cách vào dải OOD."""
    modes = {n: f["mode"] for n, f in ((PERTURB or {}).get("factors") or {}).items()}
    p, applied = 1.0, {}
    for f in PROTOCOL.factors:
        mode = modes.get(f.name, "nominal")
        if mode == "nominal":
            continue
        v = sample(f, mode, seed)
        u, u0 = u_of(f, v), u_of(f, f.nominal)
        if f.sides == "one":
            d, t = max(0.0, u - 0.75) / 0.25, min(u, 0.75) / 0.75
        else:
            d, t = max(0.0, 0.25 - u, u - 0.75) / 0.25, min(abs(u - u0), 0.5) / 0.5
        p *= math.exp(-WEIGHT.get(f.name, 0.8) * (0.12 * t + 0.9 * d))
        applied[f.name] = round(v, 4)
    return p, applied


sock = socket.create_connection(("127.0.0.1", args.port))
send_msg(sock, {"cmd": "info"})
recv_msg(sock)
out = open(args.results_json, "a", encoding="utf-8") if args.results_json else None
lang = ((PERTURB or {}).get("language") or {}).get("mode", "train")
for i in range(args.episodes):
    if args.die_after and i >= args.die_after:
        raise SystemExit(3)
    seed = args.seed + i
    t0 = time.time()
    send_msg(sock, {"cmd": "reset", "seed": seed})
    recv_msg(sock)
    task = task_text(args.task, seed)
    for _ in range(args.steps):
        send_msg(sock, {"cmd": "infer", "state": np.zeros(16, np.float32), "images": IMGS,
                        "cam_names": ["camera1", "camera2", "camera3"], "task": task, "exec_steps": args.exec_steps})
        recv_msg(sock)
    pen, applied = factor_penalty(seed)
    p = 0.92 * pen * SPLIT.get(args.split, 1.0) * (0.8 if args.level >= 2 else 1.0) * LANG.get(lang, 1.0)
    ok = float(np.random.default_rng([seed, 99]).random()) < p
    if out:
        out.write(json.dumps({"seed": seed, "success": bool(ok), "p": round(p, 4), "seconds": round(time.time() - t0, 3),
                              "task": task, "rejected_layouts": 0,
                              "dr": {"perturb": {"applied": applied, "suite": (PERTURB or {}).get("suite")}}}) + "\n")
        out.flush()
sock.close()
