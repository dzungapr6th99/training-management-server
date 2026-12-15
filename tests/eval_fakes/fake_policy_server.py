"""Policy server giả (giao thức wire.py) cho test / báo cáo minh họa của spec 003.

`--checkpoint X --port P [--action-dim A]`. Trả chunk hành động 0; ghi lại mỗi `infer` nhận được (câu lệnh, độ sáng
trung bình ảnh camera 1, trạng thái) vào `<checkpoint>.infer.jsonl` để test kiểm bộ chèn nhiễu đã làm gì.
"""

from __future__ import annotations

import argparse
import json
import socket
import threading

import numpy as np
from fake_common import N_ACTION_STEPS, recv_msg, send_msg

ap = argparse.ArgumentParser()
ap.add_argument("--checkpoint", default="fake")
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--action-dim", type=int, default=16)
args, _ = ap.parse_known_args()
LOCK = threading.Lock()


def serve(conn: socket.socket) -> None:
    with conn:
        while True:
            try:
                req = recv_msg(conn)
            except (ConnectionError, OSError):
                return
            cmd = req.get("cmd", "infer")
            if cmd == "info":
                send_msg(conn, {"ok": True, "policy_type": "fake", "image_keys": ["camera1", "camera2", "camera3"]})
            elif cmd == "reset":
                send_msg(conn, {"ok": True})
            else:
                img = np.asarray(req["images"][0], np.float32)
                rec = {"task": str(req.get("task", "")), "img_mean": round(float(img.mean()), 3),
                       "state_abs": round(float(np.abs(np.asarray(req["state"], np.float32)).mean()), 5)}
                with LOCK, open(f"{args.checkpoint}.infer.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                send_msg(conn, {"actions": np.zeros((N_ACTION_STEPS, args.action_dim), np.float32), "infer_ms": 1.0})


srv = socket.socket()
srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
srv.bind(("127.0.0.1", args.port))
srv.listen(4)
while True:
    c, _ = srv.accept()
    threading.Thread(target=serve, args=(c,), daemon=True).start()
