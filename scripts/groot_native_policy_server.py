"""Serve a native GR00T checkpoint (torch, no ONNX export) over the localhost Sim Test protocol, as groot_bundle_policy_server.py does for a bundle.

Run with STUDIO_GROOT_PYTHON on the training server; the simulator reaches it through an SSH tunnel (the socket stays on localhost).
"""
import argparse
import json
import socket
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wire import HOST, recv_msg, send_msg  # noqa: E402

TAG = "new_embodiment"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--dataset", type=Path, required=True, help="prepared GR00T dataset (meta/modality.json: joint slices, camera names)")
    ap.add_argument("--port", type=int, default=5573)
    a = ap.parse_args()
    import numpy as np
    import torch
    from export_groot_native import offline_tokenizer_fix

    offline_tokenizer_fix()
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.policy.gr00t_policy import Gr00tPolicy

    def read(path):
        return json.loads(path.read_text(encoding="utf-8"))

    modality = read(a.dataset / "meta/modality.json")
    cfg = read(a.checkpoint / "processor_config.json")["processor_kwargs"]["modality_configs"][TAG]
    views, lang = cfg["video"]["modality_keys"], cfg["language"]["modality_keys"][0]
    skeys, akeys = cfg["state"]["modality_keys"], cfg["action"]["modality_keys"]
    camera = {v: modality["video"][v]["original_key"].rsplit(".", 1)[-1] for v in views}
    dim = max(modality["action"][k]["end"] for k in akeys)
    policy = Gr00tPolicy(EmbodimentTag.NEW_EMBODIMENT, str(a.checkpoint), device="cuda:0")

    def infer(req):
        state, images = np.asarray(req["state"], np.float32), dict(zip(req["cam_names"], req["images"]))
        if state.shape != (dim,):
            raise ValueError(f"Expected {dim}-D state, got {state.shape}")
        act, _ = policy.get_action({
            "video": {v: np.asarray(images[camera[v]], np.uint8)[None, None] for v in views},
            "state": {k: state[modality["state"][k]["start"]:modality["state"][k]["end"]][None, None] for k in skeys},
            "language": {lang: [[req["task"]]]}})
        out = np.zeros((len(np.asarray(act[akeys[0]])[0]), dim), np.float32)
        for k in akeys:
            out[:, modality["action"][k]["start"]:modality["action"][k]["end"]] = np.asarray(act[k])[0]
        return out[:int(req.get("exec_steps") or len(out))]

    with socket.socket() as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((HOST, a.port))
        server.listen(1)
        print(f"[groot] {a.checkpoint} ready on {HOST}:{a.port}, views {camera}", flush=True)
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
                            send_msg(conn, {"ok": True, "policy_type": "groot_native", "device": "cuda", "state_dim": dim, "action_dim": dim})
                        elif cmd == "infer":
                            t0 = time.perf_counter()
                            try:
                                actions = infer(req)
                            except (KeyError, ValueError) as exc:
                                send_msg(conn, {"error": str(exc)})
                                continue
                            ms = 1000 * (time.perf_counter() - t0)
                            print(f"[groot] {ms:.0f} ms per chunk", flush=True)
                            send_msg(conn, {"actions": actions, "infer_ms": ms})
                        else:
                            raise ValueError(f"Unknown command: {cmd}")
                except (ConnectionError, OSError):
                    pass


if __name__ == "__main__":
    main()
