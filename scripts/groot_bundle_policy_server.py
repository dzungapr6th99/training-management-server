"""Serve a native GR00T ONNX bundle over the localhost Sim Test protocol."""

import argparse
import json
import socket
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from export_groot_native import formal
from tokenizers import Tokenizer
from wire import HOST, recv_msg, send_msg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True, help="directory containing the unpacked bundle")
    parser.add_argument("--port", type=int, default=5560)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto",
                        help="auto (user 2026-12-11): CUDA when onnxruntime-gpu and a GPU are there, else CPU")
    parser.add_argument("--cpu-stages", default="", help="comma list of encoder, denoise, decode to keep on the CPU (model + Isaac Sim "
                        "do not always fit in 16 GB together)")
    args = parser.parse_args()
    manifest = json.loads((args.bundle / "manifest.json").read_text(encoding="utf-8"))
    runtime = json.loads((args.bundle / "groot.json").read_text(encoding="utf-8"))
    tokenizer = Tokenizer.from_file(str(args.bundle / "tokenizer.json"))
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    options.intra_op_num_threads = args.threads
    options.enable_cpu_mem_arena = False
    providers = ["CPUExecutionProvider"]
    if args.device != "cpu" and "CUDAExecutionProvider" in ort.get_available_providers():
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()  # the CUDA 12 / cuDNN 9 DLLs of the torch or nvidia-* wheels in this python
        providers = [("CUDAExecutionProvider", {"device_id": 0, "arena_extend_strategy": "kSameAsRequested"}), "CPUExecutionProvider"]
    elif args.device == "cuda":
        raise SystemExit(f"--device cuda: onnxruntime {ort.__version__} has {ort.get_available_providers()}")
    sessions, cpu_stages = {}, set(args.cpu_stages.split(","))
    for stage in ("encoder", "denoise", "decode"):
        print(f"[groot] loading {stage}", flush=True)
        sessions[stage] = ort.InferenceSession(str(args.bundle / manifest["graphs"][stage]["file"]), options,
                                               providers=["CPUExecutionProvider"] if stage in cpu_stages else providers)
        print(f"[groot] {stage} on {sessions[stage].get_providers()[0]}", flush=True)
    encoder, denoise, decode = (sessions[name] for name in ("encoder", "denoise", "decode"))

    def infer(request, rng):
        images = dict(zip(request["cam_names"], request["images"]))
        text = formal(request["task"]) if runtime["formalize_language"] else request["task"]
        ids = tokenizer.encode(text, add_special_tokens=False).ids[:runtime["max_task_tokens"]]
        feed = {"state": np.asarray(request["state"], dtype=np.float32)[None],
                "task_ids": np.asarray([ids], dtype=np.int64)}
        for cam in manifest["cameras"]:
            frame = images[cam["key"]]
            if frame.shape != (cam["height"], cam["width"], 3):
                raise ValueError(f"Unexpected {cam['key']} frame shape: {frame.shape}")
            feed[f"image_{cam['key']}"] = frame.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        vectors = manifest.get("vector_inputs", [])
        if vectors:
            parts = []
            for vector in sorted(vectors, key=lambda item: item["offset"]):
                value = np.asarray(request["vectors"][vector["key"]], dtype=np.float32)
                if value.shape != tuple(vector["shape"]):
                    raise ValueError(f"Unexpected vector shape for {vector['key']}: {value.shape}")
                parts.append(value)
            feed["extra"] = np.concatenate(parts)[None]
        features = dict(zip((out.name for out in encoder.get_outputs()), encoder.run(None, feed)))
        sample = rng.standard_normal(runtime["noise_shape"], dtype=np.float32)
        for timestep in runtime["timesteps"]:
            sample, = denoise.run(None, {**features, "sample": sample,
                                         "timestep": np.array([timestep], dtype=np.int64)})
        actions, = decode.run(None, {"sample": sample})
        return actions[0, :manifest["exec_steps"]]

    with socket.socket() as server:
        server.bind((HOST, args.port))
        server.listen(1)
        print(f"[groot] {manifest['id']} {manifest['version']} ready on {HOST}:{args.port}", flush=True)
        while True:
            conn, _ = server.accept()
            rng = np.random.default_rng()
            with conn:
                try:
                    while True:
                        req = recv_msg(conn)
                        cmd = req.get("cmd", "infer")
                        if cmd == "reset":
                            rng = np.random.default_rng(req.get("seed"))
                            send_msg(conn, {"ok": True})
                        elif cmd == "info":
                            send_msg(conn, {"ok": True, "policy_type": "groot_bundle", "device": "cpu",
                                            "state_dim": manifest["state_dim"], "action_dim": manifest["action_dim"]})
                        elif cmd == "infer":
                            start = time.perf_counter()
                            try:
                                actions = infer(req, rng)
                            except (KeyError, ValueError) as exc:
                                send_msg(conn, {"error": str(exc)})
                                continue
                            ms = 1000 * (time.perf_counter() - start)
                            print(f"[groot] {ms:.0f} ms per chunk", flush=True)
                            send_msg(conn, {"actions": actions, "infer_ms": ms})
                        else:
                            raise ValueError(f"Unknown command: {cmd}")
                except (ConnectionError, OSError):
                    pass


if __name__ == "__main__":
    main()
