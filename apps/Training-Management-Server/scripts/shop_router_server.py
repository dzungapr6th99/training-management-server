"""Policy server for the shop task's ACT + coordinator: one ACT checkpoint per item, chosen per episode from the request.

Same wire protocol as policy_server.py, so dual_orca_shop_sim.py --port and eval_harness.py work unchanged. On the first
"infer" of an episode the coordinator (shop_coordinator.route) reads the request's "task" and that item's ACT answers
until the next "reset". A request that names no item (or two) gets a hold: the current state repeated as the chunk.
Run with the env python:

    python shop_router_server.py --route cola=CKPT soda=CKPT chips=CKPT teddy=CKPT [--port P]
"""
import argparse
import os
import socket
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from add_item_onehot import onehot  # noqa: E402
from policy_server import infer, load  # noqa: E402
from shop_coordinator import COMMAND, route  # noqa: E402
from wire import HOST, PORT, recv_msg, send_msg  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--route", nargs="+", required=True, metavar="ITEM=CHECKPOINT")
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--command", action="store_true",
                    help="send the model the coordinator's standard command (COMMAND[item]) instead of the request, "
                         "e.g. one language-conditioned checkpoint routed for every item")
    ap.add_argument("--temporal-ensemble", type=float, default=0.0, metavar="M",
                    help="ACT temporal ensembling (Zhao et al. 2023): predict a chunk every request and answer with one "
                         "action, the average of every stored chunk's prediction for the current step weighted "
                         "exp(-M * i), i = 0 for the oldest; run the sim with --exec-steps 1. 0 = off (chunks as "
                         "predicted). ACT's value: 0.01. Without it the per-item ACTs stalled at the start and over "
                         "the item (2026-11-25 traces): the chunk averaged the possible next moves into standing still.")
    ap.add_argument("--no-ensemble", nargs="*", default=[], metavar="ITEM",
                    help="items served without temporal ensembling: the chunk is played open loop, "
                         "--open-loop-steps actions per prediction, as before. 2026-11-25: with ensembling the soda "
                         "ACT reached for the teddy beside the soda (seed 100008) and fell from 3/5 to 1/5.")
    ap.add_argument("--open-loop-steps", type=int, default=10, metavar="N",
                    help="actions played per prediction for --no-ensemble items (the eval's old --exec-steps)")
    ap.add_argument("--item-onehot", action="store_true",
                    help="append the chosen item, one-hot in add_item_onehot.ITEMS order, to the state sent to the "
                         "model: for one shared ACT trained on add_item_onehot.py data, routed for every item")
    a = ap.parse_args()
    models, loaded = {}, {}
    for spec in a.route:
        item, ckpt = spec.split("=", 1)
        if ckpt not in loaded:  # the same checkpoint for several items is loaded once
            args = SimpleNamespace(checkpoint=ckpt, n_action_steps=0, state_dim=0, action_dim=0)
            policy, pre, post, keys, device, uses_task = load(args)
            loaded[ckpt] = (policy, pre, post, keys, uses_task)
        models[item] = loaded[ckpt]
    n_act = next(iter(models.values()))[0].config.n_action_steps
    print(f"[router] items {sorted(models)} on {device}", flush=True)

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((HOST, a.port))
    srv.listen(1)
    print(f"[router] listening on {HOST}:{a.port}", flush=True)
    while True:
        conn, addr = srv.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        chosen = None  # item of the current episode ("" = the request named none)
        te_chunks, te_t = [], 0  # temporal ensembling: (start step, chunk) still covering the current step
        ol_chunk, ol_i = None, 0  # --no-ensemble items: chunk being played open loop, next index
        try:
            while True:
                req = recv_msg(conn)
                cmd = req.get("cmd", "infer")
                if cmd == "infer":
                    if chosen is None:
                        chosen = route(req.get("task", "")) or ""
                        print(f"[router] {req.get('task', '')!r} -> {chosen or 'no item: hold'}", flush=True)
                    t = time.perf_counter()
                    if chosen in models:
                        policy, pre, post, keys, uses_task = models[chosen]
                        if a.command:
                            req = {**req, "task": COMMAND[chosen]}
                        if a.item_onehot:
                            req = {**req, "state": list(np.asarray(req["state"], np.float32)) + list(onehot(chosen))}
                        if chosen in a.no_ensemble and int(req.get("exec_steps") or 1) == 1:
                            if ol_chunk is None or ol_i >= min(a.open_loop_steps, len(ol_chunk)):
                                ol_chunk, ol_i = np.asarray(infer(policy, pre, post, keys, uses_task, req)), 0
                            actions = ol_chunk[ol_i:ol_i + 1].astype(np.float32)
                            ol_i += 1
                        else:
                            actions = infer(policy, pre, post, keys, uses_task, req)
                        if a.temporal_ensemble > 0 and chosen not in a.no_ensemble:
                            te_chunks.append((te_t, np.asarray(actions, np.float64)))
                            te_chunks = [(t0, c) for t0, c in te_chunks if te_t - t0 < len(c)]
                            preds = np.stack([c[te_t - t0] for t0, c in te_chunks])  # oldest first
                            w = np.exp(-a.temporal_ensemble * np.arange(len(preds)))
                            actions = (w[:, None] * preds).sum(0, keepdims=True) / w.sum()
                            actions = actions.astype(np.float32)
                            te_t += int(req.get("exec_steps") or 1)
                    else:
                        actions = np.repeat(np.asarray(req["state"], np.float32)[None], n_act, 0)
                    ms = 1000 * (time.perf_counter() - t)
                    send_msg(conn, {"actions": actions, "infer_ms": ms, "ms": ms, "item": chosen})
                elif cmd == "reset":
                    for m in loaded.values():
                        m[0].reset()
                    chosen = None
                    te_chunks, te_t = [], 0
                    ol_chunk, ol_i = None, 0
                    send_msg(conn, {"ok": True})
                elif cmd == "info":
                    cuda = torch.cuda.is_available()
                    send_msg(conn, {"ok": True, "policy_type": "act+coordinator", "items": sorted(models),
                                    "image_keys": next(iter(models.values()))[3], "n_action_steps": n_act,
                                    "uses_task": True,
                                    "vram_gib": round(torch.cuda.memory_allocated() / 2**30, 3) if cuda else 0.0})
        except (ConnectionError, OSError) as e:
            print(f"[router] client disconnected: {e}", flush=True)
        finally:
            conn.close()


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
