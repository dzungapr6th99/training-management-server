"""Widen the XR-0 pretrained checkpoint from 32 action/state slots to the Yellowarm + ORCA joints (xr0_u8.py layout).

Only the state projector input, the action projector input and the action output layer depend on the width.
Each new U8 joint starts from a native XR-0 slot (see xr0_u8.native_sources); the VLM and DiT are copied as is.
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from xr0_u8 import DIM, native_sources

NATIVE = 32
INPUTS = ("model.state_projector.", "model.action_projector.")
OUTPUT = "model.action_output_layer."


def _layer(key):
    """Layer index in an MLPProjector key such as 'model.action_output_layer.layers.2.weight'."""
    return int(next(part for part in reversed(key.split(".")) if part.isdigit()))


def widen(module, seed=0):
    """Return a copy of the checkpoint's "module" dict with the width-dependent tensors widened to DIM.

    Input projections: the first layer's 32 input columns become DIM (from the native slots).
    Output projection: MLPProjector's hidden width equals its output width, so every layer grows. The 32 native hidden
    units are kept, the new ones start small and random with zero outgoing weights (the mapped joints' outputs equal
    the native model's), and the last layer's rows come from the native slots.
    """
    sources = native_sources()
    gen = torch.Generator().manual_seed(seed)
    out = dict(module)
    changed = []
    for prefix in INPUTS:
        keys = [k for k, v in module.items() if k.startswith(prefix) and v.ndim == 2 and v.shape[1] == NATIVE]
        if len(keys) != 1:
            found = {k: tuple(v.shape) for k, v in module.items() if k.startswith(prefix)}
            raise ValueError(f"Expected one {NATIVE}-input weight under {prefix}, got {found}")
        old = module[keys[0]]
        new = old.new_zeros((old.shape[0], DIM))
        for joint, (slot, scale) in enumerate(sources):
            if slot is not None:
                new[:, joint] = old[:, slot] * scale
        out[keys[0]] = new
        changed.append(f"{keys[0]}: {tuple(old.shape)} -> {tuple(new.shape)}")
    params = sorted((k for k in module if k.startswith(OUTPUT)), key=_layer)
    weights = [k for k in params if module[k].ndim == 2]
    if not weights or module[weights[-1]].shape[0] != NATIVE:
        raise ValueError(f"Expected {OUTPUT} to end in {NATIVE} outputs, got "
                         f"{ {k: tuple(module[k].shape) for k in params} }")
    last = _layer(weights[-1])
    for key in params:
        old = module[key]
        if _layer(key) == last:  # final rows: one per U8 joint, from its native slot
            new = old.new_zeros((DIM, *old.shape[1:]))
            for joint, (slot, _) in enumerate(sources):
                if slot is not None:
                    new[joint] = old[slot]
        elif old.shape[0] == NATIVE:  # hidden units: keep the native ones, add small random ones
            new = torch.cat([old, (torch.randn((DIM - NATIVE, *old.shape[1:]), generator=gen) * float(old.float().std())
                                   ).to(old.dtype) if old.ndim == 2 else old.new_zeros(DIM - NATIVE)])
        else:
            new = old
        if new.ndim == 2 and _layer(key) > _layer(weights[0]) and old.shape[1] == NATIVE:
            new = torch.cat([new, new.new_zeros((new.shape[0], DIM - NATIVE))], dim=1)  # new hidden units: no output yet
        if new is not old:
            out[key] = new
            changed.append(f"{key}: {tuple(old.shape)} -> {tuple(new.shape)}")
    return out, changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="pytorch_model.pt from prepare_xiaomi_weights.py")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    import fcntl  # Linux only: the Studio image

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.output.is_file():
            return
        module, changed = widen(torch.load(args.source, map_location="cpu")["module"])
        for line in changed:
            print(f"[xr0-u8] {line}", flush=True)
        with TemporaryDirectory(dir=args.output.parent) as tmp:
            staged = Path(tmp) / args.output.name
            torch.save({"module": module}, staged)
            staged.replace(args.output)


if __name__ == "__main__":
    main()
