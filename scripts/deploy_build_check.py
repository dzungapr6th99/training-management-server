"""Gate 1 check "deploy_build": does the exported deployment build (ONNX) reproduce the original checkpoint?

Runs the same export as export_bundle.py (the bundle the Jetson runs) into a temporary folder, which compares
ONNX Runtime (CPU, fp32) with PyTorch on fixed sample inputs within RTOL / ATOL, then writes one JSON result and keeps
no bundle. The app's Gate 1 reads the JSON (src/services/deploy_build_check.py); it is valid while the checkpoint's
weights file is unchanged (size + mtime recorded here).

    env\\python.exe scripts\\deploy_build_check.py --checkpoint <...>/pretrained_model --family act \\
        --robot-id yellowarm_orca_dual --out <data_root>/results/deploy_build/<name>.json

Result "status": pass (all samples within tolerance), fail (differs, nonfinite output, or the export breaks), or
unsupported (the deployment pipeline cannot build this kind of model yet, e.g. extra item-code state inputs).
Exit code 0 whenever a result was written.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
import traceback
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_bundle as eb  # noqa: E402

SCHEMA = 1
WEIGHTS = "model.safetensors"


def fingerprint(checkpoint: Path) -> dict:
    w = checkpoint / WEIGHTS
    st = w.stat()
    return {"file": WEIGHTS, "size": st.st_size, "mtime": int(st.st_mtime)}


def unsupported_reason(checkpoint: Path, args) -> tuple[str, str] | None:
    """(code, reason) when the deployment pipeline cannot build this kind of model at all (not a defect of the
    model), else None. Codes: model_type, item_code."""
    cfg = eb.read_json(checkpoint / "config.json")
    if cfg.get("type") not in ("act", "smolvla"):
        return "model_type", f"model type {cfg.get('type')!r}: the deployment build supports ACT and SmolVLA"
    _, _, names, _, _, _ = eb.joint_configuration(args)
    state = cfg["input_features"][eb.STATE]["shape"][0]
    if state == len(names) + 4:
        return "item_code", (f"state has {state} inputs ({len(names)} joints + 4 item-code values); the Jetson backend "
                             "does not add the item code yet, so this model has no deployment build")
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--family", required=True, choices=("act", "smolvla"))
    ap.add_argument("--robot-id", type=eb.identifier, required=True)
    ap.add_argument("--embodiment", type=Path)
    ap.add_argument("--action-space")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    checkpoint = a.checkpoint.expanduser().resolve()
    if (checkpoint / "pretrained_model").is_dir():
        checkpoint = checkpoint / "pretrained_model"
    args = argparse.Namespace(family=a.family, robot_id=a.robot_id, embodiment=a.embodiment,
                              action_space=a.action_space, sim_namespace="yellowarm_sim", id="gate1-check",
                              version="gate1-check", exec_steps=1, eval_provenance={})
    t0 = time.time()
    res = {"schema": SCHEMA, "checkpoint": str(checkpoint), "family": a.family, "robot_id": a.robot_id,
           "rtol": eb.RTOL, "atol": eb.ATOL, "ran_at": dt.datetime.now().isoformat(timespec="seconds")}
    try:
        res["weights"] = fingerprint(checkpoint)
        why = unsupported_reason(checkpoint, args)
        if why:
            res.update(status="unsupported", unsupported=why[0], reason=why[1])
        else:
            with TemporaryDirectory() as tmp:
                manifest = eb.export(args, checkpoint, Path(tmp))
            p = manifest["parity"]
            res.update(status="pass", runtime=p["runtime"], samples=p["samples"],
                       graphs=sorted(manifest["graphs"]))
    except eb.ParityError as exc:
        res.update(status="fail", reason=str(exc), samples=exc.parity)
    except Exception as exc:  # noqa: BLE001 - any export failure means there is no working deployment build
        res.update(status="fail", reason=f"export failed: {type(exc).__name__}: {exc}",
                   trace=traceback.format_exc(limit=4))
    res["seconds"] = round(time.time() - t0, 1)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=1, allow_nan=False), encoding="utf-8")
    tmp.replace(a.out)
    print(f"[deploy_build] {res['status']}: {res.get('reason') or res.get('samples')} ({res['seconds']} s) -> {a.out}",
          flush=True)


if __name__ == "__main__":
    main()
