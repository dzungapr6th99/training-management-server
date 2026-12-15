"""Orchestrate exporting a Studio checkpoint into a Robot-Agent-Monitor ONNX Bundle (.zip, schema 3).

Supports both:
  1. Native NVIDIA Isaac-GR00T N1.7 checkpoints (`checkpoint-<step>` with `processor_config.json`), running
     the 4 stages of `export_groot_native.py` (`reference` -> `encoder` -> `denoise` -> `package`).
  2. LeRobot checkpoints (`act`, `smolvla`, or LeRobot `groot`), running `export_bundle.py`.

Automatically installs lightweight ONNX export packages (`onnx`, `onnxscript`, `onnxruntime`, `tokenizers`)
into the target Python environment on first run if missing."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent


def ensure_packages(python_exe: str, modules_to_pkgs: dict[str, str]):
    missing: list[str] = []
    for mod, pkg in modules_to_pkgs.items():
        rc = subprocess.call(
            [python_exe, "-c", f"import {mod}"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if rc != 0:
            missing.append(pkg)
    if not missing:
        return
    print(f"[export-job] Installing missing ONNX export package(s) into {python_exe}: {', '.join(missing)}", flush=True)
    uv_bin = shutil.which("uv")
    if uv_bin:
        if subprocess.call([uv_bin, "pip", "install", "--python", python_exe, *missing]) == 0:
            return
    subprocess.check_call([python_exe, "-m", "pip", "install", *missing])


def run_step(label: str, cmd: list[str], env: dict[str, str] | None = None):
    print(f"\n[export-job] === {label} ===", flush=True)
    print("[export-job] $", " ".join(map(str, cmd)), flush=True)
    subprocess.run(cmd, env=env, check=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", required=True, choices=("groot_native", "lerobot"))
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--id", required=True)
    ap.add_argument("--version", required=True)
    ap.add_argument("--family", required=True, choices=("act", "smolvla", "groot"))
    ap.add_argument("--robot-id", required=True)
    ap.add_argument("--sim-namespace", default="yellowarm_sim")
    ap.add_argument("--exec-steps", required=True, type=int)
    ap.add_argument("--embodiment", required=True, type=Path)
    ap.add_argument("--action-space", default="")
    ap.add_argument("--cameras", default="camera1")
    ap.add_argument("--dataset", type=Path, help="Prepared GR00T dataset dir (groot_native mode)")
    ap.add_argument("--groot-python", default="")
    ap.add_argument("--train-python", default="")
    ap.add_argument("--package-python", default="")
    args = ap.parse_args()

    if args.out.exists():
        args.out.unlink()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"

    if args.mode == "groot_native":
        groot_py = args.groot_python or sys.executable
        pkg_py = args.package_python or args.train_python or groot_py
        if not args.dataset or not (args.dataset / "meta/modality.json").is_file():
            raise SystemExit(f"Prepared GR00T dataset not found at: {args.dataset}")

        ensure_packages(groot_py, {"onnx": "onnx>=1.16", "onnxscript": "onnxscript", "cv2": "opencv-python-headless"})
        ensure_packages(pkg_py, {"onnxruntime": "onnxruntime", "tokenizers": "tokenizers", "numpy": "numpy"})

        work_dir = args.out.parent / f".work_export_{args.id}_{args.version}"
        if work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)
        try:
            script = str(SCRIPTS_DIR / "export_groot_native.py")
            run_step(
                "[1/4] Reference rollout on GPU (NVIDIA Gr00tPolicy bf16)",
                [groot_py, script, "reference", "--checkpoint", str(args.checkpoint),
                 "--dataset", str(args.dataset), "--work", str(work_dir)],
                env=env,
            )
            run_step(
                "[2/4] Exporting encoder.onnx, decode.onnx, tokenizer.json & groot.json",
                [groot_py, script, "encoder", "--checkpoint", str(args.checkpoint),
                 "--work", str(work_dir), "--cameras", args.cameras],
                env=env,
            )
            run_step(
                "[3/4] Exporting denoise.onnx",
                [groot_py, script, "denoise", "--checkpoint", str(args.checkpoint),
                 "--work", str(work_dir)],
                env=env,
            )
            run_step(
                "[4/4] ONNX Runtime parity verification & packaging Schema-3 Bundle ZIP",
                [pkg_py, script, "package", "--checkpoint", str(args.checkpoint),
                 "--dataset", str(args.dataset), "--work", str(work_dir),
                 "--embodiment", str(args.embodiment), "--robot-id", args.robot_id,
                 "--sim-namespace", args.sim_namespace, "--id", args.id,
                 "--version", args.version, "--exec-steps", str(args.exec_steps),
                 "--out", str(args.out)],
                env=env,
            )
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)
    else:
        train_py = args.train_python or sys.executable
        ensure_packages(train_py, {"onnx": "onnx>=1.16", "onnxruntime": "onnxruntime", "tokenizers": "tokenizers"})
        cmd = [
            train_py, str(SCRIPTS_DIR / "export_bundle.py"),
            "--checkpoint", str(args.checkpoint),
            "--family", args.family,
            "--robot-id", args.robot_id,
            "--sim-namespace", args.sim_namespace,
            "--embodiment", str(args.embodiment),
            "--id", args.id,
            "--version", args.version,
            "--exec-steps", str(args.exec_steps),
            "--out", str(args.out),
        ]
        if args.action_space:
            cmd += ["--action-space", args.action_space]
        run_step("Exporting LeRobot checkpoint & verifying ONNX parity", cmd, env=env)

    if not args.out.is_file():
        raise SystemExit(f"Expected bundle archive was not created: {args.out}")
    size_mb = args.out.stat().st_size / (1024 * 1024)
    print(f"\n[export-job] SUCCESS: {args.out.name} ({size_mb:.1f} MB) ready for Robot Agent Monitor!", flush=True)
    print(json.dumps({"bundle": args.out.name, "size_bytes": args.out.stat().st_size}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
