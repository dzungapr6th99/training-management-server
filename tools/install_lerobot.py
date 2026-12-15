"""Install lerobot[smolvla] into an existing CUDA PyTorch virtualenv without letting pip overwrite torch/torchvision.

Tries standard `pip install lerobot[smolvla]==<ver> -c constraints` first; if wheel metadata caps `torch` below
the pre-installed CUDA PyTorch (e.g. torch 2.11 cu128 for H100), resolves and installs all non-torch dependencies
for base + `smolvla` extra (plus `av` for `--dataset.video_backend=pyav`) and installs the lerobot wheel `--no-deps`."""
from __future__ import annotations

import email
import glob
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from pip._vendor.packaging.markers import default_environment
from pip._vendor.packaging.requirements import Requirement

SKIP_PACKAGES = {"torch", "torchvision", "torchaudio", "torchcodec"}


def run(cmd: list[str]) -> int:
    print("[install_lerobot]", " ".join(cmd), flush=True)
    return subprocess.call(cmd)


def main() -> int:
    version = sys.argv[1] if len(sys.argv) > 1 else "0.6.1"
    torch_ver = sys.argv[2] if len(sys.argv) > 2 else ""
    tv_ver = sys.argv[3] if len(sys.argv) > 3 else ""

    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        constraints = tdir / "constraints.txt"
        lines = []
        if torch_ver:
            lines.append(f"torch=={torch_ver}")
        if tv_ver:
            lines.append(f"torchvision=={tv_ver}")
        constraints.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

        c_args = ["-c", str(constraints)] if lines else []
        if run([sys.executable, "-m", "pip", "install", f"lerobot[smolvla]=={version}", *c_args]) == 0:
            run([sys.executable, "-m", "pip", "install", "av", *c_args])
            return _verify()

        print(f"[install_lerobot] Direct resolution conflicted with pinned torch; installing lerobot=={version} preserving CUDA torch...", flush=True)
        whl_dir = tdir / "whl"
        whl_dir.mkdir()
        subprocess.check_call([sys.executable, "-m", "pip", "download", "--no-deps", "-d", str(whl_dir), f"lerobot=={version}"])
        whls = glob.glob(str(whl_dir / "lerobot-*.whl"))
        if not whls:
            raise RuntimeError(f"Failed to download wheel for lerobot=={version}")
        whl_path = whls[0]

        with zipfile.ZipFile(whl_path, "r") as zf:
            meta_file = next(n for n in zf.namelist() if n.endswith(".dist-info/METADATA"))
            msg = email.message_from_bytes(zf.read(meta_file))

        env_base = {**default_environment(), "extra": ""}
        env_smol = {**default_environment(), "extra": "smolvla"}
        reqs: list[str] = ["av"]

        for raw in msg.get_all("Requires-Dist") or []:
            req = Requirement(raw)
            if req.name.lower().replace("_", "-") in SKIP_PACKAGES:
                continue
            if req.marker is None or req.marker.evaluate(env_base) or req.marker.evaluate(env_smol):
                extras = f"[{','.join(sorted(req.extras))}]" if req.extras else ""
                reqs.append(f"{req.name}{extras}{req.specifier}")

        subprocess.check_call([sys.executable, "-m", "pip", "install", *c_args, *reqs])
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-deps", whl_path])
        shutil.rmtree(whl_dir, ignore_errors=True)

    return _verify()


def _verify() -> int:
    subprocess.check_call([
        sys.executable, "-c",
        "import torch, torchvision, av, lerobot; print('[install_lerobot] OK | torch:', torch.__version__, '| lerobot:', lerobot.__version__)",
    ])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
