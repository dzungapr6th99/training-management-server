"""Container entry: settings from the environment -> twinbelt_generate_parallel.py."""
import os
import subprocess
import sys

E = os.environ
vram = E.get("MAX_VRAM", "auto")
try:
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits", "-i", "0"],
                         capture_output=True, text=True, timeout=30, check=True).stdout.strip()
except (OSError, subprocess.SubprocessError) as exc:
    sys.exit(f"[run] no NVIDIA GPU in this container ({exc}): install the NVIDIA driver and the NVIDIA Container Toolkit")
if vram == "auto":
    vram = f"{float(smi.split(',')[1]) / 1024 - 1.5:.1f}"
scripts = os.path.join(os.path.dirname(os.path.abspath(__file__)), "apps", "Training-Management-Server", "scripts")
cmd = [sys.executable, "-u", "twinbelt_generate_parallel.py", "--out", "/out", "--per-item", E.get("PER_ITEM", "40"),
       "--workers", E.get("WORKERS", "2"), "--machine", E.get("MACHINE", "1"), "--machines", E.get("MACHINES", "4"),
       "--max-vram-gb", vram, "--targets", *E["TARGETS"].split()]
print(f"[run] GPU {smi}; VRAM limit {vram} GB; {' '.join(cmd[2:])}", flush=True)
os.chdir(scripts)
os.execv(cmd[0], cmd)
