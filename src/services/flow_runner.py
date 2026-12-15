"""Runner của job nhiều bước (spec 005): `python -m src.services.flow_runner --plan <plan.json>`.

Kế hoạch: `{"steps": [{"name", "cmd", "cwd", "env"}], "status": "<status.json>"}`. Chạy từng bước theo thứ tự, in log của
bước vào stdout (log của job), dừng ở bước đầu tiên lỗi và trả mã lỗi của bước đó. Ghi `status.json` sau mỗi bước để app
biết job đang ở đâu. `env` của bước gộp vào môi trường hiện tại; giá trị `"+PATH"`-kiểu (`{"PATH": ["prepend", "..."]}`)
thêm vào đầu biến có sẵn. Hủy job: job runner dừng cả cây tiến trình (taskkill /T), runner không cần tự xử lý.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def merged_env(extra: dict) -> dict[str, str]:
    env = dict(os.environ)
    for key, value in (extra or {}).items():
        if isinstance(value, list) and len(value) == 2 and value[0] == "prepend":
            env[key] = value[1] + (os.pathsep + env[key] if env.get(key) else "")
        else:
            env[key] = str(value)
    return env


def write_status(path: Path | None, steps: list[dict], current: int, state: str) -> None:
    if path is None:
        return
    rows = [{"name": s["name"], "state": ("done" if i < current else (state if i == current else "pending"))}
            for i, s in enumerate(steps)]
    path.write_text(json.dumps({"steps": rows, "updated": time.strftime("%Y-%m-%dT%H:%M:%S")}, ensure_ascii=False),
                    encoding="utf-8")


def run(plan: dict) -> int:
    steps = plan["steps"]
    status = Path(plan["status"]) if plan.get("status") else None
    for i, step in enumerate(steps):
        write_status(status, steps, i, "running")
        print(f"[flow] step {i + 1}/{len(steps)}: {step['name']}", flush=True)
        print(f"[flow] $ {' '.join(map(str, step['cmd']))}", flush=True)
        t0 = time.time()
        code = subprocess.call([str(c) for c in step["cmd"]], cwd=step.get("cwd") or None,
                               env=merged_env(step.get("env", {})), stdout=sys.stdout, stderr=subprocess.STDOUT)
        print(f"[flow] step {i + 1} '{step['name']}' exit {code} ({time.time() - t0:.0f} s)", flush=True)
        if code != 0:
            write_status(status, steps, i, "failed")
            return code
    write_status(status, steps, len(steps), "done")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--plan", required=True)
    a = ap.parse_args()
    return run(json.loads(Path(a.plan).read_text(encoding="utf-8")))


if __name__ == "__main__":
    sys.exit(main())
