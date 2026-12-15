"""Bước cuối của job cổng 2 (spec 005): ghi `results/gate2/<run>.json` (schema `gate2-run-v1`, xem `gate2_service.py`).

`python -m src.services.gate2_report --plan <gate2.json>`. Kế hoạch: `episodes` (JSONL sim ghi), `out_dir`, `run`,
`version`, `models` (danh sách `{model_id, profile, item, bundle}`; `item` = None khi chỉ một model; `bundle` = file zip đã
deploy), `device_label`, `sim_host`,
`operator`, `since` (giờ bắt đầu job, giờ địa phương), `ssh` (`host`, `user`, `identity_file`) hoặc None.

- Mỗi model một bản mô tả, với file episode riêng: khi có coordinator, chỉ các episode được chọn cho món của model đó
  (`routed_item`), để mỗi model có trạng thái cổng 2 của mình.
- Độ trễ lấy từ log backend trên Jetson (qua SSH, từ lúc bắt đầu job), hai số:
  `infer_ms` (`ONNX inference profile=<id> infer_ms=<x>`): riêng lần chạy model, để so model / runtime;
  `react_ms` (`Action chunk profile=<id>@<version> ... react_ms=<x>`): từ lúc robot-agent nhận quan sát tới khi chunk lệnh
  sẵn sàng phát, tức thời gian robot phải chờ. Không tính lúc chờ quan sát, nên sim chạy chậm (lockstep) không làm lệch.
  Không đọc được (không có SSH, lỗi) thì cả hai = null: cổng 2 khi đó là `warn` (lượt không đo độ trễ), không phải `pass`.
- Chunk đầu của mỗi lệnh (dòng chunk / suy luận đầu tiên sau `Starting VLA command`) không tính vào hai số trên: lúc đó
  robot đứng yên và chưa có kế hoạch cũ để chạy tiếp, nên ngưỡng "bước dự phòng" của ADR-026 không áp được; GPU của
  Jetson cũng vừa hạ xung lúc chờ lệnh (Orin: ~225 ms so với ~135 ms). Số của chúng ghi riêng ở `react_first_ms`.
  Log không có dòng `Starting` (robot-agent cũ) thì giữ mọi chunk như trước.
- `control_hz`, `chunk_size`, `exec_steps` chép từ manifest của bundle (ADR-026): ngưỡng p95 tính theo số bước dự phòng
  của chính bundle đó. Thiếu bundle / manifest thì không ghi, và `gate2_service` dùng ngưỡng chung cũ.
"""

from __future__ import annotations

import argparse
import json
import re
import socket
import statistics
import subprocess
import sys
import zipfile
from pathlib import Path

LINE = re.compile(r"ONNX inference profile=(\S+) infer_ms=([0-9.]+)")
# `profile` của dòng chunk là khóa bundle `<id>@<version>`; react_ms có từ bản robot-agent gộp PR #83
CHUNK = re.compile(r"Action chunk profile=([^@\s]+)\S* .*?react_ms=([0-9.]+)")
START = "Starting VLA command"
UNIT = "robot-agent-monitor-backend.service"


def parse_latency(log: str) -> tuple[dict[str, list[float]], dict[str, list[float]], dict[str, list[float]]]:
    """(infer_ms, react_ms, react_ms của chunk đầu mỗi lệnh) theo profile id, từ các dòng log backend theo thứ tự.
    Suy luận và chunk đầu tiên sau `Starting VLA command` chỉ vào phần thứ ba (xem docstring module)."""
    infer: dict[str, list[float]] = {}
    react: dict[str, list[float]] = {}
    first: dict[str, list[float]] = {}
    infer_fresh = chunk_fresh = False
    for line in log.splitlines():
        if START in line:
            infer_fresh = chunk_fresh = True
        elif m := LINE.search(line):
            if infer_fresh:
                infer_fresh = False
            else:
                infer.setdefault(m.group(1), []).append(float(m.group(2)))
        elif m := CHUNK.search(line):
            if chunk_fresh:
                chunk_fresh = False
                first.setdefault(m.group(1), []).append(float(m.group(2)))
            else:
                react.setdefault(m.group(1), []).append(float(m.group(2)))
    return infer, react, first


def jetson_latency(
    ssh: dict | None, since: str
) -> tuple[dict[str, list[float]], dict[str, list[float]], dict[str, list[float]], str | None, str | None]:
    """(infer_ms, react_ms, react_ms chunk đầu theo profile, ROS distro trên Jetson, lỗi). Không ném: thiếu số đo không
    làm mất kết quả success."""
    if not ssh:
        return {}, {}, {}, None, "không cấu hình SSH tới Jetson"
    base = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]
    if ssh.get("identity_file"):
        base += ["-i", ssh["identity_file"]]
    target = f"{ssh['user']}@{ssh['host']}" if ssh.get("user") else ssh["host"]
    remote = (f"journalctl -b _SYSTEMD_USER_UNIT={UNIT} --since '{since}' --no-pager -o cat 2>/dev/null "
              f"| grep -E 'ONNX inference profile=|Action chunk profile=|{START}'; echo '---'; ls /opt/ros 2>/dev/null | head -1")
    try:
        out = subprocess.run([*base, "--", target, remote], capture_output=True, text=True, timeout=120).stdout
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {}, {}, {}, None, f"SSH lỗi: {exc}"
    head, _, tail = out.partition("---")
    infer, react, first = parse_latency(head)
    distro = tail.strip() or None
    return infer, react, first, distro, None if infer else "không thấy dòng ONNX inference trong log backend"


def summary(values: list[float]) -> dict | None:
    if not values:
        return None
    s = sorted(values)
    p95 = s[min(len(s) - 1, int(round(0.95 * (len(s) - 1))))]
    return {"median": round(statistics.median(s), 2), "p95": round(p95, 2), "max": round(s[-1], 2), "n": len(s)}


def bundle_plan(bundle: str | None) -> dict:
    """`control_hz`, `chunk_size`, `exec_steps` của manifest bundle (ADR-026); {} khi không đọc được."""
    if not bundle:
        return {}
    try:
        with zipfile.ZipFile(bundle) as z:
            manifest = json.loads(z.read("manifest.json"))
    except (OSError, KeyError, ValueError, zipfile.BadZipFile):
        return {}
    keys = ("control_hz", "chunk_size", "exec_steps")
    return {k: manifest[k] for k in keys if isinstance(manifest.get(k), int | float)}


def write(plan: dict) -> list[Path]:
    rows = [json.loads(line) for line in Path(plan["episodes"]).read_text(encoding="utf-8").splitlines() if line.strip()]
    lat, react, first, distro, err = jetson_latency(plan.get("ssh"), plan["since"])
    out_dir = Path(plan["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for m in plan["models"]:
        mine = [r for r in rows if m.get("item") is None or r.get("routed_item") == m["item"]]
        run = plan["run"] if m.get("item") is None else f"{plan['run']}__{m['item']}"
        episodes = out_dir / f"{run}.episodes.jsonl"
        episodes.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in mine), encoding="utf-8")
        notes = [f"Job kiểm tra trên thiết bị từ web (spec 005), {len(mine)}/{len(rows)} episode của lượt"]
        if m.get("item"):
            notes.append(f"ACT + coordinator: chỉ episode coordinator chọn món '{m['item']}' (profile {m['profile']})")
        if err:
            notes.append(f"Không đo được độ trễ: {err}")
        mine_first = first.get(m["profile"], [])
        if mine_first:
            notes.append(f"Độ trễ không tính {len(mine_first)} chunk đầu của mỗi lệnh (robot đứng yên, chưa có kế hoạch cũ; "
                         f"p95 riêng {summary(mine_first)['p95']:.0f} ms)")
        desc = {
            "schema": "gate2-run-v1", "episodes": episodes.name, "model_id": m["model_id"],
            "bundle_version": plan["version"], "device": plan.get("device_label") or "Jetson",
            "ros_distro": distro, "sim_host": plan.get("sim_host") or socket.gethostname(),
            "operator": plan.get("operator") or "web", "ran_at": plan["since"].replace(" ", "T"),
            "infer_ms": summary(lat.get(m["profile"], [])), "react_ms": summary(react.get(m["profile"], [])),
            "react_first_ms": summary(mine_first),
            "instance_role": plan.get("instance_role"), "notes": ". ".join(notes) + ".",
            **bundle_plan(m.get("bundle")),
        }
        path = out_dir / f"{run}.json"
        path.write_text(json.dumps(desc, ensure_ascii=False, indent=1), encoding="utf-8")
        written.append(path)
        print(f"[gate2] {path.name}: {sum(bool(r.get('success')) for r in mine)}/{len(mine)} success, "
              f"infer_ms {desc['infer_ms']}, react_ms {desc['react_ms']}", flush=True)
    return written


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--plan", required=True)
    a = ap.parse_args()
    write(json.loads(Path(a.plan).read_text(encoding="utf-8")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
