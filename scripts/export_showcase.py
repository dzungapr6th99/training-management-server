"""Xuất số liệu cho trang giới thiệu `apps/showcase/` (kế hoạch Gate 2 → Gate 3, mục 4c).

Chạy từ thư mục gốc repo, với `.env` trỏ tới thư mục dữ liệu (STUDIO_DATA_ROOT, như khi chạy backend):

    .venv/bin/python scripts/export_showcase.py            # ghi data/showcase.json + clip
    .venv/bin/python scripts/export_showcase.py --no-clip  # chỉ số liệu (không cần ffmpeg)

Vì sao là script: showcase là host tĩnh, không có backend. Mọi số trên trang lấy từ file này, và file này lấy từ API của
backend (gọi trong tiến trình, không cần server chạy, không khởi động worker job) cộng file kết quả theo seed. Bản sau Gate 2:
trainer có hành động "Xuất kết quả" thật và script này thay bằng file xuất đó (mục 4c, bước 2).

Chỉ xuất những gì được phép rời lab: không đường dẫn máy, không lệnh train, không tên máy; chỉ run của nhóm trên dữ liệu sim
của nhóm. Đổi danh sách run / checkpoint ở các hằng số bên dưới.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "apps" / "showcase"

DATASET = "dual_orca_pick_v1_all"
RUN = "act_dual_orca_v1_30k"
ORIGINAL = "act_dual_orca_v1_30k/030000"
MASKED = "act_dual_orca_v1_30k_masked/030000"
CLIP_EPISODE = 0
CAMERAS = ("camera1", "camera2", "camera3")
LOSS_POINTS = 120

# Lượt đánh giá trong sim cùng 50 seed (file trong `<data_root>/results/`), theo thứ tự hiện trên trang.
SIM_EVALS = [
    ("expert_dual_orca_v1_n50", "Chuyên gia (script sinh dữ liệu)", "expert"),
    ("act_dual_orca_v1_30k_n50", "ACT bản gốc", "act"),
    ("act_dual_orca_v1_30k_masked_n50", "ACT bản đã che", "act"),
    ("smolvla_dual_orca_v1_30k_n50", "SmolVLA bản gốc", "smolvla"),
    ("smolvla_dual_orca_v1_30k_masked_n50", "SmolVLA bản đã che", "smolvla"),
]
FR3_REPORTS = {
    "original": "dual_orca_pick_act_dual_orca_v1_30k_030000_20261119-124713",
    "masked": "dual_orca_pick_act_dual_orca_v1_30k_masked_030000_20261119-231909",
}
FR3_SUITES = [
    "nominal",
    "ood_obs_noise",
    "ood_image_color_shift",
    "ood_image_brightness",
    "ood_image_shift",
    "ood_action_delay",
    "ood_image_noise",
    "ood_image_blur",
    "ood_action_noise",
]
GATE2_FIELDS = (
    "run_id", "model_id", "bundle_version", "device", "ros_distro", "operator", "ran_at", "n", "k", "rate", "lo", "hi",
    "seed_first", "seed_last", "failed_seeds", "hand_dist_median_m", "infer_ms_median", "infer_ms_p95", "verdict",
    "reasons",
)


def _client():
    sys.path.insert(0, str(ROOT))
    from fastapi.testclient import TestClient

    from src.main import app

    return TestClient(app)  # không dùng `with`: không chạy lifespan, không khởi động worker job


def _get(client, path: str, **params):
    r = client.get(path, params=params)
    if r.status_code != 200:
        raise SystemExit(f"{path}: HTTP {r.status_code} {r.text[:200]}")
    return r.json()


def _downsample(points: list[list[float]], n: int) -> list[list[float]]:
    if len(points) <= n:
        return points
    step = (len(points) - 1) / (n - 1)
    return [points[round(i * step)] for i in range(n)]


def _seeds(results_dir: Path, tag: str) -> list[list[int]]:
    """[[seed, 1|0], ...] từ file kết quả của một lượt đánh giá."""
    data = json.loads((results_dir / f"{tag}.json").read_text(encoding="utf-8"))
    return [[int(e["seed"]), 1 if e["success"] else 0] for e in data["episodes"]]


def collect(client, data_root: Path) -> dict:
    dataset = _get(client, f"/api/datasets/{DATASET}")
    run = _get(client, f"/api/runs/{RUN}")
    loss = _get(client, f"/api/runs/{RUN}/loss")
    episode = _get(client, f"/api/datasets/{DATASET}/episodes/{CLIP_EPISODE}")
    evals = {e["tag"]: e for e in _get(client, "/api/evals")}
    gate1 = _get(client, "/api/gate1", model_id=ORIGINAL)
    gate1_masked = _get(client, "/api/gate1", model_id=MASKED)
    gate2 = _get(client, "/api/gate2")

    sim = []
    for tag, label, family in SIM_EVALS:
        e = evals.get(tag)
        if e is None:
            raise SystemExit(f"Thiếu lượt đánh giá {tag}: đặt file vào {data_root / 'results'} rồi lập chỉ mục lại")
        sim.append({
            "tag": tag, "label": label, "family": family, "model_id": e["model_id"], "n": e["n"], "k": e["k"],
            "lo": e["lo"], "hi": e["hi"], "infer_ms": e["infer_ms"], "infer_ms_max": e["infer_ms_max"],
            "seeds": _seeds(data_root / "results", tag),
        })

    reports = {key: _get(client, f"/api/eval-reports/{rid}") for key, rid in FR3_REPORTS.items()}
    by_suite = {key: {s["suite"]: s for s in r["suites"]} for key, r in reports.items()}
    fr3 = {
        "level": reports["original"]["level"],
        "labels": reports["original"]["labels"],
        "suites": [
            {
                "suite": name,
                "factor": by_suite["original"][name].get("factor"),
                "original": {k: by_suite["original"][name][k] for k in ("k", "n", "wilson95")},
                "masked": {k: by_suite["masked"][name][k] for k in ("k", "n", "wilson95")},
            }
            for name in FR3_SUITES
        ],
    }

    def checks(result):
        return [{k: c[k] for k in ("name", "label", "status", "reason")} for c in result["checks"]]

    return {
        "schema": "showcase-v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": {k: dataset[k] for k in (
            "id", "robot_type", "episodes", "frames", "fps", "n_tasks", "state_dim", "action_dim", "size_bytes",
        )} | {"cameras": len(dataset["cameras"])},
        "clip": {
            "file": "media/episode.mp4", "episode": CLIP_EPISODE, "task": episode.get("task"),
            "seconds": episode.get("seconds"), "cameras": list(CAMERAS),
        },
        "training": {k: run[k] for k in (
            "id", "model_type", "steps", "batch_size", "wall_hours", "peak_mem_gb", "loss_first", "final_loss",
        )} | {"loss": _downsample(loss["points"], LOSS_POINTS)},
        "sim": sim,
        "gate1": {"model_id": ORIGINAL, "checks": checks(gate1), "masked_checks": checks(gate1_masked)},
        "fr3": fr3,
        "gate2": [{k: r[k] for k in GATE2_FIELDS} for r in gate2],
    }


def export_clip(data_root: Path, dataset_path: str, episode: dict, out: Path) -> None:
    """Ba camera của một episode ghép ngang thành một mp4 nhỏ (H.264, không tiếng), cắt đúng đoạn của episode."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise SystemExit("Cần ffmpeg để xuất clip (hoặc chạy với --no-clip)")
    videos = episode["videos"]
    start, end = videos[CAMERAS[0]]["from"], videos[CAMERAS[0]]["to"]
    base = data_root / dataset_path / "videos"
    cmd = [ffmpeg, "-y", "-loglevel", "error"]
    for cam in CAMERAS:
        v = videos[cam]
        cmd += ["-ss", f"{v['from']:.3f}", "-to", f"{v['to']:.3f}", "-i",
                str(base / f"observation.images.{cam}" / f"chunk-{v['chunk']:03d}" / f"file-{v['file']:03d}.mp4")]
    cmd += [
        "-filter_complex", "hstack=inputs=3", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "26",
        "-preset", "slow", "-movflags", "+faststart", str(out),
    ]
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(cmd, check=True)
    print(f"clip: {out.relative_to(ROOT)} ({end - start:.1f} s, {out.stat().st_size // 1024} KB)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-clip", action="store_true", help="không xuất clip episode")
    args = parser.parse_args()

    client = _client()
    from src.config import get_settings

    root = get_settings().studio_data_root
    if not root:
        raise SystemExit("Chưa đặt STUDIO_DATA_ROOT (.env)")
    data_root = Path(root)
    data = collect(client, data_root)
    out = OUT_DIR / "data" / "showcase.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"data: {out.relative_to(ROOT)}")
    if not args.no_clip:
        dataset = _get(client, f"/api/datasets/{DATASET}")
        episode = _get(client, f"/api/datasets/{DATASET}/episodes/{CLIP_EPISODE}")
        export_clip(data_root, dataset["path"], episode, OUT_DIR / data["clip"]["file"])


if __name__ == "__main__":
    main()
