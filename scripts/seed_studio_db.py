"""Dựng `studio.db` mẫu cho máy dev (ADR-012) — không cần dữ liệu thật ~200 GB.

Vì sao tồn tại: backend mới (`src/`) và frontend `apps/ai-frontend` đọc chỉ mục SQLite mà
indexer của `apps/Training-Management-Server` dựng từ thư mục dự án. Máy không có dữ liệu thì
không có file đó, nên không làm hay thử được màn nào. Script này tạo file cùng schema (lấy
nguyên `SCHEMA` của app cũ) và điền **số liệu minh họa** cho cánh tay robot, theo wireframe v1.2.

Mọi số ở đây là minh họa (constitution III): không dùng cho báo cáo, video kết quả hay pilot.
Khoảng tin cậy Wilson 95% tính bằng cùng công thức với `eval_harness.py` để dữ liệu mẫu nhất quán.

Chạy từ thư mục gốc repo:

    .venv/Scripts/python.exe scripts/seed_studio_db.py            # ghi vào STUDIO_DB_PATH, log job vào <STUDIO_DATA_ROOT>/logs/studio
    .venv/Scripts/python.exe scripts/seed_studio_db.py --out x.db # ghi vào file khác
    .venv/Scripts/python.exe scripts/seed_studio_db.py --force    # ghi đè file đã có

File `*.db` nằm trong .gitignore, không commit.
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEGACY_BACKEND = ROOT / "apps" / "Training-Management-Server" / "backend"

ARM_CAMS = ["camera1", "camera2", "camera3"]


def legacy_schema() -> tuple[str, int]:
    """Schema của app cũ, để file mẫu y như file indexer dựng."""
    sys.path.insert(0, str(LEGACY_BACKEND))
    from app import db as legacy_db  # noqa: PLC0415 — chỉ cần khi chạy script

    return legacy_db.SCHEMA, legacy_db.SCHEMA_VERSION


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Cùng công thức với `eval_harness.wilson` (khoảng tin cậy Wilson 95%)."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)


def j(value: object) -> str:
    return json.dumps(value, ensure_ascii=False)


ROBOTS = [
    # id, name, kind, status, description, state_dim, action_dim, cameras, design_dir, urdf, usd, notes, usd_ros
    (
        "yellowarm",
        "YellowArm (một tay + gripper)",
        "arm",
        "active",
        "Cánh tay YellowArm 7 khớp + gripper (minh họa).",
        8,
        8,
        ARM_CAMS,
        "yellowarm",
        "urdf/yellow_arm.urdf",
        "usd/yellow_arm.usd",
        None,
        None,
    ),
    (
        "yellowarm_b",
        "YellowArm B (thiếu USD)",
        "arm",
        "active",
        "Cánh tay thứ hai, chưa có USD nên chưa chạy sim (minh họa).",
        8,
        8,
        ARM_CAMS,
        "yellowarm",
        "urdf/yellow_arm.urdf",
        None,
        None,
        None,
    ),
    (
        "humanoid_yellowarm",
        "Humanoid 2×YellowArm + gripper",
        "humanoid",
        "deprecated",
        "Robot của dự án cũ (tác vụ pallet), ngoài phạm vi (PRD Non-goal 5).",
        16,
        16,
        ARM_CAMS,
        "yellowarm",
        "urdf/yellow_arm.urdf",
        "usd/yellow_arm.usd",
        "Dự án cũ.",
        None,
    ),
]

TASKS = [
    # id, name, robot_id, status, description, levels, splits, seeds, sim_script
    (
        "pick_place",
        "Gắp vật đặt vào hộp",
        "yellowarm",
        "active",
        "Tác vụ gắp của cánh tay robot (minh họa).",
        [1, 2],
        ["train", "unseen_object"],
        {"train": [0, 499], "test": [500, 599]},
        "scripts/yellowarm_sim.py",
    ),
    (
        "stack_two",
        "Xếp hai khối",
        "yellowarm",
        "design",
        "Dự kiến, chưa có dataset (minh họa).",
        [2],
        ["train", "unseen_object"],
        None,
        None,
    ),
    (
        "humanoid_pallet",
        "Pallet 2×3 (dự án cũ)",
        "humanoid_yellowarm",
        "deprecated",
        "Tác vụ của dự án cũ, ngoài phạm vi (PRD Non-goal 5).",
        [1, 2],
        ["train", "heldout_color"],
        None,
        None,
    ),
]

STATS = {"action": {"mean": [0.0] * 8, "std": [1.0] * 8}, "observation.state": {"mean": [0.0] * 8, "std": [1.0] * 8}}

DATASETS = [
    # id, robot, task, robot_type, status, note, episodes, frames, fps, size_bytes, video_files, stats
    (
        "sim-gen-v3",
        "yellowarm",
        "pick_place",
        "yellowarm_isaac",
        "ok",
        "Sinh từ Isaac Sim (minh họa).",
        400,
        120_000,
        30.0,
        18_400_000_000,
        1200,
        STATS,
    ),
    (
        "sim-gen-v2",
        "yellowarm",
        "pick_place",
        "yellowarm_isaac",
        "superseded",
        "Bản cũ, thay bằng sim-gen-v3.",
        250,
        75_000,
        30.0,
        11_200_000_000,
        750,
        STATS,
    ),
    (
        "real-ep-600",
        "yellowarm_b",
        "pick_place",
        "yellowarm_real",
        "ok",
        "Ghi trên robot thật; thiếu thống kê chuẩn hóa (minh họa cho cổng 1 chặn).",
        600,
        180_000,
        30.0,
        26_000_000_000,
        1800,
        None,
    ),
    (
        "pallet-v3",
        "humanoid_yellowarm",
        "humanoid_pallet",
        "humanoid_yellowarm_isaac",
        "deprecated",
        "Dự án cũ.",
        200,
        90_000,
        30.0,
        40_000_000_000,
        600,
        None,
    ),
]

RUNS = [
    # id, model_type, dataset_id, steps, batch, finished, wall_hours, peak_mem_gb, final_loss, loss_first, checkpoints
    ("run-0715", "smolvla", "sim-gen-v3", 20_000, 8, 1, 6.1, 21.4, 0.09, 1.82, ["ckpt-15", "ckpt-18"]),
    ("run-0714", "act", "sim-gen-v2", 50_000, 8, 1, 3.4, 9.8, 0.12, 2.40, ["ckpt-12"]),
    ("run-0716", "smolvla", "sim-gen-v3", 8_000, 8, 0, 2.4, 21.1, 0.31, 1.95, []),
]

MODELS = [
    # id, run_id, checkpoint, model_type, dataset_id, robot_id, state, action, cameras, chunk, n_action_steps, status, name
    (
        "run-0715/ckpt-15",
        "run-0715",
        "ckpt-15",
        "smolvla",
        "sim-gen-v3",
        "yellowarm",
        8,
        8,
        ARM_CAMS,
        50,
        50,
        "final",
        "ckpt-15",
    ),
    (
        "run-0715/ckpt-18",
        "run-0715",
        "ckpt-18",
        "smolvla",
        "sim-gen-v3",
        "yellowarm",
        8,
        8,
        ARM_CAMS,
        50,
        50,
        "final",
        "ckpt-18",
    ),
    (
        "run-0714/ckpt-12",
        "run-0714",
        "ckpt-12",
        "act",
        "sim-gen-v2",
        "yellowarm",
        8,
        8,
        ARM_CAMS,
        100,
        100,
        "final",
        "ckpt-12",
    ),
    (
        "run-0702/ckpt-22",
        None,
        "ckpt-22",
        "act",
        "sim-gen-v2",
        "yellowarm",
        8,
        8,
        ["camera1"],
        100,
        100,
        "custom",
        "ckpt-22 (camera lệch)",
    ),
]

EVALS = [
    # model_id, level, split, n, k, infer_ms, infer_ms_max
    ("run-0715/ckpt-15", 1, "train", 75, 61, 41.0, 88.0),
    ("run-0715/ckpt-15", 1, "unseen_object", 75, 33, 41.5, 90.0),
    ("run-0715/ckpt-18", 1, "train", 75, 54, 40.2, 85.0),
    ("run-0715/ckpt-18", 1, "unseen_object", 75, 26, 40.8, 86.0),
    ("run-0714/ckpt-12", 1, "train", 75, 47, 18.3, 30.0),
    ("run-0714/ckpt-12", 2, "train", 12, 5, 18.9, 31.0),  # dưới 20 lần thử: màn Evals phải ghi "chưa đủ lần thử"
]


def seed(out: Path, logs_dir: Path | None = None) -> dict[str, int]:
    schema, version = legacy_schema()
    out.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(out)
    try:
        con.executescript(schema)
        con.execute(f"PRAGMA user_version = {int(version)}")
        for r in ROBOTS:
            con.execute(
                "INSERT INTO robot (id, name, kind, status, description, state_dim, action_dim, cameras, design_dir, urdf, usd, "
                "notes, usd_ros, source, hidden) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?, 'registry', 0)",
                (*r[:7], j(r[7]), *r[8:]),
            )
        for t in TASKS:
            con.execute(
                "INSERT INTO task VALUES (?,?,?,?,?,?,?,?,?)",
                (*t[:5], j(t[5]), j(t[6]), j(t[7]) if t[7] else None, t[8]),
            )
        dims = {r[0]: (r[5], r[6]) for r in ROBOTS}  # số chiều state / action của dataset = của robot
        for d in DATASETS:
            did, robot, task, rtype, status, note, eps, frames, fps, size, videos, stats = d
            state_dim, action_dim = dims[robot]
            con.execute(
                "INSERT INTO dataset VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    did,
                    f"datasets/lerobot/{did}",
                    robot,
                    task,
                    rtype,
                    status,
                    note,
                    eps,
                    frames,
                    fps,
                    1,
                    state_dim,
                    action_dim,
                    j(ARM_CAMS),
                    j({"action": [f"a{i}" for i in range(action_dim)]}),
                    size,
                    videos,
                    j(stats) if stats else None,
                ),
            )
        for r in RUNS:
            rid, mtype, ds, steps, batch, finished, hours, mem, loss, loss0, ckpts = r
            con.execute(
                "INSERT INTO train_run VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    rid,
                    mtype,
                    ds,
                    "pretrained" if mtype == "smolvla" else "scratch",
                    steps,
                    batch,
                    finished,
                    hours,
                    mem,
                    loss,
                    loss0,
                    j(ckpts),
                    ckpts[-1] if ckpts else None,
                    None,
                    f"logs/train_{rid}.log",
                    "disk",
                ),
            )
        for m in MODELS:
            mid, rid, ckpt, mtype, ds, robot, sd, ad, cams, chunk, nas, status, name = m
            con.execute(
                "INSERT INTO model (id, run_id, checkpoint, model_type, dataset_id, robot_id, path, state_dim, action_dim, "
                "cameras, chunk_size, n_action_steps, status, size_bytes, name, notes, source, hidden) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,0)",
                (
                    mid,
                    rid,
                    ckpt,
                    mtype,
                    ds,
                    robot,
                    f"outputs/{mid}",
                    sd,
                    ad,
                    j(cams),
                    chunk,
                    nas,
                    status,
                    900_000_000,
                    name,
                    "Minh họa.",
                    "disk" if rid else "user",
                ),
            )
        for i, (mid, level, split, n, k, inf, inf_max) in enumerate(EVALS):
            lo, hi = wilson(k, n)
            run_id, ckpt = mid.split("/")
            con.execute(
                "INSERT INTO eval_run VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    f"eval_{ckpt}_L{level}_{split}",
                    "eval",
                    mid,
                    run_id,
                    ckpt,
                    "pick_place",
                    level,
                    split,
                    n,
                    k,
                    round(k / n, 4),
                    lo,
                    hi,
                    1,
                    10,
                    20.0,
                    500,
                    500 + n - 1,
                    1,
                    inf,
                    inf_max,
                    6.2,
                    3600.0,
                    f"2026-11-1{5 + i % 2}T1{i}:00:00",
                    "smolvla" if "0715" in mid else "act",
                    f"results/eval_{ckpt}_L{level}_{split}.json",
                    1,
                ),
            )
        jobs = [
            (
                "train",
                "run-0715",
                "succeeded",
                {
                    "run": "run-0715",
                    "dataset": "sim-gen-v3",
                    "model": "smolvla",
                    "steps": 20000,
                    "batch_size": 8,
                    "init": "models/smolvla_base_yellowarm",
                },
                "2026-11-15T08:00:00",
                "2026-11-15T14:06:00",
                0,
            ),
            (
                "train",
                "run-0716",
                "running",
                {
                    "run": "run-0716",
                    "dataset": "sim-gen-v3",
                    "model": "smolvla",
                    "steps": 20000,
                    "batch_size": 8,
                    "init": "models/smolvla_base_yellowarm",
                },
                "2026-11-16T09:00:00",
                None,
                None,
            ),
            (
                "train",
                "run-0711",
                "failed",
                {
                    "run": "run-0711",
                    "dataset": "real-ep-600",
                    "model": "smolvla",
                    "steps": 20000,
                    "batch_size": 8,
                    "init": "models/smolvla_base_yellowarm",
                },
                "2026-11-14T10:00:00",
                "2026-11-14T10:02:00",
                1,
            ),
        ]
        for job_id, (jtype, name, status, params, started, ended, code) in enumerate(jobs, start=1):
            con.execute(
                "INSERT INTO job (id, type, name, status, command, params, gpu, pid, log, created, started, ended, exit_code, "
                "result) VALUES (?,?,?,?,?,?,1,NULL,?,?,?,?,?,NULL)",
                (
                    job_id,
                    jtype,
                    name,
                    status,
                    j(["python", "train_pipeline.py"]),
                    j(params),
                    f"logs/studio/job_{job_id}.log",
                    started,
                    started,
                    ended,
                    code,
                ),
            )
            if logs_dir is not None:
                write_job_log(logs_dir / f"job_{job_id}.log", name, status, params)
        con.execute(
            "INSERT INTO assignment VALUES ('yellowarm','dataset','sim-gen-v3','Minh họa.','2026-11-15T15:00:00')"
        )
        con.execute(
            "INSERT INTO assignment VALUES ('yellowarm','model','run-0715/ckpt-18','Minh họa.','2026-11-15T15:05:00')"
        )
        con.execute(
            "INSERT INTO assignment_history (robot_id, slot, ref_id, note, at) "
            "VALUES ('yellowarm','model','run-0715/ckpt-18','Minh họa.','2026-11-15T15:05:00')"
        )
        if logs_dir is not None:
            for rid, _mtype, _ds, steps, _batch, finished, _h, _mem, loss, loss0, _ckpts in RUNS:
                write_train_log(logs_dir.parent / f"train_{rid}.log", steps, loss0, loss, finished)
        # Khóa theo tên bảng, như `meta.counts` do indexer của app cũ ghi.
        counts = {
            "robot": len(ROBOTS),
            "task": len(TASKS),
            "dataset": len(DATASETS),
            "train_run": len(RUNS),
            "model": len(MODELS),
            "eval_run": len(EVALS),
        }
        con.execute("INSERT INTO meta VALUES ('indexed_at', '2026-11-16T09:00:00')")
        con.execute("INSERT INTO meta VALUES ('counts', ?)", (j(counts),))
        con.execute("INSERT INTO meta VALUES ('seed', 'scripts/seed_studio_db.py: dữ liệu minh họa')")
        con.commit()
    finally:
        con.close()
    return counts


def write_job_log(path: Path, run: str, status: str, params: dict) -> None:
    """Log mẫu cho màn Jobs. Không ghi đè log đã có (log thật của máy có job chạy)."""
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"[studio] job {run} start (log minh họa, scripts/seed_studio_db.py)"]
    if status == "failed":
        lines += [
            "Traceback (most recent call last):",
            "ValueError: dataset thiếu thống kê chuẩn hóa (meta/stats.json)",
        ]
    else:
        last = params["steps"] if status == "succeeded" else params["steps"] * 2 // 5
        for step in range(2000, last + 1, 2000):
            lines.append(
                f"step:{step / 1000:g}K smpl:{step * 8 / 1000:g}K ep:1 epch:0.1 loss:{max(0.09, 1.8 - step / 12000):.3f}"
            )
        lines.append(f"Training: {last * 100 // params['steps']}%|####      | {last}/{params['steps']} [12.3step/s]")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_train_log(path: Path, steps: int, loss_first: float, loss_final: float, finished: int) -> None:
    """Log huấn luyện mẫu (dòng `step:.. loss:..` như LeRobot) cho đường loss ở màn Training. Không ghi đè log đã có."""
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    last = steps if finished else steps * 2 // 5  # run chưa xong dừng ở 40%
    n = 40
    lines = [f"[seed] log minh họa, scripts/seed_studio_db.py ({path.name})"]
    for i in range(1, n + 1):
        step = last * i // n
        # Loss giảm dần từ loss_first về loss_final (dạng mũ), thêm dao động nhỏ cho giống log thật.
        frac = i / n
        loss = loss_final + (loss_first - loss_final) * (0.04**frac) + 0.02 * ((i * 7) % 5 - 2) / 2
        lines.append(f"step:{step / 1000:g}K smpl:{step * 8 / 1000:g}K ep:1 epch:{frac:.2f} loss:{max(loss, 0.01):.3f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _setting_path(name: str) -> Path | None:
    """Đường dẫn từ `src.config` (đọc .env); None khi biến chưa đặt. Tương đối thì tính từ gốc repo."""
    sys.path.insert(0, str(ROOT))
    from src.config import get_settings  # noqa: PLC0415

    value = getattr(get_settings(), name)
    if not value:
        return None
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def default_out() -> Path | None:
    """`STUDIO_DB_PATH`: nơi backend mới đọc chỉ mục."""
    return _setting_path("studio_db_path")


def default_logs_dir() -> Path | None:
    """`<STUDIO_DATA_ROOT>/logs/studio`: nơi backend mới đọc log job (`StudioJobs`)."""
    root = _setting_path("studio_data_root")
    return root / "logs" / "studio" if root else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Dựng studio.db mẫu (số liệu minh họa) cho máy dev.")
    ap.add_argument("--out", type=Path, default=None, help="file đích (mặc định: STUDIO_DB_PATH)")
    ap.add_argument("--force", action="store_true", help="ghi đè nếu file đã có")
    ap.add_argument(
        "--logs-dir",
        type=Path,
        default=None,
        help="nơi ghi log job mẫu (mặc định: logs/studio của Training app khi không có --out)",
    )
    args = ap.parse_args(argv)
    out = args.out or default_out()
    if out is None:
        print("[seed] chưa đặt STUDIO_DB_PATH trong .env (xem .env.example); hoặc dùng --out <file>")
        return 2
    logs_dir = args.logs_dir or (None if args.out else default_logs_dir())
    if logs_dir is None and not args.out:
        print("[seed] chưa đặt STUDIO_DATA_ROOT: không ghi log job mẫu, màn log job và đường loss sẽ báo 503")
    if out.exists():
        if not args.force:
            print(f"[seed] {out} đã có; thêm --force để ghi đè (mất chỉnh sửa, gán robot, lịch sử job trong file đó)")
            return 1
        out.unlink()
    counts = seed(out, logs_dir)
    print(f"[seed] đã tạo {out} (dữ liệu minh họa): {counts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
