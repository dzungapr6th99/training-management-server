"""Dữ liệu mẫu nhỏ cho test Training app (spec 001, tasks T013) — không phải file test.

Dựng trong `tmp_path` một cây giống thư mục dữ liệu thật (LeRobot v3, outputs, results, logs, design) đủ để mọi
endpoint đọc có dữ liệu, không cần ~200 GB dữ liệu thật hay GPU.

`old_backend(...)` nạp package `apps/Training-Management-Server/backend/app` của bản cũ để làm chuẩn đối chiếu:
chỉ đọc code, trỏ cấu hình của nó vào cây mẫu bằng `monkeypatch`, không ghi gì vào thư mục bản cũ (spec FR-013).
"""

from __future__ import annotations

import json
import math
import os
import shutil
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import pyarrow as pa
import pyarrow.parquet as pq

from src.services.studio_db import SCHEMA, SCHEMA_VERSION, StudioPaths

REPO_ROOT = Path(__file__).resolve().parents[1]
OLD_BACKEND_DIR = REPO_ROOT / "apps" / "Training-Management-Server" / "backend"

FAKE_MP4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def _touch(path: Path, content: bytes | str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content, encoding="utf-8")


def _lerobot_dataset(
    root: Path,
    name: str,
    robot_type: str,
    dim: int,
    cams: list[str],
    episodes: list[tuple[str, int]],
    with_data: bool = True,
) -> None:
    """Một dataset LeRobot v3 tối thiểu: meta/info.json, meta/episodes/*.parquet, data/*.parquet, videos/*.mp4."""
    d = root / "datasets" / "lerobot" / name
    fps = 10
    total = sum(n for _, n in episodes)
    names = [f"j{i}" for i in range(dim)]
    features = {
        "observation.state": {"dtype": "float32", "shape": [dim], "names": names},
        "action": {"dtype": "float32", "shape": [dim], "names": names},
        **{f"observation.images.{c}": {"dtype": "video", "shape": [64, 64, 3]} for c in cams},
    }
    _write_json(
        d / "meta" / "info.json",
        {
            "codebase_version": "v3.0",
            "robot_type": robot_type,
            "total_episodes": len(episodes),
            "total_frames": total,
            "total_tasks": len({t for t, _ in episodes}),
            "fps": fps,
            "features": features,
        },
    )
    cols: dict[str, list] = {
        "episode_index": [],
        "tasks": [],
        "length": [],
        "dataset_from_index": [],
        "dataset_to_index": [],
        "data/chunk_index": [],
        "data/file_index": [],
    }
    for c in cams:
        for k in ("chunk_index", "file_index", "from_timestamp", "to_timestamp"):
            cols[f"videos/observation.images.{c}/{k}"] = []
    start, t0 = 0, 0.0
    for i, (task, n) in enumerate(episodes):
        cols["episode_index"].append(i)
        cols["tasks"].append([task])
        cols["length"].append(n)
        cols["dataset_from_index"].append(start)
        cols["dataset_to_index"].append(start + n)
        cols["data/chunk_index"].append(0)
        cols["data/file_index"].append(0)
        for c in cams:
            cols[f"videos/observation.images.{c}/chunk_index"].append(0)
            cols[f"videos/observation.images.{c}/file_index"].append(0)
            cols[f"videos/observation.images.{c}/from_timestamp"].append(t0)
            cols[f"videos/observation.images.{c}/to_timestamp"].append(t0 + n / fps)
        start += n
        t0 += n / fps
    meta_file = d / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    meta_file.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(cols), meta_file)
    if not with_data:
        return
    data_file = d / "data" / "chunk-000" / "file-000.parquet"
    data_file.parent.mkdir(parents=True, exist_ok=True)
    with pq.ParquetWriter(
        data_file,
        pa.schema(
            [
                ("observation.state", pa.list_(pa.float32())),
                ("action", pa.list_(pa.float32())),
                ("frame_index", pa.int64()),
                ("episode_index", pa.int64()),
            ]
        ),
    ) as w:
        for i, (_, n) in enumerate(episodes):  # một row group mỗi episode, như LeRobot
            w.write_table(
                pa.table(
                    {
                        "observation.state": [[float(i + f / 10)] * dim for f in range(n)],
                        "action": [[float(i - f / 10)] * dim for f in range(n)],
                        "frame_index": list(range(n)),
                        "episode_index": [i] * n,
                    },
                    schema=w.schema,
                )
            )
    for c in cams:
        _touch(d / "videos" / f"observation.images.{c}" / "chunk-000" / "file-000.mp4", FAKE_MP4)


def _checkpoint(root: Path, run: str, step: str, dataset: str, dim: int, cams: list[str]) -> None:
    pm = root / "outputs" / run / "checkpoints" / step / "pretrained_model"
    _write_json(
        pm / "config.json",
        {
            "type": "smolvla",
            "input_features": {
                "observation.state": {"type": "STATE", "shape": [dim]},
                **{f"observation.images.{c}": {"type": "VISUAL", "shape": [3, 256, 256]} for c in cams},
            },
            "output_features": {"action": {"type": "ACTION", "shape": [dim]}},
            "chunk_size": 50,
            "n_action_steps": 8,
        },
    )
    _write_json(pm / "train_config.json", {"dataset": {"repo_id": f"local/{dataset}"}, "steps": 200, "batch_size": 8})
    _touch(pm / "model.safetensors", b"\x00" * 16)


def _eval_result(root: Path, file: str, tag: str, k: int, n: int, step: str, split: str, seconds: float, ok_ci=True):
    lo, hi = wilson(k, n)
    if not ok_ci:
        lo, hi = lo + 0.05, hi
    _write_json(
        root / "results" / file,
        {
            "tag": tag,
            "n_episodes": n,
            "n_success": k,
            "success_rate": round(k / n, 4),
            "wilson95": [lo, hi],
            "complete": True,
            "infer_ms_mean": 41.5,
            "infer_ms_max": 88.0,
            "vram_peak_gib": 3.2,
            "wall_seconds": 600,
            "started": f"2026-11-1{len(tag) % 9}T10:00:00",
            "server_info": {"policy_type": "smolvla"},
            "config": {
                "checkpoint": f"outputs\\smolvla_pallet_l1\\checkpoints\\{step}\\pretrained_model",
                "sim_script": "scripts/humanoid_pallet_sim.py",
                "extra_sim_args": ["--level", "1", "--split", split],
                "exec_steps": 8,
                "episode_seconds": seconds,
                "seeds": [100000, 100000 + n - 1],
            },
        },
    )


@dataclass(frozen=True)
class SampleTree:
    data_root: Path
    assets_root: Path

    def paths(self, db: Path, train_python: Path | None = None) -> StudioPaths:
        return StudioPaths(db=db, data_root=self.data_root, assets_root=self.assets_root, train_python=train_python)


def make_sample_tree(base: Path) -> SampleTree:
    """Cây dữ liệu mẫu: 3 dataset, 1 run 2 checkpoint, 3 eval + 1 expert + 1 file hỏng, log, design."""
    root, assets = base / "data_root", base / "assets_root"
    _lerobot_dataset(
        root,
        "yellowarm_pallet_l1",
        "humanoid_yellowarm_isaac",
        16,
        ["camera1", "camera2"],
        [("pick red cube", 4), ("pick blue cylinder", 3), ("pick red cube", 5)],
    )
    _lerobot_dataset(
        root, "yellowarm_pallet_l1_dropframes", "humanoid_yellowarm_isaac", 16, ["camera1"], [("pick red cube", 3)]
    )
    _lerobot_dataset(
        root,
        "dual_orca_pick_v1",
        "yellowarm_two_orca_isaac",
        18,
        ["camera1"],
        [("grasp sphere", 4)],
        with_data=False,  # bản sao chỉ có metadata
    )
    _write_json(root / "results" / "dataset_stats.json", {"sets": {"l1": {"coverage": {"red": 2, "blue": 1}}}})
    for step in ("000100", "000200"):
        _checkpoint(root, "smolvla_pallet_l1", step, "yellowarm_pallet_l1", 16, ["camera1", "camera2"])
    _write_json(
        root / "results" / "train_smolvla_pallet_l1.json",
        {
            "run": "smolvla_pallet_l1",
            "model": "smolvla",
            "dataset": "datasets/lerobot/yellowarm_pallet_l1",
            "init": "models/smolvla_base_humanoid",
            "steps": 200,
            "batch_size": 8,
            "finished": True,
            "wall_hours": 0.5,
            "peak_mem_gb_logged": 5.1,
            "final_loss_mean_last5_logs": 0.0312,
            "loss_first_log": 0.9,
            "checkpoints": ["000100", "000200"],
            "command": "python -m lerobot.scripts.lerobot_train ...",
            "log": "logs/train_smolvla_pallet_l1.log",
        },
    )
    _eval_result(root, "eval_l1_color.json", "eval_l1_color", 15, 20, "000200", "heldout_color", 30.0)
    _eval_result(root, "eval_l1_shape.json", "eval_l1_shape", 9, 20, "000200", "heldout_shape", 30.0)
    _eval_result(root, "eval_l1_short.json", "eval_l1_short", 12, 20, "000100", "train", 20.0, ok_ci=False)
    lines = [{"try": i, "seed": 100000 + i, "success": i % 3 != 0, "level": 1, "split": "train"} for i in range(6)]
    _touch(root / "results" / "expert_l1.json", "\n".join(json.dumps(x) for x in lines) + "\n")
    _touch(root / "results" / "broken.json", "{ not json")
    log_lines = [f"step:{s} smpl:{s * 8} ep:1 epch:0.1 loss:{1 / (s + 1):.4f}" for s in (20, 40, 60, 80, 100)]
    log_lines += ["step:1K smpl:8K ep:2 epch:0.2 loss:0.0500"]
    _touch(root / "logs" / "train_smolvla_pallet_l1.log", "\n".join(log_lines) + "\n")
    _touch(root / "logs" / "train_smolvla_pallet_l1_try1.log", "step:5 smpl:40 ep:1 epch:0.1 loss:9.0\n")
    job_log = [f"[studio] line {i}" for i in range(5)] + ["Training: 10%|# | 1/10 [00:01<00:09, 1.0it/s]"]
    job_log += ["Training: 50%|##### | 5/10 [00:05<00:05, 1.0it/s]", "[studio] done"]
    _touch(root / "logs" / "studio" / "job_1.log", "\n".join(job_log) + "\n")
    _write_json(root / "scripts" / "data" / "humanoid.json", {"arms": 2, "dof_per_arm": 8})
    # design: yellowarm có đủ URDF + USD; dual có usd_ros + embodiment.yaml; thư mục bị bỏ qua khi liệt kê
    yd = assets / "design" / "yellowarm" / "urdf_usd" / "yellowarm_description" / "robots"
    _touch(yd / "yellow_arm.urdf", "<robot name='yellow_arm'/>")
    _touch(yd / "yellow_arm" / "yellow_arm.usd", "#usda 1.0")
    dd = assets / "design" / "yellowarm_orca_dual"
    _touch(dd / "YellowArm_Two_ORCA.urdf", "<robot/>")
    _touch(dd / "usd" / "YellowArm_Two_ORCA_sim.usda", "#usda 1.0")
    _touch(dd / "usd" / "YellowArm_Two_ORCA_ros.usda", "#usda 1.0")
    _touch(dd / "embodiment.yaml", "arms: 2\nhand: orca\n")
    _touch(dd / "meshes" / "ignored.urdf", "<robot/>")
    _touch(assets / "design" / "_private" / "x.urdf", "<robot/>")
    return SampleTree(root, assets)


# Robot bản cũ lấy từ registry mà cây mẫu không có thư mục trong design/. Bản mới chỉ nhận robot có trên đĩa (054bf18),
# nên test đối chiếu khai báo các robot này bằng `robot.json` (không thư mục asset) để hai bản lập chỉ mục cùng một tập robot.
OLD_REGISTRY_ONLY_ROBOTS = (
    "franka_fr3", "openarm", "orcahand", "wheeled_humanoid", "yellowarm_orca_left", "yellowarm_orca_right",
)


def declare_old_registry_robots(tree: SampleTree) -> None:
    from src.services.studio_registry import ROBOTS

    robots = [{"id": rid, "name": ROBOTS[rid]["name"], "design_dir": None} for rid in OLD_REGISTRY_ONLY_ROBOTS]
    _write_json(tree.assets_root / "design" / "registry_only" / "robot.json", {"robots": robots})


# Tác vụ bản mới chủ ý đổi so với bản cũ: franka_shelf_pick đã gộp sang shelfpicking_local_data (89cb88a, spec 008).
RETIRED_TASKS = frozenset({"franka_shelf_pick"})


NEW_CATALOG_COLUMNS = ("sensors", "features")


def index_row_for_parity(table: str, row: dict) -> dict:
    """Dòng chỉ mục bỏ các khác biệt có chủ đích giữa hai bản (dùng cho cả hai phía của phép so):
    `source` của robot ghi `disk` (bản mới) hay `registry` (bản cũ); tên, mô tả, trạng thái của tác vụ đã gộp."""
    # cột catalog chỉ bản mới có (robot.sensors, dataset.features / sensors; nhánh của Dũng 11/12)
    row = {k: v for k, v in row.items() if not (table in ("robot", "dataset") and k in NEW_CATALOG_COLUMNS)}
    if table == "robot" and row.get("source"):
        return {**row, "source": row["source"].replace("disk", "registry")}
    if table == "task" and row.get("id") in RETIRED_TASKS:
        return {k: v for k, v in row.items() if k not in ("name", "status", "description")}
    return row


def make_db(path: Path) -> Path:
    """DB đúng schema, chưa có dữ liệu (như `db.init()` của bản cũ, nhưng chỉ dùng trong test)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    # Cột catalog mới (robot.sensors, dataset.features / sensors): bản cũ không có, indexer mới tự thêm khi reindex
    # (như DB thật đang chạy). Bỏ đi để indexer bản cũ, chèn theo vị trí, vẫn làm chuẩn đối chiếu được.
    for table, column in (("robot", "sensors"), ("dataset", "features"), ("dataset", "sensors")):
        con.execute(f"ALTER TABLE {table} DROP COLUMN {column}")
    con.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
    con.commit()
    con.close()
    return path


TS = "2026-11-10T10:00:00"


def seed_user_rows(db_path: Path) -> None:
    """Hàng thuộc nhóm người dùng / lịch sử (data-model.md): gán, lịch sử gán, robot / model chỉnh tay, job."""
    con = sqlite3.connect(db_path)
    con.executemany(
        "INSERT INTO robot_user (id, data, hidden, custom, updated) VALUES (?,?,?,?,?)",
        [
            ("openarm", "{}", 1, 0, TS),  # robot có sẵn bị ẩn
            (
                "my_arm",
                json.dumps(
                    {
                        "name": "Cánh tay thử",
                        "kind": "arm",
                        "status": "design",
                        "state_dim": 8,
                        "action_dim": 8,
                        "cameras": ["camera1"],
                        "design_dir": "yellowarm",
                        "urdf": "urdf_usd/yellowarm_description/robots/yellow_arm.urdf",
                        "usd": "urdf_usd/yellowarm_description/robots/yellow_arm/yellow_arm.usd",
                        "usd_ros": None,
                    },
                    ensure_ascii=False,
                ),
                0,
                1,
                TS,
            ),
        ],
    )
    con.executemany(
        "INSERT INTO model_user (id, data, hidden, custom, updated) VALUES (?,?,?,?,?)",
        [
            ("smolvla_pallet_l1/000100", json.dumps({"name": "checkpoint đầu", "notes": "thử"}), 0, 0, TS),
            (
                "custom/ban-dang-ky",
                json.dumps(
                    {
                        "path": "outputs/smolvla_pallet_l1/checkpoints/000200/pretrained_model",
                        "name": "Bản đăng ký",
                        "notes": None,
                        "robot_id": "humanoid_yellowarm",
                        "dataset_id": "yellowarm_pallet_l1",
                        "status": "custom",
                    }
                ),
                0,
                1,
                TS,
            ),
        ],
    )
    con.executemany(
        "INSERT INTO assignment VALUES (?,?,?,?,?)",
        [
            ("humanoid_yellowarm", "model", "smolvla_pallet_l1/000200", "bản tốt nhất", TS),
            ("humanoid_yellowarm", "dataset", "yellowarm_pallet_l1", None, TS),
        ],
    )
    con.executemany(
        "INSERT INTO assignment_history (robot_id, slot, ref_id, note, at) VALUES (?,?,?,?,?)",
        [
            ("humanoid_yellowarm", "model", "smolvla_pallet_l1/000100", None, "2026-11-09T09:00:00"),
            ("humanoid_yellowarm", "model", "smolvla_pallet_l1/000200", "bản tốt nhất", TS),
        ],
    )
    cmd = json.dumps(["python", "-m", "lerobot.scripts.lerobot_train", "--steps=200"])
    con.executemany(
        "INSERT INTO job (type, name, status, command, params, gpu, pid, log, created, started, ended, exit_code, result)"
        " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        [
            (
                "train",
                "smolvla_pallet_l1",
                "succeeded",
                cmd,
                json.dumps({"run": "smolvla_pallet_l1", "dataset": "yellowarm_pallet_l1", "steps": 200}),
                1,
                4242,
                "logs/studio/job_1.log",
                TS,
                TS,
                "2026-11-10T10:30:00",
                0,
                json.dumps({"summary": "results/train_smolvla_pallet_l1.json", "finished": True}),
            ),
            ("train", "run_cho", "queued", cmd, json.dumps({"run": "run_cho"}), 1, None, None, TS, None, None, None, None),
        ],
    )
    con.commit()
    con.close()


def copy_db(src: Path, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    return dst


# --------------------------------------------------------------------------------------------- bản cũ (chuẩn)
@dataclass
class OldBackend:
    app: object
    config: ModuleType
    db: ModuleType
    indexer: ModuleType
    episodes: ModuleType
    manage: ModuleType
    jobs: ModuleType


def _import_old_package() -> dict[str, ModuleType]:
    """Nạp package `app` của bản cũ một lần (chỉ đọc file, không ghi)."""
    if "app.main" not in sys.modules:
        sys.path.insert(0, str(OLD_BACKEND_DIR))
        write_bytecode = sys.dont_write_bytecode
        sys.dont_write_bytecode = True  # không sinh __pycache__ trong thư mục bản cũ (spec FR-013)
        # Bản cũ (sau PR #27 của Dũng) đọc `training-management-server/.env` lúc import và ghi vào os.environ: trỏ tới
        # file không có để biến của máy dev không lọt vào test (kể cả Settings của backend mới).
        env_file = os.environ.get("STUDIO_ENV_FILE")
        os.environ["STUDIO_ENV_FILE"] = str(OLD_BACKEND_DIR / "_khong_co_env_trong_test")
        try:
            import app.main  # noqa: F401  (package của backend cũ)
        finally:
            sys.dont_write_bytecode = write_bytecode
            sys.path.remove(str(OLD_BACKEND_DIR))
            if env_file is None:
                os.environ.pop("STUDIO_ENV_FILE", None)
            else:
                os.environ["STUDIO_ENV_FILE"] = env_file
    return {n: sys.modules[f"app.{n}"] for n in ("main", "config", "db", "indexer", "episodes", "manage", "jobs")}


def old_backend(monkeypatch, tree: SampleTree, db_path: Path, train_python: Path | None = None) -> OldBackend:
    """Bản cũ trỏ vào cây mẫu + `db_path` (không bao giờ là DB thật của bản cũ). Không chạy startup."""
    m = _import_old_package()
    c, root = m["config"], tree.data_root
    # Tên trong `config.py` của bản cũ sau PR #27 (Dũng, `d488ae9`): bỏ `REPO`, thêm `DATA_ROOTS`, `TRAIN_PYTHON`.
    settings = {
        "ROOT": root,
        "DESIGN": tree.assets_root / "design",
        "DATASETS": root / "datasets" / "lerobot",
        "OUTPUTS": root / "outputs",
        "RESULTS": root / "results",
        "LOGS": root / "logs",
        "MODELS": root / "models",
        "HUMANOID_JSON": root / "scripts" / "data" / "humanoid.json",
        "DB_PATH": db_path,
        "TRAIN_PYTHON": train_python or (root / "env" / "python.exe"),
    }
    settings["DATA_ROOTS"] = (root, *(settings[k] for k in ("DATASETS", "OUTPUTS", "RESULTS", "LOGS", "MODELS")))
    for attr, value in settings.items():
        monkeypatch.setattr(c, attr, value)
    monkeypatch.setattr(m["db"], "DB_PATH", db_path)
    j = m["jobs"]
    monkeypatch.setattr(j, "JOB_LOGS", root / "logs" / "studio")
    monkeypatch.setattr(j, "ENV_PY", train_python or (root / "env" / "python.exe"))
    monkeypatch.setattr(j, "TRAIN_MODULE", [str(train_python or (root / "env" / "python.exe")), "-m", "lerobot.scripts.lerobot_train"])
    monkeypatch.setattr(
        j, "SMOLVLA_BASE", {16: root / "models" / "smolvla_base_humanoid", 8: root / "models" / "smolvla_base_yellowarm"}
    )
    m["episodes"].video_path.cache_clear()
    m["episodes"]._cache.clear()
    return OldBackend(m["main"].app, c, m["db"], m["indexer"], m["episodes"], m["manage"], j)


def index_with_old_backend(monkeypatch, tree: SampleTree, db_path: Path, seed: bool = True) -> Path:
    """Dựng DB đã lập chỉ mục bằng indexer của bản cũ (chuẩn đối chiếu; tạm dùng cho test US1 tới khi có reindex mới)."""
    if db_path.exists():
        db_path.unlink()
    make_db(db_path)
    if seed:
        seed_user_rows(db_path)
    old = old_backend(monkeypatch, tree, db_path)
    old.indexer.reindex()
    return db_path
