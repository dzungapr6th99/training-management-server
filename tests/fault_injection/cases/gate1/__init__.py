"""Dataset/model metadata, embodiment and actual checkpoint normalizer files."""

from __future__ import annotations

import copy
import json
import shutil
import sqlite3
from pathlib import Path

from fastapi.testclient import TestClient

from src.services.embodiment_check import load_embodiment
from src.services.studio_db import SCHEMA, SCHEMA_VERSION, StudioPaths
from tests.fault_injection.cases.normalizer import CASES as NORMALIZER_CASES
from tests.fault_injection.common import (
    NORM_FILE,
    ROOT,
    dump,
    insert,
    make_app,
    normalizer,
    require_fixture_path,
    selected_check,
)

# Each case changes one property of the same synthetic 18-D dual ORCA control.
CASES = [
    ("G01", "Mẫu chuẩn", "Không cài lỗi; normalizer std=0.2", "joint_convention", "pass"),
    ("G02", "Thiếu stats", "Bỏ meta/stats.json và stats khỏi chỉ mục", "dataset_stats", "fail"),
    ("G03", "Sai camera", "Đổi camera3 thành camera_typo trong checkpoint", "cameras_match", "fail"),
    ("G04", "Sai số chiều action", "Checkpoint action 17-D, robot 18-D", "dims_match", "fail"),
    ("G05", "Đảo thứ tự khớp", "Hoán đổi tên cột state/action 9 và 10", "joint_convention", "fail"),
    ("G06", "Sai miền grasp", "Đặt min/max right_grasp thành [-1,0]", "joint_convention", "fail"),
    ("G07", "Sai FPS", "Dataset 30 FPS, robot điều khiển 25 Hz", "joint_convention", "fail"),
    ("G08", "Vượt giới hạn khớp", "Max right_yellowarm_joint1 = 4.5 rad > 4", "joint_convention", "fail"),
    ("G09", "Dataset đã bị thay thế", "status=superseded", "dataset_current", "warn"),
    ("G10", "Dataset không tồn tại", "Model trỏ đến ID dataset không có trong DB", "dataset_stats", "fail"),
    ("G11", "Model chưa gắn robot", "robot_id=null", "dims_match", "fail"),
    ("G12", "Embodiment hỏng", "embodiment.yaml chứa JSON không hợp lệ", "joint_convention", "fail"),
    ("G13", "Thiếu embodiment", "Robot có design_dir nhưng thiếu embodiment.yaml", "joint_convention", "skip"),
    ("G14", "Thiếu min/max action", "Stats chỉ còn mean/std", "joint_convention", "warn"),
    ("G15", "Thiếu USD", "Robot usd=null; cổng 2 thiếu asset", "robot_assets", "warn"),
] + NORMALIZER_CASES


def build(runtime: Path):
    require_fixture_path(runtime)
    runtime.mkdir(parents=True)
    source = ROOT / "tests" / "fixtures" / "robot-resource" / "yellowarm_orca_dual"
    emb = load_embodiment(source / "embodiment.yaml")
    names = emb.spaces["arm_synergy_v1"]
    lows, highs = [], []
    for name in names:
        limits = [d[name] for d in (emb.sim_limits, emb.urdf_limits) if name in d]
        low, high = (max(v[0] for v in limits), min(v[1] for v in limits)) if limits else (0.0, 1.0)
        lows.append(low + (high - low) * 0.25)
        highs.append(low + (high - low) * 0.75)
    stats = {
        key: dict(min=lows[:], max=highs[:], mean=[(a + b) / 2 for a, b in zip(lows, highs)], std=[0.2] * 18)
        for key in ("action", "observation.state")
    }
    design = runtime / "assets" / "design" / "yellowarm_orca_dual"
    design.mkdir(parents=True)
    spec = json.loads((source / "embodiment.yaml").read_text(encoding="utf-8"))
    shutil.copy2(source / "embodiment.yaml", design / "embodiment.yaml")
    shutil.copy2(source / spec["urdf"], design / spec["urdf"])
    # A minimal USD only supplies a metadata presence control; no Isaac simulation is claimed.
    (design / "fixture.usda").write_text("#usda 1.0\n", encoding="utf-8")
    db = runtime / "studio.db"
    with sqlite3.connect(db) as con:
        con.executescript(SCHEMA)
        con.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
        insert(con, "meta", key="seed", value="synthetic fault injection; not model evaluation")
        insert(con, "task", id="dual_orca_pick", name="Fixture dual ORCA", robot_id="yellowarm_orca_dual")
        insert(
            con,
            "robot",
            id="yellowarm_orca_dual",
            name="Canonical fixture dual ORCA",
            kind="arm",
            status="active",
            state_dim=18,
            action_dim=18,
            cameras=json.dumps(["camera1", "camera2", "camera3"]),
            design_dir="yellowarm_orca_dual",
            urdf=spec["urdf"],
            usd="fixture.usda",
        )
        for cid, title, fault, check, status in CASES:
            features = {"state": names[:], "action": [n + "_target" for n in names]}
            ds_stats = copy.deepcopy(stats)
            robot_id = f"fixture_{cid}"
            design_dir = "yellowarm_orca_dual"
            if cid in ("G12", "G13"):
                design_dir = robot_id
                special = runtime / "assets" / "design" / design_dir
                special.mkdir()
                if cid == "G12":
                    (special / "embodiment.yaml").write_text("{broken", encoding="utf-8")
            if cid == "G02":
                ds_stats = None
            if cid == "G05":
                for key in features:
                    features[key][9], features[key][10] = features[key][10], features[key][9]
            if cid == "G06":
                ds_stats["action"]["min"][17], ds_stats["action"]["max"][17] = -1.0, 0.0
            if cid == "G08":
                ds_stats["action"]["max"][9] = 4.5
            if cid == "G14":
                ds_stats["action"].pop("min")
                ds_stats["action"].pop("max")
            dataset_id = f"fixture-{cid}"
            ds_path = runtime / "datasets" / "lerobot" / dataset_id
            info = dict(
                fixture_only=True,
                robot_type="yellowarm_two_orca_isaac",
                fps=30 if cid == "G07" else 25,
                total_episodes=0,
                total_frames=0,
                features={
                    "observation.state": dict(dtype="float32", shape=[18], names=features["state"]),
                    "action": dict(dtype="float32", shape=[18], names=features["action"]),
                    **{f"observation.images.camera{i}": dict(dtype="video", shape=[256, 256, 3]) for i in range(1, 4)},
                },
            )
            dump(ds_path / "meta" / "info.json", info)
            if ds_stats:
                dump(ds_path / "meta" / "stats.json", ds_stats)
            insert(
                con,
                "robot",
                id=robot_id,
                name=f"Synthetic {cid}",
                kind="arm",
                status="active",
                state_dim=18,
                action_dim=18,
                cameras=json.dumps(["camera1", "camera2", "camera3"]),
                design_dir=design_dir,
                urdf=spec["urdf"],
                usd=None if cid == "G15" else "fixture.usda",
            )
            if cid != "G10":
                insert(
                    con,
                    "dataset",
                    id=dataset_id,
                    path=ds_path.relative_to(runtime).as_posix(),
                    robot_id=robot_id,
                    task_id="dual_orca_pick",
                    status="superseded" if cid == "G09" else "ok",
                    episodes=0,
                    frames=0,
                    fps=info["fps"],
                    state_dim=18,
                    action_dim=18,
                    cameras=json.dumps(["camera1", "camera2", "camera3"]),
                    feature_names=json.dumps(features),
                    stats=json.dumps(ds_stats) if ds_stats else None,
                    note="Synthetic metadata only: no images, episodes or trained policy weights",
                )
            pm = runtime / "outputs" / f"fixture_{cid}" / "checkpoints" / "000001" / "pretrained_model"
            pm.mkdir(parents=True)
            cameras = ["camera1", "camera2", "camera_typo" if cid == "G03" else "camera3"]
            dim = 17 if cid == "G04" else 18
            config = dict(
                type="act",
                fixture_only=True,
                input_features={
                    "observation.state": dict(type="STATE", shape=[18]),
                    **{f"observation.images.{cam}": dict(type="VISUAL", shape=[3, 256, 256]) for cam in cameras},
                },
                output_features={"action": dict(type="ACTION", shape=[dim])},
                chunk_size=10,
                n_action_steps=10,
            )
            dump(pm / "config.json", config)
            dump(pm / "train_config.json", dict(dataset={"repo_id": dataset_id}, fixture_only=True))
            if cid != "N03":
                std = [0.2] * 18
                if cid == "N01":
                    std[:9] = [0.0] * 9
                if cid == "N02":
                    std[:9] = [1e6] * 9
                norm = pm / NORM_FILE
                normalizer(
                    norm,
                    std,
                    key="action.std" if cid == "N07" else "observation.state.std",
                    dtype="F16" if cid == "N06" else "F32",
                )
                if cid == "N04":
                    norm.write_bytes(norm.read_bytes()[:-8])
                if cid == "N05":
                    norm.write_bytes(b"\x08\x00\x00\x00\x00\x00\x00\x00{broken!")
            insert(
                con,
                "model",
                id=f"fixture_{cid}/000001",
                checkpoint="000001",
                model_type="act",
                dataset_id=dataset_id,
                robot_id=None if cid == "G11" else robot_id,
                path=pm.relative_to(runtime).as_posix(),
                state_dim=18,
                action_dim=dim,
                cameras=json.dumps(cameras),
                name=title,
                status="custom",
                notes=fault,
            )
    return StudioPaths(db=db, data_root=runtime, assets_root=runtime / "assets")


def run(evidence):
    paths = build(evidence.runtime / "gate1")
    app = make_app(paths, evidence.runtime / "gate1" / "review.db")
    with TestClient(app, raise_server_exceptions=False) as client:
        for cid, title, fault, name, expected in CASES:
            pointer = f"checks[name={name}].status/reason/next_step; passed"
            evidence.capture(
                client,
                case_id=cid,
                group="normalizer" if cid.startswith("N") else "gate1",
                title=title,
                fault=fault,
                expected=f"HTTP 200; {name}={expected}",
                pointer=pointer,
                params={"model_id": f"fixture_{cid}/000001"},
                verify=lambda status, body, n=name, e=expected: (
                    status == 200
                    and (selected_check(body, n) or {}).get("status") == e
                    and body.get("passed") is (e != "fail")
                ),
                extra={
                    "runtime": str(paths.data_root),
                    "model_id": f"fixture_{cid}/000001",
                    "fixture_scope": "metadata and normalizer only; no trainable policy",
                },
            )
    return paths
