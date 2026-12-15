"""Adversarial input files, seeded only into a new fake DB; real validation is never patched."""

import copy
import hashlib
import json
import shutil
import sqlite3

from fastapi.testclient import TestClient

from tests.fault_injection.cases import gate1
from tests.fault_injection.common import NORM_FILE, dump, insert, make_app, normalizer, require_fixture_path

CASES = [
    ("X01", "Độ phân giải camera lệch", "Checkpoint camera3 128×128, dataset 256×256", "missing_capability"),
    ("X02", "Đảo nghĩa gripper trong miền hợp lệ", "Metadata ghi 0=đóng, 1=mở; min/max vẫn trong [0,1]", "limitation"),
    ("X03", "Stats có nội dung không đúng schema", "stats.json chỉ có garbage=true", "validation_gap"),
    ("X04", "Normalizer chứa NaN", "Một std là IEEE float32 NaN", "validation_gap"),
    ("X05", "Normalizer chứa Inf", "Một std là +Infinity", "validation_gap"),
    ("X06", "Normalizer chứa std âm", "Một std bằng -0.2", "validation_gap"),
    ("X07", "Normalizer thiếu một chiều", "17 phần tử std cho model state 18-D", "validation_gap"),
    ("X08", "Normalizer tensor rỗng", "Tensor state std có 0 phần tử", "validation_gap"),
    ("X09", "Normalizer khai shape sai payload", "Header shape=[18], payload chỉ có 17 số F32", "validation_gap"),
    ("X10", "Stats min lớn hơn max", "right_grasp min=0.8, max=0.2", "validation_gap"),
    ("X11", "Action stats chứa NaN", "min right_grasp là NaN trong JSON cố ý không chuẩn", "validation_gap"),
    (
        "X12",
        "Model fail cổng 1 vẫn xin eval",
        "Grasp [-1,0] làm cổng 1 fail nhưng model khớp camera/dims của task",
        "integration_gap",
    ),
]


def build(base):
    require_fixture_path(base)
    paths = gate1.build(base)
    with sqlite3.connect(paths.db) as con:
        con.row_factory = sqlite3.Row
        control_model = dict(con.execute("SELECT * FROM model WHERE id='fixture_G01/000001'").fetchone())
        control_dataset = dict(con.execute("SELECT * FROM dataset WHERE id='fixture-G01'").fetchone())
        for cid, title, fault, finding in CASES:
            model, dataset = copy.deepcopy(control_model), copy.deepcopy(control_dataset)
            mid, did = f"fixture_{cid}/000001", f"fixture-{cid}"
            pm = base / "outputs" / f"fixture_{cid}" / "checkpoints" / "000001" / "pretrained_model"
            ds = base / "datasets" / "lerobot" / did
            shutil.copytree(base / control_model["path"], pm)
            shutil.copytree(base / control_dataset["path"], ds)
            config = json.loads((pm / "config.json").read_text(encoding="utf-8"))
            info = json.loads((ds / "meta" / "info.json").read_text(encoding="utf-8"))
            stats = json.loads(dataset["stats"])
            features = json.loads(dataset["feature_names"])
            if cid == "X01":
                config["input_features"]["observation.images.camera3"]["shape"] = [3, 128, 128]
            elif cid == "X02":
                info["gripper_semantics"] = features["gripper_semantics"] = {"0": "closed", "1": "open"}
            elif cid == "X03":
                stats = {"garbage": True}
            elif cid in ("X04", "X05", "X06", "X07", "X08", "X09"):
                values = [0.2] * 18
                if cid in ("X04", "X05", "X06"):
                    values[0] = {"X04": float("nan"), "X05": float("inf"), "X06": -0.2}[cid]
                if cid in ("X07", "X09"):
                    values = values[:-1]
                if cid == "X08":
                    values = []
                normalizer(pm / NORM_FILE, values, shape=[18] if cid == "X09" else None)
            elif cid == "X10":
                stats["action"]["min"][17], stats["action"]["max"][17] = 0.8, 0.2
            elif cid == "X11":
                stats["action"]["min"][17] = float("nan")
            elif cid == "X12":
                stats["action"]["min"][17], stats["action"]["max"][17] = -1.0, 0.0
            dump(pm / "config.json", config)
            dump(ds / "meta" / "info.json", info)
            # X11 deliberately exercises a nonstandard JSON input, not an evidence serializer bug.
            (ds / "meta" / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
            dataset.update(
                id=did,
                path=ds.relative_to(base).as_posix(),
                stats=json.dumps(stats),
                feature_names=json.dumps(features),
                note=fault,
            )
            model.update(id=mid, dataset_id=did, path=pm.relative_to(base).as_posix(), name=title, notes=fault)
            insert(con, "dataset", **dataset)
            insert(con, "model", **model)
    return paths


def run(evidence, selected=None):
    paths = build(evidence.runtime / "gate1")
    scripts = paths.data_root / "eval-scripts"
    scripts.mkdir()
    for name in ("dual_orca_pick_sim.py", "policy_server.py"):
        (scripts / name).write_text("# test placeholder, never executed\n", encoding="utf-8")
    import sys
    from pathlib import Path

    from src.services.studio_db import StudioPaths

    configured = StudioPaths(
        db=paths.db, data_root=paths.data_root, assets_root=paths.assets_root, train_python=Path(sys.executable)
    )
    app = make_app(configured, paths.data_root / "review.db", isaac=Path(sys.executable), scripts=scripts)
    app.state.job_runner.ensure_started = lambda: None
    with TestClient(app, raise_server_exceptions=False) as client:
        for cid, title, fault, kind in CASES:
            if selected and cid != selected:
                continue
            extra = dict(
                runtime=str(paths.data_root),
                model_id=f"fixture_{cid}/000001",
                finding_type=kind,
                frontend_route=f"/review/fixture_{cid}/000001",
                fixture_scope="adversarial files and fake DB only",
            )
            folder = evidence.out / "evidence" / cid
            input_files = [
                paths.data_root / "datasets/lerobot" / f"fixture-{cid}" / "meta" / name
                for name in ("info.json", "stats.json")
            ]
            input_files += [
                paths.data_root / "outputs" / f"fixture_{cid}" / "checkpoints/000001/pretrained_model" / name
                for name in ("config.json", NORM_FILE)
            ]
            inputs = []
            for index, path in enumerate(input_files):
                target = folder / "input" / f"{index}-{path.name}"
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
                inputs.append(
                    {
                        "fixture_path": str(path),
                        "saved_input": str(target.relative_to(folder)),
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "bytes": path.stat().st_size,
                    }
                )
            dump(folder / "input-manifest.json", inputs)
            if cid == "X12":
                gate = client.get("/api/gate1", params={"model_id": extra["model_id"]})
                dump(
                    evidence.out / "evidence" / cid / "gate1-before.json",
                    {"status": gate.status_code, "body": gate.json()},
                )
                evidence.capture(
                    client,
                    case_id=cid,
                    group="adversarial",
                    title=title,
                    fault=fault,
                    expected="Gate1 passed=false; submit eval bị từ chối HTTP 400/409, không tạo job",
                    pointer="detail hoặc id/report_id; đối chiếu gate1-before.json",
                    method="POST",
                    url="/api/jobs/eval",
                    body={"model_id": extra["model_id"], "task_id": "dual_orca_pick"},
                    extra=extra,
                    verify=lambda code, body: code in (400, 409),
                )
            else:
                limitation = cid == "X02"
                evidence.capture(
                    client,
                    case_id=cid,
                    group="adversarial",
                    title=title,
                    fault=fault,
                    expected="Giới hạn thiết kế: metadata ngữ nghĩa chưa được kiểm"
                    if limitation
                    else "Không cho passed=true với đầu vào không hợp lệ; cần fail hoặc từ chối request rõ ràng",
                    pointer="passed; checks[].status/reason; file đầu vào trong fixture",
                    params={"model_id": extra["model_id"]},
                    extra=extra,
                    verify=lambda code, body, lim=limitation: (
                        (code == 200 and bool(body.get("checks")))
                        if lim
                        else (code in (400, 422) or code == 200 and body.get("passed") is False)
                    ),
                )
    return paths
