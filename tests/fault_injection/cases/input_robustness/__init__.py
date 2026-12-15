"""Small malformed inputs should return structured failures rather than crash the API."""

import hashlib
import json
import shutil
import sqlite3
import struct
import traceback
import xml.etree.ElementTree as ET

from fastapi.testclient import TestClient

from tests.fault_injection.cases import gate1
from tests.fault_injection.common import NORM_FILE, dump, insert, make_app

CASES = [
    ("B01", "Stats min chứa chuỗi", "action.min[right_grasp]='not-a-number'"),
    ("B02", "Stats min là scalar", "action.min=0.5 thay vì danh sách"),
    ("B03", "Embodiment control_hz không phải số", "control_hz='not-a-number' trong bản sao embodiment"),
    ("B04", "URDF limit không phải số", "lower='not-a-number' trong bản sao URDF"),
    (
        "B05",
        "Safetensors offset vượt giới hạn số nguyên",
        "data_offsets=[0,2**100]; file nhỏ, không cấp phát vùng nhớ lớn",
    ),
    ("B06", "Safetensors offset âm", "data_offsets=[-4,68] phải trả fail rõ ràng"),
]


def build(base):
    paths = gate1.build(base)
    with sqlite3.connect(paths.db) as con:
        con.row_factory = sqlite3.Row
        model0 = dict(con.execute("SELECT * FROM model WHERE id='fixture_G01/000001'").fetchone())
        dataset0 = dict(con.execute("SELECT * FROM dataset WHERE id='fixture-G01'").fetchone())
        robot0 = dict(con.execute("SELECT * FROM robot WHERE id='fixture_G01'").fetchone())
        for cid, title, fault in CASES:
            model, dataset = dict(model0), dict(dataset0)
            pm = base / "outputs" / f"fixture_{cid}" / "checkpoints/000001/pretrained_model"
            ds = base / "datasets/lerobot" / f"fixture-{cid}"
            shutil.copytree(base / model0["path"], pm)
            shutil.copytree(base / dataset0["path"], ds)
            stats = json.loads(dataset["stats"])
            if cid == "B01":
                stats["action"]["min"][17] = "not-a-number"
            elif cid == "B02":
                stats["action"]["min"] = 0.5
            elif cid in ("B03", "B04"):
                design = base / "assets/design" / f"fixture_{cid}"
                shutil.copytree(base / "assets/design/yellowarm_orca_dual", design)
                spec = json.loads((design / "embodiment.yaml").read_text(encoding="utf-8"))
                if cid == "B03":
                    spec["control_hz"] = "not-a-number"
                    dump(design / "embodiment.yaml", spec)
                else:
                    urdf = design / spec["urdf"]
                    xml = ET.parse(urdf)
                    joint = next(j for j in xml.getroot().findall("joint") if j.find("limit") is not None)
                    joint.find("limit").set("lower", "not-a-number")
                    xml.write(urdf, encoding="utf-8", xml_declaration=True)
                robot = {**robot0, "id": f"fixture_{cid}", "design_dir": f"fixture_{cid}"}
                insert(con, "robot", **robot)
                model["robot_id"] = dataset["robot_id"] = robot["id"]
            else:
                header = json.dumps(
                    {
                        "observation.state.std": {
                            "dtype": "F32",
                            "shape": [18],
                            "data_offsets": [0, 2**100] if cid == "B05" else [-4, 68],
                        }
                    }
                ).encode()
                (pm / NORM_FILE).write_bytes(struct.pack("<Q", len(header)) + header + b"\0" * 72)
            dump(ds / "meta/stats.json", stats)
            dataset.update(
                id=f"fixture-{cid}", path=ds.relative_to(base).as_posix(), stats=json.dumps(stats), note=fault
            )
            model.update(
                id=f"fixture_{cid}/000001",
                dataset_id=dataset["id"],
                path=pm.relative_to(base).as_posix(),
                name=title,
                notes=fault,
            )
            insert(con, "dataset", **dataset)
            insert(con, "model", **model)
    return paths


def run(evidence, selected=None):
    paths = build(evidence.runtime / "robustness")
    app = make_app(paths, paths.data_root / "review.db")
    with TestClient(app, raise_server_exceptions=False) as client:
        for cid, title, fault in CASES:
            if selected and selected != cid:
                continue
            params = {"model_id": f"fixture_{cid}/000001"}
            extra = {
                "runtime": str(paths.data_root),
                "model_id": params["model_id"],
                "frontend_route": f"/review/{params['model_id']}",
                "finding_type": "validation_robustness",
            }
            response = evidence.capture(
                client,
                case_id=cid,
                group="input_robustness",
                title=title,
                fault=fault,
                expected="HTTP 200 với passed=false hoặc HTTP 400/422 rõ ràng; không HTTP 500",
                pointer="HTTP status; passed/checks hoặc detail; exception.txt",
                params=params,
                extra=extra,
                verify=lambda code, body: code in (400, 422) or code == 200 and body.get("passed") is False,
            )
            folder = evidence.out / "evidence" / cid
            if response.status_code == 500:
                try:
                    with TestClient(app, raise_server_exceptions=True) as debug:
                        debug.get("/api/gate1", params=params)
                except Exception:
                    (folder / "exception.txt").write_text(traceback.format_exc(), encoding="utf-8")
            inputs = []
            roots = [
                paths.data_root / "outputs" / f"fixture_{cid}",
                paths.data_root / "datasets/lerobot" / f"fixture-{cid}",
            ]
            if cid in ("B03", "B04"):
                roots.append(paths.assets_root / "design" / f"fixture_{cid}")
            for root in roots:
                for path in sorted(p for p in root.rglob("*") if p.is_file()):
                    target = folder / "input" / path.relative_to(paths.data_root)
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
