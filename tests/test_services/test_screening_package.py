"""Gói sàng lọc (spec 005, US6): xuất ở máy kỹ sư, nhận ở lab. Hai thư mục gốc giả (máy kỹ sư, lab); kho model,
cổng 1 và chỉ mục là bản giả. Kiểm: gói đi một vòng, sha256 sai / file lạ / zip-slip bị từ chối, trùng tên run, máy local
không nhận, kết quả của kỹ sư không vào results/ của lab, và route upload."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.deps import get_identity
from src.api.submission_routes import router
from src.models.auth import Identity
from src.models.training import StudioConflictError, StudioInvalidError
from src.services.flow_jobs import DeviceConfig
from src.services.screening_package import ScreeningPackageService
from src.services.studio_db import StudioPaths

RUN, STEP = "act_shop_cola_v3", "015000"
MID = f"{RUN}/{STEP}"


class FakeRepo:
    def __init__(self, models=None, evals=None):
        self.models, self.evals = models or {}, evals or []

    def get_model(self, mid):
        m = self.models.get(mid)
        return None if m is None else SimpleNamespace(model=m)

    def list_evals(self, model=None, **_):
        return [e for e in self.evals if e["model_id"] == model]


class FakeIndex:
    def __init__(self):
        self.calls = 0

    def reindex(self):
        self.calls += 1


class FakeGate1:
    def check(self, mid):
        return {"model_id": mid, "passed": True, "checks": []}


def write_checkpoint(root: Path, run=RUN, step=STEP, weights=b"\x00" * 64) -> Path:
    pm = root / "outputs" / run / "checkpoints" / step / "pretrained_model"
    pm.mkdir(parents=True)
    (pm / "config.json").write_text(json.dumps({"type": "act"}))
    (pm / "train_config.json").write_text(json.dumps({"dataset": {"repo_id": "x/dual_orca_pick_shop_v3_cola"}}))
    (pm / "model.safetensors").write_bytes(weights)
    (pm / "notes.txt").write_text("not in the package")
    return pm


def model_row(run=RUN, step=STEP):
    return SimpleNamespace(id=f"{run}/{step}", run_id=run, checkpoint=step, model_type="act",
                           dataset_id="dual_orca_pick_shop_v3_cola", robot_id="yellowarm_orca_dual",
                           path=f"outputs/{run}/checkpoints/{step}/pretrained_model")


@pytest.fixture
def engineer(tmp_path):
    root = tmp_path / "pc"
    write_checkpoint(root)
    sim = {"tag": "simtest_x", "model_id": MID, "n": 20, "k": 15, "rate": 0.75}
    svc = ScreeningPackageService(
        StudioPaths(data_root=root), FakeRepo({MID: model_row()}, [sim]), FakeIndex(), gate1=FakeGate1(),
        device=DeviceConfig(instance_role="local"))
    return svc


@pytest.fixture
def lab(tmp_path):
    root = tmp_path / "lab"
    (root / "datasets" / "lerobot" / "dual_orca_pick_shop_v3_cola").mkdir(parents=True)
    index = FakeIndex()
    svc = ScreeningPackageService(StudioPaths(data_root=root), FakeRepo(), index,
                                  device=DeviceConfig(instance_role="lab"))
    svc.root, svc.fake_index = root, index
    return svc


def upload(lab, data: bytes, **kw):
    p = lab.incoming_path()
    Path(p).write_bytes(data)
    return lab.import_package(p, submitted_by=kw.get("by"), note=kw.get("note"))


def export_bytes(engineer) -> bytes:
    path, name = engineer.export_package(MID)
    assert name == f"screening_{RUN}_{STEP}.zip"
    data = Path(path).read_bytes()
    Path(path).unlink()
    return data


def rezip(data: bytes, change) -> bytes:
    """Đọc gói, cho `change(files)` sửa dict tên → bytes, ghi lại."""
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        files = {n: z.read(n) for n in z.namelist()}
    change(files)
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for n, b in files.items():
            z.writestr(n, b)
    return out.getvalue()


def test_package_round_trip(engineer, lab):
    data = export_bytes(engineer)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        names = sorted(z.namelist())
        man = json.loads(z.read("manifest.json"))
    assert names == ["checkpoint/config.json", "checkpoint/model.safetensors", "checkpoint/train_config.json",
                     "manifest.json"]  # notes.txt không vào gói
    assert man["schema"] == "screening-package-v1" and man["source"]["instance_role"] == "local"
    assert man["screening"]["sim"][0]["k"] == 15 and man["screening"]["gate1"]["passed"] is True

    sub = upload(lab, data, by="eng@example.com", note="cola 15k")
    assert sub.model_id == MID and sub.placement == "new" and sub.dataset_on_lab and sub.n_sim == 1
    placed = lab.root / "outputs" / RUN / "checkpoints" / STEP / "pretrained_model"
    assert (placed / "model.safetensors").read_bytes() == b"\x00" * 64
    assert lab.fake_index.calls == 1
    # kết quả của kỹ sư nằm ở submissions/, không vào results/ của lab
    assert not (lab.root / "results").exists()
    detail = lab.get_submission(sub.id)
    assert detail.screening.sim[0]["rate"] == 0.75 and detail.submitted_by == "eng@example.com"
    assert [s.id for s in lab.list_submissions(MID)] == [sub.id] and lab.list_submissions("other/1") == []
    assert not list((lab.root / "submissions" / ".incoming").iterdir())  # file tạm đã dọn


def test_same_checkpoint_again_is_reused(engineer, lab):
    data = export_bytes(engineer)
    upload(lab, data)
    lab.list_submissions()  # chỉ đọc
    # cùng checkpoint, giây khác nhau không cần: id gồm giờ; đổi tên thư mục gói cũ để không trùng id
    first = lab.list_submissions()[0].id
    (lab.root / "submissions" / first).rename(lab.root / "submissions" / "sub-20000101-000000-00000000")
    again = upload(lab, data)
    assert again.placement == "existing" and lab.fake_index.calls == 1


def test_tampered_weights_rejected(engineer, lab):
    bad = rezip(export_bytes(engineer), lambda f: f.update({"checkpoint/model.safetensors": b"\x01" * 64}))
    with pytest.raises(StudioInvalidError, match="sha256 của model.safetensors"):
        upload(lab, bad)
    assert not (lab.root / "outputs").exists()


@pytest.mark.parametrize("name", ["../evil.json", "checkpoint/sub/x.json", "checkpoint/run.pt", "results/x.json"])
def test_unexpected_files_rejected(engineer, lab, name):
    bad = rezip(export_bytes(engineer), lambda f: f.update({name: b"{}"}))
    with pytest.raises(StudioInvalidError, match="không được phép"):
        upload(lab, bad)


def test_missing_file_rejected(engineer, lab):
    bad = rezip(export_bytes(engineer), lambda f: f.pop("checkpoint/train_config.json"))
    with pytest.raises(StudioInvalidError, match="không khớp manifest"):
        upload(lab, bad)


def test_edited_manifest_hash_rejected(engineer, lab):
    def change(f):
        m = json.loads(f["manifest.json"])
        m["checkpoint"][0]["sha256"] = "0" * 64
        f["manifest.json"] = json.dumps(m).encode()

    with pytest.raises(StudioInvalidError, match="checkpoint_sha256"):
        upload(lab, rezip(export_bytes(engineer), change))


def test_not_a_zip(lab):
    with pytest.raises(StudioInvalidError, match="không phải zip"):
        upload(lab, b"hello")


def test_lab_run_with_same_name_conflicts(engineer, lab):
    write_checkpoint(lab.root, step="030000")  # lab tự train run cùng tên
    with pytest.raises(StudioConflictError, match="đổi tên run"):
        upload(lab, export_bytes(engineer))


def test_lab_step_with_different_weights_conflicts(engineer, lab):
    write_checkpoint(lab.root, weights=b"\x02" * 64)
    with pytest.raises(StudioConflictError, match="nội dung khác"):
        upload(lab, export_bytes(engineer))


def test_local_instance_does_not_accept(engineer, tmp_path):
    local = ScreeningPackageService(StudioPaths(data_root=tmp_path / "other"), FakeRepo(), FakeIndex(),
                                    device=DeviceConfig(instance_role="local"))
    p = local.incoming_path()
    Path(p).write_bytes(export_bytes(engineer))
    with pytest.raises(StudioInvalidError, match="máy local"):
        local.import_package(p, submitted_by=None, note=None)


def test_export_unknown_model(engineer):
    with pytest.raises(LookupError):
        engineer.export_package("nope/1")


def test_upload_route(engineer, lab):
    app = FastAPI()
    app.include_router(router, prefix="/api")
    app.state.submission_service = lab
    app.dependency_overrides[get_identity] = lambda: Identity(mode="dev", role="engineer")
    c = TestClient(app)
    data = export_bytes(engineer)
    r = c.post("/api/submissions?note=hi", content=data, headers={"Content-Type": "application/zip"})
    assert r.status_code == 201, r.text
    sid = r.json()["id"]
    assert r.json()["note"] == "hi"
    assert c.get("/api/submissions").json()[0]["id"] == sid
    assert c.get(f"/api/submissions/detail?id={sid}").json()["screening"]["sim"][0]["k"] == 15
    assert c.get("/api/submissions/detail?id=sub-x").status_code == 404
    assert c.post("/api/submissions", content=b"").status_code == 400
    assert c.post("/api/submissions", content=b"junk").status_code == 400
    lab.max_bytes = 10
    assert c.post("/api/submissions", content=data).status_code == 413

    app2 = FastAPI()
    app2.include_router(router, prefix="/api")
    app2.state.submission_service = engineer
    r = TestClient(app2).get(f"/api/submissions/package?model_id={MID}")
    assert r.status_code == 200 and r.headers["content-type"] == "application/zip"
    assert zipfile.ZipFile(io.BytesIO(r.content)).read("manifest.json")
    assert not list((engineer.paths.data_root / "submissions" / ".outgoing").iterdir())  # file tạm đã xóa sau khi gửi
