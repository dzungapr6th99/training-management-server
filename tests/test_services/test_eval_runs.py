"""Kho eval: quy định capture + phân tích lỗi, thống kê, tải gói lên, route."""

from __future__ import annotations

import copy
import json
import struct
import zipfile
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.eval_run_routes import router
from src.models.training import StudioConflictError, StudioInvalidError
from src.services.eval_runs import EvalRunsService


def box(kind: bytes, body: bytes) -> bytes:
    return struct.pack(">I4s", len(body) + 8, kind) + body


def mp4(seconds: float, codec: bytes = b"avc1") -> bytes:
    """mp4 tối thiểu: đủ các box mà bộ kiểm đọc."""
    mdhd = box(b"mdhd", struct.pack(">IIIIII", 0, 0, 0, 1000, int(seconds * 1000), 0))
    hdlr = box(b"hdlr", b"\0" * 8 + b"vide" + b"\0" * 13)
    stsd = box(b"stsd", struct.pack(">II", 0, 1) + box(codec, b"\0" * 70))
    trak = box(b"trak", box(b"mdia", mdhd + hdlr + box(b"minf", box(b"stbl", stsd))))
    return box(b"ftyp", b"isom\0\0\0\0") + box(b"moov", trak) + box(b"mdat", b"\0" * 16)


DOC = {"schema": "grasp-eval/1", "name": "Lượt thử", "task": "shop2", "policy": {"profile": "groot", "version": "v3"},
       "environment": "sim", "script": "script/run.py", "capture": {"from_start": True, "post_fail_s": 5},
       "criteria": {"main": ["finish", "hold", "place"], "secondary": ["neighbors"]}}
BUMP = {"fc": "FC06", "fail_step": "reach", "cause": "pushed a milk 3 cm", "t_s": 8.0}
ROWS = [
    {"case": "a", "seed": 1, "target": "pepsi", "side": "left", "success": True, "valid": True},
    {"case": "b", "seed": 2, "target": "pepsi", "side": "left", "success": False, "valid": True, "fc": "FC05",
     "fail_step": "carry", "cause": "slipped", "fail_t_s": 12.0, "video": "captures/b.mp4"},
    {"case": "c", "seed": 3, "target": "coca", "side": "right", "success": True, "valid": True, "secondary": [BUMP],
     "video": "captures/c.mp4"},
    {"case": "d", "seed": 4, "target": "coca", "success": False, "valid": False, "reason": "transport_error"},
]


def package(path, doc=DOC, rows=ROWS, videos=None, extra=(), prefix=""):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(prefix + "eval.json", json.dumps(doc))
        z.writestr(prefix + "results.jsonl", "\n".join(json.dumps(r) for r in rows))
        z.writestr(prefix + "script/run.py", "raise SystemExit('never run')")
        for name, data in (videos or {"b": mp4(17), "c": mp4(20)}).items():
            z.writestr(f"{prefix}captures/{name}.mp4", data)
        for name in extra:
            z.writestr(name, "x")
    return path


@pytest.fixture
def svc(tmp_path):
    return EvalRunsService(SimpleNamespace(require_root=lambda: tmp_path))


def send(svc, tmp_path, eval_id="run-1", **kw):
    return svc.upload(str(package(tmp_path / "up.zip", **kw)), eval_id=eval_id)


def test_upload_statistics_and_video(svc, tmp_path):
    out = send(svc, tmp_path, prefix="folder/", extra=["folder/notes.bin"])
    assert (out.cases, out.failures, out.skipped) == (4, 1, ["notes.bin"])
    run = svc.get("run-1")
    assert (run.valid, run.success, run.invalid, run.failures) == (3, 2, 1, 1)
    assert run.wilson95[0] < run.rate < run.wilson95[1]
    assert [(f.fc, f.step, f.count) for f in run.by_failure] == [("FC05", "carry", 1)]
    stats = {c.code: (c.main, c.failed, c.valid) for c in run.criteria}
    assert stats == {"finish": (True, 0, 3), "hold": (True, 1, 3), "place": (True, 0, 3), "neighbors": (False, 1, 3)}
    cases = {c.case: c for c in run.rows}
    assert cases["c"].success and cases["c"].has_video and cases["c"].secondary[0].fc == "FC06"
    assert svc.video("run-1", "b").read_bytes() == mp4(17)
    assert svc.video("run-1", "a") is None and svc.video("run-1", "../b") is None
    assert [r.id for r in svc.list()] == ["run-1"]
    with pytest.raises(StudioConflictError):
        send(svc, tmp_path)
    assert svc.delete("run-1") and svc.list() == [] and not svc.delete("run-1")


def change(i, **kw):
    rows = copy.deepcopy(ROWS)
    rows[i].update(kw)
    return rows


@pytest.mark.parametrize("kw,message", [
    ({"videos": {"b": mp4(16), "c": mp4(20)}}, "cần ≥ 17.0 s"),
    ({"videos": {"b": mp4(17), "c": mp4(12)}}, "cần ≥ 13.0 s"),
    ({"videos": {"c": mp4(20)}}, "phải có video"),
    ({"videos": {"b": mp4(17, b"mp4v"), "c": mp4(20)}}, "H.264"),
    ({"videos": {"b": b"not a video", "c": mp4(20)}}, "mp4"),
    ({"rows": change(1, fc=None)}, "lớp lỗi"),
    ({"rows": change(1, fc=["FC05"])}, "lớp lỗi"),
    ({"rows": change(1, fc="FC06")}, "không thuộc tiêu chí chính"),
    ({"rows": change(1, fail_step="flying")}, "fail_step"),
    ({"rows": change(1, cause=" ")}, "cause"),
    ({"rows": change(1, fail_t_s=None)}, "fail_t_s"),
    ({"rows": change(2, video="captures/b.mp4")}, "dùng chung video"),
    ({"rows": change(1, video="captures/../eval.json")}, "phải có video"),
    ({"rows": change(0, case="b")}, "trùng case"),
    ({"rows": change(3, reason=None)}, "reason"),
    ({"rows": change(0, secondary="FC06")}, "danh sách lỗi phụ"),
    ({"rows": []}, "không có ca"),
    ({"doc": {**DOC, "capture": {"from_start": True, "post_fail_s": 2}}}, "post_fail_s"),
    ({"doc": {**DOC, "criteria": {"main": [], "secondary": []}}}, "ít nhất một tiêu chí chính"),
    ({"doc": {**DOC, "criteria": {"main": ["hold"], "secondary": ["hold"]}}}, "chính hoặc phụ"),
    ({"doc": {k: v for k, v in DOC.items() if k != "criteria"}}, "criteria"),
    ({"doc": []}, "object"),
    ({"extra": ["../evil.txt"]}, "đường dẫn không hợp lệ"),
])
def test_packages_that_break_a_rule_are_refused_whole(svc, tmp_path, kw, message):
    with pytest.raises(StudioInvalidError, match=message):
        send(svc, tmp_path, **kw)
    assert svc.list() == [] and not any((tmp_path / "results/evals/.incoming").iterdir())


def test_routes(svc, tmp_path):
    app = FastAPI()
    app.state.eval_runs = svc
    app.include_router(router, prefix="/api")
    c = TestClient(app)
    body = package(tmp_path / "up.zip").read_bytes()
    assert c.post("/api/eval-runs/upload?id=run-1", content=body).status_code == 201
    bad = package(tmp_path / "bad.zip", rows=change(1, cause="")).read_bytes()
    got = c.post("/api/eval-runs/upload?id=run-2", content=bad)
    assert got.status_code == 400 and "cause" in got.json()["detail"]
    assert c.get("/api/eval-runs").json()[0]["id"] == "run-1"
    assert c.get("/api/eval-runs/rules").json()["post_fail_s"] == 5
    assert c.get("/api/eval-runs/run-1").json()["criteria"][0]["code"] == "finish"
    part = c.get("/api/eval-runs/run-1/video?case=b", headers={"Range": "bytes=0-9"})
    assert part.status_code == 206 and part.headers["content-type"] == "video/mp4"
    assert c.get("/api/eval-runs/run-1/video?case=a").status_code == 404
    assert "attachment" in c.get("/api/eval-runs/run-1/script").headers["content-disposition"]
    assert c.delete("/api/eval-runs/run-1").status_code == 204
    assert c.get("/api/eval-runs/run-1").status_code == 404
