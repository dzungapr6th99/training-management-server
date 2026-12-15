"""Route thử nghiệm /api/shelf-local/* (spec 008): mã lỗi, chế độ demo, dịch vụ chưa bật. Dịch vụ giả gắn ở app.state."""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.shelf_local_routes import router
from src.models.flow import FlowJobSubmitted
from src.models.shelf_local import (
    RetrainPlan,
    RetrainProposal,
    ShelfLocalPool,
    ShelfLocalRegression,
    ShelfLocalResult,
)
from src.models.training import StudioConflictError, StudioInvalidError


class FakeService:
    def __init__(self):
        self.calls = []

    def list_benchmarks(self):
        return []

    def submit_benchmark(self, req):
        self.calls.append(("bench", req))
        return FlowJobSubmitted(id=1, name="b", result="benchmarks/x")

    def submit_screening(self, req):
        self.calls.append(("screening", req))
        if req.split == "test":
            raise StudioInvalidError("screening / chạy thêm chỉ chạy trên split dev")
        return FlowJobSubmitted(id=2, name="s", result="r")

    def submit_extend(self, req):
        if req.threshold != 0.8:
            raise StudioConflictError("khác khóa gộp")
        return FlowJobSubmitted(id=3, name="e", result="r")

    def submit_generate(self, req):
        return FlowJobSubmitted(id=4, name=req.name, result=f"datasets/lerobot/shelf_local_{req.name}")

    def list_runs(self, version, split, model_id):
        return []

    def submit_final_test(self, req, user):
        if req.end_at_handover:
            raise StudioInvalidError("Kiểm tra cuối không dùng chế độ dừng ở bàn giao")
        if not all(req.confirmations):
            raise StudioInvalidError("cần đủ ba xác nhận")
        if req.model_id == "done":
            raise StudioConflictError("đã có kiểm tra cuối")
        return FlowJobSubmitted(id=5, name="f", result="r")

    def final_test(self, version, model_id):
        return None

    def retire_benchmark(self, version, user):
        if version == "v9":
            raise LookupError("không tồn tại")
        return []

    def retrain_proposal(self, version, model_id, threshold):
        if model_id == "none":
            raise LookupError("chưa có lượt screening dev")
        return RetrainProposal(parent_model_id=model_id, ranges_new={"visual": [25, 85]}, demos=75, steps=1000,
                               batch_size=8)

    def submit_retrain(self, req):
        if req.ranges.get("visual") == [0, 100]:
            raise StudioInvalidError("phạm vi không hợp lệ")
        return RetrainPlan(plan_id="p1", parent_model_id=req.parent_model_id, ranges_new=req.ranges, demos=req.demos,
                           steps=req.steps, batch_size=req.batch_size, train_set="a", val_set="b",
                           jobs={"generate_train": 1, "generate_val": 2, "train": None}, status="generating")

    def retrain_plan(self, plan_id):
        if plan_id != "p1":
            raise LookupError("không có")
        return self.submit_retrain(type("R", (), {"parent_model_id": "m", "ranges": {}, "demos": 10, "steps": 1,
                                                   "batch_size": 8})())

    def results(self, version, split, model_id, threshold):
        if version == "v9":
            raise LookupError("chưa có bộ kịch bản v9/dev")
        return ShelfLocalResult(key={"version": version}, suites=[], groups={}, fc_total={})


    def regression(self, version, split, base_model_id, model_id, threshold):
        if base_model_id == model_id:
            raise StudioInvalidError("chọn hai checkpoint khác nhau")
        return ShelfLocalRegression(version=version, split=split, base_model_id=base_model_id or "parent",
                                    model_id=model_id, threshold=threshold, rows=[], shared_scenarios=0)

    def submit_train_plan(self, req):
        return RetrainPlan(plan_id="t1", model_type=req.model_type, run_name=f"train_{req.name}", ranges_new=req.ranges,
                           demos=req.demos, steps=req.steps, batch_size=req.batch_size, train_set="a", val_set="b",
                           jobs={"generate_train": 1, "generate_val": 2, "train": None}, status="generating")

    def list_plans(self):
        return []

    def pool_status(self):
        return ShelfLocalPool(status="missing", recorded=0, band=[10.0, 90.0])

    def submit_rescore(self, req):
        if req.version == "v900":
            raise StudioInvalidError("bộ v900 là số minh hoạ: không chấm lại")
        self.calls.append(("rescore", req))
        return FlowJobSubmitted(id=11, name="rescore", result="results/x")

    def submit_pool(self, req):
        if req.demos == 999:
            raise StudioConflictError("kho dữ liệu đã có và cố định")
        return FlowJobSubmitted(id=9, name="pool", result="datasets/raw/shelf_local_pool")


@pytest.fixture
def client():
    app = FastAPI()
    app.state.shelf_local = FakeService()
    app.include_router(router, prefix="/api")
    return TestClient(app)


def test_routes_and_error_codes(client):
    assert client.get("/api/shelf-local/benchmarks").json() == []
    assert client.post("/api/shelf-local/benchmarks", json={"version": "v1"}).json()["id"] == 1
    assert client.post("/api/shelf-local/benchmarks", json={"version": "x1"}).status_code == 422
    assert client.post("/api/shelf-local/screening", json={"version": "v1"}).status_code == 200
    assert client.post("/api/shelf-local/screening", json={"version": "v1", "split": "test"}).status_code == 400
    assert client.post("/api/shelf-local/extend", json={"version": "v1", "suites": {"E01": 5}}).status_code == 200
    assert client.post("/api/shelf-local/extend",
                       json={"version": "v1", "threshold": 0.7, "suites": {"E01": 5}}).status_code == 409
    body = {"name": "v1", "demos": 5, "ranges": {"visual": [25, 75]}}
    assert client.post("/api/shelf-local/generate", json=body).json()["result"] == "datasets/lerobot/shelf_local_v1"
    assert client.get("/api/shelf-local/runs").json() == []
    assert client.get("/api/shelf-local/results", params={"version": "v1"}).status_code == 200
    assert client.get("/api/shelf-local/results", params={"version": "v9"}).status_code == 404
    assert client.get("/api/shelf-local/results", params={"version": "v1", "threshold": 80}).status_code == 400


def test_final_test_and_retire_routes(client):
    body = {"version": "v1", "model_id": "m", "threshold": 0.8, "confirmations": [True, True, True]}
    assert client.post("/api/shelf-local/final-test", json=body).json()["id"] == 5
    assert client.post("/api/shelf-local/final-test", json={**body, "confirmations": [True, False, True]}).status_code == 400
    assert client.post("/api/shelf-local/final-test", json={**body, "model_id": "done"}).status_code == 409
    assert client.get("/api/shelf-local/final-test", params={"version": "v1", "model_id": "m"}).json() is None
    assert client.post("/api/shelf-local/benchmarks/v1/retire").json() == []
    assert client.post("/api/shelf-local/benchmarks/v9/retire").status_code == 404


def test_retrain_routes(client):
    q = {"version": "v1", "model_id": "m"}
    assert client.get("/api/shelf-local/retrain/proposal", params=q).json()["demos"] == 75
    assert client.get("/api/shelf-local/retrain/proposal", params={**q, "model_id": "none"}).status_code == 404
    body = {"parent_model_id": "m", "version": "v1", "ranges": {"visual": [25, 85]}, "demos": 60, "steps": 500,
            "name": "v2"}
    assert client.post("/api/shelf-local/retrain", json=body).json()["status"] == "generating"
    assert client.post("/api/shelf-local/retrain", json={**body, "ranges": {"visual": [0, 100]}}).status_code == 400
    assert client.get("/api/shelf-local/retrain/p1").status_code == 200
    assert client.get("/api/shelf-local/retrain/x").status_code == 404


def test_post_routes_blocked_in_demo(client, monkeypatch):
    from src.api import deps

    monkeypatch.setattr(deps, "get_settings", lambda: type("S", (), {"demo_mode": True})())
    assert client.post("/api/shelf-local/screening", json={"version": "v1"}).status_code == 403
    assert client.get("/api/shelf-local/benchmarks").status_code == 200


def test_service_not_enabled_is_503():
    app = FastAPI()
    app.include_router(router, prefix="/api")
    assert TestClient(app).get("/api/shelf-local/benchmarks").status_code == 503


def test_regression_and_train_routes(client):
    q = {"version": "v1", "model_id": "b/1"}
    assert client.get("/api/shelf-local/regression", params=q).json()["base_model_id"] == "parent"
    assert client.get("/api/shelf-local/regression", params={**q, "base_model_id": "b/1"}).status_code == 400
    assert client.post("/api/shelf-local/regression/decision", json={}).status_code in (404, 405)
    body = {"model_type": "smolvla", "ranges": {"visual": [25, 75]}, "demos": 50, "steps": 1000, "name": "v1"}
    assert client.post("/api/shelf-local/train", json=body).json()["run_name"] == "train_v1"
    assert client.post("/api/shelf-local/train", json={**body, "model_type": "x"}).status_code == 422
    assert client.get("/api/shelf-local/plans").json() == []
    assert client.get("/api/shelf-local/pool").json()["status"] == "missing"
    assert client.post("/api/shelf-local/pool", json={"demos": 1000}).json()["id"] == 9
    assert client.post("/api/shelf-local/pool", json={"demos": 999}).status_code == 409
    assert client.post("/api/shelf-local/pool", json={"demos": 10}).status_code == 422


# ------------------------------------------------------------------ spec 009
def test_rescore_route_and_illustrative_refused(client):
    r = client.post("/api/shelf-local/rescore", json={"version": "v2", "split": "dev", "labels": ["full_v1r_008000"]})
    assert r.status_code == 200 and r.json()["id"] == 11
    assert client.post("/api/shelf-local/rescore", json={"version": "v900"}).status_code == 400


def test_results_expose_spec_009_fields(client):
    body = client.get("/api/shelf-local/results", params={"version": "v1"}).json()
    for k in ("scoring_version", "handover", "funnel", "side_effect_rates", "in_vs_ood", "timing", "phase_timing",
              "stopped_suites", "grasp_offset_mm", "controller_after_good_handover"):
        assert k in body
    assert body["grasp_offset_mm"] is None and body["controller_after_good_handover"] is None
    assert body["scoring_version"] == "fc-v1"


def test_screening_carries_rounds_and_end_at_handover(client):
    app_svc = client.app.state.shelf_local
    client.post("/api/shelf-local/screening", json={"version": "v1", "end_at_handover": True})
    req = [c for c in app_svc.calls if c[0] == "screening"][-1][1]
    assert req.rounds is True and req.end_at_handover is True
    client.post("/api/shelf-local/screening", json={"version": "v1", "rounds": False})
    assert [c for c in app_svc.calls if c[0] == "screening"][-1][1].rounds is False


def test_final_test_with_end_at_handover_is_400(client):
    body = {"version": "v1", "model_id": "m", "threshold": 0.8, "confirmations": [True] * 3, "end_at_handover": True}
    assert client.post("/api/shelf-local/final-test", json=body).status_code == 400


def test_router_tag_is_official():
    assert router.tags == ["shelf-local"]
