"""Route cổng 1 và duyệt (roadmap D3, D4): thay service qua DI."""

import pytest

from src.api.deps import get_gate1_checker, get_pipeline_builder, get_review_desk, get_review_evidence
from src.main import app
from src.models.review import (
    ApprovalEvidence,
    EvidenceStage,
    Gate1Check,
    Gate1Result,
    Pipeline,
    PipelineStep,
    ReviewDecision,
    ReviewQueueItem,
)
from src.models.training import StudioActionError, StudioUnavailableError


class FakeDesk:
    def __init__(self):
        self.calls = []

    def check(self, model_id):
        if model_id == "missing":
            return None
        return Gate1Result(
            model_id=model_id,
            ran_at="2026-11-16T20:00:00",
            passed=False,
            checks=[Gate1Check(name="cameras_match", label="Camera", status="fail", reason="lệch", next_step="sửa")],
            checker="fake",
        )

    def queue(self):
        return [
            ReviewQueueItem(
                model_id="run-0715/ckpt-15", gate1_passed=True, gate1_failed=0, gate1_warnings=0, gate1_status="pass"
            )
        ]

    def history(self, model_id):
        return []

    def decide(self, request, role):
        self.calls.append((request, role))
        if role != "reviewer":
            raise StudioActionError(403, "Chỉ Reviewer ghi được quyết định duyệt (FR7)")
        return ReviewDecision(
            id=1,
            model_id=request.model_id,
            decision=request.decision,
            reviewer=request.reviewer,
            at="t",
            gate1_passed=True,
        )


@pytest.fixture
def desk():
    fake = FakeDesk()

    def provide():
        return fake

    app.dependency_overrides[get_gate1_checker] = provide
    app.dependency_overrides[get_review_desk] = provide
    yield fake
    app.dependency_overrides.pop(get_gate1_checker, None)
    app.dependency_overrides.pop(get_review_desk, None)


@pytest.mark.asyncio
async def test_gate1_by_query_model_id_with_slash(client, desk):
    response = await client.get("/api/gate1", params={"model_id": "run-0715/ckpt-15"})
    assert response.status_code == 200
    body = response.json()
    assert body["model_id"] == "run-0715/ckpt-15" and body["checks"][0]["next_step"] == "sửa"
    assert (await client.get("/api/gate1", params={"model_id": "missing"})).status_code == 404
    assert (await client.get("/api/gate1")).status_code == 422


class FakeBuilder:
    def build(self, model_id):
        if model_id == "missing":
            return None
        if model_id == "down":
            # Gộp dev 17/11: trên nền nhánh 001, thiếu / hỏng DB là `StudioUnavailableError` (→ 503 chỉ kèm mã lỗi).
            raise StudioUnavailableError("Chưa có chỉ mục: không thấy studio.db (STUDIO_DB_PATH).")
        return Pipeline(
            model_id=model_id,
            gate1_ran_at="t",
            checker="fake",
            stopped_at="gate1",
            steps=[PipelineStep(key="gate1", label="Cổng 1", status="fail", summary="0/1 đạt · 1 không đạt")],
        )


@pytest.mark.asyncio
async def test_pipeline_by_query_model_id(client):
    app.dependency_overrides[get_pipeline_builder] = lambda: FakeBuilder()
    try:
        ok = await client.get("/api/pipeline", params={"model_id": "run-0702/ckpt-22"})
        assert ok.status_code == 200 and ok.json()["stopped_at"] == "gate1"
        assert (await client.get("/api/pipeline", params={"model_id": "missing"})).status_code == 404
        assert (await client.get("/api/pipeline", params={"model_id": "down"})).status_code == 503
        assert (await client.get("/api/pipeline")).status_code == 422
    finally:
        app.dependency_overrides.pop(get_pipeline_builder, None)


@pytest.mark.asyncio
async def test_queue(client, desk):
    assert (await client.get("/api/reviews")).json()[0]["model_id"] == "run-0715/ckpt-15"


@pytest.mark.asyncio
async def test_decision_reads_role_header(client, desk):
    body = {"model_id": "run-0715/ckpt-15", "decision": "approve", "reviewer": "Long"}
    denied = await client.post("/api/reviews/decisions", json=body, headers={"X-Role": "engineer"})
    assert denied.status_code == 403 and "Reviewer" in denied.json()["detail"]
    ok = await client.post("/api/reviews/decisions", json=body, headers={"X-Role": "reviewer"})
    assert ok.status_code == 200 and ok.json()["decision"] == "approve"
    assert [role for _, role in desk.calls] == ["engineer", "reviewer"]


@pytest.mark.asyncio
async def test_reject_without_reason_is_422(client, desk):
    body = {"model_id": "m", "decision": "reject", "reviewer": "Long"}
    response = await client.post("/api/reviews/decisions", json=body, headers={"X-Role": "reviewer"})
    assert response.status_code == 422
    assert desk.calls == []


class FakeEvidence:
    def __init__(self):
        self.asked = []

    def evidence(self, model_id, threshold=0.8):
        self.asked.append((model_id, threshold))
        if model_id == "missing":
            return None
        stage = EvidenceStage(key="noise_dev", label="2. Noise Check (Dev)", status="fail", summary="0/8", blocks=True)
        return ApprovalEvidence(model_id=model_id, threshold=threshold, stages=[stage], blockers=["x"], can_approve=False)

    def evaluated_models(self):
        return ["b/2", "a/1"]


@pytest.mark.asyncio
async def test_evidence_all_reads_the_same_evidence_for_many_checkpoints(client):
    """Tổng quan / Duyệt / Model đọc một lần cho nhiều checkpoint; mặc định là các checkpoint đã đánh giá (như Pipeline)."""
    fake = FakeEvidence()
    app.dependency_overrides[get_review_evidence] = lambda: fake
    try:
        default = (await client.get("/api/reviews/evidence-all")).json()
        assert [e["model_id"] for e in default] == ["b/2", "a/1"]
        assert default[0]["stages"][0]["status"] == "fail"
        fake.asked.clear()
        picked = await client.get(
            "/api/reviews/evidence-all", params=[("model_id", "a/1"), ("model_id", "missing"), ("model_id", "a/1"),
                                                 ("threshold", "90")]
        )
        assert [e["model_id"] for e in picked.json()] == ["a/1"]  # không tìm thấy thì bỏ, trùng thì gọi một lần
        assert fake.asked == [("a/1", 0.9), ("missing", 0.9)]
    finally:
        app.dependency_overrides.pop(get_review_evidence, None)
    app.dependency_overrides[get_review_evidence] = lambda: None
    try:
        assert (await client.get("/api/reviews/evidence-all")).json() == []
    finally:
        app.dependency_overrides.pop(get_review_evidence, None)
