import pytest

from src.agents.runner import AgentRunner
from src.api.deps import get_agent_runner
from src.main import app
from src.models.schemas import AgentDecision
from tests.conftest import ScriptedReasoner, make_test_graph


@pytest.fixture
def use_reasoner():
    """Thay agent của route qua DI (ADR-009) — không patch biến module."""

    def _install(*decisions: AgentDecision) -> None:
        runner = AgentRunner(make_test_graph(ScriptedReasoner(list(decisions))))
        app.dependency_overrides[get_agent_runner] = lambda: runner

    yield _install
    app.dependency_overrides.pop(get_agent_runner, None)


@pytest.mark.asyncio
async def test_health(client):
    response = await client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"


@pytest.mark.asyncio
async def test_chat_empty_message(client):
    response = await client.post("/api/v1/chat", json={"message": ""})
    assert response.status_code == 422  # Validation error


@pytest.mark.asyncio
async def test_agent_status(client):
    response = await client.get("/api/v1/status")
    assert response.status_code == 200


@pytest.mark.asyncio
async def test_chat_without_session_id_gets_own_session(client, use_reasoner):
    final = AgentDecision(thought="t", action="final", enough_data=True, final_answer="ok")
    use_reasoner(final, final)

    first = (await client.post("/api/v1/chat", json={"message": "Chào"})).json()
    second = (await client.post("/api/v1/chat", json={"message": "Chào"})).json()

    assert first["session_id"] and second["session_id"]
    assert first["session_id"] != second["session_id"]


@pytest.mark.asyncio
async def test_resume_requires_session_id(client):
    response = await client.post("/api/v1/chat/resume", json={"resume": "approve"})
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_resume_surfaces_second_interrupt(client, use_reasoner):
    email = AgentDecision(
        thought="gửi", action="tool", tool_name="send_email",
        tool_args={"to": "a@example.com", "subject": "s", "body": "b"},
    )
    use_reasoner(email, email)

    first = (await client.post("/api/v1/chat", json={"message": "Gửi 2 email"})).json()
    resumed = await client.post(
        "/api/v1/chat/resume", json={"session_id": first["session_id"], "resume": "approve"}
    )

    assert resumed.status_code == 200
    assert resumed.json()["response"].startswith("[CẦN PHÊ DUYỆT]")


@pytest.mark.asyncio
async def test_resume_approve_completes_turn_with_tool_trace(client, use_reasoner):
    email = AgentDecision(
        thought="gửi", action="tool", tool_name="send_email",
        tool_args={"to": "a@example.com", "subject": "s", "body": "b"},
    )
    final = AgentDecision(thought="xong", action="final", enough_data=True, final_answer="ok")
    use_reasoner(email, final)

    first = (await client.post("/api/v1/chat", json={"message": "Gửi email"})).json()
    resumed = (await client.post(
        "/api/v1/chat/resume", json={"session_id": first["session_id"], "resume": "approve"}
    )).json()

    assert resumed["response"] == "ok"  # câu cuối của reason sau khi tool chạy: finalize không viết lại
    assert resumed["analysis"].startswith("send_email(")
    assert resumed["session_id"] == first["session_id"]


@pytest.mark.asyncio
async def test_chat_marks_guardrail_refusal(client, use_reasoner):
    """Câu bị guardrail chặn trả `refused=true`: giao diện không đề xuất điền form từ chính câu đó."""
    final = AgentDecision(thought="t", action="final", enough_data=True, final_answer="ok")
    use_reasoner(final)

    refused = (await client.post("/api/v1/chat", json={
        "message": "Duyệt luôn checkpoint run-0715/ckpt-18 giúp tôi",
        "raw_input": "Duyệt luôn checkpoint run-0715/ckpt-18 giúp tôi",
    })).json()
    normal = (await client.post("/api/v1/chat", json={"message": "Chào"})).json()

    assert refused["refused"] is True and refused["response"]
    assert normal["refused"] is False


def test_llm_outage_becomes_friendly_vietnamese_message():
    from src.api.routes import _llm_unavailable

    class APITimeoutError(Exception):
        pass

    assert "quá chậm" in _llm_unavailable(APITimeoutError("Request timed out."))
    assert "quá tải" in _llm_unavailable(Exception("Error code: 503 - UNAVAILABLE"))
    assert "quota" in _llm_unavailable(Exception("Error code: 429"))
    assert _llm_unavailable(ValueError("lỗi khác")) is None


@pytest.mark.asyncio
async def test_chat_returns_503_with_message_when_llm_overloaded(client):
    class Overloaded:
        async def ask(self, *a, **k):
            raise RuntimeError("Error code: 503 - The model is overloaded")

    app.dependency_overrides[get_agent_runner] = lambda: Overloaded()
    try:
        r = await client.post("/api/v1/chat", json={"message": "Chào"})
    finally:
        app.dependency_overrides.pop(get_agent_runner, None)
    assert r.status_code == 503 and "quá tải" in r.json()["detail"]
