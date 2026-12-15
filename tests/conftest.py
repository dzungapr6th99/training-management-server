"""Shared fixtures — mock LLM qua injection, KHÔNG gọi API thật.

Vì sao tồn tại: graph v2 nhận reason_fn/generate_fn injectable nên test
không cần monkeypatch ChatOpenAI — mock đúng tầng (tại seam), phần graph
được test thật 100%.
"""

import os
import tempfile
from unittest.mock import AsyncMock

# `src.main` nối nhật ký thao tác (spec 006) lúc import, theo .env của máy: không đặt gì thì DB nhật ký nằm cạnh DB chỉ mục
# của người chạy test, và mỗi lần chạy test ghi hàng nghìn dòng "local / example.com" vào đó (thấy ở cột "Lần cập nhật cuối"
# của bảng Robot). Trỏ nó vào thư mục tạm TRƯỚC mọi import của `src`; biến môi trường thắng .env.
os.environ["ACCESS_DB_PATH"] = os.path.join(tempfile.mkdtemp(prefix="pytest-access-"), "access.db")
# .env của máy có thể trỏ DATABASE_URL vào Neon thật (tài khoản, runner, quyền, quyết định duyệt): test không bao giờ
# được ghi lên đó. Để trống thì mọi service dùng SQLite. Test Postgres thật chỉ chạy khi đặt TEST_DATABASE_URL
# (tests/test_services/test_sql_backend.py).
os.environ["DATABASE_URL"] = ""
os.environ["DATABASE_URL_UNPOOLED"] = ""
# Route thử nghiệm của spec 008 bật theo .env của máy (STUDIO_EXPERIMENTAL_ROUTES); test hợp đồng OpenAPI phải thấy app
# mặc định, nên tắt ở đây. Test của route thử nghiệm tự gắn router (tests/test_api/test_shelf_local_routes.py).
os.environ.setdefault("STUDIO_EXPERIMENTAL_ROUTES", "0")
os.environ["PUBLIC_QUOTA_WATCH"] = "false"  # test gọi QuotaWatcher.tick() trực tiếp, không chạy luồng nền
os.environ["HF_SMALL_FILES"] = "false"  # test không gọi Hugging Face; test của hf_files dùng hàm giả
# Test không gọi LLM thật: `.env` của máy dev có thể có key Gemini / OpenAI và tên model hợp lệ (vd. 13/12 đặt
# MODEL_CLASSIFY=gemini-3.5-flash làm test annotator gọi Gemini qua mạng thay vì luật). Test nào cần LLM thì tự giả.
os.environ["LLM_PROVIDER"] = "openai"
os.environ["OPENAI_API_KEY"] = ""
os.environ["GEMINI_API_KEY"] = ""
os.environ["GOOGLE_API_KEY"] = ""
os.environ["OPENROUTER_API_KEY"] = ""
os.environ["OLLAMA_FALLBACK_MODEL"] = ""
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"
# Test chạy ở chế độ xác thực dev (header X-Role): `.env` của máy dev có thể đặt AUTH_MODE=otp (14/12 làm 125 test
# API trả 401). Test nào cần chế độ khác thì tự đặt.
os.environ["AUTH_MODE"] = "dev"
# App inventory is opt-in in tests. Fixtures for individual tools supply only their own readers.
os.environ.setdefault("LOCAL_AGENT_APP_STATUS_ENABLED", "false")

import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from langgraph.checkpoint.memory import MemorySaver

from src.agents.graph import build_graph
from src.models.schemas import AgentDecision, FinalAnswer


class ScriptedReasoner:
    """Reason giả định — phát lần lượt các decision cho sẵn, đếm số lần gọi."""

    def __init__(self, decisions: list[AgentDecision]):
        self.decisions = list(decisions)
        self.calls = 0

    async def __call__(self, state) -> AgentDecision:
        self.calls += 1
        if not self.decisions:
            raise AssertionError("ScriptedReasoner hết decision — graph loop nhiều hơn dự kiến")
        return self.decisions.pop(0)


class AlwaysToolReasoner:
    """Luôn đòi gọi tool, mỗi vòng một tham số mới (lặp đúng lời gọi cũ thì graph sang finalize) — test escape hatch
    max_iterations."""

    def __init__(self):
        self.calls = 0

    async def __call__(self, state) -> AgentDecision:
        self.calls += 1
        return AgentDecision(
            thought=f"vòng {self.calls}: vẫn cần thêm dữ kiện",
            action="tool",
            tool_name="search_knowledge",
            tool_args={"query": f"{state.get('query', '')} ({self.calls})"},
            enough_data=False,
        )


async def fake_generate(state, partial: bool = False) -> FinalAnswer:
    """Generate giả định — gói tool trace + human decisions vào câu trả lời."""
    trace = state.get("tool_trace", [])
    outputs = "; ".join(f"{t['tool']}={t['output']}" for t in trace) or "no-tools"
    humans = "; ".join(f"human:{h['decision']}" for h in state.get("human_decisions", [])) or "human:none"
    return FinalAnswer(
        answer=f"FAKE ANSWER for {state.get('query', '')!r}. tools: {outputs}. {humans}.",
        confidence=0.9,
        used_tools=[t["tool"] for t in trace],
    )


@pytest_asyncio.fixture
async def client():
    """Async HTTP client for testing API endpoints."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


@pytest_asyncio.fixture
def mock_llm():
    """Mock LLM to avoid calling OpenAI during tests."""
    mock = AsyncMock()
    mock.ainvoke.return_value = AsyncMock(content="Mocked LLM response")
    return mock


def make_test_graph(reasoner, max_iterations: int = 8, checkpointer=None):
    """Build graph với LLM giả — helper dùng chung các test agent."""
    return build_graph(
        reason_fn=reasoner,
        generate_fn=fake_generate,
        max_iterations=max_iterations,
        checkpointer=checkpointer if checkpointer is not None else MemorySaver(),
    )


# Import cuối file để tránh circular import khi conftest được load sớm.
from src.main import app  # noqa: E402
