"""AgentRunner — ranh giới giữa tầng API và LangGraph (ADR-009).

Vì sao tồn tại: route chỉ cần "hỏi" và "duyệt/từ chối", không cần biết LangGraph
dùng `config={"configurable": {"thread_id": ...}}`, `Command(resume=...)` hay trả
`__interrupt__`. Gom chi tiết đó vào đây → đổi framework agent chỉ sửa
`src/agents/`, không đụng `src/api/` (dependency rule: tests/test_architecture.py).

Graph phải là MỘT instance dùng chung (xem `src/api/deps.py`): checkpointer
MemorySaver giữ state HITL theo thread_id trong bộ nhớ của instance đó.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from langgraph.types import Command


@dataclass(frozen=True)
class TurnResult:
    """Kết quả một lượt agent, không phụ thuộc framework.

    `interrupt` khác None → agent đang chờ human duyệt hành động rủi ro.
    """

    response: str = ""
    tool_trace: list[dict] = field(default_factory=list)
    interrupt: Any = None
    form_patch: dict = field(default_factory=dict)
    refused: bool = False  # guardrail chặn câu này: giao diện không đề xuất điền form từ nó


class AgentRunner:
    """Chạy graph đã compile cho một session (thread_id)."""

    def __init__(self, graph: Any):
        self._graph = graph

    async def ask(self, message: str, session_id: str, user_input: str | None = None) -> TurnResult:
        """`message` là toàn bộ nội dung gửi LLM; `user_input` là riêng câu user vừa gõ (guardrail kiểm đủ luật câu này).

        `user_input` đi qua config của lượt này, không vào state (state được checkpointer giữ qua các lượt).
        """
        config = _config(session_id)
        config["configurable"]["user_input"] = (user_input or "").strip() or message
        result = await self._graph.ainvoke({"query": message}, config=config)
        return _to_turn_result(result)

    async def resume(self, decision: str, session_id: str) -> TurnResult:
        """Tiếp tục sau HITL interrupt — `decision` là "approve" | "reject"."""
        result = await self._graph.ainvoke(Command(resume=decision), config=_config(session_id))
        return _to_turn_result(result)


def _config(session_id: str) -> dict:
    return {"configurable": {"thread_id": session_id}}


def _to_turn_result(result: dict) -> TurnResult:
    patch = (result.get("last_decision") or {}).get("form_patch") or {}
    # Cả ask lẫn resume đều có thể dừng ở interrupt (vd agent muốn gửi email thứ 2).
    if "__interrupt__" in result:
        first = result["__interrupt__"][0]
        return TurnResult(interrupt=getattr(first, "value", first), form_patch=patch)
    return TurnResult(response=result.get("response", ""), tool_trace=result.get("tool_trace", []), form_patch=patch,
                      refused=bool(result.get("refusal_reason")))
