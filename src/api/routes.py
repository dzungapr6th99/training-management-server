"""API routes — nhận AgentRunner qua DI, không chạm LangGraph (ADR-009).

Client giữ `session_id`: gửi lại ở /chat để chat tiếp cùng thread, và ở
/chat/resume để duyệt/từ chối hành động rủi ro (HITL). Chi tiết LangGraph
(thread_id, Command, __interrupt__) nằm trong `src/agents/runner.py`.
"""

import asyncio
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

from fastapi import APIRouter, Depends, HTTPException, Request
from starlette.concurrency import run_in_threadpool

from src.agents.runner import AgentRunner, TurnResult
from src.api.deps import get_agent_runner
from src.local_agent import memory
from src.local_agent.config import LocalAgentSettings
from src.local_agent.fallback import answer_locally, primary_unavailable
from src.local_agent.trace import write_trace
from src.models.schemas import ChatRequest, ChatResponse, ResumeRequest

logger = logging.getLogger("ai20k.api")
_RULE_TRACE_PATH = Path("logs/rule_miss_traces.jsonl")


def _log_rule_miss(request: ChatRequest, turn: TurnResult) -> None:
    """Ghi trace khi rule-based frontend không bắt được trường nào nhưng AI phát hiện được ý định điền form."""
    if request.rule_matched_keys is None or len(request.rule_matched_keys) > 0:
        return
    if not turn.form_patch and turn.interrupt is None:
        return
    entry = {
        "ts": datetime.now(UTC).isoformat(),
        "session_id": request.session_id,
        "copilot_mode": request.copilot_mode,
        "raw_input": request.raw_input or request.message,
        "ai_form_patch": turn.form_patch,
        "ai_pending_action": turn.interrupt,
        "ai_response": turn.response,
    }
    try:
        _RULE_TRACE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with _RULE_TRACE_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        logger.info("RULE_MISS_TRACE saved for input=%r patch=%s", entry["raw_input"], turn.form_patch)
    except OSError as exc:
        logger.warning("Could not write rule miss trace: %s", exc)

def _llm_unavailable(exc: Exception) -> str | None:
    """Lỗi tạm thời của dịch vụ LLM (hết giờ, quá tải, hết quota) -> câu tiếng Việt cho người dùng; lỗi khác -> None.

    So theo tên lớp / mã lỗi thay vì import SDK (api không phụ thuộc thư viện LLM, ADR-009).
    """
    text = str(exc)
    if type(exc).__name__ in ("APITimeoutError", "ReadTimeout", "TimeoutError") or "timed out" in text.lower():
        return "Dịch vụ AI phản hồi quá chậm nên mình đã dừng chờ. Bạn gửi lại câu hỏi sau ít giây nhé."
    if "503" in text or "UNAVAILABLE" in text or type(exc).__name__ == "APIConnectionError":
        return "Dịch vụ AI đang quá tải hoặc không kết nối được. Bạn thử lại sau ít phút nhé."
    if "429" in text or "RESOURCE_EXHAUSTED" in text:
        return "Đã hết lượt gọi dịch vụ AI (quota) trong lúc này. Thử lại sau, hoặc đổi model trong .env."
    return None


router = APIRouter()


def _resume_local_design(session_id, decision, reader, service, owner, limit):
    from src.local_agent.training_design.engine import resume

    with memory.scope(owner, limit=limit):
        return resume(session_id, decision, reader, service)


def _to_chat_response(turn: TurnResult, session_id: str) -> ChatResponse:
    if turn.interrupt is not None:
        pending = turn.interrupt if isinstance(turn.interrupt, dict) else {"value": turn.interrupt}
        return ChatResponse(
            response=f"[CẦN PHÊ DUYỆT] {turn.interrupt}. POST /chat/resume với resume='approve' hoặc 'reject'.",
            analysis="HITL interrupt",
            session_id=session_id,
            pending_action=pending,
            form_patch=turn.form_patch,
        )
    analysis = "; ".join(f"{t['tool']}({t['args']}) -> {str(t['output'])[:60]}" for t in turn.tool_trace)
    return ChatResponse(response=turn.response, analysis=analysis, session_id=session_id, form_patch=turn.form_patch,
                        refused=turn.refused)


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest, http_request: Request,
               runner: AgentRunner = Depends(get_agent_runner)) -> ChatResponse:
    """Chat với AI agent. Nếu agent đang chờ human review, response chứa hướng dẫn resume."""
    local = LocalAgentSettings()
    try:
        primary = runner.ask(request.message, request.session_id, user_input=request.raw_input)
        turn = await asyncio.wait_for(primary, timeout=local.primary_timeout_seconds) if local.fallback_enabled else await primary
    except Exception as exc:
        if local.fallback_enabled and primary_unavailable(exc):
            start = perf_counter()
            local_answer = await run_in_threadpool(
                answer_locally,
                request,
                local,
                getattr(http_request.app.state, "shelf_local", None),
                getattr(http_request.app.state, "studio_reader", None),
                job_logs=getattr(http_request.app.state, "job_log_reader", None),
                evidence_reader=getattr(http_request.app.state, "review_evidence", None),
                status_paths=getattr(http_request.app.state, "studio_paths", None),
                referer=http_request.headers.get("referer", ""),
                origin=http_request.headers.get("origin") or str(http_request.base_url),
                memory_owner=memory.owner_for(getattr(http_request.state, "identity", None), request.session_id),
            )
            await run_in_threadpool(
                write_trace, request.session_id, type(exc).__name__, local_answer, int((perf_counter() - start) * 1000),
            )
            from src.local_agent.approvals import propose
            pending = local_answer.pending_action or propose(
                request.session_id, local_answer.form_patch.get("suggest_href"),
                owner=memory.owner_for(getattr(http_request.state, "identity", None), request.session_id),
                limit=local.memory_items,
            )
            return ChatResponse(
                response=local_answer.response,
                analysis=json.dumps({
                    "route": "local_fallback",
                    "local_model": local.model,
                    "context_tokens": local.context_tokens,
                    "primary_error": type(exc).__name__,
                    "action": local_answer.action,
                    "target": local_answer.target.model_dump() if local_answer.target else None,
                    "scenario": local_answer.scenario,
                    "run_id": local_answer.run_id,
                    "job_id": local_answer.job_id,
                    "tools": local_answer.tool_calls,
                    "checkpoint_candidates": local_answer.checkpoint_candidates,
                    "history_messages_available": local_answer.history_messages_available,
                    "context_selection": local_answer.context_selection,
                    "used_local_model": local_answer.used_local_model,
                }, ensure_ascii=False),
                session_id=request.session_id,
                form_patch=local_answer.form_patch,
                pending_action=pending,
            )
        logger.error("FAILED /chat — %s", exc)
        friendly = _llm_unavailable(exc)
        if friendly:
            raise HTTPException(status_code=503, detail=friendly) from exc
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    _log_rule_miss(request, turn)
    return _to_chat_response(turn, request.session_id)


@router.post("/chat/resume", response_model=ChatResponse)
async def chat_resume(request: ResumeRequest, http_request: Request,
                      runner: AgentRunner = Depends(get_agent_runner)) -> ChatResponse:
    """Resume sau HITL interrupt — phê duyệt hoặc từ chối hành động rủi ro."""
    try:
        local = LocalAgentSettings()
        owner = memory.owner_for(getattr(http_request.state, "identity", None), request.session_id)
        if local.train_design_enabled:
            design_answer = await run_in_threadpool(
                _resume_local_design, request.session_id, request.resume,
                getattr(http_request.app.state, "studio_reader", None),
                getattr(http_request.app.state, "shelf_local", None),
                owner, local.memory_items,
            )
            if design_answer is not None:
                return ChatResponse(response=design_answer.response, session_id=request.session_id,
                    form_patch=design_answer.form_patch, pending_action=design_answer.pending_action,
                    analysis=json.dumps({"route": "local_train_design", "action": design_answer.action,
                                         "job_id": design_answer.job_id, "tools": design_answer.tool_calls,
                                         "used_local_model": design_answer.used_local_model}, ensure_ascii=False))
        from src.local_agent.approvals import resume
        local_result = await run_in_threadpool(
            resume, request.session_id, request.resume,
            getattr(http_request.app.state, "shelf_local", None),
            owner=owner, limit=local.memory_items,
        )
        if local_result is not None:
            return ChatResponse(response=local_result["response"], session_id=request.session_id,
                                analysis=json.dumps({"route": "local_approval", **local_result}, ensure_ascii=False))
        turn = await runner.resume(request.resume, request.session_id)
        return _to_chat_response(turn, request.session_id)
    except Exception as exc:
        logger.error("FAILED /chat/resume — %s", exc)
        friendly = _llm_unavailable(exc)
        if friendly:
            raise HTTPException(status_code=503, detail=friendly) from exc
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/status")
async def agent_status():
    """Kiểm tra trạng thái agent."""
    return {"status": "ready", "agent": "LangGraph Agent v2.0"}
