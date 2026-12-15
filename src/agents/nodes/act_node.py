"""Node `act` — thực thi tool an toàn; tool rủi ro thì HOÃN sang human_review.

Vì sao tồn tại: cần một chỗ duy nhất trung gian giữa "LLM muốn gọi tool"
và "tool thực sự chạy" để (a) kiểm tra tool có rủi ro không (HITL route),
(b) ghi tool_trace làm minh chứng eval, (c) lỗi tool được ghi TƯỜNG MINH
vào trace cho vòng reason sau xử lý — không nuốt lỗi âm thầm.
"""

from __future__ import annotations

import logging

from src.agents.state import AgentState
from src.agents.tools import RISKY_PRECHECKS, RISKY_TOOL_NAMES, TOOL_REGISTRY
from src.agents.tools.demo_guard import demo_precheck

logger = logging.getLogger("ai20k.act")


async def act_node(state: AgentState) -> dict:
    decision = state.get("last_decision", {})
    tool_name = decision.get("tool_name", "")
    tool_args: dict = decision.get("tool_args", {}) or {}
    trace = list(state.get("tool_trace", []))

    if tool_name in RISKY_TOOL_NAMES:
        precheck = RISKY_PRECHECKS.get(tool_name)
        problem = demo_precheck(tool_name, tool_args) or (precheck(tool_args) if precheck else None)
        if problem:
            # Tham số sai: không xin phê duyệt một job không chạy được; lỗi là dữ kiện cho vòng reason sau.
            logger.warning("act — %s không qua kiểm tham số: %s", tool_name, problem)
            trace.append({"tool": tool_name, "args": tool_args, "output": f"TOOL_ERROR: chưa gửi phê duyệt — {problem}"})
            return {"tool_trace": trace, "pending_action": None, "stage": "act"}
        # KHÔNG chạy — đẩy sang human_review chờ interrupt()/phê duyệt.
        logger.warning("act — tool rủi ro %s hoãn sang human_review", tool_name)
        return {"pending_action": {"tool": tool_name, "args": tool_args}, "stage": "human_review"}

    if tool_name not in TOOL_REGISTRY:
        # reason_node đã chặn, đây là defense-in-depth (belts and braces).
        logger.error("FAILED act — tool ngoài registry: %r", tool_name)
        raise ValueError(f"Tool ngoài registry: {tool_name!r}")

    tool = TOOL_REGISTRY[tool_name]
    # LLM hay gửi `null` cho tham số tùy chọn ("keyword": null): coi như không truyền để tool dùng mặc định, thay vì lỗi
    # validate kiểu str. Tham số bắt buộc mà null thì vẫn lỗi "missing" như cũ.
    call_args = {k: v for k, v in tool_args.items() if v is not None}
    try:
        output = tool.invoke(call_args)
    except Exception as exc:  # lỗi tool là DỮ KIỆN cho vòng reason sau
        logger.error("FAILED act — tool %s lỗi: %s", tool_name, exc)
        output = f"TOOL_ERROR: {exc}"
    trace.append({"tool": tool_name, "args": tool_args, "output": str(output)})
    logger.info("act — %s(%s) -> %s", tool_name, tool_args, str(output)[:80])
    return {"tool_trace": trace, "pending_action": None, "stage": "act"}
