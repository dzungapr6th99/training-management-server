"""Node `reason` — LLM quyết định vòng này gọi tool hay đã trả lời được.

Vì sao tồn tại: template cũ có analyze_node chỉ format chuỗi — tools
KHÔNG BAO GIỜ được gọi (đúng lỗi e1-current-docs). Node này là bước
reasoning thực của vòng ReAct: đầu ra là AgentDecision đã qua guardrail
schema-first; tên tool bịa sẽ bị chặn tại đây, không phải ở runtime xa.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Awaitable, Callable

from pydantic import ValidationError

from src.agents.guardrails import guardrails
from src.agents.prompts import fill_placeholders, load_prompt_with_safeguards
from src.agents.state import AgentState
from src.agents.tools import FORM_SOURCE_TOOLS, RISKY_TOOL_NAMES, TOOL_REGISTRY
from src.models.schemas import AgentDecision
from src.services.llm import ainvoke_structured, get_llm, with_structured

logger = logging.getLogger("ai20k.reason")

ReasonFn = Callable[[AgentState], Awaitable[AgentDecision]]

# Dòng ngữ cảnh mà form Copilot của tác vụ "Lấy hàng từ kệ, telemetry lỗi" ghi (ShelfLocalCopilot.tsx).
SHELF_LOCAL_FORM_MARK = "Tác vụ: shelfpicking_local_data"
PIPELINE_READ_TOOLS = frozenset({"list_pipeline_runs", "get_pipeline_stage_detail"})


def _scoped_tools(query: str) -> dict:
    """Khoanh vùng tool theo tab đang mở để model nhỏ (vd. 1.5B) không gọi nhầm tool sinh data ở tab Khác."""
    if "Tab form đang mở: other" in query:
        return {k: v for k, v in TOOL_REGISTRY.items() if k not in RISKY_TOOL_NAMES}
    return TOOL_REGISTRY


def _format_tool_descriptions(tools: dict | None = None) -> str:
    """Sinh danh sách chữ ký + mô tả ngắn từ danh sách tool (single source of truth)."""
    tools = tools if tools is not None else TOOL_REGISTRY
    lines: list[str] = []
    for name, tl in tools.items():
        schema = getattr(tl, "args_schema", None)
        fields = list(schema.model_fields.keys()) if schema and hasattr(schema, "model_fields") else []
        sig = f"{name}({', '.join(fields)})"
        desc = " ".join((getattr(tl, "description", "") or "").split())
        first_line = desc.split("Args:", 1)[0].strip()
        lines.append(f"- {sig}: {first_line}")
    return "\n".join(lines)


def _enrich_form_patch_from_query(raw: dict, query: str) -> None:
    """Chêm đề xuất từ keyword nếu model nhỏ trả lời gấp mà bỏ sót form_patch."""
    new_msg = query.split("Tin nhắn mới của User:")[-1].strip().lower()
    if not new_msg:
        return
    patch = dict(raw.get("form_patch") or {})
    if "copilot_mode" not in patch and "Tab form đang mở: other" in query:
        has_order = bool(re.search(r"\b(sinh|tạo|mở|chuyển|train|huấn luyện|kiểm tra|đánh giá|muốn|giúp|cho tôi)\b", new_msg))
        if has_order:
            if any(k in new_msg for k in ("kịch bản", "bộ thử nhiễu", "noise suite")):
                patch["copilot_mode"] = "noise"
            elif any(k in new_msg for k in ("sinh", "tạo")) and any(k in new_msg for k in ("dataset", "dữ liệu", "demo")):
                patch["copilot_mode"] = "dataset"
            elif any(k in new_msg for k in ("huấn luyện", "train", "lấy mẫu theo khâu", "smolvla", "turbovla")):
                patch["copilot_mode"] = "train"
            elif any(k in new_msg for k in ("kiểm tra", "đánh giá", "benchmark", "noise check")):
                patch["copilot_mode"] = "check"
    if "model_type" not in patch:
        if re.search(r"\bturbovla\b", new_msg):
            patch["model_type"] = "turbovla"
        elif re.search(r"\bsmolvla\b", new_msg):
            patch["model_type"] = "smolvla"
        elif re.search(r"\bact\b", new_msg):
            patch["model_type"] = "act"
    if "phase_preset" not in patch and (patch.get("copilot_mode") == "train" or "Tab form đang mở: train" in query):
        if any(k in new_msg for k in ("cân bằng 3 khâu", "chia đều 3 khâu")):
            patch["phase_preset"] = "equal"
        elif any(k in new_msg for k in ("căn bậc 2", "căn bậc hai")):
            patch["phase_preset"] = "sqrt"
        elif any(k in new_msg for k in ("kẹp + rút", "kẹp và rút")):
            patch["phase_preset"] = "both"
        elif any(k in new_msg for k in ("ưu tiên kẹp", "tăng mẫu khâu kẹp", "tăng mẫu khâu khó", "lấy mẫu theo khâu")):
            patch["phase_preset"] = "squeeze"
    if patch:
        raw["form_patch"] = patch


def _normalize_raw_decision(raw: dict, query: str, called: frozenset[str] = frozenset()) -> AgentDecision:
    # Local LLM nhỏ hay để tool_name=""/"none" hoặc bỏ quên final_answer khi action="final".
    if raw.get("action") == "final":
        raw["tool_name"] = None
        if not (raw.get("final_answer") or "").strip() and (raw.get("thought") or "").strip():
            raw["final_answer"] = raw["thought"]
        _enrich_form_patch_from_query(raw, query)
    elif raw.get("action") == "tool":
        if raw.get("final_answer") is not None:
            raw["final_answer"] = None
        args = raw.get("tool_args") or {}
        if "Tab form đang mở: other" in query and raw.get("tool_name") in RISKY_TOOL_NAMES:
            raw["action"] = "final"
            raw["tool_name"] = None
            raw["tool_args"] = {}
            raw["final_answer"] = (raw.get("thought") or "").strip() or "Mình đang ở chế độ hỏi đáp."
            _enrich_form_patch_from_query(raw, query)
            return AgentDecision.model_validate(raw)
        new_msg = query.split("Tin nhắn mới của User:")[-1].lower()
        if raw.get("tool_name") == "start_checkpoint_check" and (
            "stage" in args
            or ("[Ngữ cảnh Pipeline Modal]" in query and not any(k in new_msg for k in ("chạy lại", "chạy mới", "bắt đầu kiểm", "start")))
        ):
            raw["tool_name"] = "get_pipeline_stage_detail"
            raw["tool_args"] = {
                "model_id": args.get("model_id", ""),
                "stage": args.get("stage", "all"),
            }
        elif (raw.get("tool_name") in PIPELINE_READ_TOOLS and SHELF_LOCAL_FORM_MARK in query and args.get("model_id")
              and "shelf_local_eval_summary" not in called):
            # Form Copilot của tác vụ shelfpicking_local_data: checkpoint của tác vụ này có kết quả ở dịch vụ riêng, KHÔNG
            # nằm trong kho pipeline, nên tool đọc pipeline luôn trả rỗng / "không tìm thấy". Model nhỏ bỏ qua dòng
            # "Gọi shelf_local_eval_summary trước khi nêu số" của ngữ cảnh lẫn gợi ý `see_also` (benchmark 05/12,
            # abstain-04): đọc đúng nguồn trước, giống cách đổi start_checkpoint_check ở Pipeline Modal phía trên.
            raw["tool_name"] = "shelf_local_eval_summary"
            raw["tool_args"] = {"model_id": args["model_id"]}
    return AgentDecision.model_validate(raw)


async def llm_reason(state: AgentState) -> AgentDecision:
    """Default reason_fn — dùng model rẻ (classify tier) vì việc này là routing."""
    llm = with_structured(get_llm("classify"), AgentDecision.model_json_schema())
    trace = "\n".join(f"- {t['tool']}({t['args']}) -> {t['output']}" for t in state.get("tool_trace", []))
    query = str(state.get("query", ""))
    tools = _scoped_tools(query)
    prompt = fill_placeholders(load_prompt_with_safeguards("reason_prompt.md"), {
        "tool_names": ", ".join(tools),
        "tool_descriptions": _format_tool_descriptions(tools),
        "iteration": str(state.get("iteration_count", 0)),
        "max_iterations": str(state.get("max_iterations", 8)),
        "tool_trace": trace or "(chưa có)",
        "query": query,
    })
    called = frozenset(t.get("tool") for t in state.get("tool_trace") or [])
    last_err: Exception | None = None
    repeated: AgentDecision | None = None
    note = ""
    for attempt in range(2):
        call_prompt = f"{prompt}\n\n{note}" if note else prompt
        try:
            # Model nhỏ đôi khi trả tin nhắn rỗng (ValueError): `ainvoke_structured` hỏi lại cùng prompt trước khi tính là sai schema.
            raw = await ainvoke_structured(llm, call_prompt, attempts=2)
            decision = _normalize_raw_decision(raw, query, called) if isinstance(raw, dict) else AgentDecision.model_validate(raw)
        except (ValidationError, ValueError) as exc:
            last_err = exc
            note = f"[SỬA ĐỊNH DẠNG] Lần trả lời trước sai schema ({exc}). Hãy trả về đúng JSON hợp lệ theo schema."
            logger.warning("reason output validation failed (attempt %d/2): %s", attempt + 1, exc)
            continue
        if attempt == 0 and _repeats_form_source_call(decision, state):
            # Gọi lại tool nguồn của đề xuất form với đúng tham số cũ thì graph đi thẳng finalize (route_after_reason) và
            # mất `form_patch` (benchmark 05/12, hero-01: khoảng lọc chỉ nằm trong chữ). Hỏi lại một lần với kết quả đã có.
            repeated = decision
            note = (f"[ĐÃ CÓ KẾT QUẢ] `{decision.tool_name}` với các tham số này đã chạy, kết quả nằm trong <tool_results>; "
                    "gọi lại cho cùng kết quả. Trả lời `action=\"final\"` từ kết quả đó; câu hỏi cần đề xuất (mục 2 của "
                    "`<shelf_local_task>`) thì ghi đề xuất vào `form_patch`.")
            logger.info("reason — lặp lời gọi %s đã có kết quả, hỏi lại một lần", decision.tool_name)
            continue
        return decision
    if repeated is not None:
        return repeated
    raise last_err  # type: ignore[misc]


def _repeats_form_source_call(decision: AgentDecision, state: AgentState) -> bool:
    call = (decision.tool_name, decision.tool_args or {})
    return (decision.action == "tool" and decision.tool_name in FORM_SOURCE_TOOLS
            and any((t.get("tool"), t.get("args") or {}) == call for t in state.get("tool_trace") or []))


def make_reason_node(reason_fn: ReasonFn | None = None):
    """Factory — cho test inject reason_fn giả định (không gọi API thật)."""
    fn = reason_fn or llm_reason

    async def reason_node(state: AgentState) -> dict:
        raw_decision = await fn(state)
        # Lớp guardrail 2: output của reason BẮT BUỘC qua schema — sai là
        # raise tại đây (fail loudly), không sửa khéo cho qua.
        decision = guardrails.validate_output(raw_decision, AgentDecision, source="reason")
        if decision.action == "tool" and decision.tool_name not in TOOL_REGISTRY:
            logger.error("FAILED reason — tool bịa %r ngoài registry", decision.tool_name)
            raise ValueError(
                f"AgentDecision chọn tool không tồn tại: {decision.tool_name!r}. "
                f"Tool hợp lệ: {sorted(TOOL_REGISTRY)}"
            )
        logger.info("reason iter=%d action=%s tool=%s", state.get("iteration_count", 0), decision.action, decision.tool_name)
        return {"last_decision": decision.model_dump(), "stage": "reason"}

    return reason_node
