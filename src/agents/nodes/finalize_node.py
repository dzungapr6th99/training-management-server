"""Node `finalize` / `finalize_with_partial` — sinh câu trả lời cuối qua schema.

Vì sao tồn tại: output cuối là thứ user nhìn thấy — PHẢI qua lớp guardrail
(viền FinalAnswer + check_output_text chống leak system prompt / API key).
Node partial là escape hatch: trả lời với dữ kiện có được + cảnh báo rõ
ràng là thiếu, thay vì treo hay bịa.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable

from pydantic import ValidationError

from src.agents.guardrails import guardrails
from src.agents.prompts import fill_placeholders, load_prompt_with_safeguards
from src.agents.state import AgentState
from src.models.schemas import FinalAnswer
from src.services.llm import ainvoke_structured, get_llm, with_structured

logger = logging.getLogger("ai20k.finalize")

GenerateFn = Callable[..., Awaitable[FinalAnswer]]


async def llm_generate(state: AgentState, partial: bool = False) -> FinalAnswer:
    """Default generate_fn — model mạnh (generate tier) vì đây là đầu ra chính."""
    llm = with_structured(get_llm("generate"), FinalAnswer)
    trace = "\n".join(f"- {t['tool']}({t['args']}) -> {t['output']}" for t in state.get("tool_trace", []))
    decision = state.get("last_decision") or {}
    reason_answer = decision.get("final_answer") or "(không có)"
    partial_note = (
        "\nLƯU Ý: hết vòng lặp tối đa mà chưa đủ dữ kiện — trả lời phần có được và ghi rõ phần thiếu."
        if partial else ""
    )
    prompt = fill_placeholders(load_prompt_with_safeguards("finalize_prompt.md"), {
        "query": str(state.get("query", "")),
        "tool_trace": trace or "(không có tool nào được gọi)",
        "reason_answer": str(reason_answer),
        "partial_note": partial_note,
    })
    last_err: Exception | None = None
    for attempt in range(2):
        call_prompt = (
            prompt
            if attempt == 0
            else f"{prompt}\n\n[SỬA ĐỊNH DẠNG] Lần trả lời trước sai schema ({last_err}). Hãy trả về đúng JSON hợp lệ theo schema FinalAnswer (confidence từ 0 đến 1)."
        )
        try:
            raw = await ainvoke_structured(llm, call_prompt, attempts=2)
            return FinalAnswer.model_validate(raw)
        except (ValidationError, ValueError) as exc:
            last_err = exc
            logger.warning("finalize output validation failed (attempt %d/2): %s", attempt + 1, exc)
    # Model nhỏ đôi khi trả rỗng mọi lần ở chế độ ép schema (cùng prompt, vài lượt liền); gọi thường cùng prompt
    # thì thường có chữ. Câu trả lời vẫn qua `validate_output` + `check_output_text` ở node như mọi đường khác.
    logger.warning("finalize — structured output hỏng sau các lần thử, gọi lại không ép schema")
    text = _content_text(await get_llm("generate").ainvoke(prompt))
    if not text:
        raise last_err  # type: ignore[misc]
    try:
        return FinalAnswer.model_validate_json(text.removeprefix("```json").strip("`\n "))
    except ValueError:
        return FinalAnswer(answer=text, confidence=0.5,
                           used_tools=[t["tool"] for t in state.get("tool_trace") or []])


def _content_text(message) -> str:
    content = getattr(message, "content", message)
    if isinstance(content, list):  # một số provider trả danh sách phần nội dung
        content = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return str(content or "").strip()


ILLUSTRATIVE_NOTICE = "Đây là số minh hoạ, không phải kết quả model thật."


def _label_illustrative(answer: str, state: AgentState) -> str:
    """Tool trả `illustrative: true` (số minh hoạ) thì câu trả lời PHẢI nói rõ, kể cả khi model quên câu mở đầu đó."""
    shown = any('"illustrative": true' in str(t.get("output", "")) for t in state.get("tool_trace") or [])
    lowered = answer.lower()
    if not shown or "minh hoạ" in lowered or "minh họa" in lowered:
        return answer
    return f"{ILLUSTRATIVE_NOTICE} {answer}"


MISSING_DATASET_NOTICE = ("Chưa biết dataset của checkpoint này: bạn chọn dataset shelf_local_* trên form Huấn luyện "
                          "trước khi train.")


def _note_missing_dataset(answer: str, state: AgentState) -> str:
    """Đề xuất train lại (form có khoảng lọc / checkpoint cha) mà tool báo chưa biết dataset và form không có dataset:
    câu trả lời PHẢI nói, để user không bấm duyệt một form thiếu dataset (model hay bỏ qua `dataset_note`)."""
    patch = (state.get("last_decision") or {}).get("form_patch") or {}
    proposes_train = bool(patch.get("filter_ranges") or patch.get("init_model_id"))
    unknown = any('"dataset_note"' in str(t.get("output", "")) for t in state.get("tool_trace") or [])
    if not (proposes_train and unknown) or patch.get("dataset_id") or "chưa biết dataset" in answer.lower():
        return answer
    return f"{answer} {MISSING_DATASET_NOTICE}"


def _state_ranges(answer: str, state: AgentState) -> str:
    """Đề xuất khoảng lọc (`form_patch.filter_ranges`) mà câu trả lời không ghi số thì nối một câu nêu đúng các khoảng đó:
    user đọc được đề xuất cụ thể mà không phải mở thẻ, và số lấy từ form (tức từ `suggested_ranges` của tool), không
    nhờ model chép lại (benchmark 05/12, hero-02: câu chỉ nói "nới spatial" mà không có khoảng)."""
    ranges = ((state.get("last_decision") or {}).get("form_patch") or {}).get("filter_ranges") or {}
    parts = []
    # `form_patch` do model viết: khoảng không phải hai số (null, "40%"...) thì bỏ qua, không làm hỏng cả lượt trả lời.
    for group, bounds in (ranges.items() if isinstance(ranges, dict) else ()):
        if isinstance(bounds, (list, tuple)) and len(bounds) == 2:
            try:
                lo, hi = (f"{float(b):g}" for b in bounds)
            except (TypeError, ValueError):
                continue
            parts.append((group, lo, hi))
    text = answer.replace("–", "-").replace(" - ", "-")
    if not parts or all(f"{lo}-{hi}" in text for _, lo, hi in parts):
        return answer
    return f"{answer} Khoảng lọc đề xuất: {', '.join(f'{g} {lo}–{hi}' for g, lo, hi in parts)}."


def _make_finalize(generate_fn: GenerateFn | None, partial: bool):
    fn = generate_fn or llm_generate

    async def finalize_node(state: AgentState) -> dict:
        # Nhánh từ chối do guardrail input — không gọi LLM, trả lời canned tường minh.
        if state.get("refusal_reason"):
            refusal = FinalAnswer(
                answer=(
                    "Tôi không thể xử lý yêu cầu này: "
                    f"{state['refusal_reason']}"
                ),
                confidence=1.0,
                used_tools=[],
            )
            return {"response": refusal.answer, "stage": "refusal"}

        decision = state.get("last_decision") or {}
        direct = (decision.get("final_answer") or "").strip()
        special = any(str(t.get("output", "")).startswith(("TOOL_ERROR", "BLOCKED_BY_HUMAN"))
                      for t in state.get("tool_trace") or [])
        if not partial and not special and decision.get("action") == "final" and direct:
            # Bước suy luận đã viết câu trả lời cuối: chưa cần tool (chào hỏi, hỏi lại cho rõ, từ chối) hoặc viết SAU khi
            # đã thấy kết quả tool (số trong đó lấy từ tool, bước kiểm của reason đối chiếu). Bỏ một lần gọi LLM viết lại,
            # vẫn qua lớp kiểm output. Vẫn gọi LLM khi chưa có câu trả lời (lối tắt `enough_data`: quyết định cuối là gọi
            # tool), khi hết vòng, hoặc khi tool lỗi / bị người dùng từ chối (luật riêng của finalize_prompt).
            guardrails.check_output_text(direct)
            answer = _note_missing_dataset(_state_ranges(_label_illustrative(direct, state), state), state)
            return {"response": answer, "stage": "finalize"}

        raw = await fn(state, partial=partial)
        final = guardrails.validate_output(raw, FinalAnswer, source="finalize")
        guardrails.check_output_text(final.answer)  # leak system prompt/key -> raise

        if partial:
            warning = (
                "\n\n[Trả lời một phần] Agent đã hết số vòng tối đa "
                f"({state.get('max_iterations', 8)}) mà chưa đủ dữ kiện — "
                "câu trả lời dựa trên dữ kiện thu thập được đến thời điểm này."
            )
            answer = final.answer + warning
        else:
            answer = final.answer
        answer = _note_missing_dataset(_state_ranges(_label_illustrative(answer, state), state), state)

        logger.info("finalize (partial=%s) confidence=%.2f", partial, final.confidence)
        return {"response": answer, "stage": "partial" if partial else "finalize"}

    return finalize_node
