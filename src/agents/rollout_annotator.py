"""Agent gắn nhãn rollout thất bại cho màn Cải thiện (ADR-017).

Dùng `get_llm("classify")` với prompt ngoài `prompts/rollout_annotator.md`. Khi chưa có `OPENAI_API_KEY`
hoặc LLM lỗi, trả nguyên kết quả theo luật (`mode="rule"`), giữ mock-first.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from src.agents.prompts import load_prompt
from src.services.llm import get_llm, llm_configured
from src.services.shelf_eval import FAILURE_TYPES

log = logging.getLogger(__name__)


def annotate_with_agent(record: dict[str, Any], rule_annotation: dict[str, Any]) -> dict[str, Any]:
    """Làm giàu `rule_annotation` bằng LLM nếu đã cấu hình provider; lỗi hoặc thiếu key → giữ nguyên bản luật."""
    if not llm_configured():
        return rule_annotation
    try:
        sys_prompt = load_prompt("rollout_annotator.md")
        payload = {
            "scenario": rule_annotation.get("scenario"),
            "suite": rule_annotation.get("suite"),
            "target": rule_annotation.get("target"),
            "stage": record.get("stage"),
            "reason": record.get("reason"),
            "dragged": record.get("dragged"),
            "wrong_item": record.get("wrong_item"),
            "dropped": record.get("dropped"),
            "max_neighbor_shift_cm": record.get("max_neighbor_shift_cm"),
            "events": rule_annotation.get("events", []),
            "phases": rule_annotation.get("phases", []),
            "rule_guess": rule_annotation.get("failure_type"),
        }
        llm = get_llm("classify")
        resp = llm.invoke([SystemMessage(content=sys_prompt), HumanMessage(content=json.dumps(payload, ensure_ascii=False))])
        raw = str(resp.content).strip()
        if raw.startswith("```"):
            raw = raw.strip("`").lstrip("json").strip()
        parsed = json.loads(raw)
        ftype = parsed.get("failure_type")
        expl = (parsed.get("explanation") or "").strip()
        if ftype in FAILURE_TYPES and expl:
            return {**rule_annotation, "failure_type": ftype, "explanation": expl, "mode": "llm"}
    except Exception as exc:
        log.warning("rollout_annotator fallback to rule: %s", exc)
    return rule_annotation
