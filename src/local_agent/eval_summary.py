"""Resolve one evaluation query and build a grounded answer."""

import re
import unicodedata
from typing import Literal

from pydantic import BaseModel, Field

from src.local_agent.checkpoint_lookup import checkpoint_codes, checkpoint_steps, exact_aliases

FC_LABELS = {
    "FC01": "lấy nhầm vật",
    "FC02": "hụt gắp",
    "FC03": "không rút được vật ra khỏi kệ",
    "FC04": "va kệ",
    "FC05": "làm rơi vật",
    "FC06": "làm xê dịch vật bên cạnh",
    "FC07": "vật không vào thùng",
    "FC08": "quá thời gian",
}


class EvalPageContext(BaseModel):
    model_id: str | None = Field(default=None, max_length=200)
    version: str | None = Field(default=None, pattern=r"^v[0-9]+$")
    split: Literal["dev", "test"] = "dev"
    suite: str | None = Field(default=None, pattern=r"^[ECFB][0-9]{1,2}$")
    threshold: float = Field(default=0.8, gt=0, lt=1)


class EvalQuestion(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    context: EvalPageContext = Field(default_factory=EvalPageContext)
    infer_intent: bool = False
    train_advice: bool = False
    history: list[dict[str, str]] = Field(default_factory=list, max_length=6)


class EvalTarget(BaseModel):
    model_id: str
    version: str
    split: Literal["dev"] = "dev"
    suite: str | None = None


class EvalAnswer(BaseModel):
    action: Literal["read", "clarify", "unknown_model", "unsupported", "unavailable"]
    response: str
    target: EvalTarget | None = None
    base_model_id: str | None = None
    tool_calls: list[str] = Field(default_factory=list)
    used_local_model: bool = False
    scenario: str | None = None
    run_id: str | None = None
    job_id: int | None = None
    unknown_checkpoint: str | None = None
    checkpoint_candidates: list[str] = Field(default_factory=list)
    history_messages_available: int = 0
    form_patch: dict = Field(default_factory=dict)
    pending_action: dict | None = None
    context_selection: dict = Field(default_factory=dict)


def _fold(text: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", text.lower().replace("đ", "d"))
        if not unicodedata.combining(c)
    )


def _unique(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))


def _suite(value: str) -> str:
    prefix, number = value[0].upper(), int(value[1:])
    return f"{prefix}{number:02}" if prefix != "C" else f"C{number}"


def requested_versions(text: str) -> list[str]:
    folded = _fold(text)
    version_text = re.sub(r"\b(?:dung|khong)\s+(?:lay|dung|doc|xem)\s+(?:bo\s+)?v[0-9]+\b", "", folded)
    return _unique(re.findall(r"\bv[0-9]+\b", version_text))


def mentioned_checkpoints(text: str, catalog: list[str]) -> list[str]:
    return _unique(checkpoint_codes(text) + [
        model for model in catalog
        if re.search(rf"(?<![\w/-]){re.escape(model)}(?![\w/-])", text)
    ])


def resolve(
    question: EvalQuestion, catalog: list[str], latest_dev: str | None, *,
    comparison_ids: tuple[str, ...] | None = None,
) -> EvalAnswer:
    text = question.message
    folded = _fold(text)
    ctx = question.context
    versions = requested_versions(text)
    suites = _unique([_suite(s) for s in re.findall(r"\b[ECFB][0-9]{1,2}\b", text, re.I)])
    explicit = list(comparison_ids) if comparison_ids is not None else mentioned_checkpoints(text, catalog)
    if re.search(r"\b(?:final[ -]?test|v\d+/test|split\s+test|kiem tra cuoi)\b", folded) or (
        ctx.split == "test" and not re.search(r"\bdev\b", folded)
    ):
        return EvalAnswer(action="unsupported", response="Mục này đọc Noise Check (Dev). Để xem kết quả test, mở Final Test.")
    comparison = comparison_ids is None and re.search(r"\b(?:so sanh|compare)\b", folded)
    training = re.search(r"\b(?:train lai|huan luyen|chay (?:them|lai|eval|screening))\b", folded)
    if len(explicit) > 1 or len(versions) > 1 or len(suites) > 1 or comparison or (
        comparison_ids is None and training and not question.train_advice
    ):
        return EvalAnswer(action="unsupported", response="Mục này chỉ đọc kết quả của một checkpoint và một bộ dev. Hãy chọn kết quả cần xem.")

    if explicit:
        model = explicit[0]
        aliases = exact_aliases(model, catalog) if model not in catalog else []
        if len(aliases) > 1:
            return EvalAnswer(action="clarify", response=f"Mã {model} có nhiều checkpoint khớp. Chọn: {', '.join(sorted(aliases))}.")
        if len(aliases) == 1:
            model = aliases[0]
    else:
        steps = checkpoint_steps(text) if comparison_ids is None else []
        if len(steps) > 1:
            return EvalAnswer(action="clarify", response="Bạn muốn xem checkpoint nào? Hãy chọn một ID đầy đủ.")
        if steps:
            matches = exact_aliases(steps[0], catalog)
            if not matches:
                return EvalAnswer(
                    action="unknown_model", unknown_checkpoint=steps[0],
                    response=f"Không tìm thấy bước checkpoint {steps[0]}. Hãy kiểm tra ID hoặc chọn một checkpoint.",
                )
            if len(matches) > 1 and ctx.model_id not in matches:
                return EvalAnswer(action="clarify", response=f"Bước {steps[0]} thuộc run nào? Chọn: {', '.join(sorted(matches))}.")
            model = ctx.model_id if ctx.model_id in matches else matches[0]
        else:
            model = ctx.model_id
    if not model:
        return EvalAnswer(action="clarify", response="Bạn muốn xem checkpoint nào? Hãy chọn trên trang hoặc nhập ID đầy đủ.")
    if model not in catalog:
        return EvalAnswer(
            action="unknown_model", unknown_checkpoint=model if explicit else None,
            response=f"Không tìm thấy checkpoint {model}. Hãy kiểm tra hoặc chọn ID khác.",
        )
    version = versions[0] if versions else ctx.version or latest_dev
    if not version:
        return EvalAnswer(action="clarify", response="Chưa tìm thấy kịch bản dev. Bạn muốn xem phiên bản nào?")
    # A suite selection belongs to its current checkpoint and version.
    suite = suites[0] if suites else ctx.suite if (model, version) == (ctx.model_id, ctx.version) else None
    default_note = f"Dùng bộ dev mới nhất {version}. " if not versions and not ctx.version else ""
    return EvalAnswer(
        action="read", response=default_note,
        target=EvalTarget(model_id=model, version=version, suite=suite),
    )


def requested_fc(text: str) -> str | None:
    folded = _fold(text)
    codes = {code.upper() for code in re.findall(r"\bfc0[1-8]\b", folded)}
    if not codes:
        codes = {code for code, label in FC_LABELS.items() if _fold(label) in folded}
        aliases = {"lay nham": "FC01", "gap hut": "FC02", "khong rut duoc": "FC03", "va cham ke": "FC04"}
        codes.update(code for phrase, code in aliases.items() if phrase in folded)
    return next(iter(codes)) if len(codes) == 1 else None
