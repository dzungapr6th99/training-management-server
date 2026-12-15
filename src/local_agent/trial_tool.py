"""Read and explain one recorded Dev trial without guessing a cause."""

import math
import re
from typing import Any

from src.local_agent.eval_summary import FC_LABELS, EvalAnswer, EvalQuestion, _fold, requested_fc, resolve
from src.local_agent.ollama import EvidenceSelector, render_evidence
from src.models.shelf_local import ShelfLocalService

_SCENARIO = re.compile(r"\b(?:[FB][0-9]{2}:)?[ECB][0-9]{1,2}-(?:dev|test)-[0-9]+\b", re.I)
_RUN = re.compile(r"\b[0-9]{8}-[0-9]{6}-(?:screening|extend|final)\b", re.I)
_TRIAL_INTENT = re.compile(r"\b(?:khoang cach|cach vat bao xa|luc dong kep|chi tiet (?:trial|ca|luot))\b")
_SAMPLE = re.compile(r"\b(?:mot|1)\s+(?:ca|luot|trial)\b")


def wants_trial(text: str) -> bool:
    folded = _fold(text)
    return bool(_SCENARIO.search(text) or _RUN.search(text) or _TRIAL_INTENT.search(folded) or _SAMPLE.search(folded))


def _finite(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _pose(value: Any) -> bool:
    return isinstance(value, (tuple, list)) and len(value) == 3 and all(_finite(v) for v in value)


def close_distance_cm(trial: dict[str, Any]) -> float | None:
    """Distance between recorded tip and target positions at the in-shelf close event."""
    detail = (trial.get("fc_detail") or {}).get("FC02") or {}
    close_t = detail.get("close_t")
    telem = trial.get("telemetry") or {}
    times, tips, targets = (telem.get(key) for key in ("t", "tip_pos", "target_pos"))
    if not _finite(close_t) or not all(isinstance(series, list) for series in (times, tips, targets)):
        return None
    if not times or len(times) != len(tips) or len(times) != len(targets):
        return None
    index = min((i for i, t in enumerate(times) if _finite(t)), key=lambda i: abs(times[i] - close_t), default=None)
    if index is None or abs(times[index] - close_t) > 0.05 or not (_pose(tips[index]) and _pose(targets[index])):
        return None
    return math.dist(tips[index], targets[index]) * 100


def answer_trial(
    question: EvalQuestion,
    catalog: list[str],
    latest_dev: str | None,
    service: ShelfLocalService,
    select: EvidenceSelector,
) -> EvalAnswer:
    scenarios = list(dict.fromkeys(s.casefold() for s in _SCENARIO.findall(question.message)))
    runs = list(dict.fromkeys(r.casefold() for r in _RUN.findall(question.message)))
    if len(scenarios) > 1 or len(runs) > 1:
        return EvalAnswer(action="clarify", response="Bạn muốn xem mã cảnh và lượt screening nào? Hãy chọn một trial.")
    if scenarios and "-test-" in scenarios[0]:
        return EvalAnswer(action="unsupported", response="Local Copilot chỉ đọc trial của Noise Check (Dev). Cảnh này thuộc Final Test.")
    text = _RUN.sub("", _SCENARIO.sub("", question.message)).strip()
    answer = resolve(question.model_copy(update={"message": text or "Xem trial"}), catalog, latest_dev)
    if (target := answer.target) is None:
        return answer
    sample = not scenarios and bool(_SAMPLE.search(_fold(question.message)))
    if not scenarios and not sample:
        return EvalAnswer(
            action="clarify", target=target,
            response="Bạn muốn xem trial nào? Gửi mã cảnh (ví dụ E01-dev-7), hoặc hỏi một ca lỗi mẫu.",
        )

    records = service.dev_trial_records(target.version, target.model_id)
    answer.tool_calls.append("shelf_local.dev_trial_records")
    candidates = [(run, row) for run, row in records if not runs or run.casefold() == runs[0]]
    if scenarios:
        candidates = [(run, row) for run, row in candidates if row["scenario"].casefold() == scenarios[0]]
    else:
        focus = requested_fc(question.message)
        candidates = [
            (run, row) for run, row in candidates
            if row.get("success") is False and row.get("stage") != "refused"
            and (not target.suite or row.get("suite") == target.suite)
            and (not focus or (row.get("fc") or {}).get(focus) is True)
        ]
    where = f"{target.model_id} · {target.version}/dev"
    if not candidates:
        subject = scenarios[0].upper().replace("-DEV-", "-dev-") if scenarios else "trial lỗi phù hợp"
        answer.response = f"Không tìm thấy {subject} trong kết quả đã lưu của {where}."
        return answer
    if scenarios and len(candidates) > 1:
        options = ", ".join(sorted({run for run, _ in candidates}))
        answer.action = "clarify"
        answer.response = f"Cảnh này có nhiều bản ghi ở {where}. Hãy chọn lượt screening: {options}."
        return answer

    run_id, trial = min(candidates, key=lambda entry: (entry[1]["scenario"], entry[0]))
    answer.scenario, answer.run_id = trial["scenario"], run_id
    subject = f"Cảnh mẫu mình chọn: {answer.scenario}" if sample else f"Cảnh {answer.scenario}"
    pass_fail = {True: "Đạt", False: "Không đạt"}.get(trial.get("success"), "Chưa có kết luận")
    stages = [
        f"{label}: {'có' if trial[key] else 'không'}"
        for key, label in (
            ("closed_in_shelf", "đóng kẹp trong ô"),
            ("held_target_in_shelf", "giữ đúng vật"),
            ("extracted_target", "rút đúng vật khỏi kệ"),
        )
        if isinstance(trial.get(key), bool)
    ]
    codes = [code for code, hit in (trial.get("fc") or {}).items() if hit is True]
    sections = {"outcome": f"{pass_fail}. Vật đích: {trial.get('target') or 'chưa ghi'}. " + "; ".join(stages)}
    if codes:
        sections["failures"] = "Lỗi ghi nhận: " + ", ".join(f"{code} ({FC_LABELS.get(code, code)})" for code in sorted(codes)) + "."
    distance = close_distance_cm(trial)
    sections["distance"] = (
        f"Lúc đóng kẹp trong ô, khoảng cách giữa vị trí đầu kẹp và vị trí vật là {distance:.1f} cm. "
        "Đây là khoảng cách giữa hai tọa độ, không phải khe hở tới bề mặt."
        if distance is not None else "Chưa có đủ telemetry để tính khoảng cách đầu kẹp tới vật lúc đóng kẹp."
    )
    # A diagnosis needs the recorded outcome and supporting measurements together.
    # Keep focused distance and failure questions available as individual sections.
    diagnosis = "\n".join(sections.values())
    sections = {"diagnosis": diagnosis, **{key: value for key, value in sections.items() if key != "outcome"}}
    body, answer.used_local_model = render_evidence(
        question.message, sections, select, ("diagnosis",),
    )
    if body is None:
        answer.action = "unsupported"
        answer.response = "Mình chưa trả lời được câu này từ dữ liệu trial đã lưu."
        return answer
    answer.response = (
        f"{subject} · {where} · lượt {run_id}.\n\n"
        + body
        + "\n\nTelemetry cho thấy điều đã xảy ra; chưa đủ để kết luận nguyên nhân cơ học."
    )
    return answer
