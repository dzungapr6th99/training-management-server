"""Compare saved Dev evaluations and suggest compatible checkpoints when needed."""

import re
from collections import defaultdict

from src.local_agent.checkpoint_lookup import checkpoint_codes, confirmed_code, exact_aliases
from src.local_agent.eval_summary import (
    FC_LABELS,
    EvalAnswer,
    EvalQuestion,
    _fold,
    mentioned_checkpoints,
    requested_fc,
    resolve,
)
from src.models.shelf_local import ShelfLocalService
from src.services.shelf_local import regression

COMPARISON_SECTION = "comparison"
_COMPARE = re.compile(
    r"\b(?:so sanh|doi chieu|compare|(?:voi|hon) (?:checkpoint|model|mo hinh|ban) (?:cu|cha|goc|truoc)|"
    r"so voi (?:run|checkpoint|model|mo hinh|ban)\b|(?:tot|kem|nhanh|cham) hon (?:ban|model|checkpoint)\b)"
)


def wants_comparison(message: str) -> bool:
    return bool(_COMPARE.search(_fold(message))) or (
        len(checkpoint_codes(message)) == 2 and bool(re.search(r"\bvs\b", _fold(message)))
    )


def comparison_followup(question: EvalQuestion) -> tuple[EvalQuestion, str | None]:
    code = confirmed_code(question.message)
    previous = next((turn["text"] for turn in reversed(question.history) if turn["role"] == "user"), "")
    if code and wants_comparison(previous):
        return question.model_copy(update={"message": previous}), code
    return question, None


def _recorded_suites(result: dict) -> dict:
    return {row["suite"]: row for row in result["suites"] if row["n"]}


def _alternatives(
    service: ShelfLocalService, version: str, threshold: float, allowed: set[str],
    suites: set[str],
) -> list[str]:
    coverage: dict[str, set[str]] = defaultdict(set)
    for run in service.list_runs(version, "dev", None):
        if run.model_id not in allowed or run.threshold != threshold or not run.summary:
            continue
        coverage[run.model_id].update(
            suite for suite, row in run.summary.get("by_suite", {}).items() if suite in suites and row["n"]
        )
    matches = []
    for model_id in sorted(coverage, key=lambda model_id: (-len(coverage[model_id]), model_id)):
        if not coverage[model_id]:
            continue
        result = service.pooled(version, "dev", model_id, threshold)
        shared = sorted(suites.intersection(_recorded_suites(result)))
        if shared and not result.get("illustrative"):
            matches.append(f"{model_id} ({', '.join(shared)})")
        if len(matches) == 3:
            break
    return matches


def _comparison_text(
    message: str, base: dict, candidate: dict, suites: list[str], selected: tuple[str, ...], *, scoped: bool,
) -> list[str]:
    left, right = _recorded_suites(base), _recorded_suites(candidate)
    focus = requested_fc(message)
    sections = set(selected) - {COMPARISON_SECTION}
    show_scores = not focus and (not sections or "scores" in sections)
    show_latency = not focus and (not sections or "inference_latency" in sections)
    parts = []
    if focus:
        for suite in suites:
            first, second = (rows[suite]["fc"].get(focus) for rows in (left, right))
            if not first or not second or not first["measured_n"] or not second["measured_n"]:
                parts.append(f"{suite}: thiếu số đo {focus} ở ít nhất một checkpoint.")
                continue
            a, b = (first["count"], first["measured_n"]), (second["count"], second["measured_n"])
            delta = 100 * (b[0] / b[1] - a[0] / a[1])
            parts.append(f"{suite} · {focus} ({FC_LABELS[focus]}): {a[0]}/{a[1]} → {b[0]}/{b[1]} lượt ({delta:+.1f} điểm %).")
    elif show_scores:
        changes = {row["suite"]: row for row in regression(base, candidate)}
        for suite in suites:
            a, b, change = left[suite], right[suite], changes.get(suite)
            delta = 100 * (b["k"] / b["n"] - a["k"] / a["n"])
            note = " Hai khoảng Wilson 95% còn chồng nhau." if change and change["change"].startswith("slightly") else ""
            parts.append(f"{suite}: đạt {a['k']}/{a['n']} → {b['k']}/{b['n']} lượt ({delta:+.1f} điểm %).{note}")
    if not focus and (not sections or sections.intersection({"failures", "failure_by_suite", "failure_breakdown"})):
        for suite in suites:
            a, b = (rows[suite].get("top_fc") for rows in (left, right))
            if a or b:
                parts.append(f"{suite}: lỗi chính {FC_LABELS.get(a, a or 'chưa ghi nhận')} → "
                             f"{FC_LABELS.get(b, b or 'chưa ghi nhận')}.")
    if show_latency:
        same_scope = not scoped and left.keys() == right.keys()
        a, b = (res.get("metrics") or {} for res in (base, candidate))
        timing = []
        if same_scope and a.get("infer_ms_mean") is not None and b.get("infer_ms_mean") is not None:
            timing.append(f"trung bình {a['infer_ms_mean']:g} → {b['infer_ms_mean']:g} ms")
        if (same_scope and a.get("infer_ms_p95") is not None and b.get("infer_ms_p95") is not None
                and a.get("infer_ms_p95_from") == b.get("infer_ms_p95_from") == "trial_p95"):
            timing.append(f"p95 cao nhất các trial {a['infer_ms_p95']:g} → {b['infer_ms_p95']:g} ms")
        if timing:
            parts.append("Độ trễ suy luận gộp: " + ", ".join(timing) + ".")
        elif "inference_latency" in sections:
            parts.append("Chưa có hai số đo độ trễ suy luận trên cùng phạm vi suite.")
    return parts or ["Chưa có chỉ số tương ứng ở cả hai checkpoint để đối chiếu."]


def answer_comparison(
    question: EvalQuestion, catalog: list[str], latest: str | None, service: ShelfLocalService,
    selected: tuple[str, ...], *, confirmed_base: str | None = None,
) -> EvalAnswer:
    ids = mentioned_checkpoints(question.message, catalog)
    if len(ids) > 2:
        return EvalAnswer(action="clarify", response="Bạn muốn so sánh hai checkpoint nào? Hãy chọn đúng hai ID.")
    subject = ids[:1]
    base_id = ids[1] if len(ids) == 2 else None
    if len(ids) == 1:
        tail = re.split(r"\b(?:so voi|vs|voi)\b", _fold(question.message), maxsplit=1)
        if len(tail) == 2 and mentioned_checkpoints(tail[1], catalog):
            subject, base_id = [], ids[0]
    answer = resolve(question, catalog, latest, comparison_ids=tuple(subject))
    if (target := answer.target) is None:
        return answer

    checkpoint = target.model_id
    version, threshold = target.version, question.context.threshold
    explicit_base = confirmed_base or base_id
    base_id = explicit_base or service.parent_of(checkpoint)
    if not explicit_base:
        answer.tool_calls.append("shelf_local.parent_of")
    if base_id:
        aliases = [base_id] if base_id in catalog else exact_aliases(base_id, catalog)
        if len(aliases) > 1:
            answer.action = "clarify"
            answer.response = f"Chọn ID checkpoint đối chiếu đầy đủ: {', '.join(sorted(aliases))}."
            return answer
        if aliases:
            base_id = aliases[0]
        elif explicit_base:
            answer.action = "unknown_model"
            answer.unknown_checkpoint = base_id
            answer.response = f"Không tìm thấy checkpoint đối chiếu {base_id}."
            return answer
        else:
            base_id = None
    if base_id == checkpoint:
        answer.action = "clarify"
        answer.response = "Hãy chọn một checkpoint khác để đối chiếu với checkpoint đang xem."
        return answer

    candidate = service.pooled(version, "dev", checkpoint, threshold)
    answer.tool_calls.append("shelf_local.pooled")
    available = set(_recorded_suites(candidate))
    wanted = {target.suite} if target.suite else available
    scope = f"{version}/dev" + (f" · {target.suite}" if target.suite else "")
    if candidate.get("illustrative") or not available.intersection(wanted):
        answer.response = f"{checkpoint} chưa có kết quả eval thật trên {scope} để so sánh."
        return answer
    if base_id:
        base = service.pooled(version, "dev", base_id, threshold)
        answer.tool_calls.append("shelf_local.pooled")
        present = set(_recorded_suites(base))
        shared = sorted(wanted.intersection(present))
        if shared and not base.get("illustrative"):
            answer.base_model_id = base_id
            lines = _comparison_text(question.message, base, candidate, shared[:5], selected, scoped=bool(target.suite))
            if base.get("scoring_version") != candidate.get("scoring_version"):
                lines.append("Hai checkpoint đang dùng phiên bản luật chấm khác nhau. Chênh lệch chỉ để tham khảo.")
            missing = sorted((wanted | present) - set(shared)) if not target.suite else []
            if missing:
                lines.append("Chỉ một checkpoint có kết quả ở: " + ", ".join(missing) + ".")
            if len(shared) > 5:
                lines.append("Hãy chọn suite để xem thêm các kết quả còn lại.")
            answer.response = f"So sánh {base_id} → {checkpoint} trên {scope}.\n\n" + "\n".join(lines)
            return answer
        if explicit_base:
            answer.base_model_id = base_id
            answer.response = f"{base_id} chưa có kết quả eval thật trên suite tương ứng của {scope}."
            return answer

    choices = _alternatives(service, version, threshold, set(catalog) - {checkpoint, base_id}, wanted)
    answer.tool_calls.append("find_comparable_checkpoints")
    reason = f"Checkpoint cha {base_id} chưa có kết quả phù hợp." if base_id else "Chưa xác định được checkpoint cha."
    answer.action = "clarify" if choices else "read"
    answer.response = (
        f"{reason} Có thể so {checkpoint} với checkpoint cùng task và robot trên {scope}: "
        + "; ".join(choices) + ". Hãy chọn một ID."
        if choices else f"{reason} Không tìm được checkpoint cùng task và robot có kết quả phù hợp trên {scope}."
    )
    return answer
