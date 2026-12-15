"""Read the same pooled evidence as the Noise Check page."""

import re

from src.local_agent.eval_summary import FC_LABELS, EvalAnswer, EvalQuestion, _fold, requested_fc, resolve
from src.local_agent.ollama import EvidenceSelector, render_evidence
from src.models.shelf_local import Progress, ShelfLocalResult, ShelfLocalService

EVAL_SECTIONS = {
    "scores": "Success rate, passed and failed trials, and evaluation threshold by suite",
    "failures": "Most frequent failure or number of occurrences of the requested failure",
    "progress": "Where attempts dropped off across closing, holding, extracting and placing",
    "failure_by_suite": "Distribution of the requested failure across suites",
    "failure_breakdown": "Counts for all measured failure codes",
    "inference_latency": "Độ trễ của một lần mô hình dự đoán, gồm trung bình và p95 theo ms",
    "trial_timing": "Thời gian để xong cả một lượt thử từ đầu đến cuối, trung vị theo giây",
}
_TIMING_KEYS = ("inference_latency", "trial_timing")

STATES = {
    "strong": "đạt", "weak": "không đạt", "needs_more": "cảnh báo (đạt, khoảng Wilson chạm ngưỡng)",
    "incomplete": "chưa đủ lượt", "unsupported": "chưa kết luận",
}
PROGRESS_LABELS = {
    "closed_in_shelf": "đóng kẹp", "held_target_in_shelf": "giữ đúng vật",
    "extracted_target": "rút đúng vật khỏi kệ", "target_in_tote": "đưa đúng vật vào thùng",
}


def _asks_for_count_only(text: str) -> bool:
    text = _fold(text)
    return bool(re.search(r"\b(?:bao nhieu|may (?:lan|luot|trial)|so (?:lan|luot|ca))\b", text)) and not re.search(
        r"\b(?:vi sao|tai sao|giai thich|o dau|the nao|buoc nao|khau nao|suite nao|so sanh)\b", text,
    )


def _progress_text(progress: Progress | None) -> str:
    steps = [s for s in progress.steps if s.n > 0 and s.key in PROGRESS_LABELS] if progress else []
    if not steps:
        return ""
    text = ", ".join(f"{PROGRESS_LABELS[s.key]} {s.k}/{s.n}" for s in steps)
    # Compare only stages measured for the full set of trials.
    drops = [
        (a.k - b.k, a, b) for a, b in zip(steps, steps[1:])
        if a.n == b.n == progress.n and a.k > b.k
    ]
    if drops:
        count, before, after = max(drops, key=lambda row: row[0])
        text += f". Bước rớt nhiều nhất: {PROGRESS_LABELS[before.key]} → {PROGRESS_LABELS[after.key]} (giảm {count} lượt)."
        others = [f"{PROGRESS_LABELS[a.key]} → {PROGRESS_LABELS[b.key]}: giảm {n} lượt" for n, a, b in drops if a != before]
        if others:
            text += f" Các mốc còn giảm: {'; '.join(others)}."
    return text


def _timing_sections(result: ShelfLocalResult, suite: str | None) -> dict[str, str]:
    unavailable = (
        f"Kết quả hiện tại chưa có số liệu thời gian riêng cho {suite}."
        if suite else "Kết quả hiện tại chưa ghi số liệu này."
    )
    sections = dict.fromkeys(_TIMING_KEYS, unavailable)
    # The service exposes pooled timing only. Do not attribute it to an individual suite.
    if suite:
        return sections
    if metrics := result.metrics:
        latency = []
        if metrics.infer_ms_mean is not None:
            latency.append(f"trung bình {metrics.infer_ms_mean:g} ms")
        if metrics.infer_ms_p95 is not None:
            source = {
                "trial_p95": "p95 lớn nhất trong các trial",
                "trial_mean": "ước tính từ thời gian suy luận trung bình của từng trial",
            }.get(metrics.infer_ms_p95_from, "chưa rõ cách tính từ bản ghi")
            latency.append(f"p95 {metrics.infer_ms_p95:g} ms ({source})")
        if latency:
            sections["inference_latency"] = "Thời gian suy luận " + ", ".join(latency) + "."
    if timing := result.timing:
        medians = [
            f"{label} {value:g} giây"
            for label, value in (
                ("thời gian thực", timing.wall_s_median),
                ("thời gian mô phỏng", timing.sim_s_median),
                ("tổng thời gian suy luận", timing.infer_s_median),
            )
            if value is not None
        ]
        if medians:
            sections["trial_timing"] = "Trung vị mỗi trial gồm " + ", ".join(medians) + "."
    return sections


def answer_eval(
    question: EvalQuestion,
    catalog: list[str],
    latest_dev: str | None,
    service: ShelfLocalService,
    select: EvidenceSelector,
    *,
    planned_sections: tuple[str, ...] = (),
) -> EvalAnswer:
    answer = resolve(question, catalog, latest_dev)
    answer.used_local_model = bool(planned_sections)
    target = answer.target
    if target is None:
        return answer

    threshold = question.context.threshold
    result = service.results(target.version, target.split, target.model_id, threshold)
    answer.tool_calls.append("shelf_local.results")
    scored = [row for row in result.suites if row.n > 0]
    rows = [row for row in scored if not target.suite or row.suite == target.suite]
    intro = f"{answer.response}Checkpoint {target.model_id} · {target.version}/{target.split}."
    if not rows:
        missing = (
            f"{target.suite} chưa có trial screening trong bộ kết quả này."
            if target.suite else "Chưa có lượt screening trên kịch bản này."
        )
        answer.response = f"{intro} {missing}"
        return answer

    scores = " ".join(
        f"{row.suite} đạt {row.k}/{row.n} ({row.k / row.n:.0%}), {STATES[row.state]}"
        + (f", dưới ngưỡng {threshold:.0%}." if row.k / row.n < threshold else ".")
        for row in rows
    )
    scope = f" Kết luận chỉ dựa trên suite đã chạy: {', '.join(row.suite for row in rows)}."
    sections = {"scores": scores + scope}
    wording = _fold(question.message)
    if planned_sections in ((), ("scores",)) and re.search(
        r"\b(?:diem so|success rate|t[yi] le (?:dat|thanh cong))\b", wording,
    ) and not re.search(
        r"\b(?:loi|sai|rot|vi sao|tai sao|giai thich|khau|buoc|hut gap|gap hut|fc0[1-8])\b", wording,
    ):
        answer.response = f"{intro} {sections['scores']}"
        return answer
    focus = requested_fc(question.message)
    counts = rows[0].fc if target.suite else result.fc_total
    count_only = _asks_for_count_only(question.message)
    if count_only and not focus and planned_sections in ((), ("scores",)):
        failures = bool(re.search(r"\b(?:that bai|khong dat|fail(?:ed)?)\b", wording))
        successes = bool(re.search(r"\b(?:thanh cong|dat|pass)\b", wording.replace("khong dat", "")))
        if failures or successes:
            labels = []
            for row in rows:
                parts = []
                if successes:
                    parts.append(f"đạt {row.k}/{row.n} lượt")
                if failures:
                    parts.append(f"thất bại {row.n - row.k}/{row.n} lượt")
                labels.append(f"{row.suite} {' và '.join(parts)}.")
            answer.response = f"{intro} {' '.join(labels)}{scope}"
            return answer
    if focus:
        entry = counts.get(focus)
        value = f"{entry.count} lượt" if entry and entry.measured_n else "chưa có số liệu đo"
        sections["failures"] = f"{focus} ({FC_LABELS[focus]}): {value}."
        if count_only and planned_sections in ((), ("failures",)):
            suite_note = f" · {target.suite}" if target.suite else ""
            scope = f"{target.model_id} · {target.version}/{target.split}{suite_note}"
            answer.response = f"{focus} ({FC_LABELS[focus]}): {value}. ({scope})"
            return answer
        if not target.suite:
            distribution = [
                f"{row.suite}: {stat.count}/{stat.measured_n} lượt có ghi nhận {focus}"
                for row in rows if (stat := row.fc.get(focus)) and stat.measured_n
            ]
            if distribution:
                sections["failure_by_suite"] = "; ".join(distribution) + "."
    else:
        observed = [(code, stat.count) for code, stat in counts.items() if stat.measured_n and stat.count > 0]
        if observed:
            code, count = max(observed, key=lambda entry: entry[1])
            sections["failures"] = f"Lỗi thường gặp nhất: {code} ({FC_LABELS.get(code, code)}), {count} lượt."
    progress = _progress_text(rows[0].progress if target.suite else result.progress)
    if progress:
        sections["progress"] = progress
    if not focus:
        breakdown = [
            f"{code} ({FC_LABELS.get(code, code)}): {stat.count}/{stat.measured_n}"
            for code, stat in sorted(counts.items()) if stat.measured_n
        ]
        if breakdown:
            sections["failure_breakdown"] = "Lỗi theo nhóm: " + "; ".join(breakdown) + "."
    if planned_sections:
        sections.update(_timing_sections(result, target.suite))
        selected = [sections[key] for key in planned_sections if key in sections]
        body = "\n\n".join(dict.fromkeys(selected))
        if not body:
            # Give Qwen one chance to find equivalent evidence in the same result.
            # Timing entries are omitted here when they were not requested.
            evidence = {key: value for key, value in sections.items() if key not in _TIMING_KEYS}
            body, _ = render_evidence(question.message, evidence, select, ())
    else:
        body, answer.used_local_model = render_evidence(
            question.message, sections, select,
            () if question.infer_intent else ("scores", "failures", "progress", "failure_by_suite"),
        )
    if body is None:
        answer.action = "unsupported" if answer.used_local_model else "clarify"
        answer.response = (
            "Mình chưa trả lời được câu này từ kết quả eval đang có."
            if answer.used_local_model else "Bạn muốn xem điểm screening, lỗi thường gặp hay bước rớt của checkpoint này?"
        )
        return answer
    answer.response = f"{intro}\n\n{body}"
    return answer
