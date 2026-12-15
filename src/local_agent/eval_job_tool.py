"""Read status and recorded trials for exactly one Dev screening job."""

import re
from collections import Counter, defaultdict

from src.local_agent.eval_summary import FC_LABELS, EvalAnswer, EvalTarget, _fold, requested_fc
from src.local_agent.train_job_tool import _ERRORS, _STATE
from src.models.training import StudioUnavailableError


def _is_eval(job):
    return job.type == "shelflocal" and job.params.get("kind") in {"screening", "extend", "final"}


def answer_eval_job(ids, message, reader, service, logs, *, explicitly_eval=False):
    answer = EvalAnswer(action="read", response="")
    if len(ids) > 1:
        return EvalAnswer(action="clarify", response="Bạn muốn xem job eval nào? Hãy gửi một ID.")
    if not ids:
        if not explicitly_eval:
            return None
        jobs = [job for job in reader.list_jobs() if _is_eval(job)]
        answer.tool_calls.append("studio_reader.list_jobs")
        if len(jobs) != 1:
            answer.action = "clarify"
            options = ", ".join(f"#{job.id}" for job in jobs[:3])
            answer.response = f"Bạn muốn xem job eval nào? Các job gần đây gồm {options}." if jobs else "Chưa tìm thấy job eval phù hợp."
            return answer
        ids = [jobs[0].id]
    job = reader.get_job(ids[0])
    if job is not None and job.type == "train":
        return None
    answer.tool_calls.append("studio_reader.get_job")
    answer.job_id = ids[0]
    if job is None or not _is_eval(job):
        answer.action = "clarify"
        answer.response = f"Không tìm thấy job screening Dev #{ids[0]}. Hãy kiểm tra ID."
        return answer
    answer.response = f"Job eval #{job.id} {_STATE.get(job.status, 'chưa rõ trạng thái')}."
    params = job.params
    version, model, run_id = (params.get(key) for key in ("version", "model_id", "run_id"))
    if params.get("split") != "dev":
        answer.action = "unsupported"
        answer.response += " Tính năng theo dõi hiện hỗ trợ screening Dev. Mở Final Test để xem job này."
        return answer
    if not model or not run_id or not isinstance(version, str) or not re.fullmatch(r"v\d+", version):
        answer.response += " Chưa xác nhận được checkpoint, bộ Dev và lượt chạy của job."
        return answer
    answer.run_id = run_id
    answer.response += f" Checkpoint {model} · {version}/dev."
    if job.status == "queued":
        return answer
    if job.status == "failed" and logs:
        answer.tool_calls.append("job_log_reader.tail_log")
        try:
            tail = "\n".join(logs.tail_log(job.id, 150).lines).lower()
            error = next((label for pattern, label in _ERRORS if re.search(pattern, tail)), None)
            answer.response += f" {error}." if error else " Chưa xác định được nguyên nhân từ đoạn log gần nhất."
        except (OSError, StudioUnavailableError):
            answer.response += " Chưa đọc được log lỗi."
        if job.exit_code is not None:
            answer.response += f" Mã thoát {job.exit_code}."
    if service is None:
        answer.response += " Chưa đọc được bản ghi trial."
        return answer
    records = service.dev_trial_records(version, model)
    answer.tool_calls.append("shelf_local.dev_trial_records")
    rows = [row for rid, row in records if rid == run_id and row.get("stage") != "refused"]
    answer.target = EvalTarget(model_id=model, version=version)
    if not rows:
        answer.response += " Chưa có trial ghi nhận cho riêng lượt chạy này."
        return answer
    planned = sum(
        count for key in ("suites", "out_suites")
        for count in (params.get(key) or {}).values()
        if type(count) is int and count > 0
    )
    answer.response += f" Đã ghi {len(rows)}" + (f"/{planned}" if planned else "") + " trial"
    answer.response += " trong kế hoạch tối đa." if planned else "."
    if job.status != "succeeded":
        answer.response += " Kết quả hiện có là một phần của lượt chạy."
    by_suite = defaultdict(list)
    for row in rows:
        if row.get("suite"):
            by_suite[row["suite"]].append(row)
    focus = requested_fc(message)
    parts = []
    for suite, trials in sorted(by_suite.items())[:8]:
        if focus:
            measured = [t for t in trials if type((t.get("fc") or {}).get(focus)) is bool]
            count = sum(t["fc"][focus] for t in measured)
            value = f"{count}/{len(measured)} lượt" if measured else "chưa đo"
            parts.append(f"{suite} · {focus} ({FC_LABELS[focus]}) {value}.")
            continue
        scored = [t for t in trials if type(t.get("success")) is bool and t.get("tote") != "not run"]
        id_rows = [t for t in scored if t.get("part") == "id"]
        ood = [t for t in scored if t.get("part") == "out"]
        unclassified = [t for t in scored if t.get("part") not in {"id", "out"}]
        for group, label in ((id_rows, "trong khoảng train"), (unclassified, "chưa có nhãn ID/OOD")):
            if not group:
                continue
            k = sum(t["success"] for t in group)
            text = f"{suite} {label} đạt {k}/{len(group)} ({k / len(group):.0%})."
            failures = Counter(code for t in group for code, value in (t.get("fc") or {}).items()
                               if value is True and code in FC_LABELS)
            if failures:
                code, count = failures.most_common(1)[0]
                text += f" Ghi nhận nhiều nhất {code} ({FC_LABELS[code]}) ở {count} lượt."
            parts.append(text)
        if ood:
            parts.append(f"{suite} OOD đạt {sum(t['success'] for t in ood)}/{len(ood)} lượt.")
        if not scored:
            parts.append(f"{suite} có {len(trials)} trial, chưa có số đo thành công hoàn chỉnh.")
    answer.response += "\n\n" + "\n".join(parts)
    answer.response += "\nSố liệu của riêng job này, theo các trial đã ghi."
    return answer


def mentions_eval(message):
    text = _fold(message)
    return bool(re.search(r"\b(?:eval|evaluation|screening|danh gia|noise check)\b", text)) and not re.search(
        r"\b(?:train|huan luyen)\b", text,
    )
