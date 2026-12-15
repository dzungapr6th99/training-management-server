"""Find active jobs and the most recently completed Dev evaluation."""

import re

from src.local_agent.eval_job_tool import _is_eval, answer_eval_job, mentions_eval
from src.local_agent.eval_summary import EvalAnswer, _fold
from src.local_agent.history import recent_history
from src.local_agent.train_job_tool import _JOB_ID, _PAGE_JOB, _STATE, answer_train_job, job_query

_OPEN = re.compile(r"\b(?:mo|sang|chuyen sang|di toi|den)\b")
_LIST = re.compile(r"\b(?:liet ke|danh sach|job nao|cac job|job dang chay|dang chay gi|co gi dang chay)\b")
_RESULT = re.compile(r"\b(?:xem|doc|ket qua|loi)\b")


def _label(job):
    params = job.params
    kind = "eval" if _is_eval(job) else "train" if job.type == "train" else job.type or "khác"
    name = params.get("model_id") or params.get("run") or job.name or "chưa rõ run"
    task = params.get("task_id")
    return (f"Job #{job.id} {kind} {_STATE.get(job.status, job.status or 'chưa rõ')}"
            f" · {name}" + (f" · tác vụ {task}" if task else "") + ".")


def discover_jobs(request, settings, reader, service, logs):
    message = request.raw_input or request.message
    text = _fold(message)
    page = _PAGE_JOB.search(request.message.split("\n\n", 1)[0]) if request.raw_input else None
    explicit_ids = list(dict.fromkeys(int(value) for value in _JOB_ID.findall(text)))
    query = job_query(request)
    navigate = bool(_OPEN.search(text))
    if re.fullmatch(r"(?:ukm|um|oke|ok|co|duoc|sang|xem ket qua|mo trang|chuyen sang)[.! ]*", text):
        history = recent_history(request.message) if request.raw_input else []
        last = next((turn["text"] for turn in reversed(history) if turn["role"] == "assistant"), "")
        # The offer is placed first so it survives the bounded chat history.
        offer = re.search(r"(Mở trang job|Xem kết quả job) #([1-9]\d*)", last)
        if offer:
            explicit_ids = [int(offer[2])]
            navigate = offer[1] == "Mở trang job" or text in {"sang", "mo trang", "chuyen sang"}
    if explicit_ids and navigate:
        if len(explicit_ids) != 1:
            return EvalAnswer(action="clarify", response="Bạn muốn mở job nào? Hãy chọn một ID.")
        job = reader.get_job(explicit_ids[0])
        answer = EvalAnswer(action="read", response="", tool_calls=["studio_reader.get_job"])
        if job is None:
            answer.action = "clarify"
            answer.response = f"Không tìm thấy job #{explicit_ids[0]}."
        else:
            answer.job_id = job.id
            answer.response = f"Mình mở trang job #{job.id}. " + _label(job)
            answer.form_patch = {"suggest_href": f"/jobs/{job.id}", "navigate": True}
        return answer
    if explicit_ids and not (query and query[0]):
        query = (explicit_ids, False)
    if explicit_ids and query:
        return answer_eval_job(query[0], message, reader, service, logs)
    if page or (query and query[0]) or not (query or _LIST.search(text)):
        return None
    if re.search(r"\b(?:train|huan luyen)\b", text) and not mentions_eval(message) and not _LIST.search(text):
        return None
    jobs = reader.list_jobs()
    active = sorted((job for job in jobs if job.status in {"queued", "running"}), key=lambda job: job.id, reverse=True)
    evals = [job for job in jobs if _is_eval(job) and job.params.get("split") == "dev"]
    active_eval = [job for job in active if job in evals]
    completed = sorted((job for job in evals if job.status == "succeeded"),
                       key=lambda job: (job.ended or "", job.id), reverse=True)
    tools = ["studio_reader.list_jobs"]
    summary = "\n".join(_label(job) for job in active[:5]) if active else "Hiện không có job đang chạy hoặc chờ."
    if len(active) > 5:
        summary += f" Còn {len(active) - 5} job đang chạy hoặc chờ khác."
    if _LIST.search(text):
        finished = sorted((job for job in jobs if job.status == "succeeded"),
                          key=lambda job: (job.ended or "", job.id), reverse=True)[:3]
        summary += "\nCác job hoàn thành gần đây:\n" + (
            "\n".join(_label(job) for job in finished) if finished else "Chưa có."
        )
    if len(active_eval) > 1:
        options = ", ".join(f"#{job.id}" for job in active_eval)
        if completed:
            summary += "\nJob eval đã hoàn thành gần nhất: " + _label(completed[0])
        return EvalAnswer(action="clarify", response=f"{summary}\nCó nhiều job eval đang chạy hoặc chờ ({options}). Bạn muốn xem job nào?",
                          tool_calls=tools)
    detail = None
    selected = active_eval[0] if active_eval else None
    latest = completed[0] if completed else None
    if selected:
        detail = answer_eval_job([selected.id], message, reader, service, logs)
    elif latest and _RESULT.search(text) and mentions_eval(message):
        selected = latest
        detail = answer_eval_job([latest.id], message, reader, service, logs)
    elif settings.train_job_enabled and len(active) == 1 and active[0].type == "train":
        detail = answer_train_job([active[0].id], False, reader, logs)
    if detail:
        tools += detail.tool_calls
        summary += "\n" + detail.response
    if not active_eval:
        summary += ("\nJob eval đã hoàn thành gần nhất: " + _label(latest)) if latest else (
            "\nKhông có job eval Dev đã hoàn thành trong danh sách gần đây."
        )
    target = selected or latest
    offer = (f"Mở trang job #{target.id} để xem chi tiết?" if selected else
             f"Xem kết quả job #{target.id} đã hoàn thành gần nhất?") if target else ""
    return EvalAnswer(
        action="read", response=(offer + "\n" if offer else "") + summary,
        job_id=target.id if target else None, target=detail.target if detail else None,
        run_id=detail.run_id if detail else None, tool_calls=tools,
        form_patch={"suggest_href": f"/jobs/{target.id}", "navigate": False} if target else {},
    )
