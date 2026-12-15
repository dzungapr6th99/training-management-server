"""Read one training job and identify its registered output checkpoint."""

import re
from urllib.parse import urlencode

from src.local_agent.eval_summary import EvalAnswer, _fold
from src.local_agent.history import recent_history
from src.models.schemas import ChatRequest
from src.models.training import JobDetail, JobLogReader, StudioReader, StudioUnavailableError

_PAGE_JOB = re.compile(r"^Trang hiện tại user đang xem: /jobs/([1-9]\d{0,17})/?$", re.M)
_JOB_ID = re.compile(r"(?:\bjob\s*#?\s*|(?<!\w)#)([1-9]\d{0,17})(?!\d)")
_JOB_STATUS = re.compile(
    r"\b(?:xong|tien do|trang thai|toi dau|den dau|dang chay|dang doi|treo|dung yen|vi sao|tai sao|"
    r"loi gi|bi loi|van de|that bai|ket qua|checkpoint nao|checkpoint dau ra|checkpoint moi)\b"
)
_OPEN_EVAL = r"(?:mo|chuyen sang|di toi|dua (?:toi|minh) sang)\s+(?:(?:form|trang)\s+)?(?:eval|screening|noise check|danh gia)"
_STEP = re.compile(r"\bstep:\s*(\d+(?:\.\d+)?)([KM]?)\b", re.I)
_BAR = re.compile(r"\b(\d+)\s*/\s*(\d+)\s*\[")
_ERRORS = (
    (r"cuda out of memory|outofmemoryerror|cuda error: out of memory", "CUDA hết bộ nhớ (out of memory)"),
    (r"modulenotfounderror|importerror", "Không nạp được module Python"),
    (r"filenotfounderror|no such file or directory", "Không tìm thấy tệp cần thiết"),
    (r"permissionerror|permission denied", "Tiến trình bị từ chối quyền truy cập"),
    (r"floatingpointerror|loss[:=]\s*(?:nan|inf)\b", "Gặp giá trị số không hữu hạn trong lúc train"),
    (r"runtimeerror|valueerror|typeerror|assertionerror", "Log có lỗi khi chạy Python"),
)
_STATE = {
    "queued": "đang chờ", "running": "đang chạy", "succeeded": "đã hoàn thành",
    "failed": "thất bại", "cancelled": "đã hủy", "interrupted": "bị gián đoạn",
}


def _open_requested(text: str) -> bool:
    return bool(re.search(rf"\b{_OPEN_EVAL}\b", text)) and not re.search(
        rf"\b(?:dung|khong(?: can)?|chua can)\s+{_OPEN_EVAL}\b", text,
    )


def _asks_about_job(text: str, page_job: str | None) -> bool:
    if re.search(r"^(?:hay\s+)?(?:huy|dung|khoi chay|bat dau|chay lai|train lai|tao)\s+(?:job|train|huan luyen)\b", text):
        return False
    has_job = bool(page_job or _JOB_ID.search(text) or re.search(r"\bjob\b", text))
    mentions_train = bool(re.search(r"\b(?:train|huan luyen|eval|evaluation|screening|danh gia)\b", text))
    return bool(
        (has_job or mentions_train) and (_JOB_STATUS.search(text) or _open_requested(text))
        or (_open_requested(text) and re.search(r"\b(?:ban moi|checkpoint moi)\b", text))
    )


def job_query(request: ChatRequest) -> tuple[list[int], bool] | None:
    text = _fold((request.raw_input or request.message).strip())
    page_match = _PAGE_JOB.search(request.message.split("\n\n", 1)[0]) if request.raw_input else None
    page_job = page_match[1] if page_match else None
    ids = list(dict.fromkeys(int(job_id) for job_id in _JOB_ID.findall(text)))
    # A job ID sent in reply to a clarification retains the last request.
    if re.fullmatch(r"(?:chon\s+)?(?:job\s*)?#?[1-9]\d{0,17}[.!]?", text) and request.raw_input:
        previous = next((t["text"] for t in reversed(recent_history(request.message)) if t["role"] == "user"), "")
        if previous and _asks_about_job(_fold(previous), page_job):
            return [int(re.search(r"\d+", text)[0])], _open_requested(_fold(previous))
        if ids:
            return ids, False
    if not _asks_about_job(text, page_job):
        return None
    return ids or ([int(page_job)] if page_job else []), _open_requested(text)


def _progress(lines: list[str], total: object) -> str:
    if type(total) is not int or total <= 0:
        return ""
    for line in reversed(lines):
        if bar := _BAR.search(line):
            if int(bar[2]) == total and 0 <= int(bar[1]) <= total:
                return f" Log ghi nhận {bar[1]}/{total} bước."
        if step := _STEP.search(line):
            count = int(float(step[1]) * {"": 1, "K": 1000, "M": 1_000_000}[step[2].upper()])
            if 0 <= count <= total:
                return f" Log ghi nhận {'khoảng ' if step[2] else ''}{count}/{total} bước."
    return ""


def _finished_checkpoint(job: JobDetail, reader: StudioReader) -> tuple[str | None, str | None, str | None]:
    run_id = job.params.get("run")
    if not isinstance(run_id, str) or not run_id:
        return None, None, None
    result = job.result if isinstance(job.result, dict) else {}
    if result.get("finished") is False:
        return run_id, None, None
    checkpoints = result.get("checkpoints")
    # Require job-specific output so an older attempt with the same run name cannot supply the checkpoint.
    last_step = max((int(step) for step in checkpoints if isinstance(step, str) and step.isascii() and step.isdigit()),
                    default=None) if isinstance(checkpoints, list) else None
    if last_step is None:
        return run_id, None, None
    run = reader.get_run(run_id)
    if run is None:
        return run_id, None, None
    latest = next((
        model for model in run.models
        if model.path and not model.hidden and model.status != "archived"
        and model.checkpoint is not None and model.checkpoint.isascii() and model.checkpoint.isdigit()
        and int(model.checkpoint) == last_step
    ), None)
    if latest is None:
        return run_id, None, None
    return run_id, latest.id, latest.robot_id


def answer_train_job(
    ids: list[int], open_eval: bool, reader: StudioReader, logs: JobLogReader | None,
) -> EvalAnswer:
    answer = EvalAnswer(action="read", response="")
    if len(ids) > 1:
        return EvalAnswer(action="clarify", response="Bạn muốn xem job train nào? Hãy gửi một ID.")
    if not ids:
        jobs = [job for job in reader.list_jobs() if job.type == "train"]
        answer.tool_calls.append("studio_reader.list_jobs")
        if len(jobs) != 1:
            answer.action = "clarify"
            options = ", ".join(f"#{job.id}" for job in jobs[:3])
            answer.response = (
                f"Bạn muốn xem job train nào? Các job gần đây gồm {options}."
                if jobs else "Chưa tìm thấy job train. Hãy gửi ID nếu bạn có."
            )
            return answer
        ids = [jobs[0].id]
    job = reader.get_job(ids[0])
    answer.tool_calls.append("studio_reader.get_job")
    answer.job_id = ids[0]
    if job is None or job.type != "train":
        answer.action = "clarify"
        answer.response = f"Không tìm thấy job huấn luyện #{ids[0]}. Hãy kiểm tra ID."
        return answer
    answer.response = f"Job train #{job.id} {_STATE.get(job.status, 'chưa rõ trạng thái')}."
    if job.status in {"running", "failed", "cancelled", "interrupted"}:
        lines = []
        if logs is not None:
            answer.tool_calls.append("job_log_reader.tail_log")
            try:
                lines = logs.tail_log(job.id, 150).lines
            except (OSError, StudioUnavailableError):
                pass
        answer.response += _progress(lines, job.params.get("steps"))
        if job.status == "failed":
            tail = "\n".join(lines).lower()
            error = next((label for pattern, label in _ERRORS if re.search(pattern, tail)), None)
            if error:
                answer.response += f" {error}. Xem log job #{job.id} để đọc chi tiết."
            elif job.exit_code is not None:
                answer.response += f" Mã thoát {job.exit_code}. Chưa xác định được nguyên nhân từ đoạn log gần nhất."
    if job.status != "succeeded":
        return answer

    answer.tool_calls.append("studio_reader.get_run")
    answer.run_id, checkpoint, robot = _finished_checkpoint(job, reader)
    if not checkpoint:
        answer.response += " Chưa xác nhận được checkpoint đầu ra đã đăng ký của job này."
        return answer
    answer.response += f" Checkpoint đầu ra: {checkpoint}."
    if open_eval:
        dataset_id = job.params.get("dataset")
        dataset = reader.get_dataset(dataset_id) if isinstance(dataset_id, str) else None
        if isinstance(dataset_id, str):
            answer.tool_calls.append("studio_reader.get_dataset")
        if dataset is not None and dataset.task_id == "shelfpicking_local_data" and robot == dataset.robot_id == "franka_fr3":
            answer.form_patch = {"suggest_href": "/validate/noise-dev?" + urlencode({"model": checkpoint}) + "#run-h"}
            answer.response += " Mình mở form Noise Check (Dev) để bạn chọn suite và xác nhận chạy."
        else:
            answer.response += " Chưa xác nhận được checkpoint này phù hợp với form Noise Check (Dev) của tác vụ lấy hàng."
    return answer
