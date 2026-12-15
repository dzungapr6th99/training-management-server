"""Read actual training telemetry, then ask Qwen which evidence answers the user."""

import re

from src.local_agent.eval_summary import EvalAnswer
from src.local_agent.ollama import OUTSIDE_EVAL, select_sections
from src.local_agent.train_job_tool import _JOB_ID, _PAGE_JOB, _STATE, _finished_checkpoint

TRAIN_PROMPT = (
    "Choose exactly ONE section answering the training question. Return JSON only. "
    'User: "Job này dùng dataset nào, steps và learning rate?" Output: {"scope":"answer","sections":["config"]}. '
    'User: "Checkpoint đầu ra là bản nào?" Output: {"scope":"answer","sections":["output"]}. '
    'User: "Train đến đâu, còn mấy phút, loss thế nào?" Output: {"scope":"answer","sections":["progress"]}. '
    'User: "Loss hiện bao nhiêu?" Output: {"scope":"answer","sections":["loss"]}. '
    "An unavailable recorded measurement must stay unavailable."
)


def _clock(value):
    parts = [float(x) for x in value.split(":")]
    return sum(v * 60 ** i for i, v in enumerate(reversed(parts)))


def telemetry(lines, total, status):
    text = "\n".join(lines)
    # tqdm contains its actual ETA. Do not infer ETA from total wall-clock time,
    # which may include checkpoint writes, pauses or data loading.
    bars = list(re.finditer(r"(\d+)\s*/\s*(\d+)\s*\[([\d:]+)<([\d:]+)", text))
    steps = list(re.finditer(r"\bstep:\s*(\d+(?:\.\d+)?)([KM]?)\b", text, re.I))
    count = None
    eta = None
    if bars:
        bar = bars[-1]
        count = int(bar[1])
        if type(total) is int and int(bar[2]) == total:
            eta = _clock(bar[4])
    elif steps:
        step = steps[-1]
        count = int(float(step[1]) * {"": 1, "K": 1000, "M": 1000000}[step[2].upper()])
    progress = f"Log gần nhất ghi nhận {count}/{total} bước." if count is not None and type(total) is int else "Chưa đọc được số bước từ log gần nhất."
    if status == "succeeded":
        progress += " Train đã hoàn thành; thời gian train còn lại 0 phút."
    elif status == "running" and eta is not None:
        progress += f" Log ước tính còn khoảng {eta / 60:.1f} phút (ETA tại thời điểm dòng log, có thể thay đổi)."
    else:
        progress += " Chưa đủ dữ liệu để ước tính thời gian còn lại." if status == "running" else " Job không còn chạy; không có ETA đang hoạt động."
    values = re.findall(r"\b(?:loss|losses)\s*[:=]\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?|nan|inf)", text, re.I)
    loss = "Loss gần nhất: " + values[-1] + "." if values else "Chưa có loss trong phần log đọc được."
    if len(values) >= 2:
        loss += f" Các mẫu loss gần nhất theo thời gian: {', '.join(values[-5:])}. Đây là loss train, chưa chứng minh chất lượng eval."
    return progress, loss


def answer_training(request, settings, reader, logs):
    message = request.raw_input or request.message
    ids = list(dict.fromkeys(int(x) for x in _JOB_ID.findall(message.lower())))
    page = _PAGE_JOB.search(request.message.split("\n\n", 1)[0])
    if not ids and page:
        ids = [int(page[1])]
    tools = []
    if not ids:
        jobs = [j for j in reader.list_jobs() if j.type == "train"]
        tools.append("studio_reader.list_jobs")
        active = [j for j in jobs if j.status in {"running", "queued"}]
        if len(active) == 1:
            ids = [active[0].id]
        elif len(jobs) == 1:
            ids = [jobs[0].id]
        else:
            return EvalAnswer(action="clarify", response="Bạn muốn xem job train nào? Các job gần đây: " + ", ".join(f"#{j.id}" for j in jobs[:5]) + ".", tool_calls=tools, used_local_model=True)
    if len(ids) != 1:
        return EvalAnswer(action="clarify", response="Hãy chọn một job train để mình đọc tiến độ.", used_local_model=True)
    job = reader.get_job(ids[0])
    tools.append("studio_reader.get_job")
    if job is None or job.type != "train":
        return EvalAnswer(action="clarify", response=f"Không tìm thấy job train #{ids[0]}.", tool_calls=tools, used_local_model=True)
    lines = logs.tail_log(job.id, 500).lines if logs else []
    if logs:
        tools.append("job_log_reader.tail_log")
        # The UI log reader collapses tqdm lines. Some trainers put loss on
        # those same lines, so read a bounded raw tail for telemetry only.
        paths = getattr(logs, "paths", None)
        if paths is not None:
            path = paths.logs / "studio" / f"job_{job.id}.log"
            if path.exists():
                with path.open("rb") as stream:
                    stream.seek(0, 2)
                    stream.seek(max(0, stream.tell() - 1_000_000))
                    lines = stream.read().decode("utf-8", errors="replace").replace("\r", "\n").splitlines()
                tools.append("job_log_reader.training_metrics")
    progress, loss = telemetry(lines, job.params.get("steps"), job.status)
    checkpoint = None
    run = job.params.get("run")
    if job.status == "succeeded":
        tools.append("studio_reader.get_run")
        run, checkpoint, _ = _finished_checkpoint(job, reader)
    fields = {k: job.params.get(k) for k in ("run", "dataset", "model", "steps", "lr", "batch_size")}
    output = f"Checkpoint đầu ra đã xác nhận: {checkpoint}." if checkpoint else "Chưa xác nhận được checkpoint đầu ra của đúng job này."
    sections = {
        "progress": progress + " " + loss + (" " + output if job.status == "succeeded" else ""),
        "loss": loss,
        "config": "Cấu hình job: " + ", ".join(f"{k}={v}" for k, v in fields.items() if v is not None) + ".",
        "output": output,
    }
    selected = select_sections(settings, message, sections, system_prompt=TRAIN_PROMPT, max_sections=1)
    prefix = f"Job train #{job.id} {_STATE.get(job.status, job.status)}. "
    if not selected or selected == (OUTSIDE_EVAL,):
        return EvalAnswer(action="unavailable", response=prefix + "Qwen chưa chọn được dữ liệu trả lời; mình chưa suy đoán thêm.", tool_calls=tools, job_id=job.id, used_local_model=True)
    return EvalAnswer(action="read", response=prefix + " ".join(sections[k] for k in selected if k in sections), tool_calls=tools, job_id=job.id, run_id=run, scenario="training:" + ",".join(selected), used_local_model=True)
