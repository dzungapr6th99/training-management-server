"""Read app-wide jobs and checkpoint inventory without starting work."""

import json
import re
from collections import Counter
from contextlib import closing
from math import ceil

from src.local_agent.checkpoint_lookup import checkpoint_codes, checkpoint_steps
from src.local_agent.eval_summary import EvalAnswer, _fold
from src.local_agent.ollama import OUTSIDE_EVAL
from src.local_agent.train_job_tool import _STATE
from src.models.training import JobSummary, StudioUnavailableError

STATUS_SECTIONS = {
    "overview": "Tổng quan toàn app gồm jobs, checkpoint đã train và checkpoint chưa có eval Dev/sim",
    "jobs": "Danh sách tất cả job, số lượng theo trạng thái",
    "active_jobs": "Chỉ job đang chạy hoặc đang chờ",
    "completed_jobs": "Chỉ job đã hoàn thành thành công",
    "failed_jobs": "Chỉ job thất bại",
    "trained_models": "Danh sách checkpoint có đầu ra từ các run train, robot, task và loại model",
    "unevaluated_models": "Checkpoint chưa có kết quả eval Dev/sim, tách trạng thái đang eval và dữ liệu chưa đọc được",
}
STATUS_PROMPT = (
    "Select sections for a read-only app inventory question. "
    "A list of jobs, trained checkpoints, or unevaluated models is supported. "
    "A generic question about jobs includes every status. Filter job status only when explicitly requested. "
    'Example user: Show the job list. Output: {"scope":"answer","sections":["jobs"]}. '
    'Example user: List trained checkpoints. Output: {"scope":"answer","sections":["trained_models"]}. '
    'Example user: Which jobs are running? Output: {"scope":"answer","sections":["active_jobs"]}. '
    'Example user: Show successful jobs. Output: {"scope":"answer","sections":["completed_jobs"]}. '
    'Example user: Show unsuccessful jobs. Output: {"scope":"answer","sections":["failed_jobs"]}. '
    'Example user: Which checkpoints lack evaluation? Output: {"scope":"answer","sections":["unevaluated_models"]}. '
    "Choose one group unless the question explicitly requests multiple groups. Use the supplied section keys. "
    "For a global summary choose overview. Return only JSON."
)
PAGE_SIZE = 10


def is_app_status_query(message):
    text = _fold(message)
    if checkpoint_codes(message) or checkpoint_steps(message) or re.search(r"\bjob\s*#?\s*\d+|#\d+", text):
        return False
    if re.search(r"\b(?:model nay|checkpoint nay|ban nay|mo hinh nay)\b", text):
        return False
    if re.search(r"\b(?:xoa|huy|khoi chay|bat dau|chay lai|tao job|mo form|chay eval)\b", text):
        return False
    inventory = re.search(r"\b(?:job|jobs|model|models|checkpoint|checkpoints|run|runs|toan app|he thong)\b", text)
    overview = re.search(r"\b(?:nao|liet ke|danh sach|tong quan|bao nhieu|nhung|cac|toan app|he thong)\b", text)
    return bool(inventory and overview or re.search(r"\b(?:co gi dang chay|dang chay gi)\b", text))


def _all_jobs(reader, paths):
    if paths is None:
        return reader.list_jobs()
    # The existing list endpoint returns 100 rows. Inventory needs the whole job table.
    with closing(paths.connect_ro()) as con:
        rows = con.execute(
            "SELECT id,type,name,status,params,created,started,ended FROM job ORDER BY id DESC"
        ).fetchall()
    jobs = []
    for row in rows:
        values = dict(row)
        values["params"] = json.loads(values["params"] or "{}")
        jobs.append(JobSummary.model_validate(values))
    return jobs


def _entity_filter(text, records, labels):
    ids = [record.id for record in records if re.search(
        rf"(?<![\w]){re.escape(_fold(record.id))}(?![\w])", text,
    )]
    if not ids:
        ids = [
            record.id for record in records if getattr(record, "name", None)
            and _fold(record.name) in text
        ]
    explicit = re.search(rf"\b(?:{labels})\s+([a-z0-9_]+)", text)
    if not ids and explicit and explicit[1] not in {"nao", "da", "dang", "hien", "cua", "trong"}:
        token = explicit[1]
        ids = [record.id for record in records if _fold(record.id).startswith(token + "_")]
        if not ids:
            return None, token
    return ids, None


def _page(rows, page):
    if not rows and page == 1:
        return ""
    pages = max(1, ceil(len(rows) / PAGE_SIZE))
    if page > pages:
        return f"Trang {page} vượt phạm vi hiện có ({pages} trang)."
    start = (page - 1) * PAGE_SIZE
    return f"Trang {page}/{pages}.\n" + "\n".join(rows[start:start + PAGE_SIZE])


def _model_line(model, datasets, runs):
    dataset = datasets.get(model.dataset_id)
    task = (dataset.task_id if dataset else None) or "chưa rõ task"
    origin = f"run {model.run_id}" if model.run_id in runs else "đăng ký hoặc tải lên"
    if model.run_id in runs and runs[model.run_id].finished is False:
        origin += " đang có đầu ra, chưa hoàn tất"
    return f"{model.id} · {model.model_type or 'chưa rõ loại'} · {model.robot_id or 'chưa rõ robot'} · {task} · {origin}."


def _job_line(job):
    subject = job.params.get("model_id") or job.params.get("run") or job.name or ""
    return f"#{job.id} · {job.type or 'chưa rõ loại'} · {_STATE.get(job.status, job.status or 'chưa rõ')} · {subject}."


def _dev_state(model_id, evidence):
    if evidence is None:
        return "unknown", False
    try:
        result = evidence.evidence(model_id)
    except (OSError, ValueError, LookupError, StudioUnavailableError):
        return "unknown", False
    stage = next((s for s in result.stages if s.key == "noise_dev"), None) if result else None
    if stage is None:
        return "unknown", False
    state = {
        "pass": "evaluated", "fail": "evaluated", "warn": "partial",
        "running": "active", "missing": "missing", "stopped": "stopped",
    }.get(stage.status, "unknown")
    active = state == "active" or getattr(stage, "job_status", None) in {"running", "queued"}
    return ("active" if active and state == "missing" else state), active


def answer_app_status(message, reader, evidence, select, *, paths=None):
    selected = select(message, STATUS_SECTIONS)
    answer = EvalAnswer(action="read", response="", used_local_model=bool(selected))
    if selected == (OUTSIDE_EVAL,):
        answer.action = "unsupported"
        answer.response = "Tool tổng quan hiện đọc trạng thái job, run và checkpoint của app."
        return answer
    sections = set(selected).intersection(STATUS_SECTIONS)
    if not sections:
        answer.action = "unavailable"
        answer.response = "Model local chưa xác định được nhóm trạng thái bạn cần xem. Hãy thử hỏi lại."
        return answer
    if "overview" in sections:
        sections = {"jobs", "trained_models", "unevaluated_models"}
    text = _fold(message)
    if re.search(r"\b(?:final test|kiem tra cuoi)\b", text) and "unevaluated_models" in sections:
        answer.action = "clarify"
        answer.response = "Tổng quan chưa eval hiện tính theo Dev/sim. Bạn cần danh sách checkpoint chưa chạy Final Test?"
        return answer
    page_match = re.search(r"\b(?:trang|page)\s+(\d+)\b", text)
    page = int(page_match[1]) if page_match else 1
    if page < 1:
        return EvalAnswer(action="clarify", response="Hãy chọn số trang từ 1 trở lên.")
    tasks, robots = reader.list_tasks(), reader.list_robots()
    task_index = {task.id: task for task in tasks}
    answer.tool_calls.extend(["studio_reader.list_tasks", "studio_reader.list_robots"])
    task_ids, unknown_task = _entity_filter(text, tasks, "task|tac vu")
    robot_ids, unknown_robot = _entity_filter(text, robots, "robot")
    if unknown_task or unknown_robot or len(task_ids or []) > 1 or len(robot_ids or []) > 1:
        answer.action = "clarify"
        if unknown_robot:
            answer.response = f"Không tìm thấy robot {unknown_robot}. Hãy chọn ID robot đang có."
        elif unknown_task:
            answer.response = f"Không tìm thấy task {unknown_task}. Hãy chọn ID task đang có."
        else:
            answer.response = "Có nhiều task hoặc robot khớp. Hãy chọn một ID để lọc."
        return answer
    task_id, robot_id = next(iter(task_ids), None), next(iter(robot_ids), None)
    scope = " · ".join(filter(None, [task_id, robot_id]))
    need_models = bool(sections.intersection({"trained_models", "unevaluated_models"}) or scope)
    models, datasets, runs = [], {}, {}
    if need_models:
        models = [m for m in reader.list_models() if m.path and not m.hidden and m.status != "archived"]
        datasets = {d.id: d for d in reader.list_datasets()}
        runs = {r.id: r for r in reader.list_runs()}
        answer.tool_calls.extend(["studio_reader.list_models", "studio_reader.list_datasets", "studio_reader.list_runs"])
    model_index = {m.id: m for m in models}

    def matches(model):
        dataset = datasets.get(model.dataset_id)
        return (not robot_id or model.robot_id == robot_id) and (
            not task_id or dataset is not None and dataset.task_id == task_id
        )

    models = sorted((m for m in models if matches(m)), key=lambda m: m.id)
    need_jobs = bool(sections.intersection({"jobs", "active_jobs", "completed_jobs", "failed_jobs"}))
    jobs = _all_jobs(reader, paths) if need_jobs else []
    if need_jobs:
        answer.tool_calls.append("app_status.list_jobs")
    if scope:
        filtered = []
        for job in jobs:
            model = model_index.get(job.params.get("model_id"))
            dataset = datasets.get(job.params.get("dataset")) or datasets.get(model.dataset_id if model else None)
            job_task = job.params.get("task_id") or getattr(dataset, "task_id", None)
            job_robot = (
                getattr(model, "robot_id", None) or getattr(dataset, "robot_id", None)
                or getattr(task_index.get(job_task), "robot_id", None)
            )
            if (not task_id or job_task == task_id) and (not robot_id or job_robot == robot_id):
                filtered.append(job)
        jobs = filtered
    output = [f"Trạng thái hiện tại · {scope}."] if scope else []
    job_views = {
        "jobs": (jobs, "job"),
        "active_jobs": ([j for j in jobs if j.status in {"running", "queued"}], "job đang chạy hoặc chờ"),
        "completed_jobs": ([j for j in jobs if j.status == "succeeded"], "job hoàn thành"),
        "failed_jobs": ([j for j in jobs if j.status == "failed"], "job thất bại"),
    }
    for section in ("jobs", "active_jobs", "completed_jobs", "failed_jobs"):
        if section in sections:
            view, title = job_views[section]
            counts = Counter(_STATE.get(j.status, j.status or "chưa rõ") for j in view)
            summary = ", ".join(f"{n} {state}" for state, n in sorted(counts.items()))
            output.append(f"Có {len(view)} {title}." + (f" {summary}." if summary else "")
                          + "\n" + _page([_job_line(j) for j in sorted(view, key=lambda j: j.id, reverse=True)], page))
    if "trained_models" in sections:
        trained = [m for m in models if m.run_id in runs]
        run_count = len({m.run_id for m in trained})
        output.append(f"Có {len(trained)} checkpoint đã có đầu ra train từ {run_count} run."
                      + "\n" + _page([_model_line(m, datasets, runs) for m in trained], page))
    if "unevaluated_models" in sections:
        states = {model.id: _dev_state(model.id, evidence) for model in models}
        if evidence is not None and models:
            answer.tool_calls.append("review_evidence.evidence")
        missing = [m for m in models if states[m.id][0] == "missing"]
        counts = Counter(state for state, _active in states.values())
        active_count = sum(active for _state, active in states.values())
        output.append(
            f"Có {len(missing)} checkpoint chưa có kết quả eval Dev/sim. "
            f"{active_count} đang chạy hoặc chờ, {counts['partial']} có kết quả một phần hoặc chưa kết luận, "
            f"{counts['evaluated']} đã có kết quả."
            + "\n" + _page([_model_line(m, datasets, runs) for m in missing], page)
        )
        unknown = counts["unknown"] + counts["stopped"]
        if unknown:
            output.append(f"Chưa xác định được đầy đủ bằng chứng eval của {unknown} checkpoint.")
    answer.response = "\n\n".join(output)
    return answer
