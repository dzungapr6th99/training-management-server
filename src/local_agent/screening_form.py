"""Prepare a Dev screening form without submitting a job."""

import re
from urllib.parse import urlencode

from src.local_agent.checkpoint_lookup import checkpoint_codes
from src.local_agent.eval_summary import EvalAnswer, _fold, _suite, requested_versions, resolve
from src.local_agent.history import recent_history
from src.local_agent.train_job_tool import _finished_checkpoint
from src.models.shelf_local import ShelfLocalScreeningRequest

_SUITE = re.compile(r"\b[ECFB]\d{1,2}\b", re.I)


def is_suite_selection(request) -> bool:
    text = _fold(request.raw_input or request.message).strip().rstrip(".!\\ ")
    remainder = _SUITE.sub("", text)
    selection = bool(_SUITE.search(text)) and bool(re.fullmatch(
        r"(?:chi|chon|chi chay|doi sang|chuyen sang)\s*(?:suite|bo|eval|screening)?(?:\s|,|va|&)*", remainder,
    ))
    context = request.message.split("\n\n", 1)[0]
    history = recent_history(request.message) if request.raw_input else []
    preparing = "/validate/noise-dev" in context or "· bước Noise Check (Dev)" in context or any(
        turn["role"] == "assistant" and "form screening" in turn["text"] for turn in history[-2:]
    )
    return selection and preparing


def wants_screening_form(message: str) -> bool:
    text = _fold(message)
    return bool(re.search(
        r"\b(?:mo|chuan bi|dien|chay|danh gia)\b.*\b(?:eval|screening|noise check|danh gia|[ecf]\d{1,2})\b",
        text,
    )) and not re.search(
        r"\b(?:xong|train|huan luyen|them|tien do|toi dau|den dau|dang chay|tai sao|vi sao|"
        r"dung (?:mo|chay)|khong (?:mo|chay))\b", text,
    )


def prepare_screening(question, catalog, latest, service, *, reader=None, source_jobs=()):
    from src.local_agent import memory

    scope = memory.current("")
    saved = memory.get("", scope["selected"]) if scope["selected"] else None
    saved_config = saved.get("config", {}) if saved and saved["kind"] == "screening_form" and scope["operation"] == "update" else {}
    source = EvalAnswer(action="read", response="")
    if len(source_jobs) > 1:
        return EvalAnswer(action="clarify", response="Bạn muốn lấy checkpoint từ job nào? Hãy chọn một ID.")
    if source_jobs and not checkpoint_codes(question.message):
        job_id = source_jobs[0]
        job = reader.get_job(job_id) if reader else None
        source.job_id = job_id
        source.tool_calls.append("studio_reader.get_job")
        if job is None:
            source.action = "clarify"
            source.response = f"Không tìm thấy job #{job_id} để xác định checkpoint."
            return source
        if job.type == "train" and job.status == "succeeded":
            source.tool_calls.append("studio_reader.get_run")
            source.run_id, model, _robot = _finished_checkpoint(job, reader)
        elif job.type in {"shelflocal", "shelfeval"}:
            model = job.params.get("model_id")
            source.run_id = job.params.get("run_id")
        else:
            model = None
        if not model:
            source.action = "clarify"
            source.response = f"Job #{job_id} chưa có checkpoint đầu ra được xác nhận. Bạn muốn dùng checkpoint nào?"
            return source
        context = question.context.model_copy(update={"model_id": model})
        version = job.params.get("version") or job.params.get("benchmark")
        if not requested_versions(question.message) and isinstance(version, str) and re.fullmatch(r"v\d+", version):
            context.version = version
        question = question.model_copy(update={"context": context})
    suites = list(dict.fromkeys(_suite(s) for s in _SUITE.findall(question.message)))
    clean = _SUITE.sub("", question.message)
    answer = resolve(
        question.model_copy(update={"message": clean}), catalog, latest,
        comparison_ids=tuple(checkpoint_codes(question.message)),
    )
    answer.job_id, answer.run_id = source.job_id, source.run_id
    answer.tool_calls = source.tool_calls + answer.tool_calls
    if (target := answer.target) is None:
        return answer
    if saved_config.get("model_id") != target.model_id:
        saved_config = {}
    if not suites and saved_config:
        suites = list(saved_config.get("suites", []))
    benchmarks = service.list_benchmarks()
    answer.tool_calls.append("shelf_local.list_benchmarks")
    bench = next((b for b in benchmarks if b.version == target.version and b.split == "dev" and not b.illustrative), None)
    if bench is None:
        answer.action = "clarify"
        answer.response = f"Chưa tìm thấy bộ Dev {target.version} để chuẩn bị screening."
        return answer
    normal = set(bench.suites) - set(bench.unsupported)
    allowed = normal | ({"F01", "F02", "F03", "F04", "P01"} if "E01" in normal else set())  # P02: Final Test only
    if any(s not in allowed for s in suites):
        answer.action = "clarify"
        answer.response = "Bộ Dev này chưa hỗ trợ suite đã chọn. Các suite có thể chọn: " + ", ".join(sorted(allowed)) + "."
        return answer
    counts = list(dict.fromkeys(int(n) for n in re.findall(r"\b(\d+)\s*(?:trial|luot)\b", _fold(question.message))))
    if len(counts) > 1 or (counts and not 1 <= counts[0] <= 100):
        answer.action = "clarify"
        answer.response = "Bạn muốn chạy bao nhiêu trial mỗi suite? Hãy chọn một số từ 1 đến 100."
        return answer
    request = ShelfLocalScreeningRequest(
        version=target.version, model_id=target.model_id, suites=suites,
        trials_per_suite=counts[0] if counts else saved_config.get("trials_per_suite", 20),
    )
    params = {"model": target.model_id, "version": target.version, "trials": request.trials_per_suite,
              "thr": question.context.threshold}
    if suites:
        params["suites"] = ",".join(suites)
    answer.form_patch = {"suggest_href": "/validate/noise-dev?" + urlencode(params) + "#run-h"}
    answer.response = (
        f"Mở form screening {target.model_id} · {target.version}/dev · "
        f"{', '.join(suites) if suites else 'các suite mặc định'} · {request.trials_per_suite} trial mỗi suite. "
        "Bạn có đồng ý chạy với cấu hình này không? Việc chạy job và chuyển sang trang eval cần hai quyết định riêng; "
        "bạn có thể đồng ý chạy mà vẫn ở trang hiện tại."
    )
    return answer
