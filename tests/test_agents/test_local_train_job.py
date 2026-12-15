from types import SimpleNamespace

from src.local_agent.config import LocalAgentSettings
from src.local_agent.fallback import _answer_locally_tools
from src.models.schemas import ChatRequest
from src.models.training import JobDetail, JobLog


def train_job(job_id=74, status="succeeded", result=None):
    return JobDetail(id=job_id, type="train", status=status, params={"run": "new-run", "steps": 4000, "dataset": "ds"},
                     result=result)


def ask(question, jobs, *, path="/jobs/74", history="", log=(), task="shelfpicking_local_data"):
    request = ChatRequest(
        message=f"[Ngữ cảnh Form Copilot]\nTrang hiện tại user đang xem: {path}"
        + (f"\n\nLịch sử hội thoại:\n{history}\n\nTin nhắn mới của User: {question}" if history else ""),
        raw_input=question,
    )
    reader = SimpleNamespace(
        list_jobs=lambda: jobs,
        get_job=lambda job_id: next((j for j in jobs if j.id == job_id), None),
        get_run=lambda _run: SimpleNamespace(models=[
            SimpleNamespace(id="new-run/004000", path="fixture", robot_id="franka_fr3", checkpoint="004000",
                            hidden=0, status="final"),
        ]),
        get_dataset=lambda _ds: SimpleNamespace(robot_id="franka_fr3", task_id=task),
    )
    # These cases exercise the job tool's validation/navigation, not LLM routing.
    return _answer_locally_tools(
        request, LocalAgentSettings(train_job_enabled=True), None, reader,
        job_logs=SimpleNamespace(tail_log=lambda *_: JobLog(lines=list(log))),
    )


def test_job_page_reports_progress_from_the_actual_job_log():
    answer = ask("Job train này tới đâu rồi?", [train_job(status="running")], log=["step:1.2K loss:0.02"])
    assert answer.job_id == 74
    assert "đang chạy" in answer.response and "1200/4000 bước" in answer.response
    assert not answer.form_patch


def test_failed_job_reports_diagnosis_without_repeating_raw_log():
    answer = ask("Tại sao job này lỗi?", [train_job(status="failed")],
                 log=["RuntimeError: CUDA out of memory. API_KEY=private-value"])
    assert "CUDA hết bộ nhớ" in answer.response and "private-value" not in answer.response
    assert not answer.form_patch


def test_completed_job_uses_its_own_checkpoint_and_only_opens_eval_on_request():
    job = train_job(result={"finished": True, "checkpoints": ["004000"]})
    info = ask("Job này xong chưa, checkpoint nào để eval?", [job])
    assert "new-run/004000" in info.response and not info.form_patch
    open_eval = ask("Train xong rồi, mở eval cho bản mới đi", [job])
    assert open_eval.form_patch == {"suggest_href": "/validate/noise-dev?model=new-run%2F004000#run-h"}
    assert not ask("Mở eval cho bản mới", [job], task="franka_shelf_pick").form_patch
    assert not ask("Mở eval cho bản mới", [train_job(result={"checkpoints": ["004000", "005000"]})]).form_patch


def test_ambiguous_job_can_be_confirmed_without_losing_the_open_request():
    question = "Job train xong rồi, mở eval cho bản mới đi"
    jobs = [train_job(75, "running"), train_job(result={"checkpoints": ["004000"]})]
    answer = ask(question, jobs, path="/jobs")
    assert answer.action == "clarify" and "#74" in answer.response and "#75" in answer.response
    confirmed = ask("#74", jobs, path="/jobs", history=f"User: {question}\nAgent: {answer.response}")
    assert confirmed.job_id == 74 and confirmed.form_patch
