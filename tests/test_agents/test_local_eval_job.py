import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.local_agent import memory
from src.local_agent.config import LocalAgentSettings
from src.local_agent.fallback import answer_locally
from src.models.schemas import ChatRequest
from src.models.training import JobDetail, JobLog


@pytest.fixture(autouse=True)
def eval_job_plan(local_plan):
    local_plan("evaluation_job")


def job(job_id=72, status="succeeded", split="dev"):
    return JobDetail(id=job_id, type="shelflocal", status=status, params={
        "kind": "screening", "model_id": "run-001/020000", "version": "v2", "run_id": "run-eval",
        "split": split, "suites": {"E01": 20}, "out_suites": {"E01": 10},
    })


def ask(message, jobs, *, path="/jobs/72", history="", records=()):
    calls = []
    reader = SimpleNamespace(list_jobs=lambda: jobs, get_job=lambda job_id: next((j for j in jobs if j.id == job_id), None))

    def trials(version, model):
        calls.append((version, model))
        return records

    if history:
        # A follow-up reads history only from the session's workspace memory, not from the message text.
        turns = [{"role": "user" if line.startswith("User: ") else "assistant", "text": line.split(": ", 1)[1]}
                 for line in history.splitlines() if ": " in line]
        memory.put("s1", {"id": "previous", "kind": "evaluation_job", "subject": {}, "history": turns})
    reply = answer_locally(
        ChatRequest(
            message=f"[Ngữ cảnh Form Copilot]\nTrang hiện tại user đang xem: {path}"
            + (f"\n\nLịch sử hội thoại:\n{history}\n\nTin nhắn mới của User: {message}" if history else ""),
            raw_input=message, session_id="s1",
        ),
        LocalAgentSettings(eval_job_enabled=True, train_job_enabled=True),
        SimpleNamespace(dev_trial_records=trials), reader,
        job_logs=SimpleNamespace(tail_log=lambda *_: JobLog(lines=["CUDA out of memory. token=secret"])),
    )
    return reply, calls


def trials():
    return [
        ("run-eval", {"suite": "E01", "part": "id", "success": False, "fc": {"FC02": True}}),
        ("run-eval", {"suite": "E01", "part": "out", "success": True}),
        ("older-run", {"suite": "E01", "success": True}),
    ]


def test_completed_job_reads_its_own_trials_and_separates_ood():
    answer, calls = ask("Chạy xong chưa, kết quả thế nào?", [job()], records=trials())
    assert calls == [("v2", "run-001/020000")]
    assert answer.job_id == 72 and answer.run_id == "run-eval"
    assert "2/30 trial" in answer.response and "đạt 0/1 (0%)" in answer.response
    assert "OOD đạt 1/1" in answer.response and "riêng job này" in answer.response
    assert not answer.form_patch


@pytest.mark.parametrize("status", ["running", "cancelled", "interrupted", "failed"])
def test_partial_job_returns_partial_results_without_claiming_completion(status):
    answer, _ = ask("Eval này tới đâu rồi?", [job(status=status)], records=trials())
    assert "một phần của lượt chạy" in answer.response
    if status == "failed":
        assert "CUDA hết bộ nhớ" in answer.response and "secret" not in answer.response


def test_queued_and_final_test_never_read_dev_trials():
    for candidate in (job(status="queued"), job(split="test")):
        answer, calls = ask("Job này xong chưa?", [candidate])
        assert not calls
        assert "đang chờ" in answer.response or answer.action == "unsupported"


def test_ambiguous_eval_job_and_confirmation():
    question = "Eval này tới đâu rồi?"
    reply, calls = ask(question, [job(72, "running"), job(76, "running")], path="/jobs")
    assert reply.action == "clarify" and not calls
    confirmed, _ = ask("#72", [job(72), job(76)], path="/jobs",
                       history=f"User: {question}\nAgent: {reply.response}", records=trials())
    assert confirmed.job_id == 72 and "đạt 0/1" in confirmed.response


CASE_DATA = json.loads(
    (Path(__file__).resolve().parents[2] / "tests/fixtures/local_agent/local_job_discovery_mvp.json").read_text(encoding="utf-8"),
)


@pytest.mark.parametrize("case", CASE_DATA["cases"], ids=lambda case: case["id"])
def test_job_discovery_cases(case):
    jobs = [
        job(job_id, status) if kind == "eval" else JobDetail(
            id=job_id, type="train", status=status, params={"run": "train-run", "steps": 4000},
        )
        for job_id, kind, status in case["jobs"]
    ]
    answer, calls = ask(case["question"], jobs, path="/", history=case.get("history", ""), records=trials())
    for value in case["contains"]:
        assert value in answer.response
    assert bool(calls) == case["reads"]
    assert answer.job_id == case["job"]
    if "navigate" in case:
        assert answer.form_patch["navigate"] is case["navigate"]
    assert all("submit" not in tool for tool in answer.tool_calls)
