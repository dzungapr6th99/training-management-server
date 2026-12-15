"""Train telemetry through the actual local dispatch, with scripted model choices."""

from types import SimpleNamespace

import pytest

from src.local_agent.config import LocalAgentSettings
from src.local_agent.fallback import answer_locally
from src.models.schemas import ChatRequest
from src.models.training import JobDetail, JobLog


@pytest.mark.parametrize(
    ("status", "section", "expected"),
    [
        ("running", "progress", ("1200/4000", "2.0 phút", "0.02")),
        ("running", "loss", ("0.02", "0.03, 0.02")),
        ("running", "config", ("dataset=training-set", "steps=4000", "lr=1e-05")),
        ("succeeded", "progress", ("0 phút", "output/004000")),
    ],
)
def test_training_answers_select_live_job_evidence(local_plan, status, section, expected):
    plan = local_plan("training_job", section)
    job = JobDetail(id=78, type="train", status=status,
                    params={"run": "output", "dataset": "training-set", "steps": 4000, "lr": 1e-5},
                    result={"checkpoints": ["004000"]} if status == "succeeded" else None)
    reads = []

    def get_job(job_id):
        reads.append(job_id)
        return job if job_id == 78 else None

    reader = SimpleNamespace(
        get_job=get_job,
        get_run=lambda _: SimpleNamespace(models=[SimpleNamespace(
            id="output/004000", checkpoint="004000", path="fixture", hidden=0,
            status="final", robot_id="franka_fr3",
        )]),
    )
    logs = SimpleNamespace(tail_log=lambda *_: JobLog(lines=[
        "API_KEY=private-value", "loss:0.03", "1200/4000 [01:00<02:00, 20it/s] loss:0.02",
    ]))
    answer = answer_locally(
        ChatRequest(message="[Ngữ cảnh Form Copilot]\nTrang hiện tại user đang xem: /jobs/78",
                    raw_input="Train đến đâu, loss và thời gian còn lại?"),
        LocalAgentSettings(train_job_enabled=True), None, reader, job_logs=logs,
    )
    assert answer.action == "read" and answer.job_id == 78
    assert all(text in answer.response for text in expected)
    assert "private-value" not in answer.response
    assert reads == [78] and not answer.form_patch
    assert [call["routing"] for call in plan] == [True, False]
    assert not any("submit" in tool for tool in answer.tool_calls)
