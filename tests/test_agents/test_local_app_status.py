import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.deps import get_agent_runner
from src.api.routes import router
from src.local_agent.app_status import _all_jobs, answer_app_status, is_app_status_query
from src.local_agent.config import LocalAgentSettings
from src.local_agent.fallback import answer_locally
from src.models.schemas import ChatRequest
from src.models.training import JobSummary, StudioUnavailableError

CASE_DATA = json.loads(
    (Path(__file__).resolve().parents[2] / "tests/fixtures/local_agent/local_app_status_mvp.json").read_text(encoding="utf-8"),
)


def sources(fixture="normal"):
    def model(model_id, run_id, *, robot="franka_fr3", dataset="ds-local", hidden=0, status="final"):
        return SimpleNamespace(id=model_id, run_id=run_id, robot_id=robot, dataset_id=dataset, hidden=hidden,
                               status=status, path="fixture", model_type="smolvla", n_evals=99)

    models = [
        model("run-a/001000", "run-a"), model("run-a/002000", "run-a"), model("run-b/001000", "run-b"),
        model("run-c/001000", "run-c", robot="yellowarm_orca_dual", dataset="ds-orca"),
        model("uploaded/001000", None), model("archived/001000", "archived", status="archived"),
        model("hidden/001000", "hidden", hidden=1),
    ]
    runs = [SimpleNamespace(id=run, finished=run != "run-b") for run in ("run-a", "run-b", "run-c")]
    jobs = [
        JobSummary(id=80, type="train", status="running", params={"run": "run-b", "dataset": "ds-local"}),
        JobSummary(id=79, type="shelflocal", status="queued", params={"model_id": "run-b/001000", "split": "dev"}),
        JobSummary(id=78, type="shelflocal", status="cancelled", params={"model_id": "run-c/001000"}),
        JobSummary(id=77, type="shelflocal", status="cancelled", params={"model_id": "run-a/001000"}),
        JobSummary(id=74, type="shelflocal", status="succeeded", params={"model_id": "run-a/002000"}),
        JobSummary(id=73, type="validate", status="succeeded", params={"model_id": "run-a/001000"}),
        JobSummary(id=72, type="train", status="succeeded", params={"run": "run-a", "dataset": "ds-local"}),
    ]
    tasks = [SimpleNamespace(id="shelfpicking_local_data", name="Shelf local"),
             SimpleNamespace(id="dual_orca_pick", name="ORCA pick")]
    robots = [SimpleNamespace(id="franka_fr3", name="Franka FR3"),
              SimpleNamespace(id="yellowarm_orca_dual", name="Dual ORCA")]
    datasets = [SimpleNamespace(id="ds-local", robot_id="franka_fr3", task_id="shelfpicking_local_data"),
                SimpleNamespace(id="ds-orca", robot_id="yellowarm_orca_dual", task_id="dual_orca_pick")]
    if fixture == "no_jobs":
        jobs = []
    if fixture == "no_models":
        models, runs = [], []
    if fixture == "many_models":
        models = [model(f"extra/{i:06}", "extra") for i in range(1, 26)]
        runs = [SimpleNamespace(id="extra", finished=True)]
    reader = SimpleNamespace(
        list_jobs=lambda: jobs, list_models=lambda: models, list_runs=lambda: runs,
        list_tasks=lambda: tasks, list_robots=lambda: robots, list_datasets=lambda: datasets,
    )

    def evidence(model_id):
        if fixture == "unavailable_evidence":
            raise StudioUnavailableError("fixture unavailable")
        status = {"run-a/002000": "pass", "run-b/001000": "running", "run-c/001000": "warn"}.get(model_id, "missing")
        return SimpleNamespace(stages=[SimpleNamespace(key="noise_dev", status=status)])

    return reader, SimpleNamespace(evidence=evidence)


@pytest.mark.parametrize("case", CASE_DATA["cases"], ids=lambda case: case["id"])
def test_app_status_cases(case):
    reader, evidence = sources(case["fixture"])
    assert is_app_status_query(case["question"])
    # Unit fixture only. Real-model benchmarking lives in eval/run_local_live.ps1.
    def select(*_):
        return tuple(case["select"])
    result = answer_app_status(case["question"], reader, evidence, select=select)
    assert result.action == case.get("action", "read"), result.response
    for text in case["must"]:
        assert text in result.response, result.response
    for text in case.get("must_not", []):
        assert text not in result.response, result.response
    assert not result.form_patch
    assert not any("submit" in name for name in result.tool_calls)


@pytest.mark.parametrize("message", [
    "Job #78 xong chưa?", "Model run-001/020000 sai ở đâu?", "Model này có vấn đề gì?",
    "Xóa các job đã xong", "Task shelf picking eval những gì?", "Chạy eval E02",
])
def test_specific_actions_and_task_guides_keep_their_existing_routes(message):
    assert not is_app_status_query(message)


def test_app_status_flag_and_normal_chat_boundary(local_plan):
    reader, evidence = sources()
    local_plan("inventory", "trained_models")
    request = ChatRequest(message="Có các model đã train nào?")
    result = answer_locally(
        request, LocalAgentSettings(app_status_enabled=True), None, reader, evidence_reader=evidence,
    )
    assert result.action == "read" and "4 checkpoint" in result.response
    assert result.used_local_model
    disabled = answer_locally(
        request,
        LocalAgentSettings(app_status_enabled=False, eval_summary_enabled=False, eval_compare_enabled=False,
                           train_advice_enabled=False, train_job_enabled=False, eval_job_enabled=False,
                           trial_detail_enabled=False, screening_form_enabled=False),
        None, None,
    )
    assert disabled.action == "unsupported"


def test_status_reads_all_jobs_even_when_existing_list_is_capped(tmp_path):
    database = tmp_path / "jobs.sqlite"
    with sqlite3.connect(database) as con:
        con.execute("CREATE TABLE job (id INTEGER, type TEXT, name TEXT, status TEXT, params TEXT, "
                    "created TEXT, started TEXT, ended TEXT)")
        con.executemany("INSERT INTO job VALUES (?, 'train', 'run', 'succeeded', '{}', NULL, NULL, NULL)",
                        [(i,) for i in range(1, 102)])

    def connect_ro():
        con = sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        return con

    reader = SimpleNamespace(list_jobs=lambda: pytest.fail("The capped list must not supply app-wide counts"))
    jobs = _all_jobs(reader, SimpleNamespace(connect_ro=connect_ro))
    assert len(jobs) == 101 and jobs[0].id == 101


def test_existing_chat_route_passes_the_inventory_and_evidence_readers(monkeypatch, local_plan):
    reader, evidence = sources()
    app = FastAPI()
    app.include_router(router, prefix="/api/v1")
    app.state.studio_reader = reader
    app.state.review_evidence = evidence
    primary = AsyncMock(side_effect=TimeoutError())
    app.dependency_overrides[get_agent_runner] = lambda: SimpleNamespace(ask=primary)
    monkeypatch.setenv("LOCAL_AGENT_FALLBACK_ENABLED", "true")
    monkeypatch.setenv("LOCAL_AGENT_APP_STATUS_ENABLED", "true")
    local_plan("inventory", "unevaluated_models")
    monkeypatch.setattr("src.api.routes.write_trace", lambda *_: None)
    with TestClient(app) as client:
        response = client.post("/api/v1/chat", json={
            "message": "[Ngữ cảnh Form Copilot]\nTrang hiện tại user đang xem: /train",
            "raw_input": "Model nào chưa eval?",
        })
    primary.assert_awaited_once()
    assert response.status_code == 200
    result = response.json()
    assert "2 checkpoint chưa có kết quả" in result["response"]
    assert "review_evidence.evidence" in json.loads(result["analysis"])["tools"]
    assert not result["form_patch"]


def test_robot_filter_resolves_jobs_that_only_identify_a_task():
    reader, evidence = sources()
    reader.list_tasks = lambda: [
        SimpleNamespace(id="shelfpicking_local_data", name="Shelf local", robot_id="franka_fr3"),
    ]
    reader.list_jobs = lambda: [
        JobSummary(id=81, type="generate", status="running", params={"task_id": "shelfpicking_local_data"}),
    ]
    answer = answer_app_status("Có các job nào của robot franka_fr3?", reader, evidence, lambda *_: ("jobs",))
    assert "1 job" in answer.response and "#81" in answer.response
