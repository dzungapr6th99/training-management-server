import json
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import pytest

from src.local_agent.config import LocalAgentSettings
from src.local_agent.fallback import answer_locally
from src.models.schemas import ChatRequest
from src.models.shelf_local import ShelfLocalBenchmark


@pytest.fixture(autouse=True)
def screening_plan(local_plan):
    local_plan("screening_form")


CASE_DATA = json.loads(
    (Path(__file__).resolve().parents[2] / "tests/fixtures/local_agent/local_screening_form_mvp.json").read_text(encoding="utf-8"),
)


@pytest.mark.parametrize("case", CASE_DATA["cases"], ids=lambda case: case["id"])
def test_screening_form_cases(case):
    context = case.get("path", "/checkpoints/run-001/020000" if case.get("context", True) else "/")
    source = case.get("source", "eval")
    source_id = 80 if source == "explicit" else 78
    source_job = SimpleNamespace(
        type="train" if source in {"train", "running_train"} else "shelflocal",
        status="running" if source == "running_train" else "succeeded",
        params={"model_id": "run-0011/004000", "run": "run-0011", "version": case.get("version", "v2")},
        result={"checkpoints": ["004000"]},
    )
    current = (
        "\nCheckpoint: run-001/020000 · bộ kịch bản v2 / dev · ngưỡng 0.8"
        if context in {"/validate/noise-dev", "modal"} else ""
    )
    page = (
        "Tác vụ: shelfpicking_local_data (Lấy hàng) · bước Noise Check (Dev)"
        if context == "modal" else f"Trang hiện tại user đang xem: {context}"
    )
    answer = answer_locally(
        ChatRequest(
            message=f"[Ngữ cảnh Form Copilot]\n{page}{current}",
            raw_input=case["question"],
        ),
        LocalAgentSettings(screening_form_enabled=True),
        SimpleNamespace(list_benchmarks=lambda: [
            ShelfLocalBenchmark(version=v, split="dev", suites=["E01", "E02"], unsupported=["E03"])
            for v in ("v1", "v2")
        ]),
        SimpleNamespace(
            list_models=lambda **_: [SimpleNamespace(id=model, path="fixture")
                                    for model in ("run-001/020000", "run-0011/004000")],
            get_job=lambda job_id: source_job if job_id == source_id and source != "missing" else None,
            get_run=lambda _: SimpleNamespace(models=[
                SimpleNamespace(id="run-0011/004000", checkpoint="004000", path="fixture",
                                hidden=False, status="final", robot_id="franka_fr3"),
            ]),
        ),
    )
    assert answer.action == case["action"], answer.response
    if case["action"] == "read":
        url = urlsplit(answer.form_patch["suggest_href"])
        values = parse_qs(url.query)
        assert url.path == "/validate/noise-dev" and url.fragment == "run-h"
        assert values["model"] == [case.get("model", "run-001/020000")]
        assert values["version"] == [case.get("version", "v2")]
        assert values["suites"] == [case["suites"]]
        assert values["trials"] == [case["trials"]]
        assert "Bạn có đồng ý" in answer.response
    else:
        assert not answer.form_patch
