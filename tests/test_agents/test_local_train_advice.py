"""Check the advice capability using a frozen, write-free Studio fixture."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.local_agent.config import LocalAgentSettings
from src.local_agent.fallback import answer_locally
from src.models.schemas import ChatRequest
from src.models.shelf_local import FilterPreview, ShelfLocalResult


@pytest.fixture(autouse=True)
def advice_plan(local_plan):
    local_plan("training_advice")

CASE_DATA = json.loads(
    (Path(__file__).resolve().parents[2] / "tests/fixtures/local_agent/local_train_advice_mvp.json").read_text(encoding="utf-8"),
)
RANGES = {"visual": [30, 70], "spatial": [30, 70], "physical": [30, 70]}


def _sources(case):
    calls = []

    def get_model(model_id):
        assert model_id == CASE_DATA["checkpoint"]
        calls.append("checkpoint")
        return SimpleNamespace(
            model=SimpleNamespace(
                id=model_id, dataset_id=CASE_DATA["dataset"], model_type="smolvla", robot_id="franka_fr3",
                state_dim=8, action_dim=8, cameras=["front", "wrist"],
            ),
            run=SimpleNamespace(batch_size=8),
        )

    def get_dataset(dataset_id):
        assert dataset_id == CASE_DATA["dataset"]
        calls.append("dataset")
        return SimpleNamespace(
            id=dataset_id, path="fixture", split="train", task_id="shelfpicking_local_data", status="ok", episodes=1727,
            robot_id="franka_fr3", data_check=SimpleNamespace(status="pass"), cameras=["front", "wrist"],
            state_dim=7 if case == "bad_dataset" else 8, action_dim=8,
        )

    def results(version, split, model_id, threshold):
        assert (version, split, model_id) == (CASE_DATA["version"], "dev", CASE_DATA["checkpoint"])
        calls.append("eval")
        fc = "FC04" if case == "other_failure" else "FC02"
        return ShelfLocalResult(
            key={"train_ranges": RANGES}, groups={}, fc_total={},
            suites=[
                {"suite": "E01", "state": "weak", "k": 2, "n": 10,
                 "top_fc": fc, "fc": {fc: {"count": 7, "measured_n": 10}}},
            ] if case != "no_eval" else [],
        )

    def filter_preview(req):
        assert req.dataset_id == CASE_DATA["dataset"] and req.ranges == RANGES
        calls.append("preview")
        return FilterPreview(
            dataset_id=req.dataset_id, has_dr=True, ranges=RANGES, total=1727, known=1727,
            available=1073, ok=True, val_target=20,
            gap={"visual": 5, "physical": 5, "spatial": 5},
            phases={"profile": [{"phase": "squeeze", "frame_share": 0.09}]} if case != "no_phase" else None,
        )

    return (
        SimpleNamespace(
            results=results, filter_preview=filter_preview,
            list_benchmarks=lambda: [SimpleNamespace(split="dev", version="v2", illustrative=False)],
        ),
        SimpleNamespace(
            list_models=lambda **_: [SimpleNamespace(id=CASE_DATA["checkpoint"], path="fixture")],
            get_model=get_model, get_dataset=get_dataset,
        ),
        calls,
    )


@pytest.mark.parametrize("case", CASE_DATA["cases"], ids=lambda case: case["id"])
def test_train_advice_cases(case, monkeypatch):
    monkeypatch.setattr(
        "src.local_agent.train_advice.get_settings",
        lambda: SimpleNamespace(studio_train_max_steps=200000, studio_train_max_batch=64, demo_mode=False),
    )
    service, reader, calls = _sources(case["fixture"])
    context = (
        "[Ngữ cảnh Form Copilot]\nCheckpoint: run-001/020000 · bộ kịch bản v2 / dev · ngưỡng 0.8"
        if case["fixture"] != "no_checkpoint" else
        "[Ngữ cảnh Form Copilot]\nTrang hiện tại user đang xem: /validate"
    )
    answer = answer_locally(
        ChatRequest(message=context, raw_input=case["question"]),
        LocalAgentSettings(train_advice_enabled=True), service, reader,
    )
    assert case["contains"] in answer.response
    assert bool(answer.form_patch) is case["patch"]
    if case["patch"]:
        assert calls == ["eval", "checkpoint", "dataset", "preview"]
        assert answer.form_patch == {
            "copilot_mode": "train", "robot_id": "franka_fr3", "model_type": "smolvla",
            "init_model_id": CASE_DATA["checkpoint"], "dataset_id": CASE_DATA["dataset"],
            "steps": 4000, "batch_size": 8, "filter_enabled": True, "filter_ranges": RANGES,
            "filter_gap": {"visual": 5, "physical": 5, "spatial": 5}, "phase_preset": "sqrt",
        }
    if case["fixture"] in {"no_checkpoint", "valid"} and not case["patch"] and case["id"] != "train-08":
        assert not calls


@pytest.mark.parametrize(
    ("message", "fixture", "opens_train"),
    [
        ("Mở form train lại cho checkpoint này", "valid", True),
        ("Mở form train lại cho checkpoint này", "no_eval", False),
        ("Đề xuất train lại nhưng đừng mở form train", "valid", False),
    ],
)
def test_train_form_navigation_requires_an_explicit_request_and_a_valid_proposal(
    message, fixture, opens_train, monkeypatch,
):
    monkeypatch.setattr(
        "src.local_agent.train_advice.get_settings",
        lambda: SimpleNamespace(studio_train_max_steps=200000, studio_train_max_batch=64, demo_mode=False),
    )
    service, reader, calls = _sources(fixture)
    answer = answer_locally(
        ChatRequest(
            message="[Ngữ cảnh Form Copilot]\nCheckpoint: run-001/020000 · bộ kịch bản v2 / dev · ngưỡng 0.8",
            raw_input=message,
        ),
        LocalAgentSettings(train_advice_enabled=True), service, reader,
    )
    assert answer.form_patch.get("suggest_href") == ("/train" if opens_train else None)
    assert bool(answer.form_patch) is (fixture == "valid")
    assert calls == (["eval", "checkpoint", "dataset", "preview"] if fixture == "valid" else ["eval"])
