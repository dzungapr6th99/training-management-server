"""Frozen trial evidence sourced from the E01 Dev screening."""

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.local_agent.config import LocalAgentSettings
from src.local_agent.eval_summary import EvalQuestion
from src.local_agent.fallback import answer_locally
from src.local_agent.trial_tool import answer_trial, close_distance_cm
from src.models.schemas import ChatRequest

CASE_DATA = json.loads(
    (Path(__file__).resolve().parents[2] / "tests/fixtures/local_agent/local_trial_detail_mvp.json").read_text(encoding="utf-8"),
)
TRIAL = {
    "scenario": CASE_DATA["scenario"], "suite": "E01", "target": "wood block", "success": False,
    "stage": "handoff", "closed_in_shelf": True, "held_target_in_shelf": False, "extracted_target": False,
    "fc": {"FC02": True, "FC04": True, "FC06": True, "FC08": True},
    "fc_detail": {"FC02": {"close_t": 7.3}},
    "telemetry": {
        "t": [7.3], "tip_pos": [[0.5435, 0.037, 0.8901]], "target_pos": [[0.6102, -0.1234, 0.85]],
    },
}


class FixtureService:
    def __init__(self, duplicate=False):
        self.calls = []
        self.records = [(CASE_DATA["run_id"], TRIAL)]
        if duplicate:
            self.records.append(("20261204-140000-extend", {k: v for k, v in TRIAL.items() if k != "telemetry"}))

    def dev_trial_records(self, version, model):
        self.calls.append((version, model))
        return self.records


@pytest.mark.parametrize("case", CASE_DATA["cases"], ids=lambda case: case["id"])
def test_trial_cases(case):
    service = FixtureService(case.get("duplicate", False))
    context = {} if case.get("no_checkpoint") else {"model_id": CASE_DATA["checkpoint"], "version": CASE_DATA["version"]}
    result = answer_trial(
        EvalQuestion(message=case["message"], context=context),
        [CASE_DATA["checkpoint"]], CASE_DATA["version"], service,
        lambda *_: (),
    )
    assert result.action == case["action"]
    assert result.scenario == case.get("scenario")
    assert all(assertion in result.response for assertion in case["must"]), result.response
    expected_calls = [(CASE_DATA["version"], CASE_DATA["checkpoint"])] if case["id"] in {
        "trial-01", "trial-02", "trial-04", "trial-05", "trial-06", "trial-07",
    } else []
    assert service.calls == expected_calls


@pytest.mark.parametrize("broken", ["far_timestamp", "missing_position", "nonfinite"])
def test_distance_requires_paired_finite_positions_at_event(broken):
    trial = deepcopy(TRIAL)
    if broken == "far_timestamp":
        trial["telemetry"]["t"] = [7.5]
    elif broken == "missing_position":
        trial["telemetry"]["tip_pos"] = []
    else:
        trial["telemetry"]["target_pos"][0][0] = float("nan")
    assert close_distance_cm(trial) is None


@pytest.mark.parametrize(("eval_enabled", "trial_enabled"), [(False, False), (True, False), (True, True)])
def test_unified_eval_reads_trial_distance_when_eval_is_enabled(local_plan, eval_enabled, trial_enabled):
    service = FixtureService()
    service.list_benchmarks = lambda: [SimpleNamespace(split="dev", version="v2", illustrative=False)]
    reader = SimpleNamespace(list_models=lambda **_: [SimpleNamespace(id=CASE_DATA["checkpoint"], path="fixture")])
    local_plan("evaluation", "distance")
    request = ChatRequest(
        message="Xem E01-dev-7 của run-001/020000 lúc đóng kẹp cách vật bao xa?",
    )
    answer = answer_locally(
        request, LocalAgentSettings(eval_summary_enabled=eval_enabled, eval_compare_enabled=False,
                                    trial_detail_enabled=trial_enabled), service, reader,
    )
    if eval_enabled:
        assert answer.used_local_model
        assert answer.tool_calls == ["shelf_local.dev_trial_records"]
        assert "17.8 cm" in answer.response
    else:
        assert answer.action == "unsupported"
        assert not service.calls
