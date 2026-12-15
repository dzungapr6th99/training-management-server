"""Kiểm tra tool huấn luyện (`train_policy`) và kiểm tra checkpoint (`start_checkpoint_check`)."""

from __future__ import annotations

import json

import pytest

from src.agents.tools import RISKY_TOOL_NAMES, TOOL_REGISTRY
from src.agents.tools.workflow_tools import (
    reset_workflow_services,
    set_workflow_services,
    start_checkpoint_check,
    train_policy,
)
from src.models.flow import CiPipelineResponse, CiStageResult


def test_workflow_tools_registered_and_risky():
    for name in ("train_policy", "start_checkpoint_check"):
        assert name in TOOL_REGISTRY
        assert name in RISKY_TOOL_NAMES


def test_workflow_tools_require_services():
    reset_workflow_services()
    with pytest.raises(RuntimeError, match="JobRunner"):
        train_policy.invoke({"dataset_id": "franka_shelf_v1", "run_name": "run_v1"})
    with pytest.raises(RuntimeError, match="CiPipeline"):
        start_checkpoint_check.invoke({"model_id": "act_v1/010000"})


def test_workflow_tools_submit_train_and_run_the_ci_pipeline():
    calls = {}

    class FakeRunner:
        def submit_train(self, **kw):
            calls["train"] = kw
            return 42

    class FakeCi:
        def run(self, req):
            calls["ci"] = req.model_dump()
            return CiPipelineResponse(
                model_id=req.model_id,
                static_check=CiStageResult(status="passed"),
                noise_check=CiStageResult(status="queued", job_id=43),
                jetson_check=CiStageResult(status="skipped"),
            )

    set_workflow_services(job_runner=FakeRunner(), ci_pipeline=FakeCi())
    try:
        t_out = json.loads(train_policy.invoke({
            "dataset_id": "franka_shelf_v1",
            "model_type": "smolvla",
            "run_name": "smol_v1",
            "steps": 5000,
        }))
        assert t_out["job_id"] == 42 and calls["train"]["model_type"] == "smolvla"

        s_out = json.loads(start_checkpoint_check.invoke({"model_id": "smol_v1/005000", "benchmark": "v2"}))
        assert s_out["noise_check"]["job_id"] == 43
        assert calls["ci"] == {"model_id": "smol_v1/005000", "benchmark": "v2", "early_stop_e01": True}
        start_checkpoint_check.invoke({"model_id": "m", "early_stop_e01": False})
        assert calls["ci"]["early_stop_e01"] is False and calls["ci"]["benchmark"] == "v1"
    finally:
        reset_workflow_services()
