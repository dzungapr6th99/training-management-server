"""Bản demo: duyệt qua chat (copilot và local agent) theo đúng luật của route API, không mở được job GPU (review PR #86)."""

import asyncio
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.agents.nodes.act_node import act_node
from src.agents.tools import demo_guard
from src.local_agent import approvals
from src.models.auth import DEMO_DISABLED, DEMO_HEAVY


def _settings(monkeypatch, module, demo: bool) -> None:
    monkeypatch.setattr(module, "get_settings", lambda: SimpleNamespace(demo_mode=demo))


@pytest.mark.parametrize(("tool", "args", "blocked"), [
    ("generate_shelf_dataset", {}, DEMO_DISABLED),
    ("generate_orca_dataset", {}, DEMO_DISABLED),
    ("rerun_shelf_local_eval", {"model_id": "m/1"}, DEMO_DISABLED),
    ("train_shelf_local", {"dataset_id": "shelf_local_x"}, DEMO_DISABLED),
    ("train_policy", {"dataset_id": "d"}, DEMO_HEAVY),  # mặc định 10000 bước: quá mức Thử nhanh
    ("train_policy", {"dataset_id": "d", "steps": 2000, "batch_size": 8}, None),
    ("start_checkpoint_check", {"model_id": "m/1"}, None),  # POST /pipeline/ci không chặn trên demo
])
def test_demo_precheck_follows_the_matching_api_rule(monkeypatch, tool, args, blocked):
    _settings(monkeypatch, demo_guard, True)
    reason = demo_guard.demo_precheck(tool, args)
    assert (reason or "").startswith(blocked) if blocked else reason is None
    _settings(monkeypatch, demo_guard, False)
    assert demo_guard.demo_precheck(tool, args) is None


def test_act_does_not_ask_approval_for_a_job_demo_would_refuse(monkeypatch):
    _settings(monkeypatch, demo_guard, True)
    state = {"last_decision": {"tool_name": "train_shelf_local", "tool_args": {"dataset_id": "shelf_local_x"}},
             "tool_trace": []}
    out = asyncio.run(act_node(state))
    assert out["pending_action"] is None
    assert out["tool_trace"][-1]["output"].startswith("TOOL_ERROR") and DEMO_DISABLED in out["tool_trace"][-1]["output"]


@pytest.mark.parametrize(("demo", "submitted"), [(True, False), (False, True)])
def test_local_screening_approval_respects_demo(monkeypatch, tmp_path, demo, submitted):
    monkeypatch.setenv("LOCAL_AGENT_DRAFT_DIR", str(tmp_path))
    _settings(monkeypatch, approvals, demo)
    proposal = approvals.propose("s1", "/validate/noise-dev?model=m/1&version=v1&trials=5&suites=E01", owner="o")
    service = SimpleNamespace(submit_screening=Mock(return_value=SimpleNamespace(id=7)))
    out = approvals.resume("s1", "approve:" + proposal["proposal_id"], service, owner="o")
    assert service.submit_screening.called is submitted
    assert out["state"] == ("submitted" if submitted else "blocked")
    if not submitted:
        # Đề xuất đã xử lý: duyệt lại cũng không gửi job.
        again = approvals.resume("s1", "approve:" + proposal["proposal_id"], service, owner="o")
        assert again["state"] == "blocked" and not service.submit_screening.called
