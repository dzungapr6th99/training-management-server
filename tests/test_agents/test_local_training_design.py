"""Regression checks for explicit overrides and stale training approvals; no LLM/job execution."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.local_agent.training_design import engine
from src.local_agent.training_design.interpreter import numbers
from src.models.auth import DEMO_DISABLED
from src.models.schemas import ChatRequest
from src.models.shelf_local import FilterPreview


@pytest.mark.parametrize("message", [
    "40000 step", "số bước lên 40000", "steps 40.000", "40,000 steps", "40k step",
    "20000 steps, đổi thành 40000 steps",
])
def test_requested_step_count_is_not_silently_inherited(message):
    assert numbers(message)["steps"] == 40000


def test_checkpoint_override_reaches_form_and_submit_body_and_expires_previous_approval(monkeypatch):
    monkeypatch.setattr(engine, "interpret", lambda *_: {
        "intent": "update", "task": "", "conditions": [], "continuation": True, "preserve": True,
    })
    monkeypatch.setattr(engine, "read_source", lambda *_args, **_kwargs: {
        "task_id": "shelfpicking_local_data", "missing": [],
        "values": {"init_model_id": "run-001/020000", "dataset_id": "ds", "model_type": "smolvla",
                   "steps": 20000, "batch_size": 8, "lr": 1e-4},
    })
    monkeypatch.setattr(engine, "get_settings", lambda: SimpleNamespace(
        studio_train_max_steps=200000, studio_train_max_batch=64,
    ))
    model = SimpleNamespace(path="fixture", robot_id="franka_fr3", model_type="smolvla",
                            state_dim=8, action_dim=8, cameras=["front"])
    dataset = SimpleNamespace(id="ds", task_id="shelfpicking_local_data", robot_id="franka_fr3",
                              path="fixture", status="ok", split="train", episodes=100, n_tasks=2,
                              data_check=SimpleNamespace(status="pass"), state_dim=8, action_dim=8,
                              cameras=["front"])
    reader = SimpleNamespace(
        list_tasks=lambda: [SimpleNamespace(id="shelfpicking_local_data", robot_id="franka_fr3")],
        list_datasets=lambda: [dataset], get_model=lambda _: SimpleNamespace(model=model),
    )
    service = SimpleNamespace(
        filter_preview=lambda _: FilterPreview(dataset_id="ds", has_dr=False, ranges={}, total=100,
                                               known=0, available=100, ok=True, val_target=0,
                                               train_episodes=90, val_episodes=10),
        jobs=SimpleNamespace(check_dataset_data=Mock(), build_train=Mock()), submit_train_job=Mock(),
    )
    request = ChatRequest(session_id="override-steps", message="Train tiếp run-001/020000, 40000 step giữ nguyên")
    first = engine.answer(request, None, reader, service)
    assert first.action == "read", first.response
    patch = first.form_patch["train_design"]["patch"]
    assert patch["steps"] == first.pending_action["args"]["steps"] == 40000
    assert patch["init_model_id"] == first.pending_action["args"]["init_model_id"] == "run-001/020000"
    service.submit_train_job.assert_not_called()
    old_token = first.pending_action["proposal_id"]
    second = engine.answer(request.model_copy(update={"message": "đổi số bước lên 6000"}), None, reader, service)
    assert second.pending_action["args"]["steps"] == 6000
    assert second.pending_action["proposal_id"] != old_token
    stale = engine.resume(request.session_id, "approve:" + old_token, reader, service)
    assert stale.action == "clarify"
    service.submit_train_job.assert_not_called()


@pytest.mark.parametrize("demo", [True, False])
def test_chat_approval_of_a_train_job_follows_demo_rule(monkeypatch, tmp_path, demo):
    """Bản demo chặn POST /shelf-local/jobs/train; duyệt đề xuất train qua chat cũng không queue job (review PR #86)."""
    monkeypatch.setenv("LOCAL_AGENT_DRAFT_DIR", str(tmp_path))
    monkeypatch.setattr(engine, "interpret", lambda *_: {
        "intent": "update", "task": "", "conditions": [], "continuation": True, "preserve": True,
    })
    monkeypatch.setattr(engine, "read_source", lambda *_args, **_kwargs: {
        "task_id": "shelfpicking_local_data", "missing": [],
        "values": {"init_model_id": "run-001/020000", "dataset_id": "ds", "model_type": "smolvla",
                   "steps": 2000, "batch_size": 8, "lr": 1e-4},
    })
    monkeypatch.setattr(engine, "get_settings", lambda: SimpleNamespace(
        studio_train_max_steps=200000, studio_train_max_batch=64, demo_mode=demo,
    ))
    model = SimpleNamespace(path="fixture", robot_id="franka_fr3", model_type="smolvla",
                            state_dim=8, action_dim=8, cameras=["front"])
    dataset = SimpleNamespace(id="ds", task_id="shelfpicking_local_data", robot_id="franka_fr3",
                              path="fixture", status="ok", split="train", episodes=100, n_tasks=2,
                              data_check=SimpleNamespace(status="pass"), state_dim=8, action_dim=8,
                              cameras=["front"])
    reader = SimpleNamespace(
        list_tasks=lambda: [SimpleNamespace(id="shelfpicking_local_data", robot_id="franka_fr3")],
        list_datasets=lambda: [dataset], get_model=lambda _: SimpleNamespace(model=model),
    )
    service = SimpleNamespace(
        filter_preview=lambda _: FilterPreview(dataset_id="ds", has_dr=False, ranges={}, total=100,
                                               known=0, available=100, ok=True, val_target=0,
                                               train_episodes=90, val_episodes=10),
        jobs=SimpleNamespace(check_dataset_data=Mock(), build_train=Mock()), submit_train_job=Mock(return_value=9),
    )
    request = ChatRequest(session_id="demo-train", message="Train tiếp run-001/020000, giữ nguyên")
    proposal = engine.answer(request, None, reader, service)
    assert proposal.action == "read", proposal.response
    out = engine.resume(request.session_id, "approve:" + proposal.pending_action["proposal_id"], reader, service)
    assert service.submit_train_job.called is not demo
    if demo:
        assert DEMO_DISABLED in out.response
