"""Kiểm tra tool sinh dataset cho LLM agent (`generate_shelf_dataset`, `generate_orca_dataset`)."""

from __future__ import annotations

import json

import pytest

from src.agents.tools import RISKY_TOOL_NAMES, TOOL_REGISTRY
from src.agents.tools.dataset_tools import generate_orca_dataset, generate_shelf_dataset, set_flow_service
from tests.test_services.test_flow_jobs import FakeGate1, make  # noqa: F401


def test_dataset_tools_registered_and_marked_risky():
    assert "generate_shelf_dataset" in TOOL_REGISTRY
    assert "generate_orca_dataset" in TOOL_REGISTRY
    assert "generate_shelf_dataset" in RISKY_TOOL_NAMES
    assert "generate_orca_dataset" in RISKY_TOOL_NAMES


def test_dataset_tools_require_flow_service():
    set_flow_service(None)
    with pytest.raises(RuntimeError, match="FlowService"):
        generate_shelf_dataset.invoke({"name": "demo_v1"})


def test_llm_reason_normalizes_local_model_quirks(monkeypatch):
    import asyncio

    from src.agents.nodes import reason_node

    class FakeStructured:
        def __init__(self, payload):
            self.payload = payload

        async def ainvoke(self, _prompt):
            return dict(self.payload)

    class FakeLLM:
        def __init__(self, payload):
            self.payload = payload

        def with_structured_output(self, _schema):
            return FakeStructured(self.payload)

    # Case 1: action="final" kèm tool_name=""
    monkeypatch.setattr(reason_node, "get_llm", lambda _t: FakeLLM({
        "thought": "Hỏi lại user",
        "action": "final",
        "tool_name": "",
        "tool_args": {},
        "enough_data": True,
        "final_answer": "Bạn muốn dùng robot nào?",
    }))
    d1 = asyncio.run(reason_node.llm_reason({"query": "sinh dataset"}))
    assert d1.action == "final" and d1.tool_name is None and d1.final_answer == "Bạn muốn dùng robot nào?"

    # Case 2: action="final" nhưng final_answer=None -> lấy thought
    monkeypatch.setattr(reason_node, "get_llm", lambda _t: FakeLLM({
        "thought": "Bạn muốn sinh dataset cho robot nào?",
        "action": "final",
        "tool_name": "none",
        "tool_args": {},
        "enough_data": True,
        "final_answer": None,
    }))
    d2 = asyncio.run(reason_node.llm_reason({"query": "sinh data"}))
    assert d2.action == "final" and d2.tool_name is None and d2.final_answer == "Bạn muốn sinh dataset cho robot nào?"


def test_dataset_tools_submit_jobs(make):  # noqa: F811
    svc, jobs, _ = make()
    set_flow_service(svc)
    try:
        out_shelf = json.loads(
            generate_shelf_dataset.invoke({
                "name": "llm_v1",
                "demos": 120,
                "seed_range": "train",
                "visual_lo": 30,
                "visual_hi": 70,
                "preset": "custom",
            })
        )
        assert out_shelf["result"] == "datasets/lerobot/franka_shelf_llm_v1"
        assert jobs.jobs[-1]["type"] == "generate"
        assert jobs.jobs[-1]["params"]["task_id"] == "franka_shelf_pick"
        assert jobs.jobs[-1]["params"]["episodes"] == 120

        out_orca = json.loads(
            generate_orca_dataset.invoke({
                "task_id": "dual_orca_shop",
                "set_name": "llm_shop_v1",
                "clean": 50,
                "dart": 25,
                "seed_range": "validation",
                "randomize": True,
            })
        )
        assert out_orca["result"] == "datasets/lerobot/dual_orca_pick_llm_shop_v1_all"
        assert jobs.jobs[-1]["type"] == "generate"
        assert jobs.jobs[-1]["params"]["seed_range"] == "validation"
    finally:
        set_flow_service(None)


def test_search_datasets_reads_real_fields_and_marks_failed_data_check(monkeypatch):
    """Bắt lỗi cũ: tool đọc `d.notes` / `d.blocked`, hai trường không có trên DatasetSummary -> TOOL_ERROR mọi lần gọi."""
    from src.agents.tools import dataset_tools
    from src.models.training import DataCheck, DatasetSummary

    class Repo:
        def list_datasets(self, robot=None, task=None, include_old=True):
            return [
                DatasetSummary(id="sim-gen-v3", robot_id="franka_fr3", task_id="franka_shelf_pick", split="train",
                               note="sinh bằng preset tiêu chuẩn"),
                DatasetSummary(id="real-ep-600", robot_id="franka_fr3", split="validation",
                               data_check=DataCheck(status="fail", label="lệch", reason="stats lệch")),
            ]

    monkeypatch.setattr(dataset_tools, "_dataset_repo", Repo())

    out = json.loads(dataset_tools.search_datasets.invoke({}))
    assert out["total"] == 2
    assert {d["id"]: d["blocked"] for d in out["datasets"]} == {"sim-gen-v3": False, "real-ep-600": True}
    by_note = json.loads(dataset_tools.search_datasets.invoke({"keyword": "preset"}))
    assert [d["id"] for d in by_note["datasets"]] == ["sim-gen-v3"]  # từ khóa tìm cả trong ghi chú
