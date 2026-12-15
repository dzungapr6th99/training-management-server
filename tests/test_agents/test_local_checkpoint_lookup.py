import json
from types import SimpleNamespace

import httpx
import pytest

from src.local_agent.checkpoint_lookup import edit_distance, find_similar_checkpoints
from src.local_agent.config import LocalAgentSettings
from src.local_agent.eval_summary import EvalAnswer
from src.local_agent.fallback import eval_question, run_eval_fallback
from src.local_agent.history import recent_history
from src.local_agent.ollama import select_sections
from src.local_agent.trace import write_trace
from src.models.schemas import ChatRequest

CATALOG = ["run-001/010000", "run-001/020000", "run-0011/004000"]


@pytest.mark.parametrize(("left", "right"), [("2000", "20000"), ("20000", "2000"), ("2000", "1000")])
def test_edit_distance(left, right):
    assert edit_distance(left, right) == 1


def test_checkpoint_distance_prefers_same_run_and_a_close_step():
    assert find_similar_checkpoints("run-001/2000", CATALOG)[0] == "run-001/020000"
    assert find_similar_checkpoints("foreign-run/123456", CATALOG) == []


def test_unknown_code_asks_confirmation_without_reading_eval(monkeypatch):
    reader = SimpleNamespace(list_models=lambda **_: [SimpleNamespace(id=id, path="fixture") for id in CATALOG])
    calls = []

    def rank(_settings, code, candidates, history):
        calls.append((code, candidates, history))
        return candidates, True

    monkeypatch.setattr("src.local_agent.fallback.rank_checkpoint_suggestions", rank)
    query = eval_question(ChatRequest(
        message=(
            "Lịch sử hội thoại:\nUser: Xem lỗi E01\nAgent: Hãy chọn checkpoint.\n\n"
            "Tin nhắn mới của User: model run 001/2000 bị làm sao"
        ),
        raw_input="model run 001/2000 bị làm sao",
    ))
    assert query is not None
    answer = run_eval_fallback(
        query, LocalAgentSettings(checkpoint_repair_enabled=True),
        SimpleNamespace(list_benchmarks=lambda: []), reader,
    )
    assert answer.action == "clarify"
    assert answer.target is None
    assert answer.tool_calls == ["find_similar_checkpoints"]
    assert answer.checkpoint_candidates[0] == "run-001/020000"
    assert len(calls) == 1 and calls[0][2][-1]["role"] == "assistant"


def test_history_bounds_turns_and_does_not_include_current_request():
    history = "\n".join(f"{'User' if i % 2 == 0 else 'Agent'}: {i} " + "a" * 500 for i in range(10))
    message = f"[Ngữ cảnh Form Copilot]\nCheckpoint khác\n\nLịch sử hội thoại:\n{history}\n\nTin nhắn mới của User: current"
    turns = recent_history(message)
    assert len(turns) == 6
    assert turns[0]["text"].startswith("4 ")
    assert turns[-1]["text"].startswith("9 ")
    assert all(len(turn["text"]) <= 240 and "current" not in turn["text"] for turn in turns)


def test_prompt_keeps_current_evidence_and_recent_history(monkeypatch):
    captured = []

    def post(url, *, json, timeout):
        captured.append(json)
        return httpx.Response(
            200, request=httpx.Request("POST", url),
            json={"message": {"content": '{"scope":"answer","sections":["scores"]}'}},
        )

    monkeypatch.setattr("src.local_agent.ollama.httpx.post", post)
    history = [{"role": "user", "text": f"Turn {i} " + "a" * 230} for i in range(6)]
    result = select_sections(LocalAgentSettings(context_tokens=1024), "Current", {"scores": "E01: 2/10"}, history=history)
    payload = json.loads(captured[0]["messages"][1]["content"])
    assert result == ("scores",)
    assert payload["sections"]["scores"] == "E01: 2/10"
    assert payload["question"] == "Current"
    assert payload["history"][-1] == history[-1]
    assert history[0] not in payload["history"]


def test_trace_contains_metadata_but_not_raw_session_or_answer(monkeypatch, tmp_path):
    path = tmp_path / "trace.jsonl"
    monkeypatch.setattr("src.local_agent.trace.TRACE_PATH", path)
    write_trace(
        "raw-session", "APITimeoutError",
        EvalAnswer(action="clarify", response="raw text", tool_calls=["find_similar_checkpoints"]), 23,
    )
    row = path.read_text(encoding="utf-8")
    assert "find_similar_checkpoints" in row
    assert "APITimeoutError" in row
    assert "raw-session" not in row and "raw text" not in row
