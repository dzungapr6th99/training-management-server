from types import SimpleNamespace

import pytest

from src.local_agent.config import LocalAgentSettings
from src.local_agent.fallback import answer_locally
from src.models.schemas import ChatRequest


@pytest.fixture
def source(local_plan):
    current, parent, alternative, outside = "run-002/010000", "run-001/020000", "run-003/010000", "other-robot/010000"
    local_plan("evaluation", "comparison", "failures")

    def result(suite, success, failures):
        return {"suites": [{
            "suite": suite, "k": success, "n": 10, "rate": success / 10, "state": "weak",
            "lo": 0.1, "hi": 0.8, "top_fc": "FC02", "fc": {"FC02": {"count": failures, "measured_n": 10}},
        }]}

    results = {
        current: result("E01", 6, 3), parent: result("E01", 2, 7), alternative: result("E01", 4, 5),
        outside: result("E01", 5, 4),
    }
    parents = {current: parent}
    reads = []

    def pooled(version, split, model, threshold):
        assert (version, split, threshold) == ("v2", "dev", 0.8)
        reads.append(model)
        return results[model]

    service = SimpleNamespace(
        pooled=pooled, parent_of=parents.get,
        list_runs=lambda *_: [
            SimpleNamespace(model_id=model, status="done", threshold=0.8,
                            summary={"by_suite": {row["suite"]: row for row in res["suites"]}})
            for model, res in results.items()
        ],
    )

    def list_models(*, robot):
        assert robot == "franka_fr3"
        return [SimpleNamespace(id=model, path="fixture") for model in results if model != outside]

    def ask(message, *, history=""):
        return answer_locally(
            ChatRequest(
                message=f"[Ngữ cảnh Form Copilot]\nCheckpoint: {current} · bộ kịch bản v2 / dev · ngưỡng 0.8"
                + (f"\n\nLịch sử hội thoại:\n{history}\n\nTin nhắn mới của User: {message}" if history else ""),
                raw_input=message, session_id="s1",  # a follow-up reads history from this session's workspace
            ),
            LocalAgentSettings(eval_summary_enabled=True, eval_compare_enabled=True),
            service, SimpleNamespace(list_models=list_models),
        )

    return SimpleNamespace(ask=ask, results=results, parents=parents, reads=reads,
                           current=current, parent=parent, alternative=alternative, outside=outside)


def test_compares_parent_at_requested_suite(source):
    answer = source.ask("Bản này có bớt hụt gắp so với checkpoint gốc ở E01 không?")
    assert answer.base_model_id == source.parent
    assert answer.target.suite == "E01"
    assert "7/10 → 3/10" in answer.response
    assert source.reads == [source.current, source.parent]


def test_two_explicit_models_do_not_have_to_be_related(source):
    answer = source.ask(f"So sánh lỗi FC02 của {source.current} với {source.alternative} ở E01")
    assert answer.base_model_id == source.alternative
    assert "5/10 → 3/10" in answer.response
    assert source.reads == [source.current, source.alternative]


def test_suggests_alternative_and_applies_confirmation_to_original_question(source):
    source.parents.clear()
    source.results[source.parent]["suites"][0]["suite"] = "E02"
    question = "Bản này hụt gắp ít hơn checkpoint trước ở E01 không?"
    first = source.ask(question)
    assert first.action == "clarify"
    assert source.alternative in first.response
    assert source.parent not in first.response
    assert source.outside not in first.response
    answer = source.ask(source.alternative, history=f"User: {question}\nAgent: {first.response}")
    assert answer.base_model_id == source.alternative
    assert "5/10 → 3/10" in answer.response


def test_reports_when_no_alternative_has_the_required_eval(source):
    source.parents.clear()
    for model in (source.parent, source.alternative):
        source.results[model]["suites"][0]["suite"] = "E02"
    answer = source.ask("So sánh với checkpoint cha ở E01")
    assert "Không tìm được checkpoint cùng task và robot" in answer.response
    assert source.reads == [source.current]


def test_does_not_substitute_an_explicit_checkpoint_missing_the_suite(source):
    source.results[source.alternative]["suites"][0]["suite"] = "E02"
    answer = source.ask(f"Bản này thế nào so với {source.alternative} ở E01?")
    assert answer.base_model_id == source.alternative
    assert f"{source.alternative} chưa có kết quả" in answer.response
    assert "find_comparable_checkpoints" not in answer.tool_calls
