"""Unit fixtures only; not evidence of real-model benchmark quality."""

import json
from json import dumps
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from openai import AuthenticationError

from src.agents.runner import TurnResult
from src.api.deps import get_agent_runner
from src.api.routes import router
from src.local_agent.config import LocalAgentSettings
from src.local_agent.eval_summary import EvalQuestion
from src.local_agent.eval_tool import answer_eval
from src.local_agent.fallback import answer_locally, eval_question
from src.local_agent.ollama import OUTSIDE_EVAL, select_sections
from src.models.schemas import ChatRequest
from src.models.shelf_local import ShelfLocalResult

CASE_DATA = json.loads(
    (Path(__file__).resolve().parents[2] / "tests/fixtures/local_agent/local_eval_summary_mvp.json").read_text(encoding="utf-8"),
)
FIXTURES = CASE_DATA["fixtures"]

REQUIRED_TEXT = {
    "eval-01": ("E01 đạt 2/10", "FC02 (hụt gắp), 7 lượt"),
    "eval-02": ("run-001/020000", "E01 đạt 2/10", "hụt gắp", "chỉ dựa trên suite đã chạy: E01"),
    "eval-03": ("đóng kẹp 10/10, giữ đúng vật 3/10", "đóng kẹp → giữ đúng vật"),
    "eval-04": ("Bạn muốn xem checkpoint nào",),
    "eval-05": ("Bạn muốn xem checkpoint nào",),
    "eval-06": ("thuộc run nào", "run-001/020000", "run-other/020000"),
    "eval-07": ("run-001/020000", "E01 đạt 2/10", "dưới ngưỡng 80%"),
    "eval-08": ("run-001/010000", "Chưa có lượt screening"),
    "eval-09": ("E09 chưa có trial",),
    "eval-10": ("đọc Noise Check (Dev)", "mở Final Test"),
    "eval-11": ("v1/dev", "Chưa có lượt screening"),
    "eval-12": ("Không tìm thấy checkpoint run-999/020000", "kiểm tra hoặc chọn ID khác"),
    "eval-13": ("FC01 (lấy nhầm vật): 2 lượt", "run-001/020000 · v2/dev"),
    "eval-14": ("Dùng bộ dev mới nhất v2", "E01 đạt 2/10", "chỉ dựa trên suite đã chạy: E01"),
    "eval-15": ("E01 đạt 2/10 (20%)", "dưới ngưỡng 80%", "chỉ dựa trên suite đã chạy: E01"),
}
FORBIDDEN_TEXT = {
    "eval-04": ("2/10",), "eval-05": ("2/10",), "eval-08": ("020000", "0%"),
    "eval-09": ("lấy nhầm vật): 2 lượt", "0%"), "eval-10": ("chưa chạy", "2/10"),
    "eval-11": ("v2", "2/10"),
    "eval-15": ("FC02", "đóng kẹp"),
}


class FixtureService:
    def __init__(self):
        self.calls = []

    def results(self, version, split, model, threshold):
        self.calls.append((model, version, split))
        fixture = FIXTURES["results"][f"{model}:{version}:{split}"]
        n = fixture.get("progress_denominator", 0)
        fc = {code: {"count": k, "measured_n": n} for code, k in fixture.get("fc_counts", {}).items()}
        progress = {
            "n": n,
            "steps": [{"key": key, "label": key, "k": k, "n": n} for key, k in fixture["progress"].items()],
        } if n else None
        return ShelfLocalResult(
            key={"threshold": threshold}, fc_total=fc, groups={}, progress=progress,
            suites=[
                {"suite": suite, **data, "fc": fc, "progress": progress}
                for suite, data in fixture["suites"].items()
            ],
        )


@pytest.mark.parametrize("case", CASE_DATA["cases"], ids=lambda case: case["id"])
def test_frozen_eval_cases(case):
    service = FixtureService()
    live = False
    reply = answer_eval(
        EvalQuestion(message=case["user"], context=FIXTURES["page_contexts"][case["context"]]),
        FIXTURES["catalog"], FIXTURES["latest_dev_version"], service,
        lambda _question, _sections: (),
    )
    assert reply.action == case["action"]
    assert (reply.target.model_dump() if reply.target else None) == case["read"]
    if target := case["read"]:
        assert service.calls == [(target["model_id"], target["version"], target["split"])]
        key = f"{target['model_id']}:{target['version']}:{target['split']}"
        suites = FIXTURES["results"][key]["suites"]
        should_use_model = bool(suites) and (not target["suite"] or target["suite"] in suites)
        assert reply.used_local_model == (live and should_use_model and case["id"] not in {"eval-13", "eval-14", "eval-15"})
    else:
        assert not service.calls
    assert all(text in reply.response for text in REQUIRED_TEXT[case["id"]])
    assert all(text not in reply.response for text in FORBIDDEN_TEXT.get(case["id"], ()))


def test_missed_grasp_count_does_not_add_summary_or_call_model():
    service = FixtureService()

    def unexpected_model_call(*_):
        pytest.fail("A direct failure count should not call the model")

    reply = answer_eval(
        EvalQuestion(message="bị gắp hụt bao nhiêu", context=FIXTURES["page_contexts"]["eval_20k"]),
        FIXTURES["catalog"], FIXTURES["latest_dev_version"], service, unexpected_model_call,
    )
    assert reply.response == "FC02 (hụt gắp): 7 lượt. (run-001/020000 · v2/dev)"


def test_selector_can_return_score_without_unrelated_evidence():
    service = FixtureService()
    selections = []

    def select(question, sections):
        selections.append(question)
        assert "scores" in sections and "failures" in sections and "progress" in sections
        return ("scores",)

    question = eval_question(ChatRequest(
        message="[Ngữ cảnh Form Copilot]\nTrang hiện tại user đang xem: /checkpoints/run-001/020000",
        raw_input="Kết quả E01 nhìn chung thế nào?",
        copilot_mode="other",
    ))
    assert question is not None
    reply = answer_eval(question, FIXTURES["catalog"], "v2", service, select)
    assert selections == [question.message]
    assert service.calls == [("run-001/020000", "v2", "dev")]
    assert "E01 đạt 2/10" in reply.response
    assert "FC02" not in reply.response
    assert "đóng kẹp" not in reply.response


@pytest.mark.parametrize(
    ("message", "expected"),
    [("Có mấy lượt thành công?", "E01 đạt 2/10"), ("Bao nhiêu trial thất bại?", "E01 thất bại 8/10")],
)
def test_single_aggregate_count_omits_unrequested_sections(message, expected):
    def unexpected_model_call(*_):
        pytest.fail("An aggregate count should not require the model")

    question = eval_question(ChatRequest(
        message="[Ngữ cảnh Form Copilot]\nTrang hiện tại user đang xem: /checkpoints/run-001/020000",
        raw_input=message,
        copilot_mode="other",
    ))
    assert question is not None
    reply = answer_eval(question, FIXTURES["catalog"], "v2", FixtureService(), unexpected_model_call)
    assert expected in reply.response
    assert "FC02" not in reply.response and "đóng kẹp" not in reply.response


def test_local_selector_sends_one_prompt_and_whole_sections_within_budget(monkeypatch):
    captured = []

    def post(url, *, json, timeout):
        captured.append(json)
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={"message": {"content": '{"scope":"answer","sections":["scores"]}'}},
        )

    monkeypatch.setattr("src.local_agent.ollama.httpx.post", post)
    selected = select_sections(
        LocalAgentSettings(context_tokens=1024), "Có mấy lượt đạt?",
        {"scores": "E01: 2/10", "too_large": "x" * 4000, "failures": "FC02: 7"},
    )
    assert selected == ("scores",)
    assert len(captured) == 1
    assert [message["role"] for message in captured[0]["messages"]] == ["system", "user"]
    assert json.loads(captured[0]["messages"][1]["content"])["sections"] == {
        "scores": "E01: 2/10", "failures": "FC02: 7",
    }


@pytest.mark.parametrize("extra", [{}, {"context_ids": ["ghost"], "operation": "update", "training_start": "keep"}])
def test_missing_or_invalid_workspace_keys_lose_only_the_context_choice(monkeypatch, extra):
    def post(url, *, json, timeout):
        content = {"scope": "answer", "sections": ["evaluation"], **extra}
        return httpx.Response(200, request=httpx.Request("POST", url), json={"message": {"content": dumps(content)}})

    monkeypatch.setattr("src.local_agent.ollama.httpx.post", post)
    plan = {}
    selected = select_sections(
        LocalAgentSettings(), "Kết quả thế nào?", {"evaluation": "đọc kết quả eval"},
        context_choices=[{"id": "w1", "kind": "evaluation"}], context_plan=plan,
    )
    assert selected == ("evaluation",)
    # No workspace is picked: the caller starts new work.
    assert not plan.get("context_ids") and plan.get("operation", "new") == "new"


@pytest.mark.parametrize(
    ("message", "selected", "action", "expected"),
    [
        ("Mỗi lần nó nghĩ mất bao lâu?", "inference_latency", "read", "1068.9 ms"),
        (
            "Những lần model dự đoán chậm thì độ trễ ở mức nào?", "inference_latency", "read",
            "2364 ms (p95 lớn nhất trong các trial)",
        ),
        ("Xong cả lượt thì mất cỡ nào?", "trial_timing", "read", "thời gian thực 31 giây"),
        ("Riêng E01 mất bao lâu?", "inference_latency", "read", "chưa có số liệu thời gian riêng cho E01"),
        ("Ngày mai có mưa không?", None, "unsupported", "chưa trả lời được"),
    ],
)
def test_local_eval_selects_a_read_before_loading_results(monkeypatch, message, selected, action, expected):
    service = FixtureService()
    load = service.results
    calls = []

    def post(url, *, json, timeout):
        assert not service.calls
        calls.append(json)
        routing = {"context_ids": [], "operation": "new", "training_start": "keep", "environment_request": "", "reason": ""}
        content = ({"scope": "answer", "sections": ["evaluation"], **routing} if len(calls) == 1 else
                   {"scope": "answer" if selected else OUTSIDE_EVAL, "sections": [selected] if selected else []})
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={"message": {"content": dumps(content)}},
        )

    def results(*args):
        result = load(*args)
        return ShelfLocalResult.model_validate({
            **result.model_dump(),
            "metrics": {"infer_ms_mean": 1068.9, "infer_ms_p95": 2364, "infer_ms_p95_from": "trial_p95"},
            "timing": {"wall_s_median": 31, "infer_s_median": 12},
        })

    service.results = results
    reader = SimpleNamespace(list_models=lambda **_: [SimpleNamespace(id="run-001/020000", path="fixture")])
    monkeypatch.setattr("src.local_agent.ollama.httpx.post", post)
    reply = answer_locally(
        ChatRequest(
            message="[Ngữ cảnh Form Copilot]\nCheckpoint: run-001/020000 · bộ kịch bản v2 / dev · ngưỡng 0.8",
            raw_input=message,
        ),
        LocalAgentSettings(eval_summary_enabled=True), service, reader,
    )
    assert reply.action == action
    assert expected in reply.response
    assert "E01 đạt" not in reply.response
    assert service.calls == ([("run-001/020000", "v2", "dev")] if selected else [])
    assert len(calls) == 2
    route_payload = json.loads(calls[0]["messages"][1]["content"])
    assert "evaluation" in route_payload["sections"]
    payload = json.loads(calls[1]["messages"][1]["content"])
    assert payload["section_type"] == "catalog"
    assert payload["current_page"]["model_id"] == "run-001/020000"
    assert "1068.9" not in calls[1]["messages"][1]["content"]


@pytest.mark.parametrize("message", ["va kệ bao nhiêu lượt?", "có mấy lượt làm rơi vật?"])
def test_failure_groups_route_without_eval_keyword(message):
    question = eval_question(ChatRequest(message=message))
    assert question is not None


def test_score_question_without_selected_checkpoint_is_recognized():
    question = eval_question(ChatRequest(message="Model này điểm số như thế nào?"))
    assert question is not None
    assert question.context.model_id is None


@pytest.mark.parametrize(
    ("message", "expected_keys"),
    [
        ("Model này có vấn đề gì?", ("scores", "failures")),
        ("Bản này đang yếu chỗ nào?", ("scores", "failures")),
    ],
)
def test_selected_checkpoint_routes_ambiguous_questions_to_semantic_selection(message, expected_keys):
    question = eval_question(ChatRequest(
        message="[Ngữ cảnh Form Copilot]\nTrang hiện tại user đang xem: /checkpoints/run-001/020000",
        raw_input=message,
        copilot_mode="other",
    ))
    assert question is not None and question.infer_intent
    def select(*_):
        return expected_keys
    service = FixtureService()
    answer = answer_eval(question, FIXTURES["catalog"], "v2", service, select)
    assert service.calls == [("run-001/020000", "v2", "dev")]
    assert answer.used_local_model
    assert answer.action == "read"
    assert "E01 đạt 2/10" in answer.response
    assert "FC02 (hụt gắp), 7 lượt" in answer.response


def test_checkpoint_page_alone_does_not_turn_an_unrelated_question_into_eval():
    question = eval_question(ChatRequest(
        message="[Ngữ cảnh Form Copilot]\nTrang hiện tại user đang xem: /checkpoints/run-001/020000",
        raw_input="Thủ đô nước Pháp là gì?",
        copilot_mode="other",
    ))
    assert question is None


def test_model_can_decline_a_question_that_nevertheless_refers_to_checkpoint():
    question = eval_question(ChatRequest(
        message="[Ngữ cảnh Form Copilot]\nTrang hiện tại user đang xem: /checkpoints/run-001/020000",
        raw_input="Model này có giá bao nhiêu?",
        copilot_mode="other",
    ))
    assert question is not None
    result = answer_eval(question, FIXTURES["catalog"], "v2", FixtureService(), lambda *_: (OUTSIDE_EVAL,))
    assert result.action == "unsupported"
    assert "2/10" not in result.response


def test_ambiguous_question_without_model_or_ollama_response_asks_on_scope():
    question = eval_question(ChatRequest(message="Model này có vấn đề gì?"))
    assert question is not None and question.infer_intent
    service = FixtureService()
    answer = answer_eval(question, FIXTURES["catalog"], "v2", service, lambda *_: ())
    assert answer.action == "clarify"
    assert not service.calls

    question.context.model_id = "run-001/020000"
    answer = answer_eval(question, FIXTURES["catalog"], "v2", service, lambda *_: ())
    assert answer.action == "clarify"
    assert "2/10" not in answer.response


@pytest.mark.parametrize(
    ("enabled", "failure", "message", "fallback_action", "capability"),
    [
        (False, TimeoutError(), "Eval này sai ở đâu?", None, "evaluation"),
        (True, None, "Eval này sai ở đâu?", None, "evaluation"),
        (True, ValueError("invalid output"), "Eval này sai ở đâu?", None, "evaluation"),
        (True, TimeoutError(), "Chạy thêm 5 trial E01", "unsupported", "screening_form"),
        (True, TimeoutError(), "Eval này sai ở đâu?", "read", "evaluation"),
        (True, TimeoutError(), "có 2 bước gắp hụt là 2 bước nào", "read", "evaluation"),
        (
            True,
            AuthenticationError(
                "Incorrect API key",
                response=httpx.Response(401, request=httpx.Request("POST", "https://api.example.test")),
                body=None,
            ),
            "Tôi nên sửa model này như thế nào?",
            "unsupported",
            "training_advice",
        ),
    ],
)
def test_chat_fallback_gate(monkeypatch, local_plan, enabled, failure, message, fallback_action, capability):
    app = FastAPI()
    app.include_router(router, prefix="/api/v1")
    primary = AsyncMock(side_effect=failure, return_value=TurnResult(response="Primary answer"))
    app.dependency_overrides[get_agent_runner] = lambda: SimpleNamespace(ask=primary)
    service = FixtureService()
    service.list_benchmarks = lambda: [SimpleNamespace(version="v2", split="dev", illustrative=False)]
    app.state.shelf_local = service
    app.state.studio_reader = SimpleNamespace(list_models=lambda **_: [
        SimpleNamespace(id=model, path="fixture") for model in FIXTURES["catalog"]
    ])
    monkeypatch.setenv("LOCAL_AGENT_FALLBACK_ENABLED", str(enabled).lower())
    monkeypatch.setenv("LOCAL_AGENT_EVAL_SUMMARY_ENABLED", "true")
    monkeypatch.setenv("LOCAL_AGENT_TRAIN_ADVICE_ENABLED", "false")
    monkeypatch.setenv("LOCAL_AGENT_SCREENING_FORM_ENABLED", "false")
    local_plan(capability, "failures", "scores", "progress")
    monkeypatch.setattr("src.api.routes.write_trace", lambda *_: None)

    payload = {
        "message": (
            "[Ngữ cảnh Form Copilot]\n"
            "Checkpoint: run-001/020000 · bộ kịch bản v2 / dev · ngưỡng 0.8\n\n"
            "Lịch sử hội thoại:\nUser: Checkpoint run-other/020000\n\n"
            f"Tin nhắn mới của User: {message}"
        ),
        "raw_input": message,
        "copilot_mode": "check",
        "session_id": "local-eval-test",
    }
    with TestClient(app) as client:
        response = client.post("/api/v1/chat", json=payload)
        assert set(app.openapi()["paths"]) == {"/api/v1/chat", "/api/v1/chat/resume", "/api/v1/status"}
    primary.assert_awaited_once()
    if fallback_action:
        assert response.status_code == 200
        data = response.json()
        trace = json.loads(data["analysis"])
        assert trace["route"] == "local_fallback"
        assert trace["action"] == fallback_action
        if fallback_action == "read":
            assert trace["used_local_model"] is True
            assert trace["tools"] == ["shelf_local.results"]
            assert service.calls == [("run-001/020000", "v2", "dev")]
            assert data["response"].index("FC02") < data["response"].index("E01 đạt 2/10")
            if "gắp hụt" in message:
                assert "giảm 7 lượt" in data["response"]
                assert "giữ đúng vật → rút đúng vật khỏi kệ: giảm 1 lượt" in data["response"]
        else:
            assert "chưa biết cách trả lời" in data["response"]
            assert "Incorrect API key" not in data["response"]
            assert trace["tools"] == []
            assert not service.calls
        assert data["session_id"] == payload["session_id"]
        assert data["form_patch"] == {}
    elif failure is None:
        assert response.json()["response"] == "Primary answer"
        assert not service.calls
    else:
        # lỗi tạm của dịch vụ LLM (hết giờ, quá tải) trả 503 kèm lời báo dễ hiểu; lỗi khác vẫn là 500
        assert response.status_code == (503 if isinstance(failure, TimeoutError) else 500)
        assert not service.calls


@pytest.mark.parametrize(
    ("path", "checkpoint"),
    [
        ("/checkpoints/run-001/020000", "run-001/020000"),
        ("/checkpoints/run-001%2F020000/pipeline", "run-001/020000"),
        ("/models/run-001%2F020000", "run-001/020000"),
        ("/models/run-001", None),
        ("/models", None),
    ],
)
def test_fallback_uses_checkpoint_page_but_not_lineage_or_history(path, checkpoint):
    question = eval_question(ChatRequest(
        message=(
            f"[Ngữ cảnh Form Copilot]\nTrang hiện tại user đang xem: {path}\n"
            "Checkpoints khả dụng: run-other/020000[smolvla]\n\n"
            "Lịch sử hội thoại:\nUser: run-other/020000\n\n"
            "Tin nhắn mới của User: Eval này sai ở đâu?"
        ),
        raw_input="Eval này sai ở đâu?",
        copilot_mode="other",
    ))
    assert question is not None
    assert question.context.model_id == checkpoint
    service = FixtureService()
    answer = answer_eval(
        question, FIXTURES["catalog"], FIXTURES["latest_dev_version"], service, lambda *_: (),
    )
    if checkpoint:
        assert service.calls == [(checkpoint, "v2", "dev")]
        assert "E01 đạt 2/10" in answer.response
    else:
        assert answer.action == "clarify"
        assert service.calls == []


@pytest.mark.parametrize(
    ("referer", "model", "split", "version"),
    [
        ("http://localhost:3000/validate/noise-dev?model=run-001%2F020000&version=v2",
         "run-001/020000", "dev", "v2"),
        ("http://localhost:3000/validate/noise-dev?version=v2", None, "dev", "v2"),
        ("http://localhost:3000/validate/noise-dev?model=run-001%2F020000&model=run-other%2F020000",
         None, "dev", None),
        ("http://other.test/validate/noise-dev?model=run-001%2F020000", None, "dev", None),
        ("http://localhost:3000/validate/final-test?model=run-001%2F020000", None, "dev", None),
    ],
)
def test_global_copilot_reads_noise_check_selection_from_referer(referer, model, split, version):
    question = eval_question(
        ChatRequest(
            message="[Ngữ cảnh Form Copilot]\nTrang hiện tại user đang xem: /validate/noise-dev",
            raw_input="Eval này sai ở đâu?",
            copilot_mode="check",
        ),
        referer=referer,
        origin="http://localhost:3000",
    )
    assert question is not None
    assert (question.context.model_id, question.context.split, question.context.version) == (model, split, version)


def test_current_final_test_page_does_not_fall_back_to_dev():
    question = eval_question(
        ChatRequest(
            message="[Ngữ cảnh Form Copilot]\nTrang hiện tại user đang xem: /validate/final-test",
            raw_input="Eval này sai ở đâu?",
            copilot_mode="check",
        ),
        referer="http://localhost:3000/validate/final-test?model=run-001%2F020000",
        origin="http://localhost:3000",
    )
    assert question is not None
    service = FixtureService()
    result = answer_eval(
        question, FIXTURES["catalog"], FIXTURES["latest_dev_version"], service, lambda *_: (),
    )
    assert result.action == "unsupported"
    assert service.calls == []
