"""Test cascade router — model rẻ cho task rẻ, model mạnh cho task mạnh."""

import pytest

from src.config import get_settings
from src.services.llm import get_llm


@pytest.fixture(autouse=True)
def _fresh_settings(monkeypatch):
    """Mỗi test đọc lại Settings từ env — không dính cache của test khác."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("MODEL_CLASSIFY", "gpt-4o-mini")
    monkeypatch.setenv("MODEL_GENERATE", "gpt-4o")
    monkeypatch.setenv("MODEL_JUDGE", "gpt-4o-mini")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_classify_uses_cheap_model():
    assert get_llm("classify").model_name == "gpt-4o-mini"


def test_generate_uses_strong_model():
    assert get_llm("generate").model_name == "gpt-4o"


def test_judge_uses_configured_model():
    assert get_llm("judge").model_name == "gpt-4o-mini"


def test_judge_same_model_as_generator_raises():
    get_settings.cache_clear()
    import os
    os.environ["MODEL_JUDGE"] = "gpt-4o"  # trùng MODEL_GENERATE
    get_settings.cache_clear()
    with pytest.raises(ValueError, match="self-preference"):
        get_llm("judge")
    os.environ.pop("MODEL_JUDGE")


def test_classify_and_judge_run_at_low_temperature():
    settings = get_settings()
    settings.llm_temperature = 0.9  # generate có thể nóng
    assert get_llm("classify").temperature == 0.0
    assert get_llm("judge").temperature == 0.0
    assert get_llm("generate").temperature == 0.9


def test_gemini_provider_uses_google_openai_compatible_endpoint(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "gm-test")
    monkeypatch.setenv("MODEL_CLASSIFY", "gemini-3.5-flash-lite")
    get_settings.cache_clear()

    llm = get_llm("classify")

    assert llm.model_name == "gemini-3.5-flash-lite"
    assert "generativelanguage.googleapis.com" in str(llm.openai_api_base)
    assert llm.openai_api_key.get_secret_value() == "gm-test"
    # free tier hay 503: mỗi lần gọi có giới hạn thời gian và thử lại ít, để copilot không treo im lặng
    assert llm.request_timeout == 25.0 and llm.max_retries == 1


def test_gemini_timeout_and_retries_configurable(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "gm-test")
    monkeypatch.setenv("GEMINI_TIMEOUT_S", "10")
    monkeypatch.setenv("GEMINI_MAX_RETRIES", "0")
    get_settings.cache_clear()

    llm = get_llm("generate")
    assert llm.request_timeout == 10.0 and llm.max_retries == 0


def test_gemini_accepts_google_api_key_name(monkeypatch):
    from src.services.llm import llm_configured

    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "gg-test")
    get_settings.cache_clear()

    assert llm_configured()
    assert get_llm("generate").openai_api_key.get_secret_value() == "gg-test"


def test_gemini_without_key_fails_loudly(monkeypatch):
    from src.services.llm import llm_configured

    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    get_settings.cache_clear()

    assert not llm_configured()
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        get_llm("classify")


def test_openrouter_provider_uses_openrouter_endpoint(monkeypatch):
    from src.services.llm import llm_configured

    monkeypatch.setenv("LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test")
    monkeypatch.setenv("MODEL_CLASSIFY", "google/gemini-3.1-flash-lite")
    get_settings.cache_clear()

    llm = get_llm("classify")
    assert llm_configured()
    assert llm.model_name == "google/gemini-3.1-flash-lite"
    assert "openrouter.ai/api/v1" in str(llm.openai_api_base)
    assert llm.openai_api_key.get_secret_value() == "or-test"
    assert llm.request_timeout == 25.0 and llm.max_retries == 1


def test_openrouter_without_key_fails_loudly(monkeypatch):
    from src.services.llm import llm_configured

    monkeypatch.setenv("LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    get_settings.cache_clear()

    assert not llm_configured()
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        get_llm("generate")


def test_openrouter_structured_output_uses_json_mode_and_caps_tokens(monkeypatch):
    """OpenRouter + json_schema làm Gemini lặp chữ tới hết max_tokens: dùng json_mode, và mọi lần gọi có trần token."""
    from src.services.llm import with_structured

    seen: dict = {}

    class Fake:
        def with_structured_output(self, schema, **kwargs):
            seen.update(kwargs)
            return self

    monkeypatch.setenv("LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test")
    get_settings.cache_clear()
    with_structured(Fake(), {"type": "object"})
    assert seen == {"method": "json_mode"}
    assert get_llm("classify").max_tokens == 4096

    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "gm-test")
    get_settings.cache_clear()
    seen.clear()
    with_structured(Fake(), {"type": "object"})
    assert seen == {}  # provider khác giữ json_schema mặc định


def test_resilient_llm_retries_only_service_errors():
    """Model trả rỗng / sai JSON (`ValueError`) không thử lại ở tầng này (`ainvoke_structured` đã hỏi lại): sang fallback
    ngay. Lỗi dịch vụ thì thử lại `retries` lần rồi mới fallback (review PR #86: tránh 9–12 lần gọi primary)."""
    import asyncio

    import httpx
    import openai
    from langchain_core.runnables import RunnableLambda

    from src.services.llm import ResilientLLM

    def run(exc: Exception) -> int:
        calls = []

        def primary(_):
            calls.append(1)
            raise exc

        llm = ResilientLLM(RunnableLambda(primary), RunnableLambda(lambda _: "fallback"), retries=3)
        assert asyncio.run(llm.ainvoke("q")) == "fallback"
        return len(calls)

    assert run(ValueError("empty structured output")) == 1
    assert run(openai.APIConnectionError(request=httpx.Request("POST", "https://x"))) == 3
