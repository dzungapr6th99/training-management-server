"""Cascade LLM router — model rẻ cho việc rẻ, model mạnh cho việc mạnh.

Vì sao tồn tại: template cũ dùng MỘT model cho mọi việc — đội nào cũng
đốt gpt-4o để classify query (bài học cost-management + good practice
router 2 tầng). `get_llm(task_type)` là điểm duy nhất quyết định model:

- "classify": model rẻ (gpt-4o-mini) — reason node, routing, guardrail mềm
- "generate": model mạnh (gpt-4o) — sinh câu trả lời cuối
- "judge":    model KHÁC generator — tránh self-preference bias khi tự
              chấm điểm (bài học team 002 DevCoach: judge phải tách khỏi
              generator, nếu không eval sẽ tự khen chính nó)

Đổi model = đổi 1 dòng .env, không sửa code.
"""

import logging
from typing import Any, Literal

import openai
from langchain_openai import ChatOpenAI

from src.config import get_settings

TaskType = Literal["classify", "generate", "judge"]

logger = logging.getLogger("ai20k.llm")

_TASK_TO_SETTING = {
    "classify": "model_classify",
    "generate": "model_generate",
    "judge": "model_judge",
}


async def ainvoke_structured(llm: Any, prompt: Any, attempts: int = 3) -> Any:
    """Gọi LLM đã gắn `with_structured_output`, thử lại khi câu trả lời không parse được.

    Model nhỏ (vd. Gemini flash-lite) thỉnh thoảng trả tin nhắn rỗng: langchain raise `ValueError` (gồm
    `OutputParserException`) và cả lượt chat vỡ, dù hỏi lại thường được. Lỗi dịch vụ (429 / 503) không phải `ValueError`,
    đã có `max_retries` của client lo.
    """
    for attempt in range(1, attempts + 1):
        try:
            return await llm.ainvoke(prompt)
        except ValueError as exc:
            if attempt == attempts:
                raise
            logger.warning("structured output không parse được (lần %d/%d), thử lại: %.200s", attempt, attempts, exc)
    raise AssertionError("unreachable")


def with_structured(llm: Any, schema: Any) -> Any:
    """Gắn structured output theo provider.

    OpenRouter chuyển `json_schema` của OpenAI sang schema của Gemini; với schema có object tự do (vd. `tool_args`,
    `form_patch` của AgentDecision) model lặp chữ tới hết `max_tokens` (benchmark 05/12: 65 519 token, tool_name kiểu
    "get_dataset_detail, list_jobs, ..."). Chế độ `json_object` với cùng prompt trả đúng ngay, nên OpenRouter dùng
    `json_mode`: prompt nào gọi qua đây phải tự nêu tên các trường JSON. Provider khác giữ `json_schema` như cũ.
    """
    if get_settings().llm_provider == "openrouter":
        return llm.with_structured_output(schema, method="json_mode")
    return llm.with_structured_output(schema)


def llm_configured() -> bool:
    """True nếu đã có provider chạy được (Ollama local, OpenAI / Gemini / OpenRouter có key, hoặc có Ollama fallback)."""
    s = get_settings()
    if s.llm_provider == "ollama" or bool((s.ollama_fallback_model or "").strip()):
        return True
    if s.llm_provider in ("gemini", "google"):
        return bool((s.gemini_api_key or "").strip())
    if s.llm_provider == "openrouter":
        return bool((s.openrouter_api_key or "").strip())
    return bool((s.openai_api_key or "").strip())


# Lỗi dịch vụ (mạng, hết giờ, 429 / 5xx) mới đáng thử lại ở tầng ResilientLLM. Model trả rỗng / sai JSON (`ValueError`)
# do `ainvoke_structured` hỏi lại: thử lại cả ở đây thì một lần suy luận thành tới 9–12 lần gọi primary (review PR #86).
SERVICE_ERRORS: tuple[type[BaseException], ...] = (openai.APIError, TimeoutError, ConnectionError)


class ResilientLLM:
    """Bọc primary API LLM: lỗi dịch vụ thì thử lại `retries` lần, vẫn lỗi (hay lỗi khác) thì fallback sang Ollama local."""

    def __init__(self, primary: ChatOpenAI, fallback: ChatOpenAI, retries: int = 3):
        self._primary = primary
        self._fallback = fallback
        self._retries = max(1, retries)

    def _chain(self, schema: Any = None, **kwargs: Any):
        p = self._primary.with_structured_output(schema, **kwargs) if schema is not None else self._primary
        f = self._fallback.with_structured_output(schema, **kwargs) if schema is not None else self._fallback
        return p.with_retry(retry_if_exception_type=SERVICE_ERRORS, stop_after_attempt=self._retries).with_fallbacks([f])

    def with_structured_output(self, schema: Any, **kwargs: Any):
        # `with_structured` truyền `method="json_mode"` cho OpenRouter: áp cho cả primary lẫn fallback Ollama.
        return self._chain(schema, **kwargs)

    def invoke(self, *args: Any, **kwargs: Any):
        return self._chain().invoke(*args, **kwargs)

    async def ainvoke(self, *args: Any, **kwargs: Any):
        return await self._chain().ainvoke(*args, **kwargs)


def get_llm(task_type: TaskType = "generate") -> ChatOpenAI | ResilientLLM:
    """Trả về LLM phù hợp với loại task (cascade router).

    Hỗ trợ `LLM_PROVIDER=openai`, `ollama` (endpoint `/v1` của Ollama), `gemini`/`google` (endpoint tương thích
    OpenAI của Google, key ở `GEMINI_API_KEY` hoặc `GOOGLE_API_KEY`; MODEL_* đặt tên model Gemini, vd. `gemini-3.5-flash`)
    và `openrouter` (key ở `OPENROUTER_API_KEY`; MODEL_* đặt tên kiểu OpenRouter, vd. `google/gemini-3.1-flash-lite`).
    Nếu đặt `OLLAMA_FALLBACK_MODEL` khi chạy API, lỗi dịch vụ tự retry `LLM_MAX_RETRIES` (mặc định 3) lần rồi fallback sang
    Ollama local.
    Gemini / OpenRouter có giới hạn thời gian, số lần thử lại của client và trần token đầu ra (`LLM_MAX_TOKENS`).
    """
    settings = get_settings()
    temperature = 0.0 if task_type in ("classify", "judge") else settings.llm_temperature

    if settings.llm_provider == "ollama":
        local_model = (settings.ollama_model or "").strip() or getattr(settings, _TASK_TO_SETTING[task_type])
        return ChatOpenAI(
            model=local_model,
            base_url=settings.ollama_base_url,
            api_key="ollama",
            temperature=temperature,
        )

    if settings.llm_provider == "openrouter":
        or_override = (settings.openrouter_model or "").strip()
        if not or_override and task_type == "judge" and settings.model_judge == settings.model_generate:
            raise ValueError("MODEL_JUDGE phải khác MODEL_GENERATE.")
        or_model = or_override or getattr(settings, _TASK_TO_SETTING[task_type])
        api_key = (settings.openrouter_api_key or "").strip()
        fb_model = (settings.ollama_fallback_model or "").strip()
        if not api_key and not fb_model:
            raise ValueError("LLM_PROVIDER=openrouter nhưng chưa đặt OPENROUTER_API_KEY trong .env.")
        primary = ChatOpenAI(
            model=or_model,
            base_url=settings.openrouter_base_url,
            api_key=api_key or "missing",
            temperature=temperature,
            timeout=settings.gemini_timeout_s,
            max_retries=settings.gemini_max_retries,
            max_tokens=settings.llm_max_tokens,
        )
        if fb_model:
            fallback = ChatOpenAI(
                model=fb_model,
                base_url=settings.ollama_base_url,
                api_key="ollama",
                temperature=temperature,
            )
            return ResilientLLM(primary, fallback, retries=settings.llm_max_retries)
        return primary

    if task_type == "judge" and settings.model_judge == settings.model_generate:
        raise ValueError(
            "MODEL_JUDGE phải khác MODEL_GENERATE — judge trùng generator "
            "gây self-preference bias (xem team 002 RCA về eval tự khen). "
            "Sửa MODEL_JUDGE trong .env."
        )

    model_name = getattr(settings, _TASK_TO_SETTING[task_type])

    fb_model = (settings.ollama_fallback_model or "").strip()

    if settings.llm_provider in ("gemini", "google"):
        api_key = (settings.gemini_api_key or "").strip()
        if not api_key and not fb_model:
            raise ValueError("LLM_PROVIDER=gemini nhưng chưa đặt GEMINI_API_KEY (hoặc GOOGLE_API_KEY) trong .env.")
        primary = ChatOpenAI(
            model=model_name,
            base_url=settings.gemini_base_url,
            api_key=api_key or "missing",
            temperature=temperature,
            timeout=settings.gemini_timeout_s,
            max_retries=settings.gemini_max_retries,
            max_tokens=settings.llm_max_tokens,
        )
    else:
        primary = ChatOpenAI(
            model=model_name,
            api_key=settings.openai_api_key,
            temperature=temperature,
        )

    if fb_model:
        fallback = ChatOpenAI(
            model=fb_model,
            base_url=settings.ollama_base_url,
            api_key="ollama",
            temperature=temperature,
        )
        return ResilientLLM(primary, fallback, retries=settings.llm_max_retries)
    return primary
