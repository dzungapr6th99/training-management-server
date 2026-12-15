"""Backend boundary for retrying read-only eval questions through the local agent."""

import logging
import re
from urllib.parse import parse_qs, unquote, urlsplit

import httpx
from openai import APIConnectionError, APIStatusError, OpenAIError
from pydantic import ValidationError

from src.local_agent.app_status import STATUS_PROMPT, answer_app_status, is_app_status_query
from src.local_agent.checkpoint_lookup import checkpoint_codes, checkpoint_steps, find_similar_checkpoints
from src.local_agent.compare_tool import COMPARISON_SECTION, answer_comparison, comparison_followup, wants_comparison
from src.local_agent.config import LocalAgentSettings
from src.local_agent.eval_job_tool import answer_eval_job, mentions_eval
from src.local_agent.eval_summary import (
    EvalAnswer,
    EvalPageContext,
    EvalQuestion,
    _fold,
    requested_fc,
    requested_versions,
)
from src.local_agent.eval_tool import EVAL_SECTIONS, answer_eval
from src.local_agent.history import recent_history
from src.local_agent.job_discovery import discover_jobs
from src.local_agent.ollama import OUTSIDE_EVAL, rank_checkpoint_suggestions, select_sections
from src.local_agent.screening_form import is_suite_selection, prepare_screening, wants_screening_form
from src.local_agent.train_advice import answer_train_advice, wants_train_advice
from src.local_agent.train_job_tool import _JOB_ID, _PAGE_JOB, answer_train_job, job_query
from src.local_agent.trial_tool import answer_trial, wants_trial
from src.models.schemas import ChatRequest
from src.models.shelf_local import ShelfLocalService
from src.models.training import JobLogReader, StudioReader, StudioUnavailableError

logger = logging.getLogger(__name__)

_SHELF_CONTEXT = re.compile(
    r"^Checkpoint: (?P<model_id>[^\r\n·]+?) · (?:bộ )?kịch bản (?P<version>v\d+) / dev · ngưỡng (?P<threshold>[\d.]+)$",
    re.MULTILINE,
)
_PIPELINE_CONTEXT = re.compile(r"^model_id: (?P<model_id>[^\r\n]+)\r?\nstage: (?P<stage>[^\r\n]+)$", re.MULTILINE)
_PAGE_PATH = re.compile(r"^Trang hiện tại user đang xem: (?P<path>/[^\r\n?#]+)$", re.MULTILINE)
_CHECKPOINT_PATH = re.compile(r"^/checkpoints/(?P<id>.+?)(?:/pipeline)?/?$")
_MODEL_PATH = re.compile(r"^/models/(?P<id>[^/]+)/?$")
_EVAL_PAGES = {"/validate/noise-dev": "dev", "/validate/final-test": "test"}
_EVAL_WORDS = re.compile(
    r"\b(?:eval|screening|noise check|fail|danh gia|ket qua|diem so|success rate|hut gap|gap hut|lay nham|rot|"
    r"fc0[1-8]|[ecfb][0-9]{1,2}|final test)\b",
)
_OTHER_TASK = re.compile(
    r"\b(?:train|huan luyen|khoi chay|tao|xoa|huy|duyet|sua|doi|cap nhat|thu hep|mo rong)\b"
    r"|(?<!da )\bchay\s+(?:them|lai|eval|screening|[ecfb][0-9]{1,2}|\d+)\b",
)
_RUN_REQUEST = re.compile(
    r"^(?:hay\s+)?(?:chay\s+(?:them|lai|ngay|eval|screening)|"
    r"(?:bat dau|khoi chay)\s+(?:train|huan luyen|eval|screening)|train\s+ngay)\b",
)


def _eval_page_context(referer: str, origin: str, page_path: str | None) -> EvalPageContext | None:
    try:
        page, source = urlsplit(referer), urlsplit(origin)
        path = page.path.rstrip("/")
        if (
            page.scheme not in {"http", "https"}
            or (page.scheme, page.netloc) != (source.scheme, source.netloc)
            or path not in _EVAL_PAGES
            or (page_path is not None and page_path.rstrip("/") != path)
        ):
            return None
        query = parse_qs(page.query, max_num_fields=32)
        models = query.get("model", [])
        version = query.get("version", [""])[0]
        threshold = float(query.get("thr", ["0.8"])[0])
        return EvalPageContext(
            model_id=models[0] if len(models) == 1 else None,
            version=version if re.fullmatch(r"v\d+", version) else None,
            split=_EVAL_PAGES[path],
            threshold=threshold if 0 < threshold < 1 else 0.8,
        )
    except (ValidationError, ValueError):
        return None


def eval_question(
    request: ChatRequest, *, referer: str = "", origin: str = "", allow_train_advice: bool = False,
    model_first: bool = False, allow_form_request: bool = False,
) -> EvalQuestion | None:
    # Only use the UI's leading context block, never a model name in chat history.
    context_block = request.message.split("\n\n", 1)[0]
    message = (request.raw_input or request.message).strip()
    normalized = _fold(message)
    advice_requested = wants_train_advice(message)
    train_advice = allow_train_advice and advice_requested
    if not allow_form_request and (_RUN_REQUEST.search(normalized) or (advice_requested and not allow_train_advice) or (
        not model_first and _OTHER_TASK.search(normalized) and not train_advice
    )):
        return None
    context = EvalPageContext()
    page_path = None
    try:
        if request.raw_input and context_block.startswith("[Ngữ cảnh Form Copilot]\n"):
            if match := _SHELF_CONTEXT.search(context_block):
                context = EvalPageContext.model_validate(match.groupdict())
            elif page := _PAGE_PATH.search(context_block):
                path = page["path"]
                page_path = path
                if checkpoint := _CHECKPOINT_PATH.fullmatch(path):
                    context = EvalPageContext(model_id=unquote(checkpoint["id"]))
                elif model := _MODEL_PATH.fullmatch(path):
                    # The Models page normally identifies a lineage, not a checkpoint.
                    model_id = unquote(model["id"])
                    if "/" in model_id:
                        context = EvalPageContext(model_id=model_id)
        elif request.raw_input and context_block.startswith("[Ngữ cảnh Pipeline Modal]\n"):
            if match := _PIPELINE_CONTEXT.search(context_block):
                stage = _fold(match["stage"])
                if stage == "s2":
                    context = EvalPageContext(model_id=match["model_id"].strip())
                elif stage == "s4":
                    context = EvalPageContext(model_id=match["model_id"].strip(), split="test")
        if context.model_id is None and (page_context := _eval_page_context(referer, origin, page_path)):
            context = page_context
        explicit_eval = bool(wants_trial(message) or requested_fc(message) or _EVAL_WORDS.search(normalized) or (
            (context.model_id or request.copilot_mode == "check")
            and re.search(r"\b(?:sai|loi|diem|dat|thanh cong|t[yi] le|te|on|rot|trial|checkpoint|\d{6})\b", normalized)
        ))
        model_reference = (
            checkpoint_codes(message) or checkpoint_steps(message)
            or re.search(r"\b(?:model nay|checkpoint nay|mo hinh nay)\b", normalized)
        )
        page_reference = context.model_id and re.search(r"\b(?:ban nay|ban dang mo|checkpoint dang mo)\b", normalized)
        if not (model_first or train_advice or explicit_eval or model_reference or page_reference):
            return None
        return EvalQuestion(
            message=message, context=context, infer_intent=not explicit_eval,
            train_advice=train_advice,
            history=recent_history(request.message) if request.raw_input else [],
        )
    except ValidationError:
        return None


def primary_unavailable(error: Exception) -> bool:
    if isinstance(error, (TimeoutError, APIConnectionError, httpx.TransportError)):
        return True
    if isinstance(error, APIStatusError):
        return error.status_code in {401, 403, 404, 429} or error.status_code >= 500
    return isinstance(error, (ValueError, OpenAIError)) and any(
        message in str(error)
        for message in ("Missing credentials", "chưa đặt GEMINI_API_KEY", "chưa đặt OPENROUTER_API_KEY")
    )


def run_eval_fallback(
    question: EvalQuestion, settings: LocalAgentSettings, service: ShelfLocalService, reader: StudioReader,
    *, model_first: bool = False,
) -> EvalAnswer:
    is_trial = wants_trial(question.message)
    planned_sections: tuple[str, ...] = ()
    confirmed_base = None
    if settings.eval_compare_enabled:
        question, confirmed_base = comparison_followup(question)
    compare = settings.eval_compare_enabled and wants_comparison(question.message)

    def select(message: str, sections: dict[str, str]) -> tuple[str, ...]:
        return select_sections(settings, message, sections, history=question.history)

    if model_first and (compare or not (is_trial or question.train_advice)):
        sections = dict(EVAL_SECTIONS) if settings.eval_summary_enabled or compare else {}
        if settings.eval_compare_enabled:
            sections[COMPARISON_SECTION] = "Compare two checkpoints, find the parent, or suggest another checkpoint"
        planned_sections = select_sections(
            settings, question.message, sections, history=question.history,
            page_context=question.context.model_dump(exclude_none=True, exclude_defaults=True),
        )
        compare = compare or (settings.eval_compare_enabled and COMPARISON_SECTION in planned_sections)
        if not compare and (
            planned_sections == (OUTSIDE_EVAL,) or (not planned_sections and question.infer_intent)
            or not settings.eval_summary_enabled
        ):
            return EvalAnswer(
                action="unsupported" if planned_sections else "unavailable",
                response=(
                    "Mình chưa trả lời được câu này từ kết quả eval."
                    if planned_sections else "Model local chưa phản hồi. Bạn có thể thử hỏi lại."
                ),
                used_local_model=bool(planned_sections),
                history_messages_available=len(question.history),
            )

    catalog = [model.id for model in reader.list_models(robot="franka_fr3") if model.path]
    latest = None
    if not question.context.version and not requested_versions(question.message):
        versions = [
            b.version for b in service.list_benchmarks()
            if b.split == "dev" and not b.illustrative and b.version[1:].isdigit()
        ]
        latest = max(versions, key=lambda version: int(version[1:]), default=None)
    if compare:
        selected = planned_sections if planned_sections != (OUTSIDE_EVAL,) else ()
        answer = answer_comparison(question, catalog, latest, service, selected, confirmed_base=confirmed_base)
        answer.used_local_model = bool(selected)
    elif question.train_advice:
        answer = answer_train_advice(question, catalog, latest, service, reader)
    elif is_trial:
        answer = answer_trial(question, catalog, latest, service, select)
    else:
        answer = answer_eval(
            question, catalog, latest, service,
            (lambda *_: ()) if model_first and not planned_sections else select,
            planned_sections=planned_sections,
        )
    answer.history_messages_available = len(question.history)
    if settings.checkpoint_repair_enabled and answer.unknown_checkpoint:
        answer.tool_calls.append("find_similar_checkpoints")
        candidates = find_similar_checkpoints(answer.unknown_checkpoint, catalog)
        if candidates:
            answer.checkpoint_candidates, used_for_ranking = rank_checkpoint_suggestions(
                settings, answer.unknown_checkpoint, candidates, question.history,
            )
            answer.used_local_model |= used_for_ranking
            answer.action = "clarify"
            answer.response = (
                f"Không tìm thấy checkpoint {answer.unknown_checkpoint}. "
                f"Mã gần giống trong app: {', '.join(answer.checkpoint_candidates)}. "
                "Hãy gửi lại đúng ID đầy đủ để mình đọc kết quả."
            )
    return answer


def _answer_locally_tools(
    request: ChatRequest,
    settings: LocalAgentSettings,
    service: ShelfLocalService | None,
    reader: StudioReader | None,
    *,
    job_logs: JobLogReader | None = None,
    evidence_reader=None,
    status_paths=None,
    referer: str = "",
    origin: str = "",
    forced_capability: str | None = None,
) -> EvalAnswer:
    if settings.screening_form_enabled and (
        forced_capability == "screening_form" or wants_screening_form(request.raw_input or request.message) or is_suite_selection(request)
    ):
        question = eval_question(
            request, referer=referer, origin=origin, model_first=True, allow_form_request=True,
        )
        # Action validation belongs to this read-only form preparation tool.
        if question is None:
            question = EvalQuestion(message=request.raw_input or request.message)
        if reader is None or service is None:
            return EvalAnswer(action="unavailable", response="Chưa đọc được dữ liệu để mở form screening.")
        catalog = [model.id for model in reader.list_models(robot="franka_fr3") if model.path]
        versions = [b.version for b in service.list_benchmarks() if b.split == "dev" and not b.illustrative]
        latest = max(versions, key=lambda v: int(v[1:]), default=None)
        source_jobs = list(dict.fromkeys(
            int(job_id) for job_id in _JOB_ID.findall(_fold(request.raw_input or request.message))
        ))
        if not source_jobs and request.raw_input:
            page = _PAGE_JOB.search(request.message.split("\n\n", 1)[0])
            if page:
                source_jobs = [int(page[1])]
        return prepare_screening(question, catalog, latest, service, reader=reader, source_jobs=source_jobs)
    if settings.app_status_enabled and is_app_status_query(request.raw_input or request.message):
        if reader is None:
            return EvalAnswer(action="unavailable", response="Trợ lý local chưa đọc được dữ liệu trạng thái app.")
        try:
            return answer_app_status(
                request.raw_input or request.message, reader, evidence_reader,
                select=lambda q, sections: select_sections(
                    settings, q, sections, history=recent_history(request.message), page_context={},
                    system_prompt=STATUS_PROMPT,
                ),
                paths=status_paths,
            )
        except Exception:
            logger.exception("Local app status could not read inventory")
            return EvalAnswer(action="unavailable", response="Trợ lý local chưa đọc được dữ liệu trạng thái app.")
    if settings.eval_job_enabled and reader is not None:
        try:
            discovered = discover_jobs(request, settings, reader, service, job_logs)
            if discovered is not None:
                return discovered
        except (OSError, StudioUnavailableError):
            return EvalAnswer(action="unavailable", response="Trợ lý local chưa đọc được danh sách job.")
    if settings.eval_job_enabled and reader is not None and (query := job_query(request)) is not None:
        try:
            answer = answer_eval_job(
                query[0], request.raw_input or request.message, reader, service, job_logs,
                explicitly_eval=mentions_eval(request.raw_input or request.message),
            )
            if answer is not None:
                return answer
        except (OSError, StudioUnavailableError):
            logger.exception("Local fallback could not read eval job")
            return EvalAnswer(action="unavailable", response="Trợ lý local chưa đọc được dữ liệu job eval.")
    if settings.train_job_enabled and (query := job_query(request)) is not None:
        if reader is not None:
            try:
                return answer_train_job(*query, reader, job_logs)
            except (OSError, StudioUnavailableError):
                logger.exception("Local fallback could not read train job")
        return EvalAnswer(action="unavailable", response="Trợ lý local chưa đọc được dữ liệu job train.")
    question = eval_question(
        request, referer=referer, origin=origin, allow_train_advice=settings.train_advice_enabled,
        model_first=settings.eval_summary_enabled or settings.eval_compare_enabled,
    ) if (
        settings.eval_summary_enabled or settings.eval_compare_enabled or settings.trial_detail_enabled or settings.train_advice_enabled
    ) else None
    supported = question is not None and (
        (settings.eval_compare_enabled and wants_comparison(question.message)) or (
            settings.train_advice_enabled if question.train_advice else
            settings.trial_detail_enabled if wants_trial(question.message) else
            settings.eval_summary_enabled or settings.eval_compare_enabled
        )
    )
    if question is None or not supported:
        capabilities = []
        if settings.eval_summary_enabled:
            capabilities.append("đọc tổng quan Noise Check (Dev)")
        if settings.eval_compare_enabled:
            capabilities.append("so sánh hai checkpoint trên Dev")
        if settings.trial_detail_enabled:
            capabilities.append("xem chi tiết một trial Dev")
        if settings.train_advice_enabled:
            capabilities.append("đề xuất cấu hình train lại từ kết quả Dev")
        if settings.train_job_enabled:
            capabilities.append("xem trạng thái job train và mở screening cho checkpoint đầu ra")
        if settings.eval_job_enabled:
            capabilities.append("theo dõi job screening Dev và đọc kết quả của lượt chạy")
        if settings.app_status_enabled:
            capabilities.append("đọc tổng quan job, model đã train và checkpoint chưa eval")
        capability = f" Hiện mình có thể {' và '.join(capabilities)}." if capabilities else ""
        return EvalAnswer(
            action="unsupported",
            response=f"Trợ lý chính tạm thời không phản hồi. Mình chưa biết cách trả lời câu này ở chế độ local.{capability}",
        )
    if service is not None and reader is not None:
        try:
            return run_eval_fallback(
                question, settings, service, reader,
                model_first=settings.eval_summary_enabled or settings.eval_compare_enabled,
            )
        except Exception:
            logger.exception("Local eval fallback could not read Studio data")
    return EvalAnswer(action="unavailable", response="Trợ lý local chưa đọc được dữ liệu eval. Hãy thử lại sau.")


def answer_locally(request, settings, service, reader, *, job_logs=None, evidence_reader=None,
                   status_paths=None, referer="", origin="", memory_owner=None):
    """Select context semantically before loading any history into the tool workflow."""
    from src.local_agent import memory
    from src.local_agent.checkpoint_lookup import exact_aliases
    from src.local_agent.history import page_header, scoped_request
    from src.local_agent.routing import CONTEXT_PROMPT, DESIGN_ROUTE_PROMPT, ROUTE_PROMPT, ROUTES

    owner = memory_owner or memory.current(request.session_id)["owner"]
    with memory.scope(owner, limit=settings.memory_items):
        before = memory.items(request.session_id)
        choices = memory.cards(request.session_id)
        routes = dict(ROUTES)
        if not settings.train_design_enabled:
            routes.pop("training_design", None)
        if not settings.task_guide_enabled:
            routes.pop("task_guide", None)
        plan = {}
        selected = select_sections(
            settings, request.raw_input or request.message, routes, history=[],
            page_context={"page": page_header(request.message)[:500]},
            system_prompt=(DESIGN_ROUTE_PROMPT if settings.train_design_enabled else ROUTE_PROMPT) + CONTEXT_PROMPT,
            max_sections=1, context_choices=choices, context_plan=plan,
        )
        valid = {row["id"]: row for row in before}
        chosen = [valid[key] for key in plan.get("context_ids", []) if key in valid]
        operation = plan.get("operation", "new")
        capability = selected[0] if selected else ""
        training_start = plan.get("training_start", "keep")
        codes = checkpoint_codes(request.raw_input or request.message)
        if capability == "training_design" and training_start == "keep" and codes and not any(
            row["kind"] == "training_design" and row.get("draft", {}).get("values", {}).get("init_model_id")
            and any(exact_aliases(code, [row["draft"]["values"]["init_model_id"]]) for code in codes)
            for row in chosen
        ):
            # 'Keep' needs an actual matching draft. An explicit checkpoint
            # without one must go through source lookup, never task lookup.
            training_start = "checkpoint"
        if capability == "training_design" and training_start == "new_model":
            operation = "new"
            chosen = [r for r in chosen if r["kind"] != "training_design"]
        elif capability == "training_design" and training_start == "checkpoint":
            operation = "reset_source"
        primary = next((r for r in chosen if r["kind"] == capability), None)
        if capability == "training_design" and operation == "reset_source" and primary is None and len(codes) == 1:
            # Exact source identity can replace a snapshot without reusing its conversation.
            primary = next((r for r in before if r["kind"] == "training_design"
                            and r.get("subject", {}).get("model_id")
                            and exact_aliases(codes[0], [r["subject"]["model_id"]])), None)
        if capability == "training_design" and primary and len(codes) == 1:
            source = primary.get("subject", {}).get("model_id")
            if not source or source != codes[0] and not exact_aliases(codes[0], [source]):
                chosen = [r for r in chosen if r["kind"] != "training_design"]
                primary = None
        if capability == "training_design" and primary is None:
            operation = "new" if operation != "reset_source" else operation
        filtered, count = scoped_request(request, chosen, include_history=operation != "new" and capability != "task_guide")
        with memory.scope(owner, selected=primary["id"] if primary else "", operation=operation,
                          limit=settings.memory_items):
            answer = _dispatch_local(filtered, settings, service, reader, selected=selected,
                                     context_operation=operation, training_start=training_start,
                                     environment_request=plan.get("environment_request"),
                                     job_logs=job_logs, evidence_reader=evidence_reader,
                                     status_paths=status_paths, referer=referer, origin=origin)
            memory.remember(request.session_id, capability, request, answer, chosen)
        after = memory.items(request.session_id)
        evicted = {r["id"] for r in before} - {r["id"] for r in after}
        if evicted:
            answer.response += "\nĐã bỏ cấu hình lâu không sử dụng nhất để giữ tối đa " + str(settings.memory_items) + " công việc. Job đã gửi không thay đổi; khi quay lại mình sẽ đọc cấu hình nguồn."
        if answer.action == "read" and answer.form_patch.get("train_design") and codes and any(
            r.get("subject", {}).get("model_id") in codes for r in memory.removed(request.session_id)
        ):
            answer.response += "\nCấu hình đang soạn trước đây không còn trong bộ nhớ gần đây; đề xuất này được dựng lại từ checkpoint, không khôi phục các chỉnh sửa đã bị loại."
        answer.context_selection = {"ids": [r["id"] for r in chosen], "operation": operation,
                                    "training_start": training_start,
                                    "environment_request": plan.get("environment_request"),
                                    "configuration_id": primary["id"] if primary else None,
                                    "reason": plan.get("reason", ""), "history_turns": count,
                                    "evicted": len(evicted)}
        answer.history_messages_available = count
        return answer


def _dispatch_local(request, settings, service, reader, *, selected, context_operation="update",
                    training_start="keep", environment_request=None, job_logs=None, evidence_reader=None, status_paths=None, referer="", origin=""):
    """Execute the chosen capability with only its selected context."""
    from src.local_agent.training_design import engine as design
    from src.local_agent.training_read import answer_training
    if selected == (OUTSIDE_EVAL,):
        return EvalAnswer(action="unsupported", response="Mình chỉ hỗ trợ dữ liệu và quy trình train/eval trong app; chưa hỗ trợ yêu cầu ngoài phạm vi này.", used_local_model=True)
    if not selected:
        return EvalAnswer(action="unavailable", response="Qwen local chưa phản hồi; mình chưa thể xác định yêu cầu.")
    if selected[0] == "task_guide" and settings.task_guide_enabled:
        if reader is None:
            return EvalAnswer(action="unavailable", response="Chưa đọc được registry task để giải thích protocol đánh giá.")
        from src.local_agent.task_guide import answer_task_guide

        page = eval_question(request, referer=referer, origin=origin, model_first=True, allow_form_request=True)
        return answer_task_guide(request, reader, page_model_id=page.context.model_id if page else None)
    if selected[0] == "evaluation" and not (
        settings.eval_summary_enabled or settings.eval_compare_enabled or settings.trial_detail_enabled
    ):
        return EvalAnswer(action="unsupported", response="Chức năng đọc kết quả eval của local agent chưa được bật.",
                          used_local_model=True)
    if selected[0] == "training_design" and settings.train_design_enabled and reader is not None and service is not None:
        question = eval_question(request, referer=referer, origin=origin, model_first=True, allow_form_request=True)
        return design.answer(request, settings, reader, service,
                             page_model_id=question.context.model_id if question else None,
                             context_operation=context_operation, training_start=training_start,
                             environment_request=environment_request)
    if selected[0] == "training_job" and settings.train_job_enabled and reader is not None:
        return answer_training(request, settings, reader, job_logs)
    if selected[0] in {"evaluation", "training_advice"} and service is not None and reader is not None:
        question = eval_question(
            request, referer=referer, origin=origin,
            allow_train_advice=settings.train_advice_enabled, model_first=True,
        )
        if question is not None:
            if selected[0] == "training_advice" and settings.train_advice_enabled:
                question = question.model_copy(update={"train_advice": True})
            answer = run_eval_fallback(question, settings, service, reader, model_first=True)
            answer.used_local_model = True
            return answer
    answer = _answer_locally_tools(
        request, settings, service, reader, job_logs=job_logs, evidence_reader=evidence_reader,
        status_paths=status_paths, referer=referer, origin=origin,
        forced_capability=selected[0],
    )
    answer.used_local_model = True
    return answer
