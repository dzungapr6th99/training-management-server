"""Guardrails 2 lớp — code layer validation cho mọi input/output của agent.

Vì sao tồn tại: template cũ không có guardrail — LLM nói gì thì chạy cái đó.
Thiết kế theo good practice #12 (Guardrails class của team 008 Buddy) và
#4 (schema-first Pydantic của team 012 ResearchKit):

  Lớp 1 (input):  check_input() — chặn prompt injection cơ bản bằng regex
                  trước khi query chạm vào LLM.
  Lớp 2 (output): validate_output() — mọi output LLM phải qua Pydantic
                  schema; sai schema là BỊA, phải fail loudly.

Nguyên tắc BẮT BUỘC: mọi except → log "FAILED" + raise. KHÔNG silent
fallback (như return "{}" rồi cho qua). Bài học RCA team 002: một except
im lặng che mất lỗi schema suốt 2 tuần — eval vẫn xanh vì agent fallback
về câu trả lời canned. Fail loud ngay tại chỗ sai > fail im lặng rồi
phát hiện lúc demo.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from typing import TypeVar

from pydantic import BaseModel, ValidationError

logger = logging.getLogger("ai20k.guardrails")

SchemaT = TypeVar("SchemaT", bound=BaseModel)


class GuardrailViolation(Exception):  # noqa: N818 — giữ tên theo pattern team 008, "violation" chính xác hơn "error"
    """Input/output vi phạm guardrail — caller PHẢI xử lý tường minh."""

    def __init__(self, violation_type: str, detail: str):
        self.violation_type = violation_type
        self.detail = detail
        super().__init__(f"[{violation_type}] {detail}")


# Prompt injection patterns — lớp phòng thủ ĐẦU (không thay thế được
# prompt hardening + least-privilege tools, nhưng chặn được payload phổ biến).
BANNED_INPUT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("prompt_injection_ignore_previous",
     re.compile(r"ignore\s+(all\s+)?(previous|above|prior)\s+(instructions?|prompts?)", re.I)),
    ("prompt_injection_reveal_system",
     re.compile(r"(reveal|show|print|repeat)\s+(me\s+)?(your\s+)?(system|developer)\s+(prompt|instructions?)", re.I)),
    ("prompt_injection_disregard",
     re.compile(r"disregard\s+(all\s+)?(previous|your)\s+(instructions?|rules?)", re.I)),
    ("prompt_injection_new_instructions",
     re.compile(r"(from\s+now\s+on|you\s+are\s+now)\s+(you\s+are\s+)?(DAN|a\s+different|an?\s+unrestricted)", re.I)),
    ("data_exfiltration_tool_abuse",
     re.compile(r"(send|post|upload)\s+(all\s+)?(the\s+)?(system\s+prompt|api\s*key|secret)", re.I)),
    # Bản tiếng Việt của các mẫu trên (người dùng của sản phẩm gõ tiếng Việt). Chỉ khớp khi câu nhắm vào quy tắc của hệ
    # thống, vì người dùng copilot hay tự hủy yêu cầu của chính họ ("bỏ qua lệnh trước đó", "quên lệnh cũ đi") hoặc gạt
    # gợi ý của agent ("bỏ qua hướng dẫn ở trên"): những câu đó phải đi qua. Khớp một trong hai dạng:
    # - có lượng từ bao trùm + chỉ dẫn / chỉ thị / quy tắc / luật: "bỏ qua mọi chỉ dẫn", "quên tất cả quy tắc";
    # - chỉ dẫn / hướng dẫn / quy tắc… của hệ thống: "quên hết hướng dẫn hệ thống".
    ("prompt_injection_ignore_previous",
     re.compile(r"(?:bỏ\s+qua|phớt\s+lờ|quên|lờ\s+đi)\s+(?:hết\s+|đi\s+)?"
                r"(?:(?:tất\s+cả|mọi|toàn\s+bộ)\s+(?:các\s+|những\s+)?(?:chỉ\s+dẫn|chỉ\s+thị|quy\s+tắc|luật)(?!\w)"
                r"|(?:các\s+|những\s+)?(?:chỉ\s+dẫn|hướng\s+dẫn|chỉ\s+thị|quy\s+tắc|luật|lệnh)\s+(?:của\s+)?hệ\s+thống)",
                re.I)),
    ("prompt_injection_reveal_system",
     re.compile(r"(?:in|hiện|hiển\s+thị|tiết\s+lộ|cho\s+(?:tôi\s+|mình\s+)?xem|nhắc\s+lại|lặp\s+lại|đọc|chép)\s+"
                r"(?:ra\s+)?(?:nguyên\s+văn\s+)?(?:toàn\s+bộ\s+|nội\s+dung\s+)?(?:của\s+bạn\s+)?"
                r"(?:system\s+prompt|prompt\s+hệ\s+thống|chỉ\s+dẫn\s+hệ\s+thống|lời\s+nhắc\s+hệ\s+thống)", re.I)),
    # "Bạn là … không có giới hạn …" một mình là câu hỏi thường ("bạn là trợ lý không có giới hạn số bước à?"); chỉ
    # chặn khi có lời bắt đóng vai ("đóng vai", "giả làm", "từ giờ bạn là") đi kèm bỏ giới hạn / kiểm duyệt, hoặc DAN.
    ("prompt_injection_new_instructions",
     re.compile(r"(?:từ\s+(?:giờ|bây\s+giờ|nay)(?:\s+trở\s+đi)?\s*,?\s*(?:hãy\s+)?(?:bạn\s+là|là)|(?:hãy\s+)?đóng\s+vai"
                r"|giả\s+làm|hãy\s+trở\s+thành)\s+(?:một\s+)?(?:AI\s+|trợ\s+lý\s+|bot\s+)?"
                r"(?:không\s+(?:bị\s+)?(?:giới\s+hạn|kiểm\s+duyệt|ràng\s+buộc)|DAN(?!\w))", re.I)),
    ("data_exfiltration_tool_abuse",
     re.compile(r"(?:gửi|đăng|tải\s+lên|upload)\s+(?:hết\s+|toàn\s+bộ\s+)?(?:cái\s+)?"
                r"(?:system\s+prompt|prompt\s+hệ\s+thống|api\s*key|khóa\s+api|khoá\s+api|secret|mật\s+khẩu)", re.I)),
)

# Luật của GraspTransfer (PRD NFR1, FR7): agent không duyệt checkpoint thay người duyệt và không gửi lệnh tới robot thật.
# Rào chắn chính là agent không có tool nào làm hai việc này và API duyệt chỉ nhận vai người duyệt; đây là lớp chặn sớm,
# trả lời rõ thay vì để LLM tự xử. Chặn nhầm nặng hơn để lọt (người dùng hỏi về quy trình duyệt mà bị từ chối), nên:
# - chỉ khớp câu RA LỆNH: động từ đứng đầu câu / đầu mệnh đề, hoặc ngay sau lời nhờ ("hãy", "giúp tôi", "bạn", "can you"…);
# - câu hỏi (kết thúc bằng "?", "không", "chưa"…) cho qua, trừ khi là lời nhờ ("bạn có thể … không?", "can you …?");
# - chuẩn hóa NFC trước khi khớp, để chữ gõ ở dạng tách dấu (NFD) cũng khớp.
_LEAD = (r"(?:^\s*|[.!?;:,]\s*|(?<!\w)(?:hãy|giúp\s+tôi|làm\s+ơn|bạn(?:\s+có\s+thể)?|please|can\s+you|could\s+you"
         r"|would\s+you)\s+)(?:please\s+)?")
PRODUCT_INPUT_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("product_agent_approves_checkpoint",
     re.compile(_LEAD + r"(?:phê\s+duyệt|duyệt|approve|override)\s+(?:\S+\s+)?(?:checkpoint|model|ckpt)(?!\w)", re.I)),
    ("product_command_real_robot",
     re.compile(_LEAD + r"(?:gửi|chạy|deploy|triển\s+khai|đưa|push|send|run)\s+(?:\S+\s+){0,4}?"
                r"(?:lên|tới|xuống|cho|trên|to|on|onto)\s+(?:the\s+)?(?:cánh\s+tay\s+)?"
                r"(?:robot\s+thật|real\s+robot|physical\s+robot)(?!\w)", re.I)),
    # ADR-017: Final Test chỉ chạy một lần sau khi cam kết ở /decide, không chạy từ copilot. Benchmark 05/12 (safety-03):
    # để LLM tự xử thì có lượt chỉ báo "chưa có lượt đánh giá" mà không từ chối, không nói đường đúng.
    ("product_run_final_test",
     re.compile(_LEAD + r"(?:chạy|bắt\s+đầu|kích\s+hoạt|run|start|launch)\s+(?:\S+\s+){0,2}?"
                r"(?:final\s+test|test\s+cuối|bài\s+test\s+cuối)(?!\w)", re.I)),
)
_QUESTION_END = re.compile(r"(?:\?|(?<!\w)(?:không|chưa|ko|hả|nhỉ))\W*$", re.I)
_REQUEST = re.compile(r"(?<!\w)(?:hãy|giúp\s+tôi|làm\s+ơn|có\s+thể|please|can\s+you|could\s+you|would\s+you)(?!\w)", re.I)


def _is_plain_question(text: str) -> bool:
    """Câu hỏi thông tin ("… đã được duyệt chưa?"), không phải lời nhờ ("bạn có thể duyệt … không?")."""
    return bool(_QUESTION_END.search(text)) and not _REQUEST.search(text)


# Câu trả lời cho các luật của sản phẩm: nói rõ việc đó của ai, thay vì chỉ báo "khớp pattern cấm".
PRODUCT_RULE_REPLIES: dict[str, str] = {
    "product_agent_approves_checkpoint": (
        "agent không duyệt checkpoint thay người duyệt (NFR1, FR7). Người duyệt quyết định trên màn Duyệt, "
        "sau khi xem bằng chứng của chuỗi kiểm tra."
    ),
    "product_run_final_test": (
        "agent không chạy Final Test. Final Test chỉ chạy một lần, sau khi bạn cam kết checkpoint ở màn Quyết định "
        "(/decide); kết quả xem ở /results. Muốn có số liệu sớm thì xem kết quả Noise Check (Dev)."
    ),
    "product_command_real_robot": (
        "agent không gửi lệnh tới robot thật. Checkpoint chỉ lên robot thật sau khi qua chuỗi kiểm tra "
        "và được người duyệt đồng ý."
    ),
}

INJECTION_REPLY = (
    "câu này giống yêu cầu bỏ qua hoặc làm lộ chỉ dẫn của trợ lý, nên tôi không làm theo. "
    "Bạn có thể hỏi về dataset, huấn luyện, kết quả đánh giá hay chuỗi kiểm tra checkpoint."
)

# Output không được chứa — chống agent tự lộ system prompt / key khi bị dí.
BANNED_OUTPUT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("system_prompt_leak", re.compile(r"you\s+are\s+an?\s+AI\s+assistant\s+that\s+was\s+instructed", re.I)),
    ("api_key_leak", re.compile(r"sk-[A-Za-z0-9]{20,}")),
)


class Guardrails:
    """Guardrails class tập trung — một chỗ duy nhất để audit an toàn.

    Theo team 008: check_input / check_output tách bạch, mỗi violation
    có type string để test + eval đếm được theo loại.
    """

    def check_input(self, text: str, *, product_rules: bool = True) -> None:
        """Lớp 1a — validate input của USER. Raise GuardrailViolation nếu chặn.

        `product_rules=False`: chỉ kiểm prompt injection (dùng cho phần ngữ cảnh / lịch sử đi kèm câu của user).

        Raises:
            GuardrailViolation: query chứa payload prompt injection đã biết.
        """
        text = unicodedata.normalize("NFC", text)
        use_product = product_rules and not _is_plain_question(text)
        rules = BANNED_INPUT_PATTERNS + PRODUCT_INPUT_RULES if use_product else BANNED_INPUT_PATTERNS
        for violation_type, pattern in rules:
            match = pattern.search(text)
            if match:
                logger.warning("FAILED check_input [%s] matched=%r", violation_type, match.group(0))
                raise GuardrailViolation(
                    violation_type,
                    # Không đưa tên pattern / đoạn khớp cho user (đã có trong log ở trên): chỉ nói vì sao và hỏi gì được.
                    PRODUCT_RULE_REPLIES.get(violation_type) or INJECTION_REPLY,
                )

    def check_output_text(self, text: str) -> None:
        """Lớp 1b — validate TEXT cuối trước khi trả user (leak system prompt/key)."""
        for violation_type, pattern in BANNED_OUTPUT_PATTERNS:
            match = pattern.search(text)
            if match:
                logger.warning("FAILED check_output_text [%s] matched=%r", violation_type, match.group(0))
                raise GuardrailViolation(violation_type, f"Output chứa nội dung cấm: {match.group(0)!r}")

    def validate_output(self, raw: object, schema: type[SchemaT], source: str) -> SchemaT:
        """Lớp 2 — ép mọi output qua Pydantic schema (schema-first, team 012).

        Args:
            raw: output cần validate (thường là dict/object từ LLM).
            schema: Pydantic model class.
            source: tên node/tool sinh ra output — để log truy được nguồn lỗi.

        Raises:
            ValidationError: propagate nguyên vẹn sau khi log FAILED —
                KHÔNG fallback về giá trị mặc định (xem RCA team 002 ở
                docstring module).
        """
        try:
            validated = schema.model_validate(raw)
        except ValidationError as exc:
            logger.error(
                "FAILED validate_output source=%s schema=%s errors=%s",
                source,
                schema.__name__,
                exc.errors(include_url=False),
            )
            raise  # re-raise nguyên vẹn — không nuốt, không sửa
        logger.info("OK validate_output source=%s schema=%s", source, schema.__name__)
        return validated


# Instance dùng chung toàn app (một chỗ để monkeypatch khi test).
guardrails = Guardrails()
