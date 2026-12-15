"""Bound the existing UI chat transcript before sending it to Ollama."""

import re
from urllib.parse import quote

from src.local_agent.checkpoint_lookup import checkpoint_codes

_START = re.compile(r"(?:^|\n\n)Lịch sử hội thoại:\r?\n")
_END = re.compile(r"\r?\n\r?\nTin nhắn mới của User:")
_TURN = re.compile(r"^(User|Agent):\s*", re.MULTILINE)


def recent_history(message: str) -> list[dict[str, str]]:
    if not (start := _START.search(message)):
        return []
    before_current = _END.split(message[start.end():], maxsplit=1)
    if len(before_current) != 2:
        return []
    transcript = before_current[0]
    turns = list(_TURN.finditer(transcript))
    items = []
    for i in range(max(0, len(turns) - 6), len(turns)):
        turn = turns[i]
        end = turns[i + 1].start() if i + 1 < len(turns) else len(transcript)
        content = " ".join(transcript[turn.end():end].split())[:240]
        if content:
            items.append({"role": "user" if turn[1] == "User" else "assistant", "text": content})
    return items


def page_header(message):
    """Pass page identity, never the UI's cached form values or unscreened transcript."""
    block = message.split("\n\n", 1)[0]
    lines = block.splitlines()
    marker = "[Ngữ cảnh Pipeline Modal]" if block.startswith("[Ngữ cảnh Pipeline Modal]") else "[Ngữ cảnh Form Copilot]"
    allowed = ("Trang hiện tại user đang xem: /", "Checkpoint: ", "model_id: ", "stage: ", "Tác vụ: ")
    return "\n".join([marker, *[line[:300] for line in lines if line.startswith(allowed)]])


def scoped_request(request, rows, *, include_history=True):
    """Construct downstream history exclusively from selected, owner-bound work items."""
    question = request.raw_input or request.message
    header = page_header(request.message)
    history = []
    if rows:
        primary = rows[0]
        subject = primary.get("subject", {})
        config = primary.get("config", {})
        if not checkpoint_codes(question):
            if subject.get("model_id"):
                header = "[Ngữ cảnh Form Copilot]\nTrang hiện tại user đang xem: /checkpoints/" + quote(subject["model_id"], safe="/")
                if config.get("version"):
                    header += f"\nCheckpoint: {subject['model_id']} · kịch bản {config['version']} / dev · ngưỡng {config.get('threshold', 0.8)}"
            elif subject.get("job_id"):
                header = f"[Ngữ cảnh Form Copilot]\nTrang hiện tại user đang xem: /jobs/{subject['job_id']}"
        # Retain whole short exchanges, at most six turns in total. Exact numbers live in config.
        if include_history:
            for row in rows:
                history.extend(row.get("history", [])[-2:])
    history = history[:6]
    parts = [header]
    if history:
        transcript = "\n".join(f"{'User' if t['role'] == 'user' else 'Agent'}: {t['text'][:240]}" for t in history)
        parts.append("Lịch sử hội thoại:\n" + transcript)
    parts.append("Tin nhắn mới của User: " + question)
    return request.model_copy(update={"message": "\n\n".join(parts), "raw_input": question}), len(history)
