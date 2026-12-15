"""Local metadata trace; never store raw conversation or credentials."""

import hashlib
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock

from src.local_agent.eval_summary import EvalAnswer

logger = logging.getLogger(__name__)
TRACE_PATH = Path("logs/local-agent/trace.jsonl")
_LOCK = Lock()


def write_trace(session_id: str, primary_error: str, answer: EvalAnswer, elapsed_ms: int) -> None:
    event = {
        "timestamp": datetime.now(UTC).isoformat(),
        "session": hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:16],
        "route": "local_fallback",
        "primary_error": primary_error,
        "elapsed_ms": elapsed_ms,
        "action": answer.action,
        "target": answer.target.model_dump() if answer.target else None,
        "base_model_id": answer.base_model_id,
        "scenario": answer.scenario,
        "run_id": answer.run_id,
        "job_id": answer.job_id,
        "tools": answer.tool_calls,
        "unresolved_checkpoint": answer.unknown_checkpoint,
        "checkpoint_candidates": answer.checkpoint_candidates,
        "history_messages_available": answer.history_messages_available,
        "context_selection": answer.context_selection,
        "used_local_model": answer.used_local_model,
        "form_patch_keys": sorted(answer.form_patch),
    }
    try:
        with _LOCK:
            TRACE_PATH.parent.mkdir(parents=True, exist_ok=True)
            with TRACE_PATH.open("a", encoding="utf-8") as file:
                file.write(json.dumps(event, ensure_ascii=False) + "\n")
    except OSError:
        logger.warning("Could not write local-agent trace")
