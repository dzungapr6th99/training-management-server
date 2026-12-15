"""One bounded workspace per authenticated owner; no client-controlled account IDs."""

import hashlib
import json
import os
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from pathlib import Path
from threading import RLock
from time import time
from uuid import uuid4

LOCK = RLock()
_SCOPE = ContextVar("local_workspace", default=None)


def owner_for(identity, session_id):
    if identity is not None and identity.mode != "dev" and identity.email:
        return "account:" + identity.mode + ":" + identity.email.strip().casefold()
    # Dev mode has roles, not authenticated users. Do not share all engineers' data.
    return "session:" + session_id


@contextmanager
def scope(owner, *, selected=None, operation="update", limit=3):
    token = _SCOPE.set({"owner": owner, "selected": selected, "operation": operation, "limit": limit})
    try:
        yield
    finally:
        _SCOPE.reset(token)


def current(session_id):
    return _SCOPE.get() or {"owner": "session:" + session_id, "selected": None, "operation": "update", "limit": 3}


def _path(owner):
    folder = Path(os.environ.get("LOCAL_AGENT_DRAFT_DIR", "logs/local-agent/user-contexts"))
    return folder / (hashlib.sha256(owner.encode()).hexdigest() + ".json")


def _load(owner):
    path = _path(owner)
    if not path.is_file():
        return {"format": 2, "items": [], "removed": []}
    data = json.loads(path.read_text(encoding="utf-8"))
    # Legacy session files have no authenticated owner binding. Never adopt them implicitly.
    return data if data.get("format") == 2 else {"format": 2, "items": [], "removed": []}


def _write(owner, data):
    path = _path(owner)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def items(session_id):
    with LOCK:
        return deepcopy(sorted(_load(current(session_id)["owner"])["items"], key=lambda row: row["touched"], reverse=True))


def get(session_id, item_id):
    return next((row for row in items(session_id) if row["id"] == item_id), None)


def cards(session_id):
    """Compact identifiers and configuration, not recent raw chat from unrelated work."""
    result = []
    for row in items(session_id):
        config = row.get("config", {})
        result.append({"id": row["id"], "kind": row["kind"], "subject": row.get("subject", {}),
                       "stage": row.get("stage"), "config": {k: config[k] for k in (
                           "task_id", "init_model_id", "dataset_id", "run_name", "steps", "lr", "batch_size",
                           "suites", "trials_per_suite", "version", "model_id",
                       ) if k in config}, "last_request": (row.get("history") or [{}])[-2:][0].get("text", "")[:120]})
    return result


def put(session_id, row):
    """Replace one current snapshot; evict least recently used entries, including their approvals."""
    context = current(session_id)
    with LOCK:
        data = _load(context["owner"])
        previous = next((r for r in data["items"] if r["id"] == row["id"]), {})
        if row.get("revision", 0) < previous.get("revision", 0) and "revision" in row:
            return []  # A delayed history update must not restore an older configuration/approval.
        saved = {**previous, **deepcopy(row), "touched": time(), "revision": previous.get("revision", 0) + 1}
        data["items"] = [r for r in data["items"] if r["id"] != saved["id"]] + [saved]
        data["items"].sort(key=lambda r: r["touched"], reverse=True)
        evicted = data["items"][context["limit"]:]
        data["items"] = data["items"][:context["limit"]]
        if evicted:
            data["removed"] = ([{"kind": r["kind"], "subject": r.get("subject", {})} for r in evicted]
                               + data.get("removed", []))[:context["limit"]]
        _write(context["owner"], data)
        return [r.get("subject", {}) for r in evicted]


def removed(session_id):
    with LOCK:
        return deepcopy(_load(current(session_id)["owner"]).get("removed", []))


def training_subject(draft):
    values = draft.get("values", {})
    return {k: v for k, v in {"model_id": values.get("init_model_id"), "task_id": draft.get("task_id"),
                              "run_name": values.get("run_name"), "job_id": draft.get("job_id")}.items() if v is not None}


def save_training(session_id, draft):
    return put(session_id, {"id": draft["id"], "kind": "training_design", "subject": training_subject(draft),
                            "config": {**draft["values"], "task_id": draft.get("task_id")},
                            "stage": draft["stage"], "draft": draft})


def load_training(session_id):
    context = current(session_id)
    if context["operation"] == "new":
        return None
    rows = items(session_id)
    if context["selected"] is not None:
        rows = [r for r in rows if r["id"] == context["selected"]]
    row = next((r for r in rows if r["kind"] == "training_design" and r.get("draft")), None)
    return deepcopy(row["draft"]) if row else None


def training_for_token(session_id, token):
    return next((deepcopy(r["draft"]) for r in items(session_id) if r["kind"] == "training_design" and r.get("draft")
                 and (r["draft"].get("pending") or {}).get("token") == token), None)


def remember(session_id, capability, request, answer, selected):
    """Keep at most two exchanges per item. Configurations come from tools, not LLM summaries."""
    if answer.action not in {"read", "clarify", "unknown_model"} or capability in {"inventory", "task_guide"}:
        return []
    design = answer.form_patch.get("train_design")
    if capability == "training_design" and not design:
        return []
    row = get(session_id, design["id"]) if design else None
    if row is None:
        from urllib.parse import parse_qs, urlsplit

        query = parse_qs(urlsplit(answer.form_patch.get("suggest_href", "")).query)
        subject = {"model_id": answer.target.model_id} if answer.target else {}
        if query.get("model"):
            subject["model_id"] = query["model"][0]
        if answer.job_id and capability in {"training_job", "evaluation_job"}:
            subject["job_id"] = answer.job_id
        if answer.run_id and capability in {"training_job", "evaluation_job"}:
            subject["run_id"] = answer.run_id
        row = next((r for r in items(session_id) if r["kind"] == capability and subject
                    and r.get("subject") == subject), None)
        if row is None:
            previous = next((r for r in selected if r["kind"] == capability
                             and (not r.get("subject") or r.get("subject") == subject)), None)
            row = deepcopy(previous) if previous else None
        if row is None:
            row = {"id": uuid4().hex, "kind": capability, "subject": subject}
        row["subject"] = subject
        if capability == "screening_form" and query:
            config = {"model_id": subject.get("model_id"), "version": query.get("version", [None])[0],
                             "suites": query.get("suites", [""])[0].split(",") if query.get("suites") else [],
                             "trials_per_suite": int(query.get("trials", [20])[0]),
                             "threshold": float(query.get("thr", [0.8])[0])}
            if row.get("config") != config:
                row["approval"] = None
            row["config"] = config
        elif answer.target:
            row["config"] = answer.target.model_dump()
    history = row.get("history", [])
    row["history"] = [*history, {"role": "user", "text": (request.raw_input or request.message)[:240]},
                      {"role": "assistant", "text": answer.response[:240]}][-4:]
    return put(session_id, row)
