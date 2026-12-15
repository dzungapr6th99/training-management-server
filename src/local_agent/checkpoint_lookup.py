"""Resolve checkpoint-shaped user input against the local model catalog."""

import re

_CODE = re.compile(
    r"(?<![\w/-])(?P<run>run[ _-]+\d+|(?=[\w.-]*[A-Za-z_-])[\w.-]+)"
    r"\s*/\s*(?P<step>\d{1,9})(?![\w/-])",
    re.I,
)
_BARE_STEP = re.compile(r"(?<![\w/])\d{6}(?![\w/])")
_LABELED_STEP = re.compile(r"\b(?:checkpoint|model)\s*[:#]?\s*(\d{3,9})(?![\w/])", re.I)


def _run_key(run: str) -> str:
    return re.sub(r"[ _-]+", "-", run.casefold())


def checkpoint_codes(text: str) -> list[str]:
    return list(dict.fromkeys(
        f"{re.sub(r' +', '-', match['run'])}/{match['step']}" for match in _CODE.finditer(text)
    ))


def checkpoint_steps(text: str) -> list[str]:
    text = _CODE.sub("", text)
    return list(dict.fromkeys(_BARE_STEP.findall(text) + _LABELED_STEP.findall(text)))


def confirmed_code(text: str) -> str | None:
    text = re.sub(r"^(?:chọn|chon)\s+", "", text.strip(), flags=re.I).rstrip(".")
    return checkpoint_codes(text)[0] if _CODE.fullmatch(text) else None


def _parts(code: str) -> tuple[str, str] | None:
    run, sep, step = code.rpartition("/")
    if not sep:
        run, step = "", code
    return (_run_key(run), step.lstrip("0") or "0") if step.isascii() and step.isdigit() else None


def exact_aliases(code: str, catalog: list[str]) -> list[str]:
    """Case, separators and zero padding can change without changing the numeric step."""
    if not (query := _parts(code)):
        return []
    run, step = query
    return [
        item for item in catalog if (candidate := _parts(item)) and candidate[1] == step
        and (not run or candidate[0] == run)
    ]


def edit_distance(left: str, right: str) -> int:
    """Count insertions, deletions and substitutions."""
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


def find_similar_checkpoints(code: str, catalog: list[str], *, limit: int = 3) -> list[str]:
    if not (query := _parts(code)):
        return []
    run, step = query
    ranked = []
    for model_id in catalog:
        if not (candidate := _parts(model_id)):
            continue
        other_run, other_step = candidate
        run_edits = edit_distance(run, other_run) if run else 0
        step_edits = edit_distance(step, other_step)
        if run_edits <= 2 and step_edits <= 2:
            ranked.append((run_edits, step_edits, abs(int(step) - int(other_step)), model_id))
    if run and any(entry[0] == 0 for entry in ranked):
        ranked = [entry for entry in ranked if entry[0] == 0]
    return [entry[-1] for entry in sorted(ranked)[:limit]]
