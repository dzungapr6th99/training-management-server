"""Dependency rule — lợi ích Clean Architecture trên layout của Technical Book (ADR-009).

Vì sao tồn tại: layout thư mục giữ nguyên theo book (chapter-02), nhưng chiều phụ
thuộc phải một chiều để đổi framework/LLM không lan ra tầng khác:

    api  →  agents       →  services
    api  →  local_agent  →  services   (agent dự phòng chạy model local, cùng tầng với agents)
    (models, config: không import gì trong src — ai cũng dùng được)

Và framework nằm ở rìa: `api` không chạm LangGraph/LangChain (đi qua
`src/agents/runner.py`), lõi `models`/`config` không chạm framework nào.

Test đọc AST (kể cả import trong function) — import sai chiều là fail ngay,
kèm tên file + dòng để sửa.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"

# Layer -> các package trong src được phép import (ngoài chính nó).
ALLOWED_SRC_IMPORTS: dict[str, set[str]] = {
    "config": set(),
    "models": set(),
    "services": {"config", "models"},
    "agents": {"services", "models", "config"},
    "local_agent": {"services", "models", "config"},
    "api": {"agents", "local_agent", "models", "config"},
}

# Layer -> thư viện framework bị cấm import trực tiếp.
BANNED_FRAMEWORKS: dict[str, set[str]] = {
    "config": {"fastapi", "langchain", "langchain_core", "langchain_openai", "langgraph", "openai"},
    "models": {"fastapi", "langchain", "langchain_core", "langchain_openai", "langgraph", "openai"},
    "services": {"fastapi", "langgraph"},
    "agents": {"fastapi"},
    "local_agent": {"fastapi", "langgraph"},
    "api": {"langchain", "langchain_core", "langchain_openai", "langgraph", "openai"},
}


def _layer_of(path: Path) -> str | None:
    rel = path.relative_to(SRC)
    if rel.parts[0] == "config.py":
        return "config"
    return rel.parts[0] if len(rel.parts) > 1 else None  # main.py, __init__.py: composition root


def _imports(path: Path) -> list[tuple[str, int]]:
    """Trả (module tuyệt đối, dòng) cho mọi import trong file."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    package = ".".join(("src",) + path.relative_to(SRC).with_suffix("").parts[:-1])
    found: list[tuple[str, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found += [(alias.name, node.lineno) for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:  # relative import -> quy về tuyệt đối
                base = package.split(".")[: len(package.split(".")) - node.level + 1]
                module = ".".join(base + ([node.module] if node.module else []))
            else:
                module = node.module or ""
            found.append((module, node.lineno))
    return found


def _violations() -> list[str]:
    errors: list[str] = []
    for path in sorted(SRC.rglob("*.py")):
        layer = _layer_of(path)
        if layer is None:
            continue
        where = path.relative_to(SRC.parent)
        for module, line in _imports(path):
            parts = module.split(".")
            if parts[0] == "src" and len(parts) > 1:
                target = "config" if parts[1] == "config" else parts[1]
                if target != layer and target not in ALLOWED_SRC_IMPORTS[layer]:
                    errors.append(f"{where}:{line} — '{layer}' không được import 'src.{target}' ({module})")
            elif parts[0] in BANNED_FRAMEWORKS[layer]:
                errors.append(f"{where}:{line} — '{layer}' không được import framework '{parts[0]}' ({module})")
    return errors


def test_layers_only_depend_inward():
    violations = _violations()
    assert not violations, "Vi phạm dependency rule (ADR-009):\n" + "\n".join(violations)


@pytest.mark.parametrize("layer", sorted(ALLOWED_SRC_IMPORTS))
def test_every_rule_layer_exists(layer):
    # Rule cho layer không tồn tại = rule chết; đổi tên thư mục thì phải sửa rule.
    assert (SRC / layer).is_dir() or (SRC / f"{layer}.py").is_file()
