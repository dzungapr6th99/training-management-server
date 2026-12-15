"""Xuất hợp đồng API của backend ra `apps/ai-frontend/openapi.json` (ADR-012).

Chạy từ thư mục gốc repo:

    .venv/bin/python scripts/export_openapi.py
    cd apps/ai-frontend && pnpm gen:api     # sinh type TypeScript từ file này

File được commit để thay đổi hợp đồng hiện rõ trong diff của PR (Long duyệt).
`tests/test_openapi_contract.py` fail nếu file lệch với backend.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "apps" / "ai-frontend" / "openapi.json"


def render() -> str:
    sys.path.insert(0, str(ROOT))
    os.environ.setdefault("HF_SMALL_FILES", "false")  # chỉ cần schema: không tải trước file từ Hugging Face khi import app
    from src.main import app

    return json.dumps(app.openapi(), ensure_ascii=False, indent=2, sort_keys=True) + "\n"


if __name__ == "__main__":
    OUT.write_text(render(), encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")
