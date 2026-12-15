"""Hợp đồng API đã commit khớp với backend (ADR-012).

Vì sao tồn tại: frontend sinh type từ `apps/ai-frontend/openapi.json`. Đổi
schema / route mà quên xuất lại file thì frontend chạy với type cũ. Fail ở đây
nghĩa là: chạy `python scripts/export_openapi.py`, rồi `pnpm gen:api` trong
`apps/ai-frontend`, commit cả hai file.
"""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_exporter():
    spec = importlib.util.spec_from_file_location("export_openapi", ROOT / "scripts" / "export_openapi.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_committed_openapi_matches_backend():
    exporter = _load_exporter()
    assert exporter.OUT.exists(), "Chưa có openapi.json: chạy python scripts/export_openapi.py"
    assert exporter.OUT.read_text(encoding="utf-8") == exporter.render(), (
        "openapi.json lệch backend: chạy python scripts/export_openapi.py rồi pnpm gen:api"
    )
