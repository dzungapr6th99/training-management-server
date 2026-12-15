"""Isolated applications and evidence collection for fault-injection runs."""

from __future__ import annotations

import html
import json
import sqlite3
import struct
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import FastAPI

from src.api.eval_routes import router as eval_router
from src.api.review_routes import router as review_router
from src.api.training_routes import router as training_router
from src.main import wire_eval, wire_training
from src.services.studio_db import StudioPaths

ROOT = Path(__file__).resolve().parents[2]
REPORTS = Path(__file__).resolve().parent / "reports"  # báo cáo hướng dẫn (report.md), có trong repo
# Kết quả mỗi lần chạy (results.json, evidence/, report thô) ghi vào vùng dữ liệu test, Git bỏ qua: người dùng tự chạy.
OUTPUTS = ROOT / "data" / "fault-injection" / "reports"
NORM_FILE = "policy_preprocessor_step_3_normalizer_processor.safetensors"
CLIENT_TZ = timezone(timedelta(hours=7))


def latest_run() -> Path:
    """Lượt chạy mới nhất (có results.json) trong OUTPUTS; cho preview / inject khi không truyền --report."""
    runs = sorted((p for p in OUTPUTS.glob("*") if (p / "results.json").is_file()), key=lambda p: p.stat().st_mtime)
    if not runs:
        raise SystemExit(f"Chưa có lượt chạy nào trong {OUTPUTS}: chạy `python -m tests.fault_injection.run` hoặc "
                         "`python -m tests.fault_injection.continue_run` trước, hoặc truyền --report <thư mục có results.json>")
    return runs[-1]


def require_fixture_path(path: Path) -> Path:
    """Refuse production DB/data paths, including symlinks escaping the sandbox tree."""
    resolved = Path(path).resolve()
    fixture_root = (ROOT / "data" / "fault-injection").resolve()
    if resolved == fixture_root or not resolved.is_relative_to(fixture_root):
        raise ValueError(f"Fault injection only accepts paths below {fixture_root}: {resolved}")
    return resolved


def dump(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_api_view(folder: Path, record):
    """Render stored evidence only; never changes the captured response or product frontend."""
    text = json.dumps(record["response"], ensure_ascii=False, indent=2)
    scope = (
        "CUDA thật trên bản sao dataset; DB/cache/output kiểm riêng"
        if record["group"] == "gpu_real"
        else "API sản phẩm trên fixture/DB giả; không đánh giá model thật"
    )
    page = (
        "<!doctype html><html lang='vi'><meta charset='utf-8'><title>API evidence</title>"
        "<style>body{font:17px system-ui;max-width:1200px;margin:32px;background:#f6f8fa;color:#17202a}"
        "pre{background:white;border:1px solid #ccc;padding:20px;white-space:pre-wrap;overflow-wrap:anywhere}"
        "h1{font-size:25px}code{font-size:15px}</style>"
        f"<h1>{html.escape(record['id'] + ' · ' + record['title'])}</h1><p>{html.escape(scope)}. Đây là ảnh API, không phải frontend.</p>"
        f"<p><b>Điểm đọc JSON:</b> {html.escape(record['pointer'])}</p>"
        f"<p><b>Kỳ vọng:</b> {html.escape(record['expected'])}</p><pre>{html.escape(text)}</pre></html>"
    )
    (folder / "api.html").write_text(page, encoding="utf-8")


def insert(con: sqlite3.Connection, table: str, **values) -> None:
    # Names come exclusively from this test suite; values are always SQL parameters.
    cols = ",".join(values)
    con.execute(f"INSERT INTO {table} ({cols}) VALUES ({','.join('?' for _ in values)})", tuple(values.values()))


def normalizer(path: Path, values: list[float], *, key="observation.state.std", dtype="F32", shape=None) -> None:
    raw = struct.pack(f"<{len(values)}f", *values)
    header = json.dumps(
        {key: {"dtype": dtype, "shape": [len(values)] if shape is None else shape, "data_offsets": [0, len(raw)]}}
    ).encode()
    header += b" " * (-len(header) % 8)
    path.write_bytes(struct.pack("<Q", len(header)) + header + raw)


def make_app(paths: StudioPaths, review_db: Path, *, isaac=None, scripts=None, budget=24.0) -> FastAPI:
    # Never let test setup, --serve, or frontend captures open a real backend DB.
    for path in (paths.db, paths.data_root, paths.assets_root, review_db):
        if path is None:
            raise ValueError("Fault injection requires explicit fake DB/data/asset/review paths")
        require_fixture_path(path)
    app = FastAPI(title="Fault injection sandbox — synthetic data")
    wire_training(app, paths, review_db_path=str(review_db))
    wire_eval(app, paths, isaac_python=isaac, scripts_dir=scripts, budget_hours=budget)
    app.include_router(training_router, prefix="/api")
    app.include_router(review_router, prefix="/api")
    app.include_router(eval_router, prefix="/api")
    return app


class Evidence:
    def __init__(self, out: Path, runtime: Path):
        self.out = out
        self.runtime = runtime
        self.records = []

    def capture(
        self,
        client,
        *,
        case_id,
        group,
        title,
        fault,
        expected,
        pointer,
        method="GET",
        url="/api/gate1",
        params=None,
        body=None,
        headers=None,
        verify=None,
        extra=None,
    ):
        response = client.request(method, url, params=params, json=body, headers=headers)
        try:
            payload = response.json()
            body_format = "json"
        except ValueError:
            payload = {"text": response.text}
            body_format = "text"
        verdict = True if verify is None else bool(verify(response.status_code, payload))
        record = dict(
            id=case_id,
            group=group,
            title=title,
            fault=fault,
            expected=expected,
            pointer=pointer,
            request=dict(method=method, url=url, params=params, body=body, headers=headers),
            response=dict(
                status=response.status_code,
                body=payload,
                body_format=body_format,
                content_type=response.headers.get("content-type"),
            ),
            verified=verdict,
            extra=extra or {},
            timestamp=datetime.now(CLIENT_TZ).isoformat(),
        )
        self.records.append(record)
        folder = self.out / "evidence" / case_id
        dump(folder / "request.json", record["request"])
        dump(folder / "response.json", record["response"])
        dump(folder / "case.json", record)
        (folder / "raw-response.txt").write_text(response.text, encoding="utf-8")
        write_api_view(folder, record)
        print(f"{case_id}: HTTP {response.status_code} {'OK' if verdict else 'MISMATCH'}", flush=True)
        return response

    def finish(self, metadata):
        dump(self.out / "results.json", dict(metadata=metadata, cases=self.records))


def selected_check(body, name):
    return next((c for c in body.get("checks", []) if c["name"] == name), None)
