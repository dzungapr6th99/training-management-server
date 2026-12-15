"""Reject bad eval requests through real API without starting Isaac or a model."""

import sys
from pathlib import Path

from fastapi.testclient import TestClient

from tests.fault_injection.common import make_app


def run(evidence, paths):
    scripts = paths.data_root / "eval-scripts"
    scripts.mkdir()
    for name in ("dual_orca_pick_sim.py", "policy_server.py"):
        (scripts / name).write_text("# placeholder: never executed\n", encoding="utf-8")
    # The environment paths exist so validation can reach later checks. No worker is started.
    from src.services.studio_db import StudioPaths

    eval_paths = StudioPaths(
        db=paths.db, data_root=paths.data_root, assets_root=paths.assets_root, train_python=Path(sys.executable)
    )
    app = make_app(eval_paths, paths.data_root / "review.db", isaac=eval_paths.train_python, scripts=scripts)
    app.state.job_runner.ensure_started = lambda: None
    svc = app.state.eval_service
    good = dict(task_id="dual_orca_pick", model_id="fixture_G01/000001")
    cases = [
        ("E01", "Model eval không tồn tại", {**good, "model_id": "missing"}, 404, "model"),
        ("E02", "Task eval không tồn tại", {**good, "task_id": "missing"}, 404, "task"),
        ("E03", "Model lệch camera của task", {**good, "model_id": "fixture_G03/000001"}, 400, "camera"),
        ("E04", "Xác nhận không chọn suite", {**good, "level": "confirm"}, 400, "ít nhất một suite"),
    ]
    with TestClient(app, raise_server_exceptions=False) as client:
        for cid, title, body, code, message in cases:
            evidence.capture(
                client,
                case_id=cid,
                group="eval_protocol",
                title=title,
                fault=str(body),
                expected=f"HTTP {code}; detail chứa '{message}'; không chạy policy/sim",
                pointer="detail",
                method="POST",
                url="/api/jobs/eval",
                body=body,
                verify=lambda status, data, e=code, m=message: status == e and m in data.get("detail", ""),
            )
        evidence.capture(
            client,
            case_id="E05",
            group="eval_protocol",
            title="Suite không tồn tại",
            fault="confirm_suites=no-such-suite",
            expected="HTTP 400",
            pointer="detail",
            url="/api/eval-protocols/dual_orca_pick/estimate",
            params={"confirm_suites": "no-such-suite"},
            verify=lambda code, data: code == 400,
        )
        svc.budget_hours = 0.00001
        evidence.capture(
            client,
            case_id="E06",
            group="eval_protocol",
            title="Eval vượt ngân sách",
            fault="budget_hours=0.00001; model/task hợp lệ",
            expected="HTTP 400",
            pointer="detail",
            method="POST",
            url="/api/jobs/eval",
            body=good,
            verify=lambda code, data: code == 400 and "vượt ngân sách" in data.get("detail", ""),
        )
        svc.budget_hours = 24.0
        svc.isaac_python = None
        evidence.capture(
            client,
            case_id="E07",
            group="eval_protocol",
            title="Chưa cấu hình Python Isaac",
            fault="isaac_python=None",
            expected="HTTP 400",
            pointer="detail",
            method="POST",
            url="/api/jobs/eval",
            body=good,
            verify=lambda code, data: code == 400 and "STUDIO_ISAAC_PYTHON" in data.get("detail", ""),
        )
        evidence.capture(
            client,
            case_id="E08",
            group="eval_protocol",
            title="Báo cáo không tồn tại",
            fault="report_id=missing",
            expected="HTTP 404",
            pointer="detail",
            url="/api/eval-reports/missing",
            verify=lambda code, data: code == 404,
        )
        svc.isaac_python = eval_paths.train_python
        evidence.capture(
            client,
            case_id="E09",
            group="eval_protocol",
            title="Request eval hợp lệ vào hàng chờ",
            fault="Mẫu chuẩn; Python và script placeholder chỉ kiểm validation, worker bị tắt",
            expected="HTTP 200; có id/report_id; không chạy policy/sim",
            pointer="id; report_id",
            method="POST",
            url="/api/jobs/eval",
            body=good,
            verify=lambda code, data: code == 200 and isinstance(data.get("id"), int) and bool(data.get("report_id")),
        )
        evidence.capture(
            client,
            case_id="E10",
            group="eval_protocol",
            title="Chặn eval trùng đang chờ",
            fault="Gửi lại E09 với cùng model/task",
            expected="HTTP 409",
            pointer="detail",
            method="POST",
            url="/api/jobs/eval",
            body=good,
            verify=lambda code, data: code == 409 and "đã có job" in data.get("detail", ""),
        )
