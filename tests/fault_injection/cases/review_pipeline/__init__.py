"""Exercise real review endpoints and pipeline stop semantics."""

from fastapi.testclient import TestClient

from tests.fault_injection.common import make_app


def run(evidence, paths):
    app = make_app(paths, paths.data_root / "review.db")
    bad, good = "fixture_G03/000001", "fixture_G01/000001"
    cases = [
        ("R01", "Engineer không được duyệt", "engineer", dict(model_id=good, decision="approve", reviewer="Dat"), 403),
        (
            "R02",
            "Không approve model fail cổng 1",
            "reviewer",
            dict(model_id=bad, decision="approve", reviewer="Dat"),
            409,
        ),
        ("R03", "Reject cần lý do", "reviewer", dict(model_id=bad, decision="reject", reviewer="Dat"), 422),
        ("R04", "Override cần lý do", "reviewer", dict(model_id=bad, decision="override", reviewer="Dat"), 422),
        (
            "R05",
            "Override có lý do được ghi",
            "reviewer",
            dict(model_id=bad, decision="override", reviewer="Dat", reason="Synthetic test only; no deployment"),
            200,
        ),
        ("R06", "Approve mẫu chuẩn", "reviewer", dict(model_id=good, decision="approve", reviewer="Dat"), 200),
    ]
    with TestClient(app, raise_server_exceptions=False) as client:
        for cid, title, role, body, status in cases:
            evidence.capture(
                client,
                case_id=cid,
                group="review_pipeline",
                title=title,
                fault=f"X-Role={role}; body={body}",
                expected=f"HTTP {status}",
                pointer="detail (lỗi) hoặc decision/reason/gate1_passed (quyết định đã lưu)",
                method="POST",
                url="/api/reviews/decisions",
                body=body,
                headers={"X-Role": role},
                verify=lambda code, data, e=status: code == e,
            )
        for cid, model, expected in [("R07", "fixture_G02/000001", "data"), ("R08", bad, "gate1")]:
            evidence.capture(
                client,
                case_id=cid,
                group="review_pipeline",
                title=f"Pipeline dừng tại {expected}",
                fault=f"Dùng model {model} có lỗi đã cài",
                expected=f"HTTP 200; stopped_at={expected}",
                pointer="stopped_at; steps[].status/checks",
                url="/api/pipeline",
                params={"model_id": model},
                verify=lambda code, data, e=expected: code == 200 and data.get("stopped_at") == e,
            )
        evidence.capture(
            client,
            case_id="R09",
            group="review_pipeline",
            title="Model không tồn tại",
            fault="model_id=no-such-model",
            expected="HTTP 404",
            pointer="detail",
            params={"model_id": "no-such-model"},
            verify=lambda code, data: code == 404,
        )
        evidence.capture(
            client,
            case_id="R10",
            group="review_pipeline",
            title="Lịch sử override giữ dấu cổng 1 fail",
            fault="Đọc lại quyết định R05",
            expected="HTTP 200; override; gate1_passed=false; có reason",
            pointer="[0].decision/reason/gate1_passed",
            url="/api/reviews/decisions",
            params={"model_id": bad},
            verify=lambda code, data: (
                code == 200
                and data[0]["decision"] == "override"
                and data[0]["gate1_passed"] is False
                and bool(data[0]["reason"])
            ),
        )
