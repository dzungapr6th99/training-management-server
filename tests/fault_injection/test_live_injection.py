"""HTTP injection must refuse real or mismatched servers before replaying any case input."""

import io
import json
import sys

import httpx
import pytest

from tests.fault_injection.inject import inject_case, print_result


@pytest.mark.parametrize(
    ("status", "identity"),
    [(404, {"detail": "Not Found"}), (200, {"fixture_only": False}), (200, {"fixture_only": True, "case_id": "P01"})],
)
def test_refuses_nonfixture_or_mismatched_server_before_sending_case(status, identity):
    calls = []

    def handle(request):
        calls.append((request.method, request.url.path))
        return httpx.Response(status, json=identity)

    with httpx.Client(base_url="http://test-only", transport=httpx.MockTransport(handle)) as client:
        with pytest.raises((ValueError, httpx.HTTPStatusError)):
            inject_case(client, "G03", {"G03": {"request": {"method": "POST", "url": "/must-not-be-called"}}})
    assert calls == [("GET", "/__fault_injection__")]


def test_cli_can_print_vietnamese_when_windows_pipe_defaults_to_cp1252(monkeypatch):
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding="cp1252")
    try:
        with monkeypatch.context() as patch:
            patch.setattr(sys, "stdout", stream)
            print_result({"reason": "Cổng 1 chưa đạt; camera không khớp"})
            stream.flush()
        assert json.loads(raw.getvalue().decode("utf-8"))["reason"] == "Cổng 1 chưa đạt; camera không khớp"
    finally:
        stream.detach()


def test_plaintext_500_can_be_injected_and_saved_without_json_decode_error():
    def handle(request):
        if request.url.path == "/__fault_injection__":
            return httpx.Response(200, json={"fixture_only": True, "case_id": "B01"})
        return httpx.Response(500, text="Internal Server Error")

    cases = {
        "B01": {
            "request": {"method": "GET", "url": "/api/gate1", "params": {"model_id": "fixture_B01/000001"}},
            "extra": {"frontend_route": "/review/fixture_B01/000001"},
        }
    }
    with httpx.Client(base_url="http://test-only", transport=httpx.MockTransport(handle)) as client:
        result = inject_case(client, "B01", cases)
    assert result["response"]["status"] == 500
    assert result["response"]["body_format"] == "text"
    assert result["response"]["body"]["text"] == "Internal Server Error"
    assert result["route"] == "/review/fixture_B01/000001"
