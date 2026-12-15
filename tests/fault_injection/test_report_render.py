"""A report must render with or without frontend captures; missing captures must not become broken links."""

import json
from pathlib import Path

import pytest

from tests.fault_injection.run import render_report


@pytest.mark.parametrize("has_frontend", [False, True])
def test_optional_frontend_note_renders_without_calling_a_string(tmp_path, has_frontend):
    results = {
        "metadata": {"run_id": "render-test", "git_commit": "fixture", "branch": "test", "batch": 2},
        "cases": [],
    }
    (tmp_path / "results.json").write_text(json.dumps(results), encoding="utf-8")
    if has_frontend:
        (tmp_path / "frontend.json").write_text("[]", encoding="utf-8")
    render_report(tmp_path)
    text = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "Frontend hiện tại" in text
    assert ("[text/route frontend](frontend.json)" in text) == has_frontend


def test_report_only_accepts_relative_folder_with_real_case_section(tmp_path, monkeypatch):
    metadata = {"run_id": "relative-report", "git_commit": "fixture", "branch": "test", "batch": 2}
    case = {
        "id": "G03",
        "group": "gate1",
        "title": "Camera",
        "fault": "camera typo",
        "expected": "fail",
        "pointer": "checks[name=cameras_match].status",
        "request": {"method": "GET", "url": "/api/gate1"},
        "response": {"status": 200, "body": {"passed": False, "checks": [{"name": "cameras_match", "status": "fail"}]}},
        "verified": True,
    }
    (tmp_path / "results.json").write_text(json.dumps({"metadata": metadata, "cases": [case]}), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    render_report(Path("."))
    text = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "preview --case G03 --report" in text
