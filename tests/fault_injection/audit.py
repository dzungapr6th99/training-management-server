"""Verify that a completed report's saved JSON, images and links agree with its results."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from tests.fault_injection.common import dump


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument(
        "--allow-findings", action="store_true", help="Accept explicitly classified observed gaps, not harness failures"
    )
    args = parser.parse_args()
    out = args.report.resolve()
    result = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert result["metadata"]["runner_error"] is None, "runner did not finish"
    if (out / "source-after.json").is_file():
        assert json.loads((out / "source-after.json").read_text(encoding="utf-8"))["all_unchanged"], (
            "original dataset changed"
        )
    cases = result["cases"]
    assert cases and len({c["id"] for c in cases}) == len(cases), "missing or duplicate cases"
    images = 0
    for case in cases:
        folder = out / "evidence" / case["id"]
        log_path = folder / "job-log.json"
        known_windows_error = (
            result["metadata"].get("batch") == "gpu"
            and log_path.is_file()
            and "WinError 1314" in log_path.read_text(encoding="utf-8")
        )
        assert case["verified"] or (
            args.allow_findings and (case.get("extra", {}).get("finding_type") or known_windows_error)
        ), case["id"]
        assert json.loads((folder / "request.json").read_text(encoding="utf-8")) == case["request"]
        assert json.loads((folder / "response.json").read_text(encoding="utf-8")) == case["response"]
        assert (folder / "api.html").is_file()
        if (folder / "input-manifest.json").is_file():
            for entry in json.loads((folder / "input-manifest.json").read_text(encoding="utf-8")):
                assert hashlib.sha256((folder / entry["saved_input"]).read_bytes()).hexdigest() == entry["sha256"]
        for picture in folder.glob("*.png"):
            assert picture.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"), picture
            images += 1
    frontend = json.loads((out / "frontend.json").read_text(encoding="utf-8"))
    for shot in frontend:
        assert shot["status"] == 200, shot
        assert (out / shot["screenshot"]).is_file(), shot
        if shot["route"].startswith("/jobs/") and shot["route"] != "/jobs/new":
            if shot["case_id"].startswith("P"):
                assert f"fault_{shot['case_id']}" in shot["text"], "frontend displayed a different fixture job"
            else:
                case = next(c for c in cases if c["id"] == shot["case_id"])
                expected_id = case["extra"].get("job_id")
                assert expected_id is None or f"#{expected_id}" in shot["text"], (
                    "frontend displayed a different saved job"
                )
    for link in re.findall(r"\]\(([^)]+)\)", (out / "report.md").read_text(encoding="utf-8")):
        if not link.startswith(("http:", "https:", "#")):
            assert (out / link.split("#")[0]).exists(), f"broken report link: {link}"
    suite = ET.parse(out / "baseline.junit.xml").getroot().find("testsuite")
    assert suite.get("failures") == "0" and suite.get("errors") == "0"
    summary = dict(
        cases=len(cases),
        matched=sum(c["verified"] for c in cases),
        findings=sum(not c["verified"] for c in cases),
        png_files=images,
        api_png=sum((out / "evidence" / c["id"] / "api.png").is_file() for c in cases),
        frontend_png=len(frontend),
        baseline_tests=int(suite.get("tests")),
        baseline_skipped=int(suite.get("skipped")),
        broken_links=0,
    )
    dump(out / "verification.json", summary)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
