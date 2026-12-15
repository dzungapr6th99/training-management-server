"""Inject a case over HTTP and open the existing ai-frontend at its corresponding screen."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import httpx

from tests.fault_injection.cases import adversarial, gate1, input_robustness, preflight
from tests.fault_injection.common import CLIENT_TZ, OUTPUTS, ROOT, dump, latest_run, require_fixture_path
from tests.fault_injection.inject import inject_case, load_cases
from tests.fault_injection.snapshots import stop, wait_http


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", default="G03")
    parser.add_argument("--report", type=Path, default=None,
                        help="thư mục lượt chạy có results.json; mặc định lượt mới nhất trong data/fault-injection/reports")
    parser.add_argument("--api-port", type=int, default=18801)
    parser.add_argument("--frontend-port", type=int, default=13301)
    parser.add_argument("--headless", action="store_true", help="For automated smoke verification")
    parser.add_argument(
        "--seconds", type=float, default=0, help="Auto-close after N seconds; default: close browser or Ctrl+C"
    )
    args = parser.parse_args()
    cid = args.case.upper()
    if not re.fullmatch(r"[A-Z][0-9]{2}", cid):
        parser.error("Case ID must be one letter and two digits")
    cases = load_cases(args.report or latest_run())
    if cid not in cases:
        parser.error("Unknown case ID")
    for port in (args.api_port, args.frontend_port):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", port))
    run_id = f"live-{cid}-" + datetime.now(CLIENT_TZ).strftime("%Y%m%d-%H%M%S-%f")
    runtime = ROOT / "data" / "fault-injection" / run_id
    out = OUTPUTS / run_id
    out.mkdir(parents=True)
    recorded = cid.startswith(("J", "Q", "H"))
    if recorded:
        source = require_fixture_path(Path(cases[cid]["extra"]["runtime"]))
        base = runtime / "recorded"
        shutil.copytree(
            source,
            base,
            ignore=shutil.ignore_patterns("cache", "*.safetensors", "*.pt", "*.pth", "*.bin", "*.mp4", "*.parquet"),
        )
    elif cid.startswith("P"):
        base = runtime / "preflight" / cid
        base.mkdir(parents=True)
        preflight.prepare(base)
    else:
        base = runtime / "gate1"
        if cid.startswith("B"):
            input_robustness.build(base)
        elif cid.startswith("X"):
            adversarial.build(base)
        else:
            gate1.build(base)
        scripts = base / "eval-scripts"
        scripts.mkdir()
        for name in ("dual_orca_pick_sim.py", "policy_server.py"):
            (scripts / name).write_text("# test placeholder, never executed\n", encoding="utf-8")
    api_url = f"http://127.0.0.1:{args.api_port}"
    frontend_url = f"http://127.0.0.1:{args.frontend_port}"
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    servers = []
    with (out / "servers.log").open("w", encoding="utf-8") as log:
        try:
            backend = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "tests.fault_injection.live_api",
                    "--storage",
                    str(base),
                    "--case",
                    cid,
                    "--port",
                    str(args.api_port),
                ],
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                creationflags=flags,
            )
            servers.append(backend)
            wait_http(api_url + "/__fault_injection__", backend)
            frontend = subprocess.Popen(
                [
                    shutil.which("node") or "node",
                    "node_modules/next/dist/bin/next",
                    "dev",
                    "--hostname",
                    "127.0.0.1",
                    "--port",
                    str(args.frontend_port),
                ],
                cwd=ROOT / "apps" / "ai-frontend",
                creationflags=flags,
                env={**os.environ, "BACKEND_URL": api_url, "NEXT_TELEMETRY_DISABLED": "1"},
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            servers.append(frontend)
            wait_http(frontend_url + "/jobs", frontend, timeout=120)
            with httpx.Client(base_url=api_url, timeout=60, trust_env=False) as client:
                result = inject_case(client, cid, cases)
            dump(out / "live-response.json", result)
            dump(
                out / "session.json",
                dict(
                    case_id=cid,
                    runtime=str(base),
                    api_url=api_url,
                    frontend_url=frontend_url + result["route"],
                    source="apps/ai-frontend",
                    recorded_replay=recorded,
                ),
            )
            print(f"Frontend: {frontend_url}{result['route']}\nAPI: {api_url}/docs\nEvidence: {out}", flush=True)
            from playwright.sync_api import Error as PlaywrightError
            from playwright.sync_api import sync_playwright

            with sync_playwright() as pw:
                chrome = (
                    Path(os.environ.get("LOCALAPPDATA", "")) / "ms-playwright/chromium-1248/chrome-win64/chrome.exe"
                )
                browser = pw.chromium.launch(
                    headless=args.headless, **({"executable_path": str(chrome)} if chrome.is_file() else {})
                )
                context = browser.new_context(viewport={"width": 1440, "height": 1000})
                page = context.new_page()
                response = page.goto(frontend_url + result["route"], wait_until="networkidle", timeout=90000)
                if not response or response.status != 200:
                    raise RuntimeError("Frontend page did not return HTTP 200")
                page.screenshot(path=str(out / "frontend.png"), full_page=True)
                text = page.locator("body").inner_text()
                if cid.startswith("P") and result.get("submitted", {}).get("status") == 200:
                    assert result["request"]["body"]["run_name"] in text, "Frontend showed a different job"
                dump(out / "frontend.json", {"url": page.url, "status": response.status, "text": text})
                api_page = context.new_page()
                api_page.goto((out / "live-response.json").as_uri())
                page.bring_to_front()
                started = time.monotonic()
                print(
                    "Ready. Refresh frontend after API calls. Close browser or Ctrl+C to stop test servers.", flush=True
                )
                while not page.is_closed() and (not args.seconds or time.monotonic() - started < args.seconds):
                    try:
                        page.wait_for_timeout(250)
                    except PlaywrightError:
                        if page.is_closed() or not browser.is_connected():
                            break
                        raise
                if browser.is_connected():
                    browser.close()
        except KeyboardInterrupt:
            pass
        finally:
            for process in reversed(servers):
                stop(process)


if __name__ == "__main__":
    main()
