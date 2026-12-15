"""Capture actual API responses and the unchanged Next.js frontend on isolated local servers."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from tests.fault_injection.common import ROOT, dump, write_api_view
from tests.fault_injection.run import render_report


def wait_http(url, process, timeout=90):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if process.poll() is not None:
            raise RuntimeError(f"Server stopped with code {process.returncode}; see snapshot-server.log")
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                if response.status == 200:
                    return
        except (OSError, urllib.error.URLError):
            time.sleep(0.25)
    raise TimeoutError(f"Server did not become ready: {url}")


def stop(process):
    if process is None or process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True, check=False)
    else:
        process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--frontend", action="store_true")
    parser.add_argument("--api-port", type=int, default=18800)
    parser.add_argument("--frontend-port", type=int, default=13300)
    args = parser.parse_args()
    out = args.report.resolve()
    results = json.loads((out / "results.json").read_text(encoding="utf-8"))
    runtime = Path(results["metadata"]["runtime"])
    from playwright.sync_api import sync_playwright

    servers = []
    pictures = []
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    log = (out / "snapshot-server.log").open("w", encoding="utf-8")

    def start_backend(base):
        proc = subprocess.Popen(
            [sys.executable, "-m", "tests.fault_injection.run", "--serve", str(base), "--port", str(args.api_port)],
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            creationflags=flags,
        )
        servers.append(proc)
        wait_http(f"http://127.0.0.1:{args.api_port}/api/jobs", proc)
        return proc

    try:
        with sync_playwright() as pw:
            chrome = (
                Path(os.environ.get("LOCALAPPDATA", ""))
                / "ms-playwright"
                / "chromium-1248"
                / "chrome-win64"
                / "chrome.exe"
            )
            browser = pw.chromium.launch(
                headless=True, **({"executable_path": str(chrome)} if chrome.is_file() else {})
            )
            page = browser.new_page(viewport={"width": 1440, "height": 1000}, device_scale_factor=1)
            for case in results["cases"]:
                folder = out / "evidence" / case["id"]
                write_api_view(folder, case)
                page.goto((folder / "api.html").as_uri(), wait_until="load")
                page.screenshot(path=str(folder / "api.png"), full_page=True)
            if args.frontend:
                # Refuse to collide with a user-owned server.
                for port in (args.api_port, args.frontend_port):
                    with socket.socket() as sock:
                        sock.bind(("127.0.0.1", port))
                initial_base = runtime / "gate1"
                if not (initial_base / "studio.db").is_file():
                    initial_base = Path(results["cases"][0]["extra"]["runtime"])
                backend = start_backend(initial_base)
                frontend_root = ROOT / "apps" / "ai-frontend"
                env = {**os.environ, "BACKEND_URL": f"http://127.0.0.1:{args.api_port}", "NEXT_TELEMETRY_DISABLED": "1"}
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
                    cwd=frontend_root,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    creationflags=flags,
                )
                servers.append(frontend)
                wait_http(f"http://127.0.0.1:{args.frontend_port}/review", frontend, timeout=120)

                def front(case_id, route, filename="frontend.png"):
                    folder = out / "evidence" / case_id
                    response = page.goto(
                        f"http://127.0.0.1:{args.frontend_port}{route}", wait_until="networkidle", timeout=90000
                    )
                    # Use the product's existing scrollable log, just as a user scrolling to the final error.
                    if route.startswith("/jobs/") and page.locator("pre.log").count():
                        page.locator("pre.log").evaluate("node => { node.scrollTop = node.scrollHeight; }")
                    page.screenshot(path=str(folder / filename), full_page=True)
                    item = dict(
                        case_id=case_id,
                        route=route,
                        status=response.status if response else None,
                        screenshot=f"evidence/{case_id}/{filename}",
                        text=page.locator("body").inner_text(),
                    )
                    pictures.append(item)
                    dump(out / "frontend.json", pictures)
                    if not response or response.status != 200:
                        raise RuntimeError(f"Frontend screenshot route failed: {route}")

                for case in results["cases"]:
                    if case["group"] in ("gate1", "normalizer", "adversarial"):
                        front(case["id"], f"/review/fixture_{case['id']}/000001")
                    elif case["group"] == "gpu_real" and "job_id" in case["extra"]:
                        front(case["id"], f"/jobs/{case['extra']['job_id']}")
                if any(c["id"] == "G01" for c in results["cases"]):
                    front("G01", "/jobs/new", "frontend-train-form.png")
                if any(c["id"] == "E01" for c in results["cases"]):
                    front("E01", "/evals", "frontend-evals.png")
                stop(backend)
                for case in results["cases"]:
                    if case["group"] in ("preflight", "job_lifecycle", "input_robustness") or (
                        case["group"] == "eval_execution"
                        and case["extra"].get("frontend_route", "").startswith("/jobs/")
                    ):
                        backend = start_backend(Path(case["extra"]["runtime"]))
                        route = case["extra"].get("frontend_route")
                        if route is None:
                            route = f"/jobs/{case['extra']['job_id']}" if "job_id" in case["extra"] else "/jobs/new"
                        front(case["id"], route)
                        stop(backend)
            browser.close()
        render_report(out)
        print(f"API screenshots: {len(results['cases'])}; frontend screenshots: {len(pictures)}")
    finally:
        for process in reversed(servers):
            stop(process)
        log.close()


if __name__ == "__main__":
    main()
