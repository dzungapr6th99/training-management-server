"""Replay one recorded test input over HTTP against an explicitly isolated live test server."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import httpx

from tests.fault_injection.common import latest_run


def load_cases(report: Path):
    return {c["id"]: c for c in json.loads((report / "results.json").read_text(encoding="utf-8"))["cases"]}


def print_result(result):
    # Windows pipes otherwise default to cp1252 and fail on Vietnamese backend reasons.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


def response_record(response):
    try:
        body = response.json()
        kind = "json"
    except ValueError:
        body = {"text": response.text}
        kind = "text"
    return {
        "status": response.status_code,
        "body": body,
        "body_format": kind,
        "content_type": response.headers.get("content-type"),
    }


def inject_case(client: httpx.Client, case_id: str, cases):
    # Require the identity endpoint added by the TEST server; never send mutations to a production URL.
    identity = client.get("/__fault_injection__")
    identity.raise_for_status()
    if identity.json().get("fixture_only") is not True:
        raise ValueError("Refusing to inject into a server without fixture_only identity")
    if identity.json().get("case_id") != case_id:
        raise ValueError("Case differs from live server profile; start preview with the matching --case")
    case = cases[case_id]
    if case_id == "R10":
        client.post(
            "/api/reviews/decisions", json=cases["R05"]["request"]["body"], headers={"X-Role": "reviewer"}
        ).raise_for_status()
    if case_id == "E10":
        client.post("/api/jobs/eval", json=cases["E09"]["request"]["body"])
    if case_id.startswith("P"):
        body = {**case["extra"]["submit_request"], "run_name": f"live_{case_id}_{time.time_ns()}"}
        request = dict(method="POST", url="/api/jobs/train", body=body)
        response = client.post(request["url"], json=body)
        submitted = dict(status=response.status_code, body=response.json())
        if response.status_code != 200:
            return dict(request=request, response=submitted, route="/jobs/new")
        jid = response.json()["id"]
        if case_id == "P06":
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline:
                if client.get(f"/api/jobs/{jid}").json().get("status") == "running":
                    break
                time.sleep(0.1)
            client.post(f"/api/jobs/{jid}/cancel")
        deadline = time.monotonic() + 45
        while time.monotonic() < deadline:
            response = client.get(f"/api/jobs/{jid}")
            if response.json().get("status") in ("failed", "succeeded", "cancelled"):
                break
            time.sleep(0.15)
        return dict(
            request=request,
            submitted=submitted,
            response=dict(status=response.status_code, body=response.json()),
            route=f"/jobs/{jid}",
        )
    request = case["request"]
    response = client.request(
        request["method"],
        request["url"],
        params=request.get("params"),
        json=request.get("body"),
        headers=request.get("headers"),
    )
    if case.get("extra", {}).get("frontend_route"):
        route = case["extra"]["frontend_route"]
    elif case_id.startswith(("G", "N", "X")):
        route = f"/review/fixture_{case_id}/000001"
    elif case_id.startswith("R"):
        model = (request.get("body") or {}).get("model_id") or (request.get("params") or {}).get("model_id")
        route = f"/review/{model}" if model and model != "no-such-model" else "/review"
    else:
        route = "/evals"
    return dict(request=request, response=response_record(response), route=route)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True)
    parser.add_argument("--api-base", default="http://127.0.0.1:18801")
    parser.add_argument("--report", type=Path, default=None,
                        help="thư mục lượt chạy có results.json; mặc định lượt mới nhất trong data/fault-injection/reports")
    args = parser.parse_args()
    with httpx.Client(base_url=args.api_base, timeout=60, trust_env=False) as client:
        result = inject_case(client, args.case.upper(), load_cases(args.report or latest_run()))
    print_result(result)


if __name__ == "__main__":
    main()
