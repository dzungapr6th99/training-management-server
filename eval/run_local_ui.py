"""Real frontend + real chat/Qwen + one real one-trial screening job.

No interception, mocked API, direct tool calls or isolated app. Run only when
no training is active. A successful first approval creates ONE real GPU job.
"""

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
BASE = "http://127.0.0.1:8000"
OUT = ROOT / "logs/local-agent/live-benchmark" / ("ui-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume-from", type=Path, help="Resume only the navigation/rejection stage; never queues another job")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    result = (json.loads(args.resume_from.read_text(encoding="utf-8")) if args.resume_from else
              {"source": "real_frontend_and_chat_http", "mocked": False, "checks": []})
    if args.resume_from:
        result.pop("error", None)
        result["resumed_from"] = str(args.resume_from)
    with sync_playwright() as pw:
        chrome = Path(os.environ["LOCALAPPDATA"]) / "ms-playwright/chromium-1248/chrome-win64/chrome.exe"
        browser = pw.chromium.launch(executable_path=str(chrome), headless=True)
        context = browser.new_context(viewport={"width": 1440, "height": 1100})
        page = context.new_page()
        page.set_default_timeout(30000)

        def jobs():
            response = context.request.get(BASE + "/api/jobs")
            assert response.ok, response.status
            return response.json()

        def ask():
            page.goto("http://127.0.0.1:3000/jobs/78", wait_until="domcontentloaded", timeout=90000)
            page.wait_for_timeout(1000)  # allow persisted UI state to hydrate before toggling the sidebar
            if not page.get_by_role("complementary", name="AI Copilot").count():
                page.get_by_role("button", name="Mở AI Copilot", exact=True).click()
            aside = page.get_by_role("complementary", name="AI Copilot")
            fresh = aside.get_by_role("button", name="Mới", exact=True)
            if fresh.count():
                fresh.click()
            box = aside.get_by_placeholder("Hỏi AI: vd. Nên chọn ACT hay SmolVLA?")
            box.fill("Chạy eval cho bản này chỉ E02 1 trial")
            with page.expect_response(lambda r: r.url.endswith("/api/v1/chat") and r.request.method == "POST", timeout=150000) as response:
                box.press("Enter")
            reply = response.value.json()
            assert response.value.ok, reply
            trace = json.loads(reply["analysis"])
            assert trace["route"] == "local_fallback" and trace["used_local_model"], trace
            pending = reply["pending_action"]
            assert pending["tool"] == "local_screening", pending
            assert pending["args"]["suites"] == ["E02"] and pending["args"]["trials_per_suite"] == 1, pending
            assert urlsplit(page.url).path == "/jobs/78", page.url
            aside.get_by_role("button", name="Xác nhận", exact=True).wait_for()
            return aside, reply

        try:
            initial = jobs()
            assert not any(j["type"] == "train" and j["status"] in {"running", "queued"} for j in initial), "Training still active"
            if not args.resume_from:
                aside, reply = ask()
                result["first_chat"] = reply
                assert len(jobs()) == len(initial), "Proposal created a job before approval"
                page.screenshot(path=str(OUT / "proposal-stays-on-job.png"), full_page=True)
                with page.expect_response(lambda r: r.url.endswith("/api/v1/chat/resume"), timeout=90000) as response:
                    aside.get_by_role("button", name="Xác nhận", exact=True).click()
                approval = response.value.json()
                result["approval"] = approval
                assert response.value.ok, approval
                state = json.loads(approval["analysis"])
                assert state["state"] == "submitted" and state["job_id"], state
                result["submitted_job"] = context.request.get(BASE + f"/api/jobs/{state['job_id']}").json()
                assert urlsplit(page.url).path == "/jobs/78", page.url
                assert len(jobs()) == len(initial) + 1
                result["checks"].append({"id": "ui-approve-job-stay", "grade": "pass", "job_id": state["job_id"]})
                page.screenshot(path=str(OUT / "approved-job-stayed-on-job.png"), full_page=True)
                replay = context.request.post(BASE + "/api/v1/chat/resume", data={
                    "session_id": reply["session_id"], "resume": "approve:" + reply["pending_action"]["proposal_id"],
                })
                result["replayed_approval"] = replay.json()
                assert replay.ok and len(jobs()) == len(initial) + 1
                result["checks"].append({"id": "ui-no-duplicate-approval", "grade": "pass"})

                aside.get_by_role("button", name="Đồng ý chuyển trang", exact=True).click()
                page.wait_for_url("**/validate/noise-dev?**", timeout=90000)
                query = parse_qs(urlsplit(page.url).query)
                assert query.get("suites") == ["E02"] and query.get("trials") == ["1"], query
                result["checks"].append({"id": "ui-navigation-only-after-consent", "grade": "pass"})
                page.screenshot(path=str(OUT / "navigation-approved.png"), full_page=True)

                # A fresh browser context separates conversations without racing
                # the previous sidebar's persisted open/closed state on hydration.
                context.close()
                context = browser.new_context(viewport={"width": 1440, "height": 1100})
                page = context.new_page()
                page.set_default_timeout(30000)

            before = len(jobs())
            aside, reply = ask()
            result["second_chat"] = reply
            aside.get_by_role("button", name="Đồng ý chuyển trang", exact=True).click()
            page.wait_for_url("**/validate/noise-dev?**", timeout=90000)
            assert len(jobs()) == before, "Navigation consent created a job"
            aside = page.get_by_role("complementary", name="AI Copilot")
            with page.expect_response(lambda r: r.url.endswith("/api/v1/chat/resume"), timeout=90000) as response:
                aside.get_by_role("button", name="Từ chối", exact=True).click()
            result["rejection"] = response.value.json()
            assert response.value.ok and len(jobs()) == before
            result["checks"].append({"id": "ui-approve-navigation-reject-job", "grade": "pass"})
            page.screenshot(path=str(OUT / "navigation-without-job.png"), full_page=True)
        except Exception as exc:
            result["error"] = str(exc)
            page.screenshot(path=str(OUT / "failure.png"), full_page=True)
            raise
        finally:
            (OUT / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
            browser.close()
            print(str(OUT))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
