"""Exercise guided design + native Train form through real UI/chat/Qwen; never starts training."""

import json
import os
import re
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "logs/local-agent/train-design-benchmark" / ("ui-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"source": "real_frontend_chat_qwen", "mocked": False, "responses": [], "checks": [], "preview_requests": []}
    with sync_playwright() as pw:
        chrome = Path(os.environ["LOCALAPPDATA"]) / "ms-playwright/chromium-1248/chrome-win64/chrome.exe"
        browser = pw.chromium.launch(executable_path=str(chrome), headless=True)
        context = browser.new_context(viewport={"width": 1440, "height": 1150})
        page = context.new_page()
        page.set_default_timeout(30000)

        def train_ids():
            response = context.request.get("http://127.0.0.1:8000/api/jobs")
            assert response.ok
            return {j["id"] for j in response.json() if j["type"] == "train"}

        def ask(text, stage):
            aside = page.get_by_role("complementary", name="AI Copilot")
            with page.expect_response(lambda r: r.url.endswith("/api/v1/chat") and r.request.method == "POST", timeout=150000) as event:
                box = aside.get_by_placeholder("Hỏi AI: vd. Nên chọn ACT hay SmolVLA?")
                box.fill(text)
                box.press("Enter")
            response = event.value
            data = response.json()
            report["responses"].append({"question": text, "reply": data})
            assert response.ok, data
            trace = json.loads(data["analysis"])
            assert trace["route"] == "local_fallback" and trace["used_local_model"] and trace["local_model"].startswith("qwen"), trace
            assert data["form_patch"]["train_design"]["stage"] == stage, data
            assert "/jobs/78" in page.url, "Design question changed the page"
            return data

        def approve_section(stage):
            aside = page.get_by_role("complementary", name="AI Copilot")
            with page.expect_response(lambda r: r.url.endswith("/api/v1/chat/resume"), timeout=90000) as event:
                aside.get_by_role("button", name="Duyệt và tiếp tục", exact=True).click()
            response = event.value
            data = response.json()
            report["responses"].append({"approval": "section", "reply": data})
            assert response.ok and data["form_patch"]["train_design"]["stage"] == stage, data
            assert "/jobs/78" in page.url, "Section approval navigated without consent"
            return data

        def observe_preview(response):
            if "/api/shelf-local/filter/preview" in response.url and response.request.method == "POST":
                try:
                    report["preview_requests"].append({"body": response.request.post_data_json, "result": response.json()})
                except Exception:
                    pass

        page.on("response", observe_preview)
        try:
            before = train_ids()
            page.goto("http://127.0.0.1:3000/jobs/78", wait_until="domcontentloaded", timeout=90000)
            page.wait_for_timeout(1000)
            page.get_by_role("button", name="Mở AI Copilot", exact=True).click()
            initial = ask("Tôi muốn train task shelfpicking_local_data với ánh sáng thiên tối, hãy thiết kế cho tôi.", "goal")
            draft_id = initial["form_patch"]["train_design"]["id"]
            data = approve_section("parameters")
            assert data["pending_action"]["tool"] == "local_train_design_section"
            report["checks"].append({"id": "section-approval-asks-next-question", "grade": "pass"})
            ask("Chọn SmolVLA, 5000 steps, batch 4, learning rate 1e-5.", "parameters")
            approve_section("sampling")
            ask("Tôi muốn khâu kẹp chiếm 30%.", "sampling")
            final = approve_section("final")
            design = final["form_patch"]["train_design"]
            assert design["id"] == draft_id and design["values"]["phase_targets"] == {"squeeze": 0.3}
            assert train_ids() == before, "Section approvals started training"
            report["checks"].append({"id": "guided-draft-retains-goal-optimizer-sampling", "grade": "pass"})
            page.screenshot(path=str(OUT / "final-review-stays-on-job.png"), full_page=True)

            aside = page.get_by_role("complementary", name="AI Copilot")
            aside.get_by_role("button", name=re.compile("Mở form Huấn luyện")).click()
            page.wait_for_url("**/train", timeout=90000)
            page.locator("#lr").wait_for()
            page.wait_for_function("document.querySelector('#steps')?.value === '5000' && document.querySelector('#batch')?.value === '4'")
            assert float(page.locator("#lr").input_value()) == 1e-5
            assert page.get_by_role("radio", name=re.compile("Model mới")).is_checked(), "New design inherited a checkpoint"
            if page.locator("#ph-squeeze").count():
                assert page.locator("#ph-squeeze").input_value() == "30"
            deadline = time.monotonic() + 30
            previews = []
            while not previews and time.monotonic() < deadline:
                page.wait_for_timeout(250)
                previews = [r for r in report["preview_requests"] if (r["body"].get("phase_sampling") or {}).get("targets", {}).get("squeeze") == 0.3]
            assert previews, "Native form lost sampling configuration"
            assert previews[-1]["body"]["ranges"]["visual"] == [15, 40]
            assert previews[-1]["result"]["ok"], previews[-1]["result"]
            assert train_ids() == before, "Navigation consent started training"
            report["checks"].append({"id": "native-form-new-model-lr-ranges-phase-match-draft", "grade": "pass"})
            page.screenshot(path=str(OUT / "native-form-config.png"), full_page=True)
            with page.expect_response(lambda r: r.url.endswith("/api/v1/chat/resume"), timeout=90000) as event:
                page.get_by_role("complementary", name="AI Copilot").get_by_role("button", name="Từ chối", exact=True).click()
            rejection = event.value.json()
            report["responses"].append({"approval": "reject_final", "reply": rejection})
            assert event.value.ok and rejection["form_patch"]["train_design"]["id"] == draft_id
            assert train_ids() == before, "Reject queued training"
            report["checks"].append({"id": "navigation-and-final-rejection-keep-draft-without-job", "grade": "pass"})
        except Exception as exc:
            report["error"] = str(exc) or type(exc).__name__
            page.screenshot(path=str(OUT / "failure.png"), full_page=True)
            raise
        finally:
            (OUT / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            browser.close()
            print(str(OUT))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
