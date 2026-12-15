"""Check a saved real conversation survives a backend restart, via the existing chat API."""

import argparse
import json
import sys
import urllib.request
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    previous = json.loads(args.case.read_text(encoding="utf-8"))
    expected = next(t["reply"]["form_patch"]["train_design"] for t in reversed(previous["turns"])
                    if t["reply"].get("form_patch", {}).get("train_design"))
    body = {"session_id": previous["session_id"], "raw_input": "Xem lại nháp thiết kế train đang lưu của tôi.",
            "message": "[Ngữ cảnh Form Copilot]\nTrang hiện tại user đang xem: /\n\nTin nhắn mới của User: Xem lại nháp thiết kế train đang lưu của tôi.",
            "copilot_mode": "other"}
    req = urllib.request.Request("http://127.0.0.1:8000/api/v1/chat", data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                                 headers={"Content-Type": "application/json; charset=utf-8"})
    with urllib.request.urlopen(req, timeout=180) as response:
        data = json.loads(response.read().decode("utf-8"))
    record = {"source": "real_app_chat_after_backend_restart", "original_case": str(args.case), "reply": data, "grade": "fail"}
    try:
        trace = json.loads(data["analysis"])
        assert trace["route"] == "local_fallback" and trace["used_local_model"] and trace["local_model"].startswith("qwen")
        restored = data["form_patch"]["train_design"]
        assert restored["id"] == expected["id"] and restored["values"] == expected["values"], "Draft fields were lost across restart"
        assert restored["patch"] == expected["patch"], "Native form proposal changed on restore"
        assert data["pending_action"]["tool"] == "local_train_design", "Restore should propose approval, not run"
        plan = restored["preview"]["phases"]["sampling"]
        assert plan["targets"]["squeeze"] == 0.3 and 0 < plan["shares_after"]["squeeze"] < 0.3
        record["grade"] = "pass"
    finally:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(data["response"])
    print("RESTORE=" + record["grade"])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
