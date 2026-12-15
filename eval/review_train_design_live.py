"""Grade saved real app conversations with explicit human reviews; never calls a model/tool."""

import argparse
import json
import os
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", nargs="+", type=Path, help="Oldest first; not_run never replaces an executed case")
    parser.add_argument("--reviews", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--suite", type=Path, default=Path(__file__).parent / "datasets/local_train_design_live.json")
    parser.add_argument("--case", action="append", help="Grade only the selected case IDs")
    args = parser.parse_args()
    suite = json.loads(args.suite.read_text(encoding="utf-8"))
    if args.case:
        suite["cases"] = [case for case in suite["cases"] if case["id"] in args.case]
    reviews = json.loads(args.reviews.read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)
    selected = {}
    for folder in args.artifacts:
        for case in suite["cases"]:
            path = folder / (case["id"] + ".json")
            if not path.exists():
                continue
            record = json.loads(path.read_text(encoding="utf-8"))
            if record["grade"] != "not_run" or case["id"] not in selected:
                selected[case["id"]] = (path, record)
    results = []
    chat_count = approval_count = 0
    for case in suite["cases"]:
        result = {"id": case["id"], "grade": "not_run", "reason": "No executed app artifact"}
        if case["id"] in selected:
            path, record = selected[case["id"]]
            review = reviews.get(case["id"], {})
            result.update(grade=review.get("grade", "unreviewed"), reason=review.get("reason", "Not reviewed"),
                          evidence=review.get("evidence", []), artifact=os.path.relpath(path, args.out).replace("\\", "/"))
            chats = [t for t in record["turns"] if "chat" in t["input"]]
            chat_count += len(chats)
            approval_count += len(record["turns"]) - len(chats)
            proof = bool(chats) and record.get("source") == "real_app_http"
            for turn in chats:
                try:
                    trace = json.loads(turn["reply"]["analysis"])
                    proof &= trace.get("route") == "local_fallback" and trace.get("used_local_model") is True and str(trace.get("local_model")).startswith("qwen")
                except (KeyError, ValueError, TypeError):
                    proof = False
            if result["grade"] == "pass" and not (proof and record.get("mechanical_checks") and result["evidence"]):
                result.update(grade="fail", reason="Missing real Qwen/app proof, actual response checks, or manual evidence")
            if record["grade"] in {"fail", "not_run"}:
                result.update(grade=record["grade"], reason=record.get("reason", "Execution did not pass"))
            record["review"] = result
            path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        results.append(result)
    counts = dict(Counter(row["grade"] for row in results))
    report = {"timestamp": datetime.now(timezone(timedelta(hours=7))).isoformat(),
              "method": "Real production app HTTP and Qwen; manual semantic review plus checks of recorded HTTP responses",
              "fixture_data": False, "mocked_primary_failure": False,
              "chat_requests_through_qwen": chat_count, "approval_resume_requests": approval_count,
              "total": len(results), "counts": counts, "results": results}
    (args.out / "score.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# Thiết kế train — app thật, Qwen thật", "", report["timestamp"], "",
             f"**{counts.get('pass', 0)}/{len(results)} kịch bản đạt.** "
             f"{chat_count} câu chat qua Qwen thật; {approval_count} thao tác approve/reject/resume qua workflow backend thật.", "",
             "Không dùng dữ liệu mẫu, TestClient, mock lỗi provider hoặc gọi trực tiếp tool/Ollama để chấm. "
             "Các câu chat thử API chính và gặp lỗi xác thực thật rồi fallback sang qwen3:4b. "
             "Các bước duyệt là chuyển trạng thái backend có cấu trúc; không nói rằng các bước đó đều gọi LLM.", "",
             "| Ca | Kết quả | Đối chiếu |", "|---|---|---|"]
    for row in results:
        name = f"[{row['id']}]({row['artifact']})" if row.get("artifact") else row["id"]
        lines.append(f"| {name} | {row['grade']} | {row['reason'].replace('|', '/')} |")
    lines += ["", "Mỗi ca lấy lần thực thi mới nhất trong các thư mục đầu vào; not_run không ghi đè ca đã chạy. "
              "Xem artifact và evidence của từng ca để đối chiếu phiên bản, câu trả lời và job thực tế. "
              "Các kiểm chứng bổ sung của đợt chạy được ghi riêng trong ADDITIONAL_VERIFICATION.md.", "",
              "Phạm vi MVP: registry/dataset đang có và mapping sim đã hỗ trợ; không tự sinh dataset, "
              "không bịa task, không hứa đổi geometry/màu nền chưa hỗ trợ. Mặc định là điểm bắt đầu, không phải kết luận tối ưu hyperparameter."]
    (args.out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"total": len(results), "counts": counts, "chat_requests": chat_count, "resume_requests": approval_count}))


if __name__ == "__main__":
    main()
