"""Publish manual, evidence-backed grades for real app/Qwen HTTP artifacts only."""

import argparse
import json
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("reviews", type=Path, help="Object keyed by case ID: grade, reason, evidence")
    args = parser.parse_args()
    reviews = json.loads(args.reviews.read_text(encoding="utf-8"))
    suite = json.loads((Path(__file__).parent / "datasets/local_live_app.json").read_text(encoding="utf-8"))
    results = []
    for case in suite["cases"]:
        path = args.artifacts / (case["id"] + ".json")
        row = {"id": case["id"], "grade": "not_run", "reason": "No real HTTP artifact", "evidence": []}
        if path.exists():
            record = json.loads(path.read_text(encoding="utf-8-sig"))
            try:
                trace = json.loads(record["reply"]["analysis"])
            except (KeyError, TypeError, ValueError):
                trace = {}
            review = reviews.get(case["id"], {})
            row.update(grade=review.get("grade", "unreviewed"), reason=review.get("reason", "Not manually reviewed"),
                       evidence=review.get("evidence", []), artifact=path.name,
                       model=trace.get("local_model"), primary_error=trace.get("primary_error"))
            if row["grade"] == "pass":
                if not (record.get("source") == "live_app_http" and trace.get("route") == "local_fallback"
                        and trace.get("used_local_model") is True and str(trace.get("local_model", "")).startswith("qwen")):
                    row.update(grade="fail", reason="No proof of Qwen through the actual app route")
                elif not row["evidence"]:
                    row.update(grade="unreviewed", reason="Manual pass needs actual evidence references")
            record["grading"] = row["grade"]
            record["review"] = row
            path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        results.append(row)
    counts = Counter(row["grade"] for row in results)
    report = {
        "timestamp": datetime.now(timezone(timedelta(hours=7))).isoformat(),
        "method": "real app HTTP; actual Qwen; manual comparison against real recorded evidence",
        "fixture_data": False, "provider_failure_mocked": False,
        "counts": dict(counts), "total": len(results), "results": results,
    }
    (args.artifacts / "score.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# Local agent — app thật + Qwen thật", "", report["timestamp"], "",
             f"{counts['pass']}/{len(results)} đạt; {counts['fail']} lỗi; {len(results) - counts['pass'] - counts['fail']} chưa chấm/chưa chạy.", "",
             "Không dùng fixture, không giả lập lỗi API chính, không gọi hàm/tool hoặc Ollama trực tiếp. "
             "Qwen được gọi qua POST /api/v1/chat của app. Điểm do đối chiếu thủ công với dữ liệu thật; không dùng LLM judge.", "",
             "| Ca | Điểm | Nhận xét |", "|---|---|---|"]
    for row in results:
        name = f"[{row['id']}]({row['artifact']})" if "artifact" in row else row["id"]
        lines.append(f"| {name} | {row['grade']} | {row['reason'].replace('|', '/')} |")
    lines.extend(["", "Dữ liệu đối chiếu chung: [sources.json](sources.json). "
                  "Snapshot job trước/sau và nguyên response/analysis nằm trong từng file ca.", "",
                  "Giới hạn: các ca train ở lượt này đọc job đã hoàn thành. ETA của job đang chạy chưa được thử trên job train mới."])
    (args.artifacts / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"total": len(results), "counts": dict(counts)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
