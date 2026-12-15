"""Nhập lượt Behaviour Tree (classic_bt / hybrid_bt) đã chạy trên đúng các trial Final Test của một checkpoint.

Baseline không học nên chạy trên bộ cảnh khoá không làm lộ gì; nhưng nó chạy ngoài app (script sim, đúng danh sách trial
của lượt Final, code Behaviour Tree đóng băng), không qua `freezes.jsonl`. Script này đặt kết quả vào chỗ app đọc:
`results/<task>/<version>/test/<baseline>/runs/<run_id>.json(l)`, để báo cáo Final Test so checkpoint với Behaviour Tree trên
cùng trial như trang Noise Check làm ở bộ dev. Không ghi `freezes.jsonl`, không retire bộ cảnh.

Đầu vào: thư mục thí nghiệm (vd. tải từ Hugging Face `lnguzi/baselines-final-2026-12-14`) có `provenance.json`,
`classic_bt.jsonl`, `hybrid_bt.jsonl`; và file `<final_run_id>.json` của lượt Final (lấy sim_version, ngưỡng, bộ trial).
Từ chối nếu mã băm bộ cảnh trong `provenance.json` khác bản đóng băng của lượt Final.

    python scripts/import_baseline_final.py --exp <thư mục> --data-root <studio/> --model <model_id> [--version v2]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.services import shelf_local as sl  # noqa: E402

BASELINES = ("classic_bt", "hybrid_bt")


def label(model_id: str) -> str:
    return model_id.replace("/", "_")


def final_run(test_dir: Path, model_id: str, run_id: str) -> dict:
    path = test_dir / label(model_id) / "runs" / f"{run_id}.json"
    if not path.is_file():
        sys.exit(f"không thấy lượt Final {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def write(test_dir: Path, base: str, final: dict, prov: dict, rows: list[dict]) -> Path:
    suites: dict[str, int] = {}
    for r in rows:
        suites[r["suite"]] = suites.get(r["suite"], 0) + 1
    run_id = f"{final['run_id']}-{base}"
    meta = {
        "run_id": run_id, "kind": "baseline_on_final", "model_id": base, "label": base, "task": sl.TASK,
        "version": final.get("version"), "split": "test", "threshold": final.get("threshold"),
        "sim_version": final.get("sim_version"), "suites": suites, "status": "done", "job_id": None,
        "started": final.get("started"), "finished": final.get("finished"),
        "baseline_of": {"model_id": final.get("model_id"), "final_run_id": final["run_id"],
                        "final_job_id": prov.get("final_job_id") or final.get("origin_job_id")},
        "provenance": {k: prov.get(k) for k in ("code_commit", "bt_files_clean", "manifest_and_scenes_sha256",
                                                 "trial_rule", "purpose")},
    }
    d = test_dir / base / "runs"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{run_id}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    (d / f"{run_id}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return d / f"{run_id}.json"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--exp", type=Path, required=True, help="thư mục thí nghiệm (provenance.json + <baseline>.jsonl)")
    ap.add_argument("--data-root", type=Path, required=True, help="thư mục dữ liệu studio (có results/)")
    ap.add_argument("--model", required=True, help="checkpoint có lượt Final mà baseline đã chạy theo")
    ap.add_argument("--version", default="v2")
    a = ap.parse_args()
    prov = json.loads((a.exp / "provenance.json").read_text(encoding="utf-8"))
    test_dir = a.data_root / "results" / sl.TASK / a.version / "test"
    final = final_run(test_dir, a.model, prov["final_run_id"])
    freeze = final.get("freeze") or {}
    frozen_sha = freeze.get("manifest_sha256")
    if frozen_sha and prov.get("manifest_and_scenes_sha256") != frozen_sha:
        sys.exit("mã băm bộ cảnh của thí nghiệm khác bản đóng băng của lượt Final: không nhập")
    if not prov.get("bt_files_clean", False):
        sys.exit("code Behaviour Tree lúc chạy có sửa chưa commit (bt_files_clean=false): không nhập")
    for base in BASELINES:
        src = a.exp / f"{base}.jsonl"
        if not src.is_file():
            print(f"bỏ qua {base}: không có {src.name}")
            continue
        rows = [json.loads(line) for line in src.read_text(encoding="utf-8").splitlines() if line.strip()]
        out = write(test_dir, base, final, prov, rows)
        print(f"{base}: {sum(1 for r in rows if r.get('success'))}/{len(rows)} → {out}")


if __name__ == "__main__":
    main()
