"""Chạy lại các test case của bằng chứng eval Gate 2 (EVAL_EVIDENCE.md) trên backend đang chạy, ghi output thật.

Cần backend ở http://localhost:8000 với dữ liệu thật (STUDIO_DATA_ROOT). Hai case TC7 gửi quyết định duyệt mà backend
phải từ chối (409); nếu luật hỏng, chúng sẽ ghi một quyết định thật vào review DB, nên kiểm lịch sử sau khi chạy.

    .venv/bin/python scripts/run_eval_evidence.py drafts/eval-evidence/<ngày>
"""

import json
import sys
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

BASE = "http://localhost:8000"
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)


def call(method, path, body=None, headers=None):
    req = urllib.request.Request(BASE + path, method=method, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"null")


def save(case, method, path, status, data, body=None, headers=None):
    rec = {"case": case, "ran_at": datetime.now().isoformat(timespec="seconds"), "request": f"{method} {path}",
           "body": body, "headers": headers, "status": status, "response": data}
    (OUT / f"{case}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    print(case, status)


q = "model_id=act_dual_orca_v1_30k/030000"
cases = [
    ("TC1_dataset_check", "GET", "/api/datasets/dual_orca_pick_v1_all", None, None),
    ("TC2_gate1_original", "GET", f"/api/gate1?{q}", None, None),
    ("TC3_gate1_no_robot", "GET", "/api/gate1?model_id=act_so101_20k/010000", None, None),
    ("TC3b_pipeline_no_robot", "GET", "/api/pipeline?model_id=act_so101_20k/010000", None, None),
    ("TC4_fr3_original", "GET", "/api/eval-reports/dual_orca_pick_act_dual_orca_v1_30k_030000_20261119-124713", None, None),
    ("TC4_fr3_masked", "GET", "/api/eval-reports/dual_orca_pick_act_dual_orca_v1_30k_masked_030000_20261119-231909",
     None, None),
    ("TC5_gate2_runs", "GET", "/api/gate2", None, None),
    ("TC5b_pipeline_masked", "GET", "/api/pipeline?model_id=act_dual_orca_v1_30k_masked/030000", None, None),
    ("TC6_engineer_cannot_decide", "POST", "/api/reviews/decisions",
     {"model_id": "act_dual_orca_v1_30k/030000", "decision": "approve", "reviewer": "Long"}, {"X-Role": "engineer"}),
    ("TC7_gate2_fail_blocks_approve", "POST", "/api/reviews/decisions",
     {"model_id": "act_dual_orca_v1_30k/030000", "decision": "approve", "reviewer": "Long"}, {"X-Role": "reviewer"}),
    ("TC7b_gate2_fail_blocks_override", "POST", "/api/reviews/decisions",
     {"model_id": "act_dual_orca_v1_30k/030000", "decision": "override", "reason": "thử", "reviewer": "Long"},
     {"X-Role": "reviewer"}),
    ("TC8_sim_evals", "GET", "/api/evals", None, None),
]
for case, method, path, body, headers in cases:
    status, data = call(method, path, body, headers)
    save(case, method, path, status, data, body, headers)
