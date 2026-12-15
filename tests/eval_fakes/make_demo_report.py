"""Tạo báo cáo đánh giá MINH HỌA (spec 003) bằng runner + bộ chèn nhiễu thật, sim / policy server giả.

    python tests/eval_fakes/make_demo_report.py --out <STUDIO_DATA_ROOT>/results/evalproto [--task humanoid_pallet]
           [--model demo_smolvla] [--uses-language 1] [--episodes 20]

Số liệu không phải kết quả của model thật: báo cáo ghi nhãn "DỮ LIỆU MINH HỌA". Dùng để trình bày protocol / màn báo cáo.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

from src.services.eval_protocol import estimate, load_protocol, suites  # noqa: E402
from src.services.eval_runner import Runner, build_plan  # noqa: E402


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--task", default="humanoid_pallet")
    ap.add_argument("--model", default="demo_smolvla")
    ap.add_argument("--uses-language", type=int, default=1)
    ap.add_argument("--episodes", type=int, default=20)
    a = ap.parse_args()
    p = load_protocol(a.task)
    p.levels.screening_episodes = a.episodes
    kind = "pallet" if a.task == "humanoid_pallet" else "dual"
    rid = f"{a.task}_{a.model}_{time.strftime('%Y%m%d-%H%M%S')}"
    out = a.out / rid
    out.mkdir(parents=True)
    py = sys.executable
    plan = build_plan(
        p, report_id=rid, model_id=a.model, checkpoint=str(out / "fake_ckpt"),
        policy_type="smolvla" if a.uses_language else "act", uses_language=bool(a.uses_language), level="screening",
        confirm_suites=None,
        server_cmd=[py, str(HERE / "fake_policy_server.py"), "--checkpoint", str(out / "fake_ckpt"),
                    ],
        sim_cmd=[py, str(HERE / "fake_sim.py"), "--task", kind],
        estimate_hours=estimate(p, suites(p, bool(a.uses_language)), "screening")["hours"],
        illustrative="sim giả + policy server giả của bộ test, không phải kết quả của model thật",
    )
    plan["sim_kind"] = f"{p.sim.kind} (thay bằng sim giả để minh họa)"
    (out / "plan.json").write_text(json.dumps(plan, indent=1, ensure_ascii=False), encoding="utf-8")
    code = Runner(plan, out).run()
    rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
    print(json.dumps({k: rep[k] for k in ("report_id", "status", "suites_done", "suites_total", "nominal_rate")},
                     ensure_ascii=False))
    for w in rep["weakest"]:
        print("  yếu:", w)
    for g in rep["groups"]:
        print("  nhóm:", g)
    return code


if __name__ == "__main__":
    sys.exit(main())
